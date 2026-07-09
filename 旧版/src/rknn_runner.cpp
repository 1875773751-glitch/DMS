#include "rknn_runner.h"

#include <cstdio>
#include <fstream>
#include <cstring>

RknnRunner::RknnRunner() = default;
RknnRunner::~RknnRunner() { deinit(); }

bool RknnRunner::init_from_file(const std::string& path) {
    deinit();
    path_ = path;

#if !DMS_USE_RKNN
    std::fprintf(stderr, "[rknn] DMS_USE_RKNN=0, cannot init model: %s\n", path.c_str());
    ok_ = false;
    return false;
#else
    /*
        打开模型文件
        ios::binary: 二进制模式; ios::ate: 打开时定位到文件末尾
    */
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "[rknn] failed to open model: %s\n", path.c_str());
        ok_ = false;
        return false;
    }
    const std::streamsize sz = ifs.tellg(); // 获取文件大小
    ifs.seekg(0, std::ios::beg); // 回到文件开头
    if (sz <= 0) {
        std::fprintf(stderr, "[rknn] empty model file: %s\n", path.c_str());
        ok_ = false;
        return false;
    }
    std::vector<uint8_t> model((size_t)sz); // 创建缓冲区存储模型数据
    /*
        读取整个文件
        model.data():返回指向vector内部数据数组的指针,类型是 uint8_t*
    */
    if (!ifs.read((char*)model.data(), sz)) {
        std::fprintf(stderr, "[rknn] failed to read model: %s\n", path.c_str());
        ok_ = false;
        return false;
    }

    /*
        初始化RKNN上下文
        &ctx_ - 输出参数,返回RKNN上下文句柄
        model.data() - 模型数据指针
        model.size() - 模型数据大小
        0 - 标志位(通常为0)
        nullptr - 扩展参数(通常为空)
    */
    int ret = rknn_init(&ctx_, model.data(), model.size(), 0, nullptr);
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] rknn_init failed (%d): %s\n", ret, path.c_str());
        ctx_ = 0;
        ok_ = false;
        return false;
    }

    ok_ = true; // 设置状态为成功
    return true;
#endif
}

void RknnRunner::deinit() {
#if DMS_USE_RKNN
    if (ctx_ != 0) {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
    output_attrs_.clear(); // 清空输出属性向量
    input_num_ = output_num_ = 0;

    out_bufs_.clear();
    out_descs_.clear();
    outputs_prepared_ = false;
#endif
    ok_ = false;
}

#if DMS_USE_RKNN
/* 将RKNN定义的枚举类型转化为实际占用的字节数 */
size_t RknnRunner::type_bytes(rknn_tensor_type t) {
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return 4;
    case RKNN_TENSOR_FLOAT16: return 2;
    case RKNN_TENSOR_INT8:    return 1;
    case RKNN_TENSOR_UINT8:   return 1;
    case RKNN_TENSOR_INT16:   return 2;
    case RKNN_TENSOR_UINT16:  return 2;
    case RKNN_TENSOR_INT32:   return 4;
    case RKNN_TENSOR_UINT32:  return 4;
    default: return 0;
    }
}

/*
    决定需要申请多大的内存块
    a是模型属性,want_float表示是否需要float类型,即我们希望NPU输出的数据是float格式的
    NPU需要什么输入格式是通过rknn_tensor_attr中的属性得到的
*/
size_t RknnRunner::expected_output_bytes(const rknn_tensor_attr& a, bool want_float) {
    if (want_float) {
        /* 如果想要浮点输出,无论模型内部是int8还是fp16,结果都会变成float32 */
        /* a.n_elems 是“元素总个数”,比如 100x100 的图,就是 10000 个点 */
        return (size_t)a.n_elems * sizeof(float);
    }

    /*
        想要原始数据,可能是 int8 这种省空间的格式
        size_with_stride相当于是我们查询到的NPU属性中给出的NPU读取的要求,有可能需要填充
        我们得按照他给出的一次读取多少个来分配大小
    */
    if (a.size_with_stride != 0) return (size_t)a.size_with_stride;
    if (a.size != 0) return (size_t)a.size;

    /* SDK什么都没给,自己算元素大小 * 元素个数 */
    const size_t elem = type_bytes(a.type);
    return elem ? tensor_numel(a) * elem : 0;
}

/* 申请好内存 */
bool RknnRunner::prepare_output_buffers(bool want_float) {
    if (!ok_ || ctx_ == 0) return false;
    if (output_num_ <= 0 || (int)output_attrs_.size() != output_num_) return false;

    want_float_outputs_ = want_float;

    /* 根据输出节点的数量调整vector的大小,assign 的作用是:把容器清空,并设置大小为 output_num_ 个 */
    out_bufs_.assign((size_t)output_num_, {});  // 实际存数据的仓库
    out_descs_.assign((size_t)output_num_, {}); // 给 NPU 看的“收货单”,告诉NPU输出什么样的数据格式和配置

    /* 根据模型输出结果数量分别给这些结果准备内存 */
    for (int i = 0; i < output_num_; ++i) {
        /* 拿到第i个输出的属性 */
        const rknn_tensor_attr& a = output_attrs_[(size_t)i];
        /* 计算一共需要多少字节 */
        const size_t need = expected_output_bytes(a, want_float_outputs_);
        if (need == 0) {
            std::fprintf(stderr, "[rknn] prepare_output_buffers: output[%d] size=0 (cannot prealloc)\n", i);
            return false;
        }

        /*
            内存分配
            out_bufs_[i]是第i个输出专用的“字节数组”
            .resize(need) 就像是跟操作系统说:“给我开辟一块能装 need 个字节的地盘”
        */
        out_bufs_[(size_t)i].resize(need);

        /* 填写输出结构体 */
        rknn_output& o = out_descs_[(size_t)i];
        o = rknn_output{};
        o.want_float = want_float_outputs_ ? 1 : 0;
        o.is_prealloc = 1;
        o.index = (uint32_t)i;
        o.buf = out_bufs_[(size_t)i].data();    // 将已经申请好的存储空间的“地址”，赋值给了 out_descs_ 中的指针
        o.size = (uint32_t)out_bufs_[(size_t)i].size();
    }

    outputs_prepared_ = true;
    return true;
}
#endif

bool RknnRunner::query_io() {
#if !DMS_USE_RKNN
    return false;
#else
    if (!ok_ || ctx_ == 0) return false;

    /* 查询输入输出数量;RKNN_QUERY_IN_OUT_NUM:查询类型,表示查询输入输出数量 */
    rknn_input_output_num io_num{}; // 创建输入输出数量结构体
    int ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] query IN_OUT_NUM failed (%d)\n", ret);
        return false;
    }
    input_num_ = io_num.n_input;    // 获取输入张量的数量
    output_num_ = io_num.n_output;  // 获取输出张量的数量
    if (input_num_ <= 0 || output_num_ <= 0) {
        std::fprintf(stderr, "[rknn] invalid io num: in=%d out=%d\n", input_num_, output_num_);
        return false;
    }

    /* 查询输入属性;RKNN_QUERY_INPUT_ATTR:查询输入属性 */
    input_attr_ = rknn_tensor_attr{}; // 初始化结构体
    /*
        有些模型可能有多个输入,例如: 输入0:图像数据; 输入1:文本描述; 输入2:其他辅助信息
        本项目只处理单输入模型,所以固定为 index = 0
    */
    input_attr_.index = 0; // 明确指定这是第0个输入
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_));
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] query INPUT_ATTR[0] failed (%d)\n", ret);
        return false;
    }

    /* 查询输出属性;RKNN_QUERY_OUTPUT_ATTR:查询输出属性 */
    output_attrs_.resize((size_t)output_num_); // 调整输出属性向量大小
    for (int i = 0; i < output_num_; ++i) {
        output_attrs_[i] = rknn_tensor_attr{};
        /*
            多输出场景:目标检测:输出0=边界框,输出1=类别,输出2=置信度
            模型训练/转换时输出的顺序是固定的,推理时必须按照相同顺序解析
        */
        output_attrs_[i].index = i; // 设置输出索引
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::fprintf(stderr, "[rknn] query OUTPUT_ATTR[%d] failed (%d)\n", i, ret);
            return false;
        }
    }

    /* 通过查询到的信息申请内存 */
    if (!prepare_output_buffers(true)) {
        std::fprintf(stderr, "[rknn] prepare_output_buffers failed\n");
        return false;
    }

    return true;
#endif
}

#if DMS_USE_RKNN
const char* RknnRunner::tensor_type_str(int t) {
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return "f32";
    case RKNN_TENSOR_FLOAT16: return "f16";
    case RKNN_TENSOR_INT8:    return "i8";
    case RKNN_TENSOR_UINT8:   return "u8";
    case RKNN_TENSOR_INT16:   return "i16";
    case RKNN_TENSOR_UINT16:  return "u16";
    case RKNN_TENSOR_INT32:   return "i32";
    case RKNN_TENSOR_UINT32:  return "u32";
    default: return "unknown";
    }
}
const char* RknnRunner::tensor_fmt_str(int f) {
    switch (f) {
    case RKNN_TENSOR_NCHW: return "NCHW";
    case RKNN_TENSOR_NHWC: return "NHWC";
    default: return "unknown";
    }
}
const char* RknnRunner::tensor_qnt_str(int q) {
    switch (q) {
    case RKNN_TENSOR_QNT_NONE: return "none";
    case RKNN_TENSOR_QNT_DFP:  return "dfp";
    case RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC: return "affine";
    default: return "unknown";
    }
}
/* 计算张量总元素数量(维度乘积) */
size_t RknnRunner::tensor_numel(const rknn_tensor_attr& a) {
    size_t n = 1;
    for (int i = 0; i < a.n_dims; ++i) n *= (size_t)a.dims[i];
    return n;
}
#endif

/* 打印查询到的信息 */
void RknnRunner::dump_tensor_info(const char* tag) const {
#if !DMS_USE_RKNN
    (void)tag;
#else
    if (!ok_ || ctx_ == 0) return;

    /* 打印张量信息 */
    auto dump = [&](const char* kind, const rknn_tensor_attr& a) {
        std::fprintf(stderr, "[rknn][%s] %s idx=%d name=%s n_dims=%d dims=[",
                     tag ? tag : "model", kind, a.index, a.name, a.n_dims);
        for (int i = 0; i < a.n_dims; ++i) {
            std::fprintf(stderr, "%d%s", a.dims[i], (i + 1 == a.n_dims) ? "" : ",");
        }
        std::fprintf(stderr, "] fmt=%s type=%s qnt=%s scale=%g zp=%d\n",
                     tensor_fmt_str(a.fmt), tensor_type_str(a.type),
                     tensor_qnt_str(a.qnt_type), a.scale, a.zp);
    };

    dump("IN", input_attr_); // 打印输入张量信息
    for (int i = 0; i < (int)output_attrs_.size(); ++i) dump("OUT", output_attrs_[i]);
#endif
}

/*
    推理执行,将准备好的数据给NPU运算,然后把结果取出来
    input_ptr: 输入数据指针
    input_size_bytes: 输入数据字节数
    outputs: 输出结果(引用参数,用于返回结果)
*/
bool RknnRunner::run(const void* input_ptr, size_t input_size_bytes, std::vector<Output>& outputs) {
#if !DMS_USE_RKNN
    (void)input_ptr; (void)input_size_bytes; (void)outputs;
    return false;
#else
    if (!ok_ || ctx_ == 0) return false;

    /* 设置输入 */
    rknn_input in{};
    in.index = 0; // 第0个输入
    /*
        input_ptr是const void*(只读的),但 rknn_input 结构体里的 buf 定义是 void*(可读写)
        这里强制把“只读”标签撕掉,为了让编译器通过。实际上我们只读不写,是安全的。
    */
    in.buf = const_cast<void*>(input_ptr); // 输入数据缓冲区,
    in.size = (uint32_t)input_size_bytes;  // 输入数据大小
    /*
        很多模型内部是用 float16(半精度)算的。
        但我们在 C++ 里处理 float16 很麻烦,通常都用 float32(标准 float)
        这里告诉 NPU:“虽然模型可能想要 f16,但我给你的数据是 f32 的,你自己看着办(驱动会自动转)
    */
    if (input_attr_.type == RKNN_TENSOR_FLOAT16) in.type = RKNN_TENSOR_FLOAT32;
    else in.type = input_attr_.type;
    in.fmt  = input_attr_.fmt;  // 格式,比如NCHW

    /* 移交数据与开始计算 */
    in.pass_through = 0; // 0代表需要处理,1代表直接透传
    /*
        把数据从 CPU 内存拷贝到 NPU 的专用内存中
        设为 0,告诉 NPU,“如果在模型转换时设置了归一化(比如减去均值、除以方差),请帮我执行这些预处理操作”。
        设为 1,NPU 就会认为你已经处理好了,直接算。
    */
    int ret = rknn_inputs_set(ctx_, 1, &in);
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] rknn_inputs_set failed (%d)\n", ret);
        return false;
    }

    /*
        程序运行到这一行会停住,CPU 会等待 NPU 算完。直到 NPU 说“我算好了”,代码才会继续往下走。
    */
    ret = rknn_run(ctx_, nullptr); // RKNN开始运行
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] rknn_run failed (%d)\n", ret);
        return false;
    }

    /*
        索要结果,NPU 算完后,结果还在 NPU 的内部内存里,需要去取
        outs 数组: 这是一个容器,用来接收 NPU 返回的信息(比如结果在哪里、有多大)
        want_float = 1 (核心概念):
        量化: NPU 内部为了极速运算,可能把数据变成了整数,但后续算法需要看概率(比如 0.95),是浮点数
        作用: 告诉驱动:“不管你内部是怎么算的,给我的结果请转换成方便阅读的 float 格式。”

        刷新输出配置:
        rknn_outputs_get 是一个“交互式”函数,NPU 可能会修改 out_descs_ 里的值(比如返回实际写入了多少字节)
        为了保险起见,每次推理前,最好把“需求单”重置一遍,确保每次传给 NPU 的都是最原始、最正确的请求
    */
    for (int i = 0; i < output_num_; ++i) {
        out_descs_[(size_t)i].index = (uint32_t)i;
        out_descs_[(size_t)i].buf = out_bufs_[(size_t)i].data();
        out_descs_[(size_t)i].size = (uint32_t)out_bufs_[(size_t)i].size();
        out_descs_[(size_t)i].want_float = want_float_outputs_ ? 1 : 0;
        out_descs_[(size_t)i].is_prealloc = 1;
    }

    /* 获取输出 */
    ret = rknn_outputs_get(ctx_, output_num_, out_descs_.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::fprintf(stderr, "[rknn] rknn_outputs_get failed (%d)\n", ret);
        return false;
    }

    /* 清空用户以前的输出,装新的 */
    outputs.clear();
    outputs.resize((size_t)output_num_);
    for (int i = 0; i < output_num_; ++i) {
        Output& o = outputs[(size_t)i];
        o.attr = output_attrs_[(size_t)i];
        o.is_float = want_float_outputs_;
        /*
            把 data 指针指向 out_bufs_(我们的私有仓库)
            用reinterpret_cast,把 void* 强转回 uint8_t*,方便按字节读取
        */
        o.data = reinterpret_cast<const uint8_t*>(out_descs_[(size_t)i].buf);
        o.size = (size_t)out_descs_[(size_t)i].size;

        if (o.data == nullptr || o.size == 0) {
            std::fprintf(stderr, "[rknn] output[%d] empty (data=%p size=%zu)\n", i, (const void*)o.data, o.size);
            return false;
        }

        // Safety: if runtime returns bigger than our prealloc, that's a bug / size mismatch.
        if (o.size > out_bufs_[(size_t)i].size()) {
            std::fprintf(stderr, "[rknn] output[%d] overflow: got=%zu prealloc=%zu\n",
                         i, o.size, out_bufs_[(size_t)i].size());
            return false;
        }
    }
    /*
        内存是我们自己 malloc 的(prealloc),为什么还要 release？
        在 is_prealloc = 1 模式下,这个 release 只是告诉 NPU 驱动:
        “这次推理的‘会话’结束了,你可以解锁相关的内部状态了”
        它不会动你的数据内存,但如果你不调这个,下一次 run 可能会报错(因为 NPU 觉得上一次还没结束)
    */
    rknn_outputs_release(ctx_, output_num_, out_descs_.data());
    return true;
#endif
}


