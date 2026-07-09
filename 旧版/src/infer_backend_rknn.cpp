#include "infer_backend.h"
#include <opencv2/imgproc.hpp>
#include <cstring>

#include "dms_config.h"
#include "rknn_runner.h"

#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#ifndef DMS_USE_RKNN
#define DMS_USE_RKNN 0
#endif

// --------------------------- helpers ---------------------------

/*返回v和lo间的最大值，v和hi之间的最小值*/
static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*将字符串中的大写字母转换成小写字母，非字母不处理*/
static inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

/*
    把一张任意大小的图片，按照“保持长宽比”的原则，缩放并放入一个固定大小的画布中，多余的地方用灰色填充
*/
static void letterbox_reuse(const cv::Mat& src, cv::Mat& dst, cv::Mat& tmp_resized,
                            int dst_w, int dst_h,
                            float& scale, int& pad_w, int& pad_h) {
    const int w = src.cols;
    const int h = src.rows;
    const float r = std::min(dst_w / (float)w, dst_h / (float)h);

    const int new_w = (int)std::round(w * r);
    const int new_h = (int)std::round(h * r);

    /* 计算填充边距 */
    pad_w = (dst_w - new_w) / 2;
    pad_h = (dst_h - new_h) / 2;
    scale = r;

    /*
        内存复用与填充
        dst.create 并不是每次都 malloc
        如果 dst 之前的内存大小这就够用，它就直接复用；如果不够，它才重新分配
        这里是准备一个纯灰色、方形的底板
    */
    dst.create(dst_h, dst_w, src.type());
    dst.setTo(cv::Scalar(114, 114, 114)); // 画布全部涂灰

    /*
        缩放与拷贝
        将原始图片等比例缩小到创建的临时图片上（tmp_resized）
    */
    tmp_resized.create(new_h, new_w, src.type());
    cv::resize(src, tmp_resized, cv::Size(new_w, new_h));

    /*
        ROI拷贝
        dst(...) 在那个全灰的底板 dst 上，画一个方框
        copyTo 把缩小的彩色照片（tmp_resized），像素对像素地填进画的框里
    */
    tmp_resized.copyTo(dst(cv::Rect(pad_w, pad_h, new_w, new_h)));
}

/*
    内存防抖,防止内存频繁释放
    在 C++ std::vector 中，调用 resize(10) 变小后，虽然 size() 变成了 10，但它底层的 capacity()还是原来的 1000
    对于高频推理场景，这正是我们想要的！不要释放内存
*/
/*保证缓冲区的可用大小刚好匹配目标字节数*/
static inline void ensure_size_no_shrink(std::vector<uint8_t>& v, size_t bytes) {
    // resize 变大才会分配；变小不会释放 capacity（除非你 elsewhere shrink_to_fit）
    if (v.size() != bytes) v.resize(bytes);
}

/* 数据装盘,把图片数据搬运到NPU内存中 */
static void prepare_input_tensor(const cv::Mat& bgr_resized,
                                 bool swapRB,
#if DMS_USE_RKNN
                                 const rknn_tensor_attr& in_attr,
#endif
                                 std::vector<uint8_t>& out_bytes) {
    
    CV_Assert(!bgr_resized.empty());
    CV_Assert(bgr_resized.type() == CV_8UC3);
    
    /* 拿到图的长和宽 */
    const int H = bgr_resized.rows;
    const int W = bgr_resized.cols;

#if !DMS_USE_RKNN
    (void)swapRB;
    const size_t n = (size_t)H * (size_t)W * 3;
    ensure_size_no_shrink(out_bytes, n);
    if (bgr_resized.isContinuous()) {
        std::memcpy(out_bytes.data(), bgr_resized.data, n);
    } else {
        cv::Mat dst(H, W, CV_8UC3, out_bytes.data());
        bgr_resized.copyTo(dst);
    }
#else
    const int fmt = in_attr.fmt;
    const int type = in_attr.type;

    const bool is_u8 = (type == RKNN_TENSOR_UINT8 || type == RKNN_TENSOR_INT8);
    const bool is_f  = !is_u8; // 其它都按 float32 走

    /* 整数装盘 */
    if (is_u8) {
        const size_t bytes = (size_t)H * (size_t)W * 3;
        ensure_size_no_shrink(out_bytes, bytes);

        /*
            情况 A: RKNN_TENSOR_NHWC (交错排列)
            OpenCV 的原生格式,也是很多 TensorFlow 模型的默认格式
            [Number, Height, Width, Channel]
            内存样子：R G B | R G B | R G B ... (一个像素的三个颜色挨在一起)
        */
        if (fmt == RKNN_TENSOR_NHWC) {
            /*
                极速模式:如果既不用换颜色（BGR不用变RGB）,内存又是连续的
                直接 memcpy 拷贝过去，这是全世界最快的方法
            */
            if (!swapRB && bgr_resized.isContinuous()) {
                std::memcpy(out_bytes.data(), bgr_resized.data, bytes);
                return;
            }

            /*
                普通模式：可能需要换颜色
                构造一个指向 out_bytes 内存的 cv::Mat 头部（dst）
            */
            cv::Mat dst(H, W, CV_8UC3, out_bytes.data());
            if (swapRB) {
                cv::cvtColor(bgr_resized, dst, cv::COLOR_BGR2RGB);
            } else {
                bgr_resized.copyTo(dst);
            }
            return;
        }
        /*
            情况 B: RKNN_TENSOR_NCHW (平板排列)
            PyTorch 等框架训练出来的模型常用的格式
            [Number, Channel, Height, Width]
            内存样子：R R R ... | G G G ... | B B B ...

            构造 3 个 Mat 头,把 R、G、B 拆成三个独立的平面,0ull为数值0,无符号,长整型
        */
        else{
            uint8_t* base = out_bytes.data();
            cv::Mat dst_planes[3] = {
                cv::Mat(H, W, CV_8UC1, base + 0ull * H * W),
                cv::Mat(H, W, CV_8UC1, base + 1ull * H * W),
                cv::Mat(H, W, CV_8UC1, base + 2ull * H * W),
            };

            /*  { 输入通道索引, 输出通道索引, ... }*/
            const int fromTo_no_swap[] = { 0,0, 1,1, 2,2 }; // B->0, G->1, R->2
            const int fromTo_swap[]    = { 2,0, 1,1, 0,2 }; // R->0, G->1, B->2

            const int* fromTo = swapRB ? fromTo_swap : fromTo_no_swap;
            /* 把 1 个 3 通道的图，拆成 3 个 1 通道的图，还能把 BGR 变成 RGB */
            cv::mixChannels(&bgr_resized, 1, dst_planes, 3, fromTo, 3);
            return;
        }
    }
    /* 浮点装盘 */
    else{
        /* 归一化 */
        const float scale = 1.0f / 255.0f;
        const size_t bytes = (size_t)H * (size_t)W * 3 * sizeof(float);
        ensure_size_no_shrink(out_bytes, bytes);

        /* NHWC Float */
        if (fmt == RKNN_TENSOR_NHWC) {
            /*
                指针强转
                out_bytes 本质上是一个 std::vector<uint8_t>
                问题: 想往里面塞 float,直接写 out_bytes[0] = 0.5，会报错或强制把 0.5 变成 0
                解决: 用 reinterpret_cast 骗过编译器,拿到内存的首地址 out_bytes.data()
                    告诉编译器：“别把这块地址当成 uint8 看了，把它当成 float 数组的开头”。
                    于是，dst 就变成了一个 float 类型的指针
            */
            cv::Mat dst(H, W, CV_32FC3, reinterpret_cast<float*>(out_bytes.data()));

            if (!swapRB) {
                /* 1. 类型转换 (uint8 -> float32);2. 缩放 (数值 * scale) */
                bgr_resized.convertTo(dst, CV_32FC3, scale);
                return;
            }

            // swapRB==1：用 thread_local 复用临时 RGB 缓冲，避免每帧 new
            thread_local cv::Mat tmp_rgb8;
            tmp_rgb8.create(H, W, CV_8UC3);
            cv::cvtColor(bgr_resized, tmp_rgb8, cv::COLOR_BGR2RGB);
            tmp_rgb8.convertTo(dst, CV_32FC3, scale);
            return;
        }

        /* NCHW Float */
        else{
            /* 用 3 个 Mat 指向输出内存的三个段 */
            float* base = reinterpret_cast<float*>(out_bytes.data());
            cv::Mat dst_planes[3] = {
                cv::Mat(H, W, CV_32FC1, base + 0ull * H * W),
                cv::Mat(H, W, CV_32FC1, base + 1ull * H * W),
                cv::Mat(H, W, CV_32FC1, base + 2ull * H * W),
            };

            // 用 thread_local 复用一个 interleaved float 临时，再 mixChannels 到 planar
            thread_local cv::Mat tmp_f32c3;
            tmp_f32c3.create(H, W, CV_32FC3);

            if (!swapRB) {
                bgr_resized.convertTo(tmp_f32c3, CV_32FC3, scale); // BGR float
            } else {
                thread_local cv::Mat tmp_rgb8;
                tmp_rgb8.create(H, W, CV_8UC3);
                cv::cvtColor(bgr_resized, tmp_rgb8, cv::COLOR_BGR2RGB);
                tmp_rgb8.convertTo(tmp_f32c3, CV_32FC3, scale); // RGB float
            }

            // tmp_f32c3 的 channel 顺序已经与 swapRB 对齐了：
            // - swapRB=0 => B,G,R
            // - swapRB=1 => R,G,B
            // 因此这里固定 0->0,1->1,2->2 就行
            const int fromTo[] = { 0,0, 1,1, 2,2 };
            cv::mixChannels(&tmp_f32c3, 1, dst_planes, 3, fromTo, 3);
            return;
        }
    }
#endif
}

// --------------------------- Face detector (RKNN) ---------------------------
/*
    1.init: 加载模型文件。
    2.detect_best:
        缩放: 调用 letterbox 把图缩成 640x640。
        推理: 调用 runner_.run 让 NPU 计算。
        解码 (Decode):
            NPU 返回的是一堆数字（outs[0]），包含成百上千个预测框。
            每个预测框包含 16 个数：[cx, cy, w, h, obj_conf, ..., class_prob]。
            代码通过数学公式，把这些相对坐标（0~1）还原回原始图片的像素坐标。
        筛选 (NMS - Non-Maximum Suppression):
            问题：AI 可能会对着同一张脸画好几个框（稍微偏左一点、稍微偏右一点）。
            解决：NMS 算法会保留得分最高的那个框，把重叠的其他框删掉。
*/
class FaceDetectorYoloV5FaceRknn final : public IFaceDetector {
public:
    FaceDetectorYoloV5FaceRknn(std::string rknn_path,
                               int in_w, int in_h,
                               float conf_th, float nms_th,
                               bool swapRB)
        : rknn_path_(std::move(rknn_path)),
          in_w_(in_w), in_h_(in_h),
          conf_th_(conf_th), nms_th_(nms_th),
          swapRB_(swapRB) {}

    const char* name() const override { return "yolov5face_rknn"; }

    /* 把模型从硬盘读到内存，让 NPU 准备好，同时确认一下模型到底长什么样 */
    bool init() override {
#if !DMS_USE_RKNN
        std::fprintf(stderr,
                     "[backend] yolov5face_rknn requested but DMS_USE_RKNN is OFF. Rebuild with -DDMS_USE_RKNN=ON\n");
        return false;
#else
        if (rknn_path_.empty()) {
            std::fprintf(stderr, "[backend] DMS_FACE_RKNN is empty\n");
            return false;
        }
        /* 加载模型并查询输入输出信息 */
        if (!runner_.init_from_file(rknn_path_) || !runner_.query_io()) {
            std::fprintf(stderr, "[backend] yolov5face_rknn init failed: %s\n", rknn_path_.c_str());
            return false;
        }
        runner_.dump_tensor_info("face");

        // 预留容量：减少第一次运行的扩容
        // 640*640*3 = 1,228,800 bytes (uint8). float32 约 4 倍。
        in_bytes_.reserve((size_t)in_w_ * (size_t)in_h_ * 3);

        // outputs 数量固定，先 reserve，避免每帧扩容
        outs_.reserve(4);

        // boxes/scores 也做下 reserve（大致估计）
        boxes_.reserve(512);
        scores_.reserve(512);
        idxs_.reserve(256);

        return true;
#endif
    }

    bool detect_best(const cv::Mat& bgr, cv::Rect& out_face) override {
#if !DMS_USE_RKNN
        (void)bgr; (void)out_face;
        return false;
#else
        if (!runner_.is_ok() || bgr.empty()) return false;

        /* 保持比例缩放，两边留黑边 (Pad) */
        float scale = 1.0f;
        int pad_w = 0, pad_h = 0;
        letterbox_reuse(bgr, input_, tmp_resized_, in_w_, in_h_, scale, pad_w, pad_h);

        /* 格式转换 (HWC->CHW / 归一化) */
        prepare_input_tensor(input_, swapRB_, runner_.input_attr(), in_bytes_);

        /* 推理,调用runner_.run 让 NPU 计算,这一行执行完,outs 里就装满了模型吐出来的原始数字 */
        if (!runner_.run(in_bytes_.data(), in_bytes_.size(), outs_) || outs_.empty()) return false;

        /* 防御性编程,检查数据类型是不是float;检查数据长度 */
        const auto& o0 = outs_[0];
        if (!o0.is_float || o0.size < sizeof(float) * 16) {
            std::fprintf(stderr, "[backend] yolov5face_rknn: output not float32, cannot decode\n");
            return false;
        }

        /*
            解码
            假设 stride = 16，意味着每一行有 16 个数，[cx, cy, w, h, obj, ..., cls]
            数据结构:
                0-3 (cx, cy, w, h): 预测框的中心点坐标和宽高（相对于 640x640 图片的比例或像素值）
                4 (obj): 物体置信度。代表“这个框里有没有东西”
                5-14: (YOLOv5-Face 特有的) 5个关键点的坐标（眼睛鼻子嘴巴）
                15 (cls): 类别置信度。代表“这个东西是人脸的概率”
        */
        const float* p = reinterpret_cast<const float*>(o0.data);
        const int total_floats = (int)(o0.size / sizeof(float));
        const int stride = 16;
        const int rows = total_floats / stride;

        boxes_.clear();
        scores_.clear();
        idxs_.clear();
        boxes_.reserve((size_t)rows / 10);
        scores_.reserve((size_t)rows / 10);

        for (int i = 0; i < rows; ++i) {
            const float* r = p + i * stride;
            const float cx = r[0];
            const float cy = r[1];
            const float w  = r[2];
            const float h  = r[3];
            const float obj = r[4];
            const float cls = r[15];
            const float score = obj * cls;
            if (score < conf_th_) continue;

            /* 坐标还原，把 640x640 图上的框，映射回原图 */
            float x = cx - 0.5f * w;
            float y = cy - 0.5f * h;

            // map back to original image coords
            x = (x - pad_w) / scale;
            y = (y - pad_h) / scale;
            float ww = w / scale;
            float hh = h / scale;

            int left   = (int)std::round(x);
            int top    = (int)std::round(y);
            int right  = (int)std::round(x + ww);
            int bottom = (int)std::round(y + hh);

            left   = clampi(left,   0, bgr.cols - 1);
            top    = clampi(top,    0, bgr.rows - 1);
            right  = clampi(right,  0, bgr.cols - 1);
            bottom = clampi(bottom, 0, bgr.rows - 1);

            const int bw = std::max(0, right - left);
            const int bh = std::max(0, bottom - top);
            if (bw <= 0 || bh <= 0) continue;

            boxes_.emplace_back(left, top, bw, bh);
            scores_.push_back(score);
        }

        if (boxes_.empty()) return false;

        /* 非极大值抑制 */
        cv::dnn::NMSBoxes(boxes_, scores_, conf_th_, nms_th_, idxs_);
        if (idxs_.empty()) return false;

        /* 选出最好的一个框 */
        int best = idxs_[0];
        for (int id : idxs_) {
            if (scores_[(size_t)id] > scores_[(size_t)best]) best = id;
        }
        out_face = boxes_[(size_t)best];
        return true;
#endif
    }

private:
    std::string rknn_path_;
    int in_w_ = 640;
    int in_h_ = 640;
    float conf_th_ = 0.5f;
    float nms_th_ = 0.4f;
    bool swapRB_ = true;

#if DMS_USE_RKNN
    RknnRunner runner_;

     // ---- reuse buffers to avoid per-frame allocations ----
    cv::Mat input_;        // letterboxed input (in_h_ x in_w_)
    cv::Mat tmp_resized_;  // temp resized in letterbox
    std::vector<uint8_t> in_bytes_;
    std::vector<RknnRunner::Output> outs_;

    std::vector<cv::Rect> boxes_;
    std::vector<float> scores_;
    std::vector<int> idxs_;
#endif
};

// --------------------------- Landmarker (RKNN) ---------------------------
/*
    输入: 原始大图 + 人脸框 (cv::Rect face)。
    抠图 (Crop): cv::Mat roi = bgr(face)，只把人脸部分切下来。
    缩放: 缩放到小尺寸（比如 112x112）。
    推理: NPU 计算。
    坐标还原:
        模型输出的是相对于 112x112 小图的坐标（比如 0.5, 0.5 表示在中心）。
        代码需要把它换算回原始大图的坐标：大图X = 人脸框X + (0.5 * 人脸宽)。
*/
class LandmarkerRknn final : public ILandmarker {
public:
    LandmarkerRknn(std::string rknn_path, int in_w, int in_h, bool swapRB)
        : rknn_path_(std::move(rknn_path)), in_w_(in_w), in_h_(in_h), swapRB_(swapRB) {}

    const char* name() const override { return "landmark_rknn"; }

    bool init() override {
#if !DMS_USE_RKNN
        std::fprintf(stderr,
                     "[backend] landmark_rknn requested but DMS_USE_RKNN is OFF. Rebuild with -DDMS_USE_RKNN=ON\n");
        return false;
#else
        if (rknn_path_.empty()) {
            std::fprintf(stderr, "[backend] DMS_LM_RKNN is empty\n");
            return false;
        }
        if (!runner_.init_from_file(rknn_path_) || !runner_.query_io()) {
            std::fprintf(stderr, "[backend] landmark_rknn init failed: %s\n", rknn_path_.c_str());
            return false;
        }
        runner_.dump_tensor_info("landmark");

        in_bytes_.reserve((size_t)in_w_ * (size_t)in_h_ * 3);
        outs_.reserve(2);

        return true;
#endif
    }

    bool infer(const cv::Mat& bgr, const cv::Rect& face, std::vector<cv::Point2f>& pts) override {
#if !DMS_USE_RKNN
        (void)bgr; (void)face; (void)pts;
        return false;
#else
        pts.clear();
        if (!runner_.is_ok() || bgr.empty()) return false;
        if (face.width <= 0 || face.height <= 0) return false;
        if (face.x < 0 || face.y < 0 || face.x + face.width > bgr.cols || face.y + face.height > bgr.rows) return false;

        /*
            抠图(ROI)
            这里直接使用了暴力缩放（拉伸），而不是 letterbox（留黑边）。
            原因: 关键点模型通常对轻微的变形不敏感，而且人脸框一般本身就是接近正方形的。
        */
        cv::Mat roi = bgr(face);
        resized_.create(in_h_, in_w_, roi.type());
        cv::resize(roi, resized_, cv::Size(in_w_, in_h_));

        /* 把准备好的小脸图片 (resized)，转换成 NPU 能读懂的字节流 (in_bytes) */
        prepare_input_tensor(resized_, swapRB_, runner_.input_attr(), in_bytes_);

        /* 运行模型 */
        if (!runner_.run(in_bytes_.data(), in_bytes_.size(), outs_) || outs_.empty()) return false;


        /* 检查第0个结果（关键点模型通常只有一个输出） */
        const auto& o0 = outs_[0];
        /* 如果不是浮点数，或者数据太少（连2个float都没有），说明出问题了 */
        if (!o0.is_float || o0.size < sizeof(float) * 2) {
            std::fprintf(stderr, "[backend] landmark_rknn: output not float32, cannot decode\n");
            return false;
        }

        /* 把字节看成float */
        const float* p = reinterpret_cast<const float*>(o0.data);
        /* 算算一共有多少个数 */
        const int total = (int)(o0.size / sizeof(float));
        /* 算算一共有多少个点 (N) */
        const int N = total / 2;
        if (N <= 0) return false;
        pts.resize((size_t)N);

        /*
            智能坐标解析
            AI输出的坐标格式是不统一的，有的模型输出 0.0~1.0，有的输出 -1.0~1.0。
            这段代码写了一个自适应逻辑来猜模型到底用的是哪种格式。
        */
        /*
            1.先遍历所有输出，找出最大值和最小值
        */
        float minv = 1e9f, maxv = -1e9f;
        for (int i = 0; i < N * 2; ++i) {
            minv = std::min(minv, p[i]);
            maxv = std::max(maxv, p[i]);
        }

        const float w = (float)face.width;
        const float h = (float)face.height;

        for (int i = 0; i < N; ++i) {
            float x = p[i * 2 + 0];
            float y = p[i * 2 + 1];

            if (minv >= -0.01f && maxv <= 1.5f) {
                /* 归一化坐标 [0, 1], 0.0 是左上角，1.0 是右下角 */
                x *= w; // 乘以人脸宽,还原成像素
                y *= h;
            } else if (minv >= -1.5f && maxv <= 1.5f) {
                /* 中心归一化坐标 [-1, 1], -1.0 是左/上，0.0 是中心，1.0 是右/下 */
                x = (x + 1.f) * 0.5f * w;
                y = (y + 1.f) * 0.5f * h;
            } else {
                /* 绝对像素坐标,直接输出了 0~112 的像素值，不需要转换 */
            }

            /* 还原全局坐标,原图坐标 = 人脸框左上角 + 抠图内的相对坐标 */
            pts[(size_t)i] = cv::Point2f(face.x + x, face.y + y);
        }

        return true;
#endif
    }

private:
    std::string rknn_path_;
    int in_w_ = 112;
    int in_h_ = 112;
    bool swapRB_ = true;

#if DMS_USE_RKNN
    RknnRunner runner_;

    cv::Mat resized_;
    std::vector<uint8_t> in_bytes_;
    std::vector<RknnRunner::Output> outs_;
#endif
};

// --------------------------- RKNN backend creators ---------------------------

std::unique_ptr<IFaceDetector> create_face_detector_rknn_from_env() {
    const std::string rknn = dms_env::env_str("DMS_FACE_RKNN", "");
    if (rknn.empty()) {
        std::fprintf(stderr, "[backend] DMS_FACE_RKNN is empty (rknn backend)\n");
        return nullptr;
    }

    const int in_w = dms_env::env_int("DMS_FACE_W", 640);
    const int in_h = dms_env::env_int("DMS_FACE_H", 640);
    const float conf = (float)dms_env::env_double("DMS_FACE_CONF", 0.5);
    const float nms  = (float)dms_env::env_double("DMS_FACE_NMS", 0.4);
    const bool swapRB = dms_env::env_int("DMS_FACE_SWAPRB", 1) != 0;

    return std::unique_ptr<IFaceDetector>(new FaceDetectorYoloV5FaceRknn(rknn, in_w, in_h, conf, nms, swapRB));
}

std::unique_ptr<ILandmarker> create_landmarker_rknn_from_env() {
    const std::string rknn = dms_env::env_str("DMS_LM_RKNN", "");
    if (rknn.empty()) {
        std::fprintf(stderr, "[backend] DMS_LM_RKNN is empty (rknn backend)\n");
        return nullptr;
    }

    const int in_w = dms_env::env_int("DMS_LM_IN_W", 112);
    const int in_h = dms_env::env_int("DMS_LM_IN_H", 112);
    const bool swapRB = dms_env::env_int("DMS_LM_SWAPRB", 1) != 0;

    return std::unique_ptr<ILandmarker>(new LandmarkerRknn(rknn, in_w, in_h, swapRB));
}
