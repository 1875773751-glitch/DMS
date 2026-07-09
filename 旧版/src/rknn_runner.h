#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifndef DMS_USE_RKNN
#define DMS_USE_RKNN 0
#endif

/* 跨平台编译控制 */
#if DMS_USE_RKNN
#include "rknn_api.h"
#endif

class RknnRunner {
public:
    RknnRunner();
    ~RknnRunner();

    /* 禁止拷贝操作 */
    RknnRunner(const RknnRunner&) = delete;
    RknnRunner& operator=(const RknnRunner&) = delete;

    bool init_from_file(const std::string& path);
    void deinit();

    /* 状态查询,检查RKNN是否初始化成功 */
    bool is_ok() const { return ok_; }

    /* 查询模型的输入输出张量信息,必须在init成功后调用 */
    bool query_io();

    /* 调试输出,打印输入输出张量的详细信息,用于调试 */
    void dump_tensor_info(const char* tag) const;

    /* 输出结构体 */
    struct Output {
        const uint8_t* data = nullptr; // 数据指针
        size_t size = 0;               // 数据大小
#if DMS_USE_RKNN
        rknn_tensor_attr attr{};     // RKNN张量属性
#endif
        bool is_float = false;       // 是否为浮点数据
    };

    /*
        推理执行
            输入:使用 void* 是因为输入可能是图片（uint8）、音频（float）或其他数据，通用性最强
            输出:推理结果打包成了一个结构体数组返回给调用者    
    */
    bool run(const void* input_ptr, size_t input_size_bytes, std::vector<Output>& outputs);

#if DMS_USE_RKNN
    /* 属性获取函数,获取模型输入输出的详细信息 */
    const rknn_tensor_attr& input_attr() const { return input_attr_; }
    const std::vector<rknn_tensor_attr>& output_attrs() const { return output_attrs_; }
    int input_num() const { return input_num_; }
    int output_num() const { return output_num_; }
#endif

private:
    bool ok_ = false;   // RKNN状态标志
    std::string path_;  // RKNN模型文件路径

#if DMS_USE_RKNN
    rknn_context ctx_ = 0;  // RKNN上下文句柄
    int input_num_ = 0;     // 输入张量数量
    int output_num_ = 0;    // 输出张量数量
    rknn_tensor_attr input_attr_{}; // 输入张量属性数组
    std::vector<rknn_tensor_attr> output_attrs_{};  // 输出张量属性数组

    bool want_float_outputs_ = true;   // keep same behavior as your old code (want_float=1)
    bool outputs_prepared_ = false;

    std::vector<std::vector<uint8_t>> out_bufs_; // 避免每次推理都 malloc 新内存,这个类在内部预先分配好了输出缓存区
    std::vector<rknn_output> out_descs_;          // passed to rknn_outputs_get

    bool prepare_output_buffers(bool want_float);

    static const char* tensor_type_str(int t);
    static const char* tensor_fmt_str(int f);
    static const char* tensor_qnt_str(int q);

    static size_t tensor_numel(const rknn_tensor_attr& a);
    static size_t type_bytes(rknn_tensor_type t);
    static size_t expected_output_bytes(const rknn_tensor_attr& a, bool want_float);
#endif
};
