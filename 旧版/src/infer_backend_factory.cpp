#include "infer_backend.h"

#include "dms_config.h" // dms_env::env_* helpers

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string>

// Creator prototypes provided by backend implementation files.
std::unique_ptr<IFaceDetector> create_face_detector_opencv_from_env();
std::unique_ptr<ILandmarker>  create_landmarker_opencv_from_env();

std::unique_ptr<IFaceDetector> create_face_detector_rknn_from_env();
std::unique_ptr<ILandmarker>  create_landmarker_rknn_from_env();

/* 如果没有定义DMS_USE_RKNN，则定义为0（不使用RKNN） */
#ifndef DMS_USE_RKNN
#define DMS_USE_RKNN 0
#endif

/* 将字符串转换为小写 */
static std::string lower(std::string s) {
    /*
        std::transform(开始位置, 结束位置, 结果存放位置, 转换函数),lambda表达式: 具体的转换函数
        [](参数) { 函数体 }
        []: 捕获列表（这里为空，表示不捕获外部变量）
        (unsigned char c): 参数列表（接收一个字符）
        { return (char)std::tolower(c); }: 函数体（转为小写）

        假设 s = "HELLO",std::transform 会逐个处理每个字符：
        字符'H' -> lambda('H') -> tolower('H') -> 'h' -> 存回原位置 ... 以此类推
    */
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

// --------------------------- Factories (runtime selection) ---------------------------

std::unique_ptr<IFaceDetector> create_face_detector_from_env() {
    std::string backend = dms_env::env_str("DMS_FACE_BACKEND", "auto");
    backend = lower(backend);

    /* 获取模型路径 */
    const std::string onnx = dms_env::env_str("DMS_FACE_MODEL", "");
    const std::string cas  = dms_env::env_str("DMS_FACE_CASCADE", "");
    const std::string rknn = dms_env::env_str("DMS_FACE_RKNN", "");

    /*
        自动选择后端逻辑:
            1.有ONNX模型 → 用OpenCV DNN
            2.有级联分类器 → 用OpenCV Cascade
            3.有RKNN模型 → 用RKNN
            4.都没有 → 默认OpenCV
    */
    if (backend == "auto") {
        if (!onnx.empty()) backend = "opencv";
        else if (!cas.empty()) backend = "cascade";
        else if (!rknn.empty()) backend = "rknn";
        else backend = "opencv";
    }

    /* 如果编译时DMS_USE_RKNN=1: 创建RKNN检测器,如果未启用: 打印错误，尝试使用OpenCV作为后备 */
    if (backend == "rknn") {
#if DMS_USE_RKNN
        return create_face_detector_rknn_from_env();
#else
        std::fprintf(stderr,
                     "[backend] DMS_FACE_BACKEND=rknn but DMS_USE_RKNN=0. Fallback to opencv/cascade if configured.\n");
        if (!onnx.empty() || !cas.empty()) return create_face_detector_opencv_from_env();
        return create_face_detector_rknn_from_env(); // will be nullptr when DMS_USE_RKNN=0
#endif
    }

    /* 默认情况: 创建OpenCV检测器（处理OpenCV DNN、级联分类器等） */
    return create_face_detector_opencv_from_env();
}

std::unique_ptr<ILandmarker> create_landmarker_from_env() {
    std::string backend = dms_env::env_str("DMS_LM_BACKEND", "opencv");
    backend = lower(backend);

    const std::string onnx = dms_env::env_str("DMS_LM_MODEL", "");
    const std::string rknn = dms_env::env_str("DMS_LM_RKNN", "");

    if (backend == "rknn") {
#if DMS_USE_RKNN
        return create_landmarker_rknn_from_env();
#else
        std::fprintf(stderr,
                     "[backend] DMS_LM_BACKEND=rknn but DMS_USE_RKNN=0. Fallback to opencv if configured.\n");
        if (!onnx.empty()) return create_landmarker_opencv_from_env();
        return create_landmarker_rknn_from_env(); // will be nullptr when DMS_USE_RKNN=0
#endif
    }

    return create_landmarker_opencv_from_env();
}
