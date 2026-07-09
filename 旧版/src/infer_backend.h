#pragma once

#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

// NOTE:
// 这层接口的目的：把“业务逻辑(UpstreamReal)”与“推理实现(OpenCV DNN / RKNN / Cascade)”解耦。
// 以后你要切 RKNN，只需要新增/替换 backend 实现文件，不动 UpstreamReal 的状态机/阈值/绘制逻辑。
/*
    个人理解:
        1.定义抽象接口,制作模板,要求之后实现的具体类是符合模板规范的
        2.具体类继承抽象接口,设计自己这个后端具体的实现方法和流程
        3.工厂函数确定使用哪个具体类来处理业务方请求的服务,起到调度的作用
*/

// --------------------------- Face detector ---------------------------

/* 定义一个抽象基类: 人脸检测器接口 */
class IFaceDetector {
public:
    virtual ~IFaceDetector() = default;

    // 仅用于日志/调试
    virtual const char* name() const = 0;

    // 初始化（加载模型/资源）
    virtual bool init() = 0;

    // 输出“最佳人脸框”（UpstreamReal 只需要一个最大/最高分的人脸）
    virtual bool detect_best(const cv::Mat& bgr, cv::Rect& out_face) = 0;
};

// --------------------------- Landmarker ---------------------------

/* 用于人脸关键点检测 */
class ILandmarker {
public:
    virtual ~ILandmarker() = default;
    virtual const char* name() const = 0;
    virtual bool init() = 0;

    // 在原图坐标系输出关键点
    virtual bool infer(const cv::Mat& bgr, const cv::Rect& face, std::vector<cv::Point2f>& pts) = 0;
};

// --------------------------- Factory helpers ---------------------------

std::unique_ptr<IFaceDetector> create_face_detector_from_env();
std::unique_ptr<ILandmarker>  create_landmarker_from_env();
