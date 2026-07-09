#pragma once

#include <opencv2/opencv.hpp>
#include <string>

#include "dms_config.h"
#include "rtsp_streamer.h"

// 平台相关 IO：GUI / 录像 / CAN
// 目标：让推理/业务代码不 include linux/can、socket 等平台头文件。
class PlatformIO {
public:
    PlatformIO() = default;
    ~PlatformIO();

    // 初始化所有平台相关的组件（可重复调用；第二次会先 deinit）
    bool init(const DmsConfig& cfg);
    void deinit();

    // GUI：返回 key（0~255），没按键返回 -1；headless 直接 -1
    int show(const cv::Mat& bgr);

    // 视频输出：如果 cfg.out_video 为空则什么都不做
    void writeVideo(const cv::Mat& bgr);
    void pushRtsp(const cv::Mat& bgr);

    // CAN：发送一次疲劳报警（如果 CAN 不可用则什么都不做）
    void sendDmsWarning();

    // 检查CAN总线是否正常
    bool can_ok() const { return can_fd_ >= 0; }

private:
    DmsConfig cfg_{};

    // GUI
    bool gui_inited_ = false;   //是否执行过gui初始化
    bool gui_ok_ = false;       //gui时候真正的可用

    // VideoWriter
    cv::VideoWriter writer_;        //OpenCV 录像工具本体
    bool writer_inited_ = false;    //录像功能是否初始化完成
    cv::Size writer_size_;          //视频的分辨率 宽×高

    RtspStreamer rtsp_;

    // CAN
    int can_fd_ = -1;               //Linux CAN 硬件标识
};
