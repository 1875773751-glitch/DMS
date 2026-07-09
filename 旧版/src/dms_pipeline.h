#pragma once
#include <memory>
#include <opencv2/opencv.hpp>
#include <cstdint>

#include "dms_config.h"
#include "platform_io.h"
#include "fatigue_engine.h"
#include "upstream_provider.h"

// 如果你 mock 还要 detector：可以在 pipeline 里用 detector（mock 依赖 detector，real 不依赖）
#include "detector.h"


/*
    DmsPipeline做为整个DMS的编排层。负责调用IUpstreamProvider生成同一的UpstreamSignals，
    再将核心信号送入FatigueEngine状态机进行疲劳判定，最后根据结果触发PlatformIO告警和Overlay显示，
    实现算法和业务层的解耦。
*/

class DmsPipeline {
public:
    bool init(const DmsConfig& cfg);
    void deinit();
    void process(cv::Mat& frame_bgr, int key, int64_t now_ms, PlatformIO* io);

private:
    DmsConfig cfg_{};
    bool inited_ = false;

    /*
        1. provider_ 是一个智能指针
        2. 它指向的类型是 IUpstreamProvider（接口/基类）
        3. 使用 unique_ptr 表示独占所有权（自动管理内存）
    */
    std::unique_ptr<IUpstreamProvider> provider_;
    FatigueEngine engine_;

    int64_t cooldown_until_ms_ = 0;

    // mock 用：人/脸检测
    bool mock_need_detector_ = false;
};
