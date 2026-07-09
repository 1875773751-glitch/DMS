#pragma once
#include <opencv2/opencv.hpp>
#include <cstdint>

#include "dms_config.h"
#include "upstream_signals.h"

// 上游提供者接口：mock/real 都实现这一套
/*
    让上层业务管理DmsPipeline 不用关心底层的数据来自mock还是real
*/
class IUpstreamProvider {
public:
    virtual ~IUpstreamProvider() {}

    virtual bool init(const DmsConfig& cfg) = 0;
    virtual void deinit() = 0;

    // 每帧更新：key 可忽略；frame_bgr 在 real 模式下可能会被用于画 landmarks 等
    virtual UpstreamSignals update(cv::Mat& frame_bgr, int key, int64_t now_ms) = 0;

    // provider 内部状态重置（与 engine reset 分开）
    virtual void reset_state() = 0;
};
