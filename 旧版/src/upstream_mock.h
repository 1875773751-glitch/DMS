#pragma once
#include "upstream_provider.h"

// Mock 上游：只靠键盘模拟 eye/mouth/face，不依赖 real 任何东西
class UpstreamMock final : public IUpstreamProvider {
public:
    bool init(const DmsConfig& cfg) override;
    void deinit() override;

    UpstreamSignals update(cv::Mat& frame_bgr, int key, int64_t now_ms) override;
    void reset_state() override;

private:
    DmsConfig cfg_{};

    // mock 状态
    int face_mode_ = -1;         // -1 auto / 0 force no / 1 force yes
    bool eye_closed_ = false;

    // 嘴：支持脉冲哈欠 + 锁存
    int64_t mouth_until_ms_ = 0;
    bool mouth_latch_ = false;

    // overlay 控制
    bool show_help_ = true;

    void handle_key(int key, int64_t now_ms, UpstreamSignals& out);
    void update_mouth(int64_t now_ms, UpstreamSignals& out);
    void draw_overlay(cv::Mat& img, const UpstreamSignals& sig);
};
