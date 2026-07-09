#pragma once
#include <cstdint>
#include <string>

// 上游输出给 pipeline 的统一“信号”
struct UpstreamSignals {
    int64_t ts_ms = 0;

    int face_mode = -1; // -1 auto / 0 force no / 1 force yes

    // 最核心三信号：给 FatigueEngine 用
    bool face_present = false;
    bool eye_closed   = false;
    bool mouth_open   = false;

    // 可选：real 模式下的指标（用于 overlay/debug）
    float ear = -1.f;
    float mar = -1.f;

    // 可选：性能统计（用于 overlay/debug）
    float face_det_ms = -1.f;
    float lm_ms       = -1.f;
    float total_ms    = -1.f;
    float fps         = -1.f;

    // provider 可能请求 reset（比如按下 r）
    bool request_reset = false;

    // provider 名字（用于 overlay）
    const char* mode_name = "MOCK";

    // 可选：debug 文本（短）
    std::string debug;
};

// face override：-1 自动 / 0 强制无脸 / 1 强制有脸
inline bool apply_face_mode(bool detected, int face_mode) {
    if (face_mode == 0) return false;
    if (face_mode == 1) return true;
    return detected;
}
