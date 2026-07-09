#include "upstream_mock.h"
#include <cstdio>

bool UpstreamMock::init(const DmsConfig& cfg) {
    cfg_ = cfg;
    reset_state();
    return true;
}

void UpstreamMock::deinit() {}

void UpstreamMock::reset_state() {
    face_mode_ = -1;
    eye_closed_ = false;
    mouth_until_ms_ = 0;
    mouth_latch_ = false;
    show_help_ = true;
}

void UpstreamMock::handle_key(int key, int64_t now_ms, UpstreamSignals& out) {
    if (key < 0) return;

    if (key == 'h' || key == 'H') show_help_ = !show_help_;

    if (key == 'f' || key == 'F') {
        if (face_mode_ == -1) face_mode_ = 1;
        else if (face_mode_ == 1) face_mode_ = 0;
        else face_mode_ = -1;
    }

    // 眼睛
    if (key == 'c' || key == 'C') eye_closed_ = !eye_closed_;
    if (key == 'o' || key == 'O') eye_closed_ = false;
    if (key == 'e' || key == 'E') eye_closed_ = true;

    // 嘴：y=哈欠脉冲 1.2s，m=锁存 toggle
    if (key == 'y' || key == 'Y') {
        mouth_until_ms_ = now_ms + 1200;
    }
    if (key == 'm' || key == 'M') {
        mouth_latch_ = !mouth_latch_;
        if (mouth_latch_) mouth_until_ms_ = 0; // 锁存优先时取消脉冲
    }

    // reset 请求（由 pipeline 同时 reset engine）
    if (key == 'r' || key == 'R') {
        out.request_reset = true;
    }
}

void UpstreamMock::update_mouth(int64_t now_ms, UpstreamSignals& out) {
    bool open = false;
    if (mouth_until_ms_ > 0 && now_ms < mouth_until_ms_) open = true;
    else if (mouth_until_ms_ > 0 && now_ms >= mouth_until_ms_) mouth_until_ms_ = 0;

    if (!open) open = mouth_latch_;
    out.mouth_open = open;
}

void UpstreamMock::draw_overlay(cv::Mat& img, const UpstreamSignals& sig) {
    if (!cfg_.gui) return; // headless 或不显示就不画，省CPU（你也可以改成总画）
    int y = 24;

    auto put = [&](const std::string& s){
        cv::putText(img, s, cv::Point(10, y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0,255,255), 2);
        y += 22;
    };

    put(std::string("MOCK  face=") + (sig.face_present?"1":"0") +
        " eye=" + (sig.eye_closed?"1":"0") +
        " mouth=" + (sig.mouth_open?"1":"0") +
        " face_mode=" + std::to_string(face_mode_));

    if (show_help_) {
        put("Keys: [h]help [r]reset [f]face_mode [-1/1/0] [c/e/o]eye [y]yawn [m]mouth latch");
    }
}

UpstreamSignals UpstreamMock::update(cv::Mat& frame_bgr, int key, int64_t now_ms) {
    (void)frame_bgr;
    UpstreamSignals out;
    out.ts_ms = now_ms;
    out.mode_name = "MOCK";
    out.face_mode = face_mode_;

    // 先处理按键（可能触发 reset / 状态变化）
    handle_key(key, now_ms, out);

    // mock 模式默认“检测到人脸”为 true（你也可以让 pipeline 传入 detector 结果，这里做 apply_face_mode）
    bool detected_face = true;
    out.face_present = apply_face_mode(detected_face, face_mode_);
    out.eye_closed = eye_closed_;
    update_mouth(now_ms, out);

    // 可选 overlay
    draw_overlay(frame_bgr, out);
    return out;
}
