#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/opencv.hpp>

#include "dms_config.h"

class RtspStreamer {
public:
    RtspStreamer() = default;
    ~RtspStreamer();

    bool init(const DmsConfig& cfg);
    void deinit();
    void pushFrame(const cv::Mat& bgr);
    bool enabled() const { return enabled_; }

private:
    void workerLoop();
    bool ensureWriter(const cv::Size& size);
    void closeWriter();
    std::string buildPipeline() const;

    DmsConfig cfg_{};
    std::atomic<bool> enabled_{false};
    std::atomic<bool> running_{false};
    std::thread worker_;

    std::mutex mutex_;
    std::condition_variable cond_;
    std::deque<cv::Mat> queue_;
    static constexpr size_t kMaxQueue = 3;

    cv::VideoWriter writer_;
    bool writer_opened_ = false;
    cv::Size writer_size_;
};
