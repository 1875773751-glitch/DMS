#include "rtsp_streamer.h"

#include <cstdio>
#include <sstream>

RtspStreamer::~RtspStreamer() {
    deinit();
}

bool RtspStreamer::init(const DmsConfig& cfg) {
    deinit();
    cfg_ = cfg;

    enabled_ = cfg_.rtsp_enable && !cfg_.rtsp_url.empty();
    if (!enabled_) {
        if (cfg_.rtsp_enable && cfg_.rtsp_url.empty()) {
            std::fprintf(stderr, "[rtsp] disabled: DMS_RTSP_URL is empty\n");
        }
        return true;
    }

    running_ = true;
    worker_ = std::thread(&RtspStreamer::workerLoop, this);
    std::fprintf(stderr, "[rtsp] enabled: url=%s encoder=%s bitrate=%d\n",
                 cfg_.rtsp_url.c_str(), cfg_.rtsp_encoder.c_str(), cfg_.rtsp_bitrate);
    return true;
}

void RtspStreamer::deinit() {
    running_ = false;
    cond_.notify_all();

    if (worker_.joinable()) {
        worker_.join();
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
    }

    closeWriter();
    enabled_ = false;
}

void RtspStreamer::pushFrame(const cv::Mat& bgr) {
    if (!enabled_ || !running_ || bgr.empty()) return;

    std::lock_guard<std::mutex> lock(mutex_);
    while (queue_.size() >= kMaxQueue) {
        queue_.pop_front();
    }
    queue_.push_back(bgr.clone());
    cond_.notify_one();
}

void RtspStreamer::workerLoop() {
    while (running_) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cond_.wait(lock, [this] { return !running_ || !queue_.empty(); });
            if (!running_ && queue_.empty()) break;
            frame = queue_.front();
            queue_.pop_front();
        }

        if (frame.empty()) continue;

        if (cfg_.rtsp_width > 0 && cfg_.rtsp_height > 0 &&
            (frame.cols != cfg_.rtsp_width || frame.rows != cfg_.rtsp_height)) {
            cv::resize(frame, frame, cv::Size(cfg_.rtsp_width, cfg_.rtsp_height));
        }

        if (!ensureWriter(frame.size())) {
            continue;
        }

        try {
            writer_.write(frame);
        } catch (const cv::Exception& e) {
            std::fprintf(stderr, "[rtsp] write failed: %s\n", e.what());
            closeWriter();
        }
    }
}

bool RtspStreamer::ensureWriter(const cv::Size& size) {
    if (writer_opened_ && writer_size_ == size) return true;

    closeWriter();

    const double fps = (cfg_.rtsp_fps > 1e-3) ? cfg_.rtsp_fps :
                       ((cfg_.out_fps > 1e-3) ? cfg_.out_fps : cfg_.nominal_fps);
    const std::string pipeline = buildPipeline();

    try {
        writer_.open(pipeline, cv::CAP_GSTREAMER, 0, fps, size, true);
    } catch (const cv::Exception& e) {
        std::fprintf(stderr, "[rtsp] open failed: %s\n", e.what());
        return false;
    }

    if (!writer_.isOpened()) {
        std::fprintf(stderr, "[rtsp] cannot open GStreamer pipeline:\n%s\n", pipeline.c_str());
        return false;
    }

    writer_opened_ = true;
    writer_size_ = size;
    std::fprintf(stderr, "[rtsp] streaming %dx%d %.2f fps to %s\n",
                 size.width, size.height, fps, cfg_.rtsp_url.c_str());
    return true;
}

void RtspStreamer::closeWriter() {
    if (writer_opened_) {
        writer_.release();
        writer_opened_ = false;
    }
    writer_size_ = cv::Size();
}

std::string RtspStreamer::buildPipeline() const {
    if (!cfg_.rtsp_pipeline.empty()) {
        return cfg_.rtsp_pipeline;
    }

    std::ostringstream ss;
    ss << "appsrc is-live=true block=false format=time do-timestamp=true "
       << "! queue leaky=downstream max-size-buffers=2 "
       << "! videoconvert "
       << "! video/x-raw,format=NV12 ";

    if (cfg_.rtsp_encoder == "x264enc") {
        const int bitrate_kbps = cfg_.rtsp_bitrate > 0 ? cfg_.rtsp_bitrate / 1000 : 2000;
        ss << "! x264enc tune=zerolatency speed-preset=ultrafast bitrate="
           << bitrate_kbps << " key-int-max=30 ";
    } else {
        ss << "! " << cfg_.rtsp_encoder << " bps=" << cfg_.rtsp_bitrate << " ";
    }

    ss
       << "! h264parse config-interval=1 "
       << "! rtspclientsink location=" << cfg_.rtsp_url << " protocols=tcp";
    return ss.str();
}
