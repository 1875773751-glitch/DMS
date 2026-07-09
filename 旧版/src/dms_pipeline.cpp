#include "dms_pipeline.h"
#include <cstdio>

// 选择具体 provider
#include "upstream_mock.h"
#include "upstream_real.h"

/* 通过环境变量设置使用mock还是real */

/*
    通过配置环境变量中的 DMS_UPSTREAM 来选择使用mock 还是 real 
*/

//对数据生产者 IUpstreamProvider 这个类进行初始化
bool DmsPipeline::init(const DmsConfig& cfg) {
    deinit();                   // 反初始化,确保清理之前的状态
    cfg_ = cfg;                 // 保存配置到成员函数
    engine_.reset();            // 重置疲劳引擎状态
    cooldown_until_ms_ = 0;     // 重置报警冷却时间

    // 选择 provider  父类指针指向子类对象 实现多态
    if (cfg_.upstream_real) {
        /*
            new UpstreamReal() 做了三件事：
                1. 在堆内存中分配空间给 UpstreamReal 对象
                2. 调用 UpstreamReal 的构造函数
                3. 返回指向该对象的指针（UpstreamReal* 类型）
            reset() 是 unique_ptr 的方法,等价于：
                1. 如果provider_已经有对象：先删除旧对象
                2. 接管新对象的所有权
                3. 指向新对象
        */
        provider_.reset(new UpstreamReal());    // 创建提供者
        mock_need_detector_ = false;
        std::fprintf(stderr, "[pipeline] provider=REAL\n");
    } else {
        provider_.reset(new UpstreamMock());
        mock_need_detector_ = true;
        std::fprintf(stderr, "[pipeline] provider=MOCK\n");
    }

    /* 初始化提供者 */
    if (!provider_->init(cfg_)) {
        std::fprintf(stderr, "[pipeline] provider init failed\n");
        return false;
    }

    /* mock模式初始化detector */ 
    if (mock_need_detector_) {
        if (detector_init(cfg_.model_path.c_str()) < 0) {
            std::fprintf(stderr, "[pipeline] detector_init failed: %s\n", cfg_.model_path.c_str());
            return false;
        }
    }

    inited_ = true; // 标记为已初始化
    return true;
}

void DmsPipeline::deinit() {
    if (!inited_) return;
    if (provider_) {
        provider_->deinit();    // 通过指针访问成员
        provider_.reset();      // 通过对象访问成员
    }
    inited_ = false;
}


/*
    处理单帧图像，执行完整的DMS处理流程
    frame_bgr - BGR格式的输入图像帧
    key - 键盘输入，用于交互控制
    now_ms - 当前时间戳（毫秒）
    io - 平台IO接口指针，用于系统交互
*/
void DmsPipeline::process(cv::Mat& frame_bgr, int key, int64_t now_ms, PlatformIO* io) {
    if (!inited_ || frame_bgr.empty()) return;

    // mock：这里用 detector 决定 detected_face（给 provider 或 pipeline 用都行）
    bool detected_face = true; // 默认检测到人脸
    if (mock_need_detector_) {
        detect_result_group_t group{}; // 创建检测结果组
        if (detector_detect(frame_bgr, group) >= 0) {
            detected_face = (group.count > 0);
        } else {
            detected_face = false;
        }
        // 你也可以在这里画框（mock 专用）
    }

    // 让 provider 生成信号 还记录了按键状态 在下面进行处理（reset请求）
    UpstreamSignals sig = provider_->update(frame_bgr, key, now_ms);

    // 如果你希望 mock 用 detector 结果，而不是 provider 自己假定：
    // 方案A：把 detected_face 作为参数传进 provider->update（改接口）
    // 方案B：在这里覆盖 sig.face_present（只改数据，不耦合逻辑）
    if (mock_need_detector_) {
        // mock 下用 detector 决定 face_present（建议）
        sig.face_present = apply_face_mode(detected_face, sig.face_mode);
    }

    // reset 请求（provider 和 engine 各 reset 自己）
    if (sig.request_reset) {
        engine_.reset();
        provider_->reset_state();
    }

    // 送入 engine
    FatigueInput in{};
    in.ts_ms = now_ms;
    in.face_present = sig.face_present;
    in.eye_closed = sig.eye_closed;
    in.mouth_open = sig.mouth_open;

    FatigueOutput out = engine_.update(in);

    // 冷却报警
    if (out.state == DROWSY && out.state_changed && now_ms >= cooldown_until_ms_) {
        if (io) io->sendDmsWarning(); //就这里用到了can总线?
        cooldown_until_ms_ = now_ms + (int64_t)cfg_.cooldown_ms;//更新冷却时间
    }

    // 统一 overlay（如果你想把 out 也画出来，可以在这里画）
    if (cfg_.gui) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "ENGINE state=%d score=%.2f perclos=%.2f yawn60=%d",
                      (int)out.state, out.score, out.perclos_60s, out.yawn_60s);
        cv::putText(frame_bgr, buf, cv::Point(10, frame_bgr.rows - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,255), 2);
    }
}
