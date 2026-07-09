#pragma once
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <memory>

#include "dms_config.h"
#include "upstream_provider.h"   // IUpstreamProvider + UpstreamSignals

#include "infer_backend.h"

/* 定义UpstreamReal类，继承自IUpstreamProvider接口，final关键字表示该类不能被其他类继承 */
class UpstreamReal final : public IUpstreamProvider {
public:
    bool init(const DmsConfig& cfg) override; // override关键字：显式表示重写基类虚函数
    void deinit() override;

    UpstreamSignals update(cv::Mat& frame_bgr, int key, int64_t now_ms) override;
    void reset_state() override;

private:
    DmsConfig cfg_{};

    // ---------------- 推理后端（可切换：opencv/cascade/rknn） ----------------
    std::unique_ptr<IFaceDetector> face_det_;
    std::unique_ptr<ILandmarker>   landmarker_;

    // 人脸跟踪相关
    int   face_interval_ms_ = 0;    // 人脸检测间隔时间（ms），0表示每帧都检测
    int   face_max_lost_    = 0;    // 最大丢失次数：0表示不保持，>0时在连续N帧未检测到人脸时仍保持
    float face_smooth_      = 0.0f; // 人脸框平滑系数：0表示不平滑，(0,1)表示EMA平滑
    int   face_lost_cnt_    = 0;    // 当前连续丢失检测的次数
    int64_t face_last_det_ms_ = 0;  // 上次进行人脸检测的时间戳（毫秒）
    bool  face_track_ok_    = false;// 标记当前是否有有效的人脸跟踪
    cv::Rect2f face_track_rc_;      // 当前跟踪的人脸矩形框（浮点坐标）

    // 98点嘴部索引范围（可通过 env 改）
    int mouth_start_ = 76;  // 嘴部关键点起始索引（76）
    int mouth_end_   = 95;  // 嘴部关键点结束索引（95）

    // overlay 控制
    bool show_help_ = true;     // 是否在画面上显示帮助信息
    bool show_indices_ = false; // 是否显示关键点索引数字
    bool show_perf_ = false;    // 是否显示性能信息（fps/latency）

    // 简单 FPS 统计（滑动/周期更新）
    int   fps_frames_ = 0;
    int64_t fps_t0_ms_ = 0;
    float fps_value_ = -1.f;

    // state (hysteresis)
    bool eye_closed_ = false;   // 眼睛闭合状态标记
    bool mouth_open_ = false;   // 嘴巴张开状态标记

    // smoothing
    float ear_ema_ = -1.f;      // EAR（眼睛纵横比）的EMA值，-1表示未初始化
    float mar_ema_ = -1.f;      // MAR（嘴巴纵横比）的EMA值，-1表示未初始化
    float ema_alpha_ = 0.2f;    // EMA平滑系数：0.2，值越大对新数据越敏感

    // thresholds
    float ear_th_close_ = 0.22f;    // 眼睛闭合阈值：EAR低于0.22认为闭眼
    float ear_th_open_  = 0.25f;    // 眼睛睁开阈值：EAR高于0.25认为睁眼，两者之间保持原样
    float mar_th_open_  = 0.35f;    // 嘴巴张开阈值：MAR高于0.35认为张嘴
    float mar_th_close_ = 0.30f;    // 嘴巴闭合阈值：MAR低于0.30认为闭嘴，两者之间保持原样

private:
    /* 处理键盘输入的内部函数 */
    void handle_key(int key, UpstreamSignals& out);

    /*
        人脸检测主函数
        bgr: 输入图像
        now_ms: 当前时间
        out_face: 输出检测到的人脸矩形
        返回bool：是否检测到人脸
    */
    bool detect_face(const cv::Mat& bgr, int64_t now_ms, cv::Rect& out_face);

    /*
        计算EAR和MAR值（基于98点模型）
        pts: 关键点坐标
        ear: 输出的眼睛纵横比
        mar: 输出的嘴巴纵横比
        返回bool：是否成功计算
    */
    bool compute_ear_mar(const std::vector<cv::Point2f>& pts, float& ear, float& mar);

    /*
        在图像上绘制检测结果的覆盖层
        img: 要绘制的图像（会被修改）
        sig: 要显示的信号数据
    */
    void draw_overlay(cv::Mat& img, const UpstreamSignals& sig);
};
