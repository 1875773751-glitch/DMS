#include "upstream_real.h"
#include "dms_config.h"

#include <cstdio>
#include <cmath>
#include <algorithm>
#include <chrono>

// ---- 数学辅助函数 ----
/*
    计算pts中索引a和b两个点之间的欧氏距离（两点的直线距离）
    inline:建议编译器进行函数内联优化,即将函数的代码直接"插入"到调用处,而不是进行常规的函数调用
    普通函数调用:1. 将参数压栈 2. 跳转到函数代码 3. 执行函数体 4. 返回值 5. 清理栈 6. 跳转回调用处
*/
static inline float dist2f(const std::vector<cv::Point2f>& pts, int a, int b) {
    const float dx = pts[a].x - pts[b].x;
    const float dy = pts[a].y - pts[b].y;
    return std::sqrt(dx * dx + dy * dy);
}

/*
    计算指数移动平均值(EMA),让数据变化更稳定
    prev：上一次的EMA值
    x：当前的新值
    alpha：平滑系数（0-1之间）,值越大对新数据越敏感

    意义:人脸检测中,单帧数据可能有噪声
        帧1: EAR=0.25（眼睛睁开）
        帧2: EAR=0.15（眨眼？还是误检测？）
        帧3: EAR=0.24（又睁开了）
        如果不平滑:帧2会误判为"眼睛闭合",状态频繁切换
*/
static inline float ema(float prev, float x, float alpha) {
    if (prev < 0.f) return x;
    return prev * (1.f - alpha) + x * alpha; // EMA计算公式：new_ema = old_ema * (1-alpha) + new_value * alpha
}

/* 将整数v限制在[lo, hi]范围内 */
static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
    线性插值（LERP）：在a和b之间按比例t进行插值
    动画平滑:从位置A移动到位置B的中间帧
*/
static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

/*
    对两个矩形进行线性插值，cv::Rect2f包含x,y,width,height
    在两个矩形之间平滑过渡
*/
static inline cv::Rect2f lerp_rect(const cv::Rect2f& a, const cv::Rect2f& b, float t) {
    return cv::Rect2f(lerpf(a.x, b.x, t),
                      lerpf(a.y, b.y, t),
                      lerpf(a.width,  b.width,  t),
                      lerpf(a.height, b.height, t));
}

/* 
    将矩形人脸区域扩展为正方形,并做适当调整,把人脸检测得到的矩形调整成更适合关键点检测的正方形
    in：输入的人脸矩形
    img_w, img_h：整个图像的宽度和高度（用于边界检查）
    scale：扩展比例，默认1.25（扩大25%）
    y_up：中心点上移比例，默认0.10（向上移动高度的10%）
    返回值：调整后的正方形区域
*/

/*
    通过计算中心点，然后根据最长边进行等比例放大成正方形，更新中心点并根据中心点反推新的左上角坐标，最后返回正方形框
*/
static cv::Rect make_square_face(const cv::Rect& in, int img_w, int img_h, float scale = 1.25f, float y_up = 0.10f) {
    if (in.width <= 0 || in.height <= 0) return cv::Rect();

    const float cx = in.x + in.width * 0.5f;
    const float cy = in.y + in.height * 0.5f;
    float side = std::max(in.width, in.height) * scale;

    const float cy2 = cy - in.height * y_up;

    int x = (int)std::round(cx - side * 0.5f);
    int y = (int)std::round(cy2 - side * 0.5f);
    int s = (int)std::round(side);

    x = clampi(x, 0, std::max(0, img_w - 1));
    y = clampi(y, 0, std::max(0, img_h - 1));

    int w = std::min(s, img_w - x);
    int h = std::min(s, img_h - y);
    if (w <= 0 || h <= 0) return cv::Rect();
    return cv::Rect(x, y, w, h);
}

/*
    计算WFLW-98关键点模型中眼睛的EAR（眼睛纵横比）
    p：关键点集合（98个点）
    p0：眼睛的起始索引（左眼60，右眼68）
    WFLW-98眼睛关键点布局：每个眼睛8个点，顺序通常是外眼角到内眼角

    眼睛的关键点索引（相对于p0）：
    p0+1 (61/69)          p0+2 (62/70)          p0+3 (63/71)
    ╭───────────────────────────────────────────────────╮
    │                                                   │
p0 (60/68) ── 外眼角                                   p0+4 (64/72) ── 内眼角
    │                                                   │
    ╰───────────────────────────────────────────────────╯
    p0+7 (67/75)          p0+6 (66/74)          p0+5 (65/73)
*/
static inline float ear_wflw98_eye(const std::vector<cv::Point2f>& p, int p0) {
    float A = dist2f(p, p0 + 1, p0 + 7);    // 计算眼睛上边缘中间两点之间的距离
    float B = dist2f(p, p0 + 3, p0 + 5);    // 计算眼睛下边缘中间两点之间的距离
    float C = dist2f(p, p0 + 0, p0 + 4);    // 计算眼睛的宽度（外眼角到内眼角的水平距离）
    return (A + B) / (2.f * C + 1e-6f);     // EAR公式 = (上下边缘距离之和) / (2 × 眼睛宽度)
}

/*
    计算嘴巴的MAR（嘴巴纵横比），基于嘴部关键点的边界框
    p：关键点集合
    start：嘴巴关键点起始索引
    end：嘴巴关键点结束索引
*/
static inline float mar_wflw98_box(const std::vector<cv::Point2f>& p, int start, int end) {
    start = std::max(start, 0);
    end   = std::min(end, (int)p.size() - 1);
    if (end <= start) return -1.f;

    float minx = 1e9f, maxx = -1e9f;
    float miny = 1e9f, maxy = -1e9f;

    // 遍历嘴巴的所有关键点
    for (int i = start; i <= end; ++i) {
        minx = std::min(minx, p[i].x);
        maxx = std::max(maxx, p[i].x);
        miny = std::min(miny, p[i].y);
        maxy = std::max(maxy, p[i].y);
    }

    const float w = maxx - minx;    // 嘴巴宽度
    const float h = maxy - miny;    // 嘴巴边界框的高度
    if (w < 1e-3f) return -1.f;
    return h / w;                   // MAR = 高度 / 宽度（嘴巴张得越开，这个值越大）
}

// ---------------- class impl ----------------

/* 初始化函数:加载环境变量,人脸检测模型和关键点检测模型 */
bool UpstreamReal::init(const DmsConfig& cfg) {
    cfg_ = cfg;
    reset_state();

    // --- 1) 读取业务侧阈值/参数 ---
    ema_alpha_    = (float)dms_env::env_double("DMS_EMA_ALPHA", 0.20);
    ear_th_close_ = (float)dms_env::env_double("DMS_EAR_CLOSE", 0.22);
    ear_th_open_  = (float)dms_env::env_double("DMS_EAR_OPEN",  0.25);
    mar_th_open_  = (float)dms_env::env_double("DMS_MAR_OPEN",  0.35);
    mar_th_close_ = (float)dms_env::env_double("DMS_MAR_CLOSE", 0.30);

    mouth_start_ = dms_env::env_int("DMS_MOUTH_START", 76);
    mouth_end_   = dms_env::env_int("DMS_MOUTH_END",   95);

    // --- 2) 人脸跟踪策略 ---
    face_interval_ms_ = dms_env::env_int("DMS_FACE_INTERVAL_MS", 0);
    face_max_lost_    = dms_env::env_int("DMS_FACE_MAX_LOST", 0);
    face_smooth_      = (float)dms_env::env_double("DMS_FACE_SMOOTH", 0.0);

    // --- 3) 创建推理后端（OpenCV DNN / Cascade / RKNN） ---
    face_det_ = create_face_detector_from_env();
    if (!face_det_) {
        std::fprintf(stderr,
                     "[real] create_face_detector_from_env failed. Check DMS_FACE_BACKEND/DMS_FACE_MODEL/DMS_FACE_CASCADE/DMS_FACE_RKNN\n");
        return false;
    }
    if (!face_det_->init()) {
        std::fprintf(stderr, "[real] face detector init failed (%s)\n", face_det_->name());
        return false;
    }

    landmarker_ = create_landmarker_from_env();
    if (!landmarker_) {
        std::fprintf(stderr,
                     "[real] create_landmarker_from_env failed. Check DMS_LM_BACKEND/DMS_LM_MODEL/DMS_LM_RKNN\n");
        return false;
    }
    if (!landmarker_->init()) {
        std::fprintf(stderr, "[real] landmarker init failed (%s)\n", landmarker_->name());
        return false;
    }

    std::fprintf(stderr, "[real] backends: face=%s lm=%s\n", face_det_->name(), landmarker_->name());
    return true;
}

void UpstreamReal::deinit() {
    // RAII
}

/* 重置状态函数 */
void UpstreamReal::reset_state() {
    eye_closed_ = false;
    mouth_open_ = false;
    ear_ema_ = -1.f;
    mar_ema_ = -1.f;
    show_help_ = true;
    show_indices_ = false;

    mouth_start_ = 76;
    mouth_end_   = 95;

    // face tracking
    face_lost_cnt_ = 0;
    face_last_det_ms_ = 0;
    face_track_ok_ = false;
    face_track_rc_ = cv::Rect2f();

    // fps stat
    fps_t0_ms_ = 0;
    fps_frames_ = 0;
    fps_value_ = 0.f;
}

/* 键盘处理函数 */
void UpstreamReal::handle_key(int key, UpstreamSignals& out) {
    if (key < 0) return;
    if (key == 'h' || key == 'H') show_help_ = !show_help_;
    if (key == 'i' || key == 'I') show_indices_ = !show_indices_;
    if (key == 'p' || key == 'P') show_perf_ = !show_perf_;
    if (key == 'r' || key == 'R') out.request_reset = true;
}

/* 人脸检测的主函数,决定是否运行检测器并进行跟踪,out_face输出一个人脸框 */
/*
1. 根据时间间隔和跟踪状态决定是否触发检测器
2. 对检测结果进行指数/线性平滑（避免框抖动）
3. 对输出结果进行边界裁剪（clamp）
4. 将人脸框扩展并正方形化（用于关键点模型输入）
5. 通过引用参数返回最终人脸框
*/
bool UpstreamReal::detect_face(const cv::Mat& bgr, int64_t now_ms, cv::Rect& out_face) {
    /*
        决定当前帧是否需要运行检测器的三种情况
        1. 当前没有跟踪到人脸
        2. 检测间隔为0（每帧都检测）
        3. 距离上次检测的时间超过了间隔时间
    */
    const bool need_det = (!face_track_ok_) ||
                          (face_interval_ms_ <= 0) ||
                          ((now_ms - face_last_det_ms_) >= face_interval_ms_);

    if (need_det) {
        cv::Rect det;   // 存储检测到的人脸矩形
        const bool det_ok = (face_det_ ? face_det_->detect_best(bgr, det) : false); // 标记是否检测成功

        face_last_det_ms_ = now_ms;

        if (det_ok) 
        {
            face_lost_cnt_ = 0;
            const cv::Rect2f det2(det);   // 将检测到的整数矩形转换为浮点矩形（用于平滑）

            // 如果之前没有跟踪或者平滑系数为0，直接使用当前检测结果
            if (!face_track_ok_ || face_smooth_ <= 0.f) 
            {
                  face_track_rc_ = det2; // 值拷贝,cv::Rect2f 是值类型
            } 
            else 
            {
                 // face_smooth_ 表示"对旧矩形有多信任"（0-1之间）
                 // 所以新矩形的权重 = (1 - face_smooth_)
                 //让框进行平滑的跟踪
                 const float t = std::max(0.f, std::min(1.f, 1.f - face_smooth_));
                 face_track_rc_ = lerp_rect(face_track_rc_, det2, t);
            }
            face_track_ok_ = true;
        }
        else 
        {
            face_lost_cnt_++;
            // 如果不允许丢失，或者丢失次数超过最大允许次数，标记跟踪失败
            if (face_max_lost_ <= 0 || face_lost_cnt_ > face_max_lost_) 
            {
                face_track_ok_ = false;
            }
        }
    }

    if (!face_track_ok_) return false;

    /* 将跟踪的浮点矩形转换为整数矩形并进行边界钳制 */
    /*round进行四舍五入取整*/
    cv::Rect rc(
        (int)std::round(face_track_rc_.x),
        (int)std::round(face_track_rc_.y),
        (int)std::round(face_track_rc_.width),
        (int)std::round(face_track_rc_.height));

    /* 进行边界钳制，确保矩形在图像范围内 */
    rc.x = clampi(rc.x, 0, bgr.cols - 1);
    rc.y = clampi(rc.y, 0, bgr.rows - 1);
    rc.width  = clampi(rc.width,  1, bgr.cols - rc.x);
    rc.height = clampi(rc.height, 1, bgr.rows - rc.y);

    /*
        扩展并调整为正方形，用于关键点检测（重要）
        调用make_square_face函数生成正方形人脸区域
        参数：扩展比例1.25，中心点上移比例0.10
    */
    out_face = make_square_face(rc, bgr.cols, bgr.rows, 1.25f, 0.10f);
    return (out_face.width > 0 && out_face.height > 0);
}

bool UpstreamReal::compute_ear_mar(const std::vector<cv::Point2f>& pts, float& ear, float& mar) {
    const int N = (int)pts.size();
    ear = -1.f;
    mar = -1.f;

    if (N != 98) return false;

    // EAR: WFLW-98 mapping
    float ear_l = ear_wflw98_eye(pts, 60);
    float ear_r = ear_wflw98_eye(pts, 68);
    ear = 0.5f * (ear_l + ear_r);

    // MAR: robust box ratio on mouth point set
    mar = mar_wflw98_box(pts, mouth_start_, mouth_end_);
    return true;
}

/* 在图像上绘制叠加信息 */
void UpstreamReal::draw_overlay(cv::Mat& img, const UpstreamSignals& sig) {
    if (!cfg_.gui) return;

    int y = 24; // 起始Y坐标(离顶部24像素)

    /* lambda函数put */
    auto put = [&](const std::string& s) {
        cv::putText(img, s, cv::Point(10, y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        y += 22;// 每绘制一行,下移22像素
    };

    char buf[256];
    /* 格式化字符串:显示检测状态 */
    std::snprintf(buf, sizeof(buf),
                  "REAL face=%d eye=%d mouth=%d EAR=%.3f MAR=%.3f mouth_idx=[%d..%d]",
                  sig.face_present ? 1 : 0,
                  sig.eye_closed ? 1 : 0,
                  sig.mouth_open ? 1 : 0,
                  sig.ear, sig.mar,
                  mouth_start_, mouth_end_);
    put(buf);

    if (show_perf_) {
        std::snprintf(buf, sizeof(buf), "perf fps=%.1f total=%.2fms face=%.2fms lm=%.2fms",
                      sig.fps, sig.total_ms, sig.face_det_ms, sig.lm_ms);
        put(buf);
    }

    if (show_help_) {
        put("Keys: [h]help [i]indices [p]perf [r]reset");
        put("Env: DMS_FACE_BACKEND(auto/opencv/cascade/rknn), DMS_FACE_MODEL/DMS_FACE_CASCADE/DMS_FACE_RKNN");
        put("     DMS_LM_BACKEND(opencv/rknn), DMS_LM_MODEL/DMS_LM_RKNN, DMS_FACE_INTERVAL_MS");
    }
}

/* 更新函数,返回UpstreamSignals结构体 */
/*
    把一帧原始图像转换成标准化的驾驶员状态信号（UpstreamSignals），供后续 FatigueEngine 做疲劳分析。
    是从图像域到状态域的转换
*/
UpstreamSignals UpstreamReal::update(cv::Mat& frame_bgr, int key, int64_t now_ms) {
    UpstreamSignals out;
    out.ts_ms = now_ms;
    out.mode_name = "REAL";

    handle_key(key, out);
    const auto t0 = std::chrono::steady_clock::now(); // 记录处理开始时间

    /*
        Lambda是C++11引入的特性，可以理解为匿名函数.它在需要函数的地方直接定义和使用
        [capture] (parameters) -> return_type {
            // 函数体
        }
        捕获列表 [ ]:[&]引用捕获所有外部变量;[ ]不捕获任何外部变量

        统一的收尾操作
        1.计算总耗时：从函数开始到现在的时间差
        2.绘制叠加层：在图像上显示检测结果
    */
    auto finish = [&]() {
        const auto t1 = std::chrono::steady_clock::now(); // 获取结束时间
        out.total_ms = (float)std::chrono::duration<double, std::milli>(t1 - t0).count(); // 计算耗时转换为毫秒,再转为float
        draw_overlay(frame_bgr, out); // 在图像上绘制结果信息
    };

    /*
        统一填充“当前帧无有效结果”的输出（根据场景可选择是否清空内部状态）
        1.完全没有人脸时重置状态:人脸完全消失,所有状态都应该归零,下次检测到人脸时,是一个全新的开始
        2.关键点检测失败时不重置EMA:人脸还在,只是这一帧关键点检测失败了,EMA值是历史数据的平滑,不应该因为单帧失败就丢弃
    */ 
    auto set_no_result = [&](bool reset_internal_state) {
        if (reset_internal_state) {
            eye_closed_ = false;
            mouth_open_ = false;
            ear_ema_ = -1.f;
            mar_ema_ = -1.f;
        }
        /* 设置输出结果 */
        out.face_present = false;
        out.eye_closed = false;
        out.mouth_open = false;
        out.ear = -1.f;
        out.mar = -1.f;
    };

    /*
        计算帧率
        fps_t0_ms_：FPS统计的起始时间戳  只有在fps_t0_ms_ == 0(初始化) 和 计算帧率后才进行更新
        fps_frames_：从起始时间开始累计的帧数
        fps_value_：计算得到的FPS值
        out.fps：输出最终的FPS值
        过程：1.初始化计时基准 2.累计帧数 3.每1000ms计算一次FPS 4.重置计数器和时间基准
    */
    if (fps_t0_ms_ == 0) {
        fps_t0_ms_ = now_ms;
        fps_frames_ = 0;
        fps_value_ = 0.f;
    }
    fps_frames_++;
    const int64_t fps_dt = now_ms - fps_t0_ms_;
    if (fps_dt >= 1000) {
        fps_value_ = (float)fps_frames_ * 1000.f / (float)std::max<int64_t>(1, fps_dt);
        //每次计算出帧率后进行清零
        fps_frames_ = 0;
        fps_t0_ms_ = now_ms;
    }
    //由统一信号UpstreamSignals保存帧率
    out.fps = fps_value_;


    /*
        人脸检测
        1.检测人脸位置并存到face矩阵中
        2.计时并记录人脸检测耗时
    */
    cv::Rect face;
    //记录开始时间
    const auto t_face0 = std::chrono::steady_clock::now();
    //检测人脸
    const bool have_face = detect_face(frame_bgr, now_ms, face);
    //记录结束时间
    const auto t_face1 = std::chrono::steady_clock::now();

    //记录耗时 并存入统一信号UpstreamSignals返回
    out.face_det_ms = (float)std::chrono::duration<double, std::milli>(t_face1 - t_face0).count();
    out.face_present = have_face;

    /* 没有人脸时 */
    if (!have_face) {
        set_no_result(true); // 没人脸：清空内部状态
        finish();
        return out;
    }

    /* 如果启动GUI绘制人脸框 */
    if (cfg_.gui) {
        cv::rectangle(frame_bgr, face, cv::Scalar(255, 255, 0), 2);
    }

    /*
        关键点检测
        1.检测人脸98个关键点
        2.计时并记录关键点检测耗时
    */
    std::vector<cv::Point2f> pts;
    //开始计时
    const auto t_lm0 = std::chrono::steady_clock::now();
    //关键点检测 采用98个人脸关键点检测模型
    const bool lm_ok = (landmarker_ && landmarker_->infer(frame_bgr, face, pts) && (int)pts.size() == 98);
    //记录结束时间
    const auto t_lm1 = std::chrono::steady_clock::now();

    //记录耗时 并存入统一信号UpstreamSignals返回
    out.lm_ms = (float)std::chrono::duration<double, std::milli>(t_lm1 - t_lm0).count();
    if (!lm_ok) {
        // 与原逻辑一致：输出当作“无脸/无结果”，但不强制清空 EMA（避免偶发失败造成跳变）
        set_no_result(false);
        finish();
        return out;
    }

    /* 计算EAR和MAR */
    float ear = -1.f, mar = -1.f;
    (void)compute_ear_mar(pts, ear, mar);

    if (ear > 0.f) ear_ema_ = ema(ear_ema_, ear, ema_alpha_);
    if (mar > 0.f) mar_ema_ = ema(mar_ema_, mar, ema_alpha_);

    out.ear = ear_ema_;
    out.mar = mar_ema_;

    /* 滞后处理 -> 眼睛和嘴巴状态 */
    //防止数据一直跳变
    if (out.ear > 0.f) {
        if (eye_closed_) eye_closed_ = (out.ear < ear_th_open_);
        else             eye_closed_ = (out.ear < ear_th_close_);
    } else {
        eye_closed_ = false;
    }

    if (out.mar > 0.f) {
        if (mouth_open_) mouth_open_ = (out.mar > mar_th_close_);
        else             mouth_open_ = (out.mar > mar_th_open_);
    } else {
        mouth_open_ = false;
    }

    out.eye_closed = eye_closed_;
    out.mouth_open = mouth_open_;

    /* 可选：绘制点和索引，用于快速验证嘴部范围 */
    if (cfg_.gui) {
        /* 遍历98个关键点 */
        for (const auto& p : pts) {
            cv::circle(frame_bgr, p, 1, cv::Scalar(0, 255, 0), -1);
        }
        /* 显示索引功能检查 */
        if (show_indices_) {
            const int s = std::max(0, mouth_start_);
            const int e = std::min(mouth_end_, (int)pts.size() - 1);
            /* 绘制嘴部关键点索引 */
            for (int i = s; i <= e; ++i) {
                cv::putText(frame_bgr, std::to_string(i),
                            pts[i] + cv::Point2f(2.f, -2.f),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);
            }
        }
    }

    finish();
    return out;
}
