#pragma once
#include <stdint.h>
#include <string>
#include <deque>

/* 疲劳状态枚举 */
enum FatigueState {
    NORMAL = 0,         // 正常状态
    DROWSY_SUSPECT = 1, // 疑似疲劳(预警状态)
    DROWSY = 2          // 确认疲劳状态
};

/* 输入数据结构 */
struct FatigueInput {
    int64_t ts_ms;        // 必须单调递增的时间戳,用于计算时长、频率等时间相关指标
    bool face_present;    // 当前帧是否检测到人脸
    bool eye_closed;      // 眼睛是否闭合(或EAR<阈值)
    bool mouth_open;      // 嘴巴是否张开(或MAR>阈值)
};

/* 输出数据结构 */
struct FatigueOutput {
    FatigueState state;     // 当前疲劳状态
    float score;            // 疲劳程度评分(0-1)
    std::string reason;     // 状态变化原因描述
    float perclos_60s;      // 过去60秒眼睛闭合时间比例(0-1)
    int yawn_60s;           // 过去60秒哈欠次数
    int64_t eye_close_ms;   // 当前连续闭眼时长(毫秒)
    bool state_changed;     // 状态是否发生变化标志
};

/* 算法参数配置 */
struct FatigueParams {
    int64_t win_ms = 60000; // 滑动窗口时长(60秒),始终保持最近60秒的数据

    /* 连续闭眼阈值 */
    int64_t eye_close_drowsy_ms   = 1000; // 连续闭眼>1s => DROWSY
    int64_t eye_close_suspect_ms  = 600;  // 连续闭眼>0.6s => SUSPECT

    /* 眼睛闭合时间百分比阈值(比例) */
    float perclos_drowsy   = 0.25f; // 60s闭眼比例>0.25 => DROWSY
    float perclos_suspect  = 0.20f; // 闭眼比例>20% → SUSPECT

    /* 哈欠检测参数 */
    int64_t yawn_min_ms = 1200; // 嘴张开持续>1.2s 算一次哈欠
    int yawn_drowsy_60s = 3;    // 60s哈欠>=3 => SUSPECT/DROWSY(你可先弱化)
};

/* FatigueEngine类 */
class FatigueEngine {
public:
    /*
        构造函数
        作用: 初始化引擎,可传入自定义参数
        explicit: 防止隐式转换
        P(p): 用传入参数p初始化成员变量P
    */
    explicit FatigueEngine(const FatigueParams& p = FatigueParams()) : P(p) {}
    
    /*
        作用: 核心更新函数,每帧调用一次
        参数: FatigueInput结构体,包含当前帧的检测结果
        返回值: FatigueOutput结构体,包含疲劳状态和各项指标
    */
    FatigueOutput update(const FatigueInput& in);

    void reset();

private:
    FatigueParams P;

    FatigueState st = NORMAL;       // 当前状态
    FatigueState last_st = NORMAL;  // 上一帧状态,用于检测状态变化

    int64_t last_ts = -1;           //上一帧时间戳

    /* 连续闭眼检测,用于检测长时间闭眼(微睡眠) */
    bool last_eye_closed = false;   // 上一帧眼睛闭合状态
    int64_t eye_close_start = -1;   // 当前连续闭眼开始时间戳
    int64_t eye_close_ms = 0;       // 当前连续闭眼时长

    /* 哈欠计数,检测持续张嘴超过阈值算一次哈欠 */ 
    bool last_mouth_open = false;   // 上一帧嘴巴张开状态
    int64_t mouth_open_start = -1;  // 当前张嘴开始时间戳

    /* PERCLOS:用“时间片段队列”累计60s窗口 */ 
    struct Seg { int64_t dt_ms; bool closed; }; // 记录时间段(dt_ms)内的眼睛状态(closed)
    std::deque<Seg> segs;   // 时间片段队列
    int64_t win_total = 0;  // 窗口内总时间
    int64_t win_closed = 0; // 窗口内闭眼时间

    /* 60s哈欠次数,记录最近60秒内的哈欠时间戳 */ 
    std::deque<int64_t> yawn_ts; // 哈欠发生时间戳队列

    /*
        向窗口队列添加新时间段,同时更新win_total和win_closed
        dt: 时间段长度(毫秒)
        closed: 该时间段内眼睛是否闭合
    */
    void push_seg(int64_t dt, bool closed);

    /*
        清理超过窗口时长(60秒)的旧数据,从队列头部移除旧数据,更新统计值
        参数: now_ms - 当前时间戳
    */
    void pop_old(int64_t now_ms);
};
