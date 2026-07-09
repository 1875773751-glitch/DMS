#include "fatigue_engine.h"
#include <algorithm>

/*
    负责维护一个60s的移动窗口 来观察60s内的闭眼的占比时间
    向滑动窗口队列添加一个新的时间段
    dt:时间段的长度(毫秒),表示从上一次调用到现在的时间间隔
    closed:这段时间内眼睛是否闭合的状态标志
*/
void FatigueEngine::push_seg(int64_t dt, bool closed){
    if(dt <= 0) return; // 判断时间间隔是否有效
    /*
        作用:创建并添加新时间段,将新的时间段添加到队列末尾
        数据结构:segs 是一个 std::deque<Seg> 双端队列
        Seg结构:{dt, closed} 创建一个临时 Seg 对象
        队列特性:push_back 将元素添加到队列尾部,保持时间顺序
    */
    segs.push_back({dt, closed});
    win_total += dt; // 累计窗口内的总时间,用于计算窗口是否超过了设定的60秒
    if(closed) win_closed += dt; // 如果这段时间眼睛闭合,累计闭眼时间,用于计算眼睛闭合时间百分比

    /*
        窗口溢出检查循环,检查并处理窗口超限的情况
        1.win_total > P.win_ms:当前窗口总时间超过了设定的窗口大小(如60秒)
        2.!segs.empty():队列不为空(有可移除的数据)
        P.win_ms:来自 FatigueParams 的参数,默认60000毫秒(60秒)
    */
    while(win_total > P.win_ms && !segs.empty()){
        /*
            作用:获取队列中最早的时间段
            auto &s:使用引用避免拷贝,s 是队列第一个 Seg 的引用
            front():获取双端队列的第一个元素
            逻辑:滑动窗口从最早的数据开始移除
        */
        auto &s = segs.front();
        int64_t overflow = win_total - P.win_ms; // 计算当前窗口超过设定值多少毫秒(当前总时间 - 窗口设定值)
        /*
            确定从取出来时间段需要切除多少时间
            1.如果取出来时间段足够长,切除超出的部分(cut = overflow)
            2.如果取出来时间段较短,全部切除(cut = s.dt_ms)
        */
        int64_t cut = std::min<int64_t>(overflow, s.dt_ms);
        /*
            这里做了保护
            减少取出来时间段的时间长度
            如果切除全部时间,s.dt_ms 变为 0
            如果切除部分时间,s.dt_ms 变为剩余的时间
        */
        s.dt_ms -= cut;
        win_total -= cut; // 减少窗口总时间
        if(s.closed) win_closed -= cut; // 如果被切除的时间段是闭眼状态,从闭眼总时间中减去相应时间
        if(s.dt_ms == 0) segs.pop_front(); // 如果时间段长度减为0,从队列中移除
    }
}

/*
    记录的是打哈切的时间戳，不是持续状态， 如果当前时间 - 队头时间戳 > 6， 直接去除队头元素即可
    清理哈欠队列中超过60秒窗口的旧时间戳
    now_ms:当前时间戳(毫秒),作为基准时间计算时间差
*/
void FatigueEngine::pop_old(int64_t now_ms){
    while(!yawn_ts.empty() && now_ms - yawn_ts.front() > P.win_ms) yawn_ts.pop_front();
}


void FatigueEngine::reset(){
    st = NORMAL;
    last_st = NORMAL;

    last_eye_closed = false;
    eye_close_start = -1;
    eye_close_ms = 0;

    last_mouth_open = false;
    mouth_open_start = -1;

    segs.clear();
    win_total = 0;
    win_closed = 0;

    yawn_ts.clear();
    last_ts = -1;
}

/*
    输入FatigueInput 输出 FatigueOutput
    FatigueInput的值由提供的统一信号UpstreamSignals来更新
    处理单帧输入,更新疲劳状态并返回输出结果
    参数:in - 当前帧的输入数据,包含时间戳、眼睛和嘴巴状态
*/
FatigueOutput FatigueEngine::update(const FatigueInput& in){
    FatigueInput x = in;
    // 建议：没检测到人脸时，把输入当成“睁眼+闭嘴”
    if (!x.face_present) {
        x.eye_closed = false;
        x.mouth_open = false;

        last_eye_closed = false;
        last_mouth_open = false;
        eye_close_start = -1;
        eye_close_ms = 0;
        mouth_open_start = -1;

        segs.clear(); win_total = 0; win_closed = 0;
        yawn_ts.clear();
    }

    if (last_ts < 0) last_ts = x.ts_ms;
    int64_t dt = x.ts_ms - last_ts;
    last_ts = x.ts_ms;

    /* 1.PERCLOS窗口累计:按“上一帧 eye_closed 状态”累积 dt */
    push_seg(dt, last_eye_closed); // 使用上一帧状态是因为 dt 时间段内眼睛保持上一帧的状态

    /*
        2.连续闭眼时长
        当前闭眼时:
            a.开始检测:如果从睁开变为闭合(!last_eye_closed),记录开始时间
            b.计算时长:用当前时间减去开始时间得到持续闭眼时长
        当前睁眼时:
            a.重置状态:将开始时间设为-1,持续时长设为0
            b.更新状态:记录当前眼睛状态供下一帧使用
    */
    if(x.eye_closed){
        if(!last_eye_closed) eye_close_start = x.ts_ms;
        eye_close_ms = (eye_close_start >= 0) ? (x.ts_ms - eye_close_start) : 0;
    }else{
        eye_close_start = -1;
        eye_close_ms = 0;
    }
    last_eye_closed = x.eye_closed;

    /*
        3.检测哈欠:mouth_open 持续超过阈值 => 记一次
        当前张嘴时:
            a.开始计时:如果从闭合变为张开,记录开始时间
        当前闭嘴时:
            a.检测哈欠:如果从张开变为闭合,计算张嘴持续时间
            b.记录哈欠:如果持续时间超过阈值,将时间戳加入队列
            c.重置状态:将开始时间设为-1
            d.更新状态:记录当前嘴巴状态供下一帧使用
            e.清理旧数据:调用 pop_old 移除60秒前的哈欠记录
    */ 
    if(x.mouth_open){
        if(!last_mouth_open) mouth_open_start = x.ts_ms;
    }else{
        if(last_mouth_open && mouth_open_start >= 0){
            int64_t dur = x.ts_ms - mouth_open_start;
            if(dur >= P.yawn_min_ms){
                yawn_ts.push_back(x.ts_ms);
            }
        }
        mouth_open_start = -1;
    }
    last_mouth_open = x.mouth_open;
    pop_old(x.ts_ms);

    /*
        4.计算指标
        作用:计算关键疲劳指标
        PERCLOS:60秒窗口内闭眼时间比例
        分母保护:避免除零错误
        哈欠次数:60秒内的哈欠次数(队列大小)
    */ 
    float perclos = (win_total > 0) ? (float)win_closed / (float)win_total : 0.f;
    int yawn60 = (int)yawn_ts.size();

    /* 5.状态机:进入阈值高,退出阈值低(回滞) */
    last_st = st; // 保存上一状态和原因初始化
    std::string reason = "ok";

    /*
        作用:判断各项指标是否达到不同阈值
        连续闭眼:两个阈值(疲劳和疑似)
        PERCLOS:两个阈值(疲劳和疑似)
        哈欠次数:一个阈值(注释提到可能只用于疑似状态)
    */
    bool drowsy_by_eye = (eye_close_ms >= P.eye_close_drowsy_ms);
    bool sus_by_eye    = (eye_close_ms >= P.eye_close_suspect_ms);

    bool drowsy_by_p   = (perclos >= P.perclos_drowsy);
    bool sus_by_p      = (perclos >= P.perclos_suspect);

    bool drowsy_by_y   = (yawn60 >= P.yawn_drowsy_60s); // 你也可以先只做 suspect

    /*
        状态判断逻辑
        作用:根据指标确定当前疲劳状态
        优先级:疲劳 > 疑似 > 正常
        逻辑规则:
            a.连续闭眼或PERCLOS达到疲劳阈值 → DROWSY
            b.连续闭眼或PERCLOS达到疑似阈值,或哈欠达到阈值 → DROWSY_SUSPECT
            c.否则 → NORMAL
        原因记录:记录触发状态的具体原因
    */
    if(drowsy_by_eye || drowsy_by_p){
        st = DROWSY;
        reason = drowsy_by_eye ? "eye_close_long" : "perclos_high";
    }else if(sus_by_eye || sus_by_p || drowsy_by_y){
        st = DROWSY_SUSPECT;
        reason = sus_by_eye ? "eye_close_mid" : (sus_by_p ? "perclos_mid" : "yawn_freq");
    }else{
        st = NORMAL;
        reason = "normal";
    }

    /*
        6.疲劳评分计算
        作用:计算0-1的疲劳综合评分
        归一化:各项指标除以其阈值,限制最大值为1
        s_eye:连续闭眼时长相对于疲劳阈值的比例
        s_p:PERCLOS相对于疲劳阈值的比例
        s_y:哈欠次数相对于疲劳阈值的比例
        加权求和:三个指标加权得到综合评分
        权重:连续闭眼0.5,PERCLOS0.4,哈欠0.1
    */ 
    float s_eye = std::min(1.f, (float)eye_close_ms / (float)P.eye_close_drowsy_ms);
    float s_p   = std::min(1.f, perclos / P.perclos_drowsy);
    float s_y   = std::min(1.f, (float)yawn60 / (float)std::max(1, P.yawn_drowsy_60s));
    float score = 0.5f*s_eye + 0.4f*s_p + 0.1f*s_y;

    /* 构造输出结果 */
    FatigueOutput out;
    out.state = st;                         // 当前疲劳状态
    out.score = score;                      // 疲劳综合评分
    out.reason = reason;                    // 状态变化原因
    out.perclos_60s = perclos;              // 60秒PERCLOS值
    out.yawn_60s = yawn60;                  // 60秒哈欠次数
    out.eye_close_ms = eye_close_ms;        // 当前连续闭眼时长
    out.state_changed = (st != last_st);    // 状态是否发生变化(与上一帧比较)
    return out;
}

