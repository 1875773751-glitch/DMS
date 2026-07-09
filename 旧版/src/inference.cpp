#include <cstdio>
#include <chrono>
#include <pthread.h>
#include <opencv2/opencv.hpp>

#include "dms_config.h"
#include "dms_pipeline.h"
#include "system_stats.h"
#include "io_thread.h"
#include "platform_io.h"

//互斥锁 防止多个线程同时修改图片 避免崩溃 
extern pthread_mutex_t g_mutex;
//条件变量 通知机制
extern pthread_cond_t g_cond;
//共享图片 摄像头拍到的画面 全线程公用
extern cv::Mat g_shared_frame;
//标记位 有没有新的摄像头画面
extern bool g_has_new_frame;  

//返回从steady_clock启动原点算起到当前时刻的时间（ms）。 启动原点:系统开机后第一次被初始化的时刻
static inline int64_t now_ms_steady() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void * thread_inference_func(void *arg) {
    cv::Mat current_frame;  // 当前处理的帧
    int last_key = -1;      // 记录用户按键

    // 1) 读取一次配置,得到系统配置对象
    DmsConfig cfg = DmsConfig::FromEnv();

    // 2) 初始化一个专门用于发送控制信号的 IO 对象
    // PlatformIO 的 init 只会打开 CAN socket，不会创建窗口也不会打开录像文件(这些都是懒加载)
    // 所以在推理线程里跑这个是非常安全且高效的
    PlatformIO io_ctrl;
    io_ctrl.init(cfg);

    // 3) 初始化 Pipeline 初始化ai流水线
    DmsPipeline pipeline;
    if (!pipeline.init(cfg)) {
        std::fprintf(stderr, "[Consumer] pipeline init failed\n");
        return NULL;
    }

    std::fprintf(stderr, "[Consumer] AI thread begin...\n");

    while (1) {
        pthread_mutex_lock(&g_mutex);
        /*
            防止虚假唤醒(为什么是while不是if)
                a.操作系统调度：某些系统允许条件变量无信号时也唤醒线程
                b.信号中断：线程被信号中断
                c.多消费者：多个消费者线程同时等待，但只有一个能得到数据
        */
        while (!g_has_new_frame) {
            pthread_cond_wait(&g_cond, &g_mutex); // 释放锁 + 进入等待是原子操作，不可分割
        }

        // 浅拷贝：Mat 引用计数（不复制像素）
        current_frame = g_shared_frame;
        g_has_new_frame = false;
        pthread_mutex_unlock(&g_mutex);

        if (!current_frame.empty()) {
            const int64_t now_ms = now_ms_steady();

            // 从 IO 线程获取按键
            last_key = io_get_last_key();

            // 业务处理 + overlay/画框
            pipeline.process(current_frame, last_key, now_ms, &io_ctrl);

            // --- 阶段 C: 发送给 IO 线程 ---
            // 将处理完（画好框）的图像发送给 IO 线程去显示/录制
            // 这里的 io_push_frame 内部会执行 clone()，在此处产生内存拷贝
            // 但这解放了当前线程，使其可以立即去处理下一帧摄像头数据
            io_push_frame(current_frame);
        }
        // 记录系统日志：FPS、CPU占用、内存占用等
        log_system_stats();  // 每帧或定时记录一次日志
    }
    return NULL;
}
