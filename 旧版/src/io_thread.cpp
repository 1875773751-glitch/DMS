#include "io_thread.h"
#include "platform_io.h"
#include "dms_config.h"

#include <queue>
#include <pthread.h>
#include <cstdio>

// 内部变量
static std::queue<cv::Mat> g_queue; // 缓冲队列,主线程把处理好的图“扔”进去,IO 线程从里面“取”出来
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER; // 互斥锁
static pthread_cond_t g_cond = PTHREAD_COND_INITIALIZER;    // 条件变量
static const int MAX_QUEUE_SIZE = 3;// 限制队列长度,防止延迟

// 状态控制
static std::atomic<bool> g_running(true);
static std::atomic<int> g_last_key(-1);

//io线程 初始化DmsConfig配置结构体 IO平台 死循环 通过互斥锁来实现和ai推理线程的交互 实现写视频文件
void* thread_io_func(void* arg) {
    // 1. 初始化 PlatformIO (在这里初始化，GUI 窗口就属于这个线程)
    DmsConfig cfg = DmsConfig::FromEnv();
    PlatformIO io;
    io.init(cfg); //初始化屏幕 GUI

    std::fprintf(stderr, "[IO] Thread started.\n");

    cv::Mat frame;
    while (g_running) { // 死循环,直到收到退出信号
        pthread_mutex_lock(&g_mutex);
        
        /* 等待数据,while防止虚假唤醒 */
        while (g_queue.empty() && g_running) 
        {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts); // 获取现在时间
            ts.tv_nsec += 100000000; // 设置超时时间:当前时间+100ms
            /*
                进位操作:
                ts.tv_nsec是纳秒,如果加了100ms超过了10亿纳秒(1秒),就往tv_sec(秒)位进1,纳秒位减去10亿
            */
            if(ts.tv_nsec >= 1000000000){ ts.tv_sec += 1; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&g_cond, &g_mutex, &ts); //这里就把锁释放了 等待超时
        }

        if (!g_running && g_queue.empty()) {
            pthread_mutex_unlock(&g_mutex);
            break;
        }

        /* 取数据 */
        if (!g_queue.empty()) {
            // 取出一帧
            frame = g_queue.front();
            g_queue.pop();
        }
        pthread_mutex_unlock(&g_mutex);

        /* 执行耗时操作,在锁外面 */
        if (!frame.empty()) {
            io.pushRtsp(frame);
            io.writeVideo(frame); // 录像
            
            // 显示 (无 GUI 模式下 io.show 内部会处理并立即返回)
            int key = io.show(frame);
            if (key != -1) {
                g_last_key = key; // 保存按键给 Inference 线程读取
            }
        }
    }
    
    std::fprintf(stderr, "[IO] Thread exit.\n");
    return NULL;
}

/* 由AI推理调用,把处理完的图片发给 IO 线程 */
void io_push_frame(const cv::Mat& frame) {
    if (frame.empty()) return;
    pthread_mutex_lock(&g_mutex);   // 上锁,进入临界区
    
    // 丢帧策略:如果积压太多,丢弃旧的,保证实时性
    if (g_queue.size() >= MAX_QUEUE_SIZE) {
        g_queue.pop();
    }
    
    // 必须深拷贝(clone)，因为推理线程马上要改写frame  ai线程循环复用同一个 cv::Mat 所以必须深拷贝

    //这里真的必须要深拷贝吗？？？
    g_queue.push(frame.clone());
    
    pthread_cond_signal(&g_cond);   // 唤醒IO线程
    pthread_mutex_unlock(&g_mutex); // 解锁
}

//读按键并重置  ai线程调用
int io_get_last_key() {
    return g_last_key.exchange(-1); // 读取并重置
}

//用来唤醒线程 让线程退出
void io_set_running(bool running) {
    g_running = running;
    // 唤醒线程以便它能退出
    pthread_mutex_lock(&g_mutex);
    pthread_cond_signal(&g_cond);
    pthread_mutex_unlock(&g_mutex);
}
