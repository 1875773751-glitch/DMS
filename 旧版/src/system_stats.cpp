#include <cstdio>
#include <chrono>
#include <sys/resource.h>
#include <fstream>
#include <ctime>
#include <sstream>
#include <filesystem>
#include <iostream>

// ... get_current_timestamp 和 get_log_file_path 保持不变 ...
std::string get_current_timestamp() {
    std::time_t now = std::time(0);
    std::tm *ltm = std::localtime(&now);
    std::stringstream ss;
    ss << 1900 + ltm->tm_year << "_"
       << 1 + ltm->tm_mon << "_"
       << ltm->tm_mday << "_"
       << ltm->tm_hour << "_"
       << ltm->tm_min << "_"
       << ltm->tm_sec;
    return ss.str();
}

std::string get_log_file_path() {
    if (!std::filesystem::exists("logs")) {
        std::filesystem::create_directory("logs");
    }
    return "logs/system_stats_" + get_current_timestamp() + ".log";
}

// 建议将文件对象封装在函数内或类内，这里为了演示方便，保持全局，但建议在main中控制打开
std::ofstream log_file; 

void init_logger() {
    log_file.open(get_log_file_path(), std::ios::out | std::ios::app);
}

// 辅助函数：将 timeval 结构转换为秒（double）
double timeval_to_seconds(const struct timeval& tv) {
    return tv.tv_sec + tv.tv_usec / 1000000.0;
}

void log_system_stats() {
    // 静态变量保持状态
    static int frame_count = 0;
    static auto last_log_time = std::chrono::steady_clock::now();
    
    // 记录上一次的 CPU 总时间，用于计算差值
    static double last_cpu_time_total = 0.0;
    static bool is_first_call = true;

    // 每一帧都计数
    frame_count++;

    auto now = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = now - last_log_time;

    // 每隔 1.0 秒统计并写入一次（减少 I/O 压力）
    if (elapsed.count() >= 1.0) {
        // 1. 获取当前 CPU 累计使用量
        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        
        double current_cpu_time_total = timeval_to_seconds(usage.ru_utime) + 
                                        timeval_to_seconds(usage.ru_stime);

        // 如果是第一次调用，先初始化基准值，不输出数据
        if (is_first_call) {
            last_cpu_time_total = current_cpu_time_total;
            is_first_call = false;
            // 重置计时器
            last_log_time = now;
            frame_count = 0;
            return;
        }

        // 2. 计算 FPS
        double fps = frame_count / elapsed.count();

        // 3. 计算 CPU 使用率 (增量 / 时间间隔)
        double cpu_delta = current_cpu_time_total - last_cpu_time_total;
        double cpu_usage_percent = (cpu_delta / elapsed.count()) * 100.0;
        
        // 针对多核 CPU 的说明：getrusage 统计的是所有线程的 CPU 时间总和。
        // 如果你的程序是多线程的，这里的百分比可能超过 100% (例如 4 核满载是 400%)。

        // 4. 内存占用 (Linux下 ru_maxrss 单位通常是 KB)
        double memory_usage_mb = usage.ru_maxrss / 1024.0;

        // 5. 写入日志 (建议同时打印到控制台方便调试)
        if (log_file.is_open()) {
            log_file << "FPS: " << fps 
                     << ", CPU: " << cpu_usage_percent << "%"
                     << ", Mem: " << memory_usage_mb << "MB" << std::endl;
        }

        // 更新状态
        last_cpu_time_total = current_cpu_time_total;
        last_log_time = now;
        frame_count = 0;
    }
}