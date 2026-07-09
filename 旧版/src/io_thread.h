#pragma once
#include <opencv2/opencv.hpp>
#include <atomic>

// IO 线程的主函数
void* thread_io_func(void* arg);

// 供推理线程调用：把处理好的图片扔给 IO 线程
void io_push_frame(const cv::Mat& frame);

// 供推理线程调用：获取按键（替代原来的 io.show 返回值）
int io_get_last_key();

// 控制 IO 线程退出的标志
void io_set_running(bool running);