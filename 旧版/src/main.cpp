#include <iostream>
#include <pthread.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include "camera.h"
#include "inference.h"
#include "io_thread.h"

/* 全局共享资源 */
//互斥锁 防止多个线程同时修改图片 避免崩溃 
pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
//条件变量 通知机制
pthread_cond_t g_cond = PTHREAD_COND_INITIALIZER;
//共享图片 摄像头拍到的画面 全线程公用
cv::Mat g_shared_frame;
//标记位 有没有新的摄像头画面
bool g_has_new_frame = false;

//采集线程把画面放出来 -> 推理线程拿走去分析

int main(){
    printf( "DMS start\n" );
    //用户态线程的唯一标志
    pthread_t pid_io, pid_capture, pid_infer;

    // 1. 先启动 IO 线程 (确保 PlatformIO/GUI 初始化)
    if( pthread_create( &pid_io, NULL, thread_io_func, NULL ) != 0 ){
        perror( "thread_io creat error" );
        return -1;
    }

    /* 创建采集线程 */
    if( pthread_create( &pid_capture, NULL, thread_capture_func, NULL ) != 0 ){
        perror( "thread_capture creat error" );
        io_stop_join(pid_io);
        return -1;
    }

    /* 创建AI线程 */
    if( pthread_create( &pid_infer, NULL, thread_inference_func, NULL ) != 0 ){
        perror( "thread_inference creat error" );
        io_stop_join(pid_io);
        return -1;
    }


    //io线程是无限轮询的，需要手动停止，而其他两个线程是事件驱动的

    /* 主线程等待 */
    pthread_join( pid_capture, NULL );
    pthread_join( pid_infer, NULL );

    io_set_running(false);
    pthread_join( pid_io, NULL );

    printf("DMS exit safely.\n");

    return 0;
}