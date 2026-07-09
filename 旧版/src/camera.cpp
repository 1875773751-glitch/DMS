#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/videodev2.h>
#include <pthread.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <errno.h>
#include <strings.h>  // strcasecmp

# define DMS_VIDEO_DEV "/dev/video0"    // 虚拟机对应设备

// 定义一个全局变量来封装摄像头相关的数据
struct CameraCtx {
    int fd;                     // 摄像头文件描述符
    unsigned char *buffers[4];  // 映射后的4个内存地址
    unsigned int lengths[4];    // 4个缓冲区的长度
    int width;                  // 摄像头宽
    int height;                 // 摄像头高
    uint32_t pixfmt;            // 采用的像素格式
    int fps;                    // 配置/期望的fps
};

// 引入多线程全局变量
extern pthread_mutex_t g_mutex;
extern pthread_cond_t g_cond;
extern cv::Mat g_shared_frame; 
extern bool g_has_new_frame;

/*
    从环境变量中获取字符串值,如果不存在则返回默认值
    static: 限定函数作用域为当前源文件,避免链接冲突
    const char *: 返回只读字符串指针,防止修改返回值
    例如:PATH=/usr/bin:/bin,返回值指向"/usr/bin:/bin" 字符串的第一个字符 '/'
    参数key: 要查找的环境变量名称
    参数defv: 默认返回值
 */
static const char *env_str( const char *key, const char *defv ){
    const char *v = getenv( key );      // 获取环境变量值
    return ( v && v[0] ) ? v : defv;    // 检查指针和字符串(首字符不是\0)都非空
}

/*
    从环境变量中获取整数值并转换
    defv: 默认整数值
*/
static int env_int( const char *key, int defv ){
    const char *v = getenv( key );
    return ( v && v[0] ) ? atoi(v) : defv;
}

static double env_float( const char *key, double defv ){
    const char* v = getenv(key);
    return (v && v[0]) ? atof(v) : defv;
}

/* 将像素格式字符串转换为V4L2定义的像素格式常量 */
static uint32_t parse_pixfmt(const char* s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t') ++s;    // 跳过字符串开头的空格和制表符
    if (!strcasecmp(s, "YUYV")) return V4L2_PIX_FMT_YUYV;   // 匹配"YUYV"字符串,返回对应的V4L2格式常量
    if (!strcasecmp(s, "MJPG") || !strcasecmp(s, "MJPEG")) return V4L2_PIX_FMT_MJPEG;   // 匹配"MJPG"或"MJPEG",返回MJPEG格式常量
    return 0;
}

/*
    尝试设置V4L2视频捕获格式
    ctx: 相机上下文结构体指针,包含设备文件描述符fd
    W, H: 请求的宽度和高度(像素)
    req_fmt: 请求的像素格式(V4L2_PIX_FMT_*常量)
*/
static int try_set_fmt(struct CameraCtx* ctx, int W, int H, uint32_t req_fmt) {
    struct v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width       = W;
    fmt.fmt.pix.height      = H;
    fmt.fmt.pix.pixelformat = req_fmt;
    fmt.fmt.pix.field       = V4L2_FIELD_NONE;  // 设置场序为无场(逐行扫描)

    if (ioctl(ctx->fd, VIDIOC_S_FMT, &fmt) < 0) return -1;

    // 读回驱动最终给你的格式/分辨率(非常关键:驱动可能改你请求)
    ctx->width  = fmt.fmt.pix.width;
    ctx->height = fmt.fmt.pix.height;
    ctx->pixfmt = fmt.fmt.pix.pixelformat;
    return 0;
}

/* 尝试设置视频捕获帧率 */
static void try_set_fps(struct CameraCtx* ctx, int fps) {
    ctx->fps = fps;
    struct v4l2_streamparm sp{};
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    sp.parm.capture.timeperframe.numerator   = 1;   // 设置帧间隔时间:分子/分母 = 1/fps 秒
    sp.parm.capture.timeperframe.denominator = fps;

    // 有些UVC不支持设置帧率,可能会失败,因此不设置返回值检查
    ioctl(ctx->fd, VIDIOC_S_PARM, &sp);
}

//将mat写入全局共享帧 并唤醒ai线程
static inline void push_shared_frame(const cv::Mat& bgr, bool deep_copy){
    /* 放入全局共享区(加锁) */
    pthread_mutex_lock( &g_mutex );

    if( deep_copy ) g_shared_frame = bgr.clone();   // 深拷贝
    else g_shared_frame = bgr;   // 浅拷贝
    g_has_new_frame = true;

    pthread_cond_signal( &g_cond ); // 唤醒AI线程
    pthread_mutex_unlock( &g_mutex );
}

/*
    负责初始化摄像头配置 1.打开视频文件 2.查询设备支持的功能 3.按照fmt_list尝试设置格式，像素和 fps
    4.申请缓冲内存 5.用户态mmp虚拟地址映射，缓冲区入队 6.开始视频采集
*/
int camera_init( struct CameraCtx *ctx, const char *dev_path,
                int W, int H, int fps, const char *fmt_list ){
    int ret;
    memset( ctx, 0, sizeof(*ctx) );

    /* 1.打开设备 */
    ctx->fd = open( dev_path, O_RDWR );
    if( ctx->fd < 0 ){
        perror( "dev_path open failed" );
        return -1;
    }

    /* 2.防止误选metadata节点 */
    struct v4l2_capability cap{};   // 定义并初始化V4L2设备能力结构体,查询设备支持的功能
    if (ioctl(ctx->fd, VIDIOC_QUERYCAP, &cap) == 0) {
        /*
            优先使用device_caps字段(新驱动),否则回退到capabilities字段(旧驱动)
            1.capabilities是以前版本,直接包含所有功能的字段,capabilities = [设备功能 + 总线类型 + 访问方式]
            2.现在版本中将这些功能分开为了device_caps和capabilities
            capabilities = [总线类型 + 基础访问方式]  主要是基础设施
            device_caps = [设备功能]  专门放设备功能
        */
        uint32_t dc = cap.device_caps ? cap.device_caps : cap.capabilities;
        /* 检查两个必备能力,支持视频捕获和支持流式I/O */
        if (!(dc & V4L2_CAP_VIDEO_CAPTURE) || !(dc & V4L2_CAP_STREAMING)) {
            fprintf(stderr, "[cam] not a capture+stream node: %s\n", dev_path);
            close(ctx->fd);
            errno = EINVAL;
            return -1;
        }
    }

    /* 3.按fmt_list尝试设置格式 */
    bool ok = false;
    /* 检查格式列表是否存在且非空字符串 */
    if (fmt_list && fmt_list[0]) {
        char tmp[128];
        strncpy( tmp, fmt_list, sizeof(tmp)-1 );
        tmp[sizeof(tmp)-1] = 0;

        /*
            使用strtok按逗号分割格式字符串
            strtok(tmp, ","): 第一次调用,用逗号分割tmp字符串,返回第一个子串
            tok: 循环条件,当strtok返回NULL时停止(没有更多子串)
            strtok(nullptr, ","): 后续调用,继续分割剩余字符串
            strtok会修改原字符串,将逗号替换为\0
        */
        for (char* tok = strtok(tmp, ","); tok; tok = strtok(nullptr, ",")) {
            uint32_t pf = parse_pixfmt(tok);//把字符串转换成内核看得懂的宏
            if (!pf) continue;
            /* 尝试设置像素格式,成功则设置ok=true并跳出循环 */
            if (try_set_fmt(ctx, W, H, pf) == 0) { ok = true; break; }
        }
    }

    /* 兜底策略: 如果用户提供的格式列表都失败,尝试两种最常用的格式 */
    if (!ok && try_set_fmt(ctx, W, H, V4L2_PIX_FMT_YUYV)  == 0) ok = true;
    if (!ok && try_set_fmt(ctx, W, H, V4L2_PIX_FMT_MJPEG) == 0) ok = true;

    /* 所有格式尝试都失败后的错误处理 */
    if (!ok) {
        fprintf(stderr, "[cam] VIDIOC_S_FMT failed (all formats). dev=%s\n", dev_path);
        close(ctx->fd);
        return -1;
    }

    /* 4.fps 尽力设置 内核不一定支持*/
    
    try_set_fps(ctx, fps);

    /* 5.申请缓冲(此时内核只是在物理内存里分配了空间,但程序还不知道这些空间在哪里) */
    struct v4l2_requestbuffers req = {0};
    req.count = 4;  // 设置请求的帧缓冲个数
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; // 设置请求的帧缓冲类型
    req.memory = V4L2_MEMORY_MMAP;  // 设置请求的帧缓冲内存的映射方式
    ret = ioctl( ctx->fd, VIDIOC_REQBUFS, &req );
    if( ret < 0 ){
        printf( "Request Queue space failed \n" );
        return -1;
    }

    /* 6.内存映射 */
    for( int i = 0; i < 4; i++ ){
        /* 这里的buf相当于是每次循环都清空,通过index来判断是属于哪一个缓冲区 */
        struct v4l2_buffer buf = {0};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;  // 指定要操作哪个缓冲区

        ret = ioctl( ctx->fd, VIDIOC_QUERYBUF, &buf );  // 询问内核第i个缓冲区的详细信息,信息存入buf中
        if( ret < 0 ){
            printf( "Kernel space queue failed\n" );
            return -1;
        }
        ctx->lengths[i] = buf.length;   // buf中的length是驱动根据视频格式和分辨率计算得出
        /*
            mmap 的作用是将内核空间的地址映射到用户空间。
            映射成功后，ctx->buffers[i] 就指向了内核的那块内存,之后操作这个指针就是操作内核里的图像数据
        */
        ctx->buffers[i] = (unsigned char *)mmap( NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, buf.m.offset );
        if (ctx->buffers[i] == MAP_FAILED) {
            perror("mmap");
            close(ctx->fd);
            return -1;
        }

        // 入队
        ret = ioctl( ctx->fd, VIDIOC_QBUF, &buf );
        if( ret < 0 ){
            printf( "ioctl error:VIDIOC_QBUF\n" );
            return -1;
        }
    }

    /* 7.开启视频采集 */
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ret = ioctl( ctx->fd, VIDIOC_STREAMON, &type );
    if( ret < 0 ){
        printf( "ioctl error:VIDIOC_STREAMON\n" );
        close( ctx->fd );
        return -1;
    }

    return 0;
}

/*
    从视频文件读取帧,模拟摄像头数据流
    file_path: 视频文件路径
    W, H: 期望的输出分辨率(≤0表示使用原始尺寸)
    fps: 期望的播放帧率(≤0表示使用原始帧率)
    loop: 是否循环播放(非0为循环)
    speed: 播放速度倍率(1.0为正常速度)
*/
static void *capture_from_file( const char* file_path,int W, int H, int fps,int loop, double speed ){
    /* 检查文件路径是否为空或者空字符串 */
    if (!file_path || !file_path[0]) {
        fprintf(stderr, "[file] DMS_VIDEO_FILE is empty\n");
        return NULL;
    }

    /* 使用OpenCV的VideoCapture打开视频文件 */
    cv::VideoCapture cap(file_path);
    if (!cap.isOpened()) {
        fprintf(stderr, "[file] cannot open video: %s\n", file_path);
        return NULL;
    }

    /* 获取视频原始帧率,如果原始帧率无效(≤0.001),使用默认25fps */
    double src_fps = cap.get(cv::CAP_PROP_FPS);
    if (src_fps <= 1e-3) src_fps = 25.0;

    /*
        确定播放帧率:优先使用用户指定的fps,否则使用原始帧率
        检查速度倍率有效性,无效时使用1.0倍速
        最终播放帧率 = 基础帧率 × 速度倍率
    */
    double play_fps = (fps > 0) ? (double)fps : src_fps;
    if (speed <= 1e-6) speed = 1.0;
    play_fps *= speed;

    /*
        计算帧间延迟(毫秒):1000ms ÷ 帧率
        真实摄像头有物理限制,输出固定帧率从文件读取时,需要人为添加延迟来模拟这种限制
        防止除以0,如果帧率太低则使用33ms(约30fps)
        确保延迟不小于1ms
    */
    int delay_ms = (play_fps > 1e-3) ? (int)(1000.0 / play_fps) : 33;   // 得到帧间间隔,并防止帧间间隔太大
    if (delay_ms < 1) delay_ms = 1; // 防止帧间间隔太小

    printf("[file] open=%s  src_fps=%.2f  play_fps=%.2f  loop=%d  resize=%dx%d\n",
           file_path, src_fps, play_fps, loop, W, H);

    /* 无限循环读取视频帧 */
    cv::Mat frame;
    while (1) {
        /*
            读取一帧,失败或帧为空时:
            1.如果需要循环:重置视频位置到开头(第0帧)继续播放
            2.不需要循环:跳出循环结束函数
        */
        if (!cap.read(frame) || frame.empty()) {
            if (loop) {
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                continue;
            }
            break;
        }

        /* 当指定了有效的W,H且与原始尺寸不同时,使用OpenCV的resize函数调整到目标尺寸 */
        if (W > 0 && H > 0 && (frame.cols != W || frame.rows != H)) {
            cv::resize(frame, frame, cv::Size(W, H));
        }

        push_shared_frame(frame, true);
        usleep(delay_ms * 1000);    // 控制播放速度:暂停指定时间(微秒),模拟实时流的帧间隔
    }

    return NULL;
}


static void* capture_from_camera(const char* dev,int W, int H, int fps,const char* fmt_list){
    int ret;
    struct CameraCtx ctx;
    memset(&ctx, 0, sizeof(ctx));

    if( camera_init( &ctx, dev, W, H, fps, fmt_list ) < 0 ){
        perror( "camera_init error" );
        return NULL;
    }
    printf( "camera_init ok, dev=%s  %dx%d  fps=%d  fmt=%c%c%c%c\n",
        dev, ctx.width, ctx.height, ctx.fps,
        (ctx.pixfmt)&0xFF, (ctx.pixfmt>>8)&0xFF, (ctx.pixfmt>>16)&0xFF, (ctx.pixfmt>>24)&0xFF);

    while(1){
        /* 每次循环都重新初始化buf */
        struct v4l2_buffer buf = {0};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;//指定缓冲区的类型 = 摄像头采集的视频画面
        buf.memory = V4L2_MEMORY_MMAP; //内存映射

        /* 1.从内核队列取出一帧数据(DQBUF) */
        ret = ioctl( ctx.fd, VIDIOC_DQBUF, &buf );
        if( ret < 0 ){
            printf( "ioctl error:VIDIOC_DQBUF\n" );
            usleep(1000);   // 休眠避免死循环刷屏
            continue;
        }

        /*
            ctx.buffers[buf.index]里就是最新的画面数据
            格式是YUYV(YUV422)
        */
        /*
            buffers 在camera_init中就完成了虚拟地址的映射 内核自动往里面写数据 只需要拿到
            内核返回的buf.index 就能进行数据的读取
        */
        
        
        unsigned char *raw_data = ctx.buffers[buf.index];

        /* 2.数据转换 */
        /*
            将V42L摄像头捕获的原始数据(YUYV或MJPEG格式)转换为OpenCV标准BGR格式的Mat对象
            处理格式转换失败的情况,确保程序稳定运行
        */
        /*
            创建了一个OpenCV的Mat对象,用于包装YUYV格式的原始数据(不拷贝数据,只是包装)
            raw_data:指向原始数据的指针
            YUYV的2字节/像素正好对应CV_8UC2
        */
        
        cv::Mat BGR_img;
        if( ctx.pixfmt == V4L2_PIX_FMT_YUYV ){
            cv::Mat YUYV_img( ctx.height, ctx.width, CV_8UC2, raw_data );
            /*
                不用深拷贝的原因:
                每次创建新Mat对象，使用独立内存，即每次创建的BGR_img使用的内存是不一样的：
                raw_data（驱动缓冲区）→ YUYV_img（新Mat头）→ BGR_img（新分配内存）
            */
              
            /*
                cvtColor已经自动做了 新内存分配，生成的BGR_img是完全独立的新图像，和摄像头的
                缓冲区彻底隔离，没有被改写的风险。
            */
            cv::cvtColor(YUYV_img, BGR_img, cv::COLOR_YUV2BGR_YUY2); // 调用OpenCV转换(YUV2BGR_YUYV)
        }
        else if( ctx.pixfmt == V4L2_PIX_FMT_MJPEG ){
            /*
                创建JPEG压缩数据的Mat对象
                1: 行数(1行,因为压缩数据是连续的字节流)
                (int)buf.bytesused: 列数(缓冲区中实际使用的字节数)
                CV_8UC1: 单通道8位无符号整数
                raw_data: 指向原始JPEG数据的指针
            */
            cv::Mat MJPG( 1, (int)buf.bytesused, CV_8UC1, raw_data );
            /*
                JPEG解码函数:
                MJPG: 包含JPEG压缩数据的Mat对象
                cv::IMREAD_COLOR: 解码标志,指定解码为彩色BGR格式(3通道)
            */
            BGR_img = cv::imdecode(MJPG, cv::IMREAD_COLOR);

            if (BGR_img.empty()) {
                // 解码失败就丢掉这一帧
                ioctl(ctx.fd, VIDIOC_QBUF, &buf);
                continue;
            }
        }
         else {
            // 不支持的格式直接丢
            ioctl(ctx.fd, VIDIOC_QBUF, &buf);
            continue;
        }

        // 可选:强制统一输出尺寸(你用 DMS_W/H 控制)  resize 直接覆盖原图
        if (W > 0 && H > 0 && (BGR_img.cols != W || BGR_img.rows != H)) {
            cv::resize(BGR_img, BGR_img, cv::Size(W, H)); 
        }

        push_shared_frame( BGR_img, false );
        /*
            BGR_img 是循环内局部变量，每次都会生成新的数据
            OpenCV Mat 的引用计数保证了像素数据在被其他 Mat 持有时不会释放
        */

        /* 4.缓冲区还给内核(QBUF) */
        ret = ioctl( ctx.fd, VIDIOC_QBUF, &buf );
        if( ret < 0 ){
            printf( "ioctl error:VIDIOC_QBUF\n" );
        }

    }
    return NULL;

}

//捕捉线程线程函数，可选择默认camera模式 或者 文件模式
void *thread_capture_func( void *arg ){
    const char* input_mode = env_str("DMS_INPUT", "cam");      // cam/file
    const char* file_path  = env_str("DMS_VIDEO_FILE", "");    // file 模式路径
    int loop = env_int("DMS_LOOP", 1);
    double speed = env_float("DMS_SPEED", 1.0);

    const char *dev = env_str( "DMS_VIDEO_DEV", DMS_VIDEO_DEV );    // 默认使用宏定义
    int W = env_int( "DMS_W", 640 );    // 输出图像的宽和高
    int H = env_int( "DMS_H", 480 );
    int fps = env_int( "DMS_FPS", 30 );
    const char* fmt_list = env_str("DMS_FMT", "YUYV,MJPG");

    //字符串相等返回0
    if (!strcasecmp(input_mode, "file")) {
        return capture_from_file(file_path, W, H, fps, loop, speed);
    } else {
        return capture_from_camera(dev, W, H, fps, fmt_list);
    }
}
