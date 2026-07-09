#include "platform_io.h"

#include <cstdio>
#include <cstring>

// CAN 相关头文件只在这一层出现
#include <unistd.h>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <net/if.h>
#include <linux/can.h>
#include <linux/can/raw.h>

/*
    创建一个CAN总线套接字并绑定到指定网络接口
    ifname - 网络接口名称
*/

//需要了解一下can协议
static int init_can_socket(const char* ifname) {
    // 1.创建原始CAN套接字
    int s = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (s < 0) {
        perror("[can] socket");
        return -1;
    }

    struct ifreq ifr;
    std::memset(&ifr, 0, sizeof(ifr));
    std::strncpy(ifr.ifr_name, ifname, IFNAMSIZ - 1);
    ifr.ifr_name[IFNAMSIZ - 1] = '\0';

    // 2.获取网络接口索引号
    // 把人类可读的网络接口名（如"vcan0"）转换成系统内部使用的索引号
    if (ioctl(s, SIOCGIFINDEX, &ifr) < 0) {
        perror("[can] ioctl(SIOCGIFINDEX)");
        close(s);
        return -1;
    }

    struct sockaddr_can addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;

    // 3.绑定套接字到该接口
    if (bind(s, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("[can] bind");
        close(s);
        return -1;
    }
    return s;
}

PlatformIO::~PlatformIO() {
    deinit();
}

bool PlatformIO::init(const DmsConfig& cfg) {
    deinit();  //清理旧资源
    cfg_ = cfg;

    /*
        设置GUI标志,GUI 仅根据 cfg.gui 决定是否尝试
        将GUI初始化状态设置为未初始化.延迟创建:窗口只在第一次需要显示图像时创建,不是在init时创建
    */ 
    gui_ok_ = cfg_.gui;
    gui_inited_ = false;

    /*
        初始化CAN总线
        函数定义的参数是C风格的const char*,而cfg_.can_name是C++风格的字符串,是一个类
        c_str()进行转换
    */
    can_fd_ = init_can_socket(cfg_.can_name.c_str());
    if (can_fd_ >= 0) {
        std::fprintf(stderr, "[io] CAN ok: if=%s fd=%d\n", cfg_.can_name.c_str(), can_fd_);
    } else {
        std::fprintf(stderr, "[io] CAN disabled (if=%s)\n", cfg_.can_name.c_str());
    }

    // VideoWriter 延迟到第一帧再 open
    writer_inited_ = false; // 标记视频写入器未初始化
    writer_size_ = cv::Size();

    rtsp_.init(cfg_);

    return true;
}

//资源回收
void PlatformIO::deinit() {
    if (gui_inited_) {
        try { cv::destroyAllWindows(); } catch (...) {}
    }
    gui_inited_ = false;
    gui_ok_ = false;

    if (writer_inited_) {
        writer_.release();
        writer_inited_ = false;
    }

    rtsp_.deinit();

    if (can_fd_ >= 0) {
        close(can_fd_);
        can_fd_ = -1;
    }
}

//显示画面 + 读按键 + 异常兜底保护
int PlatformIO::show(const cv::Mat& bgr) {
    if (!gui_ok_) return -1;
    if (bgr.empty()) return -1;

    /*
        异常处理：如果GUI出错，就永久禁用GUI
    */
    try {
        //只创建一次窗口
        if (!gui_inited_) { 
            cv::namedWindow("DMS Monitor", cv::WINDOW_AUTOSIZE);
            gui_inited_ = true;
        }
        cv::imshow("DMS Monitor", bgr); //把图像数据放到窗口的待渲染缓冲区
        int k = cv::waitKey(cfg_.waitkey_ms);//触发事件循环 处理事件队列 渲染缓冲区图像 等待按键输入
        if (k < 0) return -1;
        return (k & 0xFF); // 只提取后八位 获得真正的按键
    } catch (const cv::Exception& e) {
        std::fprintf(stderr, "[io] GUI disabled permanently: %s\n", e.what());
        gui_ok_ = false;
        try { cv::destroyAllWindows(); } catch (...) {}
        return -1;
    }
}

//专门负责录视频 io线程调用
void PlatformIO::writeVideo(const cv::Mat& bgr) {
    if (cfg_.out_video.empty()) return; //是否写了文件输出路径
    if (bgr.empty()) return;//图像矩阵是否有数据

    const double fps = (cfg_.out_fps > 1e-3) ? cfg_.out_fps : cfg_.nominal_fps;

    // 分辨率变化时重建 writer
    if (writer_inited_ && bgr.size() != writer_size_) {
        writer_.release();
        writer_inited_ = false;
    }

    //强制对writer 进行初始化
    if (!writer_inited_) {  
        int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');//编码格式
        writer_.open(cfg_.out_video, fourcc, fps, bgr.size(), true);//创建视频文件 + 设置所有保存参数
        //默认覆盖创建  通过时间戳/序号生成唯一文件名 实现递增创建
        if (!writer_.isOpened()) {
            std::fprintf(stderr, "[io] cannot open video writer: %s\n", cfg_.out_video.c_str());
            return;
        }
        writer_inited_ = true;
        writer_size_ = bgr.size();
        std::fprintf(stderr, "[io] writing video: %s (%.2f fps)\n", cfg_.out_video.c_str(), fps);
    }

    writer_.write(bgr);//真正的写入一帧画面 ，循环调用就能拼接成完整视频
}

//当 AI 检测到驾驶员疲劳 / 分心时，调用这个函数，通过车载 CAN 总线给汽车发送报警信号 ai线程调用
void PlatformIO::pushRtsp(const cv::Mat& bgr) {
    rtsp_.pushFrame(bgr);
}

void PlatformIO::sendDmsWarning() {
    if (can_fd_ < 0) return;

    struct can_frame frame;
    std::memset(&frame, 0, sizeof(frame));
    frame.can_id = 0x123;
    frame.can_dlc = 2;    // 数据长度
    frame.data[0] = 0xFF; // 严重报警
    frame.data[1] = 0x01; // 疲劳类型

    (void)write(can_fd_, &frame, sizeof(frame));
    std::fprintf(stderr, "[CAN] send warning id=0x123\n");
}
