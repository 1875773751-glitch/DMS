#pragma once

#include <cstdlib>
#include <string>


/*
    通过静态方法 从环境变量中加载配置，无环境变量时使用默认值

    平台显示配置
        headless 是否强制无界面模式      默认false
        gui 是否启动GUI界面（需要同时满足 非headless; DMS_GUI = 1; 存在显示服务）    默认false
        waitkey_ms 图像显示等待时间（至少1ms才能完成画面的渲染）     默认1ms

    业务核心配置
        cooldown_ms 冷却时间        默认5000ms
        nominal_fps 默认帧率        默认30fps

    输出配置
        out_video 输出视频文件路径      默认空
        out_fps 输出视频帧率      0表示复用nominal_fps

    CAN总线配置
        can_name CAN设备名     默认"vcan0"

    上游模式配置

    模型配置
        model_path 模型文件路径
*/



namespace dms_env {

inline int env_int(const char* key, int defv) {
    const char* v = std::getenv(key);
    return (v && v[0]) ? std::atoi(v) : defv;
}

inline double env_double(const char* key, double defv) {
    const char* v = std::getenv(key);
    return (v && v[0]) ? std::atof(v) : defv;
}

inline const char* env_str(const char* key, const char* defv) {
    const char* v = std::getenv(key);
    return (v && v[0]) ? v : defv;
}

}

//配置结构体
struct DmsConfig {
    //平台/显示
    bool headless = false;  // DMS_HEADLESS = 1 强制 headless
    bool gui = false;       //是否启动gui页面
    int waitkey_ms = 1;     //图像显示等待事件 （至少1ms才能完成画面渲染） 

    int cooldown_ms = 5000; //冷却时间
    double nominal_fps = 30.0;//默认帧率

    std::string out_video;  //输出视频文件路径
    double out_fps = 0.0;   //输出视频帧率

    bool rtsp_enable = false;   
    std::string rtsp_url;
    double rtsp_fps = 0.0;
    int rtsp_bitrate = 2000000;
    int rtsp_width = 0;
    int rtsp_height = 0;
    std::string rtsp_encoder = "mpph264enc";
    std::string rtsp_pipeline;

    std::string can_name = "vcan0"; //CAN设备名

    bool upstream_real = false; //是否真实上游模式

    std::string model_path = "./model/yolov5s.onnx";    //模型文件路径

    static DmsConfig FromEnv() {
        DmsConfig c;
        // 读取环境变量DMS_HEADLESS，默认为0
        //headless是强制关闭GUI的开关
        c.headless = (dms_env::env_int("DMS_HEADLESS", 0) != 0);

        // GUI：需要 DMS_GUI=1 且有显示服务
        int want_gui = dms_env::env_int("DMS_GUI", 0);
        const char* disp = std::getenv("DISPLAY");
        const char* way = std::getenv("WAYLAND_DISPLAY");
        bool has_display = (disp && disp[0]) || (way && way[0]);
        /*
            GUI启用条件：
                1).不是headless模式
                2).DMS_GUI=1
                3).存在显示服务（DISPLAY或WAYLAND_DISPLAY）
        */
        c.gui = (!c.headless) && want_gui && has_display;

        c.waitkey_ms = dms_env::env_int("DMS_WAITKEY", 1);
        c.cooldown_ms = dms_env::env_int("DMS_COOLDOWN_MS", 5000);
        c.nominal_fps = dms_env::env_double("DMS_FPS", 30.0);

        c.out_video = dms_env::env_str("DMS_OUT_VIDEO", "");
        c.out_fps = dms_env::env_double("DMS_OUT_FPS", 0.0);

        c.rtsp_enable = (dms_env::env_int("DMS_RTSP_ENABLE", 0) != 0);
        c.rtsp_url = dms_env::env_str("DMS_RTSP_URL", "");
        c.rtsp_fps = dms_env::env_double("DMS_RTSP_FPS", 0.0);
        c.rtsp_bitrate = dms_env::env_int("DMS_RTSP_BITRATE", 2000000);
        c.rtsp_width = dms_env::env_int("DMS_RTSP_WIDTH", 0);
        c.rtsp_height = dms_env::env_int("DMS_RTSP_HEIGHT", 0);
        c.rtsp_encoder = dms_env::env_str("DMS_RTSP_ENCODER", "mpph264enc");
        c.rtsp_pipeline = dms_env::env_str("DMS_RTSP_PIPELINE", "");

        c.can_name = dms_env::env_str("DMS_CAN_NAME", "vcan0");

        const char* up = std::getenv("DMS_UPSTREAM");
        c.upstream_real = (up && std::string(up) == "real");

        c.model_path = dms_env::env_str("DMS_MODEL_PATH", "./model/yolov5s.onnx");
        return c;
    }
};
