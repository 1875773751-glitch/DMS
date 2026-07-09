#include "detector.h"

#include <opencv2/dnn/dnn.hpp>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <string.h>
#include <cmath>

// ---- debug统计:每隔N帧输出一次最大值 ----
static float g_dbg_max_obj   = 0.f; // 记录遍历过程中遇到的最大objectness值
static float g_dbg_max_cls   = 0.f; // 记录遍历过程中遇到的最大类别分数(person类)
static float g_dbg_max_score = 0.f;  // 记录遍历过程中遇到的最大综合分数(obj*cls)

/* 工具函数:将任意实数映射到(0,1)区间,YOLO输出需要此转换 */
static inline float sigmoidf(float x) {
    return 1.f / (1.f + std::exp(-x));
}

/* 工具函数:将整数值限制在[lo, hi]范围内,防止框坐标越界 */
static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
    锚框
    6个数字:表示3个Anchor框的尺寸,每2个数字为一组(宽度,高度)
    在YOLO中,Anchor是预定义的一组边界框尺寸,用于:
    1.帮助模型更快地学习预测目标的位置和大小
    2.每个Anchor对应一个特定的目标尺度(如小物体、中物体、大物体)
    3.模型会在每个特征图位置上基于这些Anchor来调整预测框的位置和大小
*/
static const int ANCHOR0[6] = {10, 13, 16, 30, 33, 23};       // stride 8
static const int ANCHOR1[6] = {30, 61, 62, 45, 59, 119};      // stride 16
static const int ANCHOR2[6] = {116, 90, 156, 198, 373, 326};  // stride 32

/* 解码函数 */
static void decode_yolov5_head(
    const cv::Mat& feat,    // 输入特征图,形状[1,255,H,W],其中1表示批次(同时处理多少张图像),float32
    int stride,             // 特征图步长(8/16/32),表示下采样倍数
    const int* anchors6,    // 当前stride对应的anchors数组(6个int)
    float score_thres,      // 得分阈值,过滤低置信度检测
    int num_classes,        // 类别数量(固定80,但只用person类)
    float scale, int pad_w, int pad_h,  // letterbox缩放和填充参数
    const cv::Mat& orig,    // 原始图像,用于框坐标裁剪
    std::vector<cv::Rect>& boxes,   // 输出:检测框
    std::vector<float>& scores,     // 输出:对应分数 
    std::vector<int>& class_ids     // 输出:对应类别ID
) {
    /* 获取特征图信息 */
    /*
        通道数,应为255 (3*(5+80))
        3个锚点,5个锚点预测[中心x偏移,中心y偏移,宽度,高度,物体置信度],80个数据集的类别
    */
    int C = feat.size[1];
    int H = feat.size[2];  // 特征图高度
    int W = feat.size[3];  // 特征图宽度
    int hw = H * W;        // 特征图像素总数

    const float* data = (const float*)feat.data; // 特征图数据指针

    // 每个 anchor 的通道块长度
    const int step = 5 + num_classes;   // 每个锚点的通道块长度,5个信息+80种类别
    const int anchor_num = 3;   // 锚点数量(每个特征图位置有3个锚点)

    // C 应该是 anchor_num * step(255)
    if (C != anchor_num * step) return; // 检查通道数是否正确

    /* 遍历特征图 */
    for (int a = 0; a < anchor_num; ++a) {  // 对特征图的同一个位置,用3个不同大小的"模板"分别试一遍
        int ch_base = a * step; // 当前锚点的通道基址偏移

        for (int i = 0; i < H; ++i) {   // 遍历特征图高度方向
            for (int j = 0; j < W; ++j) {   // 遍历特征图宽度方向
                int idx = i * W + j;    // 一维化后的像素索引

                /*
                    获取原始预测值
                    预测框是画在原图上的,特征图上的每个像素点就对应原图上的一个网格区域
                    tx，ty这些值全是神经网络跑出来的原始数据
                    它是原图网格左上角那个像素对应神经网络识别出来的物体中心点的偏移

                    tx、ty:中心点偏移量,物体中心相对于当前网格左上角,在水平方向上的相对位置偏移量
                    tw、th:宽度和高度偏移量
                    to:物体置信度(objectness)
                    索引计算:(ch_base + offset) * hw + idx 访问特定锚点的特定通道
                */
                float tx = data[(ch_base + 0) * hw + idx];
                float ty = data[(ch_base + 1) * hw + idx];
                float tw = data[(ch_base + 2) * hw + idx];
                float th = data[(ch_base + 3) * hw + idx];
                float to = data[(ch_base + 4) * hw + idx];

                float obj = sigmoidf(to);   // 经过sigmoid激活的物体置信度
                if (obj < 0.05f) continue;   // 快速过滤低置信度预测,提高性能

                // 只算 person:COCO class 0
                float tc0  = data[(ch_base + 5 + 0) * hw + idx]; // 第0个类别(person)的原始预测值
                float cls0 = sigmoidf(tc0); // 经过sigmoid激活的类别置信度

                float score = obj * cls0;   // 综合得分(物体置信度×类别置信度)

                // debug 统计(每30帧在 detector_detect 里打印)
                g_dbg_max_obj   = std::max(g_dbg_max_obj, obj); // 全局最大物体置信度
                g_dbg_max_cls   = std::max(g_dbg_max_cls, cls0);// 全局最大类别置信度
                g_dbg_max_score = std::max(g_dbg_max_score, score); // 全局最大综合得分

                if (score < score_thres) continue;  // 基于阈值过滤低得分检测

                // 解码边界框坐标
                int best_id = 0;  // 最佳类别ID(固定为0,只检测person)

                /*
                    解码中心点坐标
                    (sigmoid(t) * 2 - 0.5 + grid_index) * stride
                    bx、by:解码后的中心点坐标(相对于640×640输入)
                */
                float bx = (sigmoidf(tx) * 2.f - 0.5f + j) * stride;
                float by = (sigmoidf(ty) * 2.f - 0.5f + i) * stride;

                /*
                    解码宽度和高度
                    pow(sigmoid(t) * 2, 2) * anchor_size
                    bw、bh:解码后的宽度和高度
                    anchors6[a * 2 + 0]:当前锚点的宽度
                    anchors6[a * 2 + 1]:当前锚点的高度
                */
                float bw = std::pow(sigmoidf(tw) * 2.f, 2.f) * anchors6[a * 2 + 0];
                float bh = std::pow(sigmoidf(th) * 2.f, 2.f) * anchors6[a * 2 + 1];

                /* 计算矩形坐标,矩形的左上角坐标 */
                float x1 = bx - bw * 0.5f;
                float y1 = by - bh * 0.5f;

                /* 映射回原图坐标,去除letterbox填充并缩放回原图尺寸 */
                float x = (x1 - pad_w) / scale; // 原图中左上角坐标
                float y = (y1 - pad_h) / scale;
                float ww = bw / scale;  // 原图中宽和高
                float hh = bh / scale;

                float frame_area = (float)orig.cols * (float)orig.rows;
                float box_area   = ww * hh;
                // 过滤掉明显不可能的“整屏/超大框”
                if (box_area > 0.80f * frame_area) continue;
                if (ww > 1.10f * orig.cols || hh > 1.10f * orig.rows) continue;

                int left   = (int)std::round(x);
                int top    = (int)std::round(y);
                int right  = (int)std::round(x + ww);
                int bottom = (int)std::round(y + hh);

                /* 转换为整数坐标并计算右下角,边界裁剪,确保坐标在图像范围内 */
                left   = clampi(left,   0, orig.cols - 1);
                top    = clampi(top,    0, orig.rows - 1);
                right  = clampi(right,  0, orig.cols - 1);
                bottom = clampi(bottom, 0, orig.rows - 1);

                /* 过滤无效框 */
                if (right <= left || bottom <= top) continue;

                /* 计算框的位置 */
                boxes.emplace_back(cv::Rect(cv::Point(left, top), cv::Point(right, bottom)));
                scores.emplace_back(score);
                class_ids.emplace_back(best_id);
            }
        }
    }
}


static cv::dnn::Net g_net;  // g_net:OpenCV神经网络对象,存储加载的神经网络模型
static bool g_inited = false;   // 初始化标志,记录检测器是否初始化
static std::vector<std::string> g_labels;   // 标签名称向量,存储类别名称(如"person"、"car"等)

// 模型输入尺寸
static const int   INPUT_W = 640;
static const int   INPUT_H = 640;
static const float SCORE_THRESH = 0.40f;  // 置信度阈值,过滤低置信度的检测框
static const float NMS_THRESH_F = 0.35f;  // NMS阈值,控制重叠框的抑制程度,当两个框重叠度≥35%时,保留置信度高的

/*
    加载标签文件的辅助函数:将打开的标签文件中所有非空行的标签依次存到g_labels向量里
    path:标签文件路径
*/
static bool load_labels(const char* path) {
    std::ifstream ifs(path);    // 输入文件流
    if (!ifs.is_open()) return false;

    g_labels.clear();   // 清空现有标签向量
    std::string line;   // 存储每行内容的字符串

    // 逐行读取文件,非空行添加到标签向量
    while (std::getline(ifs, line)) {
        if (!line.empty()) g_labels.push_back(line);
    }
    return !g_labels.empty();
}

/* Letterbox:将任意大小的图像,按照保持宽高比的方式,缩放并放置在640×640的灰色背景中央 */
/*
    letterbox预处理函数
    src:输入图像
    dst:输出图像
    scale:缩放比例(输出参数)
    pad_w、pad_h:填充宽度和高度(输出参数)
*/
static void letterbox(const cv::Mat& src, cv::Mat& dst,
                      float& scale, int& pad_w, int& pad_h)
{
    int w = src.cols, h = src.rows;
    float r = std::min(INPUT_W / (float)w, INPUT_H / (float)h);
    
    // 缩放后的尺寸
    int new_w = (int)std::round(w * r);
    int new_h = (int)std::round(h * r);

    // 按比例缩放图像
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h));

    // 计算左右和上下填充量
    pad_w = (INPUT_W - new_w) / 2;
    pad_h = (INPUT_H - new_h) / 2;

    // 创建目标图像(灰色填充)
    dst = cv::Mat(INPUT_H, INPUT_W, src.type(), cv::Scalar(114, 114, 114));

    // 将缩放后的图像复制到目标图像中央
    resized.copyTo(dst(cv::Rect(pad_w, pad_h, new_w, new_h)));

    // 将缩放比例保存到输出参数
    scale = r;
}

/*
    检测器初始化函数
    model_path:ONNX模型文件路径
*/
int detector_init(const char* model_path)
{
    try {
        g_net = cv::dnn::readNetFromONNX(model_path);   // 从ONNX文件加载网络模型

        /*
            设置推理后端和目标,使用OpenCV自带的推理引擎,在CPU上运行
            模型:YOLOv5神经网络的结构和权重,定义了要计算什么
            后端:执行神经网络计算的软件库或框架,定义了由谁来执行计算
            目标:执行计算的硬件设备,定义了在哪里执行计算
        */
        g_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        g_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    } 
    // 异常处理,加载失败时返回错误
    catch (const std::exception& e) { 
        printf("[detector] readNetFromONNX failed: %s\n", e.what());
        return -1;
    }

    // 尝试加载标签文件,失败则只使用类别ID
    const char* lp = getenv("DMS_LABELS");
    if (!lp || !lp[0]) lp = "../model/coco_80_labels_list.txt";

    if (!load_labels(lp)) {
        printf("[detector] warning: label file not found (%s), will use class id\n", lp);
    }

    // 设置初始化标志并返回成功
    g_inited = true;
    printf("[detector] OpenCV DNN init ok: %s\n", model_path);
    return 0;
}

/* 检测函数 */
/*
    frame_bgr:输入图像
    out:检测结果结构体
*/
int detector_detect(const cv::Mat& frame_bgr, detect_result_group_t& out)
{
    memset(&out, 0, sizeof(out));
    if (!g_inited || frame_bgr.empty()) return -1;  // 检查初始化状态和输入图像

    /* 
        1.预处理:letterbox -> blob 
        scale:缩放比例
        pad_w、pad_h:填充量
        input:预处理后的图像
    */
    float scale = 1.0f;
    int pad_w = 0, pad_h = 0;
    cv::Mat input;
    letterbox(frame_bgr, input, scale, pad_w, pad_h);

    /*
        blob是神经网络的标准化输入格式,blobFromImage函数的作用就是:
        把任意格式的图像,转换成神经网络能直接处理的标准化数据格式
        input:输入图像
        1.0/255.0:缩放因子(归一化到0-1)
        cv::Size(INPUT_W, INPUT_H):目标尺寸
        cv::Scalar():均值减法(无)
        true:交换RGB通道(OpenCV默认BGR,YOLO需要RGB)
        false:不裁剪
    */
    cv::Mat blob = cv::dnn::blobFromImage(
        input, 1.0/255.0, cv::Size(INPUT_W, INPUT_H),
        cv::Scalar(), true, false
    );

    /* 2.推理 */
    g_net.setInput(blob);   // 将预处理后的blob数据设置为神经网络的输入
    /*
        执行神经网络前向传播
        outputs:输出向量,存储所有输出层的结果
        g_net.getUnconnectedOutLayersNames():获取所有输出层的名称
    */
    std::vector<cv::Mat> outputs;
    g_net.forward(outputs, g_net.getUnconnectedOutLayersNames());
    if (outputs.empty()) return 0;

    /*
        确定类别数
        1.如果标签向量不为空:使用标签数量作为类别数
        2.如果标签向量为空:默认使用80
    */
    int num_classes = !g_labels.empty() ? (int)g_labels.size() : 80;

    /*
        收集所有输出层的候选框并预分配内存空间
        boxes:存储检测框的坐标
        scores:存储检测置信度
        class_ids:存储检测到的类别ID
    */
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;
    boxes.reserve(512);
    scores.reserve(512);
    class_ids.reserve(512);

    // 只打印一次所有输出的shape
    static bool printed_all = false;
    if (!printed_all) {
        printf("[detector] outputs.size()=%zu\n", outputs.size());  // 打印输出向量的数量
        for (size_t k = 0; k < outputs.size(); ++k) {
            auto &m = outputs[k];
            printf("[detector] out[%zu] dims=%d shape=", k, m.dims);
            for (int d = 0; d < m.dims; ++d) {
                printf("%d%s", m.size[d], (d == m.dims - 1) ? "\n" : "x");
            }
        }
        printed_all = true;
    }

    /* 遍历每个输出层进行解码,神经网络会输出三种不同步长的特征图 */
    for (auto &det : outputs) {
        if (det.depth() != CV_32F) det.convertTo(det, CV_32F);

        /*
            YOLOv5 head 输出:1x255xHxW
            必须为4维,第一维(批次)为1,第二维(通道)为255(3x85)
        */
        if (det.dims == 4 && det.size[0] == 1 && det.size[1] == 255) {
            int H = det.size[2];
            int W = det.size[3];

            if (H == 80 && W == 80) {
                decode_yolov5_head(det, 8,  ANCHOR0, SCORE_THRESH, num_classes,
                                scale, pad_w, pad_h, frame_bgr,
                                boxes, scores, class_ids);
            } else if (H == 40 && W == 40) {
                decode_yolov5_head(det, 16, ANCHOR1, SCORE_THRESH, num_classes,
                                scale, pad_w, pad_h, frame_bgr,
                                boxes, scores, class_ids);
            } else if (H == 20 && W == 20) {
                decode_yolov5_head(det, 32, ANCHOR2, SCORE_THRESH, num_classes,
                                scale, pad_w, pad_h, frame_bgr,
                                boxes, scores, class_ids);
            } else {
                // 其他尺寸暂不处理
            }
        }
        // 如果你的 onnx 是“最终Nx85输出”那种,这里可以加 fallback(可选)
    }

    /*
        4.NMS
        执行非极大值抑制,去除重叠的检测框
        boxes:检测框向量,包含所有候选框的位置
        scores:置信度向量,对应每个框的得分
        SCORE_THRESH:置信度阈值(0.40f),低于此阈值的框不参与NMS
        NMS_THRESH_F:NMS阈值(0.35f),控制框重叠度的抑制标准
        keep:输出参数,存储保留框的索引
    */
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, SCORE_THRESH, NMS_THRESH_F, keep);

    /* debug:每30帧打印一次调试信息 */
    static int dbg_frame = 0;
    dbg_frame++;
    if (dbg_frame % 30 == 0) {
        printf("[dbg] cand=%zu keep=%zu max_obj=%.3f max_cls=%.3f max_score=%.3f\n",
            boxes.size(), keep.size(),
            g_dbg_max_obj, g_dbg_max_cls, g_dbg_max_score);

        g_dbg_max_obj = g_dbg_max_cls = g_dbg_max_score = 0.f;
    }

    /* 可选:只保留一个框(最高分那个) */
    // if (keep.size() > 1) keep.resize(1);

    /* 5.填充输出结构 */
    int count = 0;
    for (int idx : keep) {
        if (count >= OBJ_NUMB_MAX_SIZE) break;  // 限制最多输出的检测结果数量,要小于最大检测结果数

        /*
            获取当前框的信息
            r:检测框的矩形引用(cv::Rect)
            cid:类别ID(整型)
            sc:置信度分数(浮点型)
        */
        const auto& r = boxes[idx];
        int cid = class_ids[idx];
        float sc = scores[idx];

        out.results[count].box.left   = r.x;
        out.results[count].box.top    = r.y;
        out.results[count].box.right  = r.x + r.width;
        out.results[count].box.bottom = r.y + r.height;
        out.results[count].prop = sc;

        // 填充类别名称
        if (cid >= 0 && cid < (int)g_labels.size()) {
            strncpy(out.results[count].name, g_labels[cid].c_str(), OBJ_NAME_MAX_SIZE - 1);
            out.results[count].name[OBJ_NAME_MAX_SIZE - 1] = '\0';
        } else {
            snprintf(out.results[count].name, OBJ_NAME_MAX_SIZE, "id%d", cid);
        }
        count++;
    }
    out.count = count;
    return 0;
}