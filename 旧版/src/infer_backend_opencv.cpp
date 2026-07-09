#include "infer_backend.h"

#include "dms_config.h" // dms_env::env_* helpers

#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

// --------------------------- helpers ---------------------------

static inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}


static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* 
    将图像缩放到目标尺寸，保持宽高比，用灰色填充边缘
    这是YOLO等目标检测器的标准预处理方式
    src：输入图像
    dst：输出图像（会修改）
    dst_w, dst_h：目标宽度和高度
    scale：返回实际缩放比例（引用参数）
    pad_w, pad_h：返回左右和上下填充的像素数（引用参数）
*/
/*
    等比例放大源图像，目标图像采用目标宽度和高度来创造MAT对象并用灰度填充，
    最后将放大后的源图像调用copyTo 填充到目标图像中
*/
static void letterbox(const cv::Mat& src, cv::Mat& dst,
                      int dst_w, int dst_h,
                      float& scale, int& pad_w, int& pad_h)
{
    const int w = src.cols;
    const int h = src.rows;
    const float r = std::min(dst_w / (float)w, dst_h / (float)h);

    const int new_w = (int)std::round(w * r);
    const int new_h = (int)std::round(h * r);

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h));

    pad_w = (dst_w - new_w) / 2;
    pad_h = (dst_h - new_h) / 2;

    dst = cv::Mat(dst_h, dst_w, src.type(), cv::Scalar(114, 114, 114));
    resized.copyTo(dst(cv::Rect(pad_w, pad_h, new_w, new_h)));
    scale = r;
}

// --------------------------- Cascade face detector ---------------------------

class FaceDetectorCascade final : public IFaceDetector {
public:
    //explicit 禁止隐式类型转换
    explicit FaceDetectorCascade(std::string cascade_path)
        : cascade_path_(std::move(cascade_path)) {}

    const char* name() const override { return "cascade"; }

    bool init() override {
        if (cascade_path_.empty()) {
            std::fprintf(stderr, "[backend] cascade path empty\n");
            return false;
        }
        ok_ = cc_.load(cascade_path_); // 加载级联分类器文件
        if (!ok_) {
            std::fprintf(stderr, "[backend] cascade load failed: %s\n", cascade_path_.c_str());
        } else {
            std::fprintf(stderr, "[backend] cascade ok: %s\n", cascade_path_.c_str());
        }
        return ok_;
    }

    //选择最大的人脸返回 传统的CV进行人脸检测 速度快 准确率低 鲁棒性差
    bool detect_best(const cv::Mat& bgr, cv::Rect& out_face) override {
        if (!ok_ || bgr.empty()) return false;

        /* 1.预处理 */
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY); // 转为灰度图（级联分类器需要灰度图）
        cv::equalizeHist(gray, gray); // 直方图均衡化（增强对比度）

        /* 2.检测人脸 */
        std::vector<cv::Rect> faces;
        /*
            1.1: 每次缩放比例（1.1倍）
            3: 最小邻居数（只有被多个窗口检测到才算人脸）
            0: 标志位（一般用0）
            cv::Size(60, 60): 最小人脸尺寸
        */
        cc_.detectMultiScale(gray, faces, 1.1, 3, 0, cv::Size(60, 60));
        if (faces.empty()) return false;

        /* 3.选择最大人脸 */
        out_face = *std::max_element(faces.begin(), faces.end(),
                                     [](const cv::Rect& a, const cv::Rect& b) {
                                         return a.area() < b.area();
                                     });
        return true;
    }

private:
    /*Cascade属于传统级联分类器，它输出的是离散的检测结果（非概率），
    并且OpenCV在detectMultiScale内部已经通过滑动窗口合并（groupRectangles）完成了重复框处理，
    因此不需要像YOLO那样进行置信度筛选和NMS后处理。*/
    std::string cascade_path_;
    cv::CascadeClassifier cc_;
    bool ok_ = false;
};

// --------------------------- YOLOv5Face (OpenCV DNN) ---------------------------

class FaceDetectorYoloV5FaceCvDnn final : public IFaceDetector {
public:
    /*
        onnx_path: ONNX模型文件路径
        in_w, in_h: 输入网络的图像宽度和高度
        conf_th: 置信度阈值（过滤低分框）
        nms_th: NMS（非极大值抑制）阈值（去除重叠框）
        swapRB: 是否交换红蓝通道（OpenCV默认BGR，有些模型需要RGB）
    */
    FaceDetectorYoloV5FaceCvDnn(std::string onnx_path,
                                int in_w, int in_h,
                                float conf_th, float nms_th,
                                bool swapRB)
        : onnx_path_(std::move(onnx_path)),
          in_w_(in_w), in_h_(in_h),
          conf_th_(conf_th), nms_th_(nms_th),
          swapRB_(swapRB) {}

    const char* name() const override { return "yolov5face_opencv"; }

    bool init() override {
        if (onnx_path_.empty()) {
            std::fprintf(stderr, "[backend] yolov5face onnx path empty\n");
            return false;
        }
        try {
            net_ = cv::dnn::readNetFromONNX(onnx_path_);               // 从ONNX文件加载人脸检测模型
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);    // 设置推理后端为OpenCV
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);         // 设置推理目标为CPU
        } catch (const cv::Exception& e) {
            std::fprintf(stderr, "[backend] readNetFromONNX(face) failed: %s\n", e.what());
            return false;
        }
        std::fprintf(stderr,
                     "[backend] yolov5face_opencv ok: %s (in=%dx%d conf=%.2f nms=%.2f swapRB=%d)\n",
                     onnx_path_.c_str(), in_w_, in_h_, conf_th_, nms_th_, (int)swapRB_);
        return true;
    }

    /*
        重写父类抽象接口 通过神经网络运行容器对象cv::dnn::Net net_，调用forward() 每张图片获得25200个框每个框16个信息，遍历所有检测框
        选择总置信度(物体置信度 × 类别置信度)最高的框，同置信度选area大的框
    */
    bool detect_best(const cv::Mat& bgr, cv::Rect& out_face) override {
        if (bgr.empty()) return false;

        cv::Mat input;
        float scale = 1.f;
        int pad_w = 0, pad_h = 0;
        /*
            神经网络需要固定输入640x640
            直接拉伸会导致人脸变形，关键点位置出错
            使用Letterbox（保持比例，填充灰色），人脸不变形，关键点位置准确
        */
        //全灰填充目标比例的图片，将input深拷贝到目标比例的图片中
        letterbox(bgr, input, in_w_, in_h_, scale, pad_w, pad_h);

        //“神经网络输入格式的张量”
        cv::Mat blob = cv::dnn::blobFromImage(
            input,
            1.0 / 255.0,            // 缩放因子：1.0/255.0将像素值从0-255缩放到0-1
            cv::Size(in_w_, in_h_), // 目标尺寸：640×640
            cv::Scalar(0, 0, 0),    // 均值减法：这里为0
            swapRB_,                // 是否交换红蓝通道
            false);                 // 是否进行中心裁剪

        net_.setInput(blob); // 设置神经网络输入
        // 目前blob.shape = [1,3,640,640]
        /*
            前向传播，获取输出，期望输出为: [1, 25200, 16] 3维
            1：批次大小（一次处理1张图）
            25200：检测框的数量，每个框都会对图像进行检测，输出16个数据 (80×80×3 + 40×40×3 + 20×20×3 )
            16：每个检测框都给出16个信息 (左眼 右眼 鼻子 左嘴角 右嘴角)(10个信息) + [x,y,w,h] + conf + score
        */
        cv::Mat out = net_.forward();
        if (out.empty()) return false;
        if (out.dims != 3 || out.size[0] != 1 || out.size[2] != 16) return false;

        /* 解析结果 */
        const int num = out.size[1]; // 获取检测框数量（应该是25200）
        cv::Mat det = out.reshape(1, num); // 重塑矩阵为[num, 16]，便于逐行处理

        std::vector<cv::Rect> boxes; // 存储检测框
        std::vector<float> scores;   // 存储置信度分数
        boxes.reserve(128);          // 预分配内存（128个框）
        scores.reserve(128);         // 预分配内存（128个分数）

        /* 遍历所有检测框 */
        for (int i = 0; i < num; ++i) {
            const float* r = det.ptr<float>(i); // 获取第i行数据的指针

            /*
                常见的YOLOv5Face输出布局：
                [cx, cy, w, h, obj, lmk1x,lmk1y,...,lmk5x,lmk5y, cls]
                cx,cy: 中心点坐标
                w,h: 宽度和高度
                obj: 物体置信度
                lmk1x,lmk1y...lmk5x,lmk5y: 5个关键点坐标（10个值）
                cls: 类别置信度
            */
            const float cx = r[0];
            const float cy = r[1];
            const float w  = r[2];
            const float h  = r[3];
            const float obj = r[4];         // 物体置信度
            const float cls = r[15];        // 类别置信度
            const float score = obj * cls;  // 总置信度
            if (score < conf_th_) continue;

            /*
                坐标转换
                神经网络的输出坐标是在预处理后图像上的，我们需要转回原始图像坐标
            */
            float x1 = cx - 0.5f * w;   // 左上角x
            float y1 = cy - 0.5f * h;   // 左上角y

            /* 映射回原始图像坐标（去除填充和缩放 */
            float x = (x1 - pad_w) / scale; // 原始x坐标
            float y = (y1 - pad_h) / scale; // 原始y坐标
            float ww = w / scale;           // 原始宽度
            float hh = h / scale;           // 原始高度

            int left   = (int)std::round(x);        // 左边界
            int top    = (int)std::round(y);        // 上边界
            int right  = (int)std::round(x + ww);   // 右边界
            int bottom = (int)std::round(y + hh);   // 下边界

            /*
                边界检查和保存
                人脸可能在图像边缘，确保矩形在图像内
            */
            left   = clampi(left,   0, bgr.cols - 1);
            top    = clampi(top,    0, bgr.rows - 1);
            right  = clampi(right,  0, bgr.cols - 1);
            bottom = clampi(bottom, 0, bgr.rows - 1);
            if (right <= left || bottom <= top) continue;

            boxes.emplace_back(cv::Rect(cv::Point(left, top), cv::Point(right, bottom))); // 将有效矩形添加到boxes中
            scores.emplace_back(score);
        }

        if (boxes.empty()) return false;

        /* 非极大值抑制（NMS） */
        std::vector<int> keep;

        /*
            执行非极大值抑制
            意义：同一个脸会被多个框检测，保留最好的，去掉重复的
            参数：
            boxes: 检测框
            scores: 置信度分数
            face_conf_th_: 置信度阈值，低于这个的不要
            face_nms_th_: NMS阈值，重叠度超过这个的，只保留分最高的
            keep: 输出的保留框索引
        */
        cv::dnn::NMSBoxes(boxes, scores, conf_th_, nms_th_, keep);
        if (keep.empty()) return false;

        /* 在保留的框中选择最佳框：优先选择最高分，如果分数相同则选择面积更大的 */
        int best_k = keep[0]; // 初始化为第一个保留框
        /*
            遍历所有保留框
            a.如果当前框分数显著高于当前最佳框，更新最佳框索引
            b.如果分数非常接近（相差小于1e-6），选择面积更大的框
        */
        for (int idx : keep) {
            if (scores[idx] > scores[best_k] + 1e-6f) {
                best_k = idx;
            } else if (std::abs(scores[idx] - scores[best_k]) < 1e-6f) {
                if (boxes[idx].area() > boxes[best_k].area()) best_k = idx;
            }
        }

        out_face = boxes[best_k];
        return true;
    }

private:
    std::string onnx_path_;
    int in_w_ = 640;
    int in_h_ = 640;
    float conf_th_ = 0.5f;
    float nms_th_ = 0.4f;
    bool swapRB_ = true;
    //深度学习模型运行容器
    cv::dnn::Net net_;
};



class LandmarkerCvDnn final : public ILandmarker {
public:
    LandmarkerCvDnn(std::string onnx_path, cv::Size in_sz, bool swapRB)
        : onnx_path_(std::move(onnx_path)), in_sz_(in_sz), swapRB_(swapRB) {}

    const char* name() const override { return "landmark_opencv"; }

    bool init() override {
        if (onnx_path_.empty()) {
            std::fprintf(stderr, "[backend] landmark onnx path empty\n");
            return false;
        }
        try {
            net_ = cv::dnn::readNetFromONNX(onnx_path_);
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        } catch (const cv::Exception& e) {
            std::fprintf(stderr, "[backend] readNetFromONNX(lm) failed: %s\n", e.what());
            return false;
        }
        std::fprintf(stderr, "[backend] landmark_opencv ok: %s (in=%dx%d swapRB=%d)\n",
                     onnx_path_.c_str(), in_sz_.width, in_sz_.height, (int)swapRB_);
        return true;
    }

    /*
        关键点检测函数
        bgr: 输入图像
        face: 人脸矩形区域
        pts: 输出的关键点坐标（在原图坐标系中）
    */
    bool infer(const cv::Mat& bgr, const cv::Rect& face, std::vector<cv::Point2f>& pts) override {
        if (bgr.empty()) return false;
        if (face.width <= 0 || face.height <= 0) return false;
        if (face.x < 0 || face.y < 0 || face.x + face.width > bgr.cols || face.y + face.height > bgr.rows) return false;

        cv::Mat roi = bgr(face); // 在原图上截取人脸区域作为ROI
        cv::Mat blob = cv::dnn::blobFromImage(
            roi,
            1.0 / 255.0,
            in_sz_,
            cv::Scalar(0, 0, 0),
            swapRB_,
            false);

        net_.setInput(blob);
        cv::Mat out = net_.forward(); // 输出形状：[1, N*2] 或 [1, N, 2]

        int N = 0; // 关键点数量
        cv::Mat flat; // 扁平化的输出矩阵

        if (out.dims == 2) {
            // [1, N*2] or [N,2]
            if (out.rows == 1) {
                flat = out;
                N = out.cols / 2;           // 关键点数量是列数/2
            } else if (out.cols == 2) {
                N = out.rows;               // 关键点数量是行数
                flat = out.reshape(1, 1);   // 重塑为[1, N*2]
            } else {
                return false;
            }
        } else if (out.dims == 3 && out.size[0] == 1 && out.size[2] == 2) {
            // [1, N, 2]
            N = out.size[1];
            flat = out.reshape(1, 1);
        } else {
            return false;
        }

        if (N <= 0) return false;
        pts.resize(N);

        const float* p = flat.ptr<float>(0);

        /* 自动检测坐标范围：[0,1] 或 [-1,1] 或像素坐标 */
        float minv = 1e9f, maxv = -1e9f;
        for (int i = 0; i < N * 2; ++i) {
            minv = std::min(minv, p[i]);
            maxv = std::max(maxv, p[i]);
        }

        const bool is_01  = (minv >= -0.05f && maxv <= 1.05f);
        const bool is_m11 = (minv >= -1.05f && maxv <= 1.05f);

        /* 坐标转换 */
        /*
            情况1：坐标范围：[0,1] 对于 roi(人脸检测框)
            情况2：坐标范围：[-1,1] 对于 roi(人脸检测框)
            情况3：直接返回blob的像素坐标
        */
        for (int i = 0; i < N; ++i) {
            float x = p[2 * i + 0];
            float y = p[2 * i + 1];

            if (is_01) {
                x *= (float)roi.cols;
                y *= (float)roi.rows;
            } else if (is_m11) {
                x = (x * 0.5f + 0.5f) * (float)roi.cols;
                y = (y * 0.5f + 0.5f) * (float)roi.rows;
            } else {
                // If model returns coords in resized space (in_sz_), scale to roi
                if (maxv <= std::max(in_sz_.width, in_sz_.height) + 5.0f && minv >= -5.0f) {
                    x = x * ((float)roi.cols / (float)in_sz_.width);
                    y = y * ((float)roi.rows / (float)in_sz_.height);
                }
            }
            //回归输入图像坐标
            pts[i].x = x + (float)face.x;
            pts[i].y = y + (float)face.y;
        }
        return true;
    }

private:
    std::string onnx_path_;
    cv::Size in_sz_{112, 112};
    bool swapRB_ = true;
    //深度学习模型运行容器
    cv::dnn::Net net_;
};


// --------------------------- OpenCV backend creators ---------------------------

std::unique_ptr<IFaceDetector> create_face_detector_opencv_from_env() {
    // NOTE: 此函数只负责 OpenCV/Cascade 后端（不包含 NPU 后端）。
    std::string backend = dms_env::env_str("DMS_FACE_BACKEND", "auto");
    backend = lower(backend);

    const std::string onnx = dms_env::env_str("DMS_FACE_MODEL", "");
    const std::string cas  = dms_env::env_str("DMS_FACE_CASCADE", "");

    const int in_w = dms_env::env_int("DMS_FACE_W", 640);
    const int in_h = dms_env::env_int("DMS_FACE_H", 640);
    const float conf_th = (float)dms_env::env_double("DMS_FACE_CONF", 0.50);
    //重叠超过0.4去框
    const float nms_th  = (float)dms_env::env_double("DMS_FACE_NMS",  0.40);
    //是否交换 RGB 三个通道的顺序 opencv默认是BGR  ONNX / PyTorch / YOLO训练用的是RGB
    const bool swapRB   = (dms_env::env_int("DMS_FACE_SWAPRB", 1) != 0);

    /*
        自动选择逻辑:
        1.有ONNX模型 → 用OpenCV DNN
        2.有级联分类器 → 用Cascade
        3.都没有 → 默认OpenCV DNN
    */
    if (backend == "auto") {
        if (!onnx.empty()) backend = "opencv";
        else if (!cas.empty()) backend = "cascade";
        else backend = "opencv";
    }

    if (backend == "opencv" || backend == "dnn" || backend == "yolo" || backend == "yolo_cv") {
        if (onnx.empty()) {
            std::fprintf(stderr, "[backend] DMS_FACE_MODEL is empty (opencv backend)\n");
            return nullptr;
        }
        return std::unique_ptr<IFaceDetector>(
            new FaceDetectorYoloV5FaceCvDnn(onnx, in_w, in_h, conf_th, nms_th, swapRB)
        );
    }

    if (backend == "cascade") {
        if (cas.empty()) {
            std::fprintf(stderr, "[backend] DMS_FACE_CASCADE is empty (cascade backend)\n");
            return nullptr;
        }
        return std::unique_ptr<IFaceDetector>(new FaceDetectorCascade(cas));
    }

    // 其他后端（如 NPU）应由 factory 处理；如果误入此处则报错。
    std::fprintf(stderr, "[backend] create_face_detector_opencv_from_env: unsupported DMS_FACE_BACKEND=%s\n",
                 backend.c_str());
    return nullptr;
}

std::unique_ptr<ILandmarker> create_landmarker_opencv_from_env() {
    const std::string onnx = dms_env::env_str("DMS_LM_MODEL", "");

    const int in_w = dms_env::env_int("DMS_LM_IN_W", 112);
    const int in_h = dms_env::env_int("DMS_LM_IN_H", 112);
    const bool swapRB = (dms_env::env_int("DMS_LM_SWAPRB", 1) != 0);

    if (onnx.empty()) {
        std::fprintf(stderr, "[backend] DMS_LM_MODEL is empty (opencv backend)\n");
        return nullptr;
    }
    return std::unique_ptr<ILandmarker>( new LandmarkerCvDnn(onnx, cv::Size(in_w, in_h), swapRB) );

}
