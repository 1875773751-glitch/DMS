#pragma once
#include <opencv2/opencv.hpp>
#include "postprocess.h"

int detector_init( const char *model_path );
int detector_detect( const cv::Mat& frame_bgr, detect_result_group_t& out );

