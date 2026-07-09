cmake_minimum_required(VERSION 3.10)
project(minicyber_dms_legacy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

option(DMS_USE_RKNN "Enable RKNN backend" OFF)

add_executable(minicyber_dms_legacy
    src/main.cpp
    src/camera.cpp
    src/inference.cpp
    src/io_thread.cpp
    src/platform_io.cpp
    src/rtsp_streamer.cpp
    src/dms_pipeline.cpp
    src/fatigue_engine.cpp
    src/detector.cpp
    src/upstream_mock.cpp
    src/upstream_real.cpp
    src/infer_backend_factory.cpp
    src/infer_backend_opencv.cpp
    src/infer_backend_rknn.cpp
    src/rknn_runner.cpp
    src/system_stats.cpp
    src/postprocess.cpp
)

target_include_directories(minicyber_dms_legacy PRIVATE
    src
    ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(minicyber_dms_legacy PRIVATE
    DMS_USE_RKNN=$<IF:$<BOOL:${DMS_USE_RKNN}>,1,0>
)

target_link_libraries(minicyber_dms_legacy PRIVATE
    ${OpenCV_LIBS}
    Threads::Threads
)
