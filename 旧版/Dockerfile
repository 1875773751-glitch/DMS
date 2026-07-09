FROM ubuntu:22.04 AS build

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    pkg-config \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY . /work

ARG DMS_USE_RKNN=OFF
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDMS_USE_RKNN=${DMS_USE_RKNN} \
    && cmake --build build -j"$(nproc)"

FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    can-utils \
    libopencv-dev \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /work/build/minicyber_dms_legacy /app/minicyber_dms_legacy

ENV DMS_HEADLESS=1 \
    DMS_INPUT=cam \
    DMS_VIDEO_DEV=/dev/video0 \
    DMS_W=640 \
    DMS_H=480 \
    DMS_FPS=30 \
    DMS_RTSP_ENABLE=0 \
    DMS_RTSP_ENCODER=mpph264enc \
    DMS_RTSP_BITRATE=2000000 \
    DMS_CAN_NAME=vcan0

ENTRYPOINT ["/app/minicyber_dms_legacy"]
