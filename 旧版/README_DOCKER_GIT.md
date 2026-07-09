# Legacy DMS Docker/Git Packaging

This directory is prepared as a Docker-packaged legacy DMS project for RK Linux boards.

## Build on RK board

```bash
cd legacy-dms
docker build -t legacy-dms:rk .
```

If RKNN runtime headers/libs are available in the image or mounted into the build environment:

```bash
docker build --build-arg DMS_USE_RKNN=ON -t legacy-dms:rk-rknn .
```

The current CMake file only links OpenCV and pthreads. If your RKNN SDK requires linking
`librknnrt.so`, add the library path and link item in `CMakeLists.txt` before enabling RKNN.

## Run on RK board

Camera, CAN, and hardware encoder access usually need host devices:

```bash
docker run --rm -it \
  --network host \
  --privileged \
  -e DMS_RTSP_ENABLE=1 \
  -e DMS_RTSP_URL=rtsp://192.168.1.10:8554/dms \
  -e DMS_VIDEO_DEV=/dev/video0 \
  legacy-dms:rk
```

For file input:

```bash
docker run --rm -it \
  --network host \
  -v "$PWD/videos:/videos" \
  -e DMS_INPUT=file \
  -e DMS_VIDEO_FILE=/videos/test.mp4 \
  legacy-dms:rk
```

## Push to Git

```bash
git init
git add .
git commit -m "Package legacy DMS with Docker support"
git branch -M main
git remote add origin <YOUR_GIT_REPO_URL>
git push -u origin main
```

## Notes

- RTSP publishing uses GStreamer through OpenCV.
- Default encoder is `mpph264enc` for RK boards.
- If the target board does not provide `mpph264enc`, set `DMS_RTSP_ENCODER=x264enc`.
- The generated package excludes `.vs` and `out/build` local build artifacts.
