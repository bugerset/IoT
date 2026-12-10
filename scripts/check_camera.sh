#!/usr/bin/env bash
# 조각 4: CSI 카메라와 OpenCV(GStreamer) 상태를 한 번에 확인한다. 저장소 맨 위 폴더에서 실행.
#   scripts/check_camera.sh            # CSI 0번
#   scripts/check_camera.sh usb        # USB 카메라
set -u
SRC="${1:-csi}"

echo "== Jetson"
cat /etc/nv_tegra_release 2>/dev/null | head -1 || echo "(Jetson 아님)"
[ -x /usr/src/tensorrt/bin/trtexec ] && /usr/src/tensorrt/bin/trtexec --version 2>/dev/null | head -1

echo "== 카메라 장치"
ls /dev/video* 2>/dev/null || echo "/dev/video* 없음 (CSI는 jetson-io 설정 후 재부팅 필요할 수 있음)"
command -v gst-inspect-1.0 >/dev/null && \
  (gst-inspect-1.0 nvarguscamerasrc >/dev/null 2>&1 && echo "nvarguscamerasrc: 있음" || echo "nvarguscamerasrc: 없음")

echo "== OpenCV (python3: $(command -v python3))"
python3 -m vision.camera --info || exit 1

echo "== ${SRC} 5초 FPS (1280x720 목표 25 이상)"
python3 -m vision.camera --source "${SRC}" --seconds 5
