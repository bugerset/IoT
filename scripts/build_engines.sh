#!/usr/bin/env bash
# 조각 5: yolo11n-pose → ONNX → TensorRT FP32 / FP16 / INT8 엔진. Jetson에서 저장소 맨 위 폴더에서 실행.
#   scripts/build_engines.sh                 # models/ 에 엔진 3개
#   CALIB=calib_frames scripts/build_engines.sh
#   SOURCE=usb scripts/build_engines.sh       # USB 웹캠으로 캘리브레이션 프레임 촬영
# INT8 캘리브레이션 프레임이 없으면 CSI 카메라로 300장(0.3초 간격)을 먼저 찍는다. 집 안 장면을 비추고,
# 찍는 동안 사람이 서기·앉기·눕기를 섞어 움직여야 activation 범위가 실제 시연과 비슷해진다.
set -euo pipefail
MODELS="${MODELS:-models}"
CALIB="${CALIB:-calib_frames}"
SOURCE="${SOURCE:-csi}"      # USB 웹캠이면 SOURCE=usb
ONNX="${MODELS}/yolo11n-pose.onnx"
mkdir -p "${MODELS}"

if [ ! -f "${ONNX}" ]; then
  echo "== ONNX 내보내기 (CPU torch로 충분, 강의 YOLO 실습 §12)"
  (cd "${MODELS}" && YOLO_AUTOINSTALL=False yolo export model=yolo11n-pose.pt format=onnx imgsz=640 simplify=True)
fi

if [ -z "$(ls -A "${CALIB}" 2>/dev/null)" ]; then
  echo "== INT8 캘리브레이션 프레임 촬영 → ${CALIB}"
  python3 -m vision.camera --source "${SOURCE}" --save-dir "${CALIB}" --count 300 --interval 0.3
fi

for P in fp32 fp16 int8; do
  echo "== ${P}"
  python3 -m vision.build_engine "${P}" --onnx "${ONNX}" --out "${MODELS}/yolo11n-pose_${P}.engine" --calib "${CALIB}"
done
ls -la "${MODELS}"/*.engine
