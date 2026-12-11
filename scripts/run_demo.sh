#!/usr/bin/env bash
# 시연 실행·재시작 (Jetson, 저장소 맨 위 폴더 또는 어디서든). 켜져 있는 시연을 끄고 새로 켠 뒤 로그를 ~/demo_live.log 에 남긴다.
#
#   scripts/run_demo.sh                                   # fallcare.json 기본값 + USB 카메라
#   SOURCE=csi scripts/run_demo.sh                        # CSI 카메라
#   MQTT_PASSWORD=$(cat ~/.mqtt_guardian) scripts/run_demo.sh --mqtt-host localhost --mqtt-user guardian  # 로컬 mosquitto(보호자 "경보 꺼줘" 허용, scripts/setup_mosquitto.sh)
#   tail -f ~/demo_live.log                               # 로그 보기
#
# - 실행 직후 2초는 허리 보드를 차고 바로 서 있는다 (IMU 기준 자세)
# - 끝나지 않은 BLE 연결이 남으면 Nano를 다시 못 찾으므로 bluetoothctl 로 먼저 끊는다
# - venv 의 cuda-bindings 13 충돌 우회(~/pylib_cu126)가 있으면 PYTHONPATH 앞에 둔다 (docs/camera-setup.md 1절)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/venvs/iot/bin/python3}"
SOURCE="${SOURCE:-usb}"
LOG="${LOG:-$HOME/demo_live.log}"

P=$(pgrep -f "^$PY -u -m agent.main" || true)
if [ -n "$P" ]; then
  kill -INT $P
  for _ in $(seq 1 10); do kill -0 $P 2>/dev/null || break; sleep 1; done
  kill -0 $P 2>/dev/null && { echo "10초 안에 안 꺼져서 강제 종료"; kill -9 $P; }
fi
# 이전 실행이 남긴 Nano 33 BLE(이름 N33-…) 연결 끊기
bluetoothctl devices Connected 2>/dev/null | awk '$3 ~ /^N33-/ {print $2}' | while read -r a; do
  bluetoothctl disconnect "$a" > /dev/null 2>&1 && echo "BLE 끊음 $a"
done
[ -f "$LOG" ] && mv "$LOG" "${LOG%.log}_$(date +%H%M%S).log"

cd "$ROOT"
export PYTHONPATH="${HOME}/pylib_cu126:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
setsid nohup "$PY" -u -m agent.main --live --source "$SOURCE" "$@" > "$LOG" 2>&1 < /dev/null &
echo "시연 시작 pid $! (로그 $LOG). 2초는 허리 보드를 차고 바로 서 있기"
sleep 8
grep -E "\[web\]|\[ble\]|\[mqtt\] 연결|Traceback" "$LOG" | tail -4
