#!/usr/bin/env bash
# 조각 11: Jetson에서 llama-server(LLM 서버)를 켜고 끈다. 강의 Function Calling Lab.3 start_server.sh 방식.
#
#   scripts/start_server.sh                 튜닝한 Qwen3 0.6B Q8_0 (시연 기본)
#   scripts/start_server.sh qwen-q4         튜닝한 Qwen3 0.6B Q4_K_M
#   scripts/start_server.sh gemma           튜닝한 FunctionGemma 270M Q8_0
#   scripts/start_server.sh base-qwen       튜닝 전 Qwen3 0.6B (비교용, 처음엔 내려받음)
#   scripts/start_server.sh stop            끄기
#   scripts/start_server.sh status          켜져 있는지, 어떤 모델인지
#
# 모델 파일은 ~/models/ 에 둔다 (Mac에서: scp qwen3-0.6b-fallcare-Q8_0.gguf <사용자>@<JETSON_IP>:~/models/)
# 서버는 Docker 컨테이너 fallcare_llm 에서 돈다. 로그: docker logs -f fallcare_llm
set -uo pipefail

IMAGE="${IMAGE:-ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04}"   # JetPack 6 (CUDA 12.6)
NAME=fallcare_llm
PORT="${PORT:-8080}"
NO_THINK="--reasoning-budget 0"     # Qwen3 '생각하기' 끔 (fc_eval·에이전트도 enable_thinking=false 를 보냄)
FILE=""

case "${1:-qwen}" in
  qwen|qwen-q8)  FILE=qwen3-0.6b-fallcare-Q8_0.gguf;     ARGS="-m /models/$FILE $NO_THINK" ;;
  qwen-q4)       FILE=qwen3-0.6b-fallcare-Q4_K_M.gguf;   ARGS="-m /models/$FILE $NO_THINK" ;;
  gemma)         FILE=functiongemma-fallcare-Q8_0.gguf;  ARGS="-m /models/$FILE" ;;
  base-qwen)     ARGS="-hf Qwen/Qwen3-0.6B-GGUF:Q8_0 $NO_THINK" ;;
  stop)          docker rm -f "$NAME" > /dev/null 2>&1; echo "서버를 껐습니다."; exit 0 ;;
  status)        docker ps --filter "name=^${NAME}$" --format '{{.Status}}  {{.Command}}'
                 curl -s "localhost:$PORT/health"; echo; exit 0 ;;
  *)  echo "사용법: $0 [qwen | qwen-q4 | gemma | base-qwen | stop | status]"; exit 1 ;;
esac

if [ -n "$FILE" ] && [ ! -f "$HOME/models/$FILE" ]; then
  echo "~/models/$FILE 이 없습니다. Mac에서 scp로 먼저 보내세요 (README 5절)."; ls -lh "$HOME/models" 2>/dev/null; exit 1
fi

docker rm -f "$NAME" > /dev/null 2>&1        # 우리 서버가 켜져 있으면 바꿔 띄운다
if curl -s "localhost:$PORT/health" > /dev/null; then
  echo "포트 $PORT 를 다른 서버가 쓰고 있습니다 (강의 fc_llm 이면: ~/fc_lab/start_server.sh stop). 끄고 다시 실행하세요."
  docker ps --format '{{.Names}}  {{.Ports}}  {{.Image}}'; exit 1
fi
mkdir -p "$HOME/.cache/huggingface" "$HOME/models"

docker run -d --name "$NAME" --runtime=nvidia --network host \
  -v "$HOME/.cache/huggingface:/data/models/huggingface" -v "$HOME/models:/models" \
  "$IMAGE" llama-server $ARGS --jinja -c 4096 -ngl 99 --port "$PORT" > /dev/null || exit 1

echo -n "서버 시작: ${1:-qwen} "
for _ in $(seq 1 120); do
  if curl -s "localhost:$PORT/health" | grep -q '"ok"'; then
    echo; docker logs "$NAME" 2>&1 | grep -E "offloaded" | tail -1
    echo "준비 완료 → http://localhost:$PORT   (점검: python3 -m llm.fc_eval --tag ${1:-qwen}-jetson)"
    exit 0
  fi
  if [ -z "$(docker ps -q -f "name=^${NAME}$")" ]; then
    echo; echo "서버가 시작 중에 꺼졌습니다. 마지막 로그:"; docker logs "$NAME" 2>&1 | tail -20; exit 1
  fi
  sleep 3; echo -n "."
done
echo; echo "6분 안에 준비되지 않았습니다: docker logs $NAME"; exit 1
