#!/usr/bin/env bash
# Colab 에 올릴 colab_bundle.zip 을 저장소 맨 위에 만든다. (notebooks/finetune_colab.ipynb 에서 업로드)
# 실행: scripts/pack_colab.sh
set -euo pipefail

# 어디서 실행하든 저장소 맨 위 폴더에서
cd "$(dirname "$0")/.."
# 커밋(HEAD)된 파일 중 노트북에 필요한 것만 담는다
git archive --format=zip -o colab_bundle.zip HEAD llm tools dataset/llm requirements.txt pyproject.toml
echo "colab_bundle.zip을 만들었습니다. 커밋하지 않은 변경은 들어가지 않습니다."
