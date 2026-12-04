# AI 도구 활용 내역

작성 규칙 (과제 안내문)

- 보고서에 별도 절, 발표자료에 별도 슬라이드를 두고 아래 표 형식으로 작성합니다.
- 사용한 프롬프트 예시와 AI 결과물을 어떻게 검증·수정했는지 1건 이상 제시합니다.

| 단계 | 사용 도구 | 활용 방식 | 검증·수정 내용 |
|---|---|---|---|
| 조각 1 도구 스키마·경보 규칙 설계 | Claude Code (Claude Opus 5.5) | 설계 초안, 검사 스크립트·테스트 작성, 별도 검토 에이전트가 설계 반박 | 반박 10건 중 9건 반영(이벤트 시점 스냅샷, 경보 고정, 숫자 비교를 단계 필드로, 호출 순서 notify 먼저 등), check_policy·pytest로 확인 |
| 조각 9 LLM 학습·평가 데이터 | Claude Code (Claude Opus 5.5) | 학습 데이터 생성기·검사기 작성, 평가셋 60문항 초안 작성, 별도 검토 에이전트가 2바퀴 검토 | 검토로 시스템 프롬프트의 규칙 누락(fall_wait) 발견·수정, 평가 문장과 비슷한 학습 문장(유사도 0.8 이상) 34개 제외 추가. **평가셋 팀 검수 전** (dataset/llm/README.md 체크리스트) |
| 조각 10 함수 호출 평가 스크립트 | Claude Code (Claude Opus 5.5) | llama-server에 평가셋을 보내 채점하는 llm/fc_eval.py와 가짜 서버 테스트 작성 | 가짜 서버(정답만 내는 서버, 호출 안 하는 서버, 500·타임아웃·무한 호출 서버)로 pytest 확인. **실제 모델 평가는 아직 안 함** |
| 주제 변경(낙상 돌봄) 계획·문서 갱신 | Claude Code (Claude Opus 5.5) | 팀원 계획(PR #19)을 바탕으로 README·매핑표·정책 문서 안내 갱신 | check_policy·pytest로 문서 변경이 정책 검사를 깨지 않는지 확인 |
| 조각 1·8·9 낙상 돌봄 주제로 교체 | Claude Code (Claude Sonnet 5.5) | 정책·스키마·장면 검사, 학습 데이터 생성기, 평가셋 72문항, 테스트, 문서를 새 주제로 수정 | check_policy·check_dataset·pytest로 확인. **평가셋 팀 검수 전** |
| 조각 10 Colab 파인튜닝 노트북 | Claude Code (Claude Sonnet 5.5) | 강의 노트북을 바탕으로 llm/finetune.py, notebooks/finetune_colab.ipynb, scripts/pack_colab.sh 작성, 낙상이 아닌 보고에 붙던 웨어러블 문장 수정 후 train.jsonl 재생성 | pytest(가짜 토크나이저·모델)·ruff·mypy로 확인. **Colab 실행과 실제 모델 학습·채점·GGUF 변환은 미검증** |
| | | | |
