# IoT(AIoT) 기말 프로젝트 접근법

> **과제**: Design an Accurate, Efficient, and Robust Edge AI System
> CIFAR-100 분류 모델을 설계·학습하고, 경량화·추론 최적화를 거쳐 Jetson에 배포한다.
> 비공개 데이터셋(원본 + Noise/Blur/밝기 변화 등 변형)으로 평가하며, **데이터 공개 시점부터 시간을 잰다.**
> 평가 = 성능평가 + 코드 및 설명 자료.

주차 날짜는 **1주차 = 2026-08-31(월) 시작**으로 가정하고 계산했다. 추석 보강 등으로 밀리면 그만큼 옮긴다.

---

## 0. 먼저 확인할 것 (9주차 주제 선정 시간에 교수님/조교께 질문)

이 답에 따라 전략이 크게 달라진다. 답을 받으면 이 표 오른쪽 칸에 적어둔다.

| 질문 | 왜 중요한가 | 답 |
|---|---|---|
| 점수 공식: 정확도·속도·크기·강건성 가중치는? | 무엇을 희생할지 결정 | |
| "공개 시점부터 시간 측정"이 정확히 무엇인가? (제출까지 걸린 시간 / 추론 시간 / 둘 다) | 파이프라인을 얼마나 자동화할지 결정 | |
| Jetson 기종·JetPack·TensorRT 버전, 전원 모드(nvpmodel) 고정 여부 | TRT 엔진은 기기·버전에 묶인다 | |
| ImageNet 사전학습 가중치 허용? 외부 데이터 허용? | 허용되면 teacher를 크게 쓸 수 있다 | |
| 입력 해상도 제약 (32×32 고정인가, 업샘플 허용인가) | 업샘플은 정확도↑ 지연↑ | |
| 비공개 셋의 변형 종류가 공지된 3종 외에 더 있는가 | 학습 augmentation 범위 | |
| 제출 형식 (예측 CSV / 실행 스크립트 / 엔진 파일) | 추론 스크립트 인터페이스 | |
| 시연 시 측정 방식 (배치 크기, warm-up 포함 여부) | latency 측정 프로토콜 | |

---

## 1. 전체 전략: 세 축을 동시에 숫자로 관리

```
         정확도(clean)
            ▲
            │       ← 셋 중 하나만 좋으면 의미 없음
 강건성 ◀───┼───▶ 효율(지연·크기·메모리)
(corrupted)
```

핵심 아이디어는 세 단계다.

1. **크게 학습하고**: 강건성 augmentation을 넣어 정확한 teacher를 만든다.
2. **작게 옮기고**: Knowledge Distillation으로 작은 student에 지식을 옮기고, 필요하면 Pruning한다.
3. **빠르게 굽는다**: ONNX → TensorRT FP16/INT8로 Jetson에서 최적화한다.

모든 실험은 같은 표 하나에 기록한다 (§5). "좋아졌다"가 아니라 숫자로 비교한다.

---

## 2. 검증셋을 먼저 만든다 (가장 중요)

비공개 테스트셋을 흉내 내는 **로컬 검증셋**이 없으면 어떤 결정도 근거가 없다.

- **Clean val**: CIFAR-100 test 10,000장
- **Corrupted val**: [CIFAR-100-C](https://zenodo.org/records/3555552) (본체 15종 + 추가 4종 = 19종 변형 × 5단계 강도. `C 평균`은 본체 15종 기준)
  - 공지된 Noise(gaussian/shot/impulse), Blur(defocus/motion/gaussian…), 밝기(brightness/contrast)를 **우선 보고**, 나머지는 참고만 한다.
- **어려운 세트**: 공지 3종 말고 온갖 변형(CIFAR-100-C 19종 + 새 변형 8종 + 겹친 변형)을 섞은 평가 세트. `data/make_hard_set.py` 로 만들고 `evaluate/eval_hard.py` 로 잰다. 구성과 결과는 `results.md`
- 지표: clean acc, corrupted 평균 acc, 공지 3종 평균 acc, 어려운 세트 정확도, (선택) mCE
- **주의**: 학습 augmentation에 CIFAR-100-C와 *똑같은* 변형 함수를 쓰면 검증이 낙관적으로 나온다. 일부 변형 종류(예: 원래 공지에 없던 것)는 학습에 쓰지 말고 hold-out으로 남겨 "모르는 변형"에 대한 일반화를 본다.

---

## 3. 단계별 진행

### Step A. 베이스라인 (9주차)

- 공통 학습 스크립트 하나 (argparse로 모델·augmentation·epoch 전환)
- 후보 모델 2~3개를 같은 조건으로 학습:
  - CIFAR용 ResNet-18/ResNet-56, WideResNet-28-10(teacher 후보)
  - MobileNetV2/V3, ShuffleNetV2, EfficientNet-B0(student 후보)
- 바로 Jetson에서 FP32/FP16 지연을 재본다. **정확도만 보고 고르면 나중에 뒤집힌다.**

### Step B. 정확도 + 강건성 학습 (9~10주차)

| 기법 | 기대 효과 | 비고 |
|---|---|---|
| RandomCrop + Flip | 기본 | |
| TrivialAugment / AutoAugment | clean acc↑ | |
| **AugMix** (+ JSD loss) | corruption 강건성↑ | CIFAR-C 논문 기준 대표 기법 |
| Gaussian noise / blur / 밝기 jitter 직접 주입 | 공지된 변형 대응 | 강도 랜덤 |
| Mixup / CutMix | 일반화, calibration | KD와 같이 쓸 때 주의 |
| Label smoothing | 일반화 | KD 시 teacher에는 끄는 쪽이 낫다는 보고 있음 |

- 사전학습 허용 시: ImageNet 사전학습 모델(ConvNeXt/ViT 등)을 fine-tune해서 **teacher**로만 쓴다. Jetson에는 올리지 않는다.

### Step C. 경량화 (10~11주차, 수업 4·5주 내용)

순서는 **KD → Pruning → Quantization**. 효과가 큰 것부터, 정확도를 덜 깎는 것부터 적용한다.

1. **Knowledge Distillation**: teacher(크고 강건) → student(작음). Student 학습에도 같은 강건성 augmentation을 쓴다. 변형된 입력에서도 teacher의 soft label을 따르게 하는 게 핵심이다.
2. **Structured Pruning**: 채널 단위로 자른다 (예: `torch-pruning`). Unstructured(희소) pruning은 TensorRT에서 속도 이득이 거의 없으니 **실험·보고서 비교용으로만** 쓴다. → "왜 structured를 택했는가"가 설명 자료 포인트가 된다.
   - Pruning 후 fine-tune(또는 KD fine-tune)으로 회복한다.
3. **Quantization**:
   - FP16: 거의 공짜. 기본으로 쓴다.
   - INT8 PTQ: TensorRT calibration. **calibration 셋에 변형 이미지도 섞는다.** clean만 쓰면 변형 입력에서 activation 범위가 어긋나 강건성이 무너질 수 있다.
   - INT8 정확도가 많이 떨어지면 QAT를 시도한다 (수업 5주차).

### Step D. 배포 (11~12주차, 수업 6·7주 내용)

- PyTorch → ONNX (opset 고정, dynamic batch 여부 결정) → `trtexec` 또는 TensorRT Python API로 엔진 빌드
- **엔진은 반드시 대회용 Jetson에서 빌드한다** (GPU·TRT 버전이 다르면 엔진을 못 쓴다)
- 정합성 체크: 같은 입력 100장에서 PyTorch 출력과 TRT 출력의 top-1 일치율·logit 오차를 확인한다
  - 흔한 버그: 정규화(mean/std) 불일치, RGB/BGR, HWC/CHW, resize 보간 방식
- 측정 프로토콜 고정:
  - `sudo nvpmodel -m <mode>` + `sudo jetson_clocks`로 클럭 고정
  - warm-up 50회 후 N회 측정, mean / p50 / p95 latency, throughput(img/s)
  - 메모리·전력은 `tegrastats`(또는 `jtop`)로 기록

### Step E. "공개 시점부터" 대응 (12~13주차)

시간을 재는 과제라면 당일에 코드를 고치는 순간 진다. **한 줄 실행**으로 끝나게 만든다.

```bash
python -m evaluate.predict --data /path/to/private --weights model.onnx --out pred.csv
```

- 이미지 로딩 → 전처리 → 배치 추론 → 결과 저장까지 자동
- (참고) `predict` 는 `.pt` 와 `.onnx` 만 읽는다. `.engine` 을 직접 읽는 경로는 아직 없다 (`docs/details.md` "아직 정해지지 않은 것")
- 전처리는 GPU/멀티스레드로 해서 데이터 로딩이 병목이 되지 않게 한다
- 처리 중 로그: 장수, 경과 시간, img/s
- **리허설**: CIFAR-100-C 일부를 "가짜 비공개 셋"으로 폴더 구조까지 흉내 내서, 처음부터 끝까지 타이머를 켜고 2회 이상 돌려본다
- TTA(flip 등)는 정확도↑ 속도↓다. 점수 공식을 보고 켤지 결정한다

### Step F. 설명 자료 (13~15주차)

설명 자료도 평가 대상이라 실험 근거를 남기는 게 곧 점수다.

- 아키텍처 선택 이유: 후보 비교 표 (acc vs latency 산점도, **Pareto frontier**)
- 기법별 ablation: baseline → +AugMix → +KD → +Pruning → +INT8 단계마다 clean/corrupted/latency 변화
- 변형 종류·강도별 정확도 그래프 (어디서 약한가)
- 실패한 시도와 원인 (예: unstructured pruning이 빨라지지 않은 이유, INT8 calibration 문제)

---

## 4. 일정 (중간고사 이후)

| 주차 | 날짜(가정) | 수업 | 프로젝트 할 일 | 완료 기준 |
|---|---|---|---|---|
| 8 | 10/19~ | 중간고사 | (휴식) 0절 질문 리스트 준비 | |
| 9 | 10/26~ | Edge AI, 주제 선정 | 0절 질문 해결, 레포·검증셋 구축, 베이스라인 2~3개 | 검증 스크립트가 clean/C 정확도를 출력 |
| 10 | 11/02~ | Edge-Cloud, Flower FL | 강건성 augmentation 학습, teacher 확정 | 실험 표 5행 이상 |
| 11 | 11/09~ | Edge AI 보안 | KD student, pruning | student가 Jetson에서 목표 지연 이하 |
| 12 | 11/16~ | Edge AI 공격 | ONNX→TRT FP16/INT8, 정합성 체크 | PyTorch↔TRT top-1 일치율 ≥ 99% |
| 13 | 11/23~ | **중간 발표** | `predict.py` 완성, 리허설 1회 | 가짜 비공개 셋 end-to-end 시간 기록 |
| 14 | 11/30~ | 조별 수행 | 남은 개선, 리허설 2회, 설명 자료 | 최종 모델 freeze |
| 15 | 12/07~ | **최종 발표·시연** | 시연 | |

> 12주차 "Edge AI 공격" 실습에서 adversarial 공격(FGSM/PGD)도 다룰 것이다. 과제의 robustness는 자연 변형(corruption) 기준이지만, 시간이 남으면 "적대적 공격에 대한 강건성도 봤다"를 보고서 부록으로 넣을 수 있다.

---

## 5. 실험 기록 표 (레포에 `results.md` 또는 CSV로)

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | params | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e01 | ResNet-18 | 기본 aug | - | FP32 | | | | | | | | baseline |

- 모든 실험에 seed, 커밋 해시, config 경로를 남긴다 → 재현성 = 설명 자료 점수

---

## 6. 조별 역할 분담 예시 (3인 기준)

| 역할 | 담당 |
|---|---|
| 학습 | 모델·augmentation·KD 학습, 실험 표 관리 |
| 경량화·배포 | pruning, ONNX/TRT, Jetson 측정, `predict.py` |
| 평가·문서 | 검증셋·평가 스크립트, 리허설 진행, 그래프·설명 자료 |

학습 쪽 산출물(체크포인트)이 나와야 배포 쪽이 일할 수 있다. 그래서 **9주차에 아무 모델이나 Jetson까지 한 번 관통**시켜서 파이프라인을 먼저 뚫어둔다. 그 뒤로는 셋이 병렬로 움직인다.

---

## 7. 자주 터지는 함정

- Jetson에서 PyTorch/torchvision 설치는 JetPack 버전에 맞는 wheel이 따로 있다. 9주차에 바로 확인한다.
- Jetson 메모리는 CPU/GPU 공유다. 큰 배치가 OOM 나면 배치 크기를 sweep해서 최적점을 찾는다.
- INT8 엔진 빌드는 오래 걸린다. calibration cache를 저장해두고 재사용한다.
- 32×32 입력은 GPU 입장에서 너무 작아 배치 1이면 GPU를 놀린다. 평가가 처리량 기준이면 배치를 키운다.
- BN은 export 시 conv에 fold되는지 확인한다 (TRT가 보통 해준다).

---

## 8. 커리어 연결 메모

커리큘럼 기준으로 **온디바이스 경량화 자체는 목표 범위 밖**이다. 다만 이 과제에서 얻는 것 중 아래는 서버 쪽 **4축(서빙·추론 최적화)**으로 그대로 옮겨간다. 보고서·포트폴리오에서는 이 관점으로 정리하면 된다.

- 양자화(PTQ/QAT, INT8 calibration) → LLM 양자화(AWQ/GPTQ)와 같은 원리
- TensorRT 엔진·지연 측정 프로토콜(p50/p95, throughput) → 서빙 성능 측정 습관
- KD → 4축/3축의 "큰 모델 → SLM 증류"
- 실험 표·재현성 관리 → 평가 루프
