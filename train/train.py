# 학습 한 epoch 을 돌리는 함수와 손실 함수들.
# train/main.py (처음부터 학습) 와 train/prune.py (pruning 후 fine-tune) 가 같이 쓴다.
import torch
import torch.nn.functional as F
from tqdm import tqdm

from data.corruptions import random_corrupt


# AugMix 의 일관성 손실 (Jensen-Shannon Divergence).
# 같은 이미지의 (원본, 변형1, 변형2) 세 예측이 서로 비슷해지도록 만든다.
# 그러면 모델이 "변형이 가해져도 같은 답" 을 내도록 배워서 강건해진다.
def jsd_loss(logits_o, logits_1, logits_2):
    # logits -> 확률
    p_orig = F.softmax(logits_o, dim = 1)
    p_aug1 = F.softmax(logits_1, dim = 1)
    p_aug2 = F.softmax(logits_2, dim = 1)

    # 세 확률의 평균 (log 로 바꾸기 전에 0 이 되지 않도록 아주 작은 값으로 하한을 둔다)
    p_mixture = torch.clamp((p_orig + p_aug1 + p_aug2) / 3.0, 1e-7, 1).log()

    # 각 확률이 평균에서 얼마나 떨어져 있는지(KL divergence)의 평균
    kl_orig = F.kl_div(p_mixture, p_orig, reduction = "batchmean")
    kl_aug1 = F.kl_div(p_mixture, p_aug1, reduction = "batchmean")
    kl_aug2 = F.kl_div(p_mixture, p_aug2, reduction = "batchmean")

    return (kl_orig + kl_aug1 + kl_aug2) / 3.0


# 지식 증류(KD) 손실: student 의 예측 분포가 teacher 의 예측 분포를 따라가게 만든다.
# temp(온도)로 나누면 분포가 부드러워져서, 정답이 아닌 클래스들 사이의 관계("고양이는 개와 비슷하다")
# 까지 student 가 배울 수 있다.
def kd_loss(student_logits, teacher_logits, temp):
    student_log_prob = F.log_softmax(student_logits / temp, dim = 1)
    teacher_prob = F.softmax(teacher_logits / temp, dim = 1)

    kl = F.kl_div(student_log_prob, teacher_prob, reduction = "batchmean")

    # temp 로 나누면 KL 의 기울기가 1/temp^2 배로 작아진다.
    # temp * temp 를 곱해서 정답 손실(CE) 쪽 기울기와 비슷한 크기로 되돌린다 (Hinton 의 KD 논문 방식)
    return kl * temp * temp


# 한 epoch 학습하고 평균 손실을 돌려준다.
#   args    : augmix, augmix_lambda, noise_aug, label_smoothing, kd_alpha, kd_temp 를 가진 설정 객체
#   teacher : 있으면 KD 를 같이 쓴다
def train_one_epoch(model, loader, optimizer, device, args, teacher = None):
    model.train()
    total_loss = 0.0

    for step, (images, labels) in tqdm(enumerate(loader), total = len(loader)):
        labels = labels.to(device)

        ### < 1. 입력 준비 > ###
        # AugMix 를 켜면 한 장당 (원본, 변형1, 변형2) 세 장이 들어온다
        if args.augmix:
            orig, aug1, aug2 = [img.to(device) for img in images]
        else:
            orig = images.to(device)

        # 노이즈 / 블러 / 밝기 변형을 확률적으로 직접 넣는다 (원본 이미지에만 적용)
        if args.noise_aug > 0:
            orig = random_corrupt(orig, args.noise_aug)

        # 세 장을 한 배치로 이어 붙여서 모델을 한 번만 통과시킨다.
        # (원본 AugMix 구현과 같은 방식이다. BatchNorm 통계도 세 종류 이미지를 함께 보고 계산한다)
        if args.augmix:
            x = torch.cat([orig, aug1, aug2], dim = 0)
        else:
            x = orig

        ### < 2. 예측 > ###
        logits = model(x)

        if args.augmix:
            logits_o, logits_1, logits_2 = torch.chunk(logits, 3)
        else:
            logits_o = logits

        ### < 3. 손실 계산 > ###
        # 기본: 정답과의 CrossEntropy (원본 이미지 예측만 사용)
        loss = F.cross_entropy(logits_o, labels, label_smoothing = args.label_smoothing)

        # AugMix: 세 예측이 서로 비슷하도록 JSD 를 더한다
        if args.augmix:
            loss = loss + args.augmix_lambda * jsd_loss(logits_o, logits_1, logits_2)

        # KD: teacher 의 예측도 따라가게 한다. 변형된 입력에서도 teacher 를 따라가는 것이 핵심이라
        #     teacher 에게도 같은 입력 x 를 준다. teacher 는 학습하지 않으므로 no_grad.
        if teacher is not None:
            with torch.no_grad():
                teacher_logits = teacher(x)

            distill = kd_loss(logits, teacher_logits, args.kd_temp)
            loss = (1 - args.kd_alpha) * loss + args.kd_alpha * distill

        ### < 4. 가중치 갱신 > ###
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if step % 100 == 0:
            print(f"Step {step} | Loss: {loss.item():.4f}")

    return total_loss / len(loader)
