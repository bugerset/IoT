# 이미지 변형(corruption) 8종: Noise 3 + Blur 3 + 밝기 2.
# 과제의 비공개 데이터셋이 "원본 + Noise / Blur / 밝기 변화" 라서 그 3종류를 흉내 낸다.
#
# 쓰이는 곳
#   - 학습 augmentation  : random_corrupt()  (train/main.py / train/prune.py 의 --noise-aug, train/train.py 에서 호출)
#   - 가짜 비공개 셋 생성 : data/make_fake_private.py
#   - 빠른 강건성 확인   : utils/eval.py 의 evaluate_synthetic()  (evaluate/eval.py --synthetic, deploy/quantize.py 의 corrupted 열)
#   - 양자화 보정 이미지 : deploy/quantize.py 의 random_corrupt()  (calibration 이미지 일부를 변형해서 섞음)
#
# 입력은 모두 [0, 1] 범위 텐서 (B, 3, H, W), 강도(severity)는 1(약함) ~ 5(강함).
# 주의: 강도 수치 일부(가우시안/샷/임펄스 노이즈, 밝기, 대비)는 CIFAR-100-C 와 같은 값을 쓰지만,
#       구현은 torch 로 새로 작성했다(밝기 방향 랜덤 등). 그래서 점수가 CIFAR-100-C 와 똑같지는 않다.
#       CIFAR-100-C 는 학습에 쓰지 않고 검증 전용으로 남겨 둬야 점수가 낙관적으로 나오지 않는다.
import math
import random

import torch
import torch.nn.functional as F


# 이미지 전체에 같은 커널(필터)을 적용하는 함수. 블러 3종이 공통으로 쓴다.
def _apply_kernel(x, kernel):
    channels = x.shape[1]

    # (k, k) 커널을 채널별로 따로 적용하도록 (채널수, 1, k, k) 모양으로 만든다
    kernel = kernel.to(x.device, x.dtype)
    kernel = kernel[None, None].repeat(channels, 1, 1, 1)

    # 가장자리가 어두워지지 않도록 테두리를 거울처럼 반사해서 채운 뒤 필터를 적용한다
    pad = kernel.shape[-1] // 2
    x = F.pad(x, (pad, pad, pad, pad), mode = "reflect")

    return F.conv2d(x, kernel, groups = channels)


### < Noise 3종 > ###

# 모든 픽셀에 정규분포 잡음을 더한다
def gaussian_noise(x, severity):
    sigmas = [0.04, 0.06, 0.08, 0.09, 0.10]
    sigma = sigmas[severity - 1]

    noisy = x + torch.randn_like(x) * sigma

    # 잡음을 더하면 [0, 1] 을 벗어날 수 있어서, 올바른 픽셀 범위로 잘라낸다 (clamp)
    return torch.clamp(noisy, 0, 1)


# 빛의 양이 적을 때 생기는 잡음(포아송 분포).
# torch.poisson 은 장치에 따라 지원이 안 될 수 있어 정규분포로 근사한다.
def shot_noise(x, severity):
    scales = [500, 250, 100, 75, 50]
    scale = scales[severity - 1]

    # 밝은 픽셀일수록 잡음이 크다 (분산이 x / scale)
    std = torch.sqrt(x.clamp(min = 0) / scale)
    noisy = x + std * torch.randn_like(x)

    # 잡음을 더하면 [0, 1] 을 벗어날 수 있어서 잘라낸다
    return torch.clamp(noisy, 0, 1)


# 소금-후추 잡음: 일부 값(R/G/B 채널별로 따로)이 검정(0) 또는 흰색(1)으로 바뀐다
def impulse_noise(x, severity):
    amounts = [0.01, 0.02, 0.03, 0.05, 0.07]
    amount = amounts[severity - 1]

    r = torch.rand_like(x)
    out = x.clone()

    # 바뀔 값 중 절반은 검정, 절반은 흰색
    out[r < amount / 2] = 0.0
    out[(r >= amount / 2) & (r < amount)] = 1.0

    return out


### < Blur 3종 > ###

# 초점이 안 맞은 것처럼 원반(disk) 모양으로 번진다
def defocus_blur(x, severity):
    radii = [0.8, 1.2, 1.6, 2.0, 2.5]
    radius = radii[severity - 1]
    half = math.ceil(radius)

    # 커널 칸마다 중심에서의 거리를 구한다
    coords = torch.arange(-half, half + 1, dtype = torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing = "ij")
    distance = torch.sqrt(xx ** 2 + yy ** 2)

    # 반지름 - 0.5 안쪽까지는 1, 그 바깥 한 칸(픽셀 1개 폭) 구간에서 1 -> 0 으로 줄어드는 원반.
    # 가장자리를 계단이 아니라 부드럽게 만들려는 것이다.
    kernel = torch.clamp(radius + 0.5 - distance, 0, 1)
    kernel = kernel / kernel.sum()

    return _apply_kernel(x, kernel)


# 가우시안 필터로 부드럽게 흐린다
def gaussian_blur(x, severity):
    sigmas = [0.5, 0.7, 0.9, 1.1, 1.4]
    sigma = sigmas[severity - 1]
    half = math.ceil(3 * sigma)

    # 1차원 종 모양 곡선을 만들고, 가로 x 세로로 곱해 2차원 커널을 만든다
    coords = torch.arange(-half, half + 1, dtype = torch.float32)
    bell = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = bell[:, None] * bell[None, :]
    kernel = kernel / kernel.sum()

    return _apply_kernel(x, kernel)


# 카메라가 움직인 것처럼 한 방향으로 길게 번진다.
# 방향은 이 함수를 부를 때마다(= 배치마다) 한 번 랜덤으로 정해서, 배치 안의 이미지는 같은 방향이다.
def motion_blur(x, severity):
    lengths = [3, 4, 5, 6, 7]
    length = lengths[severity - 1]
    angle = random.uniform(0, math.pi)

    # 커널 크기는 홀수여야 중심이 있다
    if length % 2 == 1:
        size = length
    else:
        size = length + 1
    center = size // 2

    # 커널 중심을 지나는 직선을 그린다.
    # 길이의 4배만큼 촘촘히 점을 찍는다: 점 사이가 한 칸보다 훨씬 작아야 대각선에서도 칸이 비지 않고 이어진다.
    kernel = torch.zeros(size, size)
    steps = torch.linspace(-(length - 1) / 2, (length - 1) / 2, steps = 4 * length)
    for t in steps:
        col = int(round(center + t.item() * math.cos(angle)))
        row = int(round(center + t.item() * math.sin(angle)))
        kernel[row, col] = 1.0
    kernel = kernel / kernel.sum()

    return _apply_kernel(x, kernel)


### < 밝기 2종 > ###

# 전체를 더 밝게 또는 더 어둡게 (방향은 이미지마다 랜덤)
def brightness(x, severity):
    deltas = [0.05, 0.10, 0.15, 0.20, 0.30]
    delta = deltas[severity - 1]

    # 이미지마다 +1 또는 -1
    is_brighter = torch.rand(x.shape[0], 1, 1, 1, device = x.device) < 0.5
    sign = is_brighter.to(x.dtype) * 2 - 1

    # 밝기를 바꾼 뒤에도 픽셀 값이 [0, 1] 안에 있도록 잘라낸다
    return torch.clamp(x + sign * delta, 0, 1)

# 대비를 줄인다: 각 이미지의 평균 밝기 쪽으로 픽셀을 끌어당긴다
def contrast(x, severity):
    factors = [0.75, 0.5, 0.4, 0.3, 0.15]
    factor = factors[severity - 1]

    mean = x.mean(dim = (1, 2, 3), keepdim = True)

    # factor < 1 이면 평균에서 멀어진 만큼 줄어든다. 결과는 [0, 1] 안으로 잘라낸다
    return torch.clamp((x - mean) * factor + mean, 0, 1)

# 이름 -> 함수. 다른 파일에서 이 표를 보고 변형을 고른다.
CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "brightness": brightness,
    "contrast": contrast,
}

# 학습용: 배치 안의 각 이미지를 확률 p 로 골라 "랜덤 종류 + 랜덤 강도"로 변형한다.
def random_corrupt(x, p):
    names = list(CORRUPTIONS.keys())
    batch_size = x.shape[0]

    ## 이미지마다 변형할지 말지, 변형한다면 어떤 종류로 할지
    # batch_size중애 p%를 변형
    is_selected = torch.rand(batch_size, device = x.device) < p
    # 그 중에 어떤 변형을 가할까~
    type_index = torch.randint(len(names), (batch_size,), device = x.device)

    out = x.clone()

    # 변형 적용 루프
    for k, name in enumerate(names):
        # CORRUPTIONS에 있는 k번 변형인데~ p%로 선택된 이미지면 
        chosen = torch.nonzero(is_selected & (type_index == k)).squeeze(1)

        if chosen.numel() == 0:
            continue

        # 강도를 선택해서 적용한다.
        severity = random.randint(1, 5)
        out[chosen] = CORRUPTIONS[name](x[chosen], severity)

    return out
