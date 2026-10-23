# AugMix (Hendrycks et al., 2020): 강건성을 높이는 데이터 augmentation.
#
# 아이디어
#   1) 이미지에 약한 변형(회전, 이동, 기울이기 등)을 여러 개 이어 붙인 "변형 경로"를 3개 만든다.
#   2) 세 경로 결과를 랜덤 비율로 섞고, 다시 원본과 섞는다.
#   3) 학습할 때 원본 / 변형1 / 변형2 세 장의 예측이 서로 비슷하도록 JSD 손실을 건다.
#      (손실은 train/train.py 의 jsd_loss)
#
# 테스트 변형(대비, 밝기, 색, 선명도)과 겹치는 연산은 일부러 뺐다.
# 그래야 CIFAR-100-C 로 "처음 보는 변형에 대한 일반화" 를 공정하게 볼 수 있다.
#
# 난수는 파이썬 random 만 쓴다. DataLoader 워커마다 시드가 따로 정해져서 워커끼리 같은 값이 안 나온다.
import random

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 32


### < 연산 강도 계산 도우미 > ###

# 0.1 ~ severity 사이에서 이번에 쓸 강도를 랜덤으로 뽑는다
def _level(severity):
    return random.uniform(0.1, severity)


# 강도(0~10 스케일)를 정수 / 실수 파라미터로 바꾼다
def _int_parameter(level, maxval):
    return int(level * maxval / 10)


def _float_parameter(level, maxval):
    return float(level) * maxval / 10.0


# 절반 확률로 부호를 뒤집는다 (왼쪽/오른쪽, 위/아래 둘 다 나오도록)
def _sample_sign(value):
    if random.random() > 0.5:
        return -value

    return value


### < 이미지 변형 연산 9종 > ###

def autocontrast(img, severity):
    return ImageOps.autocontrast(img)


def equalize(img, severity):
    return ImageOps.equalize(img)


# 색 표현 비트 수를 줄인다
def posterize(img, severity):
    bits = 4 - _int_parameter(_level(severity), 4)

    return ImageOps.posterize(img, max(1, bits))


def rotate(img, severity):
    degrees = _sample_sign(_int_parameter(_level(severity), 30))

    return img.rotate(degrees, resample = Image.BILINEAR)


# 밝기가 기준값 이상인 픽셀을 반전시킨다
def solarize(img, severity):
    threshold = 256 - _int_parameter(_level(severity), 256)

    return ImageOps.solarize(img, threshold)


def shear_x(img, severity):
    shear = _sample_sign(_float_parameter(_level(severity), 0.3))

    return img.transform((IMAGE_SIZE, IMAGE_SIZE), Image.AFFINE, (1, shear, 0, 0, 1, 0), resample = Image.BILINEAR)


def shear_y(img, severity):
    shear = _sample_sign(_float_parameter(_level(severity), 0.3))

    return img.transform((IMAGE_SIZE, IMAGE_SIZE), Image.AFFINE, (1, 0, 0, shear, 1, 0), resample = Image.BILINEAR)


def translate_x(img, severity):
    shift = _sample_sign(_int_parameter(_level(severity), IMAGE_SIZE / 3))

    return img.transform((IMAGE_SIZE, IMAGE_SIZE), Image.AFFINE, (1, 0, shift, 0, 1, 0), resample = Image.BILINEAR)


def translate_y(img, severity):
    shift = _sample_sign(_int_parameter(_level(severity), IMAGE_SIZE / 3))

    return img.transform((IMAGE_SIZE, IMAGE_SIZE), Image.AFFINE, (1, 0, 0, 0, 1, shift), resample = Image.BILINEAR)


AUGMENTATIONS = [autocontrast, equalize, posterize, rotate, solarize, shear_x, shear_y, translate_x, translate_y]

to_tensor = transforms.ToTensor()


# 이미지 한 장을 AugMix 로 변형해서 텐서로 돌려준다
#   severity : 연산 강도 상한
#   width    : 변형 경로 개수
#   depth    : 한 경로에 이어 붙일 연산 개수 (-1 이면 1~3개 랜덤)
#   alpha    : 섞는 비율을 뽑는 분포의 모양 (1 이면 고르게 랜덤)
def augmix(img, severity = 3, width = 3, depth = -1, alpha = 1.0):
    # 경로별 섞는 비율 (합이 1) : 감마 분포 값을 합으로 나누면 디리클레 분포가 된다
    gammas = []
    for _ in range(width):
        gammas.append(random.gammavariate(alpha, 1.0))

    weights = []
    for g in gammas:
        weights.append(g / sum(gammas))

    # 섞인 변형 이미지가 차지하는 비율 m (0 ~ 1). 원본은 (1 - m) 만큼 남는다
    mix_ratio = random.betavariate(alpha, alpha)

    # 각 경로를 만들고 비율대로 더한다
    mixed = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
    for i in range(width):
        path_img = img.copy()

        if depth > 0:
            num_ops = depth
        else:
            num_ops = random.randint(1, 3)

        for _ in range(num_ops):
            operation = random.choice(AUGMENTATIONS)
            path_img = operation(path_img, severity)

        mixed += weights[i] * to_tensor(path_img)

    # 원본과 다시 섞는다 (원본 1 - m : 변형 m)
    return (1 - mix_ratio) * to_tensor(img) + mix_ratio * mixed


# 학습 데이터 한 장마다 (원본, AugMix 변형 1, AugMix 변형 2) 세 장을 돌려주는 데이터셋 래퍼.
# 이 세 장으로 JSD 일관성 손실을 계산한다.
class AugMixDataset(Dataset):
    def __init__(self, base_ds):
        self.base_ds = base_ds

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        img, label = self.base_ds[idx]

        return (to_tensor(img), augmix(img), augmix(img)), label
