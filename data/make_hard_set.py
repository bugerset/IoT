# "어려운 평가 세트" 만들기 (강건성을 가혹하게 재는 블랙박스 느낌의 테스트 셋).
#
# 왜 만드나
#   과제는 Noise / Blur / 밝기 변형이 공지돼 있지만, 비공개 셋에 다른 변형이 섞여 있을 수도 있다.
#   data/corruptions.py 의 8종은 학습 augmentation(--noise-aug)에도 쓰이므로, 그걸로만 평가하면 점수가 낙관적이다.
#   그래서 "학습에 쓰지 않은 변형"과 "변형을 여러 개 겹친 것"을 잔뜩 섞어서, 모르는 변형에도 버티는지 본다.
#
# 이미지 한 장마다 아래 다섯 종류 중 하나를 확률대로 골라 만든다 (종류, 변형, 강도는 모두 랜덤)
#   clean      10% : 원본 그대로
#   announced  15% : 공지된 8종 (data/corruptions.py), 강도 3~5
#   official   30% : 진짜 CIFAR-100-C 19종 (datasets/CIFAR-100-C), 강도 3~5
#   new        20% : 이 파일에서 새로 만든 8종 (학습에 쓰인 적 없음), 강도 3~5
#   composite  25% : 위 announced + new 16종 중 2~3개를 연달아 겹침, 각 강도 2~4
#
# 주의 (블랙박스로 유지하려면)
#   - 이 파일의 변형 함수를 학습 augmentation 에 가져다 쓰지 않는다. 쓰는 순간 "처음 보는 변형"이 아니게 된다.
#   - 시드를 바꿔서 팀원이 모르는 세트를 따로 만들어 두면 더 블랙박스에 가깝다.
#
# 만들어지는 것 (data/make_fake_private.py 와 같은 구조라 evaluate/predict.py 에도 그대로 쓸 수 있다)
#   <out>/images/00000.png ...  : 변형된 이미지
#   <out>/labels.csv            : 정답 (filename,label)
#   <out>/meta.csv              : 어떤 변형을 겹쳤는지 (filename,tier,recipe).  evaluate/eval_hard.py 가 변형별 점수를 낼 때 쓴다
#
# 실행 예:  python -m data.make_hard_set --out ./hard_set --n 10000
import argparse
import csv
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import cifar100
from data.cifar100c import CORRUPTIONS_EXTRA, CORRUPTIONS_MAIN, PER_SEVERITY
from data.corruptions import CORRUPTIONS as ANNOUNCED


### < 새 변형 8종 (학습에 쓰지 않는다) > ###
# 입력은 [0, 1] 텐서 (B, 3, H, W), 강도(severity)는 1(약함) ~ 5(강함).

# 이미지를 좌우 어느 쪽으로든 기울인다. 모서리는 검게 비는 채로 둔다 (실제로 사진을 돌리면 그렇다)
def rotate(x, severity):
    angles = [8, 15, 22, 30, 40]
    angle = random.choice([-1, 1]) * angles[severity - 1] * math.pi / 180

    theta = torch.tensor([[math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0]], dtype = x.dtype)
    theta = theta.unsqueeze(0).repeat(x.shape[0], 1, 1)

    grid = F.affine_grid(theta, list(x.shape), align_corners = False)

    return F.grid_sample(x, grid, padding_mode = "zeros", align_corners = False)


# 한쪽으로 밀리듯 찌그러뜨린다 (가로 방향 전단)
def shear(x, severity):
    amounts = [0.1, 0.2, 0.3, 0.4, 0.5]
    amount = random.choice([-1, 1]) * amounts[severity - 1]

    theta = torch.tensor([[1.0, amount, 0.0], [0.0, 1.0, 0.0]], dtype = x.dtype)
    theta = theta.unsqueeze(0).repeat(x.shape[0], 1, 1)

    grid = F.affine_grid(theta, list(x.shape), align_corners = False)

    return F.grid_sample(x, grid, padding_mode = "zeros", align_corners = False)


# 이미지의 일부를 네모로 가린다 (검정 / 회색 / 흰색 중 하나)
def occlusion(x, severity):
    counts = [1, 1, 2, 2, 3]
    sizes = [0.15, 0.20, 0.25, 0.30, 0.35]

    out = x.clone()
    height, width = x.shape[-2:]
    side = max(1, int(round(sizes[severity - 1] * height)))

    for _ in range(counts[severity - 1]):
        top = random.randint(0, height - side)
        left = random.randint(0, width - side)
        out[:, :, top:top + side, left:left + side] = random.choice([0.0, 0.5, 1.0])

    return out


# R / G / B 채널마다 다른 비율로 곱한다 (조명 색이 달라진 것처럼 색이 한쪽으로 치우침)
def color_shift(x, severity):
    strengths = [0.1, 0.2, 0.3, 0.4, 0.5]
    strength = strengths[severity - 1]

    # 채널마다 1 - strength ~ 1 + strength 사이의 배율
    gains = 1 + (torch.rand(x.shape[0], 3, 1, 1) * 2 - 1) * strength

    return torch.clamp(x * gains.to(x.dtype), 0, 1)


# 가장자리로 갈수록 어두워진다 (렌즈 주변부가 어두운 사진)
def vignette(x, severity):
    strengths = [0.3, 0.5, 0.7, 0.85, 1.0]
    strength = strengths[severity - 1]

    height, width = x.shape[-2:]
    ys = torch.linspace(-1, 1, height)
    xs = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(ys, xs, indexing = "ij")

    # 중심에서 0, 모서리에서 1 이 되는 거리
    distance = torch.sqrt(xx ** 2 + yy ** 2) / math.sqrt(2)
    mask = 1 - strength * distance ** 2

    return torch.clamp(x * mask.to(x.dtype), 0, 1)


# 색 단계를 줄인다 (채널당 256단계 -> levels 단계). 낮을수록 뭉개져서 색이 층을 이룬다
def posterize(x, severity):
    levels = [64, 32, 16, 8, 4]
    level = levels[severity - 1]

    return torch.round(x * (level - 1)) / (level - 1)


# 감마 보정: 중간 톤만 밝거나 어둡게 한다. 밝기(brightness)처럼 전체를 더하고 빼는 것과 다른 종류의 노출 변화
def gamma(x, severity):
    gammas = [1.3, 1.6, 2.0, 2.5, 3.0]
    value = gammas[severity - 1]

    # 어둡게 / 밝게 방향은 랜덤
    if random.random() < 0.5:
        value = 1 / value

    return torch.clamp(x, 0, 1) ** value


# 가로 줄무늬 잡음: 줄(행)마다 밝기가 조금씩 달라진다 (센서 노이즈 중 banding)
def banding(x, severity):
    strengths = [0.03, 0.05, 0.07, 0.09, 0.12]
    strength = strengths[severity - 1]

    noise = torch.randn(x.shape[0], 1, x.shape[2], 1) * strength

    return torch.clamp(x + noise.to(x.dtype), 0, 1)


NEW_CORRUPTIONS = {
    "rotate": rotate,
    "shear": shear,
    "occlusion": occlusion,
    "color_shift": color_shift,
    "vignette": vignette,
    "posterize": posterize,
    "gamma": gamma,
    "banding": banding,
}

# 겹칠 때 후보로 쓰는 16종 (공지 8 + 새 8)
STACKABLE = {**ANNOUNCED, **NEW_CORRUPTIONS}

# 이미지 종류별 비율. 합이 1 이어야 한다
TIERS = [("clean", 0.10), ("announced", 0.15), ("official", 0.30), ("new", 0.20), ("composite", 0.25)]


# 변형 하나를 (1, 3, 32, 32) 텐서에 적용하고, 결과를 0~255 정수로 한 번 깎는다.
# 실제 이미지 파일로 저장될 때도 이렇게 깎이므로 단계마다 맞춰 둔다.
def apply_one(x, funcs, name, severity):
    out = funcs[name](x, severity)

    return torch.round(torch.clamp(out, 0, 1) * 255) / 255


def main():
    parser = argparse.ArgumentParser()

    ### < 기본 설정 > ###
    parser.add_argument("--seed", type = int, default = 845, help = "랜덤 시드 (바꾸면 다른 세트가 나온다)")
    parser.add_argument("--data-root", type = str, default = "./datasets", help = "CIFAR-100 폴더 (없으면 다운로드)")
    parser.add_argument("--c-root", type = str, default = "./datasets/CIFAR-100-C", help = "CIFAR-100-C 폴더 (official 종류에 필요)")
    parser.add_argument("--out", type = str, default = "./hard_set", help = "세트를 저장할 폴더")
    parser.add_argument("--n", type = int, default = 10000, help = "만들 이미지 수 (최대 10000: test 이미지마다 한 장씩)")

    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    _, test_ds = cifar100.get_cifar100(root = args.data_root)

    # 진짜 CIFAR-100-C 19종. 파일 하나가 150MB 쯤 돼서 통째로 올리지 않고 필요한 줄만 읽는다 (mmap)
    official_names = CORRUPTIONS_MAIN + CORRUPTIONS_EXTRA
    official = {}
    for name in official_names:
        path = os.path.join(args.c_root, name + ".npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 가 없다. python -m evaluate.eval --download-c 로 CIFAR-100-C 를 먼저 받는다.")
        official[name] = np.load(path, mmap_mode = "r")

    image_dir = os.path.join(args.out, "images")
    os.makedirs(image_dir, exist_ok = True)

    # test 셋에서 n 장을 무작위로 고른다
    indices = random.sample(range(len(test_ds)), args.n)
    tier_names = [name for name, _ in TIERS]
    tier_weights = [weight for _, weight in TIERS]

    label_rows = []
    meta_rows = []
    for i, idx in enumerate(indices):
        image, label = test_ds[idx]
        image = image.unsqueeze(0)

        tier = random.choices(tier_names, weights = tier_weights)[0]

        if tier == "clean":
            recipe = "clean"
            image = torch.round(image * 255) / 255

        elif tier == "announced":
            name = random.choice(list(ANNOUNCED))
            severity = random.randint(3, 5)
            image = apply_one(image, ANNOUNCED, name, severity)
            recipe = f"announced:{name}@{severity}"

        elif tier == "official":
            # 같은 test 이미지(idx)의 강도 severity 번째 변형본을 가져온다 (파일은 강도 1~5 가 10000장씩 이어진 구조)
            name = random.choice(official_names)
            severity = random.randint(3, 5)
            row = official[name][(severity - 1) * PER_SEVERITY + idx]
            image = torch.from_numpy(np.array(row)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            recipe = f"official:{name}@{severity}"

        elif tier == "new":
            name = random.choice(list(NEW_CORRUPTIONS))
            severity = random.randint(3, 5)
            image = apply_one(image, NEW_CORRUPTIONS, name, severity)
            recipe = f"new:{name}@{severity}"

        else:
            # 겹치기: 서로 다른 변형 2~3개를 순서대로. 너무 세면 사람도 못 알아보므로 강도는 2~4 로 낮춘다
            names = random.sample(list(STACKABLE), random.randint(2, 3))
            parts = []
            for name in names:
                severity = random.randint(2, 4)
                image = apply_one(image, STACKABLE, name, severity)
                parts.append(f"{name}@{severity}")
            recipe = "composite:" + "+".join(parts)

        # 실제 이미지 파일처럼 0~255 정수로 저장한다 (PNG 는 손실 없는 형식)
        array = (image[0] * 255).round().byte().permute(1, 2, 0).numpy()
        filename = f"{i:05d}.png"
        Image.fromarray(array).save(os.path.join(image_dir, filename))

        label_rows.append([filename, label])
        meta_rows.append([filename, tier, recipe])

    with open(os.path.join(args.out, "labels.csv"), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(label_rows)

    with open(os.path.join(args.out, "meta.csv"), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "tier", "recipe"])
        writer.writerows(meta_rows)

    print(f"Saved {args.n} images => {image_dir}")


if __name__ == "__main__":
    main()
