# 정확도 평가 함수 모음.
#   evaluate           : DataLoader 하나에 대한 정확도
#   evaluate_c         : 진짜 CIFAR-100-C (변형 19종 x 강도 5단계) 정확도
#   evaluate_synthetic : 우리가 직접 만든 변형을 clean test 셋에 적용한 정확도 (C 를 못 받았을 때 대용)
#   summarize          : 변형별 정확도를 "공지된 3종(Noise / Blur / 밝기)" 등으로 묶어 평균
import os

import torch
from torch.utils.data import DataLoader, TensorDataset

from data.cifar100c import CORRUPTIONS_EXTRA, CORRUPTIONS_MAIN, GROUPS, load_cifar100c
from data.corruptions import CORRUPTIONS


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    # 평가할 때는 기울기 계산이 필요 없으므로 꺼서 메모리와 시간을 아낀다
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            # logits 중 가장 큰 클래스가 예측값
            preds = model(images).argmax(dim = 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


# 변형별 정확도 줄 위에 찍는 머리글. 숫자 5개가 각각 강도 1(약함) ~ 5(강함) 에 해당한다.
# 숫자 칸 너비(0.4305 = 6글자)에 맞춰서 가운데 정렬한다
def print_severity_header():
    level_text = " ".join("{:^6}".format("lv{}".format(level)) for level in range(1, 6))
    print("{:<20} {}".format("severity (1~5)", level_text))


# 진짜 CIFAR-100-C 평가. 결과는 {변형 이름: [강도1 정확도, ..., 강도5 정확도]}
def evaluate_c(model, c_root, device, batch_size = 500, n = 10000):
    results = {}
    print_severity_header()

    for name in CORRUPTIONS_MAIN + CORRUPTIONS_EXTRA:
        # 다운로드하지 않은 변형 파일은 건너뛴다
        if not os.path.exists(os.path.join(c_root, name + ".npy")):
            continue

        images, labels = load_cifar100c(c_root, name, n)

        accs = []
        for severity in range(5):
            dataset = TensorDataset(images[severity], labels[severity])
            loader = DataLoader(dataset, batch_size = batch_size)
            accs.append(evaluate(model, loader, device))

        results[name] = accs

        acc_text = " ".join("{:.4f}".format(a) for a in accs)
        print("{:<20} {}".format(name, acc_text))

    return results


# 우리가 만든 변형(data/corruptions.py)을 clean test 셋에 직접 적용해서 평가한다.
# --noise-aug 로 학습한 모델은 학습 때 본 변형 함수로 다시 평가하는 셈이라 점수가 실제보다 좋게 나온다.
# (기본값 0.0 으로 학습했다면 해당 없음)
# 빠른 동작 확인용이고, 진짜 강건성은 CIFAR-100-C 로 봐야 한다.
def evaluate_synthetic(model, test_ds, device, batch_size = 500, verbose = True):
    # test 셋 전체를 텐서 하나로 모은다
    all_images = []
    all_labels = []
    for image, label in test_ds:
        all_images.append(image)
        all_labels.append(label)

    images = torch.stack(all_images)
    labels = torch.tensor(all_labels)

    model.eval()
    results = {}
    if verbose:
        print_severity_header()

    for name, corrupt_fn in CORRUPTIONS.items():
        accs = []

        for severity in range(1, 6):
            correct = 0

            with torch.no_grad():
                for start in range(0, len(images), batch_size):
                    batch_x = images[start:start + batch_size].to(device)
                    batch_y = labels[start:start + batch_size].to(device)

                    # 변형을 입힌 뒤 예측
                    batch_x = corrupt_fn(batch_x, severity)
                    preds = model(batch_x).argmax(dim = 1)
                    correct += (preds == batch_y).sum().item()

            accs.append(correct / len(images))

        results[name] = accs

        if verbose:
            acc_text = " ".join("{:.4f}".format(a) for a in accs)
            print("{:<20} {}".format(name, acc_text))

    return results


def _mean(values):
    return sum(values) / len(values)


# 변형별 정확도를 묶어서 평균낸다.
#   noise / blur / brightness : 과제에 공지된 3종 그룹별 평균
#   announced                 : 위 3개 그룹 평균의 평균
#   main_mean                 : 결과에 들어 있는 변형 중 CIFAR-100-C 본체(15종)에 속하는 것만 평균
#                               (CIFAR-100-C 를 다 받았으면 15종, synthetic 이면 겹치는 일부만. 하나도 없으면 생략)
#   all_mean                  : 가지고 있는 모든 변형의 평균
def summarize(results):
    # 변형별로 강도 5단계를 평균낸다
    per_corruption = {}
    for name, accs in results.items():
        per_corruption[name] = _mean(accs)

    summary = {}

    # 그룹별 평균 (그룹 안에서 결과가 있는 변형만 사용)
    for group, names in GROUPS.items():
        found = []
        for name in names:
            if name in per_corruption:
                found.append(per_corruption[name])

        if found:
            summary[group] = _mean(found)

    if summary:
        summary["announced"] = _mean(list(summary.values()))

    main_values = []
    for name in CORRUPTIONS_MAIN:
        if name in per_corruption:
            main_values.append(per_corruption[name])

    if main_values:
        summary["main_mean"] = _mean(main_values)

    summary["all_mean"] = _mean(list(per_corruption.values()))

    return summary
