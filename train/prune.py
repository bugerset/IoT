# Pruning(가지치기) 실행 파일.  python -m train.prune [옵션]
#
# Pruning 이란: 모델에서 중요하지 않은 부분을 잘라내서 작고 빠르게 만드는 것.
#
#   structured   (구조적)   : 채널(필터) 단위로 통째로 잘라낸다.
#                             레이어가 실제로 작아지므로 TensorRT 에서 속도 이득이 있다.  <- 배포용
#   unstructured (비구조적) : 가중치 개별 값을 0 으로 만든다.
#                             모델 모양은 그대로라서 TensorRT 에서는 빨라지지 않는다.   <- 보고서 비교용
#
# 흐름: 원본 평가 -> pruning -> 평가(정확도 떨어짐) -> fine-tune 으로 정확도 회복 -> 최종 평가 -> 저장
# 어떤 모델이든 쓸 수 있다 (--model 파일경로.py:함수이름).
#
# 예
#   python -m train.prune --model my_model.py:build --normalize --ckpt checkpoints/my/last.pt \
#       --method structured --ratio 0.3 --epoch 20 --kd --out checkpoints/pruned.pt
import argparse
import copy
import os

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
import torch_pruning as tp
from torch.utils.data import DataLoader

from data import cifar100
from train.train import train_one_epoch
from utils.device import device_setting
from utils.eval import evaluate
from utils.load_model import core_model, load_model
from utils.seed import set_seed


# 모델의 마지막 Linear 레이어 = 100개 클래스를 내놓는 분류기
def last_linear(model):
    linear_layers = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            linear_layers.append(module)

    return linear_layers[-1]


# 구조적 pruning: 채널 중요도를 계산해서 덜 중요한 채널을 잘라낸다.
#   ratio    : 레이어마다 잘라낼 채널 비율 (0.3 = 각 레이어 채널의 약 30%)
#              앞 레이어의 출력과 뒤 레이어의 입력이 함께 줄고 round_to 로 내림도 하므로,
#              Params / MACs 는 30% 보다 훨씬 많이 줄어든다 (ResNet-18, ratio 0.3 이면 Params 약 -53%)
#   round_to : 남는 채널 수를 이 값의 배수로 맞춘다 (GPU 텐서코어가 8의 배수에서 효율적)
#   p        : 1 이면 L1 norm, 2 이면 L2 norm 으로 중요도를 계산한다 (가중치 절댓값이 작은 채널 = 덜 중요)
def structured_prune(model, example, ratio, round_to, p):
    # 분류기의 출력 채널(=클래스 100개)은 자르면 안 되므로 제외한다
    classifier = last_linear(model)

    pruner = tp.pruner.MagnitudePruner(model, example,
        importance = tp.importance.MagnitudeImportance(p = p),
        pruning_ratio = ratio,
        ignored_layers = [classifier],
        round_to = round_to)

    # 레이어끼리 채널 수가 연결되어 있는 곳(skip connection 등)은 함께 잘라서 모양이 맞게 유지된다
    pruner.step()


# 비구조적 pruning: 모든 conv / linear 가중치를 통틀어 절댓값이 작은 ratio 만큼을 0 으로 만든다.
# 마스크(어디를 0 으로 했는지)를 유지해서, fine-tune 중에 0 이 다시 살아나지 않게 한다.
def unstructured_prune(model, ratio):
    targets = []
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            targets.append((module, "weight"))

    torch_prune.global_unstructured(targets, pruning_method = torch_prune.L1Unstructured, amount = ratio)

    return targets


# 가중치 중 0 인 비율
def sparsity(model):
    zeros = 0
    total = 0

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            zeros += (module.weight == 0).sum().item()
            total += module.weight.numel()

    return zeros / total


def main():
    parser = argparse.ArgumentParser()

    ### < 기본 설정 > ###
    parser.add_argument("--seed", type = int, default = 845)
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름")
    parser.add_argument("--ckpt", type = str, default = "", help = "pruning 할 학습된 가중치")
    parser.add_argument("--normalize", action = "store_true", default = False)
    parser.add_argument("--out", type = str, default = "./checkpoints/pruned.pt", help = "pruning 결과 저장 위치")

    ### < 데이터 > ###
    parser.add_argument("--data-root", type = str, default = "./datasets")
    parser.add_argument("--num-workers", type = int, default = 0)

    ### < pruning 설정 > ###
    parser.add_argument("--method", type = str, default = "structured", choices = ["structured", "unstructured"])
    parser.add_argument("--ratio", type = float, default = 0.3, help = "자를 비율 (구조적: 채널, 비구조적: 가중치)")
    parser.add_argument("--importance", type = str, default = "l1", choices = ["l1", "l2"], help = "채널 중요도 기준 (구조적만)")
    parser.add_argument("--round-to", type = int, default = 8, help = "남는 채널 수를 이 값의 배수로 (구조적만)")

    ### < fine-tune 설정 (epoch 0 이면 pruning 만 하고 끝) > ###
    parser.add_argument("--epoch", type = int, default = 0)
    parser.add_argument("--batch-size", type = int, default = 128)
    parser.add_argument("--lr", type = float, default = 0.01)
    parser.add_argument("--momentum", type = float, default = 0.9)
    parser.add_argument("--weight-decay", type = float, default = 5e-4)
    parser.add_argument("--label-smoothing", type = float, default = 0.0)
    parser.add_argument("--augmix", action = "store_true", default = False)
    parser.add_argument("--augmix-lambda", type = float, default = 12.0)
    parser.add_argument("--augmix-all", action = "store_true", default = False)
    parser.add_argument("--augmix-severity", type = float, default = 3.0)
    parser.add_argument("--noise-aug", type = float, default = 0.0)
    parser.add_argument("--kd", action = "store_true", default = False,
        help = "pruning 전의 원본 모델을 teacher 로 써서 fine-tune (정확도 회복에 도움)")
    parser.add_argument("--kd-alpha", type = float, default = 0.9)
    parser.add_argument("--kd-temp", type = float, default = 4.0)

    args = parser.parse_args()
    set_seed(args.seed, True)

    device = device_setting()
    print(f"Device => {device}")

    train_ds, test_ds = cifar100.get_cifar100(root = args.data_root,
        augmix = args.augmix,
        augmix_all = args.augmix_all,
        augmix_severity = args.augmix_severity)
    test_loader = DataLoader(test_ds, batch_size = 500, shuffle = False, num_workers = args.num_workers)

    ### < 1. 원본 모델 평가 > ###
    model = load_model(args.model, args.ckpt, normalize = args.normalize).eval()

    # pruning 도구가 모델 구조를 파악할 때 쓰는 예시 입력
    example = torch.randn(1, 3, 32, 32)

    macs0, params0 = tp.utils.count_ops_and_params(model, example)
    acc0 = evaluate(model.to(device), test_loader, device)
    print(f"Original | Params {params0 / 1e6:.2f}M | MACs {macs0 / 1e6:.1f}M | Clean acc {acc0:.4f}")

    # KD 용 teacher: pruning 하기 "전"에 복사해 둬야 teacher 가 같이 잘리지 않는다
    teacher = None
    if args.kd:
        teacher = copy.deepcopy(model).eval()

        for p in teacher.parameters():
            p.requires_grad = False

    ### < 2. pruning > ###
    # 위 evaluate 때문에 모델이 device(GPU) 에 올라가 있는데, pruning 도구가 구조를 분석할 때 쓰는
    # example 은 CPU 텐서라서 둘의 장치가 어긋나지 않도록 pruning 전에 모델을 CPU 로 되돌린다
    # (비구조적 pruning 도 같이 CPU 에서 한다)
    model = model.cpu()

    if args.method == "structured":
        p = 1 if args.importance == "l1" else 2
        structured_prune(model, example, args.ratio, args.round_to, p)

        macs1, params1 = tp.utils.count_ops_and_params(model, example)
    else:
        masked_layers = unstructured_prune(model, args.ratio)

        # 비구조적 pruning 은 모델 모양이 그대로이고 값만 0 이 되므로 연산량 / 파라미터 수가 달라지지 않는다
        macs1, params1 = macs0, params0

    model = model.to(device)

    acc1 = evaluate(model, test_loader, device)
    print(f"Pruned   | Params {params1 / 1e6:.2f}M | MACs {macs1 / 1e6:.1f}M | Clean acc {acc1:.4f} | Sparsity {sparsity(model):.3f}")

    ### < 3. fine-tune: 잘라서 떨어진 정확도를 다시 학습으로 회복 > ###
    if args.epoch > 0:
        train_loader = DataLoader(train_ds, batch_size = args.batch_size, shuffle = True,
            num_workers = args.num_workers, drop_last = True)

        optimizer = torch.optim.SGD(model.parameters(), lr = args.lr, momentum = args.momentum,
            weight_decay = args.weight_decay, nesterov = True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epoch)

        for epoch in range(args.epoch):
            print(f"Fine-tune epoch {epoch + 1}/{args.epoch}")

            train_loss = train_one_epoch(model = model,
                loader = train_loader,
                optimizer = optimizer,
                device = device,
                args = args,
                teacher = teacher)
            scheduler.step()

            acc = evaluate(model, test_loader, device)
            print(f"Epoch {epoch + 1} | Train loss: {train_loss:.4f} | Clean acc: {acc:.4f}")

    ### < 4. 마무리 > ###
    # 비구조적: 마스크를 가중치에 굳혀서 일반 모델로 되돌린다 (이후 저장 / ONNX 변환이 가능해진다)
    if args.method == "unstructured":
        for module, name in masked_layers:
            torch_prune.remove(module, name)

    acc2 = evaluate(model, test_loader, device)
    print(f"Final    | Params {params1 / 1e6:.2f}M | MACs {macs1 / 1e6:.1f}M | Clean acc {acc2:.4f} | Sparsity {sparsity(model):.3f}")

    ### < 5. 저장 > ###
    # 구조적: 채널 수가 바뀐 모델이라 일반 state_dict 로는 다시 불러올 수 없다.
    #         torch_pruning 형식으로 저장하면 load_model 이 같은 구조로 되돌려 준다.
    # 비구조적: 모델 구조가 같으니 일반 state_dict (0 이 섞인 가중치) 로 저장한다.
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok = True)

    core = core_model(model, args.normalize).cpu()

    if args.method == "structured":
        torch.save(tp.state_dict(core), args.out)
    else:
        torch.save(core.state_dict(), args.out)

    print(f"Saved => {args.out}")


if __name__ == "__main__":
    main()
