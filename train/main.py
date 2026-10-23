# 학습 실행 파일.  python -m train.main [옵션]
#
# 하는 일: CIFAR-100 으로 모델을 학습하고, epoch 마다 clean test 정확도를 출력하며 체크포인트를 저장한다.
#
# 자주 쓰는 예
#   기본 학습 (ResNet-18)      : python -m train.main
#   팀원 모델로 학습           : python -m train.main --model my_model.py:build --normalize --name my
#   강건성 augmentation        : python -m train.main --augmix --noise-aug 0.5
#   지식 증류 (KD)             : python -m train.main --model student.py:build --teacher teacher.py:build \
#                                  --teacher-ckpt checkpoints/teacher/last.pt
import os

import torch
from torch.utils.data import DataLoader

from data import cifar100
from train.train import train_one_epoch
from utils.device import device_setting
from utils.eval import evaluate
from utils.load_model import core_model, load_model
from utils.parser import parse_args
from utils.seed import set_seed


def main():
    args = parse_args()
    set_seed(args.seed, True)

    device = device_setting()
    print(f"Device => {device}")

    ### < 데이터 > ###
    train_ds, test_ds = cifar100.get_cifar100(root = args.data_root, augmix = args.augmix)

    train_loader = DataLoader(train_ds, batch_size = args.batch_size, shuffle = True,
        num_workers = args.num_workers, drop_last = True)
    test_loader = DataLoader(test_ds, batch_size = 500, shuffle = False, num_workers = args.num_workers)

    ### < 모델 > ###
    model = load_model(args.model, normalize = args.normalize).to(device)

    # KD 를 쓰면 teacher 를 불러온다. teacher 는 가르치기만 하고 학습하지 않는다.
    #   eval() : BatchNorm 통계를 고정하는 평가 모드
    #   requires_grad = False : teacher 쪽은 기울기를 계산하지 않게 해서 메모리와 시간을 아낀다
    teacher = None
    if args.teacher != "none":
        teacher = load_model(args.teacher, args.teacher_ckpt, normalize = args.teacher_normalize).to(device)
        teacher.eval()

        for p in teacher.parameters():
            p.requires_grad = False

    ### < 학습 설정 > ###
    # SGD + cosine 스케줄: 학습률을 epoch 에 따라 0 까지 부드럽게 줄인다
    optimizer = torch.optim.SGD(model.parameters(), lr = args.lr, momentum = args.momentum,
        weight_decay = args.weight_decay, nesterov = True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epoch)

    ### < 저장 위치 > ###
    # --name 이 없으면 모델 이름으로 폴더를 만든다.
    # "my_model.py:build" 같은 값을 폴더 이름으로 쓰면 경로가 깨지므로 파일 이름만 사용한다.
    model_file = args.model.split(":")[0]
    if args.name:
        name = args.name
    elif model_file.endswith(".py"):
        name = os.path.splitext(os.path.basename(model_file))[0]
    else:
        name = model_file

    save_dir = os.path.join(args.save_dir, name)
    os.makedirs(save_dir, exist_ok = True)

    ### < 학습 루프 > ###
    for epoch in range(args.epoch):
        print(f"Epoch {epoch + 1}/{args.epoch}")

        train_loss = train_one_epoch(model = model,
            loader = train_loader,
            optimizer = optimizer,
            device = device,
            args = args,
            teacher = teacher)
        scheduler.step()

        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch + 1} | Train loss: {train_loss:.4f} | Clean acc: {acc:.4f}")

        # 체크포인트에는 "안쪽 모델"만 저장한다. 그래야 --normalize 를 켜든 끄든 같은 파일을 쓸 수 있다.
        state = core_model(model, args.normalize).state_dict()
        torch.save(state, os.path.join(save_dir, "last.pt"))

        if (epoch + 1) % args.save_every == 0:
            torch.save(state, os.path.join(save_dir, f"E_{epoch + 1}.pt"))


if __name__ == "__main__":
    main()
