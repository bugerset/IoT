# 학습 실행 파일.  python -m train.main [옵션]
#
# 하는 일: CIFAR-100 으로 모델을 학습하고, epoch 마다 clean test 정확도를 출력하며 체크포인트를 저장한다.
#
# 자주 쓰는 예
#   기본 학습 (ResNet-18)   : python -m train.main
#   팀원 모델로 학습          : python -m train.main --model my_model.py:build --normalize --name my
#   강건성 augmentation     : python -m train.main --augmix --noise-aug 0.5
#   지식 증류 (KD)          : python -m train.main --model student.py:build --teacher teacher.py:build \
#                                  --teacher-ckpt checkpoints/teacher/last.pt
#   (--model에서 :build는 models/__init__안에 build 함수 참고. "이 파일의 이 함수를 불러서 모델을 받아라"라고 알려주는거)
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
    # args 불러오기
    args = parse_args()

    # 시드 설정
    set_seed(args.seed, True)

    # device 자동 선택
    device = device_setting()
    print(f"Device => {device}")

    ### Dataset -> DataLoader 생성 (torch에서 학습을 위해 데이터 로더를 만드는 코드) ###
    train_ds, test_ds = cifar100.get_cifar100(
        root = args.data_root,
        augmix = args.augmix,
        augmix_all = args.augmix_all,
        augmix_severity = args.augmix_severity
    )

    train_loader = DataLoader(train_ds, batch_size = args.batch_size, shuffle = True,
        num_workers = args.num_workers, drop_last = True)
    test_loader = DataLoader(test_ds, batch_size = 500, shuffle = False, num_workers = args.num_workers)

    ### 모델 불러오기 ###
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
    # SGD(빠르게 수렴하는 장점) + Cosine Scheduler(최대한 미니멈 지점에): 학습률을 epoch 에 따라 0 까지 부드럽게 줄인다.
    optimizer = torch.optim.SGD(model.parameters(), lr = args.lr, momentum = args.momentum,
        weight_decay = args.weight_decay, nesterov = True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epoch)

    ### < 저장 위치 > ###
    # --name 이 없으면 모델 이름으로 폴더를 만든다.
    # "resnet.py:build" 같은 값을 폴더 이름으로 쓰면 경로가 깨지므로 파일 이름만 사용한다.
    #       ex)
    #       --model resnet18                                 │ resnet18    │ checkpoints/resnet18/
    #       --model team_models/my_model.py:build            │ my_model    │ checkpoints/my_model/
    #       --model team_models/my_model.py:build --name e04 │ e04         │ checkpoints/e04/        
    #       --model mypkg.model:build                        │ mypkg.model │ checkpoints/mypkg.model/
    # rsplit(":", 1) -> 윈도우에서 C:\~ 경로라서 C라고 짜를 수 있음. 오류 미리 방지한거
    model_file = args.model.rsplit(":", 1)[0]
    if args.name:
        name = args.name
    elif model_file.endswith(".py"):
        name = os.path.splitext(os.path.basename(model_file))[0]
    else:
        name = model_file

    save_dir = os.path.join(args.save_dir, name)
    os.makedirs(save_dir, exist_ok = True) # <- 파일 있으면 그대로, 없으면 새로 만들기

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

        # --normalize를 켰다면, nn.Sequential로 모델 내부에 끼워맞춘거.
        # 거기에서 삽입한 Normalize[0]은 두고 Conv+FC[1]만 가져와서 가중치 로드한다는 말.
        state = core_model(model, args.normalize).state_dict()
        torch.save(state, os.path.join(save_dir, "last.pt"))

        if (epoch + 1) % args.save_every == 0: # save_every = ? 에폭마다 가중치 저장
            torch.save(state, os.path.join(save_dir, f"E_{epoch + 1}.pt"))

if __name__ == "__main__":
    main()
