# train/main.py(학습) 에서 쓰는 명령줄 옵션 모음.
# 모든 옵션에 기본값이 있어서 `python -m train.main` 만 쳐도 ResNet-18 기본 학습이 돈다.
import argparse


def parse_args():
    parser = argparse.ArgumentParser()

    ### < 기본 설정 > ###
    parser.add_argument("--seed", type = int, default = 845, help = "랜덤 시드 (같은 값이면 같은 결과)")
    parser.add_argument("--save-dir", type = str, default = "./checkpoints", help = "체크포인트를 저장할 폴더")
    parser.add_argument("--name", type = str, default = "", help = "저장 하위 폴더 이름 (비우면 모델 이름 사용)")
    parser.add_argument("--save-every", type = int, default = 10, help = "몇 epoch마다 E_{n}.pt 를 따로 저장할지")

    ### < 데이터 > ###
    parser.add_argument("--data-root", type = str, default = "./datasets", help = "CIFAR-100 폴더 (없으면 다운로드)")
    parser.add_argument("--num-workers", type = int, default = 4, help = "데이터를 읽는 DataLoader 워커 수")

    ### < 모델 > ###
    parser.add_argument("--model", type = str, default = "resnet18",
        help = "내장 이름(resnet18, mobilenetv2, wrn28_10) 또는 파일경로.py:함수이름")
    parser.add_argument("--normalize", action = "store_true", default = False,
        help = "팀원 모델이 mean/std 정규화된 입력을 기대하고 모델 안에 정규화가 없을 때만 켠다 "
            "(CIFAR-100 mean/std 를 모델 앞에 붙임). 내장 모델은 이미 정규화가 들어 있어서 켜면 두 번 정규화된다")

    ### < 학습 설정 > ###
    parser.add_argument("--epoch", type = int, default = 100, help = "총 학습 epoch 수")
    parser.add_argument("--batch-size", type = int, default = 128, help = "배치 크기")
    parser.add_argument("--lr", type = float, default = 0.1, help = "초기 learning rate")
    parser.add_argument("--momentum", type = float, default = 0.9, help = "SGD momentum")
    parser.add_argument("--weight-decay", type = float, default = 5e-4, help = "weight decay (L2 정규화 세기)")
    parser.add_argument("--label-smoothing", type = float, default = 0.0, help = "label smoothing 계수 (0 이면 사용 안 함)")

    ### < 강건성 augmentation > ###
    parser.add_argument("--augmix", action = "store_true", default = False, help = "AugMix + JSD 일관성 손실 사용")
    parser.add_argument("--no-augmix", action = "store_false", dest = "augmix", help = "AugMix 끄기 (기본값)")
    parser.add_argument("--augmix-lambda", type = float, default = 12.0, help = "JSD 손실 가중치")
    parser.add_argument("--augmix-all", action = "store_true", default = False,
        help = "AugMix 연산에 대비 / 밝기 / 색 / 선명도 4종을 더함 (기본은 이 4종을 뺀 9종)")
    parser.add_argument("--no-augmix-all", action = "store_false", dest = "augmix_all", help = "4종 빼기 (기본값)")
    parser.add_argument("--augmix-severity", type = float, default = 3.0,
        help = "AugMix 연산 강도 상한 (작으면 약하게, 크면 세게)")
    parser.add_argument("--noise-aug", type = float, default = 0.0,
        help = "각 이미지에 노이즈/블러/밝기 변형을 적용할 확률 (0 이면 사용 안 함)")

    ### < 지식 증류(KD) > ###
    parser.add_argument("--teacher", type = str, default = "none", help = "none, 내장 이름, 또는 파일경로.py:함수이름")
    parser.add_argument("--teacher-ckpt", type = str, default = "", help = "teacher 가중치 파일")
    parser.add_argument("--teacher-normalize", action = "store_true", default = False,
        help = "teacher 앞에도 CIFAR-100 mean/std 를 붙임 (--normalize 의 teacher 버전)")
    parser.add_argument("--kd-alpha", type = float, default = 0.9, help = "손실에서 teacher 를 따라가는 비중")
    parser.add_argument("--kd-temp", type = float, default = 4.0, help = "soft label 온도 (클수록 부드러워짐)")

    return parser.parse_args()
