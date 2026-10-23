# CIFAR-100 학습 / 테스트 데이터셋 만들기.
from torchvision import datasets, transforms

from data.augmix import AugMixDataset


# 이미지는 항상 [0, 1] 범위 그대로 내보낸다. (mean/std 정규화는 모델 안의 Normalize 가 한다)
# 그래야 학습 / 평가 / ONNX 배포가 모두 같은 입력 형식을 쓴다.
def get_cifar100(root, augmix = False):
    # 기본 augmentation: 4픽셀 여백을 두고 32x32 로 랜덤 크롭 + 좌우 반전
    basic_transforms = [transforms.RandomCrop(32, padding = 4), transforms.RandomHorizontalFlip()]

    if augmix:
        # AugMix 는 PIL 이미지를 받아야 해서, 여기서는 텐서로 바꾸지 않고 래퍼에 넘긴다
        base_ds = datasets.CIFAR100(root = root, train = True, download = True,
            transform = transforms.Compose(basic_transforms))
        train_ds = AugMixDataset(base_ds)
    else:
        train_ds = datasets.CIFAR100(root = root, train = True, download = True,
            transform = transforms.Compose(basic_transforms + [transforms.ToTensor()]))

    # 테스트 셋은 augmentation 없이 텐서로만 바꾼다
    test_ds = datasets.CIFAR100(root = root, train = False, download = True,
        transform = transforms.ToTensor())

    return train_ds, test_ds
