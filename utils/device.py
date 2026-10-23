# 사용할 연산 장치를 자동으로 고른다.
import torch


def device_setting():
    # 우선순위: NVIDIA GPU(cuda, Jetson 포함) -> 맥 GPU(mps) -> CPU
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    return device
