# 사용할 연산 장치를 자동으로 고른다.
import torch

# Cuda 우선
def device_setting():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    return device
