# INT8 양자화 실행 파일.  python -m deploy.quantize --onnx model.onnx [옵션]
#
# 양자화란: 모델의 숫자를 32비트 실수(fp32)에서 8비트 정수(int8)로 바꿔서
#           모델을 작게(약 1/4) 하고 빠르게 만드는 것. 정확도는 조금 떨어질 수 있다.
#
# 방식: PTQ (Post-Training Quantization, 학습 없이 변환만)
#   1) 대표 이미지(calibration 셋)를 모델에 흘려서 각 레이어 출력값의 범위를 잰다
#   2) 그 범위에 맞춰 fp32 -> int8 변환 비율(scale)을 정한다
#
# 핵심 포인트: calibration 셋에 "변형(노이즈/블러/밝기) 이미지"를 섞는다.
#   clean 이미지로만 범위를 재면 변형된 입력에서 값이 범위를 벗어나 정확도가 무너질 수 있다.
#
# 출력 형식은 QDQ(QuantizeLinear / DequantizeLinear 노드 삽입) 가 기본이고, TensorRT 가 읽는 형식이다.
#
# 예
#   python -m deploy.quantize --onnx model.onnx --out model_int8.onnx
#   python -m deploy.quantize --onnx model.onnx --calib-corrupt-ratio 0     # clean 으로만 calibration (비교용)
import argparse
import os
import tempfile

import onnx
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from data import cifar100
from data.corruptions import random_corrupt
from utils.eval import evaluate, evaluate_synthetic, summarize
from utils.ort_model import OrtModel
from utils.seed import set_seed


# calibration 이미지를 배치 단위로 하나씩 꺼내 주는 도우미.
# ONNX Runtime 양자화 도구가 "다음 배치 줘" 하고 부르는 규칙(get_next)을 따른다.
class CalibReader(CalibrationDataReader):
    def __init__(self, input_name, images, batch_size):
        self.input_name = input_name

        batches = []
        for start in range(0, len(images), batch_size):
            batches.append(images[start:start + batch_size].numpy())

        self.batches = iter(batches)

    def get_next(self):
        batch = next(self.batches, None)

        # None 을 돌려주면 "더 이상 데이터 없음"
        if batch is None:
            return None

        return {self.input_name: batch}


# calibration 이미지 만들기.
# train 셋에서 뽑는다: test 셋을 쓰면 평가 점수가 낙관적으로 나오기 때문이다.
# corrupt_ratio 만큼은 노이즈/블러/밝기 변형을 입혀서 섞는다.
def build_calibration(data_root, n, corrupt_ratio):
    train_ds = datasets.CIFAR100(root = data_root, train = True, download = True, transform = transforms.ToTensor())

    indices = torch.randperm(len(train_ds))[:n].tolist()

    image_list = []
    for i in indices:
        image_list.append(train_ds[i][0])
    images = torch.stack(image_list)

    # 뒤쪽 n * corrupt_ratio 장에 변형을 입힌다 (p = 1.0 이면 전부 변형)
    n_corrupt = int(round(n * corrupt_ratio))
    if n_corrupt > 0:
        images[n - n_corrupt:] = random_corrupt(images[n - n_corrupt:], 1.0)

    return images


# 모델 하나(fp32 또는 int8)의 파일 크기 / clean 정확도 / 자체 변형(synthetic) 정확도를 한 줄로 출력한다.
# 출력의 corrupted 는 우리가 직접 만든 변형(noise / blur / brightness 등) 전체 평균이며 CIFAR-100-C 점수가 아니다.
# (--noise-aug 로 학습했다면 학습 때 쓴 변형과 같은 함수라서 낙관적인 값이다.
#  또 int8 은 calibration 에도 같은 변형 함수를 썼다 (--calib-corrupt-ratio, 기본 0.5).
#  그래서 fp32 와 비교하면 int8 쪽에 약간 유리하다. 공정하게 보려면 --calib-corrupt-ratio 0 으로도 돌려 본다)
def report(name, path, test_ds, eval_n, batch_size):
    model = OrtModel(path)
    subset = Subset(test_ds, range(eval_n))

    clean = evaluate(model, DataLoader(subset, batch_size = batch_size), "cpu")
    results = evaluate_synthetic(model, subset, "cpu", batch_size, verbose = False)
    summary = summarize(results)

    size = os.path.getsize(path) / 1e6
    print("{:<8} | {:>7.2f}MB | clean {:.4f} | corrupted {:.4f} | noise {:.4f} | blur {:.4f} | brightness {:.4f}".format(
        name, size, clean, summary["all_mean"], summary["noise"], summary["blur"], summary["brightness"]))


def main():
    parser = argparse.ArgumentParser()

    ### < 입출력 > ###
    parser.add_argument("--seed", type = int, default = 845)
    parser.add_argument("--onnx", type = str, required = True, help = "export_onnx.py 로 만든 fp32 ONNX 파일")
    parser.add_argument("--out", type = str, default = "model_int8.onnx")
    parser.add_argument("--data-root", type = str, default = "./datasets")

    ### < calibration > ###
    parser.add_argument("--calib-n", type = int, default = 512, help = "calibration 이미지 수")
    parser.add_argument("--calib-corrupt-ratio", type = float, default = 0.5, help = "그중 변형 이미지 비율 (0 이면 clean 만)")
    parser.add_argument("--calib-batch-size", type = int, default = 64)
    # 참고: ONNX Runtime 의 entropy 방식은 이 사용 경로에서 bin 개수를 바꿀 수 없어
    #       minmax 와 똑같은 결과가 나오므로 옵션에서 뺐다.
    parser.add_argument("--calib-method", type = str, default = "minmax", choices = ["minmax", "percentile"],
        help = "minmax: 관측된 최소/최대 사용, percentile: 극단값을 잘라낸 범위 사용")

    ### < 양자화 설정 > ###
    parser.add_argument("--format", type = str, default = "qdq", choices = ["qdq", "qoperator"],
        help = "qdq: 레이어 앞뒤에 Quantize/Dequantize 노드를 끼워 넣는 방식 (TensorRT 가 읽음), "
            "qoperator: Conv 를 QLinearConv 같은 int8 전용 연산자로 바꾸는 방식 (ONNX Runtime CPU 용)")
    parser.add_argument("--per-channel", action = "store_true", default = True,
        help = "가중치를 출력 채널마다 따로 scale 로 양자화 (정확도에 유리, 기본). 활성값은 레이어 단위 scale 하나")
    parser.add_argument("--no-per-channel", action = "store_false", dest = "per_channel")

    ### < fp32 와 int8 비교 (0 이면 건너뜀) > ###
    parser.add_argument("--eval-n", type = int, default = 1000, help = "비교에 쓸 test 이미지 수")
    parser.add_argument("--eval-batch-size", type = int, default = 250)

    args = parser.parse_args()
    set_seed(args.seed, True)

    ### < 배치 크기가 고정된 ONNX 인지 확인 > ###
    # --no-dynamic-batch 로 변환한 모델은 그 배치 크기로만 실행할 수 있다.
    # 이 경우 calibration / 평가 배치를 그 크기에 맞추고, 장수는 그 배수로 내린다.
    onnx_model = onnx.load(args.onnx)
    input_name = onnx_model.graph.input[0].name
    fixed_batch = onnx_model.graph.input[0].type.tensor_type.shape.dim[0].dim_value

    if fixed_batch > 0:
        print(f"Fixed batch ONNX (batch = {fixed_batch}): calibration / eval 배치 크기를 {fixed_batch} 로 맞춘다")

        args.calib_batch_size = fixed_batch
        args.eval_batch_size = fixed_batch
        args.calib_n = max(fixed_batch, args.calib_n // fixed_batch * fixed_batch)

        if args.eval_n > 0:
            args.eval_n = max(fixed_batch, args.eval_n // fixed_batch * fixed_batch)

    ### < calibration 이미지 준비 > ###
    images = build_calibration(args.data_root, args.calib_n, args.calib_corrupt_ratio)
    print(f"Calibration => {len(images)} images ({args.calib_corrupt_ratio * 100:.0f}% corrupted), method {args.calib_method}")

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}
    is_qdq = args.format == "qdq"

    # TensorRT 는 양자화 값이 0 을 기준으로 대칭(zero-point = 0)인 것만 받는다.
    # ONNX Runtime 기본값은 활성값이 비대칭이라, QDQ 일 때는 대칭으로 지정한다.
    if is_qdq:
        extra_options = {"ActivationSymmetric": True, "WeightSymmetric": True}

        # 대칭(zero-point = 0) 활성값은 부호 있는 int8 이어야 한다.
        # uint8 로 대칭을 만들면 zero-point 가 128 이 되어 TensorRT 가 받아들이지 못한다.
        activation_type = QuantType.QInt8
    else:
        extra_options = {}

        # qoperator 는 비대칭 uint8 활성값이 ONNX Runtime CPU 의 일반적인 조합이라 QUInt8 을 쓴다
        activation_type = QuantType.QUInt8

    ### < 양자화 > ###
    # 전처리(shape inference)한 임시 파일은 임시 폴더에 만들어서, 끝나면 자동으로 지워지고
    # 사용자의 파일은 절대 건드리지 않는다.
    with tempfile.TemporaryDirectory() as tmp_dir:
        source = args.onnx
        pre_path = os.path.join(tmp_dir, "pre.onnx")

        # 전처리는 양자화가 모든 텐서의 모양을 알 수 있게 도와준다. 실패해도 원본으로 계속 진행한다.
        try:
            quant_pre_process(args.onnx, pre_path)
            source = pre_path
        except Exception as e:
            print(f"Pre-process skipped ({e})")

        quantize_static(source, args.out,
            calibration_data_reader = CalibReader(input_name, images, args.calib_batch_size),
            quant_format = QuantFormat.QDQ if is_qdq else QuantFormat.QOperator,
            per_channel = args.per_channel,
            weight_type = QuantType.QInt8,
            activation_type = activation_type,
            calibrate_method = methods[args.calib_method],
            extra_options = extra_options)

    print(f"Saved => {args.out}")

    ### < fp32 vs int8 비교 > ###
    if args.eval_n > 0:
        _, test_ds = cifar100.get_cifar100(root = args.data_root)

        report("fp32", args.onnx, test_ds, args.eval_n, args.eval_batch_size)
        report("int8", args.out, test_ds, args.eval_n, args.eval_batch_size)


if __name__ == "__main__":
    main()
