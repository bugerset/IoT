"""build_engine.py: 조각 5: yolo11n-pose.onnx → TensorRT 엔진 (FP32 / FP16 / INT8).

강의 jetson_timing_lab/part2_precision/build_engine.py 와 같은 방식: 세 정밀도를 같은 함수로 만들고
builder flag만 다르다. 차이점은 (1) 입력이 1×3×640×640 고정, (2) INT8 캘리브레이션에 numpy 파일 대신
CSI로 찍은 집 안 프레임(jpg)을 letterbox해서 넣는 것, (3) GPU 메모리를 torch 대신 vision.pose.DeviceMemory로 다루는 것.

  python -m vision.build_engine fp32 --onnx yolo11n-pose.onnx
  python -m vision.build_engine fp16 --onnx yolo11n-pose.onnx
  python -m vision.build_engine int8 --onnx yolo11n-pose.onnx --calib calib_frames/

INT8은 FP16도 허용한다 (TensorRT가 층마다 더 빠른 쪽을 고름). 캘리브레이션 결과는 .cache 로 남아
같은 명령을 다시 실행하면 프레임을 다시 읽지 않는다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

from vision.pose import IMGSZ, DeviceMemory, letterbox


def calib_images(folder: str, limit: int = 300) -> list[str]:
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    return paths[:limit]


def build(precision: str, onnx: str, out: str | None = None, calib: str | None = None,
          workspace_gb: float = 1.0) -> str:
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)

    class Calibrator(trt.IInt8EntropyCalibrator2):
        """jpg를 한 장씩 letterbox → GPU 버퍼 하나에 복사해 주소만 넘긴다."""

        def __init__(self, paths: list[str], cache: str):
            super().__init__()
            import cv2
            self.cv2, self.paths, self.cache, self.i = cv2, paths, cache, 0
            self.mem = DeviceMemory()
            self.buf = self.mem.alloc(3 * IMGSZ * IMGSZ * 4)

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            while self.i < len(self.paths):
                img = self.cv2.imread(self.paths[self.i])
                self.i += 1
                if img is None:
                    continue
                x, _, _ = letterbox(img, IMGSZ)
                self.mem.to_device(self.buf, x)
                self.mem.sync()
                return [self.mem.ptr(self.buf)]
            return None

        def read_calibration_cache(self):
            return Path(self.cache).read_bytes() if os.path.exists(self.cache) else None

        def write_calibration_cache(self, cache):
            Path(self.cache).write_bytes(cache)

    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx).read_bytes()):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    if precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)          # Orin(Ampere) 기본 TF32 → 끄고 순수 FP32 기준
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        cache = str(Path(onnx).with_suffix("")) + "_int8_calib.cache"
        paths = calib_images(calib) if calib else []
        if not paths and not os.path.exists(cache):
            raise SystemExit("INT8에는 캘리브레이션 프레임이 필요함: --calib <폴더> "
                             "(python -m vision.camera --source csi --save-dir calib_frames --count 300)")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        config.int8_calibrator = Calibrator(paths, cache)
        print(f"캘리브레이션 프레임 {len(paths)}장 (cache: {cache})")
    else:
        raise SystemExit(f"모르는 정밀도: {precision}")

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit("엔진 생성 실패 (위 로그 확인)")
    out = out or f"{Path(onnx).stem}_{precision}.engine"
    Path(out).write_bytes(engine)
    print(f"저장: {out} ({os.path.getsize(out) / 1e6:.1f} MB), TensorRT {trt.__version__}")
    show_precision_counts(trt, logger, engine)
    return out


def show_precision_counts(trt, logger, serialized) -> None:
    """flag는 허용일 뿐이므로, 실제로 고른 층별 가중치 형식을 개수로 요약한다 (보고서 표 근거)."""
    try:
        eng = trt.Runtime(logger).deserialize_cuda_engine(serialized)
        info = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        kinds: dict[str, int] = {}
        for layer in info.get("Layers", []):
            if isinstance(layer, dict) and "Weights" in layer:
                kinds[layer["Weights"]["Type"]] = kinds.get(layer["Weights"]["Type"], 0) + 1
        print("  가중치 있는 층의 실제 형식 (Float=FP32, Half=FP16, Int8=INT8):", kinds)
    except Exception as e:                                # 확인용 출력이라 실패해도 엔진 파일은 이미 저장됨
        print("  (층별 형식 출력 생략:", e, ")")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("precision", choices=["fp32", "fp16", "int8"])
    p.add_argument("--onnx", default="yolo11n-pose.onnx")
    p.add_argument("--out")
    p.add_argument("--calib", help="INT8 캘리브레이션 jpg 폴더")
    a = p.parse_args()
    build(a.precision, a.onnx, a.out, a.calib)


if __name__ == "__main__":
    main()
