"""pose.py: 조각 5·6: yolo11n-pose 추론. 모델 파일 확장자로 실행 방식을 고른다.

  .engine : TensorRT (Jetson 시연·측정용). torch 없이 cuda-python 으로 GPU 메모리를 다룬다
  .onnx   : onnxruntime (TensorRT 엔진과 같은 출력. PC에서 후처리를 검증하는 용도)
  .pt     : ultralytics (기준값. Jetson의 CPU용 torch에서는 느림)

.engine·.onnx 는 같은 전처리(letterbox 640)·후처리(decode + NMS)를 쓴다. 출력 (1, 56, N)의 한 열은
[cx, cy, w, h, 사람 점수, 관절 17개 × (x, y, 신뢰도)] 이고, 좌표는 입력 640 기준 픽셀이다.

강의 YOLO 실습 문서 §13 주의대로, trtexec로 엔진을 만드는 것만으로는 추론 코드가 생기지 않으므로
입력 복사 → execute_async_v3 → 출력 복사 → 후처리를 TrtPose 에 직접 둔다 (강의 eval_engine.py 의 TRTModel 방식).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KPT_NAMES = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
             "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
SKELETON = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16))
IMGSZ = 640


@dataclass
class Person:
    box: np.ndarray        # (4,) x1 y1 x2 y2, 원본 프레임 픽셀
    conf: float
    kpts: np.ndarray       # (17, 3) x, y, 신뢰도


def letterbox(frame: np.ndarray, size: int = IMGSZ):
    """ultralytics LetterBox(auto=False)와 같은 방식: 비율 유지 축소 + 114 회색 여백.
    반환: (1,3,size,size) float32 RGB 0~1, 배율 r, (left, top) 여백"""
    import cv2
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    left, top = round(dw - 0.1), round(dh - 0.1)
    right, bottom = round(dw + 0.1), round(dh + 0.1)
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ious = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ious <= iou]
    return keep


def decode(out: np.ndarray, r: float, pad: tuple[int, int], shape: tuple[int, int],
           conf: float = 0.25, iou: float = 0.7, max_det: int = 20) -> list[Person]:
    """모델 출력 (1,56,N) → 원본 좌표의 Person 목록 (점수 높은 순)."""
    p = out.reshape(out.shape[-2], out.shape[-1])
    if p.shape[0] != 56:                      # (N,56)로 내보낸 모델도 받는다
        p = p.T
    p = p[:, p[4] >= conf].T.astype(np.float32)
    if not len(p):
        return []
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, p[:, 4], iou)[:max_det]
    left, top = pad
    H, W = shape
    res = []
    for i in keep:
        b = boxes[i].copy()
        b[[0, 2]] = np.clip((b[[0, 2]] - left) / r, 0, W)
        b[[1, 3]] = np.clip((b[[1, 3]] - top) / r, 0, H)
        k = p[i, 5:].reshape(17, 3).copy()
        k[:, 0] = np.clip((k[:, 0] - left) / r, 0, W)      # 화면 밖 관절은 가장자리로 (ultralytics와 같음)
        k[:, 1] = np.clip((k[:, 1] - top) / r, 0, H)
        res.append(Person(b, float(p[i, 4]), k))
    return res


class _Timed:
    """마지막 호출의 구간별 시간(ms): pre(전처리) · infer(모델) · post(후처리). 조각 5·14 측정용."""
    conf = 0.25
    iou = 0.7

    def __init__(self):
        self.timing = {"pre": 0.0, "infer": 0.0, "post": 0.0}

    def infer(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, frame: np.ndarray) -> list[Person]:
        t0 = time.perf_counter()
        x, r, pad = letterbox(frame, self.size)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        res = decode(out, r, pad, frame.shape[:2], self.conf, self.iou)
        t3 = time.perf_counter()
        self.timing = {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}
        return res


class OnnxPose(_Timed):
    def __init__(self, path: str, conf: float = 0.25, iou: float = 0.7):
        super().__init__()
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=ort.get_available_providers())
        i = self.sess.get_inputs()[0]
        self.name, self.size = i.name, int(i.shape[2]) if isinstance(i.shape[2], int) else IMGSZ
        self.conf, self.iou = conf, iou

    def infer(self, x):
        return self.sess.run(None, {self.name: x})[0]


class DeviceMemory:
    """GPU 메모리·stream. cuda-python(cudart)을 쓰고, 없으면 CUDA torch를 쓴다.
    Jetson의 pip torch는 CPU용인 경우가 많아(강의 YOLO 실습 §11) torch에 기대지 않는다."""

    def __init__(self):
        self.torch = None
        try:
            try:
                from cuda.bindings import runtime as cudart  # cuda-python 12.8+ / 13
            except ImportError:
                from cuda import cudart  # cuda-python 12.x 이전 경로
            self.rt = cudart
            self.stream = self._ok(cudart.cudaStreamCreate())
        except ImportError:
            try:
                import torch
            except ImportError:
                torch = None
            if torch is None or not torch.cuda.is_available():
                raise RuntimeError("GPU 메모리를 다룰 방법이 없음: pip install cuda-python (CUDA 12.6이면 "
                                   "'cuda-python>=12.6,<12.7') → docs/camera-setup.md") from None
            self.torch = torch
            self.tstream = torch.cuda.Stream()
            self.stream = self.tstream.cuda_stream

    def _ok(self, res):
        err, *rest = res if isinstance(res, tuple) else (res,)
        if int(err) != 0:
            raise RuntimeError(f"CUDA 오류: {err}")
        return rest[0] if len(rest) == 1 else (rest or None)

    @property
    def handle(self) -> int:
        s = self.stream
        if isinstance(s, int):
            return s
        try:
            return int(s)
        except TypeError:
            return int(s.getPtr())

    def alloc(self, nbytes: int):
        if self.torch:
            return self.torch.empty(nbytes, dtype=self.torch.uint8, device="cuda")
        return self._ok(self.rt.cudaMalloc(nbytes))

    def ptr(self, buf) -> int:
        return buf.data_ptr() if self.torch else int(buf)

    def to_device(self, buf, arr: np.ndarray) -> None:
        if self.torch:
            with self.torch.cuda.stream(self.tstream):
                buf.copy_(self.torch.from_numpy(arr.view(np.uint8).reshape(-1)), non_blocking=False)
            return
        self._ok(self.rt.cudaMemcpyAsync(int(buf), arr.ctypes.data, arr.nbytes,
                                         self.rt.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))

    def to_host(self, arr: np.ndarray, buf) -> None:
        if self.torch:
            self.tstream.synchronize()
            arr.view(np.uint8).reshape(-1)[:] = buf.cpu().numpy()
            return
        self._ok(self.rt.cudaMemcpyAsync(arr.ctypes.data, int(buf), arr.nbytes,
                                         self.rt.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))

    def sync(self) -> None:
        if self.torch:
            self.tstream.synchronize()
        else:
            self._ok(self.rt.cudaStreamSynchronize(self.stream))


class TrtPose(_Timed):
    """TensorRT 10 엔진 실행 (입출력 버퍼는 처음 한 번만 잡는다)."""

    def __init__(self, path: str, conf: float = 0.25, iou: float = 0.7):
        super().__init__()
        import tensorrt as trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
            Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽을 수 없음: {path} (다른 TensorRT 버전에서 만든 엔진은 다시 빌드)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        is_in = [self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT for n in names]
        self.inp = names[is_in.index(True)]
        self.out = names[is_in.index(False)]
        shape = tuple(self.engine.get_tensor_shape(self.inp))
        if -1 in shape:                                   # 동적 입력으로 내보낸 경우 1×3×640×640로 고정
            shape = (1, 3, IMGSZ, IMGSZ)
            self.ctx.set_input_shape(self.inp, shape)
        self.size = shape[2]
        self.in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.inp))
        self.h_out = np.empty(tuple(self.ctx.get_tensor_shape(self.out)),
                              dtype=trt.nptype(self.engine.get_tensor_dtype(self.out)))
        self.mem = DeviceMemory()
        self.d_in = self.mem.alloc(int(np.prod(shape)) * np.dtype(self.in_dtype).itemsize)
        self.d_out = self.mem.alloc(self.h_out.nbytes)
        self.ctx.set_tensor_address(self.inp, self.mem.ptr(self.d_in))
        self.ctx.set_tensor_address(self.out, self.mem.ptr(self.d_out))
        self.conf, self.iou = conf, iou

    def infer(self, x):
        x = np.ascontiguousarray(x, dtype=self.in_dtype)
        self.mem.to_device(self.d_in, x)
        if not self.ctx.execute_async_v3(self.mem.handle):
            raise RuntimeError("TensorRT 실행 실패")
        self.mem.to_host(self.h_out, self.d_out)
        self.mem.sync()
        return self.h_out.astype(np.float32, copy=False)


class UltralyticsPose(_Timed):
    """.pt 기준값. 전처리·후처리는 ultralytics 내부라 timing 은 전체를 infer 에 넣는다."""

    def __init__(self, path: str, conf: float = 0.25, iou: float = 0.7):
        super().__init__()
        from ultralytics import YOLO
        self.model, self.size, self.conf, self.iou = YOLO(path), IMGSZ, conf, iou

    def __call__(self, frame):
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.size, conf=self.conf, iou=self.iou, verbose=False)[0]
        self.timing = {"pre": 0.0, "infer": (time.perf_counter() - t0) * 1e3, "post": 0.0}
        if r.keypoints is None or not len(r.boxes):
            return []
        b, c, k = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()
        return [Person(b[i], float(c[i]), k[i]) for i in range(len(b))]


def load_pose(path: str, conf: float = 0.25, iou: float = 0.7) -> _Timed:
    ext = Path(path).suffix.lower()
    if ext == ".engine":
        return TrtPose(path, conf, iou)
    if ext == ".onnx":
        return OnnxPose(path, conf, iou)
    if ext == ".pt":
        return UltralyticsPose(path, conf, iou)
    raise ValueError(f"모르는 모델 형식: {path} (.engine, .onnx, .pt)")
