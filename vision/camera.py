"""camera.py: 조각 4: CSI·USB 카메라와 영상 파일을 같은 함수 하나로 연다.

강의 camera_stream.py 의 cv2.VideoCapture(0)를 CSI(GStreamer)·USB·파일 세 경로로 넓혔다.
CSI는 nvarguscamerasrc → nvvidconv → BGR → appsink(drop=1 max-buffers=1)로, 처리가 늦어도
오래된 프레임이 쌓이지 않고 항상 최신 프레임을 받는다.

  python -m vision.camera --source csi --seconds 5              # 실제 FPS 측정
  python -m vision.camera --source csi --save-dir calib --count 300 --interval 0.3
                                                                # INT8 캘리브레이션용 프레임 저장 (조각 5)
  python -m vision.camera --info                                # cv2 위치와 GStreamer 지원 여부

source: "csi" | "csi:1"(센서 번호) | "usb" | "usb:1"(/dev/video1) | 정수 | 영상 파일 경로
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

WIDTH, HEIGHT, FPS = 1280, 720, 30


class CameraError(RuntimeError):
    pass


def csi_pipeline(sensor_id: int = 0, width: int = WIDTH, height: int = HEIGHT, fps: int = FPS,
                 flip: int = 0) -> str:
    """Jetson CSI 카메라용 GStreamer 문자열. flip은 nvvidconv flip-method (0=그대로, 2=180°)."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, framerate={fps}/1, format=NV12 ! "
        f"nvvidconv flip-method={flip} ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


def parse_source(source) -> tuple[str, object]:
    """source → (종류, 값). 종류: csi | usb | file"""
    if isinstance(source, int):
        return "usb", source
    s = str(source)
    if s == "csi" or s.startswith("csi:"):
        return "csi", int(s.split(":", 1)[1]) if ":" in s else 0
    if s == "usb" or s.startswith("usb:"):
        return "usb", int(s.split(":", 1)[1]) if ":" in s else 0
    if s.isdigit():
        return "usb", int(s)
    return "file", s


def gstreamer_supported(cv2=None) -> bool:
    cv2 = cv2 or _cv2()
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("GStreamer:"):
            return "YES" in line
    return False


def open_camera(source="csi", width: int = WIDTH, height: int = HEIGHT, fps: int = FPS, flip: int = 0):
    """열린 cv2.VideoCapture를 돌려준다. 열 수 없으면 멈추지 않고 CameraError."""
    cv2 = _cv2()
    kind, value = parse_source(source)
    if kind == "csi":
        if not gstreamer_supported(cv2):
            raise CameraError(
                f"이 OpenCV({cv2.__file__})는 GStreamer 없이 빌드됨. pip의 opencv-python이 시스템 OpenCV를 "
                "가리고 있을 수 있음 → docs/camera-setup.md 「OpenCV 충돌」")
        cap = cv2.VideoCapture(csi_pipeline(int(value), width, height, fps, flip), cv2.CAP_GSTREAMER)
    elif kind == "usb":
        if (width, height) == (WIDTH, HEIGHT):
            # USB 웹캠(C270)은 720p 비압축이 3.6 fps, 640x480은 15 fps. pose 입력이 640이라 화질 손해 없음
            width, height = 640, 480
        cap = cv2.VideoCapture(int(value), cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        if not Path(str(value)).exists():
            raise CameraError(f"영상 파일 없음: {value}")
        cap = cv2.VideoCapture(str(value))
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"카메라를 열 수 없음: {source} (scripts/check_camera.sh 로 확인)")
    return cap


def read_frame(cap):
    """프레임 하나. 실패(파일 끝, 카메라 끊김)면 None."""
    ok, frame = cap.read()
    return frame if ok else None


def measure_fps(source, seconds: float = 5.0, **kw) -> dict:
    cap = open_camera(source, **kw)
    try:
        first = read_frame(cap)                      # 첫 프레임은 센서 시작 시간이 들어가므로 빼고 잰다
        if first is None:
            raise CameraError("첫 프레임을 받지 못함")
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            if read_frame(cap) is None:
                break
            n += 1
        dt = time.perf_counter() - t0
        h, w = first.shape[:2]
        return {"source": str(source), "width": w, "height": h, "frames": n, "seconds": round(dt, 2),
                "fps": round(n / dt, 1) if dt > 0 else 0.0}
    finally:
        cap.release()


def save_frames(source, out_dir: str, count: int, interval: float, **kw) -> int:
    """INT8 캘리브레이션용으로 interval초마다 프레임을 저장. 원본 사진은 저장소에 올리지 않는다(.gitignore)."""
    cv2 = _cv2()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = open_camera(source, **kw)
    saved, last = 0, 0.0
    try:
        while saved < count:
            frame = read_frame(cap)
            if frame is None:
                break
            now = time.monotonic()
            if now - last >= interval:
                cv2.imwrite(str(out / f"frame_{saved:04d}.jpg"), frame)
                saved, last = saved + 1, now
    finally:
        cap.release()
    return saved


def _cv2():
    try:
        import cv2
    except ImportError as e:  # Jetson 시스템 OpenCV는 venv에 --system-site-packages 가 있어야 보임
        raise CameraError("cv2를 불러올 수 없음 → docs/camera-setup.md") from e
    return cv2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", default="csi")
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--fps", type=int, default=FPS)
    p.add_argument("--flip", type=int, default=0)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--save-dir")
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--interval", type=float, default=0.3)
    p.add_argument("--info", action="store_true")
    a = p.parse_args()
    kw = {"width": a.width, "height": a.height, "fps": a.fps, "flip": a.flip}
    try:
        if a.info:
            cv2 = _cv2()
            print(f"cv2 {cv2.__version__}: {cv2.__file__}")
            print("GStreamer:", "YES" if gstreamer_supported(cv2) else "NO")
            return
        if a.save_dir:
            n = save_frames(a.source, a.save_dir, a.count, a.interval, **kw)
            print(f"{n}장 저장: {a.save_dir}")
            return
        print(measure_fps(a.source, a.seconds, **kw))
    except CameraError as e:
        raise SystemExit(f"오류: {e}") from None


if __name__ == "__main__":
    main()
