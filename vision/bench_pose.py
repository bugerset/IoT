"""bench_pose.py: 조각 5: 정밀도별(FP32/FP16/INT8) 지연·메모리·낙상 검출 정확도를 같은 방법으로 잰다.

  sudo nvpmodel -m 0 && sudo jetson_clocks          # 측정 전에 전력 모드·클럭 고정 (강의 Jetson 측정 실습)
  python -m vision.bench_pose yolo11n-pose_fp32.engine yolo11n-pose_fp16.engine yolo11n-pose_int8.engine \
      --frames clips/stand_01.mp4 --clips "clips/*.mp4" --out results_pose.json

- 지연: --frames(영상·사진 폴더)에서 최대 50프레임을 메모리에 올려 돌려 쓰며 warm-up 20회 + 200회.
  구간별(전처리 / 모델 / 후처리) 평균과 p95(ms). 모델 구간은 GPU 동기화까지 포함한 벽시계 시간
- 메모리: Jetson은 CPU·GPU가 메모리를 같이 쓰므로 모델을 올리기 전후 MemAvailable 차이(MB)
- 정확도: --clips 영상마다 프레임 시각을 영상 FPS로 매겨 조각 6 규칙(run_frames)을 돌리고,
  파일 이름 앞부분(fall_/lie_/sit_/stand_)을 정답으로 동작별 맞힌 수를 센다. 영상은 저장소에 올리지 않는다
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import statistics
from pathlib import Path

from vision.detector import evaluate, print_eval, run_frames
from vision.pose import load_pose


def mem_available_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def load_frames(src: str, limit: int = 50) -> list:
    import cv2
    if os.path.isdir(src):
        imgs = [cv2.imread(q) for q in sorted(glob.glob(os.path.join(src, "*.jpg")))[:limit]]
        return [i for i in imgs if i is not None]
    cap, frames = cv2.VideoCapture(src), []
    while len(frames) < limit:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def video_frames(path: str):
    """영상 → (t, frame) 차례로. t는 프레임 번호 / 영상 FPS."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield i / fps, f
        i += 1
    cap.release()


def stats(xs: list[float]) -> dict:
    s = sorted(xs)
    return {"mean": round(statistics.fmean(s), 2), "p95": round(s[int(0.95 * (len(s) - 1))], 2)}


def bench(model: str, frames: list, n: int = 200, warmup: int = 20, clips: list[str] | None = None) -> dict:
    gc.collect()
    before = mem_available_mb()
    pose = load_pose(model)
    for i in range(warmup):
        pose(frames[i % len(frames)])
    after = mem_available_mb()
    t = {"pre": [], "infer": [], "post": []}
    for i in range(n):
        pose(frames[i % len(frames)])
        for k in t:
            t[k].append(pose.timing[k])
    total = [a + b + c for a, b, c in zip(t["pre"], t["infer"], t["post"])]
    row = {"model": Path(model).name, "size_MB": round(os.path.getsize(model) / 1e6, 1),
           **{f"{k}_ms": stats(v) for k, v in t.items()}, "total_ms": stats(total),
           "fps": round(1000 / statistics.fmean(total), 1),
           "mem_MB": round(before - after) if before is not None and after is not None else None}
    if clips:
        results = {c: run_frames([(ts, pose(f)) for ts, f in video_frames(c)]) for c in clips}
        row["accuracy"] = evaluate(results)
        row["clips"] = {Path(c).name: r for c, r in results.items()}
    del pose
    gc.collect()
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="+", help=".engine / .onnx / .pt")
    p.add_argument("--frames", required=True, help="지연 측정용 영상 파일 또는 jpg 폴더")
    p.add_argument("--clips", help='정확도용 동작 영상 glob, 예: "clips/*.mp4"')
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--out", default="results_pose.json")
    a = p.parse_args()
    frames = load_frames(a.frames)
    if not frames:
        raise SystemExit(f"프레임을 읽지 못함: {a.frames}")
    clips = sorted(glob.glob(a.clips)) if a.clips else None
    rows = [bench(m, frames, a.n, clips=clips) for m in a.models]

    print("\n| 모델 | 크기 MB | 전처리 ms | 모델 ms (평균 / p95) | 후처리 ms | 합계 ms | FPS | 메모리 MB |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['size_MB']} | {r['pre_ms']['mean']} | {r['infer_ms']['mean']} / "
              f"{r['infer_ms']['p95']} | {r['post_ms']['mean']} | {r['total_ms']['mean']} | {r['fps']} | "
              f"{r['mem_MB']} |")
    for r in rows:
        if "accuracy" in r:
            print(f"\n{r['model']}")
            print_eval(r["accuracy"])
    Path(a.out).write_text(json.dumps({"frames": a.frames, "results": rows}, indent=2, ensure_ascii=False))
    print("저장:", a.out)


if __name__ == "__main__":
    main()
