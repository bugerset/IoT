"""INT8 캘리브레이션 사진을 녹화 영상에서 고르게 뽑는다 (조각 5). 카메라를 다시 쓰지 않고 실제 시연 장면과 같은 분포를 쓴다.

  python3 scripts/calib_from_clips.py "clips/takes/*.mp4" calib_frames --count 300
  scripts/build_engines.sh          # calib_frames/ 가 차 있으면 촬영을 건너뛰고 이 사진으로 캘리브레이션

12/11 실측: 긴 녹화 6개(11,000프레임)에서 300장
"""
from __future__ import annotations

import argparse
import glob
import os


def main() -> None:
    import cv2

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("videos", help='영상 glob, 예: "clips/takes/*.mp4"')
    p.add_argument("out", nargs="?", default="calib_frames")
    p.add_argument("--count", type=int, default=300)
    a = p.parse_args()
    caps = [cv2.VideoCapture(v) for v in sorted(glob.glob(a.videos))]
    if not caps:
        raise SystemExit(f"영상 없음: {a.videos}")
    os.makedirs(a.out, exist_ok=True)
    total = sum(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    step, idx, base, k = total / a.count, 0.0, 0, 0
    for c in caps:
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        while idx < base + n and k < a.count:
            c.set(cv2.CAP_PROP_POS_FRAMES, int(idx - base))
            ok, f = c.read()
            if ok:
                cv2.imwrite(os.path.join(a.out, f"{k:03d}.jpg"), f)
                k += 1
            idx += step
        base += n
        c.release()
    print(f"저장 {k}장 ← 영상 {len(caps)}개, {total}프레임")


if __name__ == "__main__":
    main()
