"""긴 녹화 하나를 동작별 영상으로 자른다 (조각 6 검증 영상). 표시 없이 찍은 긴 녹화를 눈으로 보고 구간을 정할 때 쓴다.

  python3 scripts/cut_clips.py clips/takes/take_02.mp4 fall_02:0:10.5 lie_02:13:25.5 sit_02:28.5:39.5 stand_02:40:52.5

- 구간은 이름:시작초:끝초. 동작 직전에 서 있는 2~3초부터, 끝 자세로 버틴 부분까지 자르고 일어나는 장면은 뺀다
  (vision/detector.py의 fell은 누운 시점 직전 FALL_LOOKBACK_S 안의 낙차를 보고, 채점은 마지막 자세를 본다)
- 원본과 같은 FPS로 저장해 재생 시간이 원본과 같다. 기록은 같은 폴더의 log.csv에 붙인다
- 12/11 실측 영상의 자른 구간은 dataset/falls/clips_log.csv
"""
from __future__ import annotations

import argparse
import os
import time


def main() -> None:
    import cv2

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", help="긴 녹화 영상")
    p.add_argument("cuts", nargs="+", help="이름:시작초:끝초")
    p.add_argument("--out", default="clips")
    a = p.parse_args()
    cap = cv2.VideoCapture(a.src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"영상을 읽지 못함: {a.src}")
    h, w = frames[0].shape[:2]
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(a.out, "log.csv"), "a") as log:
        for cut in a.cuts:
            name, s, e = cut.split(":")
            s0, s1 = int(float(s) * fps), min(int(float(e) * fps), len(frames))
            wr = cv2.VideoWriter(os.path.join(a.out, name + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in frames[s0:s1]:
                wr.write(f)
            wr.release()
            log.write(f"{stamp},{name},{s1 - s0},{(s1 - s0) / fps:.2f},{fps:.2f},"
                      f"from {os.path.basename(a.src)} {float(s)}-{float(e)}s (manual cut)\n")
            print(name, s1 - s0, "frames", round((s1 - s0) / fps, 1), "s")


if __name__ == "__main__":
    main()
