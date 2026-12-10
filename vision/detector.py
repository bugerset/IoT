"""detector.py: 조각 6: pose 관절 좌표 → 자세·넘어짐·누운 시간 (규칙, 학습 없음).

조각 7(agent/scene.py)이 부르는 모양:
  CameraDetector(...).read() -> {"people", "posture", "fell", "conf", "lying_s"}  (프레임이 끊겼으면 None)
      fell : 지난 read 뒤 "급히 넘어진 뒤 누움"을 한 번이라도 봤는지 (읽을 때까지 유지)

  python -m vision.detector --model yolo11n-pose_fp16.engine --source csi            # 0.5초마다 상태 출력
  python -m vision.detector --model ... --source csi --web                           # http://<jetson>:5000 감지 화면
  python -m vision.detector --model ... --source csi --record dataset/falls/fall_01.csv   # 관절 좌표 녹화
  python -m vision.detector --replay dataset/falls/fall_01.csv                        # 모델 없이 규칙만 재실행
  python -m vision.detector --eval dataset/falls/*.csv                                # 동작별 맞힌 수 (조각 6 검증)

규칙 (문턱값은 실측 전 초기값. 조각 6 검증에서 고친다)
  자세 (프레임마다)
    lying   : 몸통 선(엉덩이 중점 → 어깨 중점)이 수직에서 LYING_TORSO_DEG 넘게 기욺,
              또는 LYING_TORSO_SOFT_DEG 넘게 기울고 사람 박스 가로/세로 ≥ LYING_BOX_RATIO
              (카메라 쪽으로 누우면 몸통 선이 짧게 보여 각도가 덜 나오므로 박스 비율로 보완),
              몸통 관절이 안 보이면 박스 비율만으로
    sitting : 몸통이 서 있고, 엉덩이·무릎 높이 차가 몸통 길이 × SIT_THIGH_RATIO 미만 (허벅지가 누움)
    standing: 그 밖. 사람 없으면 none
    → POSTURE_FRAMES 프레임 연속일 때만 자세를 바꿈 (몇 프레임짜리 튐 무시)
  fell     : lying 이 된 뒤 FALL_CONFIRM_S 동안, 직전 FALL_LOOKBACK_S 안에 엉덩이 높이가 FALL_WINDOW_S 이내에
             선 키 × FALL_DROP_RATIO 이상 떨어진 구간이 생기면 true (누움 한 번에 한 번). 몸통이 먼저 기울어
             lying 이 된 뒤에도 엉덩이가 계속 내려가므로 전환 순간만 보면 놓친다. 천천히 누우면 1초 안의 낙차가 작아 false
  lying_s  : lying 이 된 뒤 지난 초
  여러 사람: 박스가 가장 큰 사람 한 명만 본다 (시연은 한 명. 방문자 구분은 조각 7의 센서 이상 규칙이 맡음)
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from vision.pose import SKELETON, Person

# ---- 문턱값 (실측 전 초기값) ----
PERSON_CONF = 0.3           # 이보다 낮은 사람 박스는 무시. 누운 사람은 점수가 낮게 나와(합성 영상에서 0.47) 0.5는 놓침
KPT_CONF = 0.5              # 관절 신뢰도
LYING_TORSO_DEG = 60.0
LYING_TORSO_SOFT_DEG = 40.0
LYING_BOX_RATIO = 1.2
SIT_THIGH_RATIO = 0.5
POSTURE_FRAMES = 5
FALL_WINDOW_S = 1.0
FALL_DROP_RATIO = 0.35
FALL_LOOKBACK_S = 3.0
FALL_CONFIRM_S = 1.0         # 누운 뒤 이 시간 동안 낙차를 계속 잼
LOST_FRAMES = 5             # 사람이 이만큼 연속으로 안 보이면 none
STALE_S = 1.0               # 마지막 프레임이 이보다 오래되면 read() 가 None (카메라 끊김)

L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE = 5, 6, 11, 12, 13, 14


def _mid(k: np.ndarray, a: int, b: int):
    """두 관절의 중점. 하나만 보이면 그 관절, 둘 다 안 보이면 None."""
    va, vb = k[a, 2] >= KPT_CONF, k[b, 2] >= KPT_CONF
    if va and vb:
        return (k[a, :2] + k[b, :2]) / 2
    if va or vb:
        return k[a if va else b, :2].copy()
    return None


def features(p: Person) -> dict:
    """자세 판정에 쓰는 값: 몸통 각도(수직=0°), 몸통 길이, 박스 가로/세로, 엉덩이 y, 허벅지 높이 차."""
    k = p.kpts
    x1, y1, x2, y2 = p.box
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    sh, hip, knee = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP), _mid(k, L_KNEE, R_KNEE)
    torso_deg = torso_len = thigh_dy = None
    if sh is not None and hip is not None:
        dx, dy = sh - hip
        torso_len = math.hypot(dx, dy)
        torso_deg = math.degrees(math.atan2(abs(dx), abs(dy))) if torso_len > 1 else None
    if hip is not None and knee is not None:
        thigh_dy = abs(knee[1] - hip[1])
    return {"torso_deg": torso_deg, "torso_len": torso_len, "box_ratio": w / h, "box_h": h,
            "hip_y": float(hip[1]) if hip is not None else (y1 + y2) / 2, "thigh_dy": thigh_dy}


def classify(f: dict) -> str:
    deg, ratio = f["torso_deg"], f["box_ratio"]
    if deg is None:
        return "lying" if ratio >= LYING_BOX_RATIO else "standing"
    if deg >= LYING_TORSO_DEG or (deg >= LYING_TORSO_SOFT_DEG and ratio >= LYING_BOX_RATIO):
        return "lying"
    if f["thigh_dy"] is not None and f["torso_len"] and f["thigh_dy"] < f["torso_len"] * SIT_THIGH_RATIO:
        return "sitting"
    return "standing"


def main_person(persons: list[Person]) -> Person | None:
    ps = [p for p in persons if p.conf >= PERSON_CONF]
    if not ps:
        return None
    return max(ps, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))


def fast_drop(hist, t_end: float, height: float) -> float:
    """[t_end - FALL_LOOKBACK_S, t_end] 안에서 FALL_WINDOW_S 이내 엉덩이 낙차의 최댓값 / 선 키."""
    best = 0.0
    lows: deque = deque()                     # 창 안 최소 y(가장 높은 위치)의 후보, y 오름차순
    for t, y in hist:
        if t < t_end - FALL_LOOKBACK_S:
            continue
        while lows and lows[-1][1] >= y:
            lows.pop()
        lows.append((t, y))
        while lows[0][0] < t - FALL_WINDOW_S:
            lows.popleft()
        best = max(best, y - lows[0][1])      # 이미지 y는 아래로 갈수록 큼 → 떨어지면 증가
    return float(best / height) if height > 0 else 0.0


class FallDetector:
    """프레임마다 update(t, persons). 시간 t는 부르는 쪽이 넘겨서 녹화·가짜 입력으로 테스트한다."""

    def __init__(self):
        self.posture = "none"
        self.cand, self.cand_n = "none", 0
        self.lost_n = 0
        self.lying_since: float | None = None
        self.stand_h: float | None = None        # 마지막으로 서 있을 때 박스 높이 (낙차 기준)
        self.ref_h = 1.0                         # 이번 누움의 낙차 기준 키
        self.fall_done = True                    # 이번 누움에서 넘어짐을 이미 판정했는지
        self.hist: deque = deque()                # (t, hip_y)
        self.people, self.conf = 0, 0.0
        self.last: dict = {}

    def update(self, t: float, persons: list[Person]) -> dict:
        p = main_person(persons)
        self.people = sum(q.conf >= PERSON_CONF for q in persons)
        fell, drop = False, 0.0
        if p is None:
            self.lost_n += 1
            raw = "none"
            if self.lost_n >= LOST_FRAMES:
                self._set("none", t)   # 낙차 기록은 지우지 않음: 넘어지는 도중 몇 프레임을 놓쳐도 낙차를 잴 수 있게
            f = {}
        else:
            self.lost_n = 0
            self.conf = p.conf
            f = features(p)
            raw = classify(f)
            self.hist.append((t, f["hip_y"]))
            while self.hist and self.hist[0][0] < t - FALL_LOOKBACK_S - FALL_WINDOW_S:
                self.hist.popleft()
            self.cand_n = self.cand_n + 1 if raw == self.cand else 1
            self.cand = raw
            if self.cand_n >= POSTURE_FRAMES and raw != self.posture:
                if raw == "lying":
                    self.ref_h = self.stand_h or max(f["box_h"], (p.box[2] - p.box[0]))
                    self.fall_done = False
                self._set(raw, t)
            # 몸통이 먼저 눕고 엉덩이는 그 뒤에도 내려가므로, 누운 직후 FALL_CONFIRM_S 동안 계속 낙차를 잰다 (누움 한 번에 한 번만)
            if (self.posture == "lying" and not self.fall_done
                    and t - self.lying_since <= FALL_CONFIRM_S):
                drop = fast_drop(self.hist, t, self.ref_h)
                if drop >= FALL_DROP_RATIO:
                    fell, self.fall_done = True, True
            if self.posture == "standing" and raw == "standing":   # 자세 전환 대기 중인 누운 박스는 빼고
                self.stand_h = f["box_h"]
        self.last = {
            "people": self.people if p is not None else 0,
            "posture": self.posture,
            "fell": fell,
            "conf": round(self.conf, 3) if p is not None else 0.0,
            "lying_s": round(t - self.lying_since, 1) if self.posture == "lying" else 0.0,
            "raw": raw, "drop": round(drop, 2),
            "torso_deg": round(f["torso_deg"], 1) if f.get("torso_deg") is not None else None,
            "box_ratio": round(f["box_ratio"], 2) if f else None,
        }
        return self.last

    def _set(self, posture: str, t: float) -> None:
        if posture == self.posture:
            return
        self.posture = posture
        self.lying_since = t if posture == "lying" else None


# ---- 관절 좌표 CSV (원본 영상 대신 저장소에 올리는 형식) ----
CSV_HEAD = ["t", "idx", "x1", "y1", "x2", "y2", "conf"] + [f"k{i}_{c}" for i in range(17) for c in "xyc"]


class CsvRecorder:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(CSV_HEAD)

    def write(self, t: float, persons: list[Person]) -> None:
        if not persons:
            self.w.writerow([f"{t:.3f}", -1] + [""] * (len(CSV_HEAD) - 2))
        for i, p in enumerate(persons):
            self.w.writerow([f"{t:.3f}", i] + [f"{v:.1f}" for v in p.box] + [f"{p.conf:.3f}"]
                            + [f"{v:.3f}" if j % 3 == 2 else f"{v:.1f}" for j, v in enumerate(p.kpts.ravel())])

    def close(self) -> None:
        self.f.close()


def read_csv(path: str) -> list[tuple[float, list[Person]]]:
    """CSV → [(t, persons)] 프레임 순서."""
    frames: dict[float, list[Person]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["t"])
            frames.setdefault(t, [])
            if int(row["idx"]) < 0:
                continue
            box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")], dtype=np.float32)
            kp = np.array([float(row[f"k{i}_{c}"]) for i in range(17) for c in "xyc"], dtype=np.float32)
            frames[t].append(Person(box, float(row["conf"]), kp.reshape(17, 3)))
    return sorted(frames.items())


def run_frames(frames) -> dict:
    """프레임 목록을 규칙에 통과시킨 요약: 넘어짐 판정 여부, 마지막 1초의 대표 자세."""
    d = FallDetector()
    fell, tail = False, []
    t_end = frames[-1][0] if frames else 0.0
    for t, ps in frames:
        s = d.update(t, ps)
        fell |= s["fell"]
        if t >= t_end - 1.0:
            tail.append(s["posture"])
    final = Counter(tail).most_common(1)[0][0] if tail else "none"
    return {"fell": fell, "final": final}


# 파일 이름 앞부분 = 정답 동작. fall: 넘어짐, lie: 천천히 눕기, sit: 앉기, stand: 서기·걷기
EXPECT = {"fall": (True, "lying"), "lie": (False, "lying"), "sit": (False, "sitting"),
          "stand": (False, "standing")}


def label_of(path: str) -> str | None:
    name = Path(path).stem.lower()
    return next((k for k in EXPECT if name.startswith(k)), None)


def evaluate(results: dict[str, dict]) -> list[dict]:
    """{파일: run_frames 결과} → 동작별 맞힌 수 표."""
    rows: dict[str, dict] = {}
    for path, r in results.items():
        lab = label_of(path)
        if lab is None:
            continue
        want_fell, want_post = EXPECT[lab]
        row = rows.setdefault(lab, {"label": lab, "n": 0, "fell_ok": 0, "posture_ok": 0, "both_ok": 0})
        row["n"] += 1
        a, b = bool(r["fell"]) == want_fell, r["final"] == want_post
        row["fell_ok"] += int(a)
        row["posture_ok"] += int(b)
        row["both_ok"] += int(a and b)
    return [rows[k] for k in EXPECT if k in rows]


def print_eval(rows: list[dict]) -> None:
    print(f"{'동작':6s} {'개수':>4s} {'넘어짐 판정':>10s} {'마지막 자세':>10s} {'둘 다':>6s}")
    for r in rows:
        print(f"{r['label']:6s} {r['n']:4d} {r['fell_ok']:7d}/{r['n']:<2d} {r['posture_ok']:7d}/{r['n']:<2d} "
              f"{r['both_ok']:3d}/{r['n']:<2d}")


# ---- 실시간 (카메라 → pose → 규칙) ----
class CameraDetector:
    """별도 스레드에서 카메라를 계속 읽고, read() 는 최신 상태를 바로 돌려준다 (조각 7 입력)."""

    def __init__(self, model: str, source="csi", record: str | None = None, conf: float = 0.25):
        import cv2

        from vision.camera import open_camera, parse_source
        from vision.pose import load_pose
        self.pose = load_pose(model, conf=conf)
        self.cap = open_camera(source)
        # 영상 파일은 처리 속도와 무관하게 영상 속 시각(프레임 번호 / FPS)을 쓴다. 카메라는 실제 시각
        self.file_fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if parse_source(source)[0] == "file" else None
        self.det = FallDetector()
        self.rec = CsvRecorder(record) if record else None
        self.lock = threading.Lock()
        self.state: dict | None = None
        self.fell_latch = False
        self.frame = None
        self.persons: list[Person] = []
        self.t_frame = 0.0
        self.fps = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        from vision.camera import read_frame
        t0, i = time.monotonic(), 0
        while self.running:
            frame = read_frame(self.cap)
            if frame is None:
                break                             # 파일 끝 또는 카메라 끊김 → read() 가 곧 None
            t = i / self.file_fps if self.file_fps else time.monotonic() - t0
            i += 1
            persons = self.pose(frame)
            s = self.det.update(t, persons)
            if self.rec:
                self.rec.write(t, persons)
            with self.lock:
                dt = t - self.t_frame
                self.fps = 0.9 * self.fps + 0.1 * (1 / dt) if dt > 0 else self.fps
                self.state, self.frame, self.persons, self.t_frame = s, frame, persons, t
                self.fell_latch |= s["fell"]
                self._t_wall = time.monotonic()
        self.running = False

    def read(self) -> dict | None:
        with self.lock:
            if self.state is None or time.monotonic() - getattr(self, "_t_wall", 0) > STALE_S:
                return None
            out = {k: self.state[k] for k in ("people", "posture", "conf", "lying_s")}
            out["fell"], self.fell_latch = self.fell_latch, False
            return out

    def annotated(self):
        """감지 화면용 프레임 (관절·자세 표시)."""
        import cv2
        with self.lock:
            if self.frame is None:
                return None
            img, persons, s, fps = self.frame.copy(), list(self.persons), dict(self.state or {}), self.fps
        for p in persons:
            x1, y1, x2, y2 = p.box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            for a, b in SKELETON:
                if p.kpts[a, 2] >= KPT_CONF and p.kpts[b, 2] >= KPT_CONF:
                    cv2.line(img, tuple(p.kpts[a, :2].astype(int)), tuple(p.kpts[b, :2].astype(int)),
                             (255, 160, 0), 2)
        text = (f"{s.get('posture', '-')} lying {s.get('lying_s', 0):.1f}s people {s.get('people', 0)} "
                f"| pose {self.pose.timing['infer']:.1f} ms | {fps:.1f} fps")
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return img

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()
        if self.rec:
            self.rec.close()


def serve_web(cd: CameraDetector, port: int = 5000) -> None:
    """강의 yolo_stream.py 의 Flask MJPEG 방식. 같은 망에서 http://<jetson>:5000"""
    import cv2
    from flask import Flask, Response
    app = Flask(__name__)

    def gen():
        while cd.running:
            img = cd.annotated()
            if img is not None:
                ok, buf = cv2.imencode(".jpg", img)
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.05)

    app.add_url_rule("/", "index", lambda: '<img src="/video" style="width:100%">')
    app.add_url_rule("/video", "video", lambda: Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    app.run(host="0.0.0.0", port=port, threaded=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", help=".engine / .onnx / .pt")
    p.add_argument("--source", default="csi")
    p.add_argument("--record", help="관절 좌표 CSV 저장 경로")
    p.add_argument("--web", action="store_true")
    p.add_argument("--replay", help="녹화 CSV를 규칙에만 다시 통과")
    p.add_argument("--eval", nargs="+", help="녹화 CSV들 (glob 가능)")
    a = p.parse_args()

    if a.eval:
        paths = [q for pat in a.eval for q in sorted(glob.glob(pat))]
        print_eval(evaluate({q: run_frames(read_csv(q)) for q in paths}))
        return
    if a.replay:
        d, last = FallDetector(), -1.0
        for t, ps in read_csv(a.replay):
            s = d.update(t, ps)
            if s["fell"] or t - last >= 0.5:
                print(f"{t:7.2f}s {s}")
                last = t
        return
    if not a.model:
        p.error("--model 이 필요함 (--replay / --eval 제외)")
    cd = CameraDetector(a.model, a.source, a.record)
    try:
        if a.web:
            threading.Thread(target=serve_web, args=(cd,), daemon=True).start()
        while cd.running:
            time.sleep(0.5)
            s = cd.read()
            print(s, f"pose {cd.pose.timing}" if s else "(프레임 없음)")
    except KeyboardInterrupt:
        pass
    finally:
        cd.close()


if __name__ == "__main__":
    main()
