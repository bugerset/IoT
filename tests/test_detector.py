# 조각 6 낙상 감지 규칙(vision/detector.py)의 테스트. 카메라·모델 없이 합성 관절 좌표로 본다.
# 이미지 좌표: y는 아래로 갈수록 큼. 선 키 약 300 px(박스 높이), 30 fps.
import pytest

np = pytest.importorskip("numpy")

from vision import detector as d
from vision.detector import (
    CsvRecorder,
    FallDetector,
    classify,
    evaluate,
    fast_drop,
    features,
    read_csv,
    run_frames,
)
from vision.pose import Person

FPS = 30
DT = 1 / FPS


def skeleton(posture: str, hip=(320.0, 300.0), conf=0.9, kc=0.9) -> Person:
    """자세별 관절 17개. hip = 엉덩이 중점."""
    hx, hy = hip
    k = np.zeros((17, 3), dtype=np.float32)
    if posture == "standing":
        pts = {0: (hx, hy - 150), 5: (hx - 25, hy - 110), 6: (hx + 25, hy - 110), 11: (hx - 15, hy),
               12: (hx + 15, hy), 13: (hx - 15, hy + 75), 14: (hx + 15, hy + 75), 15: (hx - 15, hy + 145),
               16: (hx + 15, hy + 145)}
    elif posture == "sitting":                      # 의자에 앉음: 허벅지가 수평 → 엉덩이·무릎 높이 같음
        pts = {0: (hx, hy - 150), 5: (hx - 25, hy - 110), 6: (hx + 25, hy - 110), 11: (hx - 15, hy),
               12: (hx + 15, hy), 13: (hx + 60, hy + 5), 14: (hx + 75, hy + 5), 15: (hx + 60, hy + 75),
               16: (hx + 75, hy + 75)}
    elif posture == "lying":                        # 바닥에 옆으로 누움: 몸통이 수평
        pts = {0: (hx - 150, hy - 5), 5: (hx - 110, hy - 15), 6: (hx - 110, hy + 10), 11: (hx, hy - 10),
               12: (hx, hy + 10), 13: (hx + 75, hy - 8), 14: (hx + 75, hy + 8), 15: (hx + 145, hy - 5),
               16: (hx + 145, hy + 5)}
    else:
        raise ValueError(posture)
    for i, (x, y) in pts.items():
        k[i] = (x, y, kc)
    xs = [x for x, _ in pts.values()]
    ys = [y for _, y in pts.values()]
    box = np.array([min(xs) - 10, min(ys) - 20, max(xs) + 10, max(ys) + 10], dtype=np.float32)
    return Person(box, conf, k)


def frames(seq, t0=0.0):
    """seq: [(자세, 엉덩이 y, 프레임 수)] → [(t, [Person])]"""
    out, t = [], t0
    for posture, hy, n in seq:
        for _ in range(n):
            out.append((t, [skeleton(posture, (320, hy))] if posture else []))
            t += DT
    return out


def lerp_fall(y0, y1, seconds):
    """서 있다가 seconds 동안 엉덩이가 y0 → y1 로 내려가며 눕는 과정 (중간은 standing 관절)."""
    n = max(int(seconds * FPS), 1)
    return [("standing", y0 + (y1 - y0) * i / n, 1) for i in range(n)]


def run(seq):
    det, out = FallDetector(), []
    for t, ps in frames(seq):
        out.append(det.update(t, ps))
    return out


@pytest.mark.parametrize("posture", ["standing", "sitting", "lying"])
def test_classify_each_posture(posture):
    assert classify(features(skeleton(posture))) == posture


def test_lying_toward_camera_uses_box_ratio():
    """카메라 쪽으로 누우면 몸통 선이 짧고 덜 기울어 보임 → 각도 40~60°와 넓은 박스로 lying."""
    p = skeleton("standing")
    k = p.kpts
    k[5:7, 1] = 270.0                               # 어깨가 엉덩이보다 30 px 위 (몸통이 짧게 보임)
    k[5, 0], k[6, 0] = 280.0, 290.0                 # 옆으로 약 50°
    p.box = np.array([150, 250, 500, 330], dtype=np.float32)   # 가로/세로 > 1.2
    f = features(p)
    assert 40 <= f["torso_deg"] < 60 and f["box_ratio"] >= 1.2
    assert classify(f) == "lying"


def test_hidden_torso_falls_back_to_box_ratio():
    p = skeleton("lying", kc=0.1)                   # 관절이 전부 안 보임
    assert features(p)["torso_deg"] is None
    assert classify(features(p)) == "lying"
    q = skeleton("standing", kc=0.1)
    assert classify(features(q)) == "standing"


def test_fast_fall_sets_fell_once_and_lying_time_counts():
    seq = [("standing", 300, 30)] + lerp_fall(300, 420, 0.4) + [("lying", 430, 90)]
    out = run(seq)
    assert sum(s["fell"] for s in out) == 1
    first = next(i for i, s in enumerate(out) if s["fell"])
    assert out[first]["posture"] == "lying" and out[first]["drop"] >= d.FALL_DROP_RATIO
    assert out[-1]["posture"] == "lying"
    assert out[-1]["lying_s"] == pytest.approx((len(out) - 1 - first) * DT, abs=0.1)


def test_slow_lying_is_not_a_fall():
    seq = [("standing", 300, 30)] + lerp_fall(300, 420, 4.0) + [("lying", 430, 60)]
    out = run(seq)
    assert not any(s["fell"] for s in out)
    assert out[-1]["posture"] == "lying"


def test_sitting_down_is_not_a_fall():
    seq = [("standing", 300, 30)] + lerp_fall(300, 360, 0.4) + [("sitting", 360, 60)]
    out = run(seq)
    assert not any(s["fell"] for s in out)
    assert out[-1]["posture"] == "sitting"


def test_short_glitch_does_not_change_posture():
    seq = [("standing", 300, 30), ("lying", 300, d.POSTURE_FRAMES - 1), ("standing", 300, 10)]
    assert all(s["posture"] == "standing" for s in run(seq)[29:])


def test_person_lost_becomes_none_after_lost_frames():
    out = run([("lying", 430, 30), (None, 0, d.LOST_FRAMES)])
    assert out[30]["posture"] == "lying" and out[30]["people"] == 0    # 잠깐 가려짐: 자세 유지
    assert out[-1]["posture"] == "none" and out[-1]["lying_s"] == 0.0


def test_low_confidence_person_ignored():
    det = FallDetector()
    s = det.update(0.0, [skeleton("standing", conf=0.2)])
    assert s["people"] == 0 and s["conf"] == 0.0


def test_largest_person_is_tracked():
    small = skeleton("lying", (100, 400))
    small.box = small.box * 0.5
    big = skeleton("standing", (320, 300))
    assert d.main_person([small, big]) is big


def test_fast_drop_window_only_counts_within_window():
    h = [(i * DT, 300 + 30 * i * DT) for i in range(90)]        # 3초 동안 90 px (초당 30 px)
    assert fast_drop(h, h[-1][0], 300) == pytest.approx(30 / 300, abs=0.02)
    h2 = [(0.0, 300.0), (0.5, 420.0)]
    assert fast_drop(h2, 0.5, 300) == pytest.approx(0.4)


def test_csv_roundtrip_and_eval(tmp_path):
    seq_fall = [("standing", 300, 30)] + lerp_fall(300, 420, 0.4) + [("lying", 430, 60)]
    seq_lie = [("standing", 300, 30)] + lerp_fall(300, 420, 4.0) + [("lying", 430, 60)]
    seq_sit = [("standing", 300, 30)] + lerp_fall(300, 360, 0.4) + [("sitting", 360, 60)]
    seq_stand = [("standing", 300, 30), (None, 0, 10), ("standing", 300, 30)]
    paths = {}
    for name, seq in [("fall_01", seq_fall), ("lie_01", seq_lie), ("sit_01", seq_sit), ("stand_01", seq_stand)]:
        path = tmp_path / f"{name}.csv"
        rec = CsvRecorder(str(path))
        for t, ps in frames(seq):
            rec.write(t, ps)
        rec.close()
        paths[name] = str(path)

    back = read_csv(paths["stand_01"])
    assert len(back) == 70 and sum(1 for _, ps in back if not ps) == 10
    r = run_frames(read_csv(paths["fall_01"]))
    assert r == {"fell": True, "final": "lying"}

    rows = evaluate({p: run_frames(read_csv(p)) for p in paths.values()})
    assert [(x["label"], x["n"], x["both_ok"]) for x in rows] == [
        ("fall", 1, 1), ("lie", 1, 1), ("sit", 1, 1), ("stand", 1, 1)]


def test_fall_detected_even_if_mid_fall_frames_are_missed():
    """넘어지는 도중(흐림·회전)은 사람을 놓치기 쉽다. 놓친 프레임이 LOST_FRAMES 이상이어도 낙차는 남아야 함."""
    seq = [("standing", 300, 30), (None, 0, d.LOST_FRAMES + 3), ("lying", 430, 60)]
    out = run(seq)
    assert sum(s["fell"] for s in out) == 1 and out[-1]["posture"] == "lying"


def test_lying_person_with_low_but_valid_confidence_is_kept():
    det = FallDetector()
    for i in range(d.POSTURE_FRAMES):
        s = det.update(i * DT, [skeleton("lying", conf=0.47)])
    assert s["posture"] == "lying" and s["people"] == 1


def test_fall_counted_when_hip_keeps_dropping_after_lying_starts():
    """실제 영상에서 본 순서: 몸통이 먼저 수평이 되어 lying 이 확정되고, 엉덩이는 그 뒤 0.2초 더 내려감."""
    seq = ([("standing", 300, 30), ("lying", 330, d.POSTURE_FRAMES)]       # lying 확정 시점 낙차 30/325 < 0.35
           + [("lying", 330 + 15 * i, 1) for i in range(1, 9)] + [("lying", 450, 30)])
    out = run(seq)
    first = next(i for i, s in enumerate(out) if s["posture"] == "lying")
    assert not out[first]["fell"]
    assert sum(s["fell"] for s in out) == 1


def test_no_second_fall_while_still_lying():
    seq = [("standing", 300, 30)] + lerp_fall(300, 420, 0.4) + [("lying", 430, 30), ("lying", 560, 30)]
    assert sum(s["fell"] for s in run(seq)) == 1
