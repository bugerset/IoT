# 조각 5·6 pose 후처리(vision/pose.py) 테스트. 모델 없이 합성 출력 (1, 56, N)으로 본다.
import pytest

np = pytest.importorskip("numpy")

from vision.pose import decode, letterbox, nms


def candidate(cx, cy, w, h, score, kx=0.0, ky=0.0):
    c = np.zeros(56, dtype=np.float32)
    c[:5] = (cx, cy, w, h, score)
    k = c[5:].reshape(17, 3)
    k[:, 0], k[:, 1], k[:, 2] = kx, ky, 0.9
    return c


def test_nms_keeps_best_of_overlapping():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    keep = nms(boxes, np.array([0.8, 0.9, 0.7]), iou=0.5)
    assert keep == [1, 2]


def test_decode_undoes_letterbox_and_filters():
    # 원본 1280×720 → r = 0.5, 위아래 여백 140
    r, pad, shape = 0.5, (0, 140), (720, 1280)
    out = np.stack([
        candidate(320, 320, 100, 200, 0.9, kx=330, ky=340),
        candidate(322, 321, 100, 200, 0.8),            # 같은 사람 중복 → NMS로 제거
        candidate(100, 100, 50, 50, 0.1),              # 점수 낮음 → 제거
    ], axis=1)[None]
    ps = decode(out, r, pad, shape, conf=0.25, iou=0.7)
    assert len(ps) == 1
    p = ps[0]
    assert p.conf == pytest.approx(0.9)
    assert p.box.tolist() == pytest.approx([540, 160, 740, 560])          # ((320±50)-0)/0.5, ((320±100)-140)/0.5
    assert p.kpts[0, :2].tolist() == pytest.approx([660, 400])
    assert p.kpts.shape == (17, 3)


def test_decode_clips_keypoints_to_frame():
    out = candidate(320, 320, 100, 100, 0.9, kx=700, ky=-20)[:, None][None]
    p = decode(out, 1.0, (0, 0), (480, 640))[0]
    assert p.kpts[0, 0] == 640 and p.kpts[0, 1] == 0


def test_decode_empty():
    assert decode(np.zeros((1, 56, 10), dtype=np.float32), 1.0, (0, 0), (480, 640)) == []


def test_letterbox_shape_scale_and_padding():
    pytest.importorskip("cv2")
    frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
    x, r, (left, top) = letterbox(frame)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert r == pytest.approx(0.5) and (left, top) == (0, 140)
    assert x[0, :, 0, 0] == pytest.approx([114 / 255] * 3)    # 여백
    assert x[0, :, 320, 320] == pytest.approx([1.0] * 3)      # 영상
