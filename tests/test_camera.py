# 조각 4 카메라 모듈(vision/camera.py) 테스트. 실제 카메라 없이 문자열·영상 파일로 본다.
import pytest

from vision.camera import CameraError, csi_pipeline, open_camera, parse_source


@pytest.mark.parametrize("src,want", [
    ("csi", ("csi", 0)), ("csi:1", ("csi", 1)), ("usb", ("usb", 0)), ("usb:2", ("usb", 2)),
    (0, ("usb", 0)), ("1", ("usb", 1)), ("clip.mp4", ("file", "clip.mp4")),
])
def test_parse_source(src, want):
    assert parse_source(src) == want


def test_csi_pipeline_has_latest_frame_appsink():
    s = csi_pipeline(1, 1280, 720, 30, flip=2)
    assert "nvarguscamerasrc sensor-id=1" in s and "width=1280, height=720, framerate=30/1" in s
    assert "flip-method=2" in s and s.endswith("appsink drop=1 max-buffers=1 sync=false")


def test_missing_file_raises_not_hangs(tmp_path):
    pytest.importorskip("cv2")
    with pytest.raises(CameraError):
        open_camera(str(tmp_path / "none.mp4"))


def test_video_file_reads_like_camera(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        w.write(np.full((240, 320, 3), i * 20, dtype=np.uint8))
    w.release()
    from vision.camera import measure_fps
    r = measure_fps(path, seconds=1.0)
    assert (r["width"], r["height"]) == (320, 240) and r["frames"] == 9    # 첫 프레임은 빼고 셈
