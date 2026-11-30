import json

import numpy as np

from drowsiness.calibration.baseline import CalibrationResult
from drowsiness.calibration.live import LiveCalibrator
from drowsiness.deploy.alert import AlertController, AlertLevel, AlertPolicy
from drowsiness.deploy.camera import simulate_ir
from drowsiness.deploy.pipeline import FrameResult, RealtimePipeline
from drowsiness.deploy.session import (
    progress_bar,
    run_live_session,
    status_lines,
    write_session_logs,
)
from drowsiness.evaluation.switch import frame_brightness
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET
from drowsiness.models.base import WindowClassifier

CHECKS = dict(min_valid_fraction=0.8, max_ear_rel_iqr=0.2, min_ear_baseline=0.15)


def open_face() -> FrameLandmarks:
    eye = [(0, 0), (1, 0.6), (3, 0.6), (4, 0), (3, -0.6), (1, -0.6)]
    mouth = [(0, 0), (1.5, 0), (3, 0), (4.5, 0), (6, 0), (4.5, 0), (3, 0), (1.5, 0)]
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    for name, dx in (("right_eye", 10), ("left_eye", 30)):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + dx, y + 20)
    for i, (x, y) in zip(GROUPS["mouth"], mouth, strict=True):
        coords[i] = (x + 17, y + 40)
    points = np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET])
    return FrameLandmarks(0, 0, 64, 64, points, np.eye(4), None)


class Camera:
    def __init__(self, n):
        self.left = n

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((4, 4, 3), np.uint8)


class FaceExtractor:
    def __init__(self, face=True):
        self.face = face

    def extract_frame(self, frame, timestamp_ms, frame_index):
        return open_face() if self.face else None


class Half(WindowClassifier):
    def fit(self, X, y):
        return self

    def predict_scores(self, X):
        return np.full(len(X), 0.25)


class Outputs:
    def __init__(self):
        self.levels = []

    def update(self, level, t_s):
        self.levels.append(level)

    def close(self):
        pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.01
        return self.t


def pipeline(face=True):
    return RealtimePipeline(
        extractor=FaceExtractor(face),
        calibrator=LiveCalibrator(duration_s=1, **CHECKS),
        model=Half(),
        alert=AlertController(AlertPolicy()),
        fps=10,
        window_s=1,
        step_s=0.5,
        closed_threshold=0.7,
        max_blink_s=0.5,
        max_gap_frames=3,
    )


def session(n=100, face=True, **kwargs):
    return run_live_session(
        Camera(n),
        pipeline(face),
        Outputs(),
        clock=Clock(),
        new_calibrator=lambda: LiveCalibrator(duration_s=1, **CHECKS),
        max_attempts=2,
        **kwargs,
    )


def test_status_lines():
    running = FrameResult(5, 500, "running", True, ear_norm=0.9, closure_s=0.0)
    running.level = AlertLevel.WARNING
    lines = status_lines(running, 0.42, 25)
    assert lines[0] == "WARNING   drowsiness score 0.42"
    assert "eye openness 0.90" in lines[1]
    assert (
        "CALIBRATING"
        in status_lines(FrameResult(1, 100, "calibrating", False), None, 25)[0]
    )


def test_progress_bar():
    assert progress_bar(0.0, width=4) == "[....]   0%"
    assert progress_bar(0.5, width=4) == "[##..]  50%"
    assert progress_bar(1.7, width=4) == "[####] 100%"


def test_status_lines_show_calibration_progress():
    calibrating = FrameResult(120, 12_000, "calibrating", True)
    calibrating.calibration_elapsed_s, calibrating.calibration_total_s = 12.0, 30.0
    lines = status_lines(calibrating, None, 25)
    assert lines[0].startswith("CALIBRATING")
    assert lines[1] == "12.0 / 30 s [########............]  40%   face OK"


def test_status_lines_keep_the_baseline_on_screen():
    running = FrameResult(400, 40_000, "running", True, ear_norm=1.0, closure_s=0.0)
    running.baseline = CalibrationResult(0.2814, 0.3123, 0.02, 0.07, 300, 300, ())
    lines = status_lines(running, 0.1, 25)
    assert lines[-1] == "baseline EAR 0.281   MAR 0.312"


def test_frame_limit_annotations_and_prompts():
    shown = []
    log = session(
        frame_limit=30,
        annotate=lambda i: {"segment_label": int(i >= 20)},
        prompt=lambda i: f"prompt {i}",
        show=lambda frame, lines, level: shown.append(lines) or None,
    )
    assert log.stop_reason == "frame limit reached"
    assert len(log.rows) == 30
    assert [r["segment_label"] for r in log.rows[18:22]] == [0, 0, 1, 1]
    assert shown[5][0] == "prompt 5"
    # 10 calibration frames, then 1 s windows every 0.5 s: scored at running
    # frames 10, 15 and 20 -> frame indices 19, 24, 29.
    assert [r["frame_index"] for r in log.rows if r["score"] is not None] == [
        19,
        24,
        29,
    ]
    assert len(log.calibrations) == 1


def test_quit_key_and_camera_end():
    log = session(show=lambda frame, lines, level: "q")
    assert (log.stop_reason, len(log.rows)) == ("stopped by user", 1)
    assert session(n=15).stop_reason == "camera returned no frame"


def test_gives_up_after_repeated_calibration_failures():
    log = session(face=False)
    assert log.stop_reason == "calibration failed 2 times"
    assert [c["is_acceptable"] for c in log.calibrations] == [False, False]


def test_write_session_logs(tmp_path):
    log = session(frame_limit=30)
    summary = write_session_logs(tmp_path / "run", log, {"tag": "unit"})
    assert summary["tag"] == "unit" and summary["frames"] == 30
    assert summary["windows_scored"] == 3
    assert summary["stop_reason"] == "frame limit reached"
    saved = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert saved == summary
    assert (tmp_path / "run" / "frames.csv").is_file()
    assert write_session_logs(tmp_path / "empty", type(log)(), {}) is None


def test_stop_when_hook():
    log = session(stop_when=lambda i: i >= 12)
    assert (log.stop_reason, len(log.rows)) == ("finished", 12)


class ColorCamera(Camera):
    def read(self):
        ok, _ = super().read()
        return ok, (np.full((4, 4, 3), (200, 100, 0), np.uint8) if ok else None)


def test_ir_key_toggles_monochrome_frames_and_is_logged():
    seen, keys = [], iter(["i", None, "i"])
    log = run_live_session(
        ColorCamera(5),
        pipeline(),
        Outputs(),
        clock=Clock(),
        new_calibrator=lambda: LiveCalibrator(duration_s=1, **CHECKS),
        max_attempts=2,
        show=lambda frame, lines, level: seen.append((frame, lines))
        or next(keys, None),
    )
    mono = [bool((f == f[..., :1]).all()) for f, _ in seen]
    # Frame 0 is color; i after it turns IR on for frames 1-2; i after frame 2
    # turns it off again.
    assert mono == [False, True, True, False, False]
    assert [r["ir_sim"] for r in log.rows] == [False, True, True, False, False]
    assert seen[1][1][-1].startswith("IR sim ON [i]   brightness")


def test_ir_simulation_keeps_brightness():
    frame = np.full((4, 4, 3), (200, 100, 0), np.uint8)
    ir = simulate_ir(frame)
    assert ir.shape == frame.shape and (ir == ir[..., :1]).all()
    assert frame_brightness(ir) == frame_brightness(frame)


def test_real_time_sessions_time_frames_by_the_clock():
    video = session(20)
    timed = session(20, real_time=True)
    assert [r["t_ms"] for r in video.rows[:3]] == [0, 100, 200]  # 10 fps
    steps = np.diff([r["t_ms"] for r in timed.rows])
    assert set(steps) == {20}  # two clock reads (0.01 s each) per frame
