import json

import cv2
import numpy as np
import pandas as pd
import pytest
from matplotlib import cbook

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.protocol import Protocol, Segment, label_rows, schedule
from drowsiness.collection.recorder import (
    HeadlessUI,
    RecordingAborted,
    SessionWriter,
    probe_fps,
    run_recording,
    session_paths,
)
from drowsiness.config import load_config, require, resolve_path
from drowsiness.landmarks.extractor import FrameLandmarks, LandmarkExtractor
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET
from drowsiness.landmarks.video import extract_video
from drowsiness.windowing.labels import frame_labels

FPS = 10.0
SIZE = (64, 48)
BRIGHT = np.full((48, 64, 3), 200, np.uint8)
DARK = np.zeros((48, 64, 3), np.uint8)
MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))

# calibration 1 s, drowsy 0.5 s, recovery 0.5 s -> frames 0-10, 10-15, 15-20
PROTOCOL = Protocol(
    "tiny",
    (
        Segment("calibration", 0, 1.0, "look ahead"),
        Segment("drowsy", 1, 0.5, "blink slowly"),
        Segment("recovery", 0, 0.5, "wake up"),
    ),
)
SCHEDULE = schedule(PROTOCOL, FPS)


class FakeCamera:
    def __init__(self, frames):
        self.frames = list(frames)
        self.reads = 0

    def read(self):
        if self.reads >= len(self.frames):
            return False, None
        self.reads += 1
        return True, self.frames[self.reads - 1]


class FakeClock:
    def __init__(self, fps=FPS):
        self.t, self.dt = 0.0, 1.0 / fps

    def __call__(self):
        self.t += self.dt
        return self.t


def open_face() -> FrameLandmarks:
    eye = [(0, 0), (1, 0.6), (3, 0.6), (4, 0), (3, -0.6), (1, -0.6)]  # EAR 0.3
    mouth = [(0, 0), (1.5, 0), (3, 0), (4.5, 0), (6, 0), (4.5, 0), (3, 0), (1.5, 0)]
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    for name, dx in (("right_eye", 10), ("left_eye", 30)):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + dx, y + 20)
    for i, (x, y) in zip(GROUPS["mouth"], mouth, strict=True):
        coords[i] = (x + 17, y + 40)
    points = np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET])
    return FrameLandmarks(0, 0, 64, 48, points, np.eye(4), None)


class BrightFaceExtractor:
    """Finds a face only in bright frames."""

    closed = 0

    def extract_frame(self, frame, timestamp_ms, frame_index):
        return open_face() if frame.mean() > 100 else None

    def close(self):
        BrightFaceExtractor.closed += 1


class ScriptedUI(HeadlessUI):
    def __init__(self, quit_at: int | None = None, retry: bool = True):
        super().__init__()
        self.shown, self.quit_at, self.retry = 0, quit_at, retry
        self.retries_asked = 0

    def show(self, frame, lines):
        self.shown += 1
        return "q" if self.quit_at is not None and self.shown == self.quit_at else None

    def ask_retry(self, reasons, attempt, max_attempts):
        self.retries_asked += 1
        return self.retry


def calibrator():
    return LiveCalibrator(
        duration_s=1.0,
        min_valid_fraction=0.8,
        max_ear_rel_iqr=0.2,
        min_ear_baseline=0.15,
    )


def record(tmp_path, frames, ui=None, max_attempts=3, **overrides):
    kwargs = dict(
        paths=session_paths(tmp_path, "s01", "day1"),
        fps=FPS,
        frame_size=SIZE,
        schedule=SCHEDULE,
        make_extractor=BrightFaceExtractor,
        make_calibrator=calibrator,
        max_attempts=max_attempts,
        ui=ui or ScriptedUI(),
        clock=FakeClock(),
        session_info={"subject_id": "s01", "session_id": "day1"},
    )
    kwargs.update(overrides)
    return run_recording(FakeCamera(frames), **kwargs)


def video_frame_count(path) -> int:
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    return count


# --- paths, writer, fps probe ---------------------------------------------


def test_session_paths(tmp_path):
    paths = session_paths(tmp_path, "s01", "night2")
    assert paths.video == tmp_path / "s01" / "night2.avi"
    assert paths.frames_csv.name == "night2.frames.csv"
    assert paths.meta_json.name == "night2.session.json"
    with pytest.raises(ValueError, match="session"):
        session_paths(tmp_path, "s01", "../x")


def test_writer_writes_and_refuses_to_clobber(tmp_path):
    paths = session_paths(tmp_path, "s01", "a")
    writer = SessionWriter(paths, FPS, SIZE)
    for i in range(5):
        writer.write(BRIGHT, i * 100.0)
    with pytest.raises(ValueError, match="64x48"):
        writer.write(np.zeros((10, 10, 3), np.uint8), 500.0)
    assert writer.measured_fps() == pytest.approx(10.0)
    writer.finish({"hello": 1})

    assert video_frame_count(paths.video) == 5
    assert pd.read_csv(paths.frames_csv)["capture_ms"].tolist() == [
        0,
        100,
        200,
        300,
        400,
    ]
    assert json.loads(paths.meta_json.read_text(encoding="utf-8")) == {"hello": 1}
    with pytest.raises(FileExistsError):
        SessionWriter(paths, FPS, SIZE)


def test_writer_discard_removes_files(tmp_path):
    paths = session_paths(tmp_path, "s01", "a")
    writer = SessionWriter(paths, FPS, SIZE)
    writer.write(BRIGHT, 0.0)
    writer.discard()
    assert paths.existing() == []


def test_probe_fps():
    assert probe_fps(FakeCamera([BRIGHT] * 31), 31, FakeClock(30)) == pytest.approx(30)
    with pytest.raises(RuntimeError, match="Implausible"):
        probe_fps(FakeCamera([BRIGHT] * 5), 5, FakeClock(500))
    with pytest.raises(RuntimeError, match="no frame"):
        probe_fps(FakeCamera([BRIGHT] * 2), 5, FakeClock())


# --- recording loop --------------------------------------------------------


def test_happy_path_records_the_whole_protocol(tmp_path):
    meta = record(tmp_path, [BRIGHT] * 25)
    paths = session_paths(tmp_path, "s01", "day1")

    assert meta["frames"] == 20
    assert meta["calibration"]["is_acceptable"]
    assert len(meta["calibration_attempts"]) == 1
    assert meta["measured_fps"] == pytest.approx(10.0)
    assert not meta["stopped_early"] and not meta["camera_failed"]
    assert [
        (s["name"], s["start_frame"], s["stop_frame"]) for s in meta["segments"]
    ] == [
        ("calibration", 0, 10),
        ("drowsy", 10, 15),
        ("recovery", 15, 20),
    ]
    assert meta["subject_id"] == "s01"
    assert video_frame_count(paths.video) == 20
    assert json.loads(paths.meta_json.read_text(encoding="utf-8")) == meta


def test_rejected_calibration_is_discarded_and_retried(tmp_path):
    ui = ScriptedUI()
    # attempt 1: 11 dark frames (no face) -> rejected; attempt 2: bright -> accepted
    meta = record(tmp_path, [DARK] * 11 + [BRIGHT] * 25, ui=ui)

    assert [a["is_acceptable"] for a in meta["calibration_attempts"]] == [False, True]
    assert meta["calibration_attempts"][0]["rejection_reasons"] == ["no_valid_frames"]
    assert ui.retries_asked == 1
    # The saved video is only the accepted attempt: calibration window first.
    assert meta["frames"] == 20
    assert video_frame_count(session_paths(tmp_path, "s01", "day1").video) == 20


def test_all_attempts_rejected_still_records_but_flags(tmp_path):
    meta = record(tmp_path, [DARK] * 60, max_attempts=2)
    assert len(meta["calibration_attempts"]) == 2
    assert meta["calibration"]["is_acceptable"] is False
    assert meta["frames"] == 20


def test_quit_during_calibration_keeps_nothing(tmp_path):
    with pytest.raises(RecordingAborted):
        record(tmp_path, [BRIGHT] * 25, ui=ScriptedUI(quit_at=4))
    assert session_paths(tmp_path, "s01", "day1").existing() == []


def test_declining_retry_keeps_nothing(tmp_path):
    with pytest.raises(RecordingAborted, match="declined"):
        record(tmp_path, [DARK] * 30, ui=ScriptedUI(retry=False))
    assert session_paths(tmp_path, "s01", "day1").existing() == []


def test_quit_after_calibration_saves_truncated_session(tmp_path):
    meta = record(tmp_path, [BRIGHT] * 25, ui=ScriptedUI(quit_at=13))
    assert meta["stopped_early"]
    assert meta["frames"] == 13
    assert [(s["start_frame"], s["stop_frame"]) for s in meta["segments"]] == [
        (0, 10),
        (10, 13),
        (13, 13),  # recovery never started
    ]


def test_camera_failure_after_calibration_saves_and_flags(tmp_path):
    meta = record(tmp_path, [BRIGHT] * 14)
    assert meta["camera_failed"] and meta["stopped_early"]
    assert meta["frames"] == 14


def test_extractor_closed_after_each_attempt(tmp_path):
    BrightFaceExtractor.closed = 0
    record(tmp_path, [DARK] * 11 + [BRIGHT] * 25)
    assert BrightFaceExtractor.closed == 2


# --- real model: recording readable by Phase 1 ------------------------------


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_real_recording_is_read_back_by_phase1(tmp_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    height, width = portrait.shape[:2]
    config = load_config()
    meta = record(
        tmp_path,
        [portrait] * 25,
        frame_size=(width, height),
        make_extractor=lambda: LandmarkExtractor.from_config(config),
    )
    assert meta["calibration"]["is_acceptable"]
    assert 0.25 < meta["calibration"]["ear_baseline"] < 0.35

    video = session_paths(tmp_path, "s01", "day1").video
    with LandmarkExtractor.from_config(config) as extractor:
        table, stats = extract_video(video, extractor)
    assert stats.decoded_frames == meta["frames"] == 20
    assert stats.fps == pytest.approx(FPS)
    assert stats.detected_frames == 20

    labels = pd.DataFrame(label_rows("s01", "day1", meta["segments"], stats.fps))
    per_frame = frame_labels(table["timestamp_ms"].to_numpy(), labels)
    np.testing.assert_array_equal(per_frame, [0] * 10 + [1] * 5 + [0] * 5)
