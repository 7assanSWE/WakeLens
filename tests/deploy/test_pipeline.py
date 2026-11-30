import math

import numpy as np
import pytest

from drowsiness.calibration.baseline import calibrate_stream, normalize_stream
from drowsiness.calibration.live import LiveCalibrator
from drowsiness.deploy.alert import AlertController, AlertLevel, AlertPolicy
from drowsiness.deploy.model import ModelSwitch
from drowsiness.deploy.pipeline import (
    CALIBRATING,
    CALIBRATION_FAILED,
    RUNNING,
    RealtimePipeline,
)
from drowsiness.features.geometry import rotation_matrix
from drowsiness.features.stream import build_feature_stream, handle_gap
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET
from drowsiness.landmarks.table import frames_to_table
from drowsiness.landmarks.video import frame_timestamp_ms
from drowsiness.models.base import WindowClassifier
from drowsiness.windowing.windows import STAT_NAMES, make_windows

FPS = 10.0
CAL_S, WINDOW_S, STEP_S = 3.0, 4.0, 2.0
CHECKS = dict(min_valid_fraction=0.8, max_ear_rel_iqr=0.2, min_ear_baseline=0.15)
POLICY = AlertPolicy(mild_closure_s=0.8, severe_closure_s=1.5)


def face(index: int, lid: float, mouth_open: float = 0.0, pitch: float = 0.0):
    """Synthetic face: EAR = lid / 2, MAR = mouth_open / 6, given head pitch."""
    eye = [(0, 0), (1, lid), (3, lid), (4, 0), (3, -lid), (1, -lid)]
    m = mouth_open
    mouth = [(0, 0), (1.5, m / 2), (3, m / 2), (4.5, m / 2), (6, 0)] + [
        (4.5, -m / 2),
        (3, -m / 2),
        (1.5, -m / 2),
    ]
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    for name, dx in (("right_eye", 10), ("left_eye", 30)):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + dx, y + 20)
    for i, (x, y) in zip(GROUPS["mouth"], mouth, strict=True):
        coords[i] = (x + 17, y + 40)
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix(0, pitch, 0)
    return FrameLandmarks(
        index,
        frame_timestamp_ms(index, FPS),
        64,
        64,
        np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET]),
        transform,
        None,
    )


def session(n: int, seed: int = 0) -> list[FrameLandmarks | None]:
    """Blinks, a 2 s closure, yawns, nods, short dropouts; open eyes at 3 s."""
    rng = np.random.default_rng(seed)
    frames: list[FrameLandmarks | None] = []
    for i in range(n):
        lid = 0.6 + rng.normal(0, 0.01)
        if i % 17 in (0, 1):
            lid = 0.1  # blink
        if 60 <= i < 80:
            lid = 0.1  # 2 s closure
        mouth = 3.0 if 90 <= i < 100 else 0.1
        pitch = 20.0 if 110 <= i < 115 else rng.normal(0, 1)
        dropout = i in (45, 46, 71, 102, 103, 104)
        frames.append(None if dropout else face(i, lid, mouth, pitch))
    frames[29], frames[30], frames[31] = (face(i, 0.6) for i in (29, 30, 31))
    return frames


class ListExtractor:
    """Returns pre-built landmarks by frame index (the 'camera' is a list)."""

    def __init__(self, frames):
        self.frames = frames

    def extract_frame(self, frame, timestamp_ms, frame_index):
        return self.frames[frame_index]


class PerclosModel(WindowClassifier):
    """Scores a window by PERCLOS and records the stats it saw."""

    def __init__(self):
        self.seen = []

    def fit(self, X, y):
        return self

    def predict_scores(self, X):
        self.seen.extend(X.to_dict("records"))
        return X["perclos"].to_numpy()


def make_pipeline(frames, model=None, alert=None):
    return RealtimePipeline(
        extractor=ListExtractor(frames),
        calibrator=LiveCalibrator(duration_s=CAL_S, **CHECKS),
        model=model or PerclosModel(),
        alert=alert or AlertController(POLICY),
        fps=FPS,
        window_s=WINDOW_S,
        step_s=STEP_S,
        closed_threshold=0.7,
        max_blink_s=0.5,
        max_gap_frames=3,
    )


def run(pipeline, n):
    dummy = np.zeros((2, 2, 3), np.uint8)
    return [pipeline.process(dummy, i) for i in range(n)]


def offline_windows(frames, n):
    """The Phase 2-4 offline path on the same frames."""
    table = frames_to_table([f for f in frames if f is not None])
    stream = build_feature_stream(table, decoded_frames=n, fps=FPS)
    stream = handle_gap(stream, max_gap_frames=3).stream
    result = calibrate_stream(stream, duration_s=CAL_S, **CHECKS)
    stream = normalize_stream(stream, result).assign(subject_id="s", session_id="x")
    return make_windows(
        stream,
        WINDOW_S,
        STEP_S,
        fps=FPS,
        closed_threshold=0.7,
        max_blink_s=0.5,
        start_s=CAL_S,
    )


def test_live_windows_match_the_offline_pipeline_exactly():
    n = 150
    frames = session(n)
    model = PerclosModel()
    results = run(make_pipeline(frames, model), n)

    offline = offline_windows(frames, n)
    # running frames 30-149 = 120: (120 - 40) / 20 + 1 windows
    assert len(model.seen) == len(offline) == 5
    for live_stats, window in zip(model.seen, offline, strict=True):
        for name in STAT_NAMES:
            assert live_stats[name] == pytest.approx(
                window.stats[name], nan_ok=True
            ), name

    scored = [r for r in results if r.score is not None]
    assert [r.frame_index + 1 for r in scored] == [w.stop_frame for w in offline]


def test_phases_and_calibration_handoff():
    results = run(make_pipeline(session(40)), 40)
    assert {r.phase for r in results[:30]} == {CALIBRATING}
    assert results[30].phase == RUNNING
    assert results[30].calibration is not None and results[30].calibration.is_acceptable
    assert results[31].calibration is None
    assert math.isnan(results[10].ear_norm)  # not normalized while calibrating
    assert results[37].ear_norm == pytest.approx(1.0, abs=0.05)  # 35 is a blink


def test_calibration_progress_then_baseline_on_every_running_frame():
    results = run(make_pipeline(session(40)), 40)
    assert [r.calibration_elapsed_s for r in results[:3]] == [0.0, 0.1, 0.2]
    assert results[29].calibration_elapsed_s == pytest.approx(2.9)
    assert {r.calibration_total_s for r in results} == {CAL_S}
    assert all(r.baseline is None for r in results[:30])

    accepted = results[30].calibration
    assert math.isnan(results[30].calibration_elapsed_s)
    assert all(r.baseline is accepted for r in results[30:])


def test_long_eye_closure_raises_the_alarm_without_waiting_for_a_window():
    results = run(make_pipeline(session(150)), 150)
    # Eyes closed from frame 60 (6.0 s); 1.5 s later (frame 75) -> ALARM.
    assert results[74].level < AlertLevel.ALARM
    assert results[75].level == AlertLevel.ALARM
    assert results[75].closure_s == pytest.approx(1.5)


def test_given_frame_times_time_the_closure_in_real_seconds():
    # Processed at 5 fps although the pipeline was built for 10 fps: with the
    # frames' real times, the 1.5 s closure is still 1.5 s (frame 68, not 75).
    pipeline = make_pipeline(session(100))
    dummy = np.zeros((2, 2, 3), np.uint8)
    results = [pipeline.process(dummy, i, t_ms=i * 200) for i in range(100)]
    assert results[67].level < AlertLevel.ALARM
    assert results[68].level == AlertLevel.ALARM
    assert results[68].closure_s == pytest.approx(1.6)


def test_frame_times_are_kept_strictly_increasing():
    pipeline = make_pipeline(session(40))
    dummy = np.zeros((2, 2, 3), np.uint8)
    times = [pipeline.process(dummy, i, t_ms=t).t_ms for i, t in enumerate([5, 5, 4])]
    assert times == [5, 6, 7]


def test_rejected_calibration_waits_for_a_retry():
    frames = [None] * 40 + [
        face(i, 0.6) for i in range(40, 80)
    ]  # no face, then open eyes
    pipeline = make_pipeline(frames)
    results = run(pipeline, 35)
    assert results[30].phase == CALIBRATING and results[30].calibration is not None
    assert not results[30].calibration.is_acceptable
    assert pipeline.phase == CALIBRATION_FAILED
    assert all(r.score is None for r in results)

    pipeline.restart_calibration(LiveCalibrator(duration_s=CAL_S, **CHECKS))
    assert pipeline.phase == CALIBRATING
    dummy = np.zeros((2, 2, 3), np.uint8)
    later = [pipeline.process(dummy, i) for i in range(40, 80)]
    # The retry gets a full 3 s window from frame 40, so it completes at frame 70
    # (not immediately, although video time is already past 3 s).
    assert all(r.phase == CALIBRATING for r in later[:30])
    assert later[0].calibration_elapsed_s == 0.0  # progress restarts with the retry
    assert later[30].phase == RUNNING
    assert later[30].calibration.is_acceptable
    assert later[30].calibration.total_frames == 30


def test_latency_is_reported_per_stage():
    results = run(make_pipeline(session(80)), 80)
    assert set(results[5].latency_ms) == {"landmarks"}
    assert set(results[70].latency_ms) == {"landmarks", "features", "classify", "alert"}


def test_live_gap_policy_holds_then_drops():
    frames = session(80)
    frames[50:56] = [None] * 6  # 6-frame gap, limit 3
    results = run(make_pipeline(frames), 80)
    held = [not math.isnan(r.ear_norm) for r in results[50:56]]
    assert held == [True, True, True, False, False, False]


def test_invalid_window_settings_raise():
    with pytest.raises(ValueError):
        RealtimePipeline(
            extractor=ListExtractor([]),
            calibrator=LiveCalibrator(duration_s=1, **CHECKS),
            model=PerclosModel(),
            alert=AlertController(POLICY),
            fps=10,
            window_s=0.1,
            step_s=1,
            closed_threshold=0.7,
            max_blink_s=0.5,
            max_gap_frames=3,
        )


class SequenceSpy:
    """A sequence model: receives the raw window buffer, not statistics."""

    needs_sequence = True

    def __init__(self):
        self.calls = []

    def predict_frames(self, frames, fps):
        self.calls.append((len(frames), fps, set(frames.columns)))
        return 0.1


def test_sequence_models_receive_the_raw_window():
    spy = SequenceSpy()
    results = run(make_pipeline(session(150), model=spy), 150)

    assert len(spy.calls) == 5  # same scoring schedule as statistics models
    n_frames, fps, columns = spy.calls[0]
    assert n_frames == round(WINDOW_S * FPS) and fps == FPS
    assert {"ear_norm", "mar_delta", "yaw", "pitch", "roll"} <= columns
    assert {r.score for r in results if r.score is not None} == {0.1}


def test_raw_features_and_landmarks_are_reported_in_every_phase():
    frames = session(80)
    results = run(make_pipeline(frames), 80)

    calibrating = results[5]  # frame 5: open eyes, EAR = 0.6 / 2 = 0.3
    assert calibrating.phase == "calibrating"
    assert calibrating.landmarks is frames[5]
    assert calibrating.features["ear"] == pytest.approx(0.3, abs=0.02)
    assert set(calibrating.features) == {
        "ear_left", "ear_right", "ear", "mar", "yaw", "pitch", "roll",
    }  # fmt: skip
    assert math.isnan(calibrating.perclos)  # no rolling window yet

    # Frame 45: a 2-frame dropout while running -> no landmarks to draw, but
    # the reported reading is held from frame 44, as in the scored window.
    dropout = results[45]
    assert dropout.phase == "running" and dropout.landmarks is None
    assert dropout.features["ear"] == results[44].features["ear"]


def test_live_perclos_matches_the_offline_window_value():
    n = 150
    frames = session(n)
    model = PerclosModel()
    results = run(make_pipeline(frames, model), n)
    scored = [r for r in results if r.score is not None]
    # When a window is scored, the live rolling PERCLOS covers the same frames.
    for result, stats in zip(scored, model.seen, strict=True):
        assert result.perclos == pytest.approx(stats["perclos"])


class ConstantModel(WindowClassifier):
    def __init__(self, score):
        self.score = score

    def fit(self, X, y):
        return self

    def predict_scores(self, X):
        return np.full(len(X), self.score)


def test_switch_scores_each_window_with_the_model_for_its_brightness():
    switch = ModelSwitch(
        ("day", ConstantModel(0.2)), ("night", ConstantModel(0.9)), cut=80.0
    )
    pipeline = make_pipeline(session(150), model=switch)
    bright = np.full((2, 2, 3), 200, np.uint8)
    dark = np.full((2, 2, 3), 10, np.uint8)
    results = [pipeline.process(bright if i < 90 else dark, i) for i in range(150)]

    assert results[0].brightness == 200.0 and results[-1].brightness == 10.0
    scored = [r for r in results if r.score is not None]
    routes = [r.route for r in scored]
    assert routes[0] == "day" and routes[-1] == "night"
    assert all(r.score == (0.9 if r.route == "night" else 0.2) for r in scored)
    assert all(r.route is None for r in results if r.score is None)
