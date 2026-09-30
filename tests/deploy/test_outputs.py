import logging

import pytest

from drowsiness.config import load_config
from drowsiness.deploy.alert import AlertLevel
from drowsiness.deploy.outputs import (
    GpioOutput,
    LogOutput,
    MultiOutput,
    SoundOutput,
    build_outputs,
)

N, W, A = AlertLevel.NONE, AlertLevel.WARNING, AlertLevel.ALARM


class FakeGpio:
    BOARD, BCM, OUT, HIGH, LOW = "BOARD", "BCM", "OUT", 1, 0

    def __init__(self):
        self.mode, self.state, self.cleaned = None, {}, None

    def setmode(self, mode):
        self.mode = mode

    def setup(self, pin, direction, initial):
        self.state[pin] = initial

    def output(self, pin, value):
        self.state[pin] = value

    def cleanup(self, pins):
        self.cleaned = pins


def test_log_output_logs_changes_only(caplog):
    out = LogOutput()
    with caplog.at_level(logging.INFO, logger="drowsiness.deploy.outputs"):
        for level in (N, W, W, A, N):
            out.update(level, 1.0)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 3
    assert "NONE -> WARNING" in messages[0]


def test_sound_output_beeps_at_level_rates():
    beeps = []
    out = SoundOutput(
        warning_every_s=3.0,
        alarm_every_s=1.0,
        beep=lambda f, ms: beeps.append(f),
        background=False,
    )
    for t in range(0, 7):  # 1 s steps: WARNING for 0-4 s, ALARM for 5-6 s
        out.update(W if t < 5 else A, float(t))
    out.update(N, 7.0)
    out.update(W, 8.0)
    # warning beeps at 0 and 3 s, alarm at 5 (level rose) and 6 s, warning at 8 s
    assert beeps == [660, 660, 1320, 1320, 660]


def test_sound_output_is_silent_without_alert():
    beeps = []
    out = SoundOutput(
        warning_every_s=1,
        alarm_every_s=1,
        beep=lambda *a: beeps.append(a),
        background=False,
    )
    for t in range(5):
        out.update(N, float(t))
    assert beeps == []


def test_sound_output_background_thread():
    played = []
    out = SoundOutput(
        warning_every_s=1, alarm_every_s=1, beep=lambda f, ms: played.append(f)
    )
    out.update(A, 0.0)
    out.close()
    assert played == [1320]


def test_gpio_output_drives_pins():
    gpio = FakeGpio()
    out = GpioOutput(warning_pin=11, alarm_pin=13, gpio=gpio)
    assert gpio.mode == "BOARD" and gpio.state == {11: 0, 13: 0}
    out.update(W, 1.0)
    assert gpio.state == {11: 1, 13: 0}
    out.update(A, 2.0)
    assert gpio.state == {11: 1, 13: 1}
    out.close()
    assert gpio.state == {11: 0, 13: 0}
    assert gpio.cleaned == [11, 13]


def test_gpio_without_a_library_raises_a_clear_error():
    with pytest.raises(RuntimeError, match="GPIO"):
        GpioOutput(warning_pin=11, alarm_pin=13)


def test_multi_output_fans_out_and_closes_all():
    gpio = FakeGpio()
    beeps = []
    sound = SoundOutput(
        warning_every_s=1,
        alarm_every_s=1,
        beep=lambda f, ms: beeps.append(f),
        background=False,
    )
    multi = MultiOutput(
        [LogOutput(), sound, GpioOutput(warning_pin=1, alarm_pin=2, gpio=gpio)]
    )
    multi.update(A, 0.0)
    assert beeps == [1320] and gpio.state == {1: 1, 2: 1}
    multi.close()
    assert gpio.state == {1: 0, 2: 0}


def test_build_outputs_from_config():
    config = load_config()
    quiet = build_outputs(config, sound=False, gpio=False)
    assert [type(o).__name__ for o in quiet.outputs] == ["LogOutput"]
    loud = build_outputs(config, sound=True, gpio=False)
    assert [type(o).__name__ for o in loud.outputs] == ["LogOutput", "SoundOutput"]
