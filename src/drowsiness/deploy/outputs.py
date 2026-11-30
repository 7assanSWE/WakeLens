"""Alert outputs: what the alert level actually drives.

Every output gets ``update(level, t_s)`` on every frame and ``close()`` at
the end. On a laptop: log lines and beeps. On a Jetson: GPIO pins (e.g. an
LED or vibration motor for WARNING, a buzzer for ALARM).
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any, Protocol

from drowsiness.deploy.alert import AlertLevel

logger = logging.getLogger(__name__)


class AlertOutput(Protocol):
    """Anything driven by the alert level."""

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Reflect the current level (called every frame)."""
        ...

    def close(self) -> None:
        """Turn everything off and release resources."""
        ...


class LogOutput:
    """Logs every level change."""

    def __init__(self) -> None:
        """Start at NONE."""
        self._level = AlertLevel.NONE

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Log when the level changes."""
        if level != self._level:
            log = logger.warning if level > self._level else logger.info
            log("t=%.1f s: alert %s -> %s", t_s, self._level.name, level.name)
            self._level = level

    def close(self) -> None:
        """Nothing to release."""


def default_beep(frequency_hz: int, duration_ms: int) -> None:
    """Beep through the OS: winsound on Windows, the terminal bell elsewhere."""
    if sys.platform == "win32":
        import winsound

        winsound.Beep(frequency_hz, duration_ms)
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()


class SoundOutput:
    """Beeps while alerting without blocking the video loop.

    WARNING: a short low beep every ``warning_every_s``. ALARM: a high beep
    every ``alarm_every_s``. Each beep plays on a background thread; a beep
    is skipped (never queued) if the previous one is still playing.
    """

    def __init__(
        self,
        *,
        warning_every_s: float,
        alarm_every_s: float,
        beep: Callable[[int, int], None] = default_beep,
        background: bool = True,
    ) -> None:
        """Configure beep intervals; ``beep(freq_hz, ms)`` makes the sound."""
        self.intervals = {
            AlertLevel.WARNING: (warning_every_s, 660, 150),
            AlertLevel.ALARM: (alarm_every_s, 1320, 250),
        }
        self._beep = beep
        self._background = background
        self._last_beep_s: float | None = None
        self._level = AlertLevel.NONE
        self._thread: threading.Thread | None = None

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Beep if alerting and the level's interval has elapsed (or it rose)."""
        rose = level > self._level
        self._level = level
        if level == AlertLevel.NONE:
            self._last_beep_s = None
            return
        every_s, freq, ms = self.intervals[level]
        if rose or self._last_beep_s is None or t_s - self._last_beep_s >= every_s:
            self._last_beep_s = t_s
            self._play(freq, ms)

    def _play(self, freq: int, ms: int) -> None:
        if not self._background:
            self._beep(freq, ms)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._beep, args=(freq, ms), daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Wait briefly for a playing beep to finish."""
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class GpioOutput:
    """Drives one GPIO pin per alert level (Jetson.GPIO / RPi.GPIO API).

    WARNING sets ``warning_pin`` high; ALARM sets both pins high.
    """

    def __init__(
        self,
        *,
        warning_pin: int,
        alarm_pin: int,
        mode: str = "BOARD",
        gpio: ModuleType | Any | None = None,  # noqa: ANN401
    ) -> None:
        """Set up the pins as outputs, low.

        Args:
            warning_pin: Pin for WARNING (e.g. LED or vibration motor driver).
            alarm_pin: Pin for ALARM (e.g. buzzer driver).
            mode: Pin numbering, ``BOARD`` (header pin numbers) or ``BCM``.
            gpio: The GPIO module; imported (Jetson.GPIO, then RPi.GPIO) if None.

        Raises:
            RuntimeError: If no GPIO library is available (not on a board).
        """
        if gpio is None:
            gpio = self._import_gpio()
        self.gpio = gpio
        self.pins = {AlertLevel.WARNING: warning_pin, AlertLevel.ALARM: alarm_pin}
        gpio.setmode(getattr(gpio, mode))
        for pin in self.pins.values():
            gpio.setup(pin, gpio.OUT, initial=gpio.LOW)
        self._level = AlertLevel.NONE

    @staticmethod
    def _import_gpio() -> ModuleType:
        for name in ("Jetson.GPIO", "RPi.GPIO"):
            try:
                return __import__(name, fromlist=["GPIO"])
            except ImportError:
                continue
        raise RuntimeError(
            "No GPIO library found (Jetson.GPIO or RPi.GPIO); run on the board "
            "or drop --gpio"
        )

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Set the pins when the level changes."""
        if level == self._level:
            return
        self._level = level
        g = self.gpio
        g.output(self.pins[AlertLevel.WARNING], g.HIGH if level >= 1 else g.LOW)
        g.output(self.pins[AlertLevel.ALARM], g.HIGH if level >= 2 else g.LOW)

    def close(self) -> None:
        """Drive pins low and release them."""
        self.update(AlertLevel.NONE, 0.0)
        self.gpio.cleanup(list(self.pins.values()))


STARTUP_PATTERN = (
    (AlertLevel.ALARM, 1.0),
    (AlertLevel.WARNING, 1.0),
    (AlertLevel.ALARM, 1.0),
)
READY_PATTERN = ((AlertLevel.WARNING, 3.0),)
_CLOSE = object()  # tells the ESP32 worker to stop


class Esp32Output:
    """Turns alert-level changes into warning_controller pulses (mild/severe/stop).

    Each pulse holds its pin for ``PULSE_S``, so every command runs on one
    worker thread, in order, and the video loop never waits for it.

    Also plays two indicator patterns on the ESP32: STARTUP_PATTERN when it is
    created (the detector is on) and READY_PATTERN when calibration finishes.
    Any new command (a real alert) cuts a playing pattern short. A physical
    STOP press silences the current alert: nothing is re-sent until the level
    escalates beyond it or returns to NONE.
    """

    PULSE_S = 0.1  # how long warning_controller holds one command pulse

    def __init__(self, controller: Any) -> None:  # noqa: ANN401
        """Wrap the warning_controller module and play the startup pattern."""
        self.c = controller
        self._sent = AlertLevel.NONE  # what the ESP32 was last told to do
        self._silenced = AlertLevel.NONE  # level acknowledged by the STOP button
        self._playing = threading.Event()  # set while an indicator pattern plays
        self._queue: queue.Queue[Any] = queue.Queue()
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()
        self._announce(STARTUP_PATTERN)

    def _command(self, level: AlertLevel) -> bool:
        send = {
            AlertLevel.NONE: self.c.stop,
            AlertLevel.WARNING: self.c.mild,
            AlertLevel.ALARM: self.c.severe,
        }[level]
        return send()

    def _work(self) -> None:
        """Send queued commands and patterns in order until closed."""
        item = self._queue.get()
        while item is not _CLOSE:
            try:
                if isinstance(item, AlertLevel):
                    self._command(item)
                    item = self._queue.get()
                else:
                    item = self._play(item)
            except Exception:
                logger.exception("ESP32 command failed")
                item = self._queue.get()

    def _play(
        self, pattern: tuple[tuple[AlertLevel, float], ...]
    ) -> Any:  # noqa: ANN401
        """Play a pattern; return the queued item that cut it short, if any."""
        self._playing.set()
        try:
            for level, seconds in pattern:
                self._command(level)
                try:
                    interrupt = self._queue.get(timeout=max(seconds - self.PULSE_S, 0))
                except queue.Empty:
                    interrupt = None
                self._command(AlertLevel.NONE)
                if interrupt is not None:
                    return interrupt
        finally:
            self._playing.clear()
        return self._queue.get()

    def _announce(self, pattern: tuple[tuple[AlertLevel, float], ...]) -> None:
        self._playing.set()  # until the worker has played it
        self._sent = AlertLevel.NONE  # a pattern ends with STOP
        self._queue.put(pattern)

    def on_calibrated(self) -> None:
        """Signal on the ESP32 that calibration finished and detection is live."""
        self._announce(READY_PATTERN)

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Queue a command only when the target level differs from the last one."""
        if self._playing.is_set() and level == AlertLevel.NONE:
            return  # let the indicator finish; a real alert will cut it short
        if self.c.was_stopped():
            self._silenced, self._sent = level, AlertLevel.NONE
        if level == AlertLevel.NONE:
            self._silenced = AlertLevel.NONE
        target = level if level > self._silenced else AlertLevel.NONE
        if target == self._sent:
            return
        if target != AlertLevel.NONE and self.c.lockout_active():
            return  # retry next frame, once the 2 s lockout ends
        self._sent = target
        self._queue.put(target)

    def close(self) -> None:
        """Cut any pattern, silence the ESP32 and release the pins."""
        self._queue.put(_CLOSE)
        self._worker.join(timeout=2.0)
        self.c.stop()
        self.c.cleanup()


class MultiOutput:
    """Fans one update out to several outputs."""

    def __init__(self, outputs: Sequence[AlertOutput]) -> None:
        """Wrap ``outputs``."""
        self.outputs = list(outputs)

    def update(self, level: AlertLevel, t_s: float) -> None:
        """Update every output."""
        for output in self.outputs:
            output.update(level, t_s)

    def close(self) -> None:
        """Close every output, even if one fails."""
        for output in self.outputs:
            try:
                output.close()
            except Exception:
                logger.exception("Failed to close %s", type(output).__name__)

    def on_calibrated(self) -> None:
        """Tell every output that wants to know that calibration finished."""
        for output in self.outputs:
            hook = getattr(output, "on_calibrated", None)
            if hook is not None:
                hook()


def build_outputs(
    config: dict[str, Any], *, sound: bool, gpio: bool, esp32: bool = False
) -> MultiOutput:
    """Log output always, plus sound, GPIO (``deploy.gpio``) and the ESP32 unit."""
    outputs: list[AlertOutput] = [LogOutput()]
    if sound:
        section = config["deploy"]["sound"]
        outputs.append(
            SoundOutput(
                warning_every_s=section["warning_every_s"],
                alarm_every_s=section["alarm_every_s"],
            )
        )
    if gpio:
        outputs.append(GpioOutput(**config["deploy"]["gpio"]))
    if esp32:
        # Imported here because warning_controller sets up the GPIO pins on import.
        from drowsiness.deploy import warning_controller

        outputs.append(Esp32Output(warning_controller))
    return MultiOutput(outputs)
