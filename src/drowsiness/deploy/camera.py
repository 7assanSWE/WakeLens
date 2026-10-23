"""Camera access shared by the recording and device scripts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a camera by index (0 is usually a laptop's built-in webcam).

    Raises:
        RuntimeError: With hints if the camera cannot be opened.
    """
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Close other apps using it (Teams, "
            "Zoom, Camera), allow desktop apps camera access in the OS privacy "
            "settings, or try another index (--camera 1)."
        )
    return capture


def simulate_ir(frame: np.ndarray) -> np.ndarray:
    """What an IR (night-mode) camera outputs: a monochrome image.

    Day/night cameras drop color in IR mode. This keeps the frame's own
    brightness, so dimming the room darkens the simulated IR image as well.
    Returns a 3-channel BGR frame, as the pipeline expects.
    """
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


class ReplayCamera:
    """Plays recorded frame images as if they came from a camera.

    For testing the live pipeline without a person: soak tests, latency
    measurement on the target board, and regression checks.
    """

    def __init__(
        self, frame_paths: Sequence[str | Path], *, loop: bool = False
    ) -> None:
        """Replay ``frame_paths`` in order, restarting at the end if ``loop``.

        Raises:
            ValueError: If there are no frames.
        """
        if not frame_paths:
            raise ValueError("Nothing to replay: no frame paths")
        self.frame_paths = [Path(p) for p in frame_paths]
        self.loop = loop
        self.loops = 0
        self._i = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Next frame; ``(False, None)`` at the end unless looping.

        Raises:
            ValueError: If a frame image cannot be decoded.
        """
        if self._i >= len(self.frame_paths):
            if not self.loop:
                return False, None
            self._i = 0
            self.loops += 1
        path = self.frame_paths[self._i]
        self._i += 1
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode replay frame {path}")
        return True, image

    def release(self) -> None:
        """Nothing to release."""


def read_frame_lists(
    list_files: Sequence[str | Path], frames_dir: str | Path
) -> list[Path]:
    """Concatenate frame-list files (one path per line, relative to ``frames_dir``).

    Raises:
        FileNotFoundError: If a list file does not exist.
    """
    paths: list[Path] = []
    for list_file in list_files:
        list_file = Path(list_file)
        if not list_file.is_file():
            raise FileNotFoundError(f"Frame list not found: {list_file}")
        names = list_file.read_text(encoding="utf-8").split()
        paths += [Path(frames_dir) / name for name in names]
    return paths
