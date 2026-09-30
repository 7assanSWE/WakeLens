"""Camera access shared by the recording and device scripts."""

from __future__ import annotations

import cv2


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
