"""Per-frame geometric features: eye/mouth aspect ratios and head pose.

All functions are pure. EAR and MAR use only image-plane ``x, y`` (MediaPipe's
``z`` is a relative depth estimate and too noisy for lid distances).
"""

from __future__ import annotations

import numpy as np

from drowsiness.landmarks.extractor import FrameLandmarks


def _as_xy(points: np.ndarray, count: int, name: str) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != count or points.shape[1] < 2:
        raise ValueError(
            f"{name} needs {count} points of >=2 coords, got {points.shape}"
        )
    return points[:, :2]


def ear(eye: np.ndarray) -> float:
    """Eye aspect ratio (Soukupova & Cech, 2016).

    ``EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|)``, roughly 0.25-0.35 for an
    open eye and near 0 for a closed one.

    Args:
        eye: Six points ``(p1..p6)`` ordered as in ``indices.RIGHT_EYE``;
            shape ``(6, 2)`` or ``(6, 3)``.

    Raises:
        ValueError: On a wrong shape or zero eye width (degenerate landmarks).
    """
    p = _as_xy(eye, 6, "ear")
    width = np.linalg.norm(p[0] - p[3])
    if width == 0:
        raise ValueError("Degenerate eye: corner points coincide")
    height = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(height / (2.0 * width))


def mar(mouth: np.ndarray) -> float:
    """Mouth aspect ratio over the inner-lip contour.

    ``MAR = mean(|p1 - p7|, |p2 - p6|, |p3 - p5|) / |p0 - p4|``: average inner
    lip opening relative to mouth width. Near 0 when closed, rising past ~0.5
    for a yawn.

    Args:
        mouth: Eight points ordered as in ``indices.MOUTH`` (corners at 0 and
            4); shape ``(8, 2)`` or ``(8, 3)``.

    Raises:
        ValueError: On a wrong shape or zero mouth width.
    """
    p = _as_xy(mouth, 8, "mar")
    width = np.linalg.norm(p[0] - p[4])
    if width == 0:
        raise ValueError("Degenerate mouth: corner points coincide")
    opening = (
        np.linalg.norm(p[1] - p[7])
        + np.linalg.norm(p[2] - p[6])
        + np.linalg.norm(p[3] - p[5])
    ) / 3.0
    return float(opening / width)


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build ``R = Ry(yaw) @ Rx(pitch) @ Rz(roll)`` from angles in degrees.

    The inverse of :func:`head_pose`; used to construct test fixtures.
    """
    a, b, c = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def head_pose(transform: np.ndarray) -> tuple[float, float, float]:
    """Head pose ``(yaw, pitch, roll)`` in degrees from MediaPipe's face transform.

    Decomposes the rotation as ``R = Ry(yaw) @ Rx(pitch) @ Rz(roll)`` in
    MediaPipe's camera frame (x toward image right, y up, z toward the camera).
    Sign conventions, checked against the landmarks of real images:

    - yaw > 0: face turned toward the image's right (the subject's left).
    - pitch > 0: face pointing down (chin toward chest, i.e. a nod).
    - roll > 0: head tilted counterclockwise as seen in the image.

    Args:
        transform: ``(4, 4)`` facial transformation matrix, or its ``(3, 3)``
            rotation block. Any scale is removed by projecting onto the
            nearest rotation matrix.

    Raises:
        ValueError: If the matrix has the wrong shape or is not finite.
    """
    m = np.asarray(transform, dtype=np.float64)
    if m.shape == (4, 4):
        m = m[:3, :3]
    if m.shape != (3, 3):
        raise ValueError(f"Expected a 4x4 or 3x3 matrix, got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("Head-pose matrix contains non-finite values")

    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    pitch = np.degrees(np.arcsin(np.clip(-r[1, 2], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
    roll = np.degrees(np.arctan2(r[1, 0], r[1, 1]))
    return float(yaw), float(pitch), float(roll)


def frame_features(frame: FrameLandmarks) -> dict[str, float]:
    """All per-frame geometric features for one detected face.

    Returns:
        ``ear_left``, ``ear_right``, ``ear`` (mean of both eyes), ``mar``,
        ``yaw``, ``pitch``, ``roll``.
    """
    ear_left = ear(frame.group("left_eye"))
    ear_right = ear(frame.group("right_eye"))
    yaw, pitch, roll = head_pose(frame.transform)
    return {
        "ear_left": ear_left,
        "ear_right": ear_right,
        "ear": (ear_left + ear_right) / 2.0,
        "mar": mar(frame.group("mouth")),
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
    }
