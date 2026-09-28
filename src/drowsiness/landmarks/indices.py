"""MediaPipe face-mesh landmark indices used downstream (478-point topology).

"Right"/"left" are the subject's own sides (image left is the subject's right
in an unmirrored camera frame).

Eye groups are ordered for the eye aspect ratio (Soukupova & Cech, 2016):
``(p1, p2, p3, p4, p5, p6)`` where p1/p4 are the horizontal corners and the
vertical pairs are (p2, p6) and (p3, p5).
"""

from __future__ import annotations

RIGHT_EYE: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE: tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# Inner-lip contour: corners (78, 308) and vertical pairs (82, 87), (13, 14),
# (312, 317), ordered left-to-right along the upper lip then the lower lip.
MOUTH: tuple[int, ...] = (78, 82, 13, 312, 308, 317, 14, 87)

# Six points commonly used for PnP head-pose estimation: nose tip, chin,
# right/left eye outer corners, right/left mouth corners.
HEAD_POSE: tuple[int, ...] = (1, 152, 33, 263, 61, 291)

GROUPS: dict[str, tuple[int, ...]] = {
    "right_eye": RIGHT_EYE,
    "left_eye": LEFT_EYE,
    "mouth": MOUTH,
    "head_pose": HEAD_POSE,
}

# Every landmark kept by the extractor, sorted and de-duplicated.
LANDMARK_SUBSET: tuple[int, ...] = tuple(
    sorted({i for group in GROUPS.values() for i in group})
)
