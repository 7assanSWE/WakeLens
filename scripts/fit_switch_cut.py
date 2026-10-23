"""Fit the day/night switch's brightness cut on your own camera's recordings.

Reads every ``<raw_dir>/<recording.dataset>/<subject>/<session>.avi``
recorded with ``record_session.py`` whose ``.session.json`` tags
``lighting`` as ``day`` or ``night``. It measures the mean gray level of
every 30-s window (the device's window and step), and prints the cut halfway
across the gap between the brightest night window and the darkest day
window. Paste the cut into ``deploy.switch.brightness_cut``.

It fails if the two ranges overlap: a single brightness cut cannot then tell
the camera's day and night images apart.

Usage:
    python scripts/fit_switch_cut.py [--dir PATH] [--step 15] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.evaluation.switch import (
    fit_switch_cut,
    frame_brightness,
    window_brightness,
)

logger = logging.getLogger("fit_switch_cut")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, help="Recordings (default: config)")
    parser.add_argument("--step", type=int, default=15, help="Sample every Nth frame")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def video_samples(path: Path, step: int) -> tuple[pd.DataFrame, int]:
    """``frame``/``gray`` for every ``step``-th frame, and the frame count."""
    capture = cv2.VideoCapture(str(path))
    rows, index = [], 0
    try:
        while capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if ok:
                    rows.append({"frame": index, "gray": frame_brightness(frame)})
            index += 1
    finally:
        capture.release()
    return pd.DataFrame(rows, columns=["frame", "gray"]), index


def main(argv: list[str] | None = None) -> float:
    """Print and return the fitted cut.

    Raises:
        ValueError: If there are no day or no night windows, or they overlap.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    root = args.dir or resolve_path(require(config, "paths.raw_dir")) / require(
        config, "recording.dataset"
    )
    window_s = require(config, "windowing.window_s")
    step_s = require(config, "windowing.step_s")

    windows = []
    for video in sorted(root.glob("*/*.avi")):
        meta_path = video.with_suffix(".session.json")
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lighting = meta.get("conditions", {}).get("lighting")
        if lighting not in ("day", "night"):
            logger.info("skip %s: lighting %r", video.name, lighting)
            continue
        samples, frames = video_samples(video, args.step)
        size, hop = round(window_s * meta["fps"]), round(step_s * meta["fps"])
        if frames < size:
            logger.info("skip %s: shorter than one window", video.name)
            continue
        starts = range(0, frames - size + 1, hop)
        part = pd.DataFrame(
            {
                "subject_id": video.parent.name,
                "session_id": video.stem,
                "start_frame": list(starts),
                "stop_frame": [s + size for s in starts],
            }
        )
        part["brightness"] = window_brightness(
            samples.assign(subject_id=video.parent.name, session_id=video.stem), part
        )
        part["lighting"] = lighting
        windows.append(part)
        logger.info(
            "%-30s %-5s %3d windows, brightness %.1f-%.1f",
            f"{video.parent.name}/{video.name}",
            lighting,
            len(part),
            part["brightness"].min(),
            part["brightness"].max(),
        )
    if not windows:
        raise ValueError(f"No day/night recordings under {root}")
    table = pd.concat(windows, ignore_index=True)
    cut = fit_switch_cut(table["brightness"], table["lighting"] == "night")
    print(f"deploy.switch.brightness_cut: {cut:.1f}")
    return cut


if __name__ == "__main__":
    main()
