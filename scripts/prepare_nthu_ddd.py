"""Index the NTHU-DDD frame archive for the pipeline.

Scans ``datasets.nthu_ddd.frames_dir`` and writes, under
``datasets.nthu_ddd.root``:

- ``sequences/<subject>/<session>.txt``: the session's frame images in
  playback order, one per line, relative to ``frames_dir``;
- ``sequences.csv``: one row per session (subject, session, frames, list);
- ``labels.csv``: per-frame drowsy/notdrowsy labels as intervals;
- ``sessions.csv``: condition tags (lighting, glasses);
- ``calibration.csv``: each session's calibration session (the same subject
  and scenario's all-alert ``nonsleepyCombination`` recording).

Usage:
    python scripts/prepare_nthu_ddd.py [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.nthu_ddd import (
    calibration_references,
    collect_sequences,
    label_intervals,
)

logger = logging.getLogger("prepare_nthu_ddd")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="Config YAML")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing index"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Build the index and return its directory.

    Raises:
        FileNotFoundError: If the frame directory does not exist or has no JPEGs.
        FileExistsError: If an index exists and ``--overwrite`` was not given.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    entry = require(config, "datasets.nthu_ddd")
    frames_dir = resolve_path(entry["frames_dir"])
    root = resolve_path(entry["root"])
    fps = float(entry["fps"])

    if not frames_dir.is_dir():
        raise FileNotFoundError(
            f"Frame directory {frames_dir} not found; set datasets.nthu_ddd.frames_dir"
        )
    index_files = [
        root / "sequences",
        root / "sequences.csv",
        resolve_path(entry["labels_path"]),
        resolve_path(entry["sessions_path"]),
        resolve_path(entry["calibration_path"]),
    ]
    if any(p.exists() for p in index_files):
        if not args.overwrite:
            raise FileExistsError(f"An index exists under {root}; pass --overwrite")
        shutil.rmtree(root / "sequences", ignore_errors=True)

    images = sorted(frames_dir.rglob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No .jpg frames under {frames_dir}")
    logger.info("Found %d frames under %s", len(images), frames_dir)
    sequences = collect_sequences(images)

    manifest, labels, sessions = [], [], []
    for seq in sequences:
        list_path = root / "sequences" / seq.subject_id / f"{seq.session_id}.txt"
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.write_text(
            "\n".join(p.relative_to(frames_dir).as_posix() for p in seq.frames) + "\n",
            encoding="utf-8",
        )
        manifest.append(
            {
                "subject_id": seq.subject_id,
                "session_id": seq.session_id,
                "frames": len(seq.frames),
                "drowsy_frames": sum(seq.labels),
                "list": list_path.relative_to(root).as_posix(),
            }
        )
        labels += [
            {
                "subject_id": seq.subject_id,
                "session_id": seq.session_id,
                "start_ms": start,
                "end_ms": end,
                "label": label,
            }
            for start, end, label in label_intervals(seq.labels, fps)
        ]
        sessions.append(
            {
                "subject_id": seq.subject_id,
                "session_id": seq.session_id,
                "lighting": seq.lighting,
                "glasses": seq.glasses,
            }
        )
    calibration = [
        {"subject_id": s, "session_id": k, "calibration_session_id": ref}
        for (s, k), ref in calibration_references(sequences).items()
    ]

    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(root / "sequences.csv", index=False)
    pd.DataFrame(labels).to_csv(resolve_path(entry["labels_path"]), index=False)
    pd.DataFrame(sessions).to_csv(resolve_path(entry["sessions_path"]), index=False)
    pd.DataFrame(calibration).to_csv(
        resolve_path(entry["calibration_path"]), index=False
    )

    uncalibrated = len(sequences) - len(calibration)
    logger.info(
        "Indexed %d sessions from %d subjects (%d frames, %.0f%% drowsy) into %s",
        len(sequences),
        len({s.subject_id for s in sequences}),
        len(images),
        100 * sum(m["drowsy_frames"] for m in manifest) / len(images),
        root,
    )
    if uncalibrated:
        logger.warning(
            "%d sessions have no alert reference recording and will calibrate "
            "on their own first seconds",
            uncalibrated,
        )
    return root


if __name__ == "__main__":
    main()
