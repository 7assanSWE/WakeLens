"""Write a video dataset's index: the pipeline's input contracts plus provenance.

Dataset adapters (UTA-RLDD, NTHU-DDD videos) describe their recordings as
plain tables; this module writes them under the dataset's ``root`` in the
formats the rest of the pipeline reads:

- ``sequences.csv``: one row per session with its ``video`` (relative to the
  dataset's ``videos_dir``), container ``fps`` and ``frames``, and an
  optional ``fps_override``; read by ``extract_dataset.py``;
- ``labels.csv``, ``sessions.csv``, ``calibration.csv``: see
  :mod:`drowsiness.windowing.labels`;
- ``folds.json`` (optional): predefined subject folds for cross-validation;
- ``manifest.json``: where the data came from, its terms of use, the subject
  inventory and the size (optionally SHA-256) of every source file, so a
  result can always be traced back to the exact release used.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import resolve_path

INDEX_FILES: tuple[str, ...] = ("sequences.csv", "folds.json", "manifest.json")
SEQUENCE_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "session_id",
    "video",
    "fps",
    "frames",
    "fps_override",
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def index_paths(entry: Mapping[str, Any]) -> dict[str, Path]:
    """Every file an index writes, from a ``datasets.<name>`` config entry."""
    root = resolve_path(entry["root"])
    paths = {name: root / name for name in INDEX_FILES}
    for key in ("labels_path", "sessions_path", "calibration_path"):
        paths[key] = resolve_path(entry[key])
    return paths


def write_index(
    entry: Mapping[str, Any],
    *,
    dataset: str,
    sequences: pd.DataFrame,
    labels: pd.DataFrame,
    sessions: pd.DataFrame,
    calibration: pd.DataFrame,
    folds: Mapping[str, Sequence[str]] | None = None,
    checksums: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write the index files for one dataset; return the index root.

    Args:
        entry: The ``datasets.<name>`` config entry (``root``,
            ``videos_dir``, the three CSV paths, ``source_url``,
            ``license_note``).
        dataset: Dataset name.
        sequences: One row per session, columns :data:`SEQUENCE_COLUMNS`.
        labels: ``labels.csv`` rows.
        sessions: ``sessions.csv`` rows.
        calibration: ``calibration.csv`` rows.
        folds: Predefined subject folds, or None.
        checksums: Also record each video's SHA-256 (slow on large releases).
        overwrite: Replace an existing index.

    Raises:
        FileExistsError: If an index exists and ``overwrite`` is False.
        ValueError: If ``sequences`` lacks a required column.
    """
    missing = [c for c in SEQUENCE_COLUMNS if c not in sequences.columns]
    if missing:
        raise ValueError(f"sequences table is missing columns: {missing}")
    paths = index_paths(entry)
    if not overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError(
            f"An index exists under {paths['sequences.csv'].parent}; pass --overwrite"
        )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "folds.json" and path.exists() and folds is None:
            path.unlink()

    videos_dir = resolve_path(entry["videos_dir"])
    files = []
    for name in sequences["video"]:
        source = videos_dir / name
        record: dict[str, Any] = {"path": name, "bytes": source.stat().st_size}
        if checksums:
            record["sha256"] = sha256_file(source)
        files.append(record)

    sequences[list(SEQUENCE_COLUMNS)].to_csv(paths["sequences.csv"], index=False)
    labels.to_csv(paths["labels_path"], index=False)
    sessions.to_csv(paths["sessions_path"], index=False)
    calibration.to_csv(paths["calibration_path"], index=False)
    if folds is not None:
        paths["folds.json"].write_text(
            json.dumps({k: list(v) for k, v in folds.items()}, indent=2) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "dataset": dataset,
        "prepared_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_url": entry.get("source_url"),
        "license_note": entry.get("license_note"),
        "videos_dir": str(videos_dir),
        "subjects": sorted(sequences["subject_id"].unique()),
        "sessions": len(sequences),
        "labeled_sessions": int(labels["session_id"].nunique()) if len(labels) else 0,
        "files": files,
    }
    paths["manifest.json"].write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return paths["sequences.csv"].parent


def load_folds(path: str | Path) -> dict[str, list[str]]:
    """Read a ``folds.json``: ``{fold name: [subject IDs]}``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a subject is listed in two folds.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Folds file not found: {path}")
    folds = {
        str(k): [str(s) for s in v]
        for k, v in json.loads(path.read_text(encoding="utf-8")).items()
    }
    seen: dict[str, str] = {}
    for fold, subjects in folds.items():
        for subject in subjects:
            if subject in seen:
                raise ValueError(
                    f"{path}: {subject} is in fold {seen[subject]} and {fold}"
                )
            seen[subject] = fold
    return folds
