"""Download the MediaPipe FaceLandmarker model file named in the config.

Usage:
    python scripts/download_models.py [--config PATH] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import urllib.request
from pathlib import Path

from drowsiness.config import load_config, require, resolve_path

logger = logging.getLogger("download_models")


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None) -> None:
    """Download ``url`` to ``dest`` atomically, verifying the checksum if given.

    Args:
        url: Source URL.
        dest: Destination file; parent directories are created.
        expected_sha256: Hex digest the file must match, or None to skip the check.

    Raises:
        ValueError: If the downloaded file does not match ``expected_sha256``.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s", url)
    urllib.request.urlretrieve(url, tmp)

    actual = sha256_of(tmp)
    if expected_sha256 is not None and actual != expected_sha256:
        tmp.unlink()
        raise ValueError(
            f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
        )
    tmp.replace(dest)
    logger.info("Saved %s (%d bytes, sha256=%s)", dest, dest.stat().st_size, actual)


def main() -> None:
    """Parse arguments and download the landmark model if it is missing."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None, help="Config YAML")
    parser.add_argument("--force", action="store_true", help="Re-download")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    dest = resolve_path(require(config, "landmarks.model_path"))
    url = require(config, "landmarks.model_url")
    expected = require(config, "landmarks.model_sha256")

    if dest.exists() and not args.force:
        actual = sha256_of(dest)
        if expected is not None and actual != expected:
            raise ValueError(
                f"{dest} exists but its checksum {actual} != {expected}; "
                "rerun with --force"
            )
        logger.info("Model already present: %s", dest)
        return

    download(url, dest, expected)


if __name__ == "__main__":
    main()
