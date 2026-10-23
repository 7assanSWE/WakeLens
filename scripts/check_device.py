"""Check that a machine (laptop or Jetson) is ready to run run_device.py.

Prints one line per check and exits with status 1 if a required check fails:
Python version, required libraries, the face-landmark model file and its
checksum, the deployable model (exported, with a passing quantization
check), the camera (unless --no-camera), and a GPIO library (required only
with --gpio).

Usage:
    python scripts/check_device.py [--dataset nthu_ddd] [--camera 0]
        [--no-camera] [--gpio] [--config PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
from pathlib import Path

from drowsiness.config import load_config, require, resolve_path

REQUIRED_LIBRARIES = ("numpy", "pandas", "cv2", "mediapipe", "yaml")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Model's dataset")
    parser.add_argument("--camera", type=int, help="Camera index (default: config)")
    parser.add_argument("--no-camera", action="store_true", help="Skip the camera")
    parser.add_argument("--gpio", action="store_true", help="Require a GPIO library")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def run_checks(args: argparse.Namespace) -> list[tuple[str, bool, bool, str]]:
    """``(name, passed, required, detail)`` for every check."""
    checks: list[tuple[str, bool, bool, str]] = []
    ok = sys.version_info >= (3, 11)
    checks.append(("Python >= 3.11", ok, True, sys.version.split()[0]))
    for name in REQUIRED_LIBRARIES:
        try:
            module = importlib.import_module(name)
            checks.append(
                (f"import {name}", True, True, getattr(module, "__version__", ""))
            )
        except ImportError as error:
            checks.append((f"import {name}", False, True, str(error)))

    config = load_config(args.config)
    model_path = resolve_path(require(config, "landmarks.model_path"))
    if model_path.is_file():
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        match = digest == require(config, "landmarks.model_sha256")
        detail = "checksum OK" if match else "checksum MISMATCH: re-download"
        checks.append(("Face-landmark model", match, True, detail))
    else:
        checks.append(
            (
                "Face-landmark model",
                False,
                True,
                "missing: run scripts/download_models.py",
            )
        )

    try:
        from drowsiness.deploy.model import load_device_model

        name, model = load_device_model(config, args.dataset)
        checks.append(
            ("Deployable model", True, True, f"{name} ({type(model).__name__})")
        )
    except Exception as error:  # report every failure mode the same way
        checks.append(
            ("Deployable model", False, True, f"{type(error).__name__}: {error}")
        )

    if not args.no_camera:
        index = (
            require(config, "recording.camera_index")
            if args.camera is None
            else args.camera
        )
        try:
            from drowsiness.deploy.camera import open_camera

            camera = open_camera(index)
            ok, frame = camera.read()
            camera.release()
            detail = (
                f"{frame.shape[1]}x{frame.shape[0]}" if ok else "opened but no frame"
            )
            checks.append((f"Camera {index}", ok, True, detail))
        except Exception as error:
            checks.append((f"Camera {index}", False, True, str(error)))

    gpio = None
    for name in ("Jetson.GPIO", "RPi.GPIO"):
        try:
            importlib.import_module(name)
            gpio = name
            break
        except ImportError:
            continue
    checks.append(
        (
            "GPIO library",
            gpio is not None,
            args.gpio,
            gpio or "none (only needed with --gpio)",
        )
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    """Print the checks; return 0 if every required check passed, else 1."""
    checks = run_checks(parse_args(argv))
    for name, passed, required, detail in checks:
        mark = "OK  " if passed else ("FAIL" if required else "info")
        print(f"[{mark}] {name:22s} {detail}")
    failed = [name for name, passed, required, _ in checks if required and not passed]
    print(
        "Ready to run scripts/run_device.py"
        if not failed
        else f"Not ready: {', '.join(failed)}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
