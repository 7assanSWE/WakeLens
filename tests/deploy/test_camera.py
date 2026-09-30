import cv2
import numpy as np
import pytest

from drowsiness.deploy.camera import ReplayCamera, read_frame_lists


def write_frames(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n):
        cv2.imwrite(str(folder / f"{i}.png"), np.full((4, 4, 3), i, np.uint8))
        names.append(f"frames/{i}.png")
    return names


def test_replay_plays_in_order_then_ends(tmp_path):
    names = write_frames(tmp_path / "frames", 3)
    camera = ReplayCamera([tmp_path / n for n in names])
    values = [int(camera.read()[1][0, 0, 0]) for _ in range(3)]
    assert values == [0, 1, 2]
    assert camera.read() == (False, None)


def test_replay_loops(tmp_path):
    names = write_frames(tmp_path / "frames", 2)
    camera = ReplayCamera([tmp_path / n for n in names], loop=True)
    values = [int(camera.read()[1][0, 0, 0]) for _ in range(5)]
    assert values == [0, 1, 0, 1, 0]
    assert camera.loops == 2


def test_replay_rejects_empty_and_corrupt(tmp_path):
    with pytest.raises(ValueError, match="no frame"):
        ReplayCamera([])
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    with pytest.raises(ValueError, match="decode"):
        ReplayCamera([bad]).read()


def test_read_frame_lists_concatenates(tmp_path):
    names = write_frames(tmp_path / "frames", 4)
    (tmp_path / "a.txt").write_text("\n".join(names[:2]), encoding="utf-8")
    (tmp_path / "b.txt").write_text("\n".join(names[2:]), encoding="utf-8")
    paths = read_frame_lists([tmp_path / "a.txt", tmp_path / "b.txt"], tmp_path)
    assert paths == [tmp_path / n for n in names]
    with pytest.raises(FileNotFoundError):
        read_frame_lists([tmp_path / "missing.txt"], tmp_path)
