import json

import pytest

from drowsiness.datasets.split import (
    SplitMismatchError,
    load_or_create_split,
    load_split,
    save_split,
    split_memberships,
    split_path,
    subject_independent_split,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
SUBJECTS = [f"s{i:02d}" for i in range(20)]
ARGS = dict(ratios=RATIOS, seed=42, dataset="demo")


def test_split_path_from_config(tmp_path):
    config = {"paths": {"splits_dir": str(tmp_path)}}
    assert split_path(config, "nthu_ddd") == tmp_path / "nthu_ddd_split.json"


def test_save_and_load_round_trip(tmp_path):
    assignment = subject_independent_split(SUBJECTS, RATIOS, seed=3, dataset="demo")
    path = save_split(assignment, tmp_path / "demo_split.json")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"dataset", "seed", "ratios", "created_utc", "splits"}
    assert load_split(path) == assignment


def test_save_never_overwrites(tmp_path):
    assignment = subject_independent_split(SUBJECTS, RATIOS, seed=3)
    path = save_split(assignment, tmp_path / "split.json")
    with pytest.raises(FileExistsError, match="frozen"):
        save_split(assignment, path)


def test_load_rejects_malformed_file(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"dataset": "x", "seed": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_split(path)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nope.json")


def test_creates_then_loads_without_rewriting(tmp_path):
    path = tmp_path / "demo_split.json"

    first, created = load_or_create_split(path, SUBJECTS, **ARGS)
    assert created
    content = path.read_bytes()

    second, created_again = load_or_create_split(path, reversed(SUBJECTS), **ARGS)
    assert not created_again
    assert second == first
    assert path.read_bytes() == content  # file untouched


def test_frozen_split_survives_subset_of_subjects(tmp_path):
    path = tmp_path / "demo_split.json"
    full, _ = load_or_create_split(path, SUBJECTS, **ARGS)
    subset, created = load_or_create_split(path, SUBJECTS[:5], **ARGS)
    assert not created
    assert subset == full  # not re-split for the smaller subject set


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 43},
        {"ratios": {"train": 0.6, "val": 0.2, "test": 0.2}},
        {"dataset": "other"},
    ],
)
def test_changed_config_does_not_regenerate(tmp_path, change):
    path = tmp_path / "demo_split.json"
    load_or_create_split(path, SUBJECTS, **ARGS)
    content = path.read_bytes()

    with pytest.raises(SplitMismatchError, match="frozen"):
        load_or_create_split(path, SUBJECTS, **{**ARGS, **change})
    assert path.read_bytes() == content


def test_new_subject_does_not_regenerate(tmp_path):
    path = tmp_path / "demo_split.json"
    load_or_create_split(path, SUBJECTS, **ARGS)
    with pytest.raises(SplitMismatchError, match="s99"):
        load_or_create_split(path, [*SUBJECTS, "s99"], **ARGS)


def test_split_memberships_finds_subjects_across_files(tmp_path):
    load_or_create_split(
        tmp_path / "a_split.json", SUBJECTS, **{**ARGS, "dataset": "a"}
    )
    load_or_create_split(
        tmp_path / "b_split.json", ["s00", "x1", "x2"], **{**ARGS, "dataset": "b"}
    )
    found = split_memberships("s00", tmp_path)
    assert [dataset for dataset, _ in found] == ["a", "b"]
    assert split_memberships("fresh", tmp_path) == []
