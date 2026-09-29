import pandas as pd
import pytest

from drowsiness.datasets.split import (
    SPLITS,
    split_sizes,
    subject_independent_split,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def windowed_table(n_subjects: int, windows_per_subject: int = 5) -> pd.DataFrame:
    """Synthetic windows table: subjects s00, s01, ... with several windows each."""
    rows = [
        {"subject_id": f"s{i:02d}", "session_id": "a", "window_index": k}
        for i in range(n_subjects)
        for k in range(windows_per_subject)
    ]
    return pd.DataFrame(rows)


# --- sizes -----------------------------------------------------------------


@pytest.mark.parametrize(
    "n, expected",
    [
        (20, (14, 3, 3)),  # exact
        (10, (7, 2, 1)),  # 7 / 1.5 / 1.5 -> the leftover goes to val (tie order)
        (4, (2, 1, 1)),  # 2.8 / .6 / .6 -> 3/1/0, then test takes one from train
        (3, (1, 1, 1)),
    ],
)
def test_split_sizes_hand_checked(n, expected):
    sizes = split_sizes(n, RATIOS)
    assert tuple(sizes[s] for s in SPLITS) == expected
    assert sum(sizes.values()) == n


def test_zero_ratio_split_stays_empty():
    assert split_sizes(5, {"train": 0.8, "val": 0.2, "test": 0.0}) == {
        "train": 4,
        "val": 1,
        "test": 0,
    }


def test_too_few_subjects_raise():
    with pytest.raises(ValueError, match="at least 3 subjects"):
        split_sizes(2, RATIOS)


@pytest.mark.parametrize(
    "ratios, match",
    [
        ({"train": 0.8, "val": 0.2}, "keys"),
        ({"train": 1.2, "val": -0.1, "test": -0.1}, "non-negative"),
        ({"train": 0.5, "val": 0.2, "test": 0.2}, "sum to 1"),
    ],
)
def test_invalid_ratios_raise(ratios, match):
    with pytest.raises(ValueError, match=match):
        split_sizes(10, ratios)


# --- assignment (Phase 5 DoD a) --------------------------------------------


def test_every_subject_lands_in_exactly_one_split():
    table = windowed_table(20)
    assignment = subject_independent_split(table["subject_id"], RATIOS, seed=42)

    seen = [s for split in SPLITS for s in assignment.subjects(split)]
    assert sorted(seen) == sorted(table["subject_id"].unique())  # each exactly once
    assert len(seen) == len(set(seen)) == 20
    assert [len(assignment.subjects(s)) for s in SPLITS] == [14, 3, 3]
    assert assignment.seed == 42
    assert assignment.ratios == RATIOS


def test_same_seed_same_split_regardless_of_input_order():
    subjects = [f"s{i:02d}" for i in range(20)]
    a = subject_independent_split(subjects, RATIOS, seed=7)
    b = subject_independent_split(list(reversed(subjects)) * 3, RATIOS, seed=7)
    assert a == b


def test_different_seed_gives_different_split():
    subjects = [f"s{i:02d}" for i in range(20)]
    a = subject_independent_split(subjects, RATIOS, seed=1)
    b = subject_independent_split(subjects, RATIOS, seed=2)
    assert a.splits != b.splits


def test_subjects_rejects_unknown_split():
    assignment = subject_independent_split(["a", "b", "c"], RATIOS, seed=0)
    with pytest.raises(KeyError):
        assignment.subjects("holdout")
    assert assignment.all_subjects() == {"a", "b", "c"}
