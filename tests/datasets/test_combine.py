import pandas as pd
import pytest

from drowsiness.datasets.combine import combine_splits, combine_windows
from drowsiness.datasets.split import SplitAssignment, assign_splits

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def split(dataset, train, val, test, seed=42):
    return SplitAssignment(
        dataset, seed, RATIOS, {"train": train, "val": val, "test": test}
    )


def test_combined_split_keeps_every_dataset_split():
    combined = combine_splits(
        {
            "nthu_ddd": split("nthu_ddd", ("005",), ("002",), ("001",)),
            "drozy": split("drozy", ("01",), ("05",), ("02",)),
        },
        "both",
    )
    assert combined.dataset == "both"
    assert combined.splits == {
        "train": ("nthu_ddd-005", "drozy-01"),
        "val": ("nthu_ddd-002", "drozy-05"),
        "test": ("nthu_ddd-001", "drozy-02"),
    }


def test_combined_split_rejects_mixed_seeds():
    with pytest.raises(ValueError, match="seed"):
        combine_splits(
            {
                "a": split("a", ("1",), ("2",), ("3",)),
                "b": split("b", ("1",), ("2",), ("3",), seed=7),
            },
            "both",
        )


def test_same_subject_number_in_two_datasets_stays_apart():
    a = pd.DataFrame({"subject_id": ["01"], "lighting": ["day"], "glasses": ["no"]})
    b = pd.DataFrame({"subject_id": ["01"], "lighting": ["night"], "kss": ["8"]})
    windows = combine_windows({"a": a, "b": b})
    assert windows["subject_id"].tolist() == ["a-01", "b-01"]
    assert windows["source_lighting"].tolist() == ["a_day", "b_night"]
    assert windows["glasses"].isna().tolist() == [False, True]

    assignment = combine_splits(
        {"a": split("a", ("01",), (), ()), "b": split("b", (), (), ("01",))}, "ab"
    )
    assert assign_splits(windows, assignment)["split"].tolist() == ["train", "test"]
