import pandas as pd
import pytest

from drowsiness.datasets.pooling import merge_folds, pool_windows


def table(subjects, **tags):
    return pd.DataFrame(
        {
            "subject_id": subjects,
            "session_id": "s",
            "label": pd.array([0] * len(subjects), dtype="Int64"),
            **tags,
        }
    )


def test_pool_tags_source_and_fills_missing_tags():
    pooled = pool_windows(
        {
            "uta_rldd": table(["uta-01", "uta-02"], vigilance=["alert", "drowsy"]),
            "nthu_video": table(["nthuv-001"], lighting=["night"]),
        }
    )
    assert pooled["source"].tolist() == ["uta_rldd", "uta_rldd", "nthu_video"]
    assert pooled["lighting"].tolist() == ["unknown", "unknown", "night"]
    assert pooled["vigilance"].tolist() == ["alert", "drowsy", "unknown"]


def test_pool_refuses_shared_subjects_and_overlapping_sources():
    with pytest.raises(ValueError, match="dataset-qualified"):
        pool_windows({"a": table(["001"]), "b": table(["001"])})
    with pytest.raises(ValueError, match="same people"):
        pool_windows({"nthu_ddd": table(["001"]), "nthu_video": table(["nthuv-001"])})


def test_merge_folds_by_name():
    assert merge_folds([{"1": ["b"], "2": ["c"]}, {"1": ["a"]}]) == {
        "1": ["a", "b"],
        "2": ["c"],
    }
