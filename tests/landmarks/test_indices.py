from drowsiness.landmarks.indices import (
    GROUPS,
    HEAD_POSE,
    LANDMARK_SUBSET,
    LEFT_EYE,
    MOUTH,
    RIGHT_EYE,
)

NUM_FACE_MESH_LANDMARKS = 478


def test_group_sizes():
    assert len(RIGHT_EYE) == 6
    assert len(LEFT_EYE) == 6
    assert len(MOUTH) == 8
    assert len(HEAD_POSE) == 6


def test_indices_are_valid_and_unique_within_group():
    for name, group in GROUPS.items():
        assert len(set(group)) == len(group), name
        assert all(0 <= i < NUM_FACE_MESH_LANDMARKS for i in group), name


def test_eyes_do_not_share_landmarks():
    assert not set(RIGHT_EYE) & set(LEFT_EYE)


def test_subset_is_sorted_union_of_groups():
    union = {i for group in GROUPS.values() for i in group}
    assert LANDMARK_SUBSET == tuple(sorted(union))
