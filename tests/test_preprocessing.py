import numpy as np

from coronary_labeling.preprocessing import (
    separate_rca_lca,
    skeleton_to_dataframe,
    skeletonize_by_segment,
    voxels_to_points,
)
from coronary_labeling.segments import ARTERY_SEGMENTS
from coronary_labeling.synthetic import synthetic_volume


def test_arteries_are_separated_by_side():
    volume = synthetic_volume()
    rca, lca = separate_rca_lca(volume > 0)
    assert set(np.unique(volume[rca > 0])) == {1, 2, 3, 4, 16}
    assert set(np.unique(volume[lca > 0])) == {5, 6, 7, 8, 9, 10, 11, 12, 13, 17}


def test_skeleton_is_thin_and_keeps_every_segment():
    volume = synthetic_volume()
    skeleton = skeletonize_by_segment(volume)
    assert set(np.unique(skeleton)) == set(np.unique(volume))
    assert (skeleton > 0).sum() < 0.2 * (volume > 0).sum()
    assert np.all(skeleton[skeleton > 0] == volume[skeleton > 0])


def test_points_are_voxel_centers_in_mm():
    volume = np.zeros((3, 3, 3))
    volume[1, 0, 2] = 1
    np.testing.assert_allclose(voxels_to_points(volume, (0.5, 1.0, 2.0)), [[0.75, 0.5, 5.0]])


def test_table_rows_are_grouped_by_segment():
    skeleton = skeletonize_by_segment(synthetic_volume())
    table = skeleton_to_dataframe(skeleton, (1, 1, 1), ARTERY_SEGMENTS["rca"])
    assert table["label"].is_monotonic_increasing
