import numpy as np
import pytest

from coronary_labeling.chambers import add_chamber_distances
from coronary_labeling.heuristic import AxisRules, ChamberRules, label_lca, label_rca
from coronary_labeling.synthetic import synthetic_centerline


def ball(center, radius, seed=0):
    directions = np.random.default_rng(seed).normal(size=(2000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.array(center) + radius * directions


@pytest.fixture
def chambers():
    return {
        "heart_ventricle_right": ball((45, 25, 35), 14),
        "heart_ventricle_left": ball((75, 55, 40), 14),
        "heart_atrium_right": ball((30, 60, 65), 10),
        "heart_atrium_left": ball((55, 90, 70), 10),
    }


@pytest.mark.parametrize("seed", range(5))
def test_axis_rules_do_not_depend_on_row_order(seed):
    tree = synthetic_centerline("lca").sample(frac=1, random_state=seed)
    result = label_lca(tree, AxisRules)
    # Labels may differ only at the bifurcation points themselves.
    assert (result["Branch ID"] != result["label"]).sum() <= 5


def test_axis_rules_find_the_right_branches():
    result = label_rca(synthetic_centerline("rca"), AxisRules)
    branches = result[result["label"].isin([4, 16])]
    assert (branches["Branch ID"] == branches["label"]).all()
    assert set(result["Branch ID"]) == {1, 2, 3, 4, 16}


def test_chamber_rules_find_the_right_branches(chambers):
    tree = add_chamber_distances(synthetic_centerline("rca"), chambers)
    result = label_rca(tree, ChamberRules)
    branches = result[result["label"].isin([4, 16])]
    assert (branches["Branch ID"] == branches["label"]).all()


def test_tree_without_bifurcation_is_rejected():
    tree = synthetic_centerline("rca")
    with pytest.raises(ValueError, match="no bifurcation"):
        label_rca(tree[tree["label"] <= 3])
