import numpy as np
import pandas as pd
import pytest

from coronary_labeling.geometry import bifurcation_angles, split_by_tangent_angle
from coronary_labeling.mimics import centerline_points, read_mimics_centerline


def test_tangent_split_and_angles():
    table = pd.DataFrame(
        [[3, 1, 0, 0], [3, 1, 0.1, 0], [4, 0, 1, 0]], columns=["Branch ID", "Tx", "Ty", "Tz"]
    )
    assert split_by_tangent_angle(table)["Branch ID"].tolist() == [0, 0, 2]
    angles = bifurcation_angles(table, [(3, 4), (3, 16)])
    assert angles[(3, 4)] == pytest.approx(90)
    assert np.isnan(angles[(3, 16)])


def test_mimics_reader(tmp_path):
    row = " ".join(["1.5"] * 15 + ["n/a"] + ["2.5"] * 5)
    path = tmp_path / "centerline.txt"
    path.write_text(f"[New Branch Set] Branch Segment 3:\nPx Py Pz\n{row}\n{row}\n")
    table = read_mimics_centerline(path)
    assert table["Branch ID"].tolist() == [3, 3]
    assert table["C"].isna().all()
    assert len(centerline_points(table)) == 1
