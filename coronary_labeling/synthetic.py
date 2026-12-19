"""Synthetic coronary-like trees for tests and demos.

The shapes are hand-drawn curves that follow the branching order of a
right-dominant tree. They are not derived from any patient or dataset.
"""

import numpy as np
import pandas as pd

from .preprocessing import COORDINATES

# Control points in mm. A branch starts where its parent ends.
_RCA = {
    1: [(30, 45, 92), (20, 42, 84), (15, 40, 74)],
    2: [(15, 40, 74), (12, 40, 62), (14, 42, 50)],
    3: [(14, 42, 50), (20, 48, 42), (30, 56, 38)],
    4: [(30, 56, 38), (38, 50, 30), (48, 44, 22)],
    16: [(30, 56, 38), (40, 64, 40), (50, 72, 42)],
}
_LCA = {
    5: [(62, 48, 95), (66, 48, 93), (70, 48, 91)],
    6: [(70, 48, 91), (72, 40, 86), (74, 34, 80)],
    7: [(74, 34, 80), (74, 28, 72), (73, 24, 64)],
    8: [(73, 24, 64), (70, 20, 48), (64, 20, 32)],
    9: [(74, 34, 80), (84, 30, 76), (94, 30, 68)],
    10: [(73, 24, 64), (82, 20, 60), (90, 18, 50)],
    11: [(70, 48, 91), (73, 54, 88), (76, 60, 85), (78, 68, 80), (79, 74, 74)],
    17: [(76, 60, 85), (88, 60, 80), (100, 58, 70)],
    12: [(79, 74, 74), (90, 78, 66), (98, 80, 54)],
    13: [(79, 74, 74), (76, 82, 64), (70, 86, 52)],
}
_TREES = {"rca": _RCA, "lca": _LCA}


def synthetic_centerline(artery, spacing=0.8, jitter=0.0, seed=0):
    """Return a ``Px, Py, Pz, label`` table, grouped by segment.

    ``jitter`` is the standard deviation in mm of a random displacement applied to
    the control points, shared by branches that meet at the same point.
    """
    rng = np.random.default_rng(seed)
    moved = {}
    rows, seen = [], set()
    for segment, controls in _TREES[artery].items():
        for point in controls:
            if point not in moved:
                moved[point] = np.array(point, float) + rng.normal(0, jitter, 3)
        for point in _resample([moved[p] for p in controls], spacing):
            key = tuple(np.round(point, 6))
            if key not in seen:
                seen.add(key)
                rows.append([*point, segment])
    table = pd.DataFrame(rows, columns=COORDINATES + ["label"])
    return table.astype({"label": int})


def _resample(controls, spacing):
    """Sample a polyline at about ``spacing`` mm, keeping its control points."""
    points = [controls[0]]
    for start, end in zip(controls[:-1], controls[1:]):
        steps = max(1, int(round(np.linalg.norm(end - start) / spacing)))
        points += [start + (end - start) * t for t in np.linspace(0, 1, steps + 1)[1:]]
    return points


def synthetic_volume(voxel_size=1.0, radius=1.6):
    """Draw both synthetic arteries as tubes in a multi-label volume."""
    points = pd.concat([synthetic_centerline(artery, spacing=0.5) for artery in _TREES])
    volume = np.zeros([int(np.ceil(size / voxel_size)) for size in (112, 98, 104)], np.uint8)
    reach = int(np.ceil(radius / voxel_size))
    offsets = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3), -1).reshape(-1, 3)
    offsets = offsets[np.linalg.norm(offsets, axis=1) * voxel_size <= radius]
    for *center, segment in points.itertuples(index=False):
        voxels = np.floor(np.array(center) / voxel_size).astype(int) + offsets
        volume[tuple(voxels.T)] = segment
    return volume
