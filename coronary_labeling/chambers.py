"""Distances from centerline points to the heart chambers and ventricular apices.

Chamber masks come from the ``heartchambers_highres`` task of TotalSegmentator,
stored as one NIfTI file per chamber.
"""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, KDTree

from .preprocessing import COORDINATES, load_nifti, voxels_to_points

CHAMBERS = [
    "heart_ventricle_right",
    "heart_ventricle_left",
    "heart_atrium_right",
    "heart_atrium_left",
]


def load_chambers(folder):
    """Return ``{chamber: points in mm}`` for the four chamber masks in a folder."""
    return {
        name: voxels_to_points(*load_nifti(Path(folder) / f"{name}.nii.gz"))
        for name in CHAMBERS
    }


def estimate_apex(points):
    """Lowest convex-hull vertex, ordered by Pz, then Py, then Px."""
    hull = points[ConvexHull(points).vertices]
    return hull[np.lexsort((hull[:, 0], hull[:, 1], hull[:, 2]))][0]


def add_chamber_distances(df, chambers):
    """Add distances to each chamber and to both ventricular apices (mm)."""
    result = df.copy()
    coords = result[COORDINATES].to_numpy(dtype=float)
    for name, points in chambers.items():
        result[f"dist_to_{name}"] = KDTree(points).query(coords)[0]
    for side in ("right", "left"):
        apex = estimate_apex(chambers[f"heart_ventricle_{side}"])
        result[f"dist_to_apex_ventricle_{side}"] = np.linalg.norm(coords - apex, axis=1)
    return result
