"""Reader for centerline text files exported from Materialise Mimics."""

import re
from collections import defaultdict

import pandas as pd

MIMICS_COLUMNS = [
    "Branch ID", "Px", "Py", "Pz", "Tx", "Ty", "Tz", "Nx", "Ny", "Nz",
    "BNx", "BNy", "BNz", "Dfit", "Dmin", "Dmax", "C", "Dh", "Xh", "Scf",
    "Area", "E",
]

_BRANCH_HEADER = re.compile(r"\[New Branch Set\] Branch Segment (\d+):")
_DATA_ROW = re.compile(r"^-?\d+\.\d+")


def _to_float(value):
    try:
        return float(value)
    except ValueError:
        return None


def read_mimics_centerline(path):
    """Parse an export into one row per point.

    Columns hold position (P), tangent (T), normal (N), binormal (BN), diameters,
    curvature (C) and cross-section measures. Points that appear before any
    branch header get branch 0.
    """
    branches = defaultdict(list)
    current = 0
    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            header = _BRANCH_HEADER.match(line)
            if header:
                current = int(header.group(1))
            elif _DATA_ROW.match(line):
                branches[current].append([_to_float(v) for v in line.split()])

    rows = [[branch] + point for branch, points in branches.items() for point in points]
    return pd.DataFrame(rows, columns=MIMICS_COLUMNS)


def centerline_points(table):
    """Keep the unique ``Px, Py, Pz`` points, with a clean 0..n-1 index."""
    return table[["Px", "Py", "Pz"]].drop_duplicates().reset_index(drop=True)
