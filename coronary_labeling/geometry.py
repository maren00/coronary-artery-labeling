"""Bifurcation-angle analysis of centerlines with tangent vectors.

First strategy explored. It finds bifurcations but depends on the order in which
points are stored, so it was replaced by the graph-based methods.
"""

import numpy as np

TANGENT = ["Tx", "Ty", "Tz"]

RCA_PAIRS = [(3, 4), (3, 16), (4, 16)]
LCA_PAIRS = [(5, 6), (5, 11), (6, 9), (7, 10), (11, 12), (13, 14)]


def angle_between(first, second):
    """Angle between two vectors, in degrees."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def bifurcation_angles(table, pairs):
    """Angle between the first tangents of each pair of branches.

    Returns ``{(a, b): degrees}``, with NaN when a branch is missing.
    """
    angles = {}
    for a, b in pairs:
        first = table.loc[table["Branch ID"] == a, TANGENT].to_numpy()
        second = table.loc[table["Branch ID"] == b, TANGENT].to_numpy()
        found = len(first) and len(second)
        angles[(a, b)] = angle_between(first[0], second[0]) if found else np.nan
    return angles


def split_by_tangent_angle(table, threshold=35.0):
    """Start a new branch where consecutive tangents differ by over ``threshold``.

    Ids advance by two at each change: one id is reserved for the sibling branch,
    which a sequential scan cannot assign. This is the main limitation of the
    method.
    """
    tangents = table[TANGENT].to_numpy()
    branch = 0
    ids = [branch]
    for previous, current in zip(tangents[:-1], tangents[1:]):
        if angle_between(previous, current) > threshold:
            branch += 2
        ids.append(branch)
    result = table.copy()
    result["Branch ID"] = ids
    return result
