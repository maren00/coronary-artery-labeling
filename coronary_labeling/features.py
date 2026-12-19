"""Per-point features for the machine learning models."""

import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .graph import build_mst, ostium_node
from .preprocessing import COORDINATES

CASE_KEYS = ["case", "condition"]
_CASE_FILE = re.compile(r"df_(rca|lca)_([nd])(\d+)\.csv$")
_CONDITIONS = {"n": "Normal", "d": "Diseased"}

# Row position of the point inside its case. Centerline tables are written one
# segment after another, so this number follows the reference labels and would not
# be available for an unlabeled tree. It inflated the first reported accuracies.
ORDER_DEPENDENT_FEATURE = "node"

GRAPH_FEATURES = COORDINATES + [
    "visit_order", "node", "distance_to_origin", "num_neighbors",
    "path_length_to_root", "geodesic_distance_to_root",
]


def feature_columns(kind="graph", include_node_index=True):
    """Feature names for ``kind`` in ``{"coordinates", "graph"}``.

    ``include_node_index=False`` drops :data:`ORDER_DEPENDENT_FEATURE`.
    """
    if kind == "coordinates":
        return list(COORDINATES)
    if kind != "graph":
        raise ValueError(f"Unknown feature set: {kind}")
    return [
        name for name in GRAPH_FEATURES
        if include_node_index or name != ORDER_DEPENDENT_FEATURE
    ]


def load_cases(folder, artery):
    """Load every ``df_<artery>_<n|d><number>.csv`` table into one DataFrame.

    Cases are read in numeric order, Normal before Diseased. The train/test split
    depends on this order, and it is the one that reproduces the reported split.
    """
    tables = []
    for condition in _CONDITIONS:
        matches = map(_CASE_FILE.search, (str(p) for p in Path(folder).glob(f"df_{artery}_{condition}*.csv")))
        for match in sorted(filter(None, matches), key=lambda m: int(m.group(3))):
            table = pd.read_csv(match.string)
            table["case"] = int(match.group(3))
            table["condition"] = _CONDITIONS[condition]
            tables.append(table)
    if not tables:
        raise FileNotFoundError(f"No {artery} centerline tables in {folder}")
    return pd.concat(tables, ignore_index=True)


def shuffle_rows(df, seed=0):
    """Shuffle the points inside each case, keeping the order of the cases.

    This removes the label information carried by the row order, both from the node
    index and from the order in which sibling branches are visited.
    """
    cases = [
        case.sample(frac=1, random_state=seed + number)
        for number, (_, case) in enumerate(df.groupby(CASE_KEYS, sort=False))
    ]
    return pd.concat(cases, ignore_index=True)


def graph_features(coords):
    """Topological and distance features of one tree, one row per point.

    The root is the leaf with the highest Pz and points are visited depth first.
    """
    coords = np.asarray(coords, dtype=float)
    mst = build_mst(coords)
    root = ostium_node(mst, coords)
    return _tree_features(
        mst, root,
        order=list(nx.dfs_tree(mst, root)),
        distance_to_origin=np.linalg.norm(coords, axis=1),
    )


def transition_graph_features(coords):
    """Variant used for transition detection.

    The root is the highest point, the visit is breadth first and
    ``distance_to_origin`` is measured from the root instead of (0, 0, 0).
    """
    coords = np.asarray(coords, dtype=float)
    mst = build_mst(coords)
    root = int(coords[:, 2].argmax())
    return _tree_features(
        mst, root,
        order=list(nx.bfs_tree(mst, root)),
        distance_to_origin=np.linalg.norm(coords - coords[root], axis=1),
    )


def _tree_features(mst, root, order, distance_to_origin):
    hops = nx.single_source_shortest_path_length(mst, root)
    geodesic = nx.single_source_dijkstra_path_length(mst, root, weight="weight")
    rank = {node: position for position, node in enumerate(order)}
    nodes = range(len(distance_to_origin))
    return pd.DataFrame({
        "visit_order": [rank[n] for n in nodes],
        "node": list(nodes),
        "distance_to_origin": distance_to_origin,
        "num_neighbors": [mst.degree(n) for n in nodes],
        "path_length_to_root": [hops[n] for n in nodes],
        "geodesic_distance_to_root": [geodesic[n] for n in nodes],
    })


def add_graph_features(df, extractor=graph_features):
    """Append graph features to a multi-case table, computed case by case."""
    parts = []
    for _, group in df.groupby(CASE_KEYS):
        features = extractor(group[COORDINATES].to_numpy(dtype=float))
        features.index = group.index
        parts.append(group.join(features))
    return pd.concat(parts).sort_index()


def add_transition_labels(df):
    """Number the rows where the segment label changes, per case; 0 elsewhere.

    The first change of every case is left as 0, as in the reported experiments.
    """
    result = df.copy()
    result["label_change"] = 0
    for _, group in result.groupby(CASE_KEYS):
        changes = group.index[group["label"].diff().fillna(0) != 0]
        result.loc[changes[1:], "label_change"] = np.arange(1, len(changes[1:]) + 1)
    return result
