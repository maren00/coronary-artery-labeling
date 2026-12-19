"""Rule-based segment labeling on the centerline tree.

The tree is traversed from the ostium and segments are assigned between
bifurcations. At each bifurcation a set of rules decides which child is which:

* :class:`AxisRules` compares image axes, so it assumes a standard heart position.
* :class:`ChamberRules` compares distances to the heart chambers and apices.

Input centerlines must contain only the standard segments (no tertiary branches)
and bifurcations with exactly two children.
"""

import networkx as nx
import numpy as np

from .graph import bifurcation_nodes, build_mst, ostium_node, walk_branch
from .preprocessing import COORDINATES


class AxisRules:
    """Choose branches by comparing Px, Py or Pz."""

    ramus_max_hops = None  # the first LCx side branch is always the ramus
    split_lad_without_d2 = False

    def __init__(self, df):
        self.df = df

    def _lowest_highest(self, children, column):
        values = {child: self.df.at[child, column] for child in children}
        return min(values, key=values.get), max(values, key=values.get)

    def right_bifurcation(self, children):
        """Return ``(R-PDA, R-PLB)``: the PDA descends."""
        pda, _ = self._lowest_highest(children, "Pz")
        return pda, _other(children, pda)

    def left_main(self, children):
        """Return ``(LAD, LCx)``: the LAD is more anterior."""
        return self._lowest_highest(children, "Py")

    def lad_bifurcation(self, children):
        """Return ``(LAD continuation, diagonal)``: the LAD descends."""
        return self._lowest_highest(children, "Pz")

    def first_lcx_bifurcation(self, children):
        """Return ``(ramus, LCx continuation)``: the ramus is more lateral."""
        lowest, highest = self._lowest_highest(children, "Px")
        return highest, lowest

    def second_lcx_bifurcation(self, children):
        """Return ``(OM1, LCx)``: the marginal branch is more lateral."""
        lowest, highest = self._lowest_highest(children, "Px")
        return highest, lowest


class ChamberRules:
    """Choose branches by comparing distances to chambers and apices."""

    ramus_max_hops = 10  # a later side branch is not a ramus intermedius
    split_lad_without_d2 = True

    def __init__(self, df):
        self.df = df

    def _closest(self, children, structure):
        return min(children, key=lambda child: self.df.at[child, f"dist_to_{structure}"])

    def right_bifurcation(self, children):
        """Return ``(R-PDA, R-PLB)``: the PDA is closer to the right apex."""
        first, second = children
        column = "dist_to_apex_ventricle_right"
        if self.df.at[first, column] < self.df.at[second, column]:
            return first, second
        return second, first

    def left_main(self, children):
        """Return ``(LAD, LCx)``.

        The child closer to the right ventricle is taken as the LCx. This is the
        rule used in the experiments. Anatomically the LAD is expected to be the
        closer one, so check this decision before applying it to other data.
        """
        lcx = self._closest(children, "heart_ventricle_right")
        return _other(children, lcx), lcx

    def lad_bifurcation(self, children):
        """Return ``(LAD continuation, diagonal)``."""
        lad = self._closest(children, "heart_ventricle_right")
        return lad, _other(children, lad)

    def first_lcx_bifurcation(self, children):
        """Return ``(ramus candidate, LCx continuation)``."""
        def score(child):
            return (
                self.df.at[child, "dist_to_heart_ventricle_right"]
                + self.df.at[child, "dist_to_heart_ventricle_left"]
                - self.df.at[child, "dist_to_heart_atrium_left"]
            )

        ramus = min(children, key=score)
        rest = [child for child in children if child != ramus]
        return ramus, self._closest(rest, "heart_atrium_left")

    def second_lcx_bifurcation(self, children):
        """Return ``(OM1, LCx)``."""
        lcx = self._closest(children, "heart_atrium_left")
        rest = [child for child in children if child != lcx]
        return self._closest(rest, "apex_ventricle_left"), lcx


def label_rca(df, rules=AxisRules, mst=None):
    """Label right coronary points with segments 1, 2, 3, 4 and 16.

    The path from the ostium to the first bifurcation is cut into three equal
    parts (proximal, medial, distal). The result is in the ``Branch ID`` column.
    """
    df, mst, rules = _prepare(df, rules, mst)
    labels = np.zeros(len(df), dtype=int)

    path = _path_to_first_bifurcation(mst, df)
    third, two_thirds = len(path) // 3, 2 * len(path) // 3
    labels[path[:third]] = 1
    labels[path[third:two_thirds]] = 2
    labels[path[two_thirds:]] = 3

    split = path[-1]
    pda, plb = rules.right_bifurcation(_two_children(mst, split, path))
    _fill(mst, labels, pda, split, 4)
    _fill(mst, labels, plb, split, 16)

    df["Branch ID"] = labels
    return df


def label_lca(df, rules=AxisRules, mst=None):
    """Label left coronary points with segments 5 to 13 and 17.

    Segment 14 (OM2) is not assigned: everything after the second LCx bifurcation
    stays in segment 12 or 13. Points the rules cannot place keep label 0.
    """
    df, mst, rules = _prepare(df, rules, mst)
    labels = np.zeros(len(df), dtype=int)

    left_main = _path_to_first_bifurcation(mst, df)
    labels[left_main] = 5
    split = left_main[-1]
    lad, lcx = rules.left_main(_two_children(mst, split, left_main))
    _label_lad(mst, rules, labels, lad, split)
    _label_lcx(mst, rules, labels, lcx, split)

    df["Branch ID"] = labels
    return df


def _label_lad(mst, rules, labels, start, previous):
    proximal, first_split = walk_branch(mst, start, previous)
    if first_split is None:
        raise ValueError("No bifurcation found after segment 6.")
    labels[proximal] = 6
    labels[first_split] = 9
    medial_start, d1 = rules.lad_bifurcation(
        _two_children(mst, first_split, proximal + [previous])
    )

    medial, second_split = walk_branch(mst, medial_start, first_split)
    labels[medial] = 7
    _fill(mst, labels, d1, first_split, 9)

    if second_split is None:
        if not rules.split_lad_without_d2:
            raise ValueError("No bifurcation found after segment 7.")
        labels[medial[len(medial) // 2:]] = 8
        return

    labels[second_split] = 8
    distal, d2 = rules.lad_bifurcation(
        _two_children(mst, second_split, medial + [first_split])
    )
    _fill(mst, labels, distal, second_split, 8)
    _fill(mst, labels, d2, second_split, 10)


def _label_lcx(mst, rules, labels, start, previous):
    proximal, first_split = walk_branch(mst, start, previous)
    if first_split is None:
        raise ValueError("No bifurcation found on segment 11.")
    labels[proximal] = 11

    side, onward = rules.first_lcx_bifurcation(
        _children(mst, first_split, proximal + [previous])
    )
    if rules.ramus_max_hops is None or (
        nx.shortest_path_length(mst, start, side) < rules.ramus_max_hops
    ):
        _fill(mst, labels, side, first_split, 17)
    else:
        onward = side  # too far from the left main: no ramus in this tree

    continuation, second_split = walk_branch(mst, onward, first_split)
    if second_split is None:
        raise ValueError("No second bifurcation found on segment 11.")
    labels[continuation] = 11

    marginal, distal = rules.second_lcx_bifurcation(
        _children(mst, second_split, continuation + [first_split])
    )
    _fill(mst, labels, marginal, second_split, 12)
    _fill(mst, labels, distal, second_split, 13)


def _prepare(df, rules, mst):
    df = df.reset_index(drop=True)
    if mst is None:
        mst = build_mst(df[COORDINATES].to_numpy(dtype=float))
    return df, mst, rules(df)


def _path_to_first_bifurcation(mst, df):
    if not bifurcation_nodes(mst):
        raise ValueError("The centerline has no bifurcation.")
    root = ostium_node(mst, df[COORDINATES].to_numpy(dtype=float))
    path, _ = walk_branch(mst, root, previous=None)
    return path


def _children(mst, node, visited):
    return [n for n in mst.neighbors(node) if n not in visited]


def _two_children(mst, node, visited):
    children = _children(mst, node, visited)
    if len(children) != 2:
        raise ValueError(f"Expected two branches at node {node}, found {len(children)}.")
    return children


def _other(children, chosen):
    return next(child for child in children if child != chosen)


def _fill(mst, labels, start, previous, segment):
    nodes, _ = walk_branch(mst, start, previous, stop_at_bifurcation=False)
    labels[nodes] = segment
