"""Minimum spanning tree representation of a coronary centerline."""

import networkx as nx
from scipy.spatial import distance_matrix


def build_mst(coords):
    """Connect points with the Euclidean minimum spanning tree (Kruskal).

    Node ``i`` is row ``i`` of ``coords``. The complete graph is built first, so
    memory grows quadratically with the number of points.
    """
    distances = distance_matrix(coords, coords)
    count = len(coords)
    graph = nx.Graph()
    graph.add_nodes_from(range(count))
    for i in range(count):
        graph.add_weighted_edges_from(
            (i, j, distances[i, j]) for j in range(i + 1, count)
        )
    return nx.minimum_spanning_tree(graph)


def bifurcation_nodes(mst):
    """Nodes with more than two neighbors."""
    return [node for node in mst.nodes if mst.degree(node) > 2]


def ostium_node(mst, coords):
    """Leaf with the highest Pz, used as the root of the tree."""
    leaves = [node for node in mst.nodes if mst.degree(node) == 1]
    return max(leaves, key=lambda node: coords[node][2])


def walk_branch(mst, start, previous, stop_at_bifurcation=True):
    """Collect the nodes reached from ``start`` without crossing ``previous``.

    Returns ``(nodes, end)``. With ``stop_at_bifurcation`` the walk ends at the
    first bifurcation, which is included and returned as ``end``; ``end`` is
    ``None`` when the branch finishes first. Otherwise the whole downstream
    subtree is collected.
    """
    visited = {previous}
    stack = [start]
    nodes = []
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        nodes.append(node)
        if stop_at_bifurcation and mst.degree(node) > 2:
            return nodes, node
        stack.extend(n for n in mst.neighbors(node) if n not in visited)
    return nodes, None


def split_at_bifurcations(mst, start=0):
    """Give every stretch between bifurcations its own id, starting at 1."""
    ids = {}
    next_id = 1
    stack = [(start, next_id)]
    while stack:
        node, branch = stack.pop()
        if node in ids:
            continue
        ids[node] = branch
        pending = [n for n in mst.neighbors(node) if n not in ids]
        if mst.degree(node) > 2:
            for neighbor in pending:
                next_id += 1
                stack.append((neighbor, next_id))
        else:
            stack.extend((neighbor, branch) for neighbor in pending)
    return [ids[node] for node in sorted(ids)]
