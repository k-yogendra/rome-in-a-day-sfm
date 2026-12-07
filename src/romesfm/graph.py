"""The match graph: photos are nodes, geometrically verified pairs are edges.

Everything downstream is a graph question. Query expansion proposes new edges, connected components split the
collection into landmarks, and a maximum spanning tree picks the skeleton each reconstruction is built on.
"""

import collections
import itertools

import numpy as np


class UnionFind:
    """Disjoint sets with path compression and union by size."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, a):
        """Representative of the set that holds a."""
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:  # path compression: point everything on the way at the root
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a, b):
        """Merge the sets of a and b; returns False if they were already one set."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:  # hang the smaller tree under the larger one
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def query_expansion(edges, tested):
    """Propose new candidate pairs among photos that share a verified neighbour.

    If photo j matched both i and k, then i and k probably show the same place too. This is one step of
    ``A @ A`` on the adjacency matrix A of the verified pairs: ``(A @ A)[i, k] > 0`` exactly when i and k have
    a neighbour in common.

    Args:
        edges: (E, 2) verified pairs, in either order.
        tested: set of ``(i, j)`` tuples with i < j that were already checked.

    Returns:
        (M, 2) int64 array of new pairs (i, k) with i < k, sorted, without repeats and without tested pairs.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)

    # 1. neighbours[j] = the set of photos that matched photo j (an edge counts in both directions)
    neighbours = collections.defaultdict(set)
    for a, b in edges.tolist():
        neighbours[a].add(b)
        neighbours[b].add(a)

    # 2. two photos that both matched the same photo are a candidate pair
    new = set()  # a set keeps each pair once, however many neighbours the two share
    for friends in neighbours.values():
        for i, k in itertools.combinations(sorted(friends), 2):  # every two of them, with i < k
            if (i, k) not in tested:  # 3. not checked before
                new.add((i, k))

    # 4. sorted by i, then k, as an (M, 2) array (the reshape gives (0, 2) when nothing is new)
    return np.array(sorted(new), dtype=np.int64).reshape(-1, 2)


def connected_components(n, edges):
    """Label the connected components of an undirected graph, largest first.

    Equivalent to ``scipy.sparse.csgraph.connected_components`` with the labels renumbered by size.

    Args:
        n: number of nodes.
        edges: (E, 2) node pairs.

    Returns:
        (n,) int64 labels. Component 0 is the largest, then 1, 2, ... by decreasing size; ties are ordered by
        their smallest member. An isolated node is a component of size 1.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)

    # 1. join the two ends of every edge
    uf = UnionFind(n)  # every node starts in a set of its own
    for a, b in edges.tolist():
        uf.union(a, b)

    # 2. collect the nodes of each set: members[root] = its nodes, in increasing order
    members = collections.defaultdict(list)
    for i in range(n):
        members[uf.find(i)].append(i)

    # 3. largest set first; equal sizes: the one with the smallest node first (group[0] is its smallest)
    groups = sorted(members.values(), key=lambda group: (-len(group), group[0]))

    # 4. number the sets 0, 1, 2, ... in that order
    labels = np.zeros(n, dtype=np.int64)
    for c, group in enumerate(groups):
        labels[group] = c
    return labels


def maximum_spanning_tree(n, edges, weights):
    """Kruskal's algorithm on descending weights; returns a boolean mask (E,) of the edges kept.

    On a match graph weighted by inlier counts this keeps, for every photo, its strongest links to the rest
    of the component. A disconnected graph gives a spanning forest.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights)
    keep = np.zeros(len(edges), dtype=bool)
    uf = UnionFind(n)
    for e in np.argsort(-weights, kind="stable"):  # strongest edge first
        if uf.union(int(edges[e, 0]), int(edges[e, 1])):  # joins two trees: keep it
            keep[e] = True
    return keep


def skeleton_nodes(n, tree_edges):
    """Interior nodes of a spanning tree (degree two or more).

    Every leaf of the tree is adjacent to an interior node, so the interior nodes form a connected set that
    reaches every photo. Reconstructing them first and attaching the leaves afterwards is the idea behind
    skeletal sets (Snavely et al., 2008).
    """
    tree_edges = np.asarray(tree_edges, dtype=np.int64).reshape(-1, 2)
    degree = np.bincount(tree_edges.ravel(), minlength=n)
    return np.flatnonzero(degree >= 2)
