import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components as scipy_components
from scipy.sparse.csgraph import minimum_spanning_tree

from romesfm.graph import UnionFind, connected_components, maximum_spanning_tree, query_expansion, skeleton_nodes


def random_graph(n=60, n_edges=70, seed=0):
    rng = np.random.default_rng(seed)
    edges = rng.integers(0, n, size=(n_edges, 2))
    return n, edges[edges[:, 0] != edges[:, 1]]


def test_union_find():
    uf = UnionFind(5)
    assert uf.union(0, 1) and uf.union(3, 4)
    assert not uf.union(1, 0)  # already together
    assert uf.find(0) == uf.find(1) and uf.find(3) == uf.find(4)
    assert uf.find(2) not in (uf.find(0), uf.find(3))


def test_components_match_scipy():
    n, edges = random_graph()
    labels = connected_components(n, edges)
    A = sp.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    n_expected, expected = scipy_components(A, directed=False)
    assert labels.max() + 1 == n_expected
    # the same partition: two nodes share a label here exactly when they do in scipy
    np.testing.assert_array_equal(labels[:, None] == labels[None, :], expected[:, None] == expected[None, :])


def test_components_are_ordered_by_size_then_smallest_member():
    labels = connected_components(7, [[5, 6], [1, 2], [2, 3]])
    np.testing.assert_array_equal(labels, [2, 0, 0, 0, 3, 1, 1])


def test_components_without_edges():
    np.testing.assert_array_equal(connected_components(3, np.zeros((0, 2))), [0, 1, 2])


def test_query_expansion_matches_adjacency_squared():
    n, edges = random_graph(seed=2)
    tested = {tuple(sorted(e)) for e in edges.tolist()}
    new = query_expansion(edges, tested)
    A = np.zeros((n, n), dtype=int)
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
    two_steps = np.argwhere(np.triu(A @ A, k=1) > 0)
    expected = sorted(tuple(p) for p in two_steps.tolist() if tuple(p) not in tested)
    assert [tuple(p) for p in new.tolist()] == expected


def test_query_expansion_small_example():
    # 0 - 1 - 2 and 1 - 3: the neighbours of 1 are candidates for each other
    new = query_expansion([[0, 1], [2, 1], [1, 3]], tested={(0, 1), (1, 2), (1, 3), (0, 2)})
    np.testing.assert_array_equal(new, [[0, 3], [2, 3]])
    assert query_expansion(np.zeros((0, 2)), set()).shape == (0, 2)


def test_maximum_spanning_tree_matches_scipy():
    n, edges = random_graph(seed=4)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    weights = np.random.default_rng(4).integers(1, 1000, size=len(edges)).astype(float)
    keep = maximum_spanning_tree(n, edges, weights)
    # scipy only has a minimum spanning tree: negate the weights
    A = sp.csr_matrix((-weights, (edges[:, 0], edges[:, 1])), shape=(n, n))
    assert np.isclose(weights[keep].sum(), -minimum_spanning_tree(A).sum())
    assert keep.sum() == n - (connected_components(n, edges).max() + 1)  # a forest: n minus the components


def test_skeleton_nodes_are_the_interior_of_the_tree():
    # a path 0 - 1 - 2 - 3 with a leaf 4 hanging off node 1
    np.testing.assert_array_equal(skeleton_nodes(5, [[0, 1], [1, 2], [2, 3], [1, 4]]), [1, 2])
