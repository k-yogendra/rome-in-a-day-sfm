"""Build the match graph of a photo collection.

The steps follow "Building Rome in a Day" (Agarwal et al., 2009):

1. shortlist candidate pairs with bag-of-words retrieval,
2. keep the pairs whose matches agree with a fundamental matrix (geometric verification),
3. expand: photos that share a verified neighbour become new candidates, and are verified in turn.

The functions here are independent of where the matches come from: the caller passes a function that returns
the putative matches of a pair, so the same code serves precomputed visual words and full SIFT matching.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .epipolar import ransac_fundamental
from .graph import query_expansion
from .retrieval import neighbour_pairs, tfidf_matrix, top_k_neighbours


@dataclass
class MatchGraph:
    """Verified pairs of a collection and how they were found."""

    n: int  # number of photos
    edges: np.ndarray  # (E, 2) verified pairs, i < j
    weights: np.ndarray  # (E,) inlier count of each pair
    found_in: np.ndarray  # (E,) 0 for retrieval, r for expansion round r
    matches: dict = field(default_factory=dict)  # (i, j) -> (M, 2) inlier keypoint pairs, if kept
    log: list = field(default_factory=list)  # one line of statistics per stage


def verify_pairs(pairs, putative_matches, min_inliers=20, thresh=2.0, iters=256, workers=8, keep_matches=False):
    """Geometric verification of candidate pairs.

    Args:
        pairs: (M, 2) photo pairs.
        putative_matches: function ``(i, j) -> (x1, x2, index_pairs)`` giving matched pixels (n, 2) of the two
            photos and the keypoint indices (n, 2) behind them.
        min_inliers: a pair is accepted when at least this many matches fit one fundamental matrix.
        thresh: inlier threshold in pixels.
        keep_matches: also return the inlier keypoint pairs of every accepted pair.

    Returns:
        ``(inliers, matches)``: the inlier count (M,) of every pair, and a dict of inlier matches of the
        accepted pairs (empty unless ``keep_matches``).
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

    def check(pair):
        i, j = int(pair[0]), int(pair[1])
        x1, x2, index_pairs = putative_matches(i, j)
        if len(x1) < min_inliers:  # cannot reach the bar: skip the RANSAC
            return 0, None
        _, inliers = ransac_fundamental(x1, x2, thresh=thresh, iters=iters, seed=i * 100_003 + j)
        count = int(inliers.sum())
        return count, index_pairs[inliers] if keep_matches and count >= min_inliers else None

    with ThreadPoolExecutor(max_workers=workers) as pool:  # NumPy releases the GIL inside the SVDs
        results = list(pool.map(check, pairs, chunksize=64))
    counts = np.array([r[0] for r in results], dtype=np.int64)
    matches = {(int(p[0]), int(p[1])): r[1] for p, r in zip(pairs, results, strict=True) if r[1] is not None}
    return counts, matches


def build_match_graph(offsets, words, n_words, putative_matches, top_k=10, rounds=2, max_new=20_000,
                      min_inliers=20, thresh=2.0, iters=256, workers=8, keep_matches=False, log=print):
    """Retrieval, verification and query expansion for a whole collection.

    Args:
        offsets, words, n_words: the visual words of every photo, as taken by :func:`tfidf_matrix`.
        putative_matches: see :func:`verify_pairs`.
        top_k: neighbours shortlisted per photo.
        rounds: query expansion rounds.
        max_new: cap on the candidates verified per expansion round (the most promising first).

    Returns:
        A :class:`MatchGraph`.
    """
    n = len(offsets) - 1
    graph = MatchGraph(n, np.zeros((0, 2), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))

    def say(text):
        graph.log.append(text)
        log(text)

    def verify(candidates, stage):
        start = time.time()
        counts, matches = verify_pairs(candidates, putative_matches, min_inliers, thresh, iters, workers,
                                       keep_matches)
        ok = counts >= min_inliers
        graph.edges = np.concatenate([graph.edges, candidates[ok]])
        graph.weights = np.concatenate([graph.weights, counts[ok]])
        graph.found_in = np.concatenate([graph.found_in, np.full(ok.sum(), stage)])
        graph.matches.update(matches)
        return int(ok.sum()), time.time() - start

    # 1. retrieval: every photo proposes its top_k most similar photos
    start = time.time()
    T = tfidf_matrix(offsets, words, n_words)
    idx, _ = top_k_neighbours(T, min(top_k, n - 1))
    candidates = neighbour_pairs(idx)
    say(f"retrieval: {len(candidates):,} candidate pairs instead of {n * (n - 1) // 2:,} "
        f"({time.time() - start:.1f} s)")

    # 2. geometric verification of the shortlist
    tested = {tuple(p) for p in candidates.tolist()}
    accepted, seconds = verify(candidates, stage=0)
    say(f"verification: {accepted:,} of {len(candidates):,} pairs accepted ({seconds:.1f} s)")

    # 3. query expansion: neighbours of a common photo become candidates
    for r in range(1, rounds + 1):
        new = query_expansion(graph.edges, tested)
        if len(new) > max_new:  # too many to check: prefer pairs of photos that already have many links
            degree = np.bincount(graph.edges.ravel(), minlength=n)
            new = new[np.argsort(-(degree[new[:, 0]] + degree[new[:, 1]]), kind="stable")[:max_new]]
        if len(new) == 0:
            break
        tested.update(tuple(p) for p in new.tolist())
        accepted, seconds = verify(new, stage=r)
        say(f"expansion round {r}: {accepted:,} of {len(new):,} new pairs accepted ({seconds:.1f} s)")

    order = np.lexsort((graph.edges[:, 1], graph.edges[:, 0]))
    graph.edges, graph.weights, graph.found_in = graph.edges[order], graph.weights[order], graph.found_in[order]
    return graph


def component_purity(labels, places):
    """Share of photos whose component is dominated by their own place, over components of 2 or more photos."""
    labels = np.asarray(labels)
    agree = total = 0
    for c in np.flatnonzero(np.bincount(labels) >= 2):
        members = places[labels == c]
        _, counts = np.unique(members, return_counts=True)
        agree += counts.max()
        total += len(members)
    return agree / max(total, 1)
