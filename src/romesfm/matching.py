"""Putative correspondences between two photos.

Two matchers are provided. :func:`match_descriptors` is the accurate one (nearest neighbours on SIFT
descriptors with Lowe's ratio test and a mutual check). :func:`word_matches` is the cheap one used to screen
tens of thousands of candidate pairs: keypoints that fall on the same visual word are taken as a match.
"""

import numpy as np


def _nearest_two(a, b, block=1000):
    """For every row of a: index of the nearest row of b, the distance to it, and the distance to the runner-up."""
    nearest = np.zeros(len(a), dtype=np.int64)
    dist1 = np.zeros(len(a), dtype=np.float32)
    dist2 = np.zeros(len(a), dtype=np.float32)
    b_sq = np.sum(b * b, axis=1)  # |b|^2 of every row of b

    for start in range(0, len(a), block):  # a block of rows at a time: a block x len(b) table of distances
        end = min(start + block, len(a))
        a_blk = a[start:end]
        a_sq = np.sum(a_blk * a_blk, axis=1)

        # all distances at once: |x - y|^2 = |x|^2 + |y|^2 - 2 x.y (one matrix product)
        sq = a_sq[:, None] + b_sq[None, :] - 2 * (a_blk @ b.T)
        dist = np.sqrt(np.maximum(sq, 0))  # rounding can give tiny negatives

        r = np.arange(end - start)
        j = np.argmin(dist, axis=1)  # the nearest (ties: the smallest index)
        nearest[start:end] = j
        dist1[start:end] = dist[r, j]
        dist[r, j] = np.inf  # hide the nearest ...
        dist2[start:end] = dist.min(axis=1)  # ... so the smallest left is the second nearest

    return nearest, dist1, dist2


def match_descriptors(d1, d2, ratio=0.8):
    """Match two sets of descriptors with Lowe's ratio test and a mutual nearest-neighbour check.

    Equivalent to ``cv2.BFMatcher(cv2.NORM_L2)``: ``knnMatch(d1, d2, k=2)`` filtered by the ratio test, plus
    ``match(d2, d1)`` for the mutual check, but built on one BLAS matrix product per block.

    Args:
        d1: (N1, D) descriptors, one row per keypoint.
        d2: (N2, D) descriptors.
        ratio: a match is kept only if its distance is below ``ratio`` times the distance to the runner-up.

    Returns:
        (M, 2) int64 array of index pairs (i, j), sorted by i: row i of d1 matches row j of d2. Fewer than two
        descriptors on either side gives an empty (0, 2) array.
    """
    d1 = np.asarray(d1, dtype=np.float32)  # uint8 would wrap around (3 - 5 = 254)
    d2 = np.asarray(d2, dtype=np.float32)
    if len(d1) < 2 or len(d2) < 2:  # no second nearest: nothing can pass the ratio test
        return np.zeros((0, 2), dtype=np.int64)

    j, dist1, dist2 = _nearest_two(d1, d2)  # d1 -> d2: each i's nearest j, and the two distances
    back, _, _ = _nearest_two(d2, d1)  # d2 -> d1: each j's nearest i

    i = np.arange(len(d1))
    passes_ratio = dist1 < ratio * dist2  # clearly better than the second nearest
    mutual = back[j] == i  # i chose j, and j chose i
    keep = passes_ratio & mutual

    return np.stack([i[keep], j[keep]], axis=1)  # already sorted by i


def word_matches(words1, words2):
    """Match keypoints through their visual words.

    A word that occurs exactly once in each photo gives one match; words that repeat in either photo are
    ambiguous and skipped. This needs no descriptors at all, which makes it fast enough to screen every
    candidate pair of a large collection before the geometric check.

    Args:
        words1: (N1,) visual word id of each keypoint of the first photo.
        words2: (N2,) the same for the second photo.

    Returns:
        (M, 2) int64 array of keypoint index pairs (i, j).
    """
    words1 = np.asarray(words1)
    words2 = np.asarray(words2)
    u1, first1, count1 = np.unique(words1, return_index=True, return_counts=True)
    u2, first2, count2 = np.unique(words2, return_index=True, return_counts=True)
    u1, first1 = u1[count1 == 1], first1[count1 == 1]  # words seen once in photo 1
    u2, first2 = u2[count2 == 1], first2[count2 == 1]  # words seen once in photo 2
    _, in1, in2 = np.intersect1d(u1, u2, assume_unique=True, return_indices=True)
    return np.stack([first1[in1], first2[in2]], axis=1).astype(np.int64)
