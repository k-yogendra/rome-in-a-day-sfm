"""Image retrieval with visual words: which photos are worth comparing at all?

Matching every photo against every other is quadratic (40 million pairs for 9,000 photos). Instead each photo is
summarised as a bag of visual words, weighted with TF-IDF, and only its most similar photos are shortlisted
(Sivic and Zisserman, "Video Google", 2003).
"""

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans


def tfidf_matrix(offsets, words, n_words):
    """Bag-of-words matrix with TF-IDF weights and unit-length rows.

    Equivalent to ``sklearn.feature_extraction.text.TfidfTransformer(smooth_idf=False, norm="l2")`` applied to
    the word counts.

    Args:
        offsets: (N + 1,) ints; the words of photo i are ``words[offsets[i]:offsets[i + 1]]``.
        words: (P,) visual word ids in ``[0, n_words)``.
        n_words: vocabulary size.

    Returns:
        scipy CSR matrix (N, n_words), float64. ``T[i, w] = tf * idf`` with tf the count of word w in photo i
        and ``idf = ln(N / n_w) + 1``, n_w being the number of photos that contain w. Rows are L2-normalised;
        a photo without words stays a row of zeros.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    words = np.asarray(words, dtype=np.int64)
    N = len(offsets) - 1  # number of photos

    # 1. tf: the count matrix C, C[i, w] = how often word w occurs in photo i
    rows = np.repeat(np.arange(N), np.diff(offsets))  # the photo each keypoint belongs to
    ones = np.ones(len(words))  # every keypoint counts once
    C = sp.csr_matrix((ones, (rows, words)), shape=(N, n_words))
    C.sum_duplicates()  # the same (photo, word) twice -> one entry holding the count 2

    # 2. idf = ln(N / n_w) + 1, with n_w = the number of PHOTOS that contain word w
    n_w = np.asarray((C > 0).sum(axis=0)).ravel()  # count photos, not occurrences
    idf = np.zeros(n_words)  # a word in no photo keeps 0 (its column is all zeros anyway)
    used = n_w > 0
    idf[used] = np.log(N / n_w[used]) + 1

    # 3. tf * idf: multiply column w by idf[w]
    T = C @ sp.diags(idf)

    # 4. make every row length 1 (a photo with no words stays a row of zeros)
    lengths = np.sqrt(np.asarray(T.multiply(T).sum(axis=1)).ravel())
    scale = np.zeros(N)
    scale[lengths > 0] = 1.0 / lengths[lengths > 0]
    T = sp.diags(scale) @ T

    return sp.csr_matrix(T, dtype=np.float64)


def top_k_neighbours(T, k, block=1000):
    """For every photo, the k most similar other photos by cosine similarity, best first.

    Equivalent to a brute-force ``sklearn.neighbors.NearestNeighbors(metric="cosine")`` query with the photo
    itself removed. Rows of T have unit length, so the cosine similarity is simply ``T @ T.T``; it is computed
    in blocks of rows to keep the dense similarity table small.

    Args:
        T: (N, W) sparse matrix with unit-length rows, from :func:`tfidf_matrix`.
        k: number of neighbours, k < N.
        block: rows per block.

    Returns:
        ``(idx, score)``: idx (N, k) int64 holds the neighbours of each photo, score (N, k) float64 their
        similarities in decreasing order.
    """
    T = sp.csr_matrix(T, dtype=np.float64)  # float64 scores, whatever came in
    N = T.shape[0]
    idx = np.zeros((N, k), dtype=np.int64)
    score = np.zeros((N, k), dtype=np.float64)

    for start in range(0, N, block):
        end = min(start + block, N)

        # 1. cosine similarity of photos start .. end-1 with every photo (rows have length 1)
        S = (T[start:end] @ T.T).toarray()

        # 2. a photo is never its own neighbour: row r of the block is photo start + r
        r = np.arange(end - start)
        S[r, start + r] = -np.inf

        # 3. the k most similar photos of each row, best first
        best = np.argsort(-S, axis=1, kind="stable")[:, :k]  # sort by -S = largest first
        idx[start:end] = best
        score[start:end] = np.take_along_axis(S, best, axis=1)  # the similarity at each chosen column

    return idx, score


def neighbour_pairs(idx):
    """Turn a neighbour table (N, k) into unique candidate pairs (M, 2) with i < j, sorted."""
    idx = np.asarray(idx, dtype=np.int64)
    i = np.repeat(np.arange(len(idx)), idx.shape[1])
    j = idx.ravel()
    pairs = np.stack([np.minimum(i, j), np.maximum(i, j)], axis=1)
    return np.unique(pairs, axis=0)


def train_vocabulary(descriptors, n_words=4096, max_samples=200_000, seed=0):
    """Cluster descriptors into visual words with mini-batch k-means; returns the (n_words, D) centres."""
    descriptors = np.asarray(descriptors, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if len(descriptors) > max_samples:
        descriptors = descriptors[rng.choice(len(descriptors), max_samples, replace=False)]
    n_words = min(n_words, max(len(descriptors) // 20, 8))  # keep about 20 samples or more per word
    kmeans = MiniBatchKMeans(n_clusters=n_words, batch_size=8192, n_init=1, max_iter=30, random_state=seed)
    kmeans.fit(descriptors)
    return kmeans.cluster_centers_.astype(np.float32)


def assign_words(descriptors, vocabulary, block=4096):
    """Id of the nearest visual word for every descriptor (Euclidean distance), computed in blocks."""
    descriptors = np.asarray(descriptors, dtype=np.float32)
    vocabulary = np.asarray(vocabulary, dtype=np.float32)
    v_sq = np.sum(vocabulary * vocabulary, axis=1)
    words = np.zeros(len(descriptors), dtype=np.int64)
    for start in range(0, len(descriptors), block):
        d = descriptors[start:start + block]
        # |d - v|^2 = |d|^2 + |v|^2 - 2 d.v, and |d|^2 does not change which word is nearest
        words[start:start + block] = np.argmin(v_sq[None, :] - 2 * (d @ vocabulary.T), axis=1)
    return words
