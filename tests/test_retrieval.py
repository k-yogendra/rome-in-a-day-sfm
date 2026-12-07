import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.neighbors import NearestNeighbors

from romesfm.retrieval import assign_words, neighbour_pairs, tfidf_matrix, top_k_neighbours, train_vocabulary


def random_bags(n_photos=40, n_words=200, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 60, size=n_photos)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    words = rng.integers(0, n_words, size=offsets[-1])
    return offsets, words, n_words


def counts(offsets, words, n_words):
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    C = sp.csr_matrix((np.ones(len(words)), (rows, words)), shape=(len(offsets) - 1, n_words))
    C.sum_duplicates()
    return C


def test_tfidf_matches_sklearn():
    offsets, words, n_words = random_bags()
    with np.errstate(divide="ignore"):  # sklearn divides by zero for words that occur in no photo
        expected = TfidfTransformer(smooth_idf=False, norm="l2").fit_transform(counts(offsets, words, n_words))
    T = tfidf_matrix(offsets, words, n_words)
    assert sp.issparse(T) and T.shape == expected.shape
    np.testing.assert_allclose(T.toarray(), expected.toarray(), atol=1e-12)


def test_tfidf_rows_have_unit_length_and_empty_photo_is_zero():
    offsets = np.array([0, 3, 3, 5])  # the second photo has no words
    T = tfidf_matrix(offsets, [0, 1, 1, 2, 0], 4).toarray()
    np.testing.assert_allclose(np.linalg.norm(T, axis=1), [1.0, 0.0, 1.0], atol=1e-12)


def test_tfidf_downweights_common_words():
    # word 0 is in every photo, word 1 only in the first
    T = tfidf_matrix([0, 2, 3, 4], [0, 1, 0, 0], 2).toarray()
    assert T[0, 1] > T[0, 0]


def test_top_k_matches_sklearn():
    T = tfidf_matrix(*random_bags(seed=3))
    k = 5
    idx, score = top_k_neighbours(T, k, block=7)  # a small block exercises the blocking
    dist, nb = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(T).kneighbors(T)
    for i in range(T.shape[0]):
        keep = nb[i] != i
        np.testing.assert_allclose(score[i], 1.0 - dist[i][keep][:k], atol=1e-10)
        assert i not in idx[i]
    assert np.all(np.diff(score, axis=1) <= 1e-12)  # best first


def test_neighbour_pairs_are_unique_and_ordered():
    pairs = neighbour_pairs(np.array([[1, 2], [0, 2], [0, 1]]))
    np.testing.assert_array_equal(pairs, [[0, 1], [0, 2], [1, 2]])


def test_vocabulary_separates_clusters():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(8, 16)) * 10
    labels = rng.integers(0, 8, size=2000)
    descriptors = centres[labels] + rng.normal(size=(2000, 16)) * 0.1
    vocabulary = train_vocabulary(descriptors, n_words=8)
    words = assign_words(descriptors, vocabulary)
    # descriptors of one cluster share a word, descriptors of different clusters do not
    for c in range(8):
        assert len(np.unique(words[labels == c])) == 1
    assert len(np.unique(words)) == 8
