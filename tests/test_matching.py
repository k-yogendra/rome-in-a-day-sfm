import cv2
import numpy as np

from romesfm.matching import match_descriptors, word_matches


def opencv_matches(d1, d2, ratio):
    """Reference: OpenCV's brute-force matcher with the ratio test and a mutual check."""
    bf = cv2.BFMatcher(cv2.NORM_L2)
    back = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}
    pairs = [(a.queryIdx, a.trainIdx) for a, b in bf.knnMatch(d1, d2, k=2)
             if a.distance < ratio * b.distance and back[a.trainIdx] == a.queryIdx]
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def descriptor_pair(n1=300, n2=280, n_shared=150, seed=0):
    rng = np.random.default_rng(seed)
    d1 = rng.random((n1, 128), dtype=np.float32)
    d2 = rng.random((n2, 128), dtype=np.float32)
    shared = rng.permutation(n2)[:n_shared]
    d2[shared] = d1[:n_shared] + 0.01 * rng.standard_normal((n_shared, 128)).astype(np.float32)
    return d1, d2, shared


def test_matches_opencv():
    d1, d2, _ = descriptor_pair()
    for ratio in (0.6, 0.8, 0.95):
        np.testing.assert_array_equal(match_descriptors(d1, d2, ratio), opencv_matches(d1, d2, ratio))


def test_finds_the_planted_matches():
    d1, d2, shared = descriptor_pair()
    matches = match_descriptors(d1, d2)
    np.testing.assert_array_equal(matches[:, 0], np.arange(len(shared)))
    np.testing.assert_array_equal(matches[:, 1], shared)


def test_accepts_uint8_without_overflow():
    rng = np.random.default_rng(1)
    d1 = rng.integers(0, 255, size=(50, 128), dtype=np.uint8)
    d2 = d1[::-1].copy()
    matches = match_descriptors(d1, d2)
    np.testing.assert_array_equal(matches[:, 1], 49 - matches[:, 0])
    assert len(matches) == 50


def test_too_few_descriptors_gives_no_matches():
    d = np.ones((1, 128), dtype=np.float32)
    assert match_descriptors(d, np.ones((10, 128), np.float32)).shape == (0, 2)
    assert match_descriptors(np.zeros((0, 128)), d).shape == (0, 2)


def test_word_matches_skip_ambiguous_words():
    #           kp:   0  1  2  3  4
    words1 = np.array([5, 7, 7, 9, 2])  # word 7 repeats in photo 1
    words2 = np.array([9, 5, 2, 2, 7])  # word 2 repeats in photo 2
    matches = word_matches(words1, words2)
    assert sorted(map(tuple, matches.tolist())) == [(0, 1), (3, 0)]
