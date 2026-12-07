"""Homographies, and the test that tells a pure rotation from a real change of viewpoint.

A homography explains the matches between two photos when the camera only turned or the scene is flat. Such a
pair has no parallax and cannot fix depth, so the reconstruction must not start from it.
"""

import numpy as np

from .camera import hartley_normalize, to_homogeneous
from .epipolar import ransac_fundamental


def homography_dlt(x1, x2):
    """Homography H with ``x2 ~ H x1`` from 4 or more matches, by the normalised direct linear transform.

    Equivalent to ``cv2.findHomography(x1, x2, 0)`` (all points, no RANSAC).

    Args:
        x1, x2: (N, 2) matched pixels, N >= 4.

    Returns:
        (3, 3) float64 H, scaled so that ``H[2, 2] = 1``.

    Raises:
        ValueError: when the matches do not determine a proper homography. That is the case with fewer than
            4 matches, when more than one H fits (points on a line in both photos), or when the only H that
            fits is singular (the points of one photo are degenerate and those of the other are not).
    """
    x1 = np.asarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1, 2)
    N = len(x1)
    if N < 4 or len(x2) != N:
        raise ValueError(f"a homography needs 4 or more matches, got {N} and {len(x2)} points")

    # 1. normalise both sets of points (centre at the origin, mean distance sqrt(2)): keeps A well balanced
    p1, T1 = hartley_normalize(x1)
    p2, T2 = hartley_normalize(x2)
    x, y = p1[:, 0], p1[:, 1]  # a point in photo 1 ...
    u, v = p2[:, 0], p2[:, 1]  # ... and its match in photo 2

    # 2. two equations per match, A h = 0, where h holds the 9 entries of H row by row:
    #    h1 x + h2 y + h3 - u (h7 x + h8 y + h9) = 0   and   h4 x + h5 y + h6 - v (h7 x + h8 y + h9) = 0
    zero, one = np.zeros(N), np.ones(N)
    rows_u = np.stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u], axis=1)
    rows_v = np.stack([zero, zero, zero, x, y, one, -v * x, -v * y, -v], axis=1)
    A = np.concatenate([rows_u, rows_v])  # (2N, 9)

    # 3. solve with the SVD: the unit h that makes |A h| smallest is the last row of Vt
    _, S, Vt = np.linalg.svd(A)  # S: the singular values, largest first
    if S[7] < 1e-10 * S[0]:  # fewer than 8 independent equations: h is not pinned down
        raise ValueError("more than one homography fits these matches (points on one line?)")
    H_norm = Vt[-1].reshape(3, 3)  # H between the normalised points
    if abs(np.linalg.det(H_norm)) < 1e-10:  # det 0: H flattens the plane onto a line or a point
        raise ValueError("the only homography that fits these matches is singular")

    # 4. back to pixels: p1 = T1 x1 and p2 = T2 x2, so x2 ~ inv(T2) H_norm T1 x1
    H = np.linalg.inv(T2) @ H_norm @ T1
    return H / H[2, 2]


def transfer_error(H, x1, x2):
    """Distance in pixels between each x2 and the point H sends its x1 to."""
    p = to_homogeneous(x1) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):  # a point sent to infinity is simply an outlier
        mapped = p[:, :2] / p[:, 2:]
    return np.nan_to_num(np.linalg.norm(mapped - x2, axis=1), nan=np.inf)


def ransac_homography(x1, x2, thresh=2.0, iters=500, seed=0):
    """Robust homography with RANSAC.

    Returns:
        ``(H, inliers)``; H is None and no match is an inlier when every sample was degenerate.
    """
    x1 = np.asarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1, 2)
    N = len(x1)

    # 1. fit 4 random matches, count the matches that agree, keep the best
    rng = np.random.default_rng(seed)
    H = None
    inliers = np.zeros(N, dtype=bool)
    for _ in range(iters):
        sample = rng.choice(N, 4, replace=False)  # 4 different matches
        try:
            H_sample = homography_dlt(x1[sample], x2[sample])
        except ValueError:
            continue  # a degenerate sample: try the next one
        sample_inliers = transfer_error(H_sample, x1, x2) < thresh
        if H is None or sample_inliers.sum() > inliers.sum():
            H, inliers = H_sample, sample_inliers

    # 2. refit H on all the inliers of the best sample (more matches average out the noise)
    if H is not None:
        try:
            H = homography_dlt(x1[inliers], x2[inliers])
            inliers = transfer_error(H, x1, x2) < thresh
        except ValueError:
            pass  # the inliers do not fix one H: keep the best sample's H
    return H, inliers


def homography_ratio(x1, x2, thresh=2.0, iters=500, seed=0):
    """How much of a two-view match set is explained by a single homography?

    A homography and a fundamental matrix are fitted to the same matches with RANSAC and their inlier counts
    are compared. A ratio near 1 means the camera only rotated or the scene is planar, so the pair carries no
    reliable depth; a low ratio means real parallax.

    Args:
        x1, x2: (N, 2) matched pixels, N >= 8.
        thresh: inlier threshold in pixels, used for both models.
        iters: RANSAC samples per model.
        seed: seed of the samplers.

    Returns:
        ``(ratio, H, inliers_H, inliers_F)`` with ``ratio = #inliers_H / max(#inliers_F, 1)``.
    """
    H, inliers_H = ransac_homography(x1, x2, thresh=thresh, iters=iters, seed=seed)
    _, inliers_F = ransac_fundamental(x1, x2, thresh=thresh, iters=iters, seed=seed)
    ratio = inliers_H.sum() / max(inliers_F.sum(), 1)
    return float(ratio), H, inliers_H, inliers_F
