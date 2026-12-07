"""Similarity alignment of two point sets.

A reconstruction from photos alone has an arbitrary position, orientation and scale. To compare it with a
reference, or to merge two reconstructions that share cameras, one is mapped onto the other with a similarity
transform.
"""

import numpy as np

from .camera import nearest_rotation


def umeyama(X, Y):
    """Least-squares similarity transform from X to Y (Umeyama, 1991).

    Equivalent to ``skimage.transform.SimilarityTransform(dimensionality=3).estimate(X, Y)``.

    Args:
        X, Y: (N, 3) corresponding points, N >= 3.

    Returns:
        ``(s, R, t)`` minimising ``sum_i |Y_i - (s R X_i + t)|^2``: scale s (float), rotation R (3, 3) with
        determinant +1 and translation t (3,).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = len(X)

    # 1. centre both sets: the best fit sends the centroid of X to the centroid of Y
    mean_X = X.mean(axis=0)
    mean_Y = Y.mean(axis=0)
    Xc = X - mean_X
    Yc = Y - mean_Y

    # 2. the cross-covariance (1/N) sum of y_i x_i^T, a 3x3 matrix
    C = Yc.T @ Xc / N

    # 3. its SVD, C = U diag(D) Vt
    U, D, Vt = np.linalg.svd(C)

    # 4. the rotation U S Vt; S flips the last direction when U Vt would be a mirror image (det -1)
    S = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2] = -1
    R = U @ np.diag(S) @ Vt

    # 5. the scale: how far Y spreads along the directions of X, over how far X spreads
    spread_X = np.sum(Xc ** 2) / N  # the mean squared distance of X from its centroid
    s = np.sum(D * S) / spread_X

    # 6. the shift that puts the centroid of X on the centroid of Y
    t = mean_Y - s * R @ mean_X

    return float(s), R, t


def apply_similarity(s, R, t, X):
    """Map points X (N, 3) with the similarity (s, R, t): ``s R X + t``."""
    return s * np.asarray(X) @ R.T + t


def robust_umeyama(X, Y, rounds=5, keep=0.8):
    """Similarity transform that tolerates a few gross outliers.

    Fits, discards the worst-fitting share of the points, and fits again. Used to compare camera positions
    with a reference in which a handful of cameras may be wrong.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    use = np.ones(len(X), dtype=bool)
    for _ in range(rounds):
        s, R, t = umeyama(X[use], Y[use])
        residual = np.linalg.norm(apply_similarity(s, R, t, X) - Y, axis=1)
        use = residual <= np.quantile(residual, keep)
        if use.sum() < 3:
            break
    return s, R, t


def consensus_rotation(rotations, within=10.0):
    """The rotation that most of a set of rotations (N, 3, 3) agree on.

    Starts from the rotation closest to all the others (smallest median angle to them) and averages the
    rotations within ``within`` degrees of it, so a minority of wrong ones has no influence.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    cos = (np.einsum("aij,bij->ab", rotations, rotations) - 1) / 2  # trace(Ra^T Rb) = 1 + 2 cos(angle)
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    middle = np.argmin(np.median(angle, axis=1))
    return nearest_rotation(rotations[angle[middle] <= within].sum(axis=0))


def align_cameras(R_from, C_from, R_to, C_to, rounds=5, keep=0.8):
    """Similarity transform between two reconstructions of the same cameras.

    Camera positions alone do not pin the transform down when the cameras stand roughly on a line (along a
    street or a church nave): any turn about that line fits them equally well. Every camera also has an
    orientation, and each camera's pair of orientations gives the rotation between the two frames by itself.
    So the rotation is taken from the orientations, and only scale and shift are fitted to the positions,
    discarding the worst-fitting share of the cameras a few times as :func:`robust_umeyama` does.

    Args:
        R_from, R_to: (N, 3, 3) world-to-camera rotations of the same cameras in the two frames.
        C_from, C_to: (N, 3) their centres.

    Returns:
        ``(s, R, t)`` with ``C_to ~ s R C_from + t``.
    """
    C_to = np.asarray(C_to, dtype=np.float64)
    # a direction d in the "from" frame is R_from d in the camera and R_to^T R_from d in the "to" frame
    R = consensus_rotation(np.einsum("nji,njk->nik", R_to, R_from))
    X = np.asarray(C_from, dtype=np.float64) @ R.T

    use = np.ones(len(X), dtype=bool)
    for _ in range(rounds):
        mean_X, mean_Y = X[use].mean(axis=0), C_to[use].mean(axis=0)
        Xc, Yc = X[use] - mean_X, C_to[use] - mean_Y
        s = np.sum(Xc * Yc) / np.sum(Xc ** 2)
        t = mean_Y - s * mean_X
        residual = np.linalg.norm(s * X + t - C_to, axis=1)
        use = residual <= np.quantile(residual, keep)
        if use.sum() < 2:
            break
    return float(s), R, t
