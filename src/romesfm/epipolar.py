"""Epipolar geometry of two views: fundamental matrix, RANSAC, and the relative camera pose.

A match (x1, x2) between two photos of a rigid scene satisfies ``x2^T F x1 = 0``. Fitting F with RANSAC is the
geometric check that separates photos of the same place from photos that merely look alike, and with known
intrinsics F yields the relative pose of the two cameras.
"""

import numpy as np

from .camera import depth, hartley_normalize, projection_matrix, to_homogeneous
from .triangulation import triangulate_points


def _epipolar_rows(p1, p2):
    """One row of the system A f = 0 per match, f being F written row by row. Works on (..., N, 2) arrays."""
    x, y = p1[..., 0], p1[..., 1]
    u, v = p2[..., 0], p2[..., 1]
    return np.stack([u * x, u * y, u, v * x, v * y, v, x, y, np.ones_like(x)], axis=-1)


def _closest_rank2(F):
    """Zero the smallest singular value so that F has rank 2 (all epipolar lines meet in one point)."""
    U, S, Vt = np.linalg.svd(F)
    S[..., 2] = 0.0
    return (U * S[..., None, :]) @ Vt


def fundamental_8point(x1, x2):
    """Normalised eight-point algorithm (Hartley, 1997): least-squares F from 8 or more matches."""
    p1, T1 = hartley_normalize(x1)
    p2, T2 = hartley_normalize(x2)
    _, _, Vt = np.linalg.svd(_epipolar_rows(p1, p2))
    F = _closest_rank2(Vt[-1].reshape(3, 3))
    F = T2.T @ F @ T1  # back to pixel coordinates
    return F / np.linalg.norm(F)


def sampson_distance(F, x1, x2):
    """First-order geometric distance (in pixels) of each match to the epipolar constraint.

    F may be a single (3, 3) matrix or a stack (B, 3, 3); the result is (N,) or (B, N).
    """
    h1, h2 = to_homogeneous(x1), to_homogeneous(x2)
    Fx1 = h1 @ np.swapaxes(F, -1, -2)  # epipolar lines in image 2
    Ftx2 = h2 @ F  # epipolar lines in image 1
    algebraic = np.sum(h2 * Fx1, axis=-1)
    gradient = Fx1[..., 0] ** 2 + Fx1[..., 1] ** 2 + Ftx2[..., 0] ** 2 + Ftx2[..., 1] ** 2
    return np.abs(algebraic) / np.sqrt(np.maximum(gradient, 1e-30))


def ransac_fundamental(x1, x2, thresh=2.0, iters=500, seed=0):
    """Robust fundamental matrix with RANSAC.

    All minimal samples are drawn up front and solved in a single batched SVD, so the cost of one call is a
    few milliseconds whatever ``iters`` is. The best hypothesis is then refitted on its inliers.

    Args:
        x1, x2: (N, 2) matched pixels.
        thresh: inlier threshold on the Sampson distance, in pixels.
        iters: number of eight-point samples.
        seed: seed of the sampler; the same seed gives the same result.

    Returns:
        ``(F, inliers)`` with F (3, 3) and inliers a boolean mask (N,). With fewer than 8 matches F is None
        and no match is an inlier.
    """
    x1 = np.asarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1, 2)
    N = len(x1)
    if N < 8:
        return None, np.zeros(N, dtype=bool)

    # 1. every hypothesis at once: iters samples of 8 matches -> iters small linear systems -> one SVD call
    rng = np.random.default_rng(seed)
    p1, T1 = hartley_normalize(x1)
    p2, T2 = hartley_normalize(x2)
    samples = rng.integers(0, N, size=(iters, 8))  # a repeated index only wastes that one sample
    _, _, Vt = np.linalg.svd(_epipolar_rows(p1[samples], p2[samples]))  # A is (iters, 8, 9)
    F_all = T2.T @ _closest_rank2(Vt[:, -1].reshape(-1, 3, 3)) @ T1

    # 2. score every hypothesis on every match and keep the one with the most inliers
    errors = sampson_distance(F_all, x1, x2)  # (iters, N)
    best = np.argmax((errors < thresh).sum(axis=1))
    F, inliers = F_all[best], errors[best] < thresh

    # 3. refit on the inliers (least squares over many matches averages out the noise)
    for _ in range(2):
        if inliers.sum() < 8:
            break
        F_refit = fundamental_8point(x1[inliers], x2[inliers])
        refit_inliers = sampson_distance(F_refit, x1, x2) < thresh
        if refit_inliers.sum() < inliers.sum():
            break
        F, inliers = F_refit, refit_inliers
    return F / np.linalg.norm(F), inliers


def fundamental_plane_parallax(H, x1, x2, thresh=2.0, iters=500, seed=0):
    """Fundamental matrix of a scene dominated by one plane, such as a building facade (plane plus parallax).

    Matches on a plane fit a whole family of fundamental matrices, so when most matches lie on one plane the
    eight-point algorithm is badly conditioned. The plane's homography H removes that freedom: a point off the
    plane appears in image 2 at ``H x1`` pushed along the line towards the epipole e, so the line through x2
    and ``H x1`` passes through e. Two such lines fix e, and ``F = [e]x H``.

    Args:
        H: (3, 3) homography of the dominant plane, from image 1 to image 2.
        x1, x2: (N, 2) matched pixels.
        thresh: matches further than this from ``H x1`` count as off the plane; also the inlier threshold on
            the Sampson distance, in pixels.
        iters: number of two-match samples.
        seed: seed of the sampler.

    Returns:
        ``(F, inliers)``; F is None and no match is an inlier when fewer than 8 matches are off the plane.
    """
    x1 = np.asarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1, 2)
    moved = to_homogeneous(x1) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        moved = moved[:, :2] / moved[:, 2:]  # H x1, in pixels
    parallax = np.nan_to_num(np.linalg.norm(moved - x2, axis=1), nan=0.0, posinf=0.0)
    off_plane = np.flatnonzero(parallax > thresh)
    if len(off_plane) < 8:
        return None, np.zeros(len(x1), dtype=bool)

    # the line through x2 and H x1, in normalised coordinates; its length grows with the parallax, which
    # gives the matches that say most about the epipole the largest weight in the least-squares fit below
    q2, T2 = hartley_normalize(x2[off_plane])
    q1 = to_homogeneous(moved[off_plane]) @ T2.T
    lines = np.cross(to_homogeneous(q2), q1)

    def from_epipole(e):
        """F = [e]x H for one epipole (3,) or a stack (B, 3), given in normalised coordinates."""
        e = np.atleast_2d(e) @ np.linalg.inv(T2).T  # back to pixels
        cross = np.zeros((len(e), 3, 3))
        cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -e[:, 2], e[:, 1], -e[:, 0]
        cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = e[:, 2], -e[:, 1], e[:, 0]
        F = cross @ H
        return F / np.maximum(np.linalg.norm(F, axis=(1, 2), keepdims=True), 1e-300)

    # 1. every pair of sampled lines meets in a candidate epipole; keep the one most matches agree with
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, len(off_plane), size=(iters, 2))
    epipoles = np.cross(lines[pairs[:, 0]], lines[pairs[:, 1]])
    errors = np.nan_to_num(sampson_distance(from_epipole(epipoles), x1, x2), nan=np.inf)
    errors[np.linalg.norm(epipoles, axis=1) < 1e-12] = np.inf  # the same line twice: no intersection
    F_all = from_epipole(epipoles)
    best = np.argmax((errors < thresh).sum(axis=1))
    F, inliers = F_all[best], errors[best] < thresh

    # 2. refit the epipole on all the off-plane inliers: the point closest to all their lines
    for _ in range(2):
        use = inliers[off_plane]
        if use.sum() < 2:
            break
        _, _, Vt = np.linalg.svd(lines[use])
        F_refit = from_epipole(Vt[-1])[0]
        refit_inliers = sampson_distance(F_refit, x1, x2) < thresh
        if refit_inliers.sum() < inliers.sum():
            break
        F, inliers = F_refit, refit_inliers
    return F, inliers


def essential_from_fundamental(F, K1, K2):
    """E = K2^T F K1, projected onto the essential matrices (singular values 1, 1, 0)."""
    U, _, Vt = np.linalg.svd(K2.T @ F @ K1)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def decompose_essential(E):
    """The four (R, t) candidates of an essential matrix; t has unit length."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R_a, R_b, t = U @ W @ Vt, U @ W.T @ Vt, U[:, 2]
    return [(R_a, t), (R_a, -t), (R_b, t), (R_b, -t)]


def relative_pose(F, K1, K2, x1, x2):
    """Pose of camera 2 relative to camera 1 from a fundamental matrix and both intrinsics.

    Camera 1 is placed at the origin, ``P1 = K1 [I | 0]``. Of the four decompositions of E, the one that puts
    the most triangulated points in front of both cameras is returned (the cheirality test).

    Returns:
        ``(R, t, X, in_front)``: the pose of camera 2, the triangulated points (N, 3) and a mask (N,) of the
        points that lie in front of both cameras.
    """
    E = essential_from_fundamental(F, K1, K2)
    P1 = projection_matrix(K1, np.eye(3), np.zeros(3))
    best = None
    for R, t in decompose_essential(E):
        X = triangulate_points(P1, projection_matrix(K2, R, t), x1, x2)
        in_front = (X[:, 2] > 0) & (depth(R, t, X) > 0)
        if best is None or in_front.sum() > best[3].sum():
            best = (R, t, X, in_front)
    return best
