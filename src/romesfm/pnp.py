"""Camera pose from 2D-3D correspondences (the perspective-n-point problem).

Once part of a scene is reconstructed, a new photo is added by finding the pose under which the known 3D
points land on the keypoints they were matched to.
"""

import numpy as np
from scipy.optimize import least_squares

from .camera import intrinsics, matrix_to_rotvec, rotvec_to_matrix, to_homogeneous


def _pose_from_dlt(X, x_cam):
    """Linear pose from 6 or more correspondences. Works on one problem (N, .) or a batch (B, N, .).

    Each correspondence gives two equations in the 12 entries of ``[R | t]`` (up to scale). The 3x3 part of
    the solution is then replaced by the nearest rotation, and its scale is divided out of t.
    X are 3D points, x_cam are image points in normalised camera coordinates (K already removed).
    """
    X = np.asarray(X, dtype=np.float64)
    x_cam = np.asarray(x_cam, dtype=np.float64)

    # condition the 3D points: zero mean, unit spread
    centre = X.mean(axis=-2, keepdims=True)
    spread = np.linalg.norm(X - centre, axis=-1).mean(axis=-1)[..., None, None] + 1e-30
    Xh = np.concatenate([(X - centre) / spread, np.ones_like(X[..., :1])], axis=-1)

    u, v = x_cam[..., 0:1], x_cam[..., 1:2]
    zero = np.zeros_like(Xh)
    A = np.concatenate([np.concatenate([Xh, zero, -u * Xh], axis=-1),
                        np.concatenate([zero, Xh, -v * Xh], axis=-1)], axis=-2)  # (..., 2N, 12)
    _, _, Vt = np.linalg.svd(A)
    P = Vt[..., -1, :].reshape(*Vt.shape[:-2], 3, 4)

    M, p4 = P[..., :3], P[..., 3]
    sign = np.sign(np.linalg.det(M))[..., None, None]  # P is known up to sign: make the rotation proper
    M, p4 = M * sign, p4 * sign[..., 0]
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    t_norm = p4 / S.mean(axis=-1, keepdims=True)

    # undo the conditioning: X_cam = R (X - centre) / spread + t_norm, up to the common scale 1 / spread
    t = t_norm * spread[..., 0] - (R @ np.swapaxes(centre, -1, -2))[..., 0]
    return R, t


def pnp_dlt(X, x, K):
    """Pose (R, t) from 6 or more 3D points X (N, 3) and their pixels x (N, 2), by the DLT."""
    x_cam = (to_homogeneous(x) @ np.linalg.inv(K).T)[:, :2]
    return _pose_from_dlt(X, x_cam)


def _pixel_errors(R, t, K, X, x):
    """Reprojection error of every point under every pose; points behind the camera count as infinitely far."""
    X_cam = X @ np.swapaxes(R, -1, -2) + t[..., None, :]
    z = X_cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = X_cam[..., :2] / z[..., None] * K[0, 0] + K[:2, 2]
        err = np.linalg.norm(proj - x, axis=-1)
    return np.where(z > 0, np.nan_to_num(err, nan=np.inf), np.inf)


def ransac_pnp(X, x, K, thresh=6.0, iters=400, seed=0):
    """Robust camera pose with RANSAC over six-point DLT samples (all solved in one batched SVD).

    Args:
        X: (N, 3) points in world coordinates.
        x: (N, 2) pixels they were matched to.
        K: (3, 3) intrinsics with square pixels.
        thresh: inlier threshold on the reprojection error, in pixels.

    Returns:
        ``(R, t, inliers)``; R and t are None when there are fewer than 6 correspondences.
    """
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    N = len(X)
    if N < 6:
        return None, None, np.zeros(N, dtype=bool)

    rng = np.random.default_rng(seed)
    x_cam = (to_homogeneous(x) @ np.linalg.inv(K).T)[:, :2]
    samples = rng.integers(0, N, size=(iters, 6))
    R_all, t_all = _pose_from_dlt(X[samples], x_cam[samples])
    errors = _pixel_errors(R_all, t_all, K, X, x)  # (iters, N)
    best = np.argmax((errors < thresh).sum(axis=1))
    R, t, inliers = R_all[best], t_all[best], errors[best] < thresh

    # polish: least squares on the inliers, then recount (twice)
    for _ in range(2):
        if inliers.sum() < 6:
            break
        R_new, t_new, _ = refine_pose(R, t, K[0, 0], K[:2, 2], X[inliers], x[inliers])
        new_inliers = _pixel_errors(R_new, t_new, K, X, x) < thresh
        if new_inliers.sum() < inliers.sum():
            break
        R, t, inliers = R_new, t_new, new_inliers
    return R, t, inliers


def refine_pose(R, t, focal, centre, X, x, refine_focal=False, focal_prior=10.0):
    """Minimise the reprojection error over the pose, and optionally the focal length.

    The focal length is optimised as ``focal * exp(a)`` with a weak pull of ``a`` towards 0, so it only
    moves when the correspondences really ask for it.

    Returns:
        ``(R, t, focal)``.
    """
    X = np.asarray(X, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    def residuals(params):
        X_cam = X @ rotvec_to_matrix(params[:3]).T + params[3:6]
        f = focal * np.exp(params[6])
        proj = X_cam[:, :2] / X_cam[:, 2:] * f + centre
        return np.concatenate([(proj - x).ravel(), [focal_prior * params[6]]])

    start = np.concatenate([matrix_to_rotvec(R), t, [0.0]])
    scale = np.ones(7)
    if not refine_focal:
        scale[6] = 1e-12  # freezes the focal length: its step is scaled to nothing
    fit = least_squares(residuals, start, loss="soft_l1", f_scale=2.0, x_scale=scale, max_nfev=50)
    a = fit.x[6] if refine_focal else 0.0
    return rotvec_to_matrix(fit.x[:3]), fit.x[3:6], float(focal * np.exp(a))


def pose_with_focal_search(X, x, width, height, focal, factors=(1.0,), thresh=6.0, iters=400, seed=0):
    """RANSAC pose for several focal length guesses; the guess with the most inliers wins.

    Photos from the internet rarely carry a trustworthy focal length. Trying a handful of values around the
    guess is a cheap way to make registration robust to that.

    Returns:
        ``(R, t, focal, inliers)``.
    """
    best = (None, None, focal, np.zeros(len(X), dtype=bool))
    for factor in factors:
        f = focal * factor
        R, t, inliers = ransac_pnp(X, x, intrinsics(f, width, height), thresh=thresh, iters=iters, seed=seed)
        if R is not None and inliers.sum() > best[3].sum():
            best = (R, t, f, inliers)
    return best
