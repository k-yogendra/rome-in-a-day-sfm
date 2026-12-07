"""Bundle adjustment: refine all cameras and all points together.

Incremental reconstruction accumulates error with every photo that is added. Bundle adjustment removes it by
minimising the reprojection error of every observation over every camera pose, focal length and 3D point at
once. Each observation involves one camera and one point only, so the Jacobian is very sparse and the problem
stays tractable for hundreds of cameras; SciPy's trust-region solver exploits that sparsity.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

CAMERA_PARAMS = 7  # rotation vector (3), translation (3), log focal correction (1)


def rotate(points, rotvecs):
    """Rotate each point by its own rotation vector (Rodrigues' formula), both (M, 3)."""
    theta = np.linalg.norm(rotvecs, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = np.nan_to_num(rotvecs / theta)
    dot = np.sum(points * axis, axis=1, keepdims=True)
    cos, sin = np.cos(theta), np.sin(theta)
    return cos * points + sin * np.cross(axis, points) + dot * (1 - cos) * axis


def _unpack(params, n_cams):
    cams = params[:n_cams * CAMERA_PARAMS].reshape(n_cams, CAMERA_PARAMS)
    points = params[n_cams * CAMERA_PARAMS:].reshape(-1, 3)
    return cams, points


def _residuals(params, n_cams, focal0, centres, cam_idx, pt_idx, observed, focal_prior):
    cams, points = _unpack(params, n_cams)
    X_cam = rotate(points[pt_idx], cams[cam_idx, :3]) + cams[cam_idx, 3:6]
    focal = focal0[cam_idx] * np.exp(cams[cam_idx, 6])
    proj = X_cam[:, :2] / X_cam[:, 2:] * focal[:, None] + centres[cam_idx]
    return np.concatenate([(proj - observed).ravel(), focal_prior * cams[:, 6]])


def _sparsity(n_cams, n_points, cam_idx, pt_idx, refine_focal):
    """Which parameter each residual depends on: its own camera and its own point, nothing else."""
    n_obs = len(cam_idx)
    A = lil_matrix((2 * n_obs + n_cams, n_cams * CAMERA_PARAMS + n_points * 3), dtype=int)
    row = np.arange(n_obs)
    for k in range(6):  # rotation and translation of the observing camera
        A[2 * row, cam_idx * CAMERA_PARAMS + k] = 1
        A[2 * row + 1, cam_idx * CAMERA_PARAMS + k] = 1
    free = np.flatnonzero(refine_focal[cam_idx])  # observations of cameras whose focal length may move
    A[2 * free, cam_idx[free] * CAMERA_PARAMS + 6] = 1
    A[2 * free + 1, cam_idx[free] * CAMERA_PARAMS + 6] = 1
    for k in range(3):
        A[2 * row, n_cams * CAMERA_PARAMS + pt_idx * 3 + k] = 1
        A[2 * row + 1, n_cams * CAMERA_PARAMS + pt_idx * 3 + k] = 1
    cam = np.flatnonzero(refine_focal)
    A[2 * n_obs + cam, cam * CAMERA_PARAMS + 6] = 1  # the prior on each free focal length
    return A


def bundle_adjust(rotvecs, tvecs, focals, centres, points, cam_idx, pt_idx, observed,
                  refine_focal=True, focal_prior=10.0, loss_scale=2.0, max_nfev=30, verbose=0):
    """Jointly refine cameras and points by sparse non-linear least squares.

    Args:
        rotvecs, tvecs: (C, 3) camera rotations (axis-angle) and translations.
        focals: (C,) focal lengths in pixels.
        centres: (C, 2) principal points.
        points: (P, 3) scene points.
        cam_idx, pt_idx: (M,) camera and point index of every observation.
        observed: (M, 2) observed pixels.
        refine_focal: also optimise the focal lengths; True, False or a boolean mask (C,) to choose per camera.
            Each free focal length is held near its starting value by a weak prior of weight ``focal_prior``,
            which keeps poorly constrained cameras from drifting.
        loss_scale: residuals beyond this many pixels are down-weighted (soft L1 loss).

    Returns:
        ``(rotvecs, tvecs, focals, points, rms)`` with rms the root-mean-square reprojection error in pixels.
    """
    n_cams, n_points = len(rotvecs), len(points)
    refine_focal = np.broadcast_to(np.asarray(refine_focal, dtype=bool), (n_cams,))
    focal0 = np.asarray(focals, dtype=np.float64)
    start = np.concatenate([np.column_stack([rotvecs, tvecs, np.zeros(n_cams)]).ravel(),
                            np.asarray(points, dtype=np.float64).ravel()])
    args = (n_cams, focal0, np.asarray(centres, dtype=np.float64), cam_idx, pt_idx, observed, focal_prior)
    fit = least_squares(_residuals, start, args=args, method="trf", loss="soft_l1", f_scale=loss_scale,
                        jac_sparsity=_sparsity(n_cams, n_points, cam_idx, pt_idx, refine_focal),
                        x_scale="jac", ftol=1e-4, xtol=1e-6, max_nfev=max_nfev, verbose=verbose)
    cams, new_points = _unpack(fit.x, n_cams)
    reprojection = fit.fun[:2 * len(cam_idx)]
    rms = float(np.sqrt(np.mean(np.sum(reprojection.reshape(-1, 2) ** 2, axis=1))))
    return cams[:, :3].copy(), cams[:, 3:6].copy(), focal0 * np.exp(cams[:, 6]), new_points.copy(), rms
