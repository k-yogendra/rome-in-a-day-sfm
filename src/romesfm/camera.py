"""Pinhole camera helpers shared by the geometry modules.

Conventions used across the package:

* pixels are (N, 2) arrays, x to the right and y down;
* a pose (R, t) maps world to camera coordinates, ``X_cam = R @ X + t``;
* a projection matrix is ``P = K [R | t]`` and the camera centre is ``C = -R.T @ t``.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def intrinsics(focal, width, height):
    """K of a pinhole camera with square pixels and the principal point at the image centre."""
    return np.array([[focal, 0.0, (width - 1) / 2.0],
                     [0.0, focal, (height - 1) / 2.0],
                     [0.0, 0.0, 1.0]])


def to_homogeneous(x):
    """Append a 1 to every row: (N, d) -> (N, d + 1)."""
    x = np.asarray(x, dtype=np.float64)
    return np.column_stack([x, np.ones(len(x))])


def hartley_normalize(x):
    """Centre 2D points on the origin and scale them to a mean distance of sqrt(2).

    Linear solvers (DLT, eight-point) are badly conditioned on raw pixel values; this is the standard fix.
    Returns the normalised points and the 3x3 matrix T with ``p ~ T [x, y, 1]``.
    """
    x = np.asarray(x, dtype=np.float64)
    centre = x.mean(axis=0)
    mean_dist = np.linalg.norm(x - centre, axis=1).mean()
    s = np.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    T = np.array([[s, 0.0, -s * centre[0]],
                  [0.0, s, -s * centre[1]],
                  [0.0, 0.0, 1.0]])
    return (x - centre) * s, T


def projection_matrix(K, R, t):
    """P = K [R | t], shape (3, 4)."""
    return K @ np.column_stack([R, t])


def project(P, X):
    """Project 3D points X (N, 3) with P (3, 4) to pixels (N, 2)."""
    p = to_homogeneous(X) @ P.T
    return p[:, :2] / p[:, 2:]


def reprojection_error(P, X, x):
    """Distance in pixels between each observation x (N, 2) and the projection of its point X (N, 3)."""
    return np.linalg.norm(project(P, X) - x, axis=1)


def depth(R, t, X):
    """Depth of each point along the camera's viewing axis; positive means in front of the camera."""
    return (np.asarray(X) @ R.T + t)[:, 2]


def camera_centre(R, t):
    """Position of the camera in world coordinates."""
    return -R.T @ t


def nearest_rotation(M):
    """The rotation matrix closest to M (Frobenius norm), via the SVD; the determinant is forced to +1."""
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def rotvec_to_matrix(rotvec):
    """Axis-angle vector (3,) -> rotation matrix (3, 3)."""
    return Rotation.from_rotvec(rotvec).as_matrix()


def matrix_to_rotvec(R):
    """Rotation matrix (3, 3) -> axis-angle vector (3,)."""
    return Rotation.from_matrix(R).as_rotvec()
