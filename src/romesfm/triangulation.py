"""Triangulation: two views of a point give its position in 3D."""

import numpy as np

from .camera import camera_centre


def triangulate_points(P1, P2, pts1, pts2):
    """Linear (DLT) triangulation of N points seen by two cameras.

    Equivalent to ``cv2.triangulatePoints`` followed by the division by the fourth coordinate. Each point
    gives four linear equations ``A X = 0``, two per view; the solution is the right singular vector of the
    smallest singular value. NumPy solves the N small systems in one batched SVD call.

    Args:
        P1, P2: (3, 4) projection matrices, a pixel x satisfies ``x ~ P [X, 1]``.
        pts1, pts2: (N, 2) pixels; row k of both shows the same 3D point.

    Returns:
        (N, 3) float64 Euclidean coordinates.
    """
    P1 = np.asarray(P1, dtype=np.float64)
    P2 = np.asarray(P2, dtype=np.float64)
    pts1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    pts2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if len(pts1) == 0:
        return np.zeros((0, 3))

    u1, v1 = pts1[:, 0:1], pts1[:, 1:2]  # where photo 1 sees each point, as columns
    u2, v2 = pts2[:, 0:1], pts2[:, 1:2]  # where photo 2 sees it

    # 1. the four equations of every point, A X = 0: two from each photo. A has shape (N, 4, 4)
    A = np.stack([u1 * P1[2] - P1[0],
                  v1 * P1[2] - P1[1],
                  u2 * P2[2] - P2[0],
                  v2 * P2[2] - P2[1]], axis=1)

    # 2. solve with the SVD: the unit X that makes |A X| smallest is the last row of Vt
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]  # homogeneous: (N, 4)

    # 3. divide by the fourth coordinate and keep the first three
    with np.errstate(divide="ignore", invalid="ignore"):  # a point at infinity has w = 0
        return X[:, :3] / X[:, 3:]


def triangulation_angle(X, R1, t1, R2, t2):
    """Angle in degrees between the two viewing rays of each point X (N, 3).

    A small angle means the rays are nearly parallel and the depth of the point is poorly determined.
    """
    ray1 = X - camera_centre(R1, t1)
    ray2 = X - camera_centre(R2, t2)
    cos = np.sum(ray1 * ray2, axis=1) / (np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1) + 1e-30)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
