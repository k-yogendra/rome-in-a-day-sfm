"""Synthetic scenes shared by the tests: known cameras looking at known points."""

import numpy as np
import pytest

from romesfm.camera import intrinsics, project, projection_matrix, rotvec_to_matrix

WIDTH, HEIGHT, FOCAL = 640, 480, 520.0


def look_at(centre):
    """Pose (R, t) of a camera at ``centre`` looking at the origin, with y pointing down."""
    forward = -centre
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, -1.0, 0.0])
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return R, -R @ centre


def make_scene(n_points=300, n_cameras=6, noise=0.0, seed=0, flat=0.0):
    """Points in a box around the origin and cameras on an arc in front of it.

    ``flat`` is the share of the points moved onto the back wall of the box, to imitate a building facade.

    Returns a dict with K, the poses, the points X (n_points, 3) and the pixels of every point in every
    camera, ``pixels[c]`` (n_points, 2), with optional Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform([-2, -1.5, -1], [2, 1.5, 1], size=(n_points, 3))
    X[:int(flat * n_points), 2] = 1.0
    K = intrinsics(FOCAL, WIDTH, HEIGHT)
    poses, pixels = [], []
    for angle in np.linspace(-0.6, 0.6, n_cameras):
        centre = np.array([7 * np.sin(angle), rng.uniform(-0.5, 0.5), -7 * np.cos(angle)])
        R, t = look_at(centre)
        poses.append((R, t))
        pixels.append(project(projection_matrix(K, R, t), X) + noise * rng.standard_normal((n_points, 2)))
    return {"K": K, "poses": poses, "X": X, "pixels": pixels}


@pytest.fixture
def scene():
    return make_scene()


@pytest.fixture
def noisy_scene():
    return make_scene(noise=0.5, seed=1)


def random_rotation(rng):
    return rotvec_to_matrix(rng.normal(size=3))
