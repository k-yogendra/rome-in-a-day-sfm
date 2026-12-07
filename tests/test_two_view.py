import cv2
import numpy as np
import pytest
from conftest import make_scene

from romesfm.camera import camera_centre, projection_matrix
from romesfm.epipolar import (
    decompose_essential,
    essential_from_fundamental,
    fundamental_8point,
    fundamental_plane_parallax,
    ransac_fundamental,
    relative_pose,
    sampson_distance,
)
from romesfm.homography import homography_dlt, homography_ratio, ransac_homography, transfer_error
from romesfm.triangulation import triangulate_points, triangulation_angle


def apply_h(H, x):
    p = np.column_stack([x, np.ones(len(x))]) @ H.T
    return p[:, :2] / p[:, 2:]


def relative(scene, a, b):
    """Pose of camera b in the frame of camera a."""
    (Ra, ta), (Rb, tb) = scene["poses"][a], scene["poses"][b]
    R = Rb @ Ra.T
    return R, tb - R @ ta


# ---------------------------------------------------------------- homography

def test_homography_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    H_true = np.array([[1.1, 0.05, 20.0], [-0.03, 0.95, -15.0], [1e-4, -2e-4, 1.0]])
    x1 = rng.uniform(0, 640, size=(30, 2))
    H = homography_dlt(x1, apply_h(H_true, x1))
    np.testing.assert_allclose(H, H_true, atol=1e-8)


def test_homography_matches_opencv_on_noisy_points():
    rng = np.random.default_rng(1)
    H_true = np.array([[0.9, 0.1, 30.0], [-0.1, 1.05, 10.0], [2e-4, 1e-4, 1.0]])
    x1 = rng.uniform(0, 640, size=(80, 2))
    x2 = apply_h(H_true, x1) + 0.3 * rng.standard_normal((80, 2))
    H_cv, _ = cv2.findHomography(x1, x2, 0)
    # two least-squares estimates of the same noisy data: they move the points to the same place
    assert np.abs(apply_h(homography_dlt(x1, x2), x1) - apply_h(H_cv, x1)).max() < 0.2


@pytest.mark.parametrize("x1, x2", [
    (np.array([[0, 0], [1, 1], [2, 2], [3, 3.0]]), np.array([[0, 0], [1, 2], [2, 4], [3, 6.0]])),  # collinear
    (np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), np.array([[0, 0], [1, 1], [2, 2], [5, 1.0]])),  # 3 on a line
    (np.array([[0, 0], [1, 0], [1, 1.0]]), np.array([[0, 0], [1, 0], [1, 1.0]])),  # too few
])
def test_homography_rejects_degenerate_input(x1, x2):
    with pytest.raises(ValueError):
        homography_dlt(x1, x2)


def test_ransac_homography_ignores_outliers():
    rng = np.random.default_rng(2)
    H_true = np.array([[1.0, 0.02, 12.0], [0.01, 1.0, -8.0], [1e-5, 2e-5, 1.0]])
    x1 = rng.uniform(0, 640, size=(120, 2))
    x2 = apply_h(H_true, x1)
    x2[:40] = rng.uniform(0, 640, size=(40, 2))  # a third of the matches are wrong
    H, inliers = ransac_homography(x1, x2, thresh=1.0, iters=200)
    assert inliers[40:].all() and inliers[:40].sum() <= 2
    assert transfer_error(H, x1[40:], x2[40:]).max() < 1e-6


# ---------------------------------------------------------------- fundamental matrix

def test_eight_point_satisfies_the_epipolar_constraint(scene):
    x1, x2 = scene["pixels"][0], scene["pixels"][3]
    F = fundamental_8point(x1, x2)
    assert sampson_distance(F, x1, x2).max() < 1e-6
    assert np.linalg.matrix_rank(F, tol=1e-9) == 2


def test_ransac_fundamental_finds_the_inliers(noisy_scene):
    rng = np.random.default_rng(3)
    x1, x2 = noisy_scene["pixels"][0].copy(), noisy_scene["pixels"][4].copy()
    x2[:90] = rng.uniform(0, 480, size=(90, 2))  # 30% outliers
    F, inliers = ransac_fundamental(x1, x2, thresh=2.0, iters=500)
    assert inliers[90:].mean() > 0.95
    assert inliers[:90].mean() < 0.15
    F_cv, _ = cv2.findFundamentalMat(x1[90:], x2[90:], cv2.FM_8POINT)
    # both matrices describe the same epipolar geometry on the true matches
    assert np.median(sampson_distance(F, x1[90:], x2[90:])) < 1.0
    assert np.median(sampson_distance(F_cv, x1[90:], x2[90:])) < 1.0


def test_ransac_fundamental_is_deterministic_and_handles_few_matches(scene):
    x1, x2 = scene["pixels"][0], scene["pixels"][2]
    F_a, in_a = ransac_fundamental(x1, x2, seed=7)
    F_b, in_b = ransac_fundamental(x1, x2, seed=7)
    np.testing.assert_array_equal(F_a, F_b)
    np.testing.assert_array_equal(in_a, in_b)
    F, inliers = ransac_fundamental(x1[:5], x2[:5])
    assert F is None and not inliers.any()


def test_relative_pose_recovers_the_motion(scene):
    K = scene["K"]
    x1, x2 = scene["pixels"][0], scene["pixels"][5]
    R_true, t_true = relative(scene, 0, 5)
    R, t, X, in_front = relative_pose(fundamental_8point(x1, x2), K, K, x1, x2)
    assert in_front.all()
    np.testing.assert_allclose(R, R_true, atol=1e-6)
    np.testing.assert_allclose(t, t_true / np.linalg.norm(t_true), atol=1e-6)  # translation only up to scale


def test_essential_has_four_decompositions(scene):
    K = scene["K"]
    E = essential_from_fundamental(fundamental_8point(scene["pixels"][1], scene["pixels"][4]), K, K)
    np.testing.assert_allclose(np.linalg.svd(E, compute_uv=False), [1, 1, 0], atol=1e-9)
    candidates = decompose_essential(E)
    assert len(candidates) == 4
    for R, t in candidates:
        assert np.isclose(np.linalg.det(R), 1.0) and np.isclose(np.linalg.norm(t), 1.0)


# ---------------------------------------------------------------- homography versus fundamental matrix

def test_ratio_is_low_with_parallax_and_high_for_pure_rotation(scene):
    K = scene["K"]
    ratio, _, _, _ = homography_ratio(scene["pixels"][0], scene["pixels"][5], thresh=1.0, iters=200)
    assert ratio < 0.5  # a real baseline: no single homography explains a 3D scene

    # the same camera turned by 10 degrees: every match follows the homography K R K^-1
    angle = np.radians(10)
    R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    x1 = scene["pixels"][2]
    x2 = apply_h(K @ R @ np.linalg.inv(K), x1)
    ratio, H, inliers_H, _ = homography_ratio(x1, x2, thresh=1.0, iters=200)
    assert ratio > 0.95 and inliers_H.all()


def test_plane_parallax_finds_the_epipolar_geometry_of_a_facade():
    # nine points in ten on one plane, a tenth of the matches wrong
    noisy = make_scene(n_points=400, noise=0.3, seed=3, flat=0.9)
    exact = make_scene(n_points=400, seed=3, flat=0.9)
    x1, x2 = noisy["pixels"][1].copy(), noisy["pixels"][4].copy()
    rng = np.random.default_rng(0)
    wrong = rng.choice(400, 40, replace=False)
    x2[wrong] = rng.uniform(0, 480, size=(40, 2))

    H, on_plane = ransac_homography(x1, x2, thresh=2.0, iters=200)
    assert on_plane.sum() > 300
    F, inliers = fundamental_plane_parallax(H, x1, x2, thresh=2.0)
    assert inliers.sum() >= 350 and inliers[wrong].sum() < 10
    # judged on the exact pixels of the points off the plane, which are the ones that tell F apart from H
    off_plane = np.arange(400) >= 360
    assert np.median(sampson_distance(F, exact["pixels"][1], exact["pixels"][4])[off_plane]) < 0.5


def test_plane_parallax_needs_points_off_the_plane():
    scene = make_scene(n_points=100, flat=1.0)
    x1, x2 = scene["pixels"][0], scene["pixels"][5]
    F, inliers = fundamental_plane_parallax(homography_dlt(x1, x2), x1, x2)
    assert F is None and not inliers.any()


# ---------------------------------------------------------------- triangulation

def test_triangulation_recovers_the_points(scene):
    K = scene["K"]
    P1 = projection_matrix(K, *scene["poses"][0])
    P2 = projection_matrix(K, *scene["poses"][4])
    X = triangulate_points(P1, P2, scene["pixels"][0], scene["pixels"][4])
    np.testing.assert_allclose(X, scene["X"], atol=1e-8)


def test_triangulation_matches_opencv(noisy_scene):
    K = noisy_scene["K"]
    P1 = projection_matrix(K, *noisy_scene["poses"][1])
    P2 = projection_matrix(K, *noisy_scene["poses"][5])
    x1, x2 = noisy_scene["pixels"][1], noisy_scene["pixels"][5]
    Xh = cv2.triangulatePoints(P1, P2, x1.T.copy(), x2.T.copy())
    np.testing.assert_allclose(triangulate_points(P1, P2, x1, x2), (Xh[:3] / Xh[3]).T, atol=1e-6)
    assert triangulate_points(P1, P2, np.zeros((0, 2)), np.zeros((0, 2))).shape == (0, 3)


def test_triangulation_angle(scene):
    (R1, t1), (R2, t2) = scene["poses"][0], scene["poses"][5]
    angles = triangulation_angle(scene["X"], R1, t1, R2, t2)
    # the two cameras are 1.2 rad apart on an arc around the scene
    assert 50 < np.median(angles) < 90
    far = camera_centre(R1, t1) + 1e6 * (scene["X"][:1] - camera_centre(R1, t1))
    assert triangulation_angle(far, R1, t1, R2, t2)[0] < 0.01
