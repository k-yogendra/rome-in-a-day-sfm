import cv2
import numpy as np
from conftest import random_rotation
from skimage.transform import SimilarityTransform

from romesfm.alignment import align_cameras, apply_similarity, consensus_rotation, robust_umeyama, umeyama
from romesfm.bundle import bundle_adjust
from romesfm.camera import matrix_to_rotvec, rotvec_to_matrix
from romesfm.pnp import pnp_dlt, pose_with_focal_search, ransac_pnp, refine_pose

# ---------------------------------------------------------------- similarity alignment

def test_umeyama_recovers_a_known_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    R_true, t_true, s_true = random_rotation(rng), rng.normal(size=3), 2.5
    s, R, t = umeyama(X, apply_similarity(s_true, R_true, t_true, X))
    assert np.isclose(s, s_true)
    np.testing.assert_allclose(R, R_true, atol=1e-10)
    np.testing.assert_allclose(t, t_true, atol=1e-10)


def test_umeyama_matches_scikit_image():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    Y = apply_similarity(0.7, random_rotation(rng), rng.normal(size=3), X) + 0.05 * rng.normal(size=(40, 3))
    s, R, t = umeyama(X, Y)
    if hasattr(SimilarityTransform, "from_estimate"):  # scikit-image 0.26 and later
        M = SimilarityTransform.from_estimate(X, Y).params
    else:
        transform = SimilarityTransform(dimensionality=3)
        transform.estimate(X, Y)
        M = transform.params
    np.testing.assert_allclose(s * R, M[:3, :3], atol=1e-8)
    np.testing.assert_allclose(t, M[:3, 3], atol=1e-8)


def test_umeyama_never_returns_a_reflection():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 3))
    Y = X * [1, 1, -1]  # a mirror image: the best proper rotation is still a rotation
    _, R, _ = umeyama(X, Y)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_robust_umeyama_ignores_gross_outliers():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    R_true, t_true = random_rotation(rng), rng.normal(size=3)
    Y = apply_similarity(1.8, R_true, t_true, X)
    Y[:6] += 50 * rng.normal(size=(6, 3))
    s, R, t = robust_umeyama(X, Y)
    assert np.isclose(s, 1.8, atol=1e-6)
    np.testing.assert_allclose(R, R_true, atol=1e-6)


def test_consensus_rotation_ignores_a_wrong_minority():
    rng = np.random.default_rng(4)
    R_true = random_rotation(rng)
    rotations = np.array([rotvec_to_matrix(0.01 * rng.normal(size=3)) @ R_true for _ in range(30)])
    rotations[:8] = [random_rotation(rng) for _ in range(8)]
    np.testing.assert_allclose(consensus_rotation(rotations), R_true, atol=0.01)


def test_align_cameras_handles_cameras_standing_on_a_line():
    rng = np.random.default_rng(5)
    # cameras along a street: their positions alone leave the turn about the street undetermined
    C = np.outer(np.linspace(-5, 5, 20), [1.0, 0.0, 0.0])
    R_cams = np.array([random_rotation(rng) for _ in range(20)])
    s_true, R_true, t_true = 0.4, random_rotation(rng), rng.normal(size=3)
    C_other = apply_similarity(s_true, R_true, t_true, C)
    R_other = R_cams @ R_true.T  # the same cameras, described in the other frame

    R_other[:3] = [random_rotation(rng) for _ in range(3)]  # three cameras with a wrong orientation
    C_other[5:7] += 30.0  # and two in a wrong place
    s, R, t = align_cameras(R_cams, C, R_other, C_other)
    assert np.isclose(s, s_true, atol=1e-6)
    np.testing.assert_allclose(R, R_true, atol=1e-6)
    np.testing.assert_allclose(t, t_true, atol=1e-6)


# ---------------------------------------------------------------- camera pose

def test_pnp_dlt_recovers_the_pose(scene):
    R_true, t_true = scene["poses"][2]
    R, t = pnp_dlt(scene["X"], scene["pixels"][2], scene["K"])
    np.testing.assert_allclose(R, R_true, atol=1e-8)
    np.testing.assert_allclose(t, t_true, atol=1e-8)


def test_ransac_pnp_ignores_outliers_and_agrees_with_opencv(noisy_scene):
    rng = np.random.default_rng(4)
    K, X = noisy_scene["K"], noisy_scene["X"]
    x = noisy_scene["pixels"][3].copy()
    x[:60] = rng.uniform(0, 480, size=(60, 2))  # 20% wrong correspondences
    R, t, inliers = ransac_pnp(X, x, K, thresh=3.0)
    assert inliers[60:].mean() > 0.97 and inliers[:60].sum() <= 2

    _, rvec, tvec = cv2.solvePnP(X[60:], x[60:], K, None)
    np.testing.assert_allclose(R, cv2.Rodrigues(rvec)[0], atol=5e-3)
    np.testing.assert_allclose(t, tvec.ravel(), atol=5e-2)


def test_refine_pose_recovers_the_focal_length(scene):
    R_true, t_true = scene["poses"][1]
    K = scene["K"]
    wrong_focal = K[0, 0] * 1.15
    # start from a perturbed pose and a focal length that is 15% off
    R0 = R_true @ rotvec_to_matrix([0.02, -0.01, 0.015])
    R, t, focal = refine_pose(R0, t_true * 1.05, wrong_focal, K[:2, 2], scene["X"], scene["pixels"][1],
                              refine_focal=True, focal_prior=1e-3)
    assert abs(focal - K[0, 0]) < 0.5
    np.testing.assert_allclose(R, R_true, atol=1e-4)


def test_focal_search_picks_the_right_guess(noisy_scene):
    K = noisy_scene["K"]
    _, _, focal, inliers = pose_with_focal_search(
        noisy_scene["X"], noisy_scene["pixels"][0], 640, 480, focal=K[0, 0] * 1.6,
        factors=(0.4, 0.625, 1.0, 1.6), thresh=3.0)
    assert np.isclose(focal, K[0, 0])  # 1.6 * 0.625 = 1: the true focal length
    assert inliers.mean() > 0.95


# ---------------------------------------------------------------- bundle adjustment

def test_bundle_adjustment_removes_the_error_it_is_given(noisy_scene):
    rng = np.random.default_rng(5)
    K, X_true = noisy_scene["K"], noisy_scene["X"]
    n_cams, n_points = len(noisy_scene["poses"]), len(X_true)

    rotvecs = np.array([matrix_to_rotvec(R) for R, _ in noisy_scene["poses"]])
    tvecs = np.array([t for _, t in noisy_scene["poses"]])
    cam_idx = np.repeat(np.arange(n_cams), n_points)
    pt_idx = np.tile(np.arange(n_points), n_cams)
    observed = np.concatenate(noisy_scene["pixels"])
    focals = np.full(n_cams, K[0, 0])
    centres = np.tile(K[:2, 2], (n_cams, 1))

    def rms(rv, tv, f, pts):
        _, _, _, _, value = bundle_adjust(rv, tv, f, centres, pts, cam_idx, pt_idx, observed, max_nfev=1)
        return value

    # perturb everything: poses, focal lengths and points
    rv0 = rotvecs + 0.01 * rng.normal(size=rotvecs.shape)
    tv0 = tvecs + 0.05 * rng.normal(size=tvecs.shape)
    f0 = focals * 1.05
    X0 = X_true + 0.05 * rng.normal(size=X_true.shape)

    rv, tv, f, pts, final_rms = bundle_adjust(rv0, tv0, f0, centres, X0, cam_idx, pt_idx, observed, max_nfev=50)
    assert rms(rv0, tv0, f0, X0) > 5.0  # the starting point is well off
    assert final_rms < 0.8  # back to the level of the 0.5 px noise in the observations
    np.testing.assert_allclose(f, K[0, 0], rtol=0.02)
