import numpy as np
import pytest
from conftest import FOCAL, HEIGHT, WIDTH, make_scene

from romesfm.alignment import apply_similarity, umeyama
from romesfm.camera import camera_centre
from romesfm.evaluate import compare_cameras
from romesfm.export import read_cameras, write_cameras
from romesfm.pipeline import plan_skeleton
from romesfm.sfm import Options, ReconstructionError, View, build_tracks, reconstruct


def synthetic_views(scene, focal_factor=1.0):
    """Views whose keypoint k is the image of scene point k, with a (possibly wrong) focal length guess."""
    rgb = np.zeros((len(scene["X"]), 3), np.uint8)
    return [View(f"cam{c}", WIDTH, HEIGHT, px.astype(np.float32), rgb, FOCAL * focal_factor)
            for c, px in enumerate(scene["pixels"])]


def all_pairs_matches(n_views, n_points, share=0.6, seed=0):
    """Every pair of views matches a random share of the points; keypoint k matches keypoint k."""
    rng = np.random.default_rng(seed)
    matches = {}
    for i in range(n_views):
        for j in range(i + 1, n_views):
            k = np.sort(rng.choice(n_points, int(share * n_points), replace=False))
            matches[(i, j)] = np.stack([k, k], axis=1)
    return matches


def test_tracks_link_matches_across_views():
    views = [View(str(v), 10, 10, np.zeros((4, 2), np.float32), np.zeros((4, 3), np.uint8), 10.0) for v in range(3)]
    #   view 0 kp 0 - view 1 kp 1 - view 2 kp 2 form one track; view 0 kp 3 - view 1 kp 3 another
    matches = {(0, 1): np.array([[0, 1], [3, 3]]), (1, 2): np.array([[1, 2]])}
    view_kp, view_track, n_tracks = build_tracks(views, matches)
    assert n_tracks == 2
    long_track = view_track[2][0]
    assert view_kp[0][view_track[0] == long_track] == [0]
    assert view_kp[1][view_track[1] == long_track] == [1]
    assert len(view_track[2]) == 1


def test_tracks_with_two_keypoints_of_one_view_are_dropped():
    views = [View(str(v), 10, 10, np.zeros((4, 2), np.float32), np.zeros((4, 3), np.uint8), 10.0) for v in range(3)]
    # keypoints 0 and 1 of view 0 both end up linked to keypoint 0 of view 2: a contradiction
    matches = {(0, 1): np.array([[0, 0]]), (1, 2): np.array([[0, 0]]), (0, 2): np.array([[1, 0]])}
    _, view_track, n_tracks = build_tracks(views, matches)
    assert n_tracks == 0 and all(len(t) == 0 for t in view_track)


@pytest.mark.parametrize("focal_factor", [1.0, 1.25])
def test_reconstruction_recovers_cameras_points_and_focal_length(focal_factor):
    scene = make_scene(n_points=400, n_cameras=8, noise=0.3, seed=2)
    views = synthetic_views(scene, focal_factor)
    rec = reconstruct(views, all_pairs_matches(8, 400), options=Options(seed=1))

    assert len(rec.cameras) == 8
    assert rec.rms < 1.0
    assert len(rec.points) > 300

    # camera positions agree with the truth up to a similarity transform
    truth = np.array([camera_centre(R, t) for R, t in scene["poses"]])
    estimate = rec.centres(sorted(rec.cameras))
    s, R, t = umeyama(estimate, truth)
    error = np.linalg.norm(apply_similarity(s, R, t, estimate) - truth, axis=1)
    assert error.max() < 0.05  # the cameras are 7 units from the scene

    # the focal length is found even from a guess that is 25% off
    np.testing.assert_allclose(rec.focal, FOCAL, rtol=0.03)


def test_skeleton_reconstruction_attaches_the_other_views():
    scene = make_scene(n_points=400, n_cameras=8, noise=0.3, seed=3)
    views = synthetic_views(scene)
    rec = reconstruct(views, all_pairs_matches(8, 400), skeleton=[1, 2, 3, 4, 5, 6])
    assert sorted(rec.registered) == [1, 2, 3, 4, 5, 6]
    assert sorted(rec.attached) == [0, 7]

    metrics = compare_cameras(
        rec, ref_ids=np.arange(8), ref_K=np.array([scene["K"]] * 8),
        ref_R=np.array([R for R, _ in scene["poses"]]), ref_t=np.array([t for _, t in scene["poses"]]),
        view_ids=np.arange(8))
    assert metrics is None  # fewer than 10 cameras: not enough for a meaningful comparison


def test_a_mostly_flat_scene_still_reconstructs():
    # a facade: nine points in ten lie on one plane, so a homography explains every pair almost entirely
    scene = make_scene(n_points=400, n_cameras=6, noise=0.3, seed=5, flat=0.9)
    rec = reconstruct(synthetic_views(scene), all_pairs_matches(6, 400))
    assert len(rec.cameras) == 6

    truth = np.array([camera_centre(R, t) for R, t in scene["poses"]])
    estimate = rec.centres(sorted(rec.cameras))
    s, R, t = umeyama(estimate, truth)
    assert np.linalg.norm(apply_similarity(s, R, t, estimate) - truth, axis=1).max() < 0.1


def test_cameras_file_round_trip(tmp_path):
    scene = make_scene(n_points=400, n_cameras=6, noise=0.3, seed=4)
    views = synthetic_views(scene)
    rec = reconstruct(views, all_pairs_matches(6, 400), skeleton=[0, 1, 2, 3, 4])
    write_cameras(tmp_path / "cameras.csv", rec)
    cameras = read_cameras(tmp_path / "cameras.csv")
    assert set(cameras) == {views[v].name for v in rec.cameras}
    for v in rec.cameras:
        R, centre, focal = cameras[views[v].name]
        np.testing.assert_allclose(R, rec.R[v], atol=1e-5)
        np.testing.assert_allclose(centre, camera_centre(rec.R[v], rec.t[v]), atol=1e-4)
        assert np.isclose(focal, rec.focal[v], atol=0.06)


def test_reconstruction_needs_parallax():
    scene = make_scene(n_points=200, n_cameras=2)
    views = synthetic_views(scene)
    views[1] = views[0]  # the same photo twice: every match fits the identity homography
    k = np.arange(200)
    with pytest.raises(ReconstructionError):
        reconstruct(views, {(0, 1): np.stack([k, k], axis=1)})


def test_plan_skeleton_keeps_interior_photos_and_strong_leaf_links():
    # a chain 0 - 1 - 2 - 3 with two leaves (4, 5) attached to 1 and 2, plus a weak extra link 4 - 2
    edges = np.array([[0, 1], [1, 2], [2, 3], [1, 4], [2, 5], [2, 4]])
    weights = np.array([50, 80, 40, 60, 70, 25])
    skeleton, pairs = plan_skeleton(6, edges, weights, leaf_links=1)
    np.testing.assert_array_equal(skeleton, [1, 2])
    kept = {tuple(p) for p in pairs.tolist()}
    assert (1, 2) in kept  # the link inside the skeleton
    assert (1, 4) in kept and (2, 4) not in kept  # each leaf keeps only its strongest link
