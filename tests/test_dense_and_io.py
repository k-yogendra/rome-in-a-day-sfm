import cv2
import numpy as np

from romesfm.camera import intrinsics
from romesfm.dense import plane_sweep, voxel_downsample
from romesfm.export import crop_outliers, read_ply, write_ply
from romesfm.viewer import write_viewer
from romesfm.viz import look_at, render_points, view_from


def textured_plane_views(depth=5.0, baselines=(0.3, -0.3, 0.6), size=(240, 180), focal=200.0, seed=0):
    """A reference image of a textured plane facing the camera, and the same plane from shifted cameras."""
    rng = np.random.default_rng(seed)
    w, h = size
    texture = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 1.5)
    K = intrinsics(focal, w, h)
    normal = np.array([0.0, 0.0, 1.0])
    sources = []
    for b in baselines:
        t = np.array([-b, 0.0, 0.0])  # a camera moved by b along x sees the points shifted by -b
        H = K @ (np.eye(3) + np.outer(t, normal) / depth) @ np.linalg.inv(K)
        sources.append((cv2.warpPerspective(texture, H, (w, h)), K, np.eye(3), t))
    return texture, K, sources


def test_plane_sweep_finds_the_depth_of_a_plane():
    ref, K, sources = textured_plane_views(depth=5.0)
    depths = 1.0 / np.linspace(1 / 3.0, 1 / 9.0, 48)
    depth_map, score = plane_sweep(ref, K, sources, depths)
    centre = (slice(40, 140), slice(60, 180))  # away from the borders, where every source sees the plane
    assert abs(np.median(depth_map[centre]) - 5.0) < 0.05
    assert np.median(score[centre]) > 0.95
    assert np.mean(np.abs(depth_map[centre] - 5.0) < 0.15) > 0.9


def test_plane_sweep_interpolates_between_planes():
    # the true depth 5.0 is not one of the planes, yet the parabola fit lands near it
    ref, K, sources = textured_plane_views(depth=5.0)
    depths = 1.0 / np.linspace(1 / 4.2, 1 / 6.4, 6)
    assert np.min(np.abs(depths - 5.0)) > 0.1
    depth_map, _ = plane_sweep(ref, K, sources, depths)
    assert abs(np.median(depth_map[40:140, 60:180]) - 5.0) < 0.08


def test_voxel_downsample_merges_nearby_points():
    points = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [5.0, 5.0, 5.0]])
    colours = np.array([[10, 20, 30], [30, 40, 50], [200, 200, 200]], np.uint8)
    merged, merged_rgb = voxel_downsample(points, colours, size=0.5)
    assert len(merged) == 2
    near = merged[np.argmin(merged[:, 0])]
    np.testing.assert_allclose(near, [0.015, 0.015, 0.015])
    assert [20, 30, 40] in merged_rgb.tolist()


def test_ply_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(100, 3))
    colours = rng.integers(0, 255, size=(100, 3), dtype=np.uint8)
    write_ply(tmp_path / "cloud.ply", points, colours)
    read_points, read_colours = read_ply(tmp_path / "cloud.ply")
    np.testing.assert_allclose(read_points, points, atol=1e-6)
    np.testing.assert_array_equal(read_colours, colours)


def test_crop_outliers_removes_stray_points():
    rng = np.random.default_rng(1)
    points = np.concatenate([rng.normal(size=(500, 3)), [[1000.0, 0, 0]]])
    kept, _ = crop_outliers(points, np.zeros((501, 3), np.uint8))
    assert len(kept) == 500


def test_render_draws_near_points_over_far_ones():
    R, t = look_at(np.array([0.0, -5.0, 0.0]), np.zeros(3))
    points = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])  # the second point is nearer to the camera
    colours = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    image = render_points(points, colours, R, t, focal=100.0, size=(64, 48), splat=1)
    np.testing.assert_array_equal(image[24, 32], [0, 255, 0])


def test_view_from_keeps_the_cloud_in_frame():
    rng = np.random.default_rng(2)
    points = rng.uniform(-1, 1, size=(2000, 3)) * [3.0, 1.0, 2.0]
    R, t = view_from(points)
    cam = points @ R.T + t
    u, v = cam[:, 0] / cam[:, 2] * 640 + 320, cam[:, 1] / cam[:, 2] * 640 + 240
    assert (cam[:, 2] > 0).all()
    assert np.mean((u > 0) & (u < 640) & (v > 0) & (v < 480)) > 0.95


def test_viewer_is_one_self_contained_page(tmp_path):
    rng = np.random.default_rng(3)
    points = rng.normal(size=(1000, 3))
    colours = rng.integers(0, 255, size=(1000, 3), dtype=np.uint8)
    path = tmp_path / "view.html"
    write_viewer(path, points, colours, cameras=rng.normal(size=(5, 3)), title="test scene", max_points=300)
    page = path.read_text()
    assert "test scene" in page and "300 points, 5 cameras" in page
    assert "http://" not in page and "https://" not in page  # nothing is loaded from the network

    write_viewer(path, points, colours, note='photos by <a href="credits.csv">many people</a>')
    assert '<a href="credits.csv">many people</a>' in path.read_text()
