"""Dense reconstruction by plane-sweep stereo.

The sparse model holds a few thousand points; the photos hold far more. With the cameras known, the depth of
almost every pixel can be found by trial: assume a depth, look up where that 3D point would appear in
neighbouring photos, and compare the image patches. The depth at which the patches agree best is kept
(Collins, "A space-sweep approach to true multi-image matching", 1996).

All pixels of a photo are tested against one depth at a time, because the points of a plane parallel to the
image are related to a neighbouring photo by a homography, so one image warp compares a whole depth plane.
Depth maps of different photos are then cross-checked, and only pixels on which several photos agree become
points.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .camera import depth as point_depth
from .features import load_image
from .triangulation import triangulation_angle


def select_views(rec, n_images):
    """The bundle adjusted photos that observe the most sparse points."""
    ranked = sorted(rec.registered, key=lambda v: (-len(rec.visible[v]), v))
    return sorted(ranked[:n_images])


def choose_sources(rec, ref, candidates, n_sources=4, min_shared=30):
    """Neighbouring photos to compare a reference photo with.

    A good neighbour shares many points with the reference and sees them from a slightly different direction:
    too small an angle gives no depth resolution, too large an angle changes the appearance of the patches.
    """
    scored = []
    for s in candidates:
        if s == ref:
            continue
        shared = np.intersect1d(rec.visible[ref], rec.visible[s], assume_unique=True)
        if len(shared) < min_shared:
            continue
        angle = triangulation_angle(rec.points[shared], rec.R[ref], rec.t[ref], rec.R[s], rec.t[s])
        weight = np.where(angle <= 30.0, np.minimum(angle / 8.0, 1.0), (30.0 / np.maximum(angle, 30.0)) ** 2)
        scored.append((float(weight.sum()), s))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [s for _, s in scored[:n_sources]]


def plane_sweep(ref, K_ref, sources, depths, window=7):
    """Depth map of a reference image by sweeping fronto-parallel planes through the scene.

    Args:
        ref: (h, w) float32 grey reference image.
        K_ref: its intrinsics.
        sources: list of ``(image, K, R, t)`` with (R, t) the pose of the source camera relative to the
            reference camera, ``X_source = R X_ref + t``.
        depths: (D,) candidate depths along the reference camera's axis, evenly spaced in inverse depth.
        window: side of the square patch compared at every pixel.

    Returns:
        ``(depth, score)``: per pixel, the best depth and its photo-consistency. The score is the
        zero-mean normalised cross-correlation of the patches, averaged over the two sources that agree
        best; it lies in [-1, 1] and does not depend on exposure or contrast. The depth is interpolated
        between planes by fitting a parabola to the scores around the best one.
    """
    h, w = ref.shape
    box = (window, window)
    K_inv = np.linalg.inv(K_ref)
    normal = np.array([0.0, 0.0, 1.0])  # the swept planes face the reference camera
    ref_mean = cv2.blur(ref, box)
    ref_var = cv2.blur(ref * ref, box) - ref_mean ** 2
    ones = [np.ones(src[0].shape, np.float32) for src in sources]

    # the depths are evenly spaced in inverse depth; all bookkeeping below is per pixel
    inverse = 1.0 / np.asarray(depths, dtype=np.float64)
    best = np.full((h, w), -1.0, np.float32)  # best score so far
    best_k = np.zeros((h, w), np.int32)  # the plane it was found at
    before = np.full((h, w), -1.0, np.float32)  # score one plane before the best
    after = np.full((h, w), -1.0, np.float32)  # score one plane after the best
    previous = np.full((h, w), -1.0, np.float32)  # score at the previous plane
    for k, d in enumerate(depths):
        scores = []
        for (image, K, R, t), full in zip(sources, ones, strict=True):
            # the plane at depth d maps reference pixels to source pixels by this homography
            H = K @ (R + np.outer(t, normal) / d) @ K_inv
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            warped = cv2.warpPerspective(image, H, (w, h), flags=flags)
            inside = cv2.blur(cv2.warpPerspective(full, H, (w, h), flags=flags), box) > 0.999
            mean = cv2.blur(warped, box)
            var = cv2.blur(warped * warped, box) - mean ** 2
            cov = cv2.blur(ref * warped, box) - ref_mean * mean
            ncc = cov / np.sqrt(np.maximum(ref_var * var, 1e-6))
            scores.append(np.where(inside, ncc, -1.0))
        scores = np.sort(np.stack(scores), axis=0)
        score = scores[-2:].mean(axis=0)  # the two sources that agree best: tolerates an occluded view

        just_passed = best_k == k - 1  # pixels whose best plane was the previous one: this is its "after"
        after[just_passed] = score[just_passed]
        better = score > best
        best[better], best_k[better] = score[better], k
        before[better], after[better] = previous[better], -1.0
        previous = score

    # refine between planes: the peak of the parabola through the best score and its two neighbours
    curvature = before - 2 * best + after
    usable = (before > -1) & (after > -1) & (curvature < 0)
    offset = np.where(usable, 0.5 * (before - after) / np.where(usable, curvature, 1.0), 0.0)
    step = inverse[1] - inverse[0] if len(inverse) > 1 else 0.0
    best_depth = 1.0 / (inverse[best_k] + np.clip(offset, -0.5, 0.5) * step)
    return best_depth.astype(np.float32), best


def _backproject(depth_map, mask, K, R, t):
    """World coordinates of the masked pixels of a depth map, with their (row, col)."""
    rows, cols = np.nonzero(mask)
    z = depth_map[rows, cols].astype(np.float64)
    rays = np.column_stack([cols, rows, np.ones(len(rows))]) @ np.linalg.inv(K).T
    return (rays * z[:, None] - t) @ R, rows, cols  # X = R^T (X_cam - t)


def voxel_downsample(points, colours, size):
    """One point per cube of side ``size``: the mean position and colour of the points that fall in it."""
    keys = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean_xyz = np.stack([np.bincount(inverse, points[:, k]) for k in range(3)], axis=1) / counts[:, None]
    mean_rgb = np.stack([np.bincount(inverse, colours[:, k]) for k in range(3)], axis=1) / counts[:, None]
    return mean_xyz, mean_rgb.astype(np.uint8)


def densify(rec, paths, long_side, n_images=64, n_sources=4, n_depths=128, window=7, min_score=0.6,
            tolerance=0.005, min_consistent=2, min_texture=4.0, stride=1, workers=8, log=None):
    """Dense point cloud of a reconstruction.

    Args:
        rec: a :class:`romesfm.sfm.Reconstruction`.
        paths: image file of every view of the reconstruction.
        long_side: size the photos were loaded at when their features were extracted.
        n_images: number of photos that get a depth map.
        n_sources: neighbours each of them is compared with.
        n_depths: depth planes per photo, spaced evenly in inverse depth.
        min_score: photo-consistency a pixel needs to be kept.
        tolerance: two depth maps agree on a point when their depths differ by less than this fraction.
        min_consistent: number of other depth maps that must agree with a pixel.
        min_texture: grey-level standard deviation a patch needs (flat sky and walls carry no signal).
        stride: keep every stride-th pixel in each direction.

    Returns:
        ``(points, colours)``: (N, 3) float64 and (N, 3) uint8.
    """
    log = log or (lambda text: None)
    candidates = select_views(rec, n_images)
    sources = {v: choose_sources(rec, v, candidates, n_sources) for v in candidates}
    selected = [v for v in candidates if len(sources[v]) >= 2]  # a depth map needs two neighbours to compare
    if not selected:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)

    colour = {v: load_image(paths[v], long_side) for v in candidates}
    grey = {v: cv2.cvtColor(colour[v], cv2.COLOR_RGB2GRAY).astype(np.float32) for v in candidates}

    def sweep(v):
        z = point_depth(rec.R[v], rec.t[v], rec.points[rec.visible[v]])
        near, far = 0.8 * np.quantile(z, 0.02), 1.25 * np.quantile(z, 0.98)
        depths = 1.0 / np.linspace(1.0 / near, 1.0 / far, n_depths)  # even steps in inverse depth
        neighbours = []
        for s in sources[v]:
            R = rec.R[s] @ rec.R[v].T  # pose of s relative to v
            neighbours.append((grey[s], rec.K(s), R, rec.t[s] - R @ rec.t[v]))
        depth_map, score = plane_sweep(grey[v], rec.K(v), neighbours, depths, window)
        mean = cv2.blur(grey[v], (window, window))
        texture = np.sqrt(np.maximum(cv2.blur(grey[v] ** 2, (window, window)) - mean ** 2, 0))
        return depth_map, (score > min_score) & (texture > min_texture)

    with ThreadPoolExecutor(max_workers=workers) as pool:  # OpenCV releases the GIL
        maps = dict(zip(selected, pool.map(sweep, selected), strict=True))
    log(f"plane sweep: {len(selected)} depth maps of {n_depths} planes")

    # keep the pixels whose depth is confirmed by the depth maps of other photos
    all_points, all_colours = [], []
    for v in selected:
        depth_map, mask = maps[v]
        if stride > 1:
            keep = np.zeros_like(mask)
            keep[::stride, ::stride] = True
            mask = mask & keep
        X, rows, cols = _backproject(depth_map, mask, rec.K(v), rec.R[v], rec.t[v])
        agree = np.zeros(len(X), dtype=np.int64)
        for s in sources[v]:
            if s not in maps:
                continue
            other_depth, other_mask = maps[s]
            X_cam = X @ rec.R[s].T + rec.t[s]
            z = X_cam[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                uv = X_cam[:, :2] / z[:, None] * rec.focal[s] + rec.views[s].centre
            c, r = np.round(uv[:, 0]), np.round(uv[:, 1])
            h, w = other_depth.shape
            ok = (z > 0) & (c >= 0) & (c < w) & (r >= 0) & (r < h)
            ci, ri = c[ok].astype(int), r[ok].astype(int)
            same = other_mask[ri, ci] & (np.abs(other_depth[ri, ci] - z[ok]) < tolerance * z[ok])
            agree[np.flatnonzero(ok)[same]] += 1
        confirmed = agree >= min(min_consistent, len(sources[v]))
        all_points.append(X[confirmed])
        all_colours.append(colour[v][rows[confirmed], cols[confirmed]])

    points, colours = np.concatenate(all_points), np.concatenate(all_colours)
    log(f"fusion: {len(points):,} pixels confirmed by {min_consistent} or more other photos")
    return points, colours
