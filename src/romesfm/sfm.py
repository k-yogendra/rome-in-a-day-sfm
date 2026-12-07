"""Incremental Structure from Motion.

Given the keypoints of a set of photos and verified matches between pairs of them, recover every camera's
pose and focal length and a sparse cloud of 3D points:

1. link the pairwise matches into tracks (one track is one physical point seen in several photos);
2. start from a pair of photos with many matches and real parallax;
3. repeatedly add the photo that sees the most points already in the model (pose from 2D-3D
   correspondences), then triangulate the points it shares with photos placed earlier;
4. run bundle adjustment whenever the model has grown by a fixed factor, and drop observations that no
   longer fit.

Photos outside the chosen subset can be attached at the end by pose estimation alone, which is how a small
skeleton of well-connected photos carries a whole landmark.
"""

from dataclasses import dataclass, field

import numpy as np

from .bundle import bundle_adjust
from .camera import (
    camera_centre,
    depth,
    intrinsics,
    matrix_to_rotvec,
    projection_matrix,
    reprojection_error,
    rotvec_to_matrix,
)
from .epipolar import fundamental_plane_parallax, ransac_fundamental, relative_pose
from .graph import UnionFind
from .homography import homography_ratio
from .pnp import pose_with_focal_search, refine_pose
from .triangulation import triangulate_points, triangulation_angle


class ReconstructionError(RuntimeError):
    """Raised when no reconstruction can be started from the given photos."""


@dataclass
class View:
    """One photo as the reconstruction sees it."""

    name: str
    width: int
    height: int
    xy: np.ndarray  # (n, 2) keypoint positions in pixels
    rgb: np.ndarray  # (n, 3) uint8 colour under each keypoint
    focal: float  # focal length in pixels: a guess, or the EXIF value
    focal_known: bool = False  # True when the focal length comes from EXIF and is kept fixed

    @property
    def centre(self):
        return np.array([(self.width - 1) / 2.0, (self.height - 1) / 2.0])


@dataclass
class Options:
    """Settings of the incremental reconstruction."""

    reproj_thresh: float = 4.0  # pixels: an observation further than this from its point is an outlier
    min_angle: float = 2.0  # degrees between the two rays of a newly triangulated point
    min_inliers: int = 15  # 2D-3D correspondences needed to place a photo
    init_candidates: int = 40  # strongest pairs examined when choosing the initial pair
    max_homography_ratio: float = 0.8  # initial pairs explained this well by a homography are a last resort
    ba_growth: float = 1.25  # bundle adjustment each time the number of cameras has grown by this factor
    ba_max_nfev: int = 25  # solver iterations per bundle adjustment
    focal_factors: tuple = (0.6, 0.8, 1.0, 1.3, 1.7)  # focal lengths tried for a photo without EXIF
    focal_limits: tuple = (0.35, 4.0)  # plausible focal lengths, in long sides
    focal_guess_weight: float = 0.02  # how strongly the initial pair holds on to its focal length guess
    max_partners: int = 12  # placed photos a new photo triangulates with
    max_models: int = 4  # restarts from the photos a model could not reach; the largest model is returned
    seed: int = 0


@dataclass
class Reconstruction:
    """Cameras and points recovered from a set of photos."""

    views: list
    registered: list  # photos placed and bundle adjusted, in the order they were added
    attached: list  # photos placed afterwards by pose estimation only
    R: dict  # photo -> (3, 3) rotation, world to camera
    t: dict  # photo -> (3,) translation
    focal: np.ndarray  # (n_views,) focal length in pixels
    points: np.ndarray  # (P, 3)
    colours: np.ndarray  # (P, 3) uint8
    visible: dict  # photo -> indices of the points it observes
    rms: float  # root-mean-square reprojection error in pixels
    history: list = field(default_factory=list)  # (cameras, points, rms) after every bundle adjustment

    @property
    def cameras(self):
        """Every placed photo: the bundle adjusted ones first, then the attached ones."""
        return self.registered + self.attached

    def K(self, v):
        return intrinsics(self.focal[v], self.views[v].width, self.views[v].height)

    def P(self, v):
        return projection_matrix(self.K(v), self.R[v], self.t[v])

    def centres(self, cameras=None):
        """Camera positions (n, 3) of the given photos (default: all placed photos)."""
        cameras = self.cameras if cameras is None else cameras
        return np.array([camera_centre(self.R[v], self.t[v]) for v in cameras]).reshape(-1, 3)

    def transformed(self, s, R, t):
        """The same model in new world coordinates ``X' = s R X + t``; the photos see exactly what they saw."""
        new_R = {v: self.R[v] @ R.T for v in self.cameras}
        new_t = {v: s * self.t[v] - new_R[v] @ t for v in self.cameras}
        return Reconstruction(self.views, self.registered, self.attached, new_R, new_t, self.focal,
                              s * self.points @ R.T + t, self.colours, self.visible, self.rms, self.history)


def build_tracks(views, matches):
    """Link pairwise matches into tracks.

    Keypoints connected by a chain of matches show the same physical point. A track that ends up with two
    keypoints of the same photo contradicts itself and is dropped.

    Args:
        views: list of :class:`View`.
        matches: dict ``(i, j) -> (M, 2)`` keypoint index pairs between photos i and j.

    Returns:
        ``(view_kp, view_track, n_tracks)``. For every photo, ``view_kp[v]`` are the keypoints that belong to
        a track and ``view_track[v]`` the track of each, both sorted by track id.
    """
    offsets = np.concatenate([[0], np.cumsum([len(v.xy) for v in views])]).astype(np.int64)
    if not matches:
        empty = [np.zeros(0, np.int64) for _ in views]
        return empty, list(empty), 0

    # 1. union-find over all keypoints: every match joins two of them
    uf = UnionFind(int(offsets[-1]))
    linked = []
    for (i, j), m in matches.items():
        nodes = np.asarray(m, dtype=np.int64) + [offsets[i], offsets[j]]  # keypoint ids across the collection
        linked.append(nodes.ravel())
        for a, b in nodes.tolist():
            uf.union(a, b)
    nodes = np.unique(np.concatenate(linked))
    roots = np.array([uf.find(int(a)) for a in nodes], dtype=np.int64)
    view_of = np.searchsorted(offsets, nodes, side="right") - 1

    # 2. drop tracks that contain the same photo twice
    order = np.lexsort((view_of, roots))
    r, v = roots[order], view_of[order]
    clash = (r[1:] == r[:-1]) & (v[1:] == v[:-1])
    keep = ~np.isin(roots, r[1:][clash])
    nodes, roots, view_of = nodes[keep], roots[keep], view_of[keep]

    # 3. number the tracks 0, 1, 2, ... and split them by photo
    _, track = np.unique(roots, return_inverse=True)
    view_kp, view_track = [], []
    for v in range(len(views)):
        mine = np.flatnonzero(view_of == v)
        mine = mine[np.argsort(track[mine], kind="stable")]
        view_kp.append(nodes[mine] - offsets[v])
        view_track.append(track[mine])
    return view_kp, view_track, int(track.max()) + 1 if len(track) else 0


class IncrementalSfM:
    """State of a reconstruction while it grows. Use :func:`reconstruct` unless you need the steps."""

    def __init__(self, views, matches, options=None, log=None, tracks=None):
        self.views = views
        self.matches = matches
        self.options = options or Options()
        self.log = log or (lambda text: None)

        self.view_kp, self.view_track, n_tracks = tracks or build_tracks(views, matches)
        self.active = [np.zeros(len(k), dtype=bool) for k in self.view_kp]  # observations used by the model
        self.points = np.zeros((n_tracks, 3))
        self.has_point = np.zeros(n_tracks, dtype=bool)

        self.neighbours = {v: set() for v in range(len(views))}  # photos each photo has matches with
        for i, j in matches:
            self.neighbours[i].add(j)
            self.neighbours[j].add(i)

        self.R, self.t = {}, {}
        self.focal = np.array([v.focal for v in views], dtype=np.float64)
        self.registered, self.attached = [], []
        self.history = []
        self.rms = float("nan")

    # ------------------------------------------------------------------ small helpers

    def K(self, v):
        return intrinsics(self.focal[v], self.views[v].width, self.views[v].height)

    def P(self, v):
        return projection_matrix(self.K(v), self.R[v], self.t[v])

    def _xy(self, v, rows):
        """Pixels of the keypoints behind rows of ``view_track[v]``."""
        return self.views[v].xy[self.view_kp[v][rows]].astype(np.float64)

    def _fits(self, v, X, x):
        """Which points X project within the threshold of their pixels x in photo v, in front of the camera."""
        with np.errstate(invalid="ignore", divide="ignore"):
            error = reprojection_error(self.P(v), X, x)
        return (np.nan_to_num(error, nan=np.inf) < self.options.reproj_thresh) & (depth(self.R[v], self.t[v], X) > 0)

    def _seen_points(self, v):
        """Number of keypoints of photo v whose track already has a 3D point."""
        return int(self.has_point[self.view_track[v]].sum())

    # ------------------------------------------------------------------ step 2: the initial pair

    def _guess_focal_scale(self, F, i, j):
        """Scale the focal length guesses of a pair so that F becomes as close to an essential matrix as it can.

        With the right intrinsics ``K2^T F K1`` has two equal singular values, so of a few scale factors the one
        that brings the two closest together is the best candidate. When both cameras point at the same spot,
        as photos of a landmark often do, the two values stay close whatever the focal length and say nothing
        about it; a small penalty on moving away from the guess then keeps the guess. Photos with an EXIF
        focal length are left alone.
        """
        best_factor, best_cost = 1.0, np.inf
        for factor in self.options.focal_factors:
            fi = self.focal[i] * (1.0 if self.views[i].focal_known else factor)
            fj = self.focal[j] * (1.0 if self.views[j].focal_known else factor)
            Ki = intrinsics(fi, self.views[i].width, self.views[i].height)
            Kj = intrinsics(fj, self.views[j].width, self.views[j].height)
            s = np.linalg.svd(Kj.T @ F @ Ki, compute_uv=False)
            cost = (s[0] - s[1]) / (s[0] + s[1]) + self.options.focal_guess_weight * abs(np.log(factor))
            if cost < best_cost:
                best_factor, best_cost = factor, cost
        return best_factor

    def _initialise(self, allowed):
        opt = self.options
        allowed = set(allowed)
        pairs = sorted(((len(m), i, j) for (i, j), m in self.matches.items() if i in allowed and j in allowed),
                       reverse=True)
        # A pair that one homography explains has little parallax (a flat scene, or a camera that only
        # turned), which makes a shaky start. Such pairs are kept apart and only used if there is no other.
        best = {"parallax": None, "flat": None}
        for _, i, j in pairs[:opt.init_candidates]:
            common, rows_i, rows_j = np.intersect1d(self.view_track[i], self.view_track[j],
                                                    assume_unique=True, return_indices=True)
            if len(common) < 2 * opt.min_inliers:
                continue
            x1, x2 = self._xy(i, rows_i), self._xy(j, rows_j)
            ratio, H, _, _ = homography_ratio(x1, x2, thresh=opt.reproj_thresh / 2, iters=200, seed=opt.seed)
            if ratio <= opt.max_homography_ratio:
                kind = "parallax"
                F, inliers = ransac_fundamental(x1, x2, thresh=opt.reproj_thresh / 2, iters=500, seed=opt.seed)
            else:  # the eight-point algorithm is unreliable on a plane: build F from the plane's homography
                kind = "flat"
                F, inliers = fundamental_plane_parallax(H, x1, x2, thresh=opt.reproj_thresh / 2, iters=500,
                                                        seed=opt.seed)
            if F is None or inliers.sum() < 2 * opt.min_inliers:
                continue

            factor = self._guess_focal_scale(F, i, j)
            fi = self.focal[i] * (1.0 if self.views[i].focal_known else factor)
            fj = self.focal[j] * (1.0 if self.views[j].focal_known else factor)
            Ki = intrinsics(fi, self.views[i].width, self.views[i].height)
            Kj = intrinsics(fj, self.views[j].width, self.views[j].height)
            R, t, X, in_front = relative_pose(F, Ki, Kj, x1[inliers], x2[inliers])

            eye, zero = np.eye(3), np.zeros(3)
            with np.errstate(invalid="ignore", divide="ignore"):
                err_i = reprojection_error(projection_matrix(Ki, eye, zero), X, x1[inliers])
                err_j = reprojection_error(projection_matrix(Kj, R, t), X, x2[inliers])
                angle = triangulation_angle(X, eye, zero, R, t)
            good = (in_front & (np.nan_to_num(err_i, nan=np.inf) < opt.reproj_thresh)
                    & (np.nan_to_num(err_j, nan=np.inf) < opt.reproj_thresh) & (angle > opt.min_angle))
            if good.sum() < 2 * opt.min_inliers:
                continue
            # many points seen under a wide angle make a stable start
            score = good.sum() * min(np.median(angle[good]), 15.0)
            if best[kind] is None or score > best[kind]["score"]:
                best[kind] = dict(score=score, i=i, j=j, R=R, t=t, fi=fi, fj=fj, X=X[good],
                                  tracks=common[inliers][good], rows_i=rows_i[inliers][good],
                                  rows_j=rows_j[inliers][good], angle=float(np.median(angle[good])), ratio=ratio)
        best = best["parallax"] or best["flat"]
        if best is None:
            raise ReconstructionError("no pair of photos with enough matches and parallax to start from")

        i, j = best["i"], best["j"]
        self.R[i], self.t[i] = np.eye(3), np.zeros(3)
        self.R[j], self.t[j] = best["R"], best["t"]
        self.focal[i], self.focal[j] = best["fi"], best["fj"]
        self.points[best["tracks"]] = best["X"]
        self.has_point[best["tracks"]] = True
        self.active[i][best["rows_i"]] = True
        self.active[j][best["rows_j"]] = True
        self.registered = [i, j]
        self.log(f"initial pair: {self.views[i].name} and {self.views[j].name}, {len(best['X'])} points, "
                 f"median angle {best['angle']:.1f} deg, homography ratio {best['ratio']:.2f}")

    # ------------------------------------------------------------------ step 3: add one photo

    def _register(self, v, triangulate=True):
        """Place photo v from the points it sees; returns False if it cannot be placed reliably."""
        opt = self.options
        view = self.views[v]
        rows = np.flatnonzero(self.has_point[self.view_track[v]])
        if len(rows) < opt.min_inliers:
            return False
        X, x = self.points[self.view_track[v][rows]], self._xy(v, rows)

        factors = (1.0,) if view.focal_known else opt.focal_factors
        R, t, focal, inliers = pose_with_focal_search(X, x, view.width, view.height, self.focal[v], factors,
                                                      thresh=1.5 * opt.reproj_thresh, seed=opt.seed + v)
        if R is None or inliers.sum() < opt.min_inliers:
            return False
        if not view.focal_known:  # polish the pose together with the focal length
            R_f, t_f, focal_f = refine_pose(R, t, focal, view.centre, X[inliers], x[inliers], refine_focal=True)
            long_side = max(view.width, view.height)
            if opt.focal_limits[0] * long_side < focal_f < opt.focal_limits[1] * long_side:
                R, t, focal = R_f, t_f, focal_f

        self.R[v], self.t[v], self.focal[v] = R, t, focal
        fits = self._fits(v, X, x)
        if fits.sum() < opt.min_inliers:
            del self.R[v], self.t[v]
            self.focal[v] = view.focal
            return False
        self.active[v][rows[fits]] = True
        if triangulate:
            self.registered.append(v)
            self._triangulate(v)
        else:
            self.attached.append(v)
        return True

    def _triangulate(self, v):
        """Create points for the tracks photo v shares with placed neighbours and that have no point yet."""
        opt = self.options
        rows_v = np.flatnonzero(~self.has_point[self.view_track[v]])
        if len(rows_v) == 0:
            return 0
        tracks_v = self.view_track[v][rows_v]
        partners = []
        for u in self.neighbours[v]:
            if u not in self.R or u in self.attached:
                continue
            common, a, b = np.intersect1d(tracks_v, self.view_track[u], assume_unique=True, return_indices=True)
            if len(common):
                partners.append((len(common), u, common, rows_v[a], b))
        partners.sort(key=lambda p: (-p[0], p[1]))  # the neighbour with the most shared tracks first

        created = 0
        for _, u, common, rv, ru in partners[:opt.max_partners]:
            todo = ~self.has_point[common]  # an earlier partner may have produced some already
            if not todo.any():
                continue
            common, rv, ru = common[todo], rv[todo], ru[todo]
            xv, xu = self._xy(v, rv), self._xy(u, ru)
            X = triangulate_points(self.P(v), self.P(u), xv, xu)
            finite = np.isfinite(X).all(axis=1)
            X = np.where(finite[:, None], X, 0.0)
            good = (finite & self._fits(v, X, xv) & self._fits(u, X, xu)
                    & (triangulation_angle(X, self.R[v], self.t[v], self.R[u], self.t[u]) > opt.min_angle))
            self.points[common[good]] = X[good]
            self.has_point[common[good]] = True
            self.active[v][rv[good]] = True
            self.active[u][ru[good]] = True
            created += int(good.sum())
        return created

    # ------------------------------------------------------------------ step 4: refine and clean

    def _activate(self):
        """Switch on observations of existing points that agree with their camera."""
        for v in self.registered:
            rows = np.flatnonzero(self.has_point[self.view_track[v]] & ~self.active[v])
            if len(rows):
                fits = self._fits(v, self.points[self.view_track[v][rows]], self._xy(v, rows))
                self.active[v][rows[fits]] = True

    def _filter(self):
        """Switch off observations that no longer fit, and drop points left with fewer than two."""
        seen = np.zeros(len(self.points), dtype=np.int64)
        for v in self.registered:
            rows = np.flatnonzero(self.active[v])
            fits = self._fits(v, self.points[self.view_track[v][rows]], self._xy(v, rows))
            self.active[v][rows[~fits]] = False
            seen[self.view_track[v][rows[fits]]] += 1
        self.has_point &= seen >= 2
        for v in self.registered + self.attached:
            self.active[v] &= self.has_point[self.view_track[v]]

    def _observations(self):
        """Every active observation of the bundle adjusted cameras: camera index, track id, pixel."""
        cam_idx, tracks, pixels = [], [], []
        for c, v in enumerate(self.registered):
            rows = np.flatnonzero(self.active[v])
            cam_idx.append(np.full(len(rows), c))
            tracks.append(self.view_track[v][rows])
            pixels.append(self._xy(v, rows))
        return np.concatenate(cam_idx), np.concatenate(tracks), np.concatenate(pixels)

    def _bundle_adjust(self):
        cams = self.registered
        cam_idx, tracks, pixels = self._observations()
        point_ids, pt_idx = np.unique(tracks, return_inverse=True)
        rotvecs = np.array([matrix_to_rotvec(self.R[v]) for v in cams])
        tvecs = np.array([self.t[v] for v in cams])
        centres = np.array([self.views[v].centre for v in cams])
        free_focal = np.array([not self.views[v].focal_known for v in cams]) & (len(cams) >= 3)

        rotvecs, tvecs, focals, points, rms = bundle_adjust(
            rotvecs, tvecs, self.focal[cams], centres, self.points[point_ids], cam_idx, pt_idx, pixels,
            refine_focal=free_focal, max_nfev=self.options.ba_max_nfev)

        lo, hi = self.options.focal_limits
        for c, v in enumerate(cams):
            self.R[v], self.t[v] = rotvec_to_matrix(rotvecs[c]), tvecs[c]
            long_side = max(self.views[v].width, self.views[v].height)
            self.focal[v] = float(np.clip(focals[c], lo * long_side, hi * long_side))
        self.points[point_ids] = points
        return rms

    def _refine(self):
        """Bundle adjustment, then outlier removal, then a new attempt at everything that did not fit before."""
        self.rms = self._bundle_adjust()
        self._filter()
        self._activate()
        for v in self.registered:
            self._triangulate(v)
        self.history.append((len(self.registered), int(self.has_point.sum()), self.rms))
        self.log(f"bundle adjustment: {len(self.registered)} cameras, {int(self.has_point.sum()):,} points, "
                 f"rms {self.rms:.2f} px")

    # ------------------------------------------------------------------ the loop

    def run(self, allowed=None):
        """Reconstruct the photos in ``allowed`` (default: all of them)."""
        opt = self.options
        allowed = list(range(len(self.views))) if allowed is None else list(allowed)
        self._initialise(allowed)
        self._refine()
        adjusted_at = len(self.registered)
        waiting = set(allowed) - set(self.registered)
        failed = set()

        while True:
            candidates = sorted(waiting - failed)
            v = max(candidates, key=self._seen_points, default=None)  # the photo that sees the most points
            if v is None or self._seen_points(v) < opt.min_inliers:
                if len(self.registered) > adjusted_at:  # the model changed since the last refinement: retry
                    self._refine()
                    adjusted_at = len(self.registered)
                    failed.clear()
                    continue
                break
            if self._register(v):
                waiting.discard(v)
                if len(self.registered) >= opt.ba_growth * adjusted_at:
                    self._refine()
                    adjusted_at = len(self.registered)
                    failed.clear()
            else:
                failed.add(v)
        self._refine()  # a last pass over the finished model
        return self

    def attach(self, others):
        """Place more photos by pose estimation alone: no new points, no bundle adjustment."""
        placed = 0
        for v in sorted(others, key=lambda v: (-self._seen_points(v), v)):
            if v not in self.R and self._register(v, triangulate=False):
                placed += 1
        self.log(f"attached {placed} of {len(list(others))} further photos by pose estimation")
        return self

    def result(self):
        """Pack the current state into a :class:`Reconstruction`."""
        ids = np.flatnonzero(self.has_point)
        index_of = -np.ones(len(self.points), dtype=np.int64)
        index_of[ids] = np.arange(len(ids))

        colour_sum = np.zeros((len(ids), 3))
        colour_n = np.zeros(len(ids))
        visible = {}
        for v in self.registered + self.attached:
            rows = np.flatnonzero(self.active[v])
            idx = index_of[self.view_track[v][rows]]
            visible[v] = idx
            if v in self.attached:
                continue
            colour_sum[idx] += self.views[v].rgb[self.view_kp[v][rows]]
            colour_n[idx] += 1
        colours = (colour_sum / np.maximum(colour_n, 1)[:, None]).astype(np.uint8)

        return Reconstruction(views=self.views, registered=list(self.registered), attached=list(self.attached),
                              R=dict(self.R), t=dict(self.t), focal=self.focal.copy(), points=self.points[ids],
                              colours=colours, visible=visible, rms=self.rms, history=list(self.history))


def reconstruct(views, matches, skeleton=None, options=None, log=None):
    """Reconstruct cameras and points from keypoints and verified pairwise matches.

    A model can only grow into photos that see enough of its points, so a weakly linked set of photos may
    leave many of them out. When that happens a new model is started from the photos left over, and the
    largest model is returned.

    Args:
        views: list of :class:`View`.
        matches: dict ``(i, j) -> (M, 2)`` keypoint index pairs, geometrically verified.
        skeleton: photos to reconstruct with bundle adjustment; the others are attached to the finished
            model by pose estimation. Default: reconstruct every photo.
        options: :class:`Options`.
        log: function called with progress messages.

    Returns:
        A :class:`Reconstruction`.
    """
    options = options or Options()
    log = log or (lambda text: None)
    tracks = build_tracks(views, matches)
    everyone = set(range(len(views)))
    remaining = set(everyone if skeleton is None else skeleton)

    best = None
    for attempt in range(options.max_models):
        sfm = IncrementalSfM(views, matches, options, log, tracks)
        try:
            sfm.run(sorted(remaining))
        except ReconstructionError:
            if best is None:
                raise
            break
        if best is None or len(sfm.registered) > len(best.registered):
            best = sfm
        remaining -= set(sfm.registered)
        if len(remaining) <= len(best.registered):  # what is left cannot beat the best model
            break
        log(f"model {attempt + 1} holds {len(sfm.registered)} photos; starting again from the {len(remaining)} left")

    if skeleton is not None:
        best.attach(sorted(everyone - set(best.registered)))
    return best.result()
