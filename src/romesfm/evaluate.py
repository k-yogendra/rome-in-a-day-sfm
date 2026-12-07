"""Compare a reconstruction with reference cameras.

A reconstruction and its reference live in different coordinate frames, so the estimated cameras are first
mapped onto the reference ones with a similarity transform; what remains is the error.
"""

import numpy as np

from .alignment import align_cameras, apply_similarity
from .camera import camera_centre


def compare_cameras(rec, ref_ids, ref_K, ref_R, ref_t, view_ids):
    """Accuracy of the placed cameras against reference poses.

    Args:
        rec: a :class:`romesfm.sfm.Reconstruction`.
        ref_ids: (M,) ids of the photos that have a reference pose.
        ref_K, ref_R, ref_t: their reference intrinsics (M, 3, 3) and poses (M, 3, 3), (M, 3).
        view_ids: id of every view of the reconstruction, in the numbering of ``ref_ids``.

    Returns:
        A dict of metrics, or None if fewer than 10 placed photos have a reference pose. Position errors are
        given as a percentage of the scene radius (the median distance of the reference cameras from their
        centre), which makes them independent of the arbitrary scale of both models.
    """
    row_of = {int(i): k for k, i in enumerate(ref_ids)}
    cams = [v for v in rec.cameras if int(view_ids[v]) in row_of]
    if len(cams) < 10:
        return None
    rows = np.array([row_of[int(view_ids[v])] for v in cams])
    C_est = rec.centres(cams)
    C_ref = np.array([camera_centre(ref_R[k], ref_t[k]) for k in rows])

    s, R, t = align_cameras(np.array([rec.R[v] for v in cams]), C_est, ref_R[rows], C_ref)
    position = np.linalg.norm(apply_similarity(s, R, t, C_est) - C_ref, axis=1)
    radius = np.median(np.linalg.norm(C_ref - np.median(C_ref, axis=0), axis=1))

    rotation = []
    for v, k in zip(cams, rows, strict=True):
        cos = (np.trace(rec.R[v] @ R.T @ ref_R[k].T) - 1) / 2  # angle of the rotation between the two
        rotation.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    focal_ratio = np.array([rec.focal[v] / ref_K[k][0, 0] for v, k in zip(cams, rows, strict=True)])
    adjusted = np.array([v in set(rec.registered) for v in cams])

    position_pct = 100 * position / radius
    return {
        "cameras_compared": len(cams),
        "position_median_pct": float(np.median(position_pct)),
        "position_p90_pct": float(np.quantile(position_pct, 0.9)),
        "position_median_pct_adjusted": float(np.median(position_pct[adjusted])),
        "within_5pct": float(np.mean(position_pct < 5)),
        "rotation_median_deg": float(np.median(rotation)),
        "focal_median_ratio": float(np.median(focal_ratio)),
        "focal_within_5pct": float(np.mean(np.abs(focal_ratio - 1) < 0.05)),
        "alignment": (s, R, t),
    }


def format_metrics(m):
    """One readable paragraph for a dict from :func:`compare_cameras`."""
    return (f"{m['cameras_compared']} cameras compared with the reference: "
            f"median position error {m['position_median_pct']:.2f}% of the scene radius "
            f"(90th percentile {m['position_p90_pct']:.1f}%, {100 * m['within_5pct']:.0f}% within 5%), "
            f"median rotation error {m['rotation_median_deg']:.2f} deg, "
            f"focal length within 5% for {100 * m['focal_within_5pct']:.0f}% of the cameras")
