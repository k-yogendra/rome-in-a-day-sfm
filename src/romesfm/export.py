"""Write results to disk and put a model into a convenient frame."""

import csv

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import camera_centre


def write_ply(path, points, colours):
    """Save a coloured point cloud as a binary PLY file (opens in MeshLab, CloudCompare, Blender)."""
    points = np.asarray(points, dtype=np.float32)
    colours = np.asarray(colours, dtype=np.uint8)
    vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colours[:, 0], colours[:, 1], colours[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(vertex.tobytes())


def read_ply(path):
    """Read a point cloud written by :func:`write_ply`; returns ``(points, colours)``."""
    with open(path, "rb") as fh:
        count = 0
        while True:
            line = fh.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        vertex = np.frombuffer(fh.read(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                                 ("red", "u1"), ("green", "u1"), ("blue", "u1")], count=count)
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    colours = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1)
    return points, colours


def write_cameras(path, rec):
    """One row per photo: whether it was placed, its focal length, its position and its orientation.

    The orientation is the world-to-camera rotation as a unit quaternion ``qw, qx, qy, qz`` (the convention
    of COLMAP); a world point X is at ``R (X - c)`` in the camera, with c the position ``cx, cy, cz``.
    """
    placed = set(rec.cameras)
    adjusted = set(rec.registered)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["photo", "width", "height", "placed", "bundle_adjusted", "focal_px", "focal_from",
                      "cx", "cy", "cz", "qw", "qx", "qy", "qz"])
        for v, view in enumerate(rec.views):
            row = [view.name, view.width, view.height, int(v in placed), int(v in adjusted)]
            if v in placed:
                source = "exif" if view.focal_known else "estimated"
                centre = camera_centre(rec.R[v], rec.t[v])
                qx, qy, qz, qw = Rotation.from_matrix(rec.R[v]).as_quat()
                row += [f"{rec.focal[v]:.1f}", source] + [f"{c:.5f}" for c in centre]
                row += [f"{q:.6f}" for q in (qw, qx, qy, qz)]
            else:
                row += [""] * 9
            out.writerow(row)


def read_cameras(path):
    """Read a file written by :func:`write_cameras`: photo name -> ``(R, centre, focal)`` of the placed photos."""
    cameras = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["placed"] != "1":
                continue
            R = Rotation.from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")]).as_matrix()
            centre = np.array([float(row[k]) for k in ("cx", "cy", "cz")])
            cameras[row["photo"]] = (R, centre, float(row["focal_px"]))
    return cameras


def upright_frame(rec):
    """A similarity transform (s, R, t) that makes a model easy to look at.

    Photographers hold cameras level, so the average "down" of the cameras is taken as the world's down. The
    model is turned so that z points up and the cameras look along +y, centred on the median point, and scaled
    so that the cameras sit about one unit from it.
    """
    cams = rec.registered
    down = np.mean([rec.R[v][1] for v in cams], axis=0)  # the cameras' y axes, in world coordinates
    forward = np.mean([rec.R[v][2] for v in cams], axis=0)  # their viewing directions
    up = -down / np.linalg.norm(down)
    forward = forward - up * (forward @ up)  # the part of the viewing direction that is level
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    R = np.stack([right, forward, up])  # rows: the new x, y and z axes

    centre = np.median(rec.points, axis=0)
    distance = np.median(np.linalg.norm(rec.centres(cams) - centre, axis=1))
    s = 1.0 / distance
    return s, R, -s * R @ centre


def crop_outliers(points, colours, keep=0.98, margin=1.5):
    """Drop stray points far outside the body of the cloud."""
    if len(points) == 0:
        return points, colours
    centre = np.median(points, axis=0)
    distance = np.linalg.norm(points - centre, axis=1)
    inside = distance <= margin * np.quantile(distance, keep)
    return points[inside], colours[inside]
