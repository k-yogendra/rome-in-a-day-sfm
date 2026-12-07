"""Regenerate the README's images, results table and photo credits from finished runs.

Run the pipeline first (see the README), then:

    python scripts/make_figures.py --runs runs --data data/mini_rome --taj-photos path/to/taj_mahal_photos
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from romesfm.alignment import align_cameras, apply_similarity
from romesfm.camera import camera_centre
from romesfm.dataset import RomeCollection
from romesfm.export import read_cameras, read_ply
from romesfm.graph import connected_components
from romesfm.pipeline import load_graph
from romesfm.viewer import write_viewer
from romesfm.viz import orbit_frames, plot_match_graph, render_points, save_gif, view_from

NAMES = {
    "trevi": "Trevi Fountain", "pantheon": "Pantheon", "st_peters_square": "St Peter's Square",
    "st_peters_basilica": "St Peter's Basilica", "st_peters_interior": "St Peter's, interior",
    "colosseum": "Colosseum", "arch_of_constantine": "Arch of Constantine", "forum": "Roman Forum",
    "castel_santangelo": "Castel Sant'Angelo",
}
# what the ten largest components of the match graph show, where the landmark's name alone does not say it
RUN_NAMES = {"c2": "Pantheon, portico", "c3": "Pantheon, interior", "c5": "St Peter's Basilica, at night"}
GALLERY = ["c0", "c2", "c3", "c4", "c7", "c8"]  # the runs shown side by side in the README


def run_name(metrics):
    return RUN_NAMES.get(metrics["run"], NAMES[metrics["landmark"]])


def still(run, kind="dense", size=(960, 720), azimuth=12.0, elevation=10.0, zoom=1.0):
    points, colours = read_ply(os.path.join(run, f"{kind}.ply"))
    R, t = view_from(points, azimuth, elevation, zoom)
    splat = 2 if kind == "dense" else 3
    return render_points(points, colours, R, t, size[0], size, splat)


def cameras_and_reference(run, rome, group):
    """The placed cameras of a run that have a reference pose: rotations, centres and focal lengths of both."""
    cameras = read_cameras(os.path.join(run, "cameras.csv"))
    ids, K, R, t = rome.reference_cameras(group)
    row = {rome.files[int(i)]: k for k, i in enumerate(ids)}
    names = [n for n in cameras if n in row]
    rows = np.array([row[n] for n in names])
    estimate = tuple(np.array([cameras[n][k] for n in names]) for k in range(3))
    reference = (R[rows], np.array([camera_centre(R[k], t[k]) for k in rows]), K[rows, 0, 0])
    return estimate, reference


def line_of_sight_error(run, rome, group):
    """Split the camera position error into the part along each camera's line of sight and the rest.

    A camera whose focal length is overestimated is placed too far back, and the other way round, so an
    error along the line of sight that follows the focal length error is the zoom-or-distance ambiguity of a
    photo without EXIF data rather than a misplaced camera.
    """
    (R_est, C_est, f_est), (R_ref, C_ref, f_ref) = cameras_and_reference(run, rome, group)
    s, R, t = align_cameras(R_est, C_est, R_ref, C_ref)
    error = apply_similarity(s, R, t, C_est) - C_ref
    sight = R_ref[:, 2]  # the viewing direction of every reference camera
    along = np.sum(error * sight, axis=1)
    across = np.linalg.norm(error - along[:, None] * sight, axis=1)
    radius = np.median(np.linalg.norm(C_ref - np.median(C_ref, axis=0), axis=1))
    return {"across_sight_median_pct": float(100 * np.median(across) / radius),
            "along_sight_share": float(np.sum(along ** 2) / np.sum(error ** 2)),
            "along_sight_vs_focal_correlation": float(np.corrcoef(along, np.log(f_est / f_ref))[0, 1])}


def plot_cameras_against_reference(path, run, rome, group):
    """Top view of the recovered camera positions next to the reference ones, after alignment."""
    (R_est, estimate, _), (R_ref, truth, _) = cameras_and_reference(run, rome, group)
    names = estimate

    # work in the upright frame of the run: map the reference onto the estimate
    s, Rs, ts = align_cameras(R_ref, truth, R_est, estimate)
    truth = apply_similarity(s, Rs, ts, truth)
    points, colours = read_ply(os.path.join(run, "sparse.ply"))

    # frame the plot on the bulk of the cameras and of the scene; a few stray ones may fall outside
    both = np.concatenate([estimate[:, :2], points[:, :2]])
    x_low, x_high = np.quantile(both[:, 0], [0.01, 0.99])
    y_low, y_high = np.quantile(estimate[:, 1], 0.02), np.quantile(points[:, 1], 0.99)
    pad = 0.08 * max(x_high - x_low, y_high - y_low)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(points[:, 0], points[:, 1], s=0.3, c=colours / 255.0, linewidths=0)
    ax.plot(np.stack([truth[:, 0], estimate[:, 0]]), np.stack([truth[:, 1], estimate[:, 1]]),
            color="#999999", linewidth=0.5, zorder=1)
    ax.scatter(truth[:, 0], truth[:, 1], s=14, facecolors="none", edgecolors="#1f77b4", linewidths=0.8,
               label="reference (COLMAP)", zorder=2)
    ax.scatter(estimate[:, 0], estimate[:, 1], s=6, color="#ff5a36", label="this pipeline", zorder=3)
    ax.set_xlim(x_low - pad, x_high + pad)
    ax.set_ylim(y_low - pad, y_high + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{NAMES[group]}: {len(names)} cameras and the sparse model, seen from above", fontsize=10)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none", markerscale=1.5, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def labelled(image, text):
    """A copy of an image (H, W, 3) with a caption in its top left corner."""
    picture = Image.fromarray(image)
    ImageDraw.Draw(picture).text((14, 10), text, fill=(235, 235, 235), font=ImageFont.load_default(size=24))
    return np.asarray(picture)


def write_demo(folder, name, run, title, credits_file):
    """An interactive page for a finished run, with a thumbnail, for the project's web page (docs/index.html)."""
    os.makedirs(folder, exist_ok=True)
    points, colours = read_ply(os.path.join(run, "dense.ply"))
    cameras = np.array([centre for _, centre, _ in read_cameras(os.path.join(run, "cameras.csv")).values()])
    note = ('<a href="../">all models</a> &middot; point colours from photos by Wikimedia Commons contributors '
            f'(<a href="../credits/{credits_file}">credits</a>) &middot; CC BY-SA 4.0')
    write_viewer(os.path.join(folder, f"{name}.html"), points, colours, cameras, title=title, max_points=250_000,
                 note=note)
    Image.fromarray(still(run, size=(640, 480))).save(os.path.join(folder, f"{name}.jpg"), quality=85)


def write_credits(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, fieldnames=["photo", "title", "author", "licence", "source"])
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--data", default="data/mini_rome")
    parser.add_argument("--taj-photos", help="folder of the Taj Mahal photos, with its attribution.csv")
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    images = os.path.join(args.out, "images")
    credits = os.path.join(args.out, "credits")
    os.makedirs(images, exist_ok=True)

    rome = RomeCollection(args.data)
    attribution = rome.attribution()

    # ---- the match graph
    graph = load_graph(os.path.join(args.runs, "rome", "graph.npz"))
    labels = connected_components(len(rome), graph.edges)
    plot_match_graph(os.path.join(images, "match_graph.png"), len(rome), graph.edges, labels, rome.places(),
                     max_components=10)

    # ---- every reconstructed landmark: a still, its metrics and its photo credits
    results = []
    for name in sorted(os.listdir(os.path.join(args.runs, "rome"))):
        run = os.path.join(args.runs, "rome", name)
        if not os.path.isfile(os.path.join(run, "metrics.json")):
            continue
        with open(os.path.join(run, "metrics.json"), encoding="utf-8") as fh:
            metrics = json.load(fh)
        metrics["run"] = name
        metrics["dense_points"] = len(read_ply(os.path.join(run, "dense.ply"))[0])
        metrics.update(line_of_sight_error(run, rome, metrics["landmark"]))
        results.append(metrics)
        with open(os.path.join(run, "photos.txt"), encoding="utf-8") as fh:
            ids = [int(line) for line in fh if line.strip()]
        write_credits(os.path.join(credits, f"{name}_{metrics['landmark']}.csv"), [
            {"photo": attribution[i]["file"], "title": attribution[i]["original_name"],
             "author": attribution[i]["author"], "licence": attribution[i]["licence"],
             "source": attribution[i]["url"]} for i in sorted(ids)])
    results.sort(key=lambda m: -m["photos_in_component"])
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("| Component | Shows | Photos | Placed | Sparse points | Dense points | Position error (median) "
          "| Cameras within 5% | Rotation error (median) | Time |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in results:
        print(f"| {m['run'][1:]} | {run_name(m)} | {m['photos_in_component']} | {m['photos_placed']} "
              f"| {m['sparse_points']:,} | {m['dense_points']:,} | {m['position_median_pct']:.1f}% "
              f"| {100 * m['within_5pct']:.0f}% | {m['rotation_median_deg']:.2f}° | {m['seconds']:.0f} s |")
    print(f"reprojection rms between {min(m['rms_px'] for m in results):.2f} "
          f"and {max(m['rms_px'] for m in results):.2f} px")

    print("\nposition error across the line of sight, share of the squared error along it, "
          "and its correlation with the focal length error:")
    for m in results:
        print(f"  {m['run']} {run_name(m)}: {m['across_sight_median_pct']:.1f}%, "
              f"{100 * m['along_sight_share']:.0f}%, {m['along_sight_vs_focal_correlation']:+.2f}")

    # ---- six of them side by side
    tiles = [labelled(still(os.path.join(args.runs, "rome", m["run"]), size=(640, 480)), run_name(m))
             for m in sorted(results, key=lambda m: m["run"]) if m["run"] in GALLERY]
    rows = [np.concatenate(tiles[k:k + 3], axis=1) for k in range(0, len(tiles), 3)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(os.path.join(images, "gallery.jpg"), quality=86)

    # ---- the showcase: the largest Trevi reconstruction
    trevi = next(os.path.join(args.runs, "rome", m["run"]) for m in results if m["landmark"] == "trevi")
    points, colours = read_ply(os.path.join(trevi, "dense.ply"))
    frames = orbit_frames(points, colours, n_frames=26, zoom=1.15, size=(560, 420))
    save_gif(os.path.join(images, "trevi.gif"), frames, fps=10)
    pair = np.concatenate([still(trevi, "sparse", (720, 540)), still(trevi, "dense", (720, 540))], axis=1)
    Image.fromarray(pair).save(os.path.join(images, "sparse_vs_dense.jpg"), quality=88)
    plot_cameras_against_reference(os.path.join(images, "cameras_vs_reference.png"), trevi, rome, "trevi")
    demo = os.path.join(args.out, "demo")
    write_demo(demo, "trevi", trevi, "Trevi Fountain", f"{os.path.basename(trevi)}_trevi.csv")

    # ---- a folder of photos: the Taj Mahal
    taj = os.path.join(args.runs, "taj_mahal")
    if os.path.isfile(os.path.join(taj, "dense.ply")):
        Image.fromarray(still(taj, azimuth=-10.0)).save(os.path.join(images, "taj_mahal.jpg"), quality=88)
        write_demo(demo, "taj_mahal", taj, "Taj Mahal", "taj_mahal.csv")
        if args.taj_photos:
            with open(os.path.join(args.taj_photos, "attribution.csv"), newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            write_credits(os.path.join(credits, "taj_mahal.csv"), [
                {"photo": r["file"], "title": r["title"], "author": r["author"], "licence": r["licence"],
                 "source": r["url"]} for r in rows])


if __name__ == "__main__":
    main()
