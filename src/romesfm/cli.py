"""Command line interface.

    romesfm reconstruct PHOTOS        a folder of photos of one place -> cameras, sparse and dense cloud
    romesfm download                  fetch the mini-Rome collection (about 580 MB)
    romesfm graph DATA                match graph and landmarks of the whole collection
    romesfm landmark DATA -c 1        reconstruct one landmark of the collection and score it
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from . import __version__


def _save_model(out, rec, paths, long_side, lines, args, title):
    """Write every output of a reconstruction into the folder ``out``; returns the summary lines."""
    from PIL import Image

    from .dense import densify, voxel_downsample
    from .export import crop_outliers, upright_frame, write_cameras, write_ply
    from .viewer import write_viewer
    from .viz import render_points, view_from

    os.makedirs(out, exist_ok=True)
    rec = rec.transformed(*upright_frame(rec))  # z up, centred, cameras about one unit away
    sparse, sparse_rgb = crop_outliers(rec.points, rec.colours)
    write_ply(os.path.join(out, "sparse.ply"), sparse, sparse_rgb)
    write_cameras(os.path.join(out, "cameras.csv"), rec)
    cloud, cloud_rgb = sparse, sparse_rgb

    if args.dense_images > 0:
        start = time.time()
        dense, dense_rgb = densify(rec, paths, long_side, n_images=args.dense_images, workers=args.workers,
                                   log=lines.append)
        if len(dense):
            dense, dense_rgb = voxel_downsample(*crop_outliers(dense, dense_rgb), size=args.voxel)
            write_ply(os.path.join(out, "dense.ply"), dense, dense_rgb)
            cloud, cloud_rgb = dense, dense_rgb
            lines.append(f"dense cloud: {len(dense):,} points after merging into {args.voxel} cells "
                         f"({time.time() - start:.1f} s)")

    write_viewer(os.path.join(out, "view.html"), cloud, cloud_rgb, rec.centres(), title=title)
    R, t = view_from(cloud)
    preview = render_points(cloud, cloud_rgb, R, t, focal=960.0, size=(960, 720), splat=2 if len(cloud) > 2e5 else 3)
    Image.fromarray(preview).save(os.path.join(out, "preview.png"))

    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return rec


def _sfm_options(args):
    from .sfm import Options

    return Options(seed=args.seed)


def cmd_reconstruct(args):
    from .pipeline import reconstruct_folder

    out = args.out or os.path.normpath(args.photos) + "_model"
    start = time.time()
    rec, scene, _ = reconstruct_folder(
        args.photos, long_side=args.long_side, focal_guess=args.focal, top_k=args.top_k, rounds=args.rounds,
        min_inliers=args.min_inliers, options=_sfm_options(args), workers=args.workers)
    _save_model(out, rec, scene.paths, scene.long_side, scene.log, args, os.path.basename(out))
    print(f"wrote {out}: sparse.ply, dense.ply, cameras.csv, view.html, preview.png, summary.txt "
          f"({time.time() - start:.0f} s in all)")


def cmd_download(args):
    from .dataset import download

    print("collection at", download(args.dest))


def cmd_graph(args):
    from .dataset import RomeCollection
    from .graph import connected_components
    from .matchgraph import component_purity
    from .pipeline import rome_match_graph, save_graph
    from .viz import plot_match_graph

    rome = RomeCollection(args.data)
    os.makedirs(args.out, exist_ok=True)
    graph = rome_match_graph(rome, top_k=args.top_k, rounds=args.rounds, min_inliers=args.min_inliers,
                             workers=args.workers)
    save_graph(graph, os.path.join(args.out, "graph.npz"))

    labels = connected_components(len(rome), graph.edges)
    places = rome.places()
    sizes = np.bincount(labels)
    same = places[graph.edges[:, 0]] == places[graph.edges[:, 1]]
    report = {
        "photos": len(rome),
        "verified_pairs": int(len(graph.edges)),
        "pair_precision": float(same.mean()),
        "components_of_20_or_more": int((sizes >= 20).sum()),
        "photos_in_those_components": int(sizes[sizes >= 20].sum()),
        "component_purity": float(component_purity(labels, places)),
        "largest_components": [],
    }
    print(f"{len(graph.edges):,} verified pairs; {100 * same.mean():.2f}% join photos of the same landmark")
    print(f"{report['components_of_20_or_more']} components of 20 or more photos; "
          f"purity {100 * report['component_purity']:.2f}%")
    for c in range(min(args.show, len(sizes))):
        values, counts = np.unique(places[labels == c], return_counts=True)
        name = values[np.argmax(counts)]
        report["largest_components"].append({"component": c, "photos": int(sizes[c]), "landmark": str(name)})
        print(f"  component {c:2d}: {sizes[c]:4d} photos, {name}")
    with open(os.path.join(args.out, "graph.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    plot_match_graph(os.path.join(args.out, "match_graph.png"), len(rome), graph.edges, labels, places)
    print(f"wrote {args.out}: graph.npz, graph.json, match_graph.png")


def cmd_landmark(args):
    from .dataset import RomeCollection
    from .evaluate import compare_cameras, format_metrics
    from .graph import connected_components
    from .pipeline import load_graph, reconstruct_landmark, rome_match_graph, save_graph

    rome = RomeCollection(args.data)
    graph_file = args.graph or os.path.join(os.path.dirname(os.path.normpath(args.out)), "graph.npz")
    if os.path.isfile(graph_file):
        graph = load_graph(graph_file)
    else:
        graph = rome_match_graph(rome, workers=args.workers)
        os.makedirs(os.path.dirname(graph_file) or ".", exist_ok=True)
        save_graph(graph, graph_file)
    labels = connected_components(len(rome), graph.edges)

    start = time.time()
    rec, scene, members = reconstruct_landmark(rome, graph, args.component, labels, focal_guess=args.focal,
                                               min_inliers=args.min_inliers, options=_sfm_options(args),
                                               workers=args.workers)
    values, counts = np.unique(rome.labels[members], return_counts=True)
    group = str(values[np.argmax(counts)])
    metrics = compare_cameras(rec, *rome.reference_cameras(group), view_ids=members)
    if metrics:
        scene.log.append(f"{group}: " + format_metrics(metrics))
        print(scene.log[-1])
    _save_model(args.out, rec, scene.paths, scene.long_side, scene.log, args, group.replace("_", " "))

    with open(os.path.join(args.out, "photos.txt"), "w", encoding="utf-8") as fh:  # for the photo credits
        fh.write("\n".join(str(int(members[v])) for v in rec.cameras) + "\n")
    if metrics:
        metrics.pop("alignment")
        metrics.update(landmark=group, photos_in_component=len(members), photos_placed=len(rec.cameras),
                       bundle_adjusted=len(rec.registered), sparse_points=len(rec.points), rms_px=rec.rms,
                       seconds=round(time.time() - start, 1))
        with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
    print(f"wrote {args.out} ({time.time() - start:.0f} s in all)")


def build_parser():
    parser = argparse.ArgumentParser(prog="romesfm", description="Structure from Motion for unordered photos.")
    parser.add_argument("--version", action="version", version=f"romesfm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--focal", type=float, default=1.0,
                       help="focal length guess, in long sides, for photos without EXIF (default 1.0)")
        p.add_argument("--min-inliers", type=int, default=20,
                       help="matches a pair of photos needs to count as overlapping (default 20)")
        p.add_argument("--dense-images", type=int, default=64,
                       help="photos that get a depth map; 0 skips the dense cloud (default 64)")
        p.add_argument("--voxel", type=float, default=0.002,
                       help="cell size of the dense cloud; the cameras are about 1 unit away (default 0.002)")
        p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="threads (default 8)")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("reconstruct", help="reconstruct a folder of photos of one place")
    p.add_argument("photos", help="folder of photos")
    p.add_argument("--out", help="output folder (default: <photos>_model)")
    p.add_argument("--long-side", type=int, default=640, help="photos are downscaled to this size (default 640)")
    p.add_argument("--top-k", type=int, default=10, help="similar photos shortlisted per photo (default 10)")
    p.add_argument("--rounds", type=int, default=2, help="query expansion rounds (default 2)")
    common(p)
    p.set_defaults(run=cmd_reconstruct)

    p = sub.add_parser("download", help="download the mini-Rome collection")
    p.add_argument("--dest", default="data", help="folder to unpack into (default: data)")
    p.set_defaults(run=cmd_download)

    p = sub.add_parser("graph", help="build the match graph of the mini-Rome collection")
    p.add_argument("data", help="folder of the collection, e.g. data/mini_rome")
    p.add_argument("--out", default="runs/rome", help="output folder (default: runs/rome)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--min-inliers", type=int, default=20)
    p.add_argument("--show", type=int, default=12, help="components listed (default 12)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.set_defaults(run=cmd_graph)

    p = sub.add_parser("landmark", help="reconstruct one component of the mini-Rome match graph")
    p.add_argument("data", help="folder of the collection, e.g. data/mini_rome")
    p.add_argument("-c", "--component", type=int, default=0, help="component to reconstruct (0 is the largest)")
    p.add_argument("--graph", help="graph.npz from `romesfm graph` (default: next to --out)")
    p.add_argument("--out", default="runs/rome/landmark", help="output folder")
    common(p)
    p.set_defaults(run=cmd_landmark)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # progress appears at once, also when piped to a file
    from .sfm import ReconstructionError

    try:
        args.run(args)
    except ReconstructionError as error:  # the photos cannot be reconstructed: say why, without a traceback
        sys.exit(f"romesfm: {error}")


if __name__ == "__main__":
    main()
