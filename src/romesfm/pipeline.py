"""End-to-end pipelines: from photos on disk to a reconstruction.

Two entry points share the same stages. :func:`reconstruct_folder` takes any folder of photos of one place.
:func:`reconstruct_landmark` takes one connected component of the mini-Rome match graph.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .features import focal_from_exif, list_images, load_image, root_sift
from .graph import connected_components, maximum_spanning_tree, skeleton_nodes
from .matchgraph import MatchGraph, build_match_graph, verify_pairs
from .matching import match_descriptors, word_matches
from .retrieval import assign_words, train_vocabulary
from .sfm import View, reconstruct


@dataclass
class Scene:
    """Photos of one place, ready for reconstruction."""

    paths: list  # image file of every view
    views: list  # View objects
    long_side: int  # size the photos were loaded at
    matches: dict  # (i, j) -> verified keypoint index pairs
    skeleton: np.ndarray  # views reconstructed with bundle adjustment
    log: list = field(default_factory=list)


# ---------------------------------------------------------------------------- features and matching


def extract_views(paths, long_side=640, max_keypoints=4000, focal_guess=1.0, workers=8):
    """Detect RootSIFT features in every photo.

    Args:
        paths: image files.
        long_side: photos are downscaled so that their long side is at most this many pixels.
        focal_guess: focal length, in long sides, assumed for photos without EXIF.

    Returns:
        ``(views, descriptors)``: a :class:`romesfm.sfm.View` and a descriptor array (n, 128) per photo.
    """
    def one(path):
        image = load_image(path, long_side)
        xy, descriptors, rgb = root_sift(image, max_keypoints)
        height, width = image.shape[:2]
        exif = focal_from_exif(path)
        focal = (exif if exif else focal_guess) * max(width, height)
        return View(os.path.basename(path), width, height, xy, rgb, focal, focal_known=exif is not None), descriptors

    with ThreadPoolExecutor(max_workers=workers) as pool:  # OpenCV releases the GIL
        results = list(pool.map(one, paths))
    return [r[0] for r in results], [r[1] for r in results]


def sift_matcher(views, descriptors, ratio=0.8):
    """Putative matches of a pair from its descriptors, in the form :func:`verify_pairs` expects."""
    def putative(i, j):
        m = match_descriptors(descriptors[i], descriptors[j], ratio)
        return views[i].xy[m[:, 0]].astype(np.float64), views[j].xy[m[:, 1]].astype(np.float64), m
    return putative


def plan_skeleton(n, edges, weights, leaf_links=3):
    """Choose the photos to reconstruct first and the pairs that need full matching.

    The skeleton is the interior of the maximum spanning tree of the match graph. Every other photo is a leaf
    of that tree and keeps only its strongest links to skeleton photos, which is all its pose estimate needs.

    Returns:
        ``(skeleton, pairs)``: skeleton node ids, and the (M, 2) pairs to match.
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights)
    tree = maximum_spanning_tree(n, edges, weights)
    skeleton = skeleton_nodes(n, edges[tree])
    if len(skeleton) < 2:  # a tiny or star-shaped graph: reconstruct everything
        return np.arange(n), edges
    in_skeleton = np.zeros(n, dtype=bool)
    in_skeleton[skeleton] = True

    inside = in_skeleton[edges[:, 0]] & in_skeleton[edges[:, 1]]
    keep = inside.copy()
    links = np.zeros(n, dtype=np.int64)
    for e in np.argsort(-weights, kind="stable"):  # strongest first
        a, b = edges[e]
        if in_skeleton[a] == in_skeleton[b]:
            continue
        leaf = b if in_skeleton[a] else a
        if links[leaf] < leaf_links:
            links[leaf] += 1
            keep[e] = True
    return skeleton, edges[keep]


# ---------------------------------------------------------------------------- a folder of photos


def reconstruct_folder(folder, long_side=640, max_keypoints=4000, focal_guess=1.0, top_k=10, rounds=2,
                       min_inliers=20, n_words=4096, max_full=150, options=None, workers=8, log=print):
    """Reconstruct the largest group of overlapping photos in a folder.

    The photos need no order and no camera data. Visual words are learned from the photos themselves, the
    match graph is built as for a large collection, and the largest connected component is reconstructed.

    Args:
        folder: directory of photos (JPEG, PNG, WebP, TIFF).
        max_full: components up to this size are reconstructed in full; larger ones go through a skeleton.

    Returns:
        ``(reconstruction, scene, graph)``.
    """
    paths = list_images(folder)
    if len(paths) < 3:
        raise ValueError(f"need at least 3 photos, found {len(paths)} in {folder!r}")
    lines = []

    def say(text):
        lines.append(text)
        log(text)

    start = time.time()
    views, descriptors = extract_views(paths, long_side, max_keypoints, focal_guess, workers)
    n_exif = sum(v.focal_known for v in views)
    say(f"{len(views)} photos, {sum(len(v.xy) for v in views):,} keypoints, focal length from EXIF for {n_exif} "
        f"({time.time() - start:.1f} s)")

    # visual words learned from this very set of photos
    start = time.time()
    vocabulary = train_vocabulary(np.concatenate(descriptors), n_words)
    words = [assign_words(d, vocabulary) for d in descriptors]
    offsets = np.concatenate([[0], np.cumsum([len(w) for w in words])])
    say(f"vocabulary of {len(vocabulary):,} visual words ({time.time() - start:.1f} s)")

    graph = build_match_graph(offsets, np.concatenate(words), len(vocabulary), sift_matcher(views, descriptors),
                              top_k=top_k, rounds=rounds, min_inliers=min_inliers, workers=workers,
                              keep_matches=True, log=say)

    labels = connected_components(len(views), graph.edges)
    members = np.flatnonzero(labels == 0)
    say(f"largest group: {len(members)} of {len(views)} photos overlap")
    if len(members) < 2:
        raise ValueError("no two photos overlap; take more photos, with more overlap between neighbours")

    # renumber the component's photos 0 .. m-1
    local = -np.ones(len(views), dtype=np.int64)
    local[members] = np.arange(len(members))
    inside = labels[graph.edges[:, 0]] == 0
    edges, weights = local[graph.edges[inside]], graph.weights[inside]
    matches = {(int(local[i]), int(local[j])): m for (i, j), m in graph.matches.items() if labels[i] == 0}
    skeleton = np.arange(len(members))
    if len(members) > max_full:
        skeleton, _ = plan_skeleton(len(members), edges, weights)

    scene = Scene([paths[i] for i in members], [views[i] for i in members], long_side, matches, skeleton, lines)
    start = time.time()
    rec = reconstruct(scene.views, matches, None if len(skeleton) == len(members) else skeleton, options, say)
    say(f"placed {len(rec.cameras)} of {len(members)} photos, {len(rec.points):,} points, rms {rec.rms:.2f} px "
        f"({time.time() - start:.1f} s)")
    return rec, scene, graph


# ---------------------------------------------------------------------------- the mini-Rome collection


def rome_match_graph(rome, top_k=10, rounds=2, max_new=20_000, min_inliers=20, workers=8, log=print):
    """Match graph of the whole collection from its precomputed visual words."""
    def putative(i, j):
        xi, wi = rome.keypoints(i)
        xj, wj = rome.keypoints(j)
        m = word_matches(wi, wj)
        return xi[m[:, 0]], xj[m[:, 1]], m

    return build_match_graph(rome.offsets, rome.words, rome.n_words, putative, top_k=top_k, rounds=rounds,
                             max_new=max_new, min_inliers=min_inliers, workers=workers, log=log)


def save_graph(graph, path):
    np.savez_compressed(path, n=graph.n, edges=graph.edges, weights=graph.weights, found_in=graph.found_in,
                        log=np.array(graph.log))


def load_graph(path):
    data = np.load(path)
    return MatchGraph(int(data["n"]), data["edges"], data["weights"], data["found_in"], log=list(data["log"]))


def reconstruct_landmark(rome, graph, component, labels=None, max_keypoints=4000, focal_guess=1.0,
                         min_inliers=20, options=None, workers=8, log=print):
    """Reconstruct one connected component of the collection's match graph.

    The skeleton of the component is matched with full SIFT descriptors and reconstructed with bundle
    adjustment; the remaining photos are attached by pose estimation.

    Args:
        rome: a :class:`romesfm.dataset.RomeCollection`.
        graph: its :class:`MatchGraph`.
        component: index of the component (0 is the largest).
        labels: component label of every photo, if already computed.

    Returns:
        ``(reconstruction, scene, members)`` with members the collection ids of the scene's views.
    """
    lines = []

    def say(text):
        lines.append(text)
        log(text)

    labels = connected_components(len(rome), graph.edges) if labels is None else labels
    members = np.flatnonzero(labels == component)
    local = -np.ones(len(rome), dtype=np.int64)
    local[members] = np.arange(len(members))
    inside = labels[graph.edges[:, 0]] == component
    edges, weights = local[graph.edges[inside]], graph.weights[inside]
    skeleton, pairs = plan_skeleton(len(members), edges, weights)
    say(f"component {component}: {len(members)} photos, {len(edges):,} verified pairs, "
        f"skeleton of {len(skeleton)} photos")

    start = time.time()
    paths = [rome.image_path(i) for i in members]
    long_side = int(max(rome.width.max(), rome.height.max()))
    views, descriptors = extract_views(paths, long_side, max_keypoints, focal_guess, workers)
    say(f"features: {sum(len(v.xy) for v in views):,} keypoints ({time.time() - start:.1f} s)")

    start = time.time()
    counts, matches = verify_pairs(pairs, sift_matcher(views, descriptors), min_inliers=min_inliers,
                                   workers=workers, keep_matches=True)
    say(f"matching: {len(matches):,} of {len(pairs):,} pairs confirmed with SIFT, "
        f"{sum(len(m) for m in matches.values()):,} matches ({time.time() - start:.1f} s)")

    scene = Scene(paths, views, long_side, matches, skeleton, lines)
    start = time.time()
    rec = reconstruct(views, matches, skeleton, options, say)
    say(f"placed {len(rec.cameras)} of {len(members)} photos ({len(rec.registered)} bundle adjusted), "
        f"{len(rec.points):,} points, rms {rec.rms:.2f} px ({time.time() - start:.1f} s)")
    return rec, scene, members
