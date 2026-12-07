"""Pictures of the results: rendered point clouds, an interactive viewer and the match graph."""

import numpy as np

# ---------------------------------------------------------------------------- rendering a point cloud


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Pose (R, t) of a camera at ``eye`` looking at ``target``."""
    forward = np.asarray(target, float) - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return R, -R @ eye


def render_points(points, colours, R, t, focal, size=(960, 720), splat=2, background=(18, 18, 22)):
    """Draw a coloured point cloud as seen by a pinhole camera.

    Points are painted far to near as small squares, so nearer points cover farther ones.

    Returns:
        (height, width, 3) uint8 image.
    """
    width, height = size
    image = np.empty((height, width, 3), np.uint8)
    image[:] = background
    X_cam = np.asarray(points) @ R.T + t
    front = X_cam[:, 2] > 1e-6
    X_cam, colours = X_cam[front], np.asarray(colours)[front]
    u = np.round(X_cam[:, 0] / X_cam[:, 2] * focal + width / 2).astype(np.int64)
    v = np.round(X_cam[:, 1] / X_cam[:, 2] * focal + height / 2).astype(np.int64)
    order = np.argsort(-X_cam[:, 2])  # farthest first
    u, v, colours = u[order], v[order], colours[order]
    for du in range(splat):
        for dv in range(splat):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            image[vv[ok], uu[ok]] = colours[ok]  # later (nearer) points overwrite earlier ones
    return image


def framing(points, fill=0.95):
    """Where to look and from how far so that a cloud fills a picture taken with a focal length of one width.

    Returns:
        ``(target, distance)``: the middle of the cloud and the viewing distance.
    """
    low, high = np.quantile(points, [0.02, 0.98], axis=0)
    target = (low + high) / 2
    radius = np.linalg.norm(high - low) / 2
    return target, radius / (0.5 * fill)  # a focal length of one width sees half a width at unit distance


def view_from(points, azimuth=12.0, elevation=10.0, zoom=1.0):
    """Pose (R, t) of a camera that frames an upright model (z up, photographers on the -y side)."""
    target, distance = framing(points)
    az, el = np.radians(azimuth), np.radians(elevation)
    direction = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    return look_at(target + distance / zoom * direction, target)


def orbit_frames(points, colours, n_frames=48, swing=30.0, elevation=10.0, zoom=1.0, size=(960, 720), splat=2):
    """Frames of a camera swinging left and right in front of an upright model (see ``upright_frame``)."""
    frames = []
    for phase in np.linspace(0, 2 * np.pi, n_frames, endpoint=False):
        R, t = view_from(points, swing * np.sin(phase), elevation, zoom)
        frames.append(render_points(points, colours, R, t, size[0], size, splat))
    return frames


def save_gif(path, frames, fps=16):
    from PIL import Image

    images = [Image.fromarray(f) for f in frames]
    palette = images[0].quantize(colors=255, method=Image.Quantize.MEDIANCUT)  # one palette: no flicker
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                   optimize=False)


# ---------------------------------------------------------------------------- figures


def plot_match_graph(path, n, edges, labels, places=None, min_size=20, max_components=None, seed=0):
    """Draw the match graph: one dot per photo, one line per verified pair, coloured by component.

    The layout is a spring embedding computed per component; components are packed on a grid, largest first.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    sizes = np.bincount(labels)
    components = [c for c in range(len(sizes)) if sizes[c] >= min_size][:max_components]
    cols = min(5, int(np.ceil(np.sqrt(len(components)))) + 1)
    rows = int(np.ceil(len(components) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    palette = plt.get_cmap("tab20")
    for ax in axes.ravel():
        ax.axis("off")
    for k, c in enumerate(components):
        ax = axes.ravel()[k]
        members = np.flatnonzero(labels == c)
        local = -np.ones(n, dtype=np.int64)
        local[members] = np.arange(len(members))
        e = local[edges[labels[edges[:, 0]] == c]]
        xy = _spring_layout(len(members), e, seed=seed)
        ax.add_collection(LineCollection(xy[e], colors="#888888", linewidths=0.25, alpha=0.5))
        ax.scatter(xy[:, 0], xy[:, 1], s=5, color=palette(k % 20), zorder=2, linewidths=0)
        name = ""
        if places is not None:
            values, counts = np.unique(places[members], return_counts=True)
            name = values[np.argmax(counts)].replace("_", " ") + "\n"
        ax.set_title(f"{name}{len(members)} photos, {len(e):,} pairs", fontsize=9)
        ax.set_aspect("equal")
        ax.autoscale()
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _spring_layout(n, edges, iterations=60, seed=0):
    """Fruchterman-Reingold layout: edges pull their ends together, all nodes push each other apart."""
    rng = np.random.default_rng(seed)
    xy = rng.normal(size=(n, 2))
    k = 1.0 / np.sqrt(max(n, 1))
    for step in range(iterations):
        delta = xy[:, None, :] - xy[None, :, :]
        dist = np.maximum(np.linalg.norm(delta, axis=2), 1e-3)
        move = (delta * (k * k / dist ** 2)[:, :, None]).sum(axis=1)  # repulsion between all pairs
        pull = xy[edges[:, 0]] - xy[edges[:, 1]]
        pull = pull * (np.linalg.norm(pull, axis=1, keepdims=True) / k)
        np.add.at(move, edges[:, 0], -pull)  # attraction along edges
        np.add.at(move, edges[:, 1], pull)
        length = np.maximum(np.linalg.norm(move, axis=1, keepdims=True), 1e-9)
        temperature = 0.1 * (1 - step / iterations)
        xy = xy + move / length * np.minimum(length, temperature)
    return xy
