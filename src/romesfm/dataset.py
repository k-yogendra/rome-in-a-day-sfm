"""Reader for the mini-Rome photo collection.

The collection is a folder of unsorted, renamed tourist photos with one precomputed visual word per keypoint.
Landmark labels and reference cameras ship with it too; they are used only to evaluate results, never to
produce them. See ``docs/DATA.md`` for the layout and the sources of the photos.
"""

import csv
import os
import urllib.request
import zipfile

import numpy as np

DATA_URL = "https://github.com/pikabell/es666-rome-in-a-day/releases/download/data-1/mini_rome.zip"

# St Peter's Square and the Basilica's facade are one physical place photographed from the same spots
SAME_PLACE = {"st_peters_basilica": "st_peters_square"}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class RomeCollection:
    """Photos, visual words and evaluation data of the mini-Rome collection."""

    def __init__(self, root):
        if not os.path.isfile(os.path.join(root, "meta", "images.csv")):
            raise FileNotFoundError(f"no photo collection at {root!r}; fetch it with `romesfm download`")
        self.root = root
        rows = _read_csv(os.path.join(root, "meta", "images.csv"))
        self.files = [r["file"] for r in rows]
        self.width = np.array([int(r["width"]) for r in rows])
        self.height = np.array([int(r["height"]) for r in rows])

        features = np.load(os.path.join(root, "features", "words.npz"))
        self.offsets = features["offsets"]
        self.xy = features["xy"]
        self.words = features["word"]
        self.n_words = len(np.load(os.path.join(root, "features", "vocab.npy"), mmap_mode="r"))

        labels = _read_csv(os.path.join(root, "meta", "labels.csv"))
        self.labels = np.array([r["group"] for r in labels])

    def __len__(self):
        return len(self.files)

    def image_path(self, i):
        return os.path.join(self.root, "images", self.files[i])

    def keypoints(self, i):
        """Keypoint positions (n, 2) float64 and visual word ids (n,) of photo i."""
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.xy[a:b].astype(np.float64), self.words[a:b]

    def places(self):
        """Evaluation label of every photo, with the two St Peter's exterior groups merged into one place."""
        return np.array([SAME_PLACE.get(label, label) for label in self.labels])

    def reference_cameras(self, group):
        """Reference poses of one landmark: photo ids (M,), K (M, 3, 3), R (M, 3, 3), t (M, 3).

        They come from COLMAP reconstructions of the source datasets and live in a frame of their own per
        landmark, so an estimate is compared with them after a similarity alignment.
        """
        gt = np.load(os.path.join(self.root, "gt", "cameras.npz"))
        rows = np.flatnonzero((gt["group"] == group) & ~gt["secondary"])
        return gt["ids"][rows], gt["K"][rows], gt["R"][rows], gt["t"][rows]

    def attribution(self):
        """Author, licence and source page of every photo, as a list of dicts indexed by photo id."""
        return _read_csv(os.path.join(self.root, "meta", "attribution.csv"))


def download(dest="data", url=DATA_URL, log=print):
    """Download and unpack the collection (about 580 MB) into ``dest``; returns the collection's folder."""
    root = os.path.join(dest, "mini_rome")
    if os.path.isfile(os.path.join(root, "meta", "images.csv")):
        log(f"already there: {root}")
        return root
    os.makedirs(dest, exist_ok=True)
    archive = os.path.join(dest, "mini_rome.zip")
    if not zipfile.is_zipfile(archive):
        log(f"downloading {url}")
        urllib.request.urlretrieve(url, archive + ".part")
        os.replace(archive + ".part", archive)
    log(f"unpacking {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    return root
