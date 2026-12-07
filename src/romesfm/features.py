"""Image loading and local features.

SIFT detection is the one step taken from OpenCV; everything after it is in this package. Descriptors are
converted to RootSIFT (Arandjelovic and Zisserman, 2012), which makes plain Euclidean distance behave like the
better-suited Hellinger distance.
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
EXIF_IFD, FOCAL_35MM = 0x8769, 0xA405
FULL_FRAME_WIDTH_MM = 36.0


def list_images(folder):
    """Sorted paths of the image files in a folder."""
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTENSIONS))
    return [os.path.join(folder, n) for n in names]


def load_image(path, long_side=640):
    """Read a photo as RGB uint8, upright (EXIF orientation applied), its long side at most ``long_side``."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        scale = long_side / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        return np.asarray(im)


def focal_from_exif(path):
    """Focal length as a fraction of the image's long side, or None if the photo does not record it.

    Uses the 35 mm equivalent focal length: a full-frame sensor is 36 mm wide, so a 36 mm lens gives a focal
    length of exactly one long side.
    """
    try:
        with Image.open(path) as im:
            f35 = im.getexif().get_ifd(EXIF_IFD).get(FOCAL_35MM)
    except Exception:
        return None
    return float(f35) / FULL_FRAME_WIDTH_MM if f35 else None


def root_sift(image, max_keypoints=4000, contrast_threshold=0.02):
    """SIFT keypoints of an RGB image with RootSIFT descriptors.

    The contrast threshold is half of OpenCV's default: smooth surfaces such as marble or plaster then keep
    enough keypoints to be matched, at the price of a few more weak ones that the ratio test removes again.

    Returns:
        ``(xy, descriptors, rgb)``: positions (n, 2) float32, descriptors (n, 128) float32 and the colour
        (n, 3) uint8 of the pixel under each keypoint.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=max_keypoints, contrastThreshold=contrast_threshold)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if not keypoints:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), np.zeros((0, 3), np.uint8)
    xy = np.array([k.pt for k in keypoints], dtype=np.float32)

    # SIFT reports a keypoint once per dominant orientation; keep one descriptor per position
    _, first = np.unique(xy, axis=0, return_index=True)
    first.sort()
    xy, descriptors = xy[first], descriptors[first]

    descriptors = np.sqrt(descriptors / (descriptors.sum(axis=1, keepdims=True) + 1e-7))  # RootSIFT
    cols = np.clip(np.round(xy[:, 0]).astype(int), 0, image.shape[1] - 1)
    rows = np.clip(np.round(xy[:, 1]).astype(int), 0, image.shape[0] - 1)
    return xy, descriptors.astype(np.float32), image[rows, cols]
