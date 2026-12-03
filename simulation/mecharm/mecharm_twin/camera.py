"""Image formation for the recorded 640×480 standing camera."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter


# Paired 8-bit RGB samples from MuJoCo and the decoded webcam footage.
# Fruit include dark, middle and bright samples. The other surfaces use medians.
# See reference/webcam/calibration.md for the sampling and episode split.
_COLOR_PAIRS = (
    # Apple
    ((166, 28, 20), (197, 38, 34)),
    ((190, 33, 25), (219, 44, 41)),
    ((204, 41, 33), (236, 54, 49)),
    # Orange
    ((219, 112, 28), (201, 129, 49)),
    ((240, 124, 32), (236, 158, 67)),
    ((255, 137, 39), (253, 188, 100)),
    # Pear
    ((218, 194, 24), (200, 180, 68)),
    ((236, 211, 28), (242, 229, 100.5)),
    ((255, 235, 31), (254, 251, 126.5)),
    # Canopy, trunk, yellow border, tape, stand and enclosure
    ((109, 141, 37), (115, 159, 55)),
    ((118, 67.5, 32), (115, 61, 16)),
    ((199, 179, 67), (232, 212, 77)),
    ((170, 187, 202), (174, 197, 212)),
    ((36, 88, 139), (48, 148, 203)),
    ((190, 183, 166), (229, 239, 231)),
    # Blue, red and black crates
    ((32, 48, 158), (26, 82, 152)),
    ((198, 40, 37), (250, 72, 87)),
    ((32, 35, 36), (36.5, 39, 42)),
    # Black and white endpoints
    ((0, 0, 0), (0, 0, 0)),
    ((255, 255, 255), (255, 255, 255)),
)


@lru_cache(maxsize=1)
def _webcam_lut():
    # Pillow lays out red fastest in a 3D lookup table.
    levels = np.linspace(0, 255, 33, dtype=np.float32)
    blue, green, red = np.meshgrid(levels, levels, levels, indexing="ij")
    rgb = np.stack((red, green, blue), axis=-1)
    offset = np.zeros_like(rgb)
    # A weak identity contribution limits extrapolation beyond measured colors.
    total = np.full(rgb.shape[:-1], 256.0 ** -4, dtype=np.float32)
    for source, target in _COLOR_PAIRS:
        source = np.asarray(source, dtype=np.float32)
        distance_sq = np.sum((rgb - source) ** 2, axis=-1)
        weight = (distance_sq + 15.0 ** 2) ** -2
        offset += weight[..., None] * (np.asarray(target, dtype=np.float32) - source)
        total += weight
    table = np.clip((rgb + offset / total[..., None]) / 255, 0, 1)
    return ImageFilter.Color3DLUT(len(levels), table.ravel(), channels=3)


def recorded_webcam_frame(rgb):
    corrected = Image.fromarray(rgb).filter(_webcam_lut())
    luma, cb, cr = corrected.convert("YCbCr").split()
    # The reference videos store one chroma sample per 2×2 luma samples.
    cb = cb.reduce(2).resize(luma.size, Image.Resampling.BILINEAR)
    cr = cr.reduce(2).resize(luma.size, Image.Resampling.BILINEAR)
    return np.array(Image.merge("YCbCr", (luma, cb, cr)).convert("RGB"))
