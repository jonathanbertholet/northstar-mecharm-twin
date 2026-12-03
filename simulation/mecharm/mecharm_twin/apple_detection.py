"""Find red apples in the MechArm twin's 640×480 standing-camera RGB frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# Approximate mount centers in the default twin image, numbered by tree location.
# These describe where to look, independently of which fruit occupies each mount.
REFERENCE_MOUNTS = {
    "M1": (374, 203), "M2": (401, 134), "M3": (330, 58), "M4": (280, 50),
    "M5": (243, 141), "M6": (226, 58), "M7": (199, 126), "M8": (205, 209),
}
CANOPY = (145, 0, 495, 290)


def detect_apples(rgb, *, mount_centers=None, canopy=CANOPY):
    """Return full-frame pixel boxes (inclusive), centers, and optional mount IDs."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 640×480 uint8 RGB standing-camera frame")
    left, top, right, bottom = canopy
    if not (0 <= left < right <= 640 and 0 <= top < bottom <= 480):
        raise ValueError("Canopy must be an in-frame (left, top, right, bottom) crop")
    crop = Image.fromarray(rgb[top:bottom, left:right]).convert("HSV")
    hue, saturation, value = np.asarray(crop).transpose(2, 0, 1)
    red = ((hue <= 11) | (hue >= 242)) & (saturation >= 115) & (value >= 38)
    ys, xs = np.nonzero(red)
    remaining = set(zip(xs.tolist(), ys.tolist()))
    detections = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        pixels = []
        while stack:
            x, y = stack.pop()
            pixels.append((x + left, y + top))
            for nx in range(x - 1, x + 2):
                for ny in range(y - 1, y + 2):
                    if (nx, ny) in remaining:
                        remaining.remove((nx, ny))
                        stack.append((nx, ny))
        if len(pixels) < 500:
            continue
        points = np.asarray(pixels)
        # Touching apples can form one red component. Require real red pixels
        # at each occupied mount before dividing that component between mounts.
        occupied = {}
        for mount, center in (mount_centers or {}).items():
            distance_sq = np.sum((points - center) ** 2, axis=1)
            if np.count_nonzero(distance_sq <= 11**2) >= 180:
                occupied[mount] = distance_sq
        if occupied:
            nearest = np.argmin(list(occupied.values()), axis=0)
            groups = [(mount, points[nearest == i]) for i, mount in enumerate(occupied)]
        else:
            groups = [(None, points)]
        for mount, group in groups:
            if len(group) < 500:
                continue
            x1, y1 = group.min(axis=0).tolist()
            x2, y2 = group.max(axis=0).tolist()
            cx, cy = (x1 + x2 + 1) // 2, (y1 + y2 + 1) // 2
            detections.append({"bbox_xyxy": [x1, y1, x2, y2], "center_px": [cx, cy],
                               "mount_id": mount})
    # An occluder can split one fruit. Only hand off unambiguous mount IDs.
    assigned = [item["mount_id"] for item in detections]
    for item in detections:
        if assigned.count(item["mount_id"]) > 1:
            item["mount_id"] = None
    detections.sort(key=lambda item: (item["center_px"][1], item["center_px"][0]))
    return detections


def annotated_image(rgb, detections):
    image = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(image)
    for item in detections:
        x, y = item["center_px"]
        x1, y1, x2, y2 = item["bbox_xyxy"]
        label = f"{item['mount_id'] or 'Apple'} ({x}, {y})"
        draw.rectangle((x1, y1, x2, y2), outline="#7fffe3", width=2)
        draw.ellipse((x-3, y-3, x+3, y+3), fill="#7fffe3", outline="black")
        label_y = max(0, y1 - 15)
        draw.rectangle((x1, label_y, x1 + draw.textlength(label) + 4, label_y + 14),
                       fill="#10242f")
        draw.text((x1 + 2, label_y), label, fill="white")
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--reference-layout", action="store_true",
                        help="Assign mount IDs using the default twin camera and tree placement")
    parser.add_argument("--annotated", type=Path, help="Save the labeled image")
    args = parser.parse_args()
    with Image.open(args.frame) as source:
        rgb = np.asarray(source.convert("RGB"))
    detections = detect_apples(rgb, mount_centers=REFERENCE_MOUNTS if args.reference_layout else None)
    if args.annotated:
        annotated_image(rgb, detections).save(args.annotated)
    print(json.dumps({"frame": str(args.frame), "apples": detections}))
