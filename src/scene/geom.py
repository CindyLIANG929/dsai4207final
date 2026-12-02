"""Pixel geometry: the gold standard for every question in this project.

All answers are defined on panoptic masks, not on bounding boxes. That is the
whole point: a bounding box is a lossy projection of a mask (on PSG they are
literally the mask's outer rectangle), so any question whose gold is defined on
pixels has a representation-dependent ceiling.

Panoptic masks are mutually exclusive, so pixel intersection between two
objects is always zero. Relation geometry therefore uses boundary adjacency,
enclosure and extent ordering -- never IoU between objects.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

ADJACENCY_PX = 3


def decode_segment_map(path) -> np.ndarray:
    """PSG stores panoptic ids as R + 256*G + 65536*B."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int64)
    return rgb[..., 0] + 256 * rgb[..., 1] + 256 * 256 * rgb[..., 2]


def _down(mask: np.ndarray, factor: int) -> np.ndarray:
    h, w = mask.shape
    h2, w2 = h // factor * factor, w // factor * factor
    return mask[:h2, :w2].reshape(h2 // factor, factor, w2 // factor, factor).any(axis=(1, 3))


def _dilate(mask: np.ndarray, steps: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        shifted = out.copy()
        shifted[1:, :] |= out[:-1, :]
        shifted[:-1, :] |= out[1:, :]
        shifted[:, 1:] |= out[:, :-1]
        shifted[:, :-1] |= out[:, 1:]
        out = shifted
    return out


def component_count(mask: np.ndarray) -> int:
    """Number of 4-connected components."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    count = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        count += 1
        queue = deque([(y0, x0)])
        seen[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
    return count


def fill_holes(mask: np.ndarray, factor: int = 4) -> np.ndarray:
    """Fill interior holes by flooding the exterior at reduced resolution."""
    small = _down(mask, factor)
    pad = np.pad(~small, 1, constant_values=True)
    h, w = pad.shape
    outside = np.zeros_like(pad, dtype=bool)
    queue = deque([(0, 0)])
    outside[0, 0] = True
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and pad[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                queue.append((ny, nx))
    filled_small = ~outside[1:-1, 1:-1]
    return np.repeat(np.repeat(filled_small, factor, axis=0), factor, axis=1)


def spans(mask: np.ndarray, rows: int = 12) -> list[tuple[int, int, int]]:
    """Scanline encoding of a mask: (y, x_start, x_end) at `rows` sample lines.

    Chosen over polygon simplification because Douglas-Peucker introduces an
    uncontrolled approximation step; a scanline table is lossless up to row
    resolution and its token budget is a single knob.
    """
    ys = np.nonzero(mask.any(axis=1))[0]
    if ys.size == 0:
        return []
    y1, y2 = int(ys.min()), int(ys.max())
    if y2 == y1:
        lines = [y1]
    else:
        step = max(1, (y2 - y1 + 1) // rows)
        lines = list(range(y1, y2 + 1, step))[:rows]
        if lines[-1] != y2:
            lines[-1] = y2  # keep the bottom row so the extent is recoverable
    out = []
    for y in lines:
        xs = np.nonzero(mask[y])[0]
        if xs.size:
            out.append((int(y), int(xs.min()), int(xs.max())))
    return out


class ObjectShape:
    """One annotated object, with both pixel truth and its box projection."""

    __slots__ = ("id", "label", "bbox", "area", "fill", "components", "centroid", "pixels", "extent")

    def __init__(self, obj, segment_map: np.ndarray):
        self.id = obj["id"]
        self.label = obj["label"]
        self.bbox = [float(v) for v in obj["bbox"]]
        x1, y1, x2, y2 = self.bbox
        box_area = max(1e-6, (x2 - x1) * (y2 - y1))
        mask = segment_map == obj["segment_id"]
        if not mask.any():
            self.pixels = None
            self.area = 0.0
            self.fill = 0.0
            self.components = 0
            self.centroid = ((x1 + x2) / 2, (y1 + y2) / 2)
            self.extent = (x1, y1, x2, y2)
            return
        ys, xs = np.nonzero(mask)
        self.pixels = mask
        self.area = float(mask.sum())
        self.fill = self.area / box_area
        self.components = component_count(mask)
        self.centroid = (float(xs.mean()), float(ys.mean()))
        self.extent = (float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0)

    def span_table(self, rows: int = 12):
        return [] if self.pixels is None else spans(self.pixels, rows)


def touching(a: ObjectShape, b: ObjectShape, tol: int = ADJACENCY_PX) -> bool:
    """True when the two masks come within `tol` pixels."""
    if a.pixels is None or b.pixels is None:
        return False
    return bool(np.logical_and(a.pixels, _dilate(b.pixels, tol)).any())


def encloses(container: ObjectShape, inner: ObjectShape) -> bool:
    """True when `inner` lies inside the filled region of `container`."""
    if container.pixels is None or inner.pixels is None:
        return False
    if container.id == inner.id:
        return False
    filled = fill_holes(container.pixels)
    inner_px = inner.pixels
    h = min(filled.shape[0], inner_px.shape[0])
    w = min(filled.shape[1], inner_px.shape[1])
    overlap = np.logical_and(filled[:h, :w], inner_px[:h, :w]).sum()
    return bool(overlap >= 0.98 * inner_px[:h, :w].sum())


def boxes_overlap(a, b) -> bool:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy > 0


def pairwise_relations(objects: dict[str, ObjectShape]) -> dict[tuple[str, str], dict]:
    """Precompute adjacency and enclosure for every ordered pair."""
    ids = list(objects)
    out = {}
    for a in ids:
        for b in ids:
            if a == b:
                continue
            out[(a, b)] = {
                "touch": touching(objects[a], objects[b]),
                "enclosed_by": encloses(objects[b], objects[a]),
            }
    return out
