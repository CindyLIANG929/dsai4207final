"""Unit tests for geometry, item generation and scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import metrics, oracle  # noqa: E402
from scene.geom import component_count, encloses, spans, touching  # noqa: E402


class FakeShape:
    """Minimal stand-in for geom.ObjectShape."""

    def __init__(self, oid, mask, label="thing", bbox=None):
        self.id = oid
        self.label = label
        self.pixels = mask
        self.area = float(mask.sum())
        ys, xs = np.nonzero(mask)
        self.bbox = bbox or [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
        box = (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
        self.fill = self.area / max(1e-6, box)


def blob(h=40, w=60, y=10, x=10, canvas=(100, 120)):
    mask = np.zeros(canvas, dtype=bool)
    mask[y:y + h, x:x + w] = True
    return mask


def test_spans_keep_top_and_bottom():
    mask = blob()
    rows = spans(mask, rows=5)
    assert rows[0][0] == 10
    assert rows[-1][0] == 49  # bottom row preserved even when the stride skips it


def test_components_counts_separate_blobs():
    mask = blob(10, 10, 5, 5) | blob(10, 10, 40, 60)
    assert component_count(mask) == 2


def test_touching_is_distance_based():
    a = FakeShape("a", blob(20, 20, 10, 10))
    b = FakeShape("b", blob(20, 20, 10, 31))   # 1px gap
    c = FakeShape("c", blob(20, 20, 10, 60))   # far
    assert touching(a, b, tol=3)
    assert not touching(a, c, tol=3)


def test_encloses_uses_filled_holes():
    ring = np.zeros((80, 80), dtype=bool)
    ring[10:70, 10:70] = True
    ring[30:50, 30:50] = False          # a hole
    inner = np.zeros((80, 80), dtype=bool)
    inner[35:45, 35:45] = True          # inside the hole
    outer = FakeShape("outer", ring)
    target = FakeShape("inner", inner)
    assert encloses(outer, target)
    assert not encloses(target, outer)


def test_scoring_normalises_boolean_gold():
    item = {"family": "contact", "gold": True}
    assert metrics.score(item, {"answer": "yes"})["correct"]
    assert not metrics.score(item, {"answer": "no"})["correct"]
    item = {"family": "occlusion", "gold": "unknown"}
    assert metrics.score(item, {"answer": "unknown"})["correct"]


def test_scoring_tolerances():
    assert metrics.score({"family": "fill", "gold": 0.63}, {"fill_ratio": 0.61})["correct"]
    assert not metrics.score({"family": "fill", "gold": 0.63}, {"fill_ratio": 0.40})["correct"]
    assert metrics.score({"family": "bbox_state", "gold": [1, 2, 3, 4]}, {"bbox": [1, 2, 3, 5]})["correct"]
    assert not metrics.score({"family": "bbox_state", "gold": [1, 2, 3, 4]}, {"bbox": [1, 2, 3, 9]})["correct"]


def test_oracle_bbox_cannot_recover_fill():
    scene = {"objects": {"a": {"bbox": [0, 0, 10, 10], "extent": [0, 0, 10, 10],
                               "area": 50.0, "fill": 0.5, "components": 1,
                               "centroid": [5, 5], "spans": [[0, 0, 9], [9, 0, 9]]}}}
    item = {"family": "fill", "subject": "a", "object": None}
    assert oracle.answer("bbox", item, scene)["fill_ratio"] == 1.0
    assert oracle.answer("summary", item, scene)["fill_ratio"] == 0.5


def test_oracle_occlusion_always_abstains():
    scene = {"objects": {"a": {"bbox": [0, 0, 10, 10]}, "b": {"bbox": [5, 5, 20, 20]}}}
    item = {"family": "occlusion", "subject": "a", "object": "b"}
    for condition in ("bbox", "mask", "summary"):
        assert oracle.answer(condition, item, scene)["answer"] == "unknown"


def test_rescale_preserves_area_and_connectivity():
    """The old forward-scatter version left holes when enlarging: a 40x40 square
    scaled by 1.25 came out as 1600 scattered pixels in 121 components, so area,
    fill ratio and component counts were all wrong downstream."""
    import numpy as np

    from scene.edit import rescale
    from scene.geom import component_count

    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True          # 40 x 40 = 1600 px
    for factor in (1.18, 1.25, 0.8):
        out = rescale(mask, factor)
        components = component_count(out)   # same 4-connectivity as the pipeline
        expected = 1600 * factor * factor
        assert components == 1, f"factor {factor} broke the mask into {components} pieces"
        assert abs(out.sum() - expected) / expected < 0.05, (
            f"factor {factor}: area {out.sum()} vs expected {expected:.0f}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
