"""Tests for the edit layer, temporal scoring and the replay oracle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import edit, metrics, oracle  # noqa: E402


def square(y=10, x=10, h=20, w=20, canvas=(80, 80)):
    mask = np.zeros(canvas, dtype=bool)
    mask[y:y + h, x:x + w] = True
    return mask


def obj(oid, bbox, layer=0, visible=True):
    x1, y1, x2, y2 = bbox
    return {
        "id": oid, "label": oid, "bbox": list(bbox),
        "area": float((x2 - x1) * (y2 - y1)), "fill": 1.0, "components": 1,
        "centroid": [(x1 + x2) / 2, (y1 + y2) / 2], "extent": list(bbox),
        "spans": [[int(y1), int(x1), int(x2 - 1)], [int(y2 - 1), int(x1), int(x2 - 1)]],
        "layer": layer, "visible": visible,
    }


def state():
    return {
        "masks": {"a": square(), "b": square(y=40, x=40)},
        "objects": {"a": obj("a", (10, 10, 30, 30), 0), "b": obj("b", (40, 40, 60, 60), 1)},
        "canvas": [80, 80],
        "labels": {"a": "a", "b": "b"},
    }


def test_translate_shifts_and_clips():
    mask = square(y=10, x=10, h=10, w=10)
    moved = edit.translate(mask, 5, -4)
    ys, xs = np.nonzero(moved)
    assert (ys.min(), xs.min()) == (6, 15)
    clipped = edit.translate(mask, -50, 0)
    assert clipped.sum() == 0


def test_features_follow_the_mask():
    f = edit.features(square(y=10, x=10, h=20, w=20), {"id": "a", "label": "a"})
    assert f["bbox"] == [10.0, 10.0, 30.0, 30.0]
    assert f["area"] == 400
    assert f["fill"] == 1.0
    assert f["components"] == 1


def test_state_at_applies_only_events_up_to_seq():
    events = [
        {"seq": 1, "action": "move", "object_id": "a", "dx": 10, "dy": 0},
        {"seq": 2, "action": "hide", "object_id": "a"},
        {"seq": 3, "action": "move", "object_id": "a", "dx": 10, "dy": 0},
    ]
    after_one = edit.state_at(state(), events, 1)
    assert after_one["objects"]["a"]["bbox"][0] == 20
    assert after_one["objects"]["a"]["visible"] is True
    after_three = edit.state_at(state(), events, 3)
    assert after_three["objects"]["a"]["bbox"][0] == 30
    assert after_three["objects"]["a"]["visible"] is False


def test_events_are_deterministic_and_seeded():
    scene = {"scene_id": "s1", "objects": [
        {"id": "a", "label": "a", "isthing": True},
        {"id": "b", "label": "b", "isthing": True},
        {"id": "c", "label": "c", "isthing": True},
    ]}
    first = edit.make_events(scene, 4207)
    assert first == edit.make_events(scene, 4207)
    assert [e["action"] for e in first].count("hide") == 1
    assert [e["action"] for e in first].count("show") == 1
    assert first.index(next(e for e in first if e["action"] == "hide")) < \
           first.index(next(e for e in first if e["action"] == "show"))


def test_replay_moves_a_box_exactly():
    base = state()
    events = [{"seq": 1, "action": "move", "object_id": "a", "dx": 12, "dy": -7}]
    rep = oracle.replay("bbox", base, events, "a", 1)
    assert rep["bbox"] == [22.0, 3.0, 42.0, 23.0]
    assert rep["spans"][0][0] == 3


def test_temporal_oracle_answers_state_at():
    base = state()
    events = [{"seq": 1, "action": "move", "object_id": "a", "dx": 12, "dy": -7}]
    item = {"family": "state_at", "subject": "a", "object": None, "events": events, "at_seq": 1,
            "gold": [22, 3, 42, 23]}
    answer = oracle.temporal_answer("bbox", item, base)
    assert answer["bbox"] == [22, 3, 42, 23]
    assert metrics.score(item, answer)["correct"]


def test_temporal_oracle_fill_is_one_under_bbox():
    base = state()
    events = [{"seq": 1, "action": "resize", "object_id": "a", "factor": 1.5}]
    item = {"family": "fill_at", "subject": "a", "object": None, "events": events, "at_seq": 1, "gold": 0.4}
    assert oracle.temporal_answer("bbox", item, base)["fill_ratio"] == 1.0


def test_diff_ids_scoring_is_set_based():
    item = {"family": "diff_ids", "gold": ["a", "b"]}
    assert metrics.score(item, {"ids": ["b", "a"]})["correct"]
    assert not metrics.score(item, {"ids": ["a"]})["correct"]
    assert not metrics.score(item, {"ids": ["a", "c"]})["correct"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
