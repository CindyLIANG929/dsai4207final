"""Guards on the pieces the conclusions rest on: the golds and the evidence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import data, pipeline, relation_axes, stage1, stage2  # noqa: E402


@pytest.fixture(scope="module")
def sample():
    items, features = relation_axes.build_items(per_class=1, seed=4207)
    scenes = {s["scene_id"]: s for s in features["scenes"]}
    return items, scenes


def test_box_layout_is_total_and_disjoint():
    """Every box pair gets exactly one class; the four classes never overlap."""
    boxes = [(0, 0, 10, 10), (20, 0, 30, 10), (0, 20, 10, 30), (5, 5, 15, 15), (5, 0, 15, 8)]
    for a in boxes:
        for b in boxes:
            label = stage2.layout_of_boxes(a, b)
            assert label in {"above", "below", "beside", "overlap"}
            if label == "overlap":
                assert min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
            else:
                assert not (min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]))


def test_layout_above_below_are_mirrors():
    a, b = (0, 0, 10, 10), (0, 20, 10, 30)
    assert stage2.layout_of_boxes(a, b) == "above"
    assert stage2.layout_of_boxes(b, a) == "below"


def test_simple_gold_ties_are_flagged(sample):
    """Where two boxes share an x extent the gold ties (left == right == False).
    Those pairs must be marked undefined, or they are scored as free wrong answers."""
    items, _ = sample
    for item in items:
        g, d = item["gold_simple"], item["defined"]
        if g["left"] == g["right"]:
            assert not d["x"], "a tie must not be counted as a well posed x axis"
        if g["above"] == g["under"]:
            assert not d["y"]


def test_containment_is_not_a_direction():
    """A box inside another has no left/right, but keeps a usable y axis."""
    from scene import relation_axes as R
    scene = {"objects": {"a": {"bbox": [0, 0, 100, 100]}, "b": {"bbox": [40, 10, 60, 30]}}}
    flags = R.axes_defined(scene, "a", "b")
    assert flags["x"] is False
    assert flags["y"] is True


def test_overlap_agrees_with_boxes(sample):
    items, scenes = sample
    for item in items:
        scene = scenes[item["scene_id"]]
        sb = scene["objects"][item["subject"]]["bbox"]
        ob = scene["objects"][item["object"]]["bbox"]
        inter = min(sb[2], ob[2]) > max(sb[0], ob[0]) and min(sb[3], ob[3]) > max(sb[1], ob[1])
        assert item["gold_simple"]["overlap"] is inter


def test_evidence_regimes_differ(sample):
    """initial and final must not be the same string, or the regime comparison
    measures nothing."""
    items, scenes = sample
    item = items[0]
    # edit.initial_state needs the raw scene (it reads the mask file), not the
    # cached feature dict the sampler works from
    raw = {s["scene_id"]: s for s in data.load_scenes(stage1.DATASET / "scenes.jsonl")}
    scene = raw[item["scene_id"]]
    events = pipeline.edit.make_events(scene, 4207, scale=3.0)
    initial, _ = pipeline.evidence(scene, {"events": events, "at_seq": 4}, "bbox", "initial")
    assert "EDITS" not in initial
    traj, _ = pipeline.evidence(scene, {"events": events, "at_seq": 4}, "bbox", "traj")
    assert "EDITS" in traj
    assert traj != initial


def test_stage2_items_are_balanced():
    items = stage2.build(per_scene=2, scenes=40, seed=4207)
    if not items:
        pytest.skip("no stage-2 items in this slice")
    changed = sum(i["changed"] for i in items)
    assert 0 < changed < len(items), "a sample that never moves cannot measure propagation"


def test_vocabulary_is_data_driven():
    _, features = relation_axes.build_items(per_class=1, seed=4207)
    vocab = relation_axes.vocabulary(features)
    assert len(vocab) >= 40
    assert len(set(vocab)) == len(vocab)


def test_prompt_states_the_definitions(sample):
    """The simple axis is only well posed if the prompt carries the definitions."""
    items, scenes = sample
    item = items[0]
    text = relation_axes.prompt_simple(item, "EVIDENCE")
    for field in relation_axes.SIMPLE:
        assert field in text
    assert "centre" in text


def test_relative_frame_puts_b_at_the_origin(sample):
    """`bbox_rel` must preserve every difference while removing the absolute cue:
    B's centre lands on (0,0) and A keeps its offset from B."""
    import re
    from scene import relation_axes as R

    items, scenes = sample
    item = items[0]
    scene = scenes[item["scene_id"]]
    text = R.render_relative(scene, item)
    rows = dict(re.findall(r"([\w\-]+): [^,]+, bbox=\[(-?\d+), (-?\d+), (-?\d+), (-?\d+)\]", text)
                and [(m[0], list(map(int, m[1:]))) for m in
                     re.findall(r"([\w\-]+): [^,]+, bbox=\[(-?\d+), (-?\d+), (-?\d+), (-?\d+)\]", text)])
    b = rows[item["object"]]
    assert abs((b[0] + b[2]) / 2) <= 1 and abs((b[1] + b[3]) / 2) <= 1
    sb = scene["objects"][item["subject"]]["bbox"]
    ob = scene["objects"][item["object"]]["bbox"]
    expected = (sb[0] + sb[2]) / 2 - (ob[0] + ob[2]) / 2
    a = rows[item["subject"]]
    assert abs((a[0] + a[2]) / 2 - expected) <= 1


def test_mirror_table_is_the_inverse():
    from scene import selfcheck

    base = {"left": True, "right": False, "above": False, "under": True, "overlap": False}
    good = {"left": False, "right": True, "above": True, "under": False, "overlap": False}
    bad = dict(good, left=True, right=False)          # same word both ways
    hit, total = selfcheck.agreement(base, good)
    assert hit == total == 5
    hit_bad, _ = selfcheck.agreement(base, bad)
    assert hit_bad < total


def test_crop_frame_contains_only_the_pair(sample):
    """`crop` must re-base to the union of A and B and drop everything else --
    other objects would sit outside the frame and leak the global layout back in."""
    from scene import relation_axes as R

    items, scenes = sample
    item = items[0]
    text = R.render_crop(scenes[item["scene_id"]], item)
    assert item["subject"] in text and (item["object"] in text)
    nums = [int(n) for n in __import__("re").findall(r"bbox=\[(-?\d+), (-?\d+), (-?\d+), (-?\d+)\]", text)[0]]
    assert min(nums) >= 0 and max(nums) <= 100


def test_diff_block_has_no_verdict(sample):
    """`bbox_diff` may hand over the subtraction, never the comparison."""
    from scene import relation_axes as R

    items, scenes = sample
    text = R.render_diff(scenes[items[0]["scene_id"]], items[0])
    assert "PAIRWISE DIFFERENCES" in text
    assert "centre_x(A) - centre_x(B)" in text
    tail = text[text.index("PAIRWISE DIFFERENCES"):].lower()
    for verdict in ("left", "right", "above", "under", "overlap ="):
        assert verdict not in tail, f"the diff block leaked a verdict: {verdict}"


def test_crop_image_is_smaller_than_the_photo(sample):
    import base64
    import io

    from PIL import Image

    from scene import relation_axes as R

    items, scenes = sample
    scene = scenes[items[0]["scene_id"]]
    cropped = Image.open(io.BytesIO(base64.b64decode(R.crop_image(scene, items[0]))))
    full = Image.open(ROOT / scene["image_path"])
    assert cropped.width <= full.width and cropped.height <= full.height
    assert cropped.width * cropped.height < full.width * full.height


def test_diff_block_is_arithmetically_true(sample):
    """The probe claim depends on the diff block being exactly right: if the sign
    disagreed with the gold, the gain would be an artefact."""
    from scene import relation_axes as R
    import re

    items, scenes = sample
    for item in items:
        scene = scenes[item["scene_id"]]
        text = R.render_diff(scene, item)
        m = re.search(r"centre_x\(A\) - centre_x\(B\) = ([+-]?[\d.]+) px", text)
        assert m, "diff block missing the x difference"
        dx = float(m.group(1))
        a = scene["objects"][item["subject"]]["bbox"]
        b = scene["objects"][item["object"]]["bbox"]
        assert abs(dx - ((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2)) <= 0.11
        assert (dx < 0) == item["gold_simple"]["left"] or dx == 0


def test_no_duplicate_object_pairs():
    """PSG annotates several predicates per pair ("on" and "standing on"). Asking
    the same picture twice with different gold answers makes one unanswerable."""
    from scene import relation_axes as R

    items, _ = R.build_items()
    pairs = [(i["scene_id"], i["subject"], i["object"]) for i in items]
    assert len(pairs) == len(set(pairs)), "duplicate object pair in the item set"


def test_predicate_items_have_unique_ids():
    """The id is the resume key: every run stores `done` as a set of item ids.

    Numbering inside each predicate group produced the same id for two different
    pairs from one scene ("psg_X__p13" twice). One of them was then skipped on
    resume and both were counted twice in R@K, so the denominator was wrong in a
    way no accuracy number would reveal.
    """
    from collections import Counter

    from scene import relation_axes as R

    items, _ = R.build_predicate_items()
    ids = Counter(i["item_id"] for i in items)
    assert max(ids.values()) == 1, f"colliding item ids: {[k for k, v in ids.items() if v > 1]}"
    pairs = Counter((i["scene_id"], i["subject"], i["object"]) for i in items)
    assert max(pairs.values()) == 1, "the same pair is asked twice on the predicate axis"
