"""Tests for the hybrid method: catalogue gating and the interpreter."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scene import tools  # noqa: E402


def obj(oid, bbox, spans=None, area=None, fill=None, components=None):
    return {"id": oid, "label": oid, "bbox": list(bbox), "extent": list(bbox),
            "spans": spans or [], "area": area, "fill": fill, "components": components}


SCENE = {"width": 80, "height": 80, "objects": {
    "a": obj("a", (0, 0, 10, 10)),
    "b": obj("b", (20, 0, 30, 10)),
}}


def test_catalogue_is_bounded_by_representation():
    bbox_tools = {t["name"] for t in tools.catalog("bbox")}
    mask_tools = {t["name"] for t in tools.catalog("mask")}
    summary_tools = {t["name"] for t in tools.catalog("summary")}
    assert "touch" not in bbox_tools and "fill_of" not in bbox_tools
    assert "touch" in mask_tools and "fill_of" not in mask_tools
    assert "fill_of" in summary_tools and "touch" not in summary_tools
    assert tools.catalog("pixels") == []


def test_bbox_has_no_component_tool():
    assert "components_of" not in {t["name"] for t in tools.catalog("bbox")}


def test_box_gap_thresholds_into_a_contact_answer():
    item = {"family": "contact", "subject": "a", "object": "b", "task": "static"}
    answer, status = tools.run("bbox", item, SCENE, {"tool": "box_gap", "args": {"a": "a", "b": "b"}})
    assert status == "ok"
    assert answer == {"answer": "no"}          # gap is 10px, above the 4px rule


def test_unavailable_tool_is_a_routing_failure():
    item = {"family": "fill", "subject": "a", "object": None, "task": "static"}
    answer, status = tools.run("bbox", item, SCENE, {"tool": "fill_of", "args": {"id": "a"}})
    assert answer is None
    assert status == "not_available"


def test_wrong_tool_falls_back_to_unknown_for_boolean_families():
    item = {"family": "contact", "subject": "a", "object": "b", "task": "static"}
    answer, status = tools.run("bbox", item, SCENE, {"tool": "bbox_of", "args": {"id": "a"}})
    assert answer == {"answer": "unknown"}
    assert status == "fallback_unknown"


def test_occlusion_needs_an_explicit_none():
    item = {"family": "occlusion", "subject": "a", "object": "b", "task": "static"}
    answer, status = tools.run("bbox", item, SCENE, {"tool": "none"})
    assert answer == {"answer": "unknown"}
    answer, status = tools.run("bbox", item, SCENE, {"tool": "box_overlap", "args": {"a": "a", "b": "b"}})
    assert answer is None


def test_compare_area_returns_the_larger_id():
    item = {"family": "area_compare", "subject": "a", "object": "b", "task": "static"}
    scene = {"width": 80, "height": 80, "objects": {
        "a": obj("a", (0, 0, 10, 10)), "b": obj("b", (0, 0, 20, 20))}}
    answer, status = tools.run("summary", item, scene, {"tool": "compare_area", "args": {"a": "a", "b": "b"}})
    assert status == "ok"
    assert answer == {"larger": "b"}
