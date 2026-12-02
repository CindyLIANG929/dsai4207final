"""Prompt construction. One system prompt for every condition.

Only the EVIDENCE block changes between conditions; the instructions, the
question wording and the output schema are identical. That is what makes the
comparison a representation comparison rather than a prompt comparison.
"""

from __future__ import annotations

SYSTEM = """You answer questions about objects in an image, using only the evidence provided.

Rules:
- Answer from the given evidence, not from what such a scene usually looks like.
- If the evidence cannot determine the answer, return "unknown". "unknown" is a correct answer when the information is genuinely absent; guessing is an error.
- Do not explain. Return one JSON object matching the requested schema."""

PIXELS_NOTE = """The evidence is the attached image plus a legend of object ids. Measure from the image itself."""


TOOL_SYSTEM = """You do not compute anything yourself. You choose one tool that can answer the question from the evidence, and you pass its arguments.

Rules:
- Pick a tool whose output actually determines the answer. If the available tools cannot determine it, return "tool": "none".
- Never guess the answer; your only job is the routing decision.
- Return one JSON object: {"tool": "<name>", "args": {...}}."""


def build_tool(scene: dict, item: dict, evidence: str, condition: str, tools: list[dict],
               log: str | None = None) -> str:
    listing = "\n".join(f'- {t["name"]}({", ".join(t["args"])}): {t["desc"]}' for t in tools)
    parts = [
        "The evidence below is the only geometry you have.",
        "",
        f"CANVAS: {scene['width']}x{scene['height']} pixels",
        "",
        f"EVIDENCE:\n{evidence}",
    ]
    if log:
        parts += ["", "EDIT LOG — not yet reflected in the evidence above:", log]
    parts += [
        "",
        f"QUESTION: {item['question']}",
        "",
        "AVAILABLE TOOLS (this list is all you have; anything missing cannot be computed):",
        listing or "(none)",
        "",
        'Return {"tool": "<name>", "args": {...}} or {"tool": "none"}.',
    ]
    return "\n".join(parts)


def build(scene: dict, item: dict, evidence: str, condition: str, log: str | None = None) -> str:
    intro = PIXELS_NOTE if condition == "pixels" else "The evidence below is the only geometry you have."
    parts = [
        intro,
        "",
        f"CANVAS: {scene['width']}x{scene['height']} pixels",
        "",
        f"EVIDENCE:\n{evidence}",
    ]
    if log:
        parts += [
            "",
            "EDIT LOG — not yet reflected in the evidence above. Apply these edits in seq order to the "
            "EVIDENCE, then answer about the resulting state:",
            log,
        ]
    parts += [
        "",
        f"QUESTION: {item['question']}",
        "",
        f"Return JSON for: {item['family']}.",
    ]
    return "\n".join(parts)
