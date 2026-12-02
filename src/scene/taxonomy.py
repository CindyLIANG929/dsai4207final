"""PSG's published relation taxonomy, and the two projections used for scoring.

The classification is PSG's own (the seven families from the paper), not one we
invented. Two things are derived from it:

    LAYOUT_OF   predicate -> above / below / beside / overlap
                the coarsest split a coordinate reader can hope to make

    FAMILY_OF   predicate -> one of the seven published families

Answers are collected in the full 56-word vocabulary and scored on all three
levels, because collapsing the question to three classes was measurably throwing
away information the evidence carried (mask: 41.7% -> 83.3%).
"""

from __future__ import annotations

GROUPS = {
    "Positional Relations": ["over", "in front of", "beside", "on", "in", "attached to"],
    "Common Object-Object Relations": ["hanging from", "on back of", "falling off", "going down", "painted on"],
    "Common Actions": ["walking on", "running on", "crossing", "standing on", "lying on", "sitting on",
                       "leaning on", "flying over", "jumping over", "jumping from", "wearing", "holding",
                       "carrying", "looking at", "guiding", "kissing", "eating", "drinking", "feeding",
                       "biting", "catching", "picking", "playing with", "chasing", "climbing", "cleaning",
                       "playing", "touching", "pushing", "pulling", "opening"],
    "Human Actions": ["cooking", "talking to", "throwing", "slicing"],
    "Actions in Traffic Scene": ["driving", "riding", "parked on", "driving on"],
    "Actions in Sports Scene": ["about to hit", "kicking", "swinging"],
    "Interaction between Background": ["entering", "exiting", "enclosing"],
}

PREDICATES = [p for preds in GROUPS.values() for p in preds]
FAMILY_OF = {p: g for g, preds in GROUPS.items() for p in preds}

# Positions that a coordinate reader can actually separate. `on`, `in` and
# `touching` share one geometric signature, so they land in `overlap`; `in front
# of` needs depth; the rest are support/surface variants of `overlap`.
LAYOUT_OF = {
    "over": "above", "flying over": "above", "jumping over": "above",
    "beside": "beside",
    "on": "overlap", "in": "overlap", "touching": "overlap", "attached to": "overlap",
    "hanging from": "overlap", "on back of": "overlap", "painted on": "overlap",
    "standing on": "overlap", "sitting on": "overlap", "lying on": "overlap",
    "walking on": "overlap", "running on": "overlap", "leaning on": "overlap",
    "parked on": "overlap", "driving on": "overlap", "enclosing": "overlap",
    "in front of": "front",
}
LAYOUTS = ["above", "below", "beside", "overlap"]

# the generic word for each layout, used as the coordinate rule's answer
GENERIC = {"above": "over", "below": "over", "beside": "beside", "overlap": "on", "front": "in front of"}


def family(predicate: str | None) -> str | None:
    return FAMILY_OF.get(predicate)


def layout(predicate: str | None) -> str | None:
    return LAYOUT_OF.get(predicate)


def template() -> str:
    """The vocabulary block shown to the model, grouped the way PSG groups it."""
    lines = [f"- {g} ({len(p)}): " + ", ".join(p) for g, p in GROUPS.items()]
    return "RELATIONSHIPS (choose one, verbatim):\n" + "\n".join(lines)
