"""Ollama client with schema-constrained decoding.

`format: "json"` only guarantees syntactically valid JSON. In a pilot run that
was not enough: the model answered `{"book_7": [...]}` when asked for
`{"bbox": [...]}` -- correct numbers, wrong key. Passing a JSON Schema to
`format` removes that whole failure class, which otherwise shows up as model
error and silently deflates whichever condition has the longest prompt.
"""

from __future__ import annotations

import json
import time

import requests

ENDPOINT = "http://127.0.0.1:11434/api/chat"

SCHEMAS = {
    "bool": {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unknown"]}},
        "required": ["answer"],
    },
    "fill": {
        "type": "object",
        "properties": {"fill_ratio": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["fill_ratio"],
    },
    "count": {
        "type": "object",
        "properties": {"components": {"type": "integer", "minimum": 0}},
        "required": ["components"],
    },
    "choice": {
        "type": "object",
        "properties": {"larger": {"type": "string"}},
        "required": ["larger"],
    },
    "bbox": {
        "type": "object",
        "properties": {
            "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
        },
        "required": ["bbox"],
    },
    "ids": {
        "type": "object",
        "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["ids"],
    },
    "tool_call": {
        "type": "object",
        "properties": {
            "tool": {"type": "string"},
            "args": {"type": "object"},
        },
        "required": ["tool"],
    },
}

FAMILY_SCHEMA = {
    "contact": "bool",
    "enclosure": "bool",
    "box_overlap": "bool",
    "occlusion": "bool",
    "fill": "fill",
    "components": "count",
    "area_compare": "choice",
    "bbox_state": "bbox",
    "state_at": "bbox",
    "contact_at": "bool",
    "fill_at": "fill",
    "diff_ids": "ids",
    "order_changed": "bool",
    "layer_changed": "bool",
}


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str, temperature: float = 0.0, seed: int = 4207,
                 timeout: int = 60, num_ctx: int = 2048, think: bool = False):
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.think = think

    def _wait_until_ready(self, attempts: int = 6, delay: float = 3.0) -> None:
        """The local server can drop connections while it reloads a model.

        Retrying the request immediately just burns an attempt, so probe the
        tags endpoint first and give the server a moment to come back.
        """
        for _ in range(attempts):
            try:
                if requests.get("http://127.0.0.1:11434/api/tags", timeout=5).ok:
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(delay)

    def generate(self, system: str, prompt: str, schema_name, images: list[str] | None = None,
                 retries: int = 3) -> tuple[dict, dict]:
        # accept either a registry key or a ready-made schema dict
        # schema_name=None skips the grammar: with thinking enabled the JSON grammar
        # constrains the reasoning itself, and the model then loops instead of thinking
        if schema_name is None:
            schema_obj = None
        else:
            schema_obj = schema_name if isinstance(schema_name, dict) else SCHEMAS[schema_name]
        message = {"role": "user", "content": prompt}
        if images:
            message["images"] = images
        payload = {
            "model": self.model,
            "stream": False,
            **({"format": schema_obj} if schema_obj else {}),
            "think": self.think,
            "messages": [{"role": "system", "content": system}, message],
            "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx},
        }
        last_error = None
        for attempt in range(retries + 1):
            started = time.perf_counter()
            try:
                # a fresh connection per request: keep-alive sockets go stale when the
                # server reloads a model, and a dead socket blocks for the full timeout
                response = requests.post(ENDPOINT, json=payload, timeout=(5, self.timeout),
                                         headers={"Connection": "close"})
                response.raise_for_status()
                body = response.json()
                raw = body.get("message", {}).get("content", "")
                parsed = json.loads(raw) if schema_obj else {"text": raw}
                meta = {
                    "latency_seconds": round(time.perf_counter() - started, 4),
                    "prompt_tokens": body.get("prompt_eval_count"),
                    "completion_tokens": body.get("eval_count"),
                    "attempt": attempt + 1,
                    "raw": raw,
                }
                return parsed, meta
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                if "Connection" in type(exc).__name__ or "Timeout" in type(exc).__name__:
                    self._wait_until_ready()
                if schema_obj:
                    payload["messages"][-1]["content"] = prompt + "\nReturn only the JSON object."
        raise OllamaError(last_error or "unknown error")


def available_models() -> list[str]:
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=10)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except Exception:  # noqa: BLE001
        return []
