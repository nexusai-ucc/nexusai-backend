"""Lectura del JSON que devuelve el LLM."""

from __future__ import annotations

import json
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    """Objeto JSON de una respuesta del LLM, con o sin bloque de código.

    Raises:
        ValueError: si no es un objeto JSON válido.
    """
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else ""
        raw = raw.rstrip().removesuffix("```")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("la respuesta del LLM no es un objeto JSON")
    return parsed
