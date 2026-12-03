"""Provider-independent M4 handoff helpers; no models, network or paid calls."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from string import Formatter
from typing import Any

from src.contracts.m3 import (
    ContractError, canonical_json, config_sha256, file_sha256, find_secret_keys,
    load_json, parse_json, query_sha256,
)

SCHEMA_VERSION = "m4.v1"
IMAGE_VARIANTS = ("clean", "blur", "blur_strong", "low_light", "low_light_strong", "occlusion")
HISTORY_STRATEGIES = ("none", "full", "summary", "window2")
EVIDENCE_MODES = ("web", "image", "fusion_fixed", "fusion_adaptive")
STATUSES = ("ok", "error", "blocked")
REFERENCE_KEYS = frozenset({"reference_answer", "reference_answers", "ground_truth",
    "ground_truths", "ans_full", "ans_short", "gold_answer", "gold_answers", "answer", "answers"})


def object_sha256(value: Any) -> str:
    return query_sha256(canonical_json(value))


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row["condition_id"], row["interaction_id"], row["image_variant"])


def safe_image_path(root: str | Path, relative: str) -> Path:
    """Portable POSIX relative paths only; reject traversal, drives and symlinks out."""
    if not nonempty(relative) or "\\" in relative:
        raise ContractError("image_path must be a nonempty POSIX relative path")
    path = PurePosixPath(relative)
    if path.is_absolute() or PureWindowsPath(relative).drive or ".." in path.parts:
        raise ContractError("image_path escapes the image root")
    base = Path(root).resolve()
    resolved = (base / relative).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ContractError("image_path resolves outside the image root") from exc
    if not resolved.is_file():
        raise ContractError("image_path does not name a readable file")
    return resolved


def reference_fields(value: Any) -> bool:
    if isinstance(value, dict):
        return any(str(key).lower() in REFERENCE_KEYS or reference_fields(item)
                   for key, item in value.items())
    if isinstance(value, list):
        return any(reference_fields(item) for item in value)
    return False


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ContractError("JSONL file cannot be read as UTF-8") from exc
    # Unicode separators inside JSON strings are data; only newlines delimit rows.
    lines = text.removesuffix("\n").split("\n") if text else []
    result = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise ContractError(f"Blank JSONL line {number}")
        value = parse_json(line)
        if not isinstance(value, dict):
            raise ContractError(f"JSONL line {number} must be an object")
        if find_secret_keys(value):
            raise ContractError(f"Credential field in JSONL line {number}; value omitted")
        result.append(value)
    return result


def validate_conditions(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(config, dict) or config.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("Invalid M4 conditions schema")
    if find_secret_keys(config):
        raise ContractError("Credential fields are forbidden in conditions")
    rows = config.get("conditions")
    if not isinstance(rows, list) or not rows:
        raise ContractError("conditions must be a nonempty list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not nonempty(row.get("condition_id")):
            raise ContractError("Condition needs condition_id")
        if row["condition_id"] in result:
            raise ContractError("Duplicate condition_id")
        if type(row.get("uses_image")) is not bool:
            raise ContractError("uses_image must be boolean")
        if row.get("evidence_mode") not in EVIDENCE_MODES:
            raise ContractError("Unknown evidence_mode")
        if row.get("history_strategy") not in HISTORY_STRATEGIES:
            raise ContractError("Unknown history_strategy")
        result[row["condition_id"]] = row
    return result


def request_sha256(effective_input: dict[str, Any]) -> str:
    """Exact semantic input identity for reuse, excluding run and manifest IDs.

    D records actual transmitted prompt text, ordered evidence and history,
    image bytes hash, provider/model/revision and generation parameters.
    Changing any of these prevents reuse. No credentials belong here.
    """
    if find_secret_keys(effective_input) or reference_fields(effective_input):
        raise ContractError("Private/reference fields in generation input")
    return object_sha256(effective_input)


def render_evidence_text(documents: list[dict[str, Any]]) -> str:
    """Stable public evidence envelope shared by all M4 generation conditions."""
    return "\n\n".join(f"[{doc['source']}:{doc['doc_id']}]\n{doc['text']}" for doc in documents)


def render_user_prompt(template: str, query: str, documents: list[dict[str, Any]]) -> str:
    try:
        fields = []
        for _, field, spec, conversion in Formatter().parse(template):
            if field is not None:
                if field not in ("query", "evidence") or spec or conversion:
                    raise ContractError("User prompt only allows plain query/evidence placeholders")
                fields.append(field)
        if set(fields) != {"query", "evidence"}:
            raise ContractError("User prompt must include query and evidence")
        return template.format(query=query, evidence=render_evidence_text(documents))
    except (ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("Invalid user prompt template") from exc
