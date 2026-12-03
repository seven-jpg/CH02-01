"""M4 证据融合：分来源候选、固定配额、自适应配额、排序与去重。

对应 ``experiments/m4/plan.json`` 的 ``retrieval`` 与 ``adaptive``：
  * 顺序 web -> image，各自按 rank，同 rank 按 doc_id；
  * 先 source+doc_id 去重，再完全相同的 text 去重（保留第一条）；
  * 每条选中文本只能取候选原文前缀，不能重写；
  * 候选不足留空额度，不静默换源补齐；
  * 总预算是 Unicode 字符数，不是 tokenizer token。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SOURCES = ("web", "image")
SOURCE_ORDER = {"web": 0, "image": 1}
DOC_FIELDS = frozenset({"source", "doc_id", "text", "rank", "score"})


class FusionError(ValueError):
    """融合规则或候选结构不合法。"""


@dataclass(frozen=True)
class Allocation:
    web: int
    image: int

    def as_dict(self) -> dict[str, int]:
        return {"web": self.web, "image": self.image}

    @property
    def total(self) -> int:
        return self.web + self.image


def allocation_from_plan(plan: dict[str, Any], name: str) -> Allocation:
    retrieval = plan.get("retrieval")
    if not isinstance(retrieval, dict):
        raise FusionError("plan.retrieval is required")
    value = retrieval.get(name)
    if not isinstance(value, dict) or set(value) != set(SOURCES):
        raise FusionError(f"plan.retrieval.{name} must define web and image quotas")
    quotas = []
    for source in SOURCES:
        amount = value[source]
        if type(amount) is not int or amount < 0:
            raise FusionError(f"plan.retrieval.{name}.{source} must be a nonnegative integer")
        quotas.append(amount)
    allocation = Allocation(web=quotas[0], image=quotas[1])
    total = retrieval.get("total_evidence_chars")
    if type(total) is not int or total <= 0:
        raise FusionError("plan.retrieval.total_evidence_chars must be positive")
    if allocation.total != total:
        raise FusionError(f"{name} quotas must sum to total_evidence_chars")
    return allocation


def validate_docs(docs: Any, *, source: str) -> list[dict[str, Any]]:
    if not isinstance(docs, list):
        raise FusionError("candidates must be lists")
    seen: set[tuple[str, str]] = set()
    for doc in docs:
        if not isinstance(doc, dict) or not DOC_FIELDS <= set(doc):
            raise FusionError("candidate document needs source/doc_id/text/rank/score")
        if doc.get("source") != source:
            raise FusionError("candidate is in the wrong source stream")
        if not isinstance(doc.get("doc_id"), str) or not doc["doc_id"].strip():
            raise FusionError("candidate doc_id must be a nonempty string")
        if not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise FusionError("candidate text must be a nonempty string")
        if type(doc.get("rank")) is not int or doc["rank"] < 1:
            raise FusionError("candidate rank must be a positive integer")
        score = doc.get("score")
        if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
            raise FusionError("candidate score must be numeric or null")
        key = (source, doc["doc_id"])
        if key in seen:
            raise FusionError("duplicate candidate source+doc_id")
        seen.add(key)
    return docs


def ordered_candidates(candidates: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(candidates, dict) or set(candidates) != set(SOURCES):
        raise FusionError("candidates must have exactly web and image streams")
    web = validate_docs(candidates["web"], source="web")
    image = validate_docs(candidates["image"], source="image")
    ordered = sorted(web, key=lambda doc: (doc["rank"], doc["doc_id"]))
    ordered += sorted(image, key=lambda doc: (doc["rank"], doc["doc_id"]))
    return ordered


def dedupe_candidates(ordered: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """先 source+doc_id，再完全相同的 text 去重；保留第一次出现的文档。"""
    seen_keys: set[tuple[str, str]] = set()
    seen_text: set[str] = set()
    result: list[dict[str, Any]] = []
    for doc in ordered:
        key = (doc["source"], doc["doc_id"])
        if key in seen_keys:
            continue
        if doc["text"] in seen_text:
            continue
        seen_keys.add(key)
        seen_text.add(doc["text"])
        result.append(doc)
    return result


def select_evidence(
    candidates: dict[str, Any],
    allocation: Allocation,
    total_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """按冻结配额从候选池选取有序证据。

    返回 ``(selected, used_chars)``。``used_chars`` 是实际用掉的字符数，
    可以小于配额；``allocation`` 是计划配额，不因候选不足而回填。
    """
    if type(total_chars) is not int or total_chars <= 0:
        raise FusionError("total_chars must be a positive integer")
    if allocation.total > total_chars:
        raise FusionError("allocation exceeds total character budget")
    ordered = dedupe_candidates(ordered_candidates(candidates))
    used = {"web": 0, "image": 0}
    selected_texts: set[str] = set()
    selected: list[dict[str, Any]] = []
    for doc in ordered:
        source = doc["source"]
        remaining = allocation.as_dict()[source] - used[source]
        if remaining <= 0:
            continue
        total_remaining = total_chars - (used["web"] + used["image"])
        if total_remaining <= 0:
            break
        text = doc["text"][: min(remaining, total_remaining)]
        if not text:
            continue
        if text in selected_texts:
            # 截断后与已选文本完全相同，保留先出现的那条，避免验收器判重复。
            continue
        selected.append({**doc, "text": text})
        used[source] += len(text)
        selected_texts.add(text)
    return selected, used


def adaptive_quality_payload(measurement: dict[str, Any] | None, image_sha256: str) -> dict[str, Any]:
    """Normalize an image measurement for the retrieval evidence record."""
    if measurement is None:
        return {"status": "error", "image_sha256": image_sha256, "error_code": "quality_missing"}
    if measurement.get("image_sha256") != image_sha256:
        raise FusionError("Quality measurement uses the wrong image hash")
    status = measurement.get("status", "ok")
    if status == "error":
        return {"status": "error", "image_sha256": image_sha256, "error_code": "quality_source_error"}
    if status != "ok":
        raise FusionError("Invalid quality measurement status")
    payload = {"status": "ok", "image_sha256": image_sha256}
    for field in ("brightness", "sharpness"):
        value = measurement.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise FusionError(f"quality.{field} must be a nonnegative finite number")
        payload[field] = float(value)
    return payload


def quality_trigger(
    quality: dict[str, Any] | None,
    brightness_threshold: float | int | None,
    sharpness_threshold: float | int | None,
) -> bool:
    """按 plan.adaptive.trigger 的严格小于规则判断是否触发。"""
    if not isinstance(quality, dict) or quality.get("status") != "ok":
        return False
    if type(brightness_threshold) not in (int, float) or not math.isfinite(brightness_threshold):
        raise FusionError("adaptive.brightness_threshold must be finite")
    if type(sharpness_threshold) not in (int, float) or not math.isfinite(sharpness_threshold):
        raise FusionError("adaptive.sharpness_threshold must be finite")
    brightness = quality.get("brightness")
    sharpness = quality.get("sharpness")
    for name, value in (("brightness", brightness), ("sharpness", sharpness)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise FusionError(f"quality.{name} must be a nonnegative finite number")
    return bool(brightness < brightness_threshold or sharpness < sharpness_threshold)


def allocation_for_mode(
    mode: str,
    *,
    triggered: bool,
    total_chars: int,
    plan: dict[str, Any],
) -> Allocation:
    if mode == "web":
        allocation = allocation_from_plan(plan, "web_only_allocation")
    elif mode == "image":
        allocation = allocation_from_plan(plan, "image_only_allocation")
        if allocation.web != 0:
            raise FusionError("Image-only evidence requires a zero Web budget")
    elif mode == "fusion_fixed":
        allocation = allocation_from_plan(plan, "fixed_allocation")
    elif mode == "fusion_adaptive":
        allocation = allocation_from_plan(
            plan, "adaptive_allocation" if triggered else "fixed_allocation"
        )
    else:
        raise FusionError(f"unknown evidence_mode: {mode}")
    if allocation.total != total_chars:
        raise FusionError("allocation does not match total evidence budget")
    return allocation
