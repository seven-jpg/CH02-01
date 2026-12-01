"""M4 C（检索与融合）统一入口。

用法示例（实验 1，正式 100 题 × 3 条件）::

    python scripts/retrieve_m4.py \
      --manifest data/processed/m4/single_eval/manifest.json \
      --questions data/processed/m4/single_eval/questions.jsonl \
      --image-root data/processed/m4 \
      --plan experiments/m4/plan.json \
      --conditions experiments/m4/conditions.json \
      --config experiments/m4/retrieval.json \
      --condition text_web_none --condition vision_web_none --condition vision_fusion_none \
      --variant clean \
      --output-dir results/m4/exp1/exp1-run1/C_retrieval \
      --run-id-prefix exp1-run1 \
      --web-index-path D:\\CH02-01\\search_indices\\index_working \
      --image-index-path D:\\CH02-01\\search_indices\\image_index_working \
      --clip-path D:\\CH02-01\\search_indices\\clip_vit_large_patch14_336

只读取问题、图片、清单、计划、条件、质量指标；不读取 answers.jsonl，不调用生成或裁判 API。
候选池写入 ``candidates.jsonl``，各条件有序选中证据写入 ``evidence.jsonl``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contracts.m3 import (
    ContractError,
    config_sha256,
    file_sha256,
    find_secret_keys,
    load_json,
    query_sha256,
)
from src.contracts.m4 import (
    IMAGE_VARIANTS,
    is_sha256,
    read_jsonl,
    reference_fields,
    safe_image_path,
    validate_conditions,
)
from src.experiments.m4 import validate_plan
from src.retrieval.fusion import (
    Allocation,
    FusionError,
    allocation_for_mode,
    quality_trigger,
    select_evidence,
    validate_docs,
)
from src.retrieval.image_retrieval import (
    ImageConfigError,
    ImageDecodeError,
    ImageKGRetriever,
    ImageRetrievalConfig,
    ImageRetrievalError,
)
from src.retrieval.text_retrieval import (
    ConfigError,
    RetrievalConfig,
    RetrievalError,
    WebTextRetriever,
)

EXIT_OK = 0
EXIT_STRUCTURAL = 1
EXIT_TECHNICAL = 2

STATUSES = ("ok", "empty", "error", "blocked")
SOURCE_STATUSES = ("ok", "empty", "error", "blocked", "not_requested")


class StructuralError(RuntimeError):
    """输入/编号/哈希/配置不一致，或输出位置不合法。"""


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def peak_memory_mb() -> float | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        value = getattr(info, "peak_wset", None) or info.rss
        return round(float(value) / 1024**2, 1)
    except Exception:
        return None


def hardware_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"platform": sys.platform, "python": sys.version.split()[0]}
    try:
        import psutil

        memory = psutil.virtual_memory()
        facts["cpu_logical"] = os.cpu_count()
        facts["ram_total_gb"] = round(memory.total / 1024**3, 2)
        facts["ram_available_gb"] = round(memory.available / 1024**3, 2)
    except Exception:
        pass
    return facts


def package_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {}
    try:
        import importlib.metadata as metadata

        for name in (
            "chromadb",
            "cragmm-search-pipeline",
            "transformers",
            "torch",
            "Pillow",
            "numpy",
            "huggingface-hub",
        ):
            try:
                versions[name] = metadata.version(name)
            except Exception:
                versions[name] = None
    except Exception:
        pass
    try:
        import torch

        versions["cuda_available"] = bool(torch.cuda.is_available())
        versions["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return versions


# --------------------------------------------------------------------------
# 输入
# --------------------------------------------------------------------------


def load_plan(path: Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict) or value.get("schema_version") != "m4.v1":
        raise StructuralError("plan.schema_version 必须是 m4.v1")
    return value


def load_condition_config(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    raw = load_json(path)
    conditions = validate_conditions(raw)
    return raw, conditions


def load_manifest(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    try:
        raw_bytes = path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise StructuralError("manifest 不能带 UTF-8 BOM")
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except StructuralError:
        raise
    except Exception as exc:
        raise StructuralError(f"manifest 无法解析: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "m4.v1":
        raise StructuralError("manifest.schema_version 必须是 m4.v1")
    if reference_fields(manifest):
        raise StructuralError("manifest 含参考答案字段")
    if find_secret_keys(manifest):
        raise StructuralError("manifest 含凭证字段")
    if manifest.get("classification") not in ("official", "synthetic"):
        raise StructuralError("manifest.classification 非法")
    revision = manifest.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision):
        raise StructuralError("manifest.revision 必须是不可变 commit SHA")
    samples_raw = manifest.get("samples")
    if not isinstance(samples_raw, list) or not samples_raw:
        raise StructuralError("manifest.samples 必须是非空列表")
    samples: dict[str, dict[str, Any]] = {}
    sessions: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples_raw, 1):
        if not isinstance(sample, dict):
            raise StructuralError(f"manifest 第 {index} 个样本不是对象")
        for field in ("interaction_id", "session_id", "split", "domain", "query_category", "image_group_id"):
            value = sample.get(field)
            if not isinstance(value, str) or not value.strip():
                raise StructuralError(f"manifest 第 {index} 个样本缺少 {field}")
        if sample["split"] not in ("dev", "eval"):
            raise StructuralError("manifest.split 只能是 dev/eval")
        if type(sample.get("turn_index")) is not int or sample["turn_index"] < 0:
            raise StructuralError("manifest.turn_index 必须是非负整数")
        if sample["interaction_id"] in samples:
            raise StructuralError(f"manifest interaction_id 重复: {sample['interaction_id']}")
        images = sample.get("images")
        if not isinstance(images, dict) or "clean" not in images:
            raise StructuralError("manifest 每个样本必须有 clean 图片")
        for variant, image in images.items():
            if variant not in IMAGE_VARIANTS or not isinstance(image, dict):
                raise StructuralError(f"manifest 图片版本非法: {variant!r}")
            if not isinstance(image.get("image_path"), str) or not image["image_path"].strip():
                raise StructuralError("manifest.image_path 必须是非空字符串")
            if not is_sha256(image.get("image_sha256")):
                raise StructuralError("manifest.image_sha256 必须是 64 位小写 SHA256")
        samples[sample["interaction_id"]] = sample
        sessions[sample["session_id"]].append(sample["turn_index"])
    for session_id, turns in sessions.items():
        if sorted(turns) != list(range(len(turns))):
            raise StructuralError(f"会话 {session_id} 的 turn_index 不是从 0 开始的完整序列")
    return manifest, samples, file_sha256(path)


def load_questions(
    path: Path,
    manifest_sha: str,
    samples: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise StructuralError("questions.jsonl 为空")
    questions: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, 1):
        if row.get("schema_version") != "m4.v1":
            raise StructuralError(f"questions 第 {index} 行 schema_version 非法")
        if row.get("manifest_sha256") != manifest_sha:
            raise StructuralError(
                f"questions 第 {index} 行 manifest_sha256 与 manifest 原始字节哈希不一致"
            )
        if reference_fields(row):
            raise StructuralError("questions 含参考答案字段")
        ident = row.get("interaction_id")
        if not isinstance(ident, str) or ident not in samples:
            raise StructuralError(f"questions 第 {index} 行 interaction_id 不在 manifest 中")
        sample = samples[ident]
        for field in ("session_id", "turn_index", "split"):
            if row.get(field) != sample[field] or type(row.get(field)) is not type(sample[field]):
                raise StructuralError(f"questions 第 {index} 行 {field} 与 manifest 不一致")
        for field in ("domain", "query_category"):
            if row.get(field) != sample[field]:
                raise StructuralError(f"questions 第 {index} 行 {field} 与 manifest 不一致")
        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            raise StructuralError(f"questions 第 {index} 行 query 为空")
        if ident in questions:
            raise StructuralError(f"questions interaction_id 重复: {ident}")
        questions[ident] = row
    if questions.keys() != samples.keys():
        missing = sorted(set(samples) - set(questions))[:5]
        extra = sorted(set(questions) - set(samples))[:5]
        raise StructuralError(f"questions 必须覆盖完整 manifest；缺失 {missing}，多出 {extra}")
    return questions


def load_quality(
    path: Path,
    manifest_sha: str,
    samples: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    rows = read_jsonl(path)
    quality: dict[tuple[str, str], dict[str, Any]] = {}
    for index, row in enumerate(rows, 1):
        if row.get("schema_version") not in (None, "m4.v1"):
            raise StructuralError(f"quality 第 {index} 行 schema_version 非法")
        ident = row.get("interaction_id")
        variant = row.get("image_variant")
        if ident not in samples:
            raise StructuralError(f"quality 第 {index} 行 interaction_id 不在 manifest 中")
        if variant not in IMAGE_VARIANTS:
            raise StructuralError(f"quality 第 {index} 行 image_variant 非法")
        sample = samples[ident]
        if variant not in sample["images"]:
            raise StructuralError(f"quality 第 {index} 行版本不在 manifest 中")
        if row.get("image_sha256") != sample["images"][variant]["image_sha256"]:
            raise StructuralError(f"quality 第 {index} 行 image_sha256 与 manifest 不一致")
        if row.get("manifest_sha256") not in (None, manifest_sha):
            raise StructuralError(f"quality 第 {index} 行 manifest_sha256 与 manifest 不一致")
        status = row.get("status", "ok")
        if status not in ("ok", "error"):
            raise StructuralError(f"quality 第 {index} 行 status 非法")
        if status == "ok":
            for field in ("brightness", "sharpness"):
                value = row.get(field)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise StructuralError(f"quality 第 {index} 行 {field} 非法")
        key = (ident, variant)
        if key in quality:
            raise StructuralError(f"quality 行重复: {ident}/{variant}")
        quality[key] = row
    return quality, file_sha256(path)


# --------------------------------------------------------------------------
# 计划/配置
# --------------------------------------------------------------------------


def web_config(config: dict[str, Any], plan: dict[str, Any]) -> RetrievalConfig:
    section = config.get("web")
    if not isinstance(section, dict):
        raise StructuralError("retrieval.json 缺少 web 配置")
    parsed = RetrievalConfig.from_dict(section)
    expected = plan["retrieval"].get("web_top_k")
    if parsed.top_k != expected:
        raise StructuralError(f"web.top_k={parsed.top_k} 与 plan.web_top_k={expected} 不一致")
    return parsed


def image_config(config: dict[str, Any], plan: dict[str, Any]) -> ImageRetrievalConfig:
    section = config.get("image")
    if not isinstance(section, dict):
        raise StructuralError("retrieval.json 缺少 image 配置")
    parsed = ImageRetrievalConfig.from_dict(section)
    expected = plan["retrieval"].get("image_top_k")
    if parsed.top_k != expected:
        raise StructuralError(f"image.top_k={parsed.top_k} 与 plan.image_top_k={expected} 不一致")
    return parsed


def load_retrieval_config(path: Path) -> tuple[dict[str, Any], str]:
    raw = load_json(path)
    if not isinstance(raw, dict) or raw.get("schema_version") != "m4.v1":
        raise StructuralError("retrieval.json schema_version 必须是 m4.v1")
    if find_secret_keys(raw):
        raise StructuralError("retrieval.json 不能含凭证")
    return raw, config_sha256(raw)


def resolve_selection(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    samples: dict[str, dict[str, Any]],
    conditions: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str], list[str], list[tuple[str, str, str]]]:
    if not args.condition:
        raise StructuralError("至少指定一个 --condition")
    condition_order = [item["condition_id"] for item in args.conditions_doc["conditions"]]
    selected_conditions = [condition for condition in condition_order if condition in args.condition]
    unknown = sorted(set(args.condition) - set(conditions))
    if unknown:
        raise StructuralError(f"未知 condition: {unknown}")
    if len(selected_conditions) != len(set(args.condition)):
        missing = sorted(set(args.condition) - set(selected_conditions))
        raise StructuralError(f"condition 未在条件表中出现: {missing}")

    if args.ids and args.limit:
        raise StructuralError("--ids 与 --limit 不能同时使用")
    all_ids = [sample["interaction_id"] for sample in manifest["samples"]]
    if args.ids:
        wanted = set(args.ids)
        unknown_ids = sorted(wanted - set(all_ids))
        if unknown_ids:
            raise StructuralError(f"--ids 含 manifest 之外的题号: {unknown_ids[:5]}")
        selected_ids = [ident for ident in all_ids if ident in wanted]
    elif args.limit is not None:
        if args.limit < 1:
            raise StructuralError("--limit 必须是正整数")
        selected_ids = all_ids[: args.limit]
    else:
        selected_ids = list(all_ids)

    available = set()
    for ident in selected_ids:
        available.update(samples[ident]["images"])
    if args.variant:
        unknown_variants = sorted(set(args.variant) - set(IMAGE_VARIANTS))
        if unknown_variants:
            raise StructuralError(f"未知 variant: {unknown_variants}")
        missing = sorted(set(args.variant) - available)
        if missing:
            raise StructuralError(f"所选样本缺少图片版本: {missing}")
        selected_variants = [variant for variant in IMAGE_VARIANTS if variant in args.variant]
    else:
        selected_variants = [variant for variant in IMAGE_VARIANTS if variant in available]

    expected: list[tuple[str, str, str]] = []
    for condition_id in selected_conditions:
        for ident in selected_ids:
            for variant in selected_variants:
                if variant not in samples[ident]["images"]:
                    raise StructuralError(f"{ident} 缺少图片版本 {variant}")
                expected.append((condition_id, ident, variant))
    return selected_conditions, selected_ids, selected_variants, expected


# --------------------------------------------------------------------------
# 候选池
# --------------------------------------------------------------------------


def _doc_from_hit(hit: Any) -> dict[str, Any]:
    return {
        "source": "web",
        "doc_id": hit.doc_id,
        "text": hit.text,
        "rank": hit.rank,
        "score": None if hit.score is None else round(float(hit.score), 6),
    }


def _state(status: str, docs: list[dict[str, Any]], *, error_code: str | None = None,
           latency_ms: float | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "docs": docs,
        "error_code": error_code,
        "latency_ms": None if latency_ms is None else round(float(latency_ms), 3),
    }


def query_web(retriever: WebTextRetriever, query: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        hits = retriever.search(query)
        docs = [_doc_from_hit(hit) for hit in hits]
        status = "ok" if docs else "empty"
        return _state(status, docs, latency_ms=(time.perf_counter() - started) * 1000)
    except RetrievalError as exc:
        return _state("error", [], error_code="web_retrieval_error",
                      latency_ms=(time.perf_counter() - started) * 1000)


def resolve_image_file(image_root: Path, image: dict[str, Any]) -> tuple[Path | None, str | None]:
    try:
        path = safe_image_path(image_root, image["image_path"])
    except ContractError:
        return None, "image_file_missing"
    try:
        actual = file_sha256(path)
    except Exception:
        return None, "image_file_unreadable"
    if actual != image["image_sha256"]:
        return None, "image_hash_mismatch"
    return path, None


def query_image(retriever: ImageKGRetriever, path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        hits = retriever.search(path)
        docs = [hit.to_doc() for hit in hits]
        status = "ok" if docs else "empty"
        return _state(status, docs, latency_ms=(time.perf_counter() - started) * 1000)
    except ImageDecodeError:
        return _state("blocked", [], error_code="image_decode_error",
                      latency_ms=(time.perf_counter() - started) * 1000)
    except ImageRetrievalError:
        return _state("error", [], error_code="image_retrieval_error",
                      latency_ms=(time.perf_counter() - started) * 1000)


def candidate_usable(row: dict[str, Any], *, need_image_query: bool) -> bool:
    web = row.get("web", {})
    image = row.get("image", {})
    if web.get("status") not in ("ok", "empty"):
        return False
    if row.get("image_file_status") not in ("ok", "not_requested"):
        return False
    if need_image_query and image.get("status") not in ("ok", "empty"):
        return False
    if not need_image_query and image.get("status") not in ("not_requested", "ok", "empty"):
        return False
    return True


def load_candidate_cache(
    path: Path,
    manifest_sha: str,
    samples: dict[str, dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        if row.get("schema_version") != "m4.v1":
            raise StructuralError("candidates.jsonl schema_version 非法")
        if row.get("manifest_sha256") != manifest_sha:
            raise StructuralError("candidates.jsonl manifest_sha256 不一致")
        ident = row.get("interaction_id")
        variant = row.get("image_variant")
        if ident not in samples or variant not in IMAGE_VARIANTS:
            raise StructuralError("candidates.jsonl 含未知题号/版本")
        sample = samples[ident]
        if variant not in sample["images"]:
            raise StructuralError("candidates.jsonl 版本不在 manifest 中")
        for field in ("session_id", "turn_index", "split"):
            if row.get(field) != sample[field] or type(row.get(field)) is not type(sample[field]):
                raise StructuralError(f"candidates.jsonl {field} 与 manifest 不一致")
        if row.get("query") != questions[ident]["query"]:
            raise StructuralError("candidates.jsonl query 与 questions 不一致")
        if row.get("query_sha256") != query_sha256(questions[ident]["query"]):
            raise StructuralError("candidates.jsonl query_sha256 不一致")
        if row.get("image_sha256") != sample["images"][variant]["image_sha256"]:
            raise StructuralError("candidates.jsonl image_sha256 与 manifest 不一致")
        for source in ("web", "image"):
            state = row.get(source)
            if not isinstance(state, dict) or state.get("status") not in SOURCE_STATUSES:
                raise StructuralError(f"candidates.jsonl {source} 状态非法")
            try:
                validate_docs(state.get("docs", []), source=source)
            except FusionError as exc:
                raise StructuralError(f"candidates.jsonl {source} 文档非法: {exc}") from exc
        key = (ident, variant)
        if key in cache:
            raise StructuralError(f"candidates.jsonl 行重复: {ident}/{variant}")
        cache[key] = row
    return cache


def build_candidate_row(
    *,
    sample: dict[str, Any],
    question: dict[str, Any],
    variant: str,
    manifest_sha: str,
    web_state: dict[str, Any],
    image_state: dict[str, Any],
    image_file_status: str,
    image_file_error: str | None,
    cache: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": "m4.v1",
        "manifest_sha256": manifest_sha,
        "interaction_id": sample["interaction_id"],
        "session_id": sample["session_id"],
        "turn_index": sample["turn_index"],
        "split": sample["split"],
        "query": question["query"],
        "query_sha256": query_sha256(question["query"]),
        "image_variant": variant,
        "image_sha256": sample["images"][variant]["image_sha256"],
        "image_file_status": image_file_status,
        "image_file_error": image_file_error,
        "web": web_state,
        "image": image_state,
        "cache": cache,
    }


# --------------------------------------------------------------------------
# 证据行
# --------------------------------------------------------------------------


def combine_status(
    *,
    mode: str,
    requires_image: bool,
    image_file_status: str,
    web_state: dict[str, Any],
    image_state: dict[str, Any],
) -> tuple[str, dict[str, str], bool, str | None]:
    """返回 (overall_status, source_status, degraded, error_code)。"""
    web_status = web_state.get("status", "error")
    image_status = image_state.get("status", "not_requested")
    source_status = {"web": web_status, "image": image_status}
    if requires_image and image_file_status != "ok":
        source_status["image"] = "blocked"
        return "blocked", source_status, False, "image_file_missing"
    if mode != "web" and image_status == "blocked":
        return "blocked", source_status, False, image_state.get("error_code") or "image_blocked"

    requested = ["web"] if mode == "web" else ["web", "image"]
    if all(source_status[source] == "error" for source in requested):
        return "error", source_status, False, "all_sources_failed"
    has_docs = any(web_state.get("docs", []) if source == "web" else image_state.get("docs", [])
                   for source in requested)
    if has_docs:
        degraded = any(source_status[source] not in ("ok", "empty") for source in requested)
        return "ok", source_status, degraded, None
    if all(source_status[source] in ("ok", "empty") for source in requested):
        return "empty", source_status, False, None
    return "error", source_status, False, "all_sources_failed"


def quality_for_adaptive(
    *,
    sample: dict[str, Any],
    variant: str,
    quality: dict[tuple[str, str], dict[str, Any]] | None,
    plan: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    image_sha = sample["images"][variant]["image_sha256"]
    if quality is None:
        return {"status": "error", "image_sha256": image_sha, "error_code": "quality_missing"}, False
    row = quality.get((sample["interaction_id"], variant))
    if row is None:
        return {"status": "error", "image_sha256": image_sha, "error_code": "quality_missing"}, False
    if row.get("status", "ok") != "ok":
        return {
            "status": "error",
            "image_sha256": image_sha,
            "error_code": "quality_source_error",
        }, False
    adaptive = plan.get("adaptive", {})
    brightness_threshold = adaptive.get("brightness_threshold")
    sharpness_threshold = adaptive.get("sharpness_threshold")
    payload = {
        "status": "ok",
        "image_sha256": image_sha,
        "brightness": float(row["brightness"]),
        "sharpness": float(row["sharpness"]),
    }
    try:
        triggered = quality_trigger(payload, brightness_threshold, sharpness_threshold)
    except FusionError:
        return {
            "status": "error",
            "image_sha256": image_sha,
            "error_code": "quality_threshold_invalid",
        }, False
    return payload, triggered


def build_evidence_row(
    *,
    key: tuple[str, str, str],
    sample: dict[str, Any],
    question: dict[str, Any],
    condition: dict[str, Any],
    candidate: dict[str, Any],
    run_id: str,
    manifest_sha: str,
    plan_sha: str,
    retrieval_config_sha: str,
    plan: dict[str, Any],
    quality: dict[tuple[str, str], dict[str, Any]] | None,
) -> dict[str, Any]:
    condition_id, _, variant = key
    mode = condition["evidence_mode"]
    requires_image = bool(condition["uses_image"])
    web_state = candidate["web"]
    image_state = candidate["image"]
    image_file_status = candidate.get("image_file_status", "not_requested")

    overall, source_status, degraded, error_code = combine_status(
        mode=mode,
        requires_image=requires_image,
        image_file_status=image_file_status,
        web_state=web_state,
        image_state=image_state,
    )
    if mode == "web" and overall != "blocked":
        # Web 条件不使用 Image-KG 证据；即使候选池为同一 key 预先查过图像，
        # 这一行的 image 来源也应如实记为 not_requested。
        source_status = dict(source_status)
        source_status["image"] = "not_requested"

    candidates = {
        "web": list(web_state.get("docs", [])),
        "image": list(image_state.get("docs", [])) if mode != "web" else [],
    }

    allocation: Allocation | None = None
    adaptive_triggered = False
    quality_payload: dict[str, Any] | None = None
    if mode == "fusion_adaptive":
        quality_payload, adaptive_triggered = quality_for_adaptive(
            sample=sample, variant=variant, quality=quality, plan=plan
        )
        allocation = allocation_for_mode(
            mode, triggered=adaptive_triggered,
            total_chars=plan["retrieval"]["total_evidence_chars"], plan=plan,
        )
    else:
        allocation = allocation_for_mode(
            mode, triggered=False,
            total_chars=plan["retrieval"]["total_evidence_chars"], plan=plan,
        )

    selected: list[dict[str, Any]] = []
    if overall == "ok":
        try:
            selected, _ = select_evidence(
                candidates, allocation, plan["retrieval"]["total_evidence_chars"]
            )
        except FusionError:
            overall = "error"
            source_status = dict(source_status)
            selected = []
            error_code = "fusion_error"
        if overall == "ok" and not selected:
            overall = "empty"

    row: dict[str, Any] = {
        "schema_version": "m4.v1",
        "manifest_sha256": manifest_sha,
        "interaction_id": sample["interaction_id"],
        "session_id": sample["session_id"],
        "turn_index": sample["turn_index"],
        "split": sample["split"],
        "condition_id": condition_id,
        "image_variant": variant,
        "run_id": run_id,
        "query": question["query"],
        "status": overall,
        "query_image_sha256": None if mode == "web" else sample["images"][variant]["image_sha256"],
        "candidates": candidates,
        "selected": selected,
        "retrieval_config_sha256": retrieval_config_sha,
        "error_code": error_code,
        "source_status": source_status,
        "degraded": bool(degraded),
        "plan_sha256": plan_sha,
    }
    if mode == "fusion_adaptive":
        row["quality"] = quality_payload
        row["adaptive_triggered"] = bool(adaptive_triggered)
        row["allocation_used"] = allocation.as_dict()
    return row


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--questions", type=Path, required=True)
    result.add_argument("--image-root", type=Path, required=True)
    result.add_argument("--plan", type=Path, default=Path("experiments/m4/plan.json"))
    result.add_argument("--conditions", type=Path, default=Path("experiments/m4/conditions.json"))
    result.add_argument("--config", type=Path, default=Path("experiments/m4/retrieval.json"))
    result.add_argument("--condition", action="append", default=[], help="可重复；本实验涉及的条件")
    result.add_argument("--variant", action="append", default=[], help="可重复；本实验涉及的图片版本")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--run-id-prefix", default=None)
    result.add_argument("--web-index-path", type=Path)
    result.add_argument("--image-index-path", type=Path)
    result.add_argument("--clip-path", type=Path)
    result.add_argument("--quality", type=Path, help="实验6的逐题逐版本质量表")
    result.add_argument("--candidate-cache", type=Path,
                        help="复用同 manifest/questions 的候选池（实验3的 exp2、实验6的 exp4）")
    result.add_argument("--device", choices=("auto", "cpu", "cuda"))
    result.add_argument("--ids", nargs="+", help="只跑这些题号（小样本自查；正式运行不要用）")
    result.add_argument("--limit", type=int, help="按 manifest 顺序只跑前 N 题（小样本自查）")
    result.add_argument("--dry-run", action="store_true", help="只校验输入并打印预期行数，不加载模型")
    result.add_argument("--no-resume", action="store_true", help="忽略已有候选池，从头查询")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    started_at = utc_now()
    started_clock = time.perf_counter()
    try:
        plan = load_plan(args.plan)
        args.conditions_doc, conditions = load_condition_config(args.conditions)
        validate_plan(plan, args.conditions_doc)
        manifest, samples, manifest_sha = load_manifest(args.manifest)
        questions = load_questions(args.questions, manifest_sha, samples)
        config, retrieval_config_sha = load_retrieval_config(args.config)
        web_parsed = web_config(config, plan)
        image_parsed = image_config(config, plan)

        condition_order, selected_ids, selected_variants, expected = resolve_selection(
            args, manifest, samples, conditions
        )
        selected_conditions = [conditions[item] for item in condition_order]
        modes = {cond["condition_id"]: cond["evidence_mode"] for cond in selected_conditions}
        uses_image = any(cond["uses_image"] for cond in selected_conditions)
        needs_image_query = any(cond["evidence_mode"] != "web" for cond in selected_conditions)
        adaptive = any(cond["evidence_mode"] == "fusion_adaptive" for cond in selected_conditions)
        if adaptive:
            thresholds = [
                plan.get("adaptive", {}).get("brightness_threshold"),
                plan.get("adaptive", {}).get("sharpness_threshold"),
            ]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in thresholds):
                raise StructuralError("实验6需要先在 plan.adaptive 冻结亮度/清晰度阈值")
            if not args.quality:
                raise StructuralError("含 fusion_adaptive 条件时必须提供 --quality")
        quality = None
        quality_sha = None
        if adaptive:
            quality, quality_sha = load_quality(args.quality, manifest_sha, samples)

        # 预期候选键：每个 (题号, 版本) 只查一次。
        candidate_keys: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        conditions_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for condition in selected_conditions:
            for ident in selected_ids:
                for variant in selected_variants:
                    key = (ident, variant)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        candidate_keys.append(key)
                    conditions_by_key[key].append(condition)
        if args.dry_run:
            summary = {
                "schema_version": "m4.v1",
                "dry_run": True,
                "manifest_sha256": manifest_sha,
                "retrieval_config_sha256": retrieval_config_sha,
                "conditions": condition_order,
                "variants": selected_variants,
                "questions": len(selected_ids),
                "candidate_rows": len(candidate_keys),
                "evidence_rows": len(expected),
                "image_queries_needed": sum(
                    1 for key in candidate_keys
                    if any(cond["evidence_mode"] != "web" for cond in conditions_by_key[key])
                ),
                "needs_image_file": sum(
                    1 for key in candidate_keys
                    if any(cond["uses_image"] for cond in conditions_by_key[key])
                ),
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
            return EXIT_OK

        if not args.web_index_path or not args.web_index_path.is_dir():
            raise StructuralError("--web-index-path 必须是已存在的 Web 索引目录")
        if needs_image_query and (not args.image_index_path or not args.image_index_path.is_dir()):
            raise StructuralError("融合条件需要 --image-index-path")
        if uses_image and not args.clip_path:
            # vision_web_none 只校验图片文件；融合必须有 CLIP。
            if needs_image_query:
                raise StructuralError("融合条件需要 --clip-path")
        if args.clip_path is not None and not args.clip_path.is_dir():
            raise StructuralError("--clip-path 必须是已存在的 CLIP 目录")

        output_dir = args.output_dir
        evidence_path = output_dir / "evidence.jsonl"
        candidates_path = output_dir / "candidates.jsonl"
        failures_path = output_dir / "failures.jsonl"
        meta_path = output_dir / "run_meta_retrieval.json"
        snapshot_path = output_dir / "retrieval_config.json"
        if evidence_path.exists() and args.no_resume:
            raise StructuralError("输出目录已有 evidence.jsonl；请换新目录，或去掉 --no-resume 续跑")
        output_dir.mkdir(parents=True, exist_ok=True)

        run_prefix = args.run_id_prefix or f"m4-{args.manifest.parent.name}"
        run_prefix = re.sub(r"[^A-Za-z0-9._-]+", "-", run_prefix).strip("-") or "m4"
        run_ids = {condition_id: f"{run_prefix}-{condition_id}" for condition_id in condition_order}

        # 载入或初始化候选池
        candidate_source: Path | None = None
        candidate_source_sha: str | None = None
        cache: dict[tuple[str, str], dict[str, Any]] = {}
        if args.candidate_cache is not None:
            if not args.candidate_cache.is_file():
                raise StructuralError(f"--candidate-cache 不存在: {args.candidate_cache}")
            cache = load_candidate_cache(args.candidate_cache, manifest_sha, samples, questions)
            candidate_source = args.candidate_cache
            candidate_source_sha = file_sha256(args.candidate_cache)
        elif candidates_path.exists() and not args.no_resume:
            cache = load_candidate_cache(candidates_path, manifest_sha, samples, questions)

        missing: list[tuple[tuple[str, str], bool]] = []
        for key in candidate_keys:
            needs_query = any(
                cond["evidence_mode"] != "web" for cond in conditions_by_key[key]
            )
            cached = cache.get(key)
            if cached is None or not candidate_usable(cached, need_image_query=needs_query):
                missing.append((key, needs_query))
        web_retriever: WebTextRetriever | None = None
        image_retriever: ImageKGRetriever | None = None
        if missing:
            web_retriever = WebTextRetriever(
                web_parsed, args.web_index_path, device=args.device
            )
            web_retriever.load()
            if any(needs_query for _, needs_query in missing):
                image_retriever = ImageKGRetriever(
                    image_parsed,
                    args.image_index_path,
                    model_path=args.clip_path,
                    device=args.device,
                )
                image_retriever.load()

        cache_stats = {"web_hit": 0, "web_miss": 0, "image_hit": 0, "image_miss": 0,
                       "image_skipped": 0}
        # 同一原始问题在跨图片版本/条件时只查一次 Web；同一张图只查一次 Image-KG。
        web_cache: dict[str, dict[str, Any]] = {}
        image_state_cache: dict[str, dict[str, Any]] = {}
        image_file_cache: dict[str, tuple[str, str | None]] = {}
        for row in cache.values():
            query = row.get("query")
            web = row.get("web")
            if isinstance(query, str) and isinstance(web, dict) and web.get("status") in ("ok", "empty"):
                web_cache.setdefault(query, web)
            sha = row.get("image_sha256")
            if not isinstance(sha, str):
                continue
            state = row.get("image")
            if isinstance(state, dict) and state.get("status") in ("ok", "empty", "error", "blocked"):
                image_state_cache.setdefault(sha, state)
            file_status = row.get("image_file_status")
            if file_status in ("ok", "blocked"):
                image_file_cache.setdefault(sha, (file_status, row.get("image_file_error")))
        candidate_rows: list[dict[str, Any]] = []
        try:
            for number, key in enumerate(candidate_keys, 1):
                ident, variant = key
                sample = samples[ident]
                question = questions[ident]
                conditions_here = conditions_by_key[key]
                needs_query = any(cond["evidence_mode"] != "web" for cond in conditions_here)
                image_sha = sample["images"][variant]["image_sha256"]
                cached = cache.get(key)
                if cached is not None and candidate_usable(cached, need_image_query=needs_query):
                    row = dict(cached)
                    row["cache"] = {
                        "web": "hit",
                        "image": "hit" if needs_query else "not_requested",
                    }
                    candidate_rows.append(row)
                    cache_stats["web_hit"] += 1
                    web_cache.setdefault(question["query"], cached["web"])
                    if needs_query:
                        cache_stats["image_hit"] += 1
                        image_state_cache.setdefault(image_sha, cached["image"])
                    else:
                        cache_stats["image_skipped"] += 1
                    continue

                query = question["query"]
                web_cache_hit = query in web_cache
                if web_cache_hit:
                    web_state = web_cache[query]
                    cache_stats["web_hit"] += 1
                else:
                    assert web_retriever is not None
                    web_state = query_web(web_retriever, query)
                    web_cache[query] = web_state
                    cache_stats["web_miss"] += 1
                image_file_status = "not_requested"
                image_file_error = None
                image_state = _state("not_requested", [])
                image_cache_hit = False
                if any(cond["uses_image"] for cond in conditions_here):
                    cached_file = image_file_cache.get(image_sha)
                    if cached_file is None:
                        image_path, image_error = resolve_image_file(
                            args.image_root, sample["images"][variant]
                        )
                        if image_error is not None:
                            cached_file = ("blocked", image_error)
                        else:
                            cached_file = ("ok", None)
                        image_file_cache[image_sha] = cached_file
                    image_file_status, image_file_error = cached_file
                if needs_query:
                    if image_file_status != "ok":
                        image_state = _state("blocked", [], error_code=image_file_error or "image_file_missing")
                        cache_stats["image_miss"] += 1
                    elif image_sha in image_state_cache:
                        image_state = image_state_cache[image_sha]
                        image_cache_hit = True
                        cache_stats["image_hit"] += 1
                    else:
                        assert image_retriever is not None
                        image_path, _ = resolve_image_file(args.image_root, sample["images"][variant])
                        assert image_path is not None
                        image_state = query_image(image_retriever, image_path)
                        image_state_cache[image_sha] = image_state
                        cache_stats["image_miss"] += 1
                else:
                    cache_stats["image_skipped"] += 1

                row = build_candidate_row(
                    sample=sample,
                    question=question,
                    variant=variant,
                    manifest_sha=manifest_sha,
                    web_state=web_state,
                    image_state=image_state,
                    image_file_status=image_file_status,
                    image_file_error=image_file_error,
                    cache={"web": ("hit" if web_cache_hit else "miss"),
                           "image": ("hit" if image_cache_hit
                                     else ("miss" if needs_query else "not_requested"))},
                )
                candidate_rows.append(row)
                print(
                    f"[candidate {number}/{len(candidate_keys)}] {ident[:8]} {variant} "
                    f"web={web_state['status']} image={image_state['status']}",
                    flush=True,
                )
        finally:
            if web_retriever is not None:
                web_retriever.close()
            if image_retriever is not None:
                image_retriever.close()

        write_jsonl_atomic(candidates_path, candidate_rows)

        # 构建各条件证据行
        by_key = {(row["interaction_id"], row["image_variant"]): row for row in candidate_rows}
        status_counts: Counter[str] = Counter()
        condition_counts: Counter[str] = Counter()
        variant_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        evidence_rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        reuse_rows: list[dict[str, Any]] = []
        for key in expected:
            condition_id, ident, variant = key
            condition = conditions[condition_id]
            candidate = by_key[(ident, variant)]
            row = build_evidence_row(
                key=key,
                sample=samples[ident],
                question=questions[ident],
                condition=condition,
                candidate=candidate,
                run_id=run_ids[condition_id],
                manifest_sha=manifest_sha,
                plan_sha=file_sha256(args.plan),
                retrieval_config_sha=retrieval_config_sha,
                plan=plan,
                quality=quality,
            )
            evidence_rows.append(row)
            status_counts[row["status"]] += 1
            condition_counts[condition_id] += 1
            variant_counts[variant] += 1
            source_counts[f"web:{row['source_status']['web']}"] += 1
            source_counts[f"image:{row['source_status']['image']}"] += 1
            if candidate_source is not None:
                reuse_rows.append({
                    "condition_id": condition_id,
                    "interaction_id": ident,
                    "image_variant": variant,
                    "candidate_source": str(candidate_source),
                    "candidate_source_sha256": candidate_source_sha,
                    "source_manifest_sha256": candidate["manifest_sha256"],
                    "query_sha256": candidate["query_sha256"],
                    "image_sha256": candidate["image_sha256"],
                    "selected_sha256": config_sha256(row["selected"]),
                })
            if row["status"] != "ok":
                failures.append({
                    "condition_id": condition_id,
                    "interaction_id": ident,
                    "image_variant": variant,
                    "status": row["status"],
                    "error_code": row["error_code"],
                    "source_status": row["source_status"],
                    "degraded": row["degraded"],
                })

        write_jsonl_atomic(evidence_path, evidence_rows)
        write_jsonl_atomic(failures_path, failures)
        reuse_path = output_dir / "reuse_map.json"
        write_json_atomic(
            reuse_path,
            {
                "schema_version": "m4.v1",
                "candidate_source": None if candidate_source is None else str(candidate_source),
                "candidate_source_sha256": candidate_source_sha,
                "rows": reuse_rows,
            },
        )
        write_json_atomic(
            snapshot_path,
            {
                "schema_version": "m4.v1",
                "plan_sha256": file_sha256(args.plan),
                "retrieval_config_sha256": retrieval_config_sha,
                "config": config,
                "effective": {
                    "web_index_path": str(args.web_index_path),
                    "image_index_path": str(args.image_index_path) if args.image_index_path else None,
                    "clip_path": str(args.clip_path) if args.clip_path else None,
                    "device": args.device,
                    "conditions": condition_order,
                    "variants": selected_variants,
                },
            },
        )
        technical = sum(value for status, value in status_counts.items() if status in ("error", "blocked"))
        meta = {
            "schema_version": "m4.v1",
            "stage": "retrieval",
            "run_ids": run_ids,
            "started_at": started_at,
            "finished_at": utc_now(),
            "duration_s": round(time.perf_counter() - started_clock, 3),
            "manifest": str(args.manifest),
            "manifest_sha256": manifest_sha,
            "questions": str(args.questions),
            "plan": str(args.plan),
            "plan_sha256": file_sha256(args.plan),
            "conditions": str(args.conditions),
            "conditions_sha256": config_sha256(args.conditions_doc),
            "retrieval_config": str(args.config),
            "retrieval_config_sha256": retrieval_config_sha,
            "conditions_selected": condition_order,
            "variants_selected": selected_variants,
            "questions_selected": len(selected_ids),
            "rows_expected": len(expected),
            "rows_written": len(evidence_rows),
            "candidate_rows": len(candidate_rows),
            "status_counts": dict(status_counts),
            "condition_counts": dict(condition_counts),
            "variant_counts": dict(variant_counts),
            "source_status_counts": dict(source_counts),
            "technical_failures": technical,
            "degraded_rows": sum(1 for row in evidence_rows if row["degraded"]),
            "quality": None if args.quality is None else {
                "path": str(args.quality),
                "sha256": quality_sha,
                "rows": len(quality or {}),
            },
            "cache": {**cache_stats, "resumed_candidate_rows": len(cache),
                      "candidate_source": None if candidate_source is None else str(candidate_source),
                      "candidate_source_sha256": candidate_source_sha},
            "web": {
                "index_path": str(args.web_index_path),
                "index_repo": web_parsed.index_repo,
                "index_revision": web_parsed.index_revision,
                "collection_name": web_parsed.collection_name,
                "encoder_id": web_parsed.encoder_id,
                "encoder_revision": web_parsed.encoder_revision,
                "top_k": web_parsed.top_k,
                "score_kind": web_parsed.score_kind,
            },
            "image": {
                "index_path": str(args.image_index_path) if args.image_index_path else None,
                "index_repo": image_parsed.index_repo,
                "index_revision": image_parsed.index_revision,
                "collection_name": image_parsed.collection_name,
                "model_id": image_parsed.model_id,
                "model_revision": image_parsed.model_revision,
                "clip_path": str(args.clip_path) if args.clip_path else None,
                "top_k": image_parsed.top_k,
                "score_kind": image_parsed.score_kind,
                "text_template": image_parsed.text_template,
            },
            "environment": {**hardware_facts(), **package_versions(),
                            "peak_working_set_mb": peak_memory_mb()},
            "outputs": {
                "candidates": str(candidates_path),
                "evidence": str(evidence_path),
                "failures": str(failures_path),
                "reuse_map": str(reuse_path),
            },
        }
        write_json_atomic(meta_path, meta)
        print(json.dumps({
            "run_ids": run_ids,
            "rows": len(evidence_rows),
            "status_counts": dict(status_counts),
            "technical_failures": technical,
            "output": str(output_dir),
        }, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
        return EXIT_TECHNICAL if technical else EXIT_OK
    except (StructuralError, ContractError, ConfigError, ImageConfigError) as exc:
        print(f"[structural] {exc}", file=sys.stderr, flush=True)
        return EXIT_STRUCTURAL
    except (RetrievalError, ImageRetrievalError) as exc:
        print(f"[technical] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return EXIT_TECHNICAL
    except KeyboardInterrupt:
        print("[interrupted]", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
