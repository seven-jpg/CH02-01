#!/usr/bin/env python3
"""Check M4 complete handoff packages offline. Exit 0 valid supplied stages,
1 invalid, 2 technical failures. Read missing_stages and formal_ready: data-only
success does NOT mean experiments are complete. Synthetic fixtures are not results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contracts.m4 import (  # noqa: E402
    ContractError, SCHEMA_VERSION, IMAGE_VARIANTS, STATUSES, canonical_json,
    file_sha256, find_secret_keys, is_sha256, load_json, nonempty,
    object_sha256, query_sha256, read_jsonl, reference_fields, request_sha256,
    row_key, safe_image_path, validate_conditions, config_sha256, render_user_prompt,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "questions", "conditions", "image-root"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("answers", "evidence", "requests", "predictions", "scores", "report"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--condition", action="append", default=[])
    p.add_argument("--variant", action="append", choices=IMAGE_VARIANTS, default=[])
    p.add_argument("--other-manifest", type=Path, action="append", default=[])
    p.add_argument("--plan", type=Path, help="Verify actual public prompts and generation config against A's plan")
    p.add_argument("--allow-missing-public-references", action="store_true",
                   help="Report absent references in an official public_test split without dropping its questions")
    p.add_argument("--reuse-requests", type=Path, action="append", default=[])
    p.add_argument("--reuse-predictions", type=Path, action="append", default=[])
    p.add_argument("--require-complete", action="store_true")
    return p


class Checker:
    def __init__(self, args):
        self.args = args
        self.report = {"schema_version": SCHEMA_VERSION,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "valid": False, "formal_ready": False, "structural_handoff_complete": False,
            "errors": [], "warnings": [],
            "missing_stages": [], "counts": {}, "input_files_sha256": {},
            "unverified_checks": [
                "Dataset/index/provider provenance and real API transmission require source records.",
                "Image hashes check bytes; full image decoding remains B/C/D's responsibility.",
                "Summary semantic fidelity, judge correctness and tokenizer truncation require D/E checks.",
                "Formal configuration freeze and development-only parameter choice need the freeze record.",
                "History/summary prompt templates and actual provider transmission need D's adapter audit.",
                "Adaptive quality values must be traced back to B's measured images; this checker verifies declared values and quotas.",
            ]}
        self.manifest = {}
        self.samples = {}
        self.questions = {}
        self.missing_references = set()
        self.expected = set()
        self.conditions = {}
        self.rows = {}
        self.technical_failures = 0
        self.plan = None

    def issue(self, code, detail, *, warning=False):
        self.report["warnings" if warning else "errors"].append({"code": code, "detail": detail})

    def read(self, path, *, lines=False):
        self.report["input_files_sha256"][str(path)] = file_sha256(path)
        value = read_jsonl(path) if lines else load_json(path)
        if find_secret_keys(value):
            raise ContractError("Credential fields are forbidden; values omitted")
        return value

    def common(self, row, kind):
        if row.get("schema_version") != SCHEMA_VERSION:
            raise ContractError(f"{kind}: invalid schema_version")
        if row.get("manifest_sha256") != self.manifest_hash:
            raise ContractError(f"{kind}: manifest byte hash differs")
        ident = row.get("interaction_id")
        if ident not in self.samples:
            raise ContractError(f"{kind}: ID outside manifest")
        sample = self.samples[ident]
        for field in ("session_id", "turn_index", "split"):
            if row.get(field) != sample[field] or type(row.get(field)) is not type(sample[field]):
                raise ContractError(f"{kind}: {field} differs from manifest")
        if kind not in ("answers", "scores") and reference_fields(row):
            raise ContractError(f"{kind}: reference-answer field in model-facing artifact")
        if kind in ("evidence", "requests", "predictions", "scores"):
            if not nonempty(row.get("run_id")):
                raise ContractError(f"{kind}: run_id required")
            if row.get("condition_id") not in self.conditions:
                raise ContractError(f"{kind}: unknown condition")
            if row.get("image_variant") not in sample["images"]:
                raise ContractError(f"{kind}: unknown image variant")
            if row_key(row) not in self.expected:
                raise ContractError(f"{kind}: row outside selected condition/variant scope")

    @staticmethod
    def validate_manifest(value):
        if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
            raise ContractError("Invalid manifest schema")
        if reference_fields(value):
            raise ContractError("Manifest must not contain reference-answer fields")
        if value.get("classification") not in ("official", "synthetic"):
            raise ContractError("Manifest classification must be official or synthetic")
        if not nonempty(value.get("dataset_id")):
            raise ContractError("Manifest dataset_id required")
        if not isinstance(value.get("revision"), str) or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", value["revision"]):
            raise ContractError("Manifest revision must be immutable commit SHA")
        rows = value.get("samples")
        if not isinstance(rows, list) or not rows:
            raise ContractError("Manifest samples must be nonempty list")
        result = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ContractError("Manifest sample must be object")
            for field in ("interaction_id", "session_id", "split", "domain", "query_category", "image_group_id"):
                if not nonempty(row.get(field)):
                    raise ContractError(f"Manifest sample needs {field}")
            if row["split"] not in ("dev", "eval"):
                raise ContractError("Manifest split must be dev or eval")
            if type(row.get("turn_index")) is not int or row["turn_index"] < 0:
                raise ContractError("turn_index must be nonnegative integer")
            if row["interaction_id"] in result:
                raise ContractError("Duplicate manifest interaction_id")
            images = row.get("images")
            if not isinstance(images, dict) or "clean" not in images:
                raise ContractError("Manifest sample needs clean image")
            for variant, image in images.items():
                if variant not in IMAGE_VARIANTS or not isinstance(image, dict):
                    raise ContractError("Invalid image variant entry")
                if not nonempty(image.get("image_path")) or not is_sha256(image.get("image_sha256")):
                    raise ContractError("Image path and sha256 required")
            result[row["interaction_id"]] = row
        return result

    def check_groups(self, collections):
        groups = defaultdict(set)
        for rows in collections:
            for row in rows.values():
                for name, value in (("id", row["interaction_id"]), ("session", row["session_id"]),
                                    ("image_group", row["image_group_id"])):
                    groups[(name, value)].add(row["split"])
                for image in row["images"].values():
                    groups[("image_bytes", image["image_sha256"])].add(row["split"])
        if any(len(splits) > 1 for splits in groups.values()):
            raise ContractError("Development/evaluation leakage by ID, session or image group/hash")

    def initialize(self, *, conditions_config=None):
        self.manifest = self.read(self.args.manifest)
        self.manifest_hash = file_sha256(self.args.manifest)
        self.samples = self.validate_manifest(self.manifest)
        if getattr(self.args, "allow_missing_public_references", False) and (
                self.manifest["classification"] != "official"
                or self.manifest.get("source_split") != "public_test"):
            raise ContractError("Missing references may be reported only for the official public_test split")
        config = self.read(self.args.conditions) if conditions_config is None else conditions_config
        if self.args.plan:
            self.plan = self.read(self.args.plan)
            if not isinstance(self.plan, dict) or self.plan.get("schema_version") != SCHEMA_VERSION or not isinstance(self.plan.get("generation"), dict):
                raise ContractError("Invalid plan generation definition")
        else:
            self.report["unverified_checks"].append("No --plan supplied; uniform rendered user prompt and frozen generation-config values unverified.")
        all_conditions = validate_conditions(config)
        selected = self.args.condition or list(all_conditions)
        if not selected or any(item not in all_conditions for item in selected):
            raise ContractError("Requested condition does not exist")
        self.conditions = {key: all_conditions[key] for key in selected}
        for ident, sample in self.samples.items():
            variants = self.args.variant or list(sample["images"])
            if any(v not in sample["images"] for v in variants):
                raise ContractError("Selected variant missing from a manifest sample")
            self.expected.update((c, ident, v) for c in selected for v in variants)
            for variant, image in sample["images"].items():
                path = safe_image_path(self.args.image_root, image["image_path"])
                if file_sha256(path) != image["image_sha256"]:
                    raise ContractError("Image bytes do not match manifest image_sha256")
        if self.manifest["classification"] == "synthetic":
            self.issue("synthetic", "Synthetic development example; never formal experiment evidence.", warning=True)
        collections = [self.samples]
        for path in self.args.other_manifest:
            collections.append(self.validate_manifest(self.read(path)))
        self.check_groups(collections)
        sessions = defaultdict(list)
        for sample in self.samples.values():
            sessions[sample["session_id"]].append(sample["turn_index"])
        for turns in sessions.values():
            if turns != list(range(len(turns))):
                raise ContractError("Sessions must have complete, ordered turns starting at zero")
        for row in self.read(self.args.questions, lines=True):
            self.common(row, "questions")
            ident = row["interaction_id"]
            if ident in self.questions:
                raise ContractError("Duplicate question")
            if not nonempty(row.get("query")):
                raise ContractError("Question query required")
            if any(key in row for key in ("answer", "answers", "prediction", "verdict")):
                raise ContractError("Question contains answer/evaluation field")
            for field in ("domain", "query_category"):
                if row.get(field) != self.samples[ident][field]:
                    raise ContractError("Question label differs from manifest")
            self.questions[ident] = row
        if self.questions.keys() != self.samples.keys():
            raise ContractError("Questions must cover entire manifest")
        query_splits = defaultdict(set)
        for ident, row in self.questions.items():
            query_splits[" ".join(row["query"].split()).casefold()].add(row["split"])
        if any(len(s) > 1 for s in query_splits.values()):
            raise ContractError("Duplicate normalized question crosses dev/eval")
        self.report["counts"]["data"] = {"questions": len(self.samples), "sessions": len(sessions),
            "expected_condition_rows": len(self.expected)}
        if self.args.answers:
            answers = {}
            for row in self.read(self.args.answers, lines=True):
                self.common(row, "answers")
                if row["interaction_id"] in answers or not nonempty(row.get("answer")):
                    raise ContractError("Duplicate answer or missing nonempty answer")
                answers[row["interaction_id"]] = row
            if answers.keys() != self.samples.keys():
                if not getattr(self.args, "allow_missing_public_references", False):
                    raise ContractError("Answers must cover entire manifest")
                self.missing_references = self.samples.keys() - answers.keys()
                self.issue("missing_public_references", f"{len(self.missing_references)} public test questions lack references", warning=True)
            if getattr(self.args, "allow_missing_public_references", False):
                self.report["counts"]["answers"] = {"rows": len(answers), "missing_ids": sorted(self.missing_references)}
        else:
            self.report["missing_stages"].append("answers (A/E only)")

    def read_stage(self, kind):
        path = getattr(self.args, kind)
        if not path:
            self.report["missing_stages"].append(kind)
            return {}
        result = {}
        runs = defaultdict(set)
        for row in self.read(path, lines=True):
            self.common(row, kind)
            key = row_key(row)
            if key in result:
                raise ContractError(f"{kind}: duplicate condition/ID/variant")
            result[key] = row
            runs[key[0]].add(row["run_id"])
            statuses = STATUSES
            if kind == "evidence":
                statuses += ("empty",)
            elif kind == "scores" and row["interaction_id"] in self.missing_references:
                statuses += ("unscored",)
            if row.get("status") not in statuses:
                raise ContractError(f"{kind}: invalid status")
            if row.get("status") in ("error", "blocked"):
                self.technical_failures += 1
                if not nonempty(row.get("error_code")):
                    raise ContractError(f"{kind}: failed row requires error_code")
        if result.keys() != self.expected:
            raise ContractError(f"{kind}: missing or unexpected condition/ID/variant coverage")
        if any(len(ids) != 1 for ids in runs.values()):
            raise ContractError(f"{kind}: mixed run IDs within one condition")
        self.report["counts"][kind] = {"rows": len(result),
            "statuses": dict(Counter(r.get("status", "recorded") for r in result.values()))}
        return result

    @staticmethod
    def docs(value, *, source=None):
        if not isinstance(value, list):
            raise ContractError("Evidence documents must be a list")
        seen = set()
        for doc in value:
            if not isinstance(doc, dict) or doc.get("source") not in ("web", "image"):
                raise ContractError("Invalid evidence source")
            if source is not None and doc["source"] != source:
                raise ContractError("Candidate is in wrong source stream")
            if not nonempty(doc.get("doc_id")) or not nonempty(doc.get("text")):
                raise ContractError("Evidence doc_id and text required")
            if type(doc.get("rank")) is not int or doc["rank"] < 1:
                raise ContractError("Evidence rank must be positive integer")
            score = doc.get("score")
            if score is not None and (type(score) not in (int, float)):
                raise ContractError("Evidence score must be numeric or null")
            key = (doc["source"], doc["doc_id"])
            if key in seen:
                raise ContractError("Duplicate evidence document")
            seen.add(key)

    def check_evidence(self):
        shared = {}
        web_queries = {}
        pools = {}
        web_scopes = {}
        final_retrieval = (self.plan or {}).get("retrieval", {}).get("pipeline") == "champion_inspired_v1"
        for key, row in self.rows["evidence"].items():
            condition = self.conditions[key[0]]
            mode = condition["evidence_mode"]
            candidates = row.get("candidates")
            if not isinstance(candidates, dict) or set(candidates) != {"web", "image"}:
                raise ContractError("Evidence needs separate web/image candidates")
            for source in ("web", "image"):
                self.docs(candidates[source], source=source)
            self.docs(row.get("selected"))
            candidates_index = {(doc["source"], doc["doc_id"]): doc
                                for source in candidates.values() for doc in source}
            for doc in row["selected"]:
                original = candidates_index.get((doc["source"], doc["doc_id"]))
                if (not original or not original["text"].startswith(doc["text"])
                    or {k: v for k, v in doc.items() if k != "text"} != {k: v for k, v in original.items() if k != "text"}):
                    raise ContractError("Selected evidence must preserve candidate metadata and use original text or its prefix")
            if row["status"] != "ok" and row["selected"]:
                raise ContractError("Non-ok evidence cannot have selected documents")
            if row["status"] == "ok" and not row["selected"]:
                raise ContractError("No documents must use empty status")
            expected_image = None if mode == "web" else self.samples[key[1]]["images"][key[2]]["image_sha256"]
            if row.get("query_image_sha256") != expected_image:
                raise ContractError("Retrieval query image does not match condition/variant")
            if row.get("query") != self.questions[key[1]]["query"]:
                raise ContractError("Retrieval query must be the unchanged current question")
            if mode == "web" and any(d["source"] != "web" for d in row["selected"]):
                raise ContractError("Web condition uses Image-KG evidence")
            web_key = (key[1],)
            web_value = candidates["web"]
            if mode == "image":
                source_status = row.get("source_status")
                if (candidates["web"] or not isinstance(source_status, dict)
                        or source_status.get("web") != "not_requested"
                        or row.get("search_queries") != [] or "web_query_scope" in row
                        or "web_query_image_sha256" in row):
                    raise ContractError("Image-only condition must have no Web queries or evidence")
            elif final_retrieval:
                scope = row.get("web_query_scope")
                queries = row.get("search_queries")
                if scope not in ("image", "text") or web_scopes.setdefault(key[0], scope) != scope:
                    raise ContractError("Final retrieval needs a consistent Web query scope per condition")
                image_sha = self.samples[key[1]]["images"][key[2]]["image_sha256"] if scope == "image" else None
                if row.get("web_query_image_sha256") != image_sha:
                    raise ContractError("Web query scope does not match the image variant")
                if (not isinstance(queries, list) or not 1 <= len(queries) <= 4
                        or any(not isinstance(query, dict) or not nonempty(query.get("text"))
                               or query.get("kind") not in ("original", "grounded", "keywords")
                               or query.get("status") not in ("ok", "empty", "error")
                               or type(query.get("hits")) is not int or not 0 <= query["hits"] <= 6
                               for query in queries)
                        or queries[0]["kind"] != "original" or queries[0]["text"] != row["query"]
                        or (scope == "text" and any(query["kind"] == "grounded" for query in queries))):
                    raise ContractError("Final retrieval needs audited search queries starting with the original question")
                web_key = (key[1], key[2] if scope == "image" else None, scope)
                web_value = (candidates["web"], queries)
            elif "web_query_scope" in row:
                raise ContractError("Use the final retrieval plan with final evidence")
            if self.plan and row["status"] in ("ok", "empty"):
                self.check_evidence_budget(key, row, condition)
            if row["status"] in ("ok", "empty"):
                share_key = (key[1], key[2], mode)
                if share_key in shared and shared[share_key] != row["selected"]:
                    raise ContractError("Same evidence mode uses different documents across conditions")
                shared[share_key] = row["selected"]
                if mode != "image":
                    if web_key in web_queries and web_queries[web_key] != web_value:
                        reason = "same retrieval scope" if final_retrieval else "same raw question"
                        raise ContractError(f"Web candidates differ for the {reason}")
                    web_queries[web_key] = web_value
                if mode in ("fusion_fixed", "fusion_adaptive"):
                    pool_key = key[1:]
                    if pool_key in pools and pools[pool_key] != candidates:
                        raise ContractError("Fixed/adaptive conditions must share candidate pools")
                    pools[pool_key] = candidates
        if len(set(web_scopes.values())) > 1 and (
            "vision_web_none" in web_scopes or web_scopes.get("text_web_none") != "text"
            or any(scope != "image" for name, scope in web_scopes.items() if name != "text_web_none")
        ):
            raise ContractError("Mixed text/image retrieval is reserved for the text-to-fusion ablation")

    def check_evidence_budget(self, key, row, condition):
        retrieval = self.plan.get("retrieval")
        if not isinstance(retrieval, dict):
            self.report["unverified_checks"].append("Plan has no retrieval budget; evidence quota not verified.")
            return
        mode = condition["evidence_mode"]
        allocation_name = {
            "web": "web_only_allocation", "image": "image_only_allocation",
        }.get(mode, "fixed_allocation")
        if mode == "fusion_adaptive":
            adaptive = self.plan.get("adaptive", {})
            thresholds = [adaptive.get("brightness_threshold"), adaptive.get("sharpness_threshold")]
            if any(type(t) not in (int, float) or not math.isfinite(t) for t in thresholds):
                raise ContractError("Adaptive evidence needs frozen numeric thresholds in plan")
            quality = row.get("quality")
            if not isinstance(quality, dict) or quality.get("status") not in ("ok", "error"):
                raise ContractError("Adaptive evidence needs quality status and measured values")
            if quality.get("image_sha256") != self.samples[key[1]]["images"][key[2]]["image_sha256"]:
                raise ContractError("Adaptive quality uses wrong image variant")
            triggered = False
            if quality["status"] == "ok":
                values = [quality.get("brightness"), quality.get("sharpness")]
                if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                    raise ContractError("Invalid image quality measurements")
                triggered = any(v < t for v, t in zip(values, thresholds))
            elif adaptive.get("missing_quality_policy") != "use_fixed_and_record_missing":
                raise ContractError("Missing quality has no configured fallback")
            if row.get("adaptive_triggered") is not triggered:
                raise ContractError("Adaptive trigger differs from frozen threshold rule")
            if triggered:
                allocation_name = "adaptive_allocation"
        allocation = retrieval.get(allocation_name)
        if not isinstance(allocation, dict) or set(allocation) != {"web", "image"}:
            raise ContractError("Plan must define source evidence allocations")
        if mode == "fusion_adaptive" and row.get("allocation_used") != allocation:
            raise ContractError("Adaptive allocation_used differs from trigger-selected allocation")
        for source in ("web", "image"):
            budget = allocation[source]
            if type(budget) is not int or budget < 0:
                raise ContractError("Evidence allocation must use nonnegative integer characters")
            selected = [doc for doc in row["selected"] if doc["source"] == source]
            if sum(len(doc["text"]) for doc in selected) > budget:
                raise ContractError("Selected evidence exceeds frozen source character quota")
            top_k = retrieval.get(source + "_top_k")
            if type(top_k) is int and len(selected) > top_k:
                raise ContractError("Selected evidence exceeds frozen source top_k")
        if sum(len(doc["text"]) for doc in row["selected"]) > retrieval.get("total_evidence_chars", float("inf")):
            raise ContractError("Selected evidence exceeds frozen total character quota")
        ordered = sorted(row["selected"], key=lambda doc: (0 if doc["source"] == "web" else 1, doc["rank"], doc["doc_id"]))
        if row["selected"] != ordered:
            raise ContractError("Selected evidence does not use frozen web-then-image ordering")
        if len({doc["text"] for doc in row["selected"]}) != len(row["selected"]):
            raise ContractError("Selected evidence contains duplicate text")

    def check_requests_predictions(self):
        requests = self.rows["requests"]
        predictions = self.rows["predictions"]
        shared_model = set()
        shared_config = set()
        for key, row in requests.items():
            if not is_sha256(row.get("generation_config_sha256")):
                raise ContractError("Request generation_config_sha256 required")
            shared_config.add(row["generation_config_sha256"])
            if row["status"] == "blocked":
                if row.get("effective_input") is not None or row.get("request_sha256") is not None:
                    raise ContractError("Blocked request must have null effective_input and request hash")
                if predictions.get(key, {}).get("status", "blocked") != "blocked":
                    raise ContractError("Blocked request must align with blocked prediction")
                continue
            effective = row.get("effective_input")
            if not isinstance(effective, dict):
                raise ContractError("Request needs effective_input object")
            for field in ("provider", "model", "system_prompt", "user_prompt"):
                if not nonempty(effective.get(field)):
                    raise ContractError(f"Request needs actual {field}")
            if not isinstance(effective.get("generation_parameters"), dict):
                raise ContractError("Request generation_parameters required")
            if not isinstance(effective.get("history"), list):
                raise ContractError("Request history messages required")
            for message in effective["history"]:
                if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                    raise ContractError("Invalid history message")
            if effective.get("query") != self.questions[key[1]]["query"]:
                raise ContractError("Request query differs from original question")
            condition = self.conditions[key[0]]
            expected_image = self.samples[key[1]]["images"][key[2]]["image_sha256"] if condition["uses_image"] else None
            if effective.get("image_sha256") != expected_image:
                raise ContractError("Generation image does not match condition/variant")
            self.docs(effective.get("evidence"))
            if key in self.rows["evidence"] and effective["evidence"] != self.rows["evidence"][key]["selected"]:
                raise ContractError("Generation evidence differs from C's selected documents")
            if row.get("request_sha256") != request_sha256(effective):
                raise ContractError("Request effective_input hash differs")
            if self.plan:
                generation = self.plan["generation"]
                prompt = generation.get("prompt", {})
                if effective["system_prompt"] != prompt.get("system") or effective["user_prompt"] != render_user_prompt(prompt.get("user", ""), effective["query"], effective["evidence"]):
                    raise ContractError("Actual prompt differs from the shared plan template")
                if row["generation_config_sha256"] != config_sha256(generation):
                    raise ContractError("generation_config_sha256 differs from plan generation config")
                for field in ("provider", "model", "model_revision", "endpoint"):
                    if generation.get(field) is not None and effective.get(field) != generation[field]:
                        raise ContractError(f"Actual {field} differs from plan")
                for field in ("temperature", "top_p", "max_tokens", "seed"):
                    if field in generation and effective["generation_parameters"].get(field) != generation[field]:
                        raise ContractError(f"Actual generation parameter {field} differs from plan")
            shared_model.add(canonical_json({field: effective.get(field) for field in
                ("provider", "model", "model_revision", "generation_parameters", "system_prompt")}))
            self.check_history(key, row, predictions)
        if len(shared_model) > 1 or len(shared_config) > 1:
            raise ContractError("Compared conditions do not share provider/model/generation parameters/system prompt")
        for key, row in predictions.items():
            if not is_sha256(row.get("generation_config_sha256")):
                raise ContractError("Prediction generation_config_sha256 required")
            if row["status"] == "ok":
                if not nonempty(row.get("prediction")) or not is_sha256(row.get("request_sha256")):
                    raise ContractError("Successful prediction requires answer and request hash")
            elif row.get("prediction") is not None:
                raise ContractError("Failed generation must have null prediction, never score as refusal")
            if key in requests:
                if row["run_id"] != requests[key]["run_id"]:
                    raise ContractError("Prediction run_id differs from its request")
                if row.get("request_sha256") != requests[key]["request_sha256"] or row["generation_config_sha256"] != requests[key]["generation_config_sha256"]:
                    raise ContractError("Prediction request/config hash differs from request")
                if row["status"] != requests[key]["status"]:
                    raise ContractError("Prediction status differs from request outcome")
                if row["run_id"] != requests[key]["run_id"]:
                    raise ContractError("Prediction run_id differs from request run_id")
            evidence = self.rows["evidence"].get(key)
            if evidence and evidence["status"] in ("error", "blocked") and row["status"] != "blocked":
                raise ContractError("Failed retrieval must block generation; no silent empty fallback")

    def check_history(self, key, row, predictions):
        strategy = self.conditions[key[0]]["history_strategy"]
        current = self.samples[key[1]]
        preceding = [sample for sample in self.samples.values()
                     if sample["session_id"] == current["session_id"] and sample["turn_index"] < current["turn_index"]]
        preceding.sort(key=lambda sample: sample["turn_index"])
        if strategy == "none":
            preceding = []
        elif strategy == "window2":
            preceding = preceding[-2:]
        refs = row.get("history_turns")
        if not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs):
            raise ContractError("Request history_turns provenance required")
        if [ref.get("interaction_id") for ref in refs] != [p["interaction_id"] for p in preceding]:
            raise ContractError("History contains wrong/future/missing turns")
        messages = row["effective_input"]["history"]
        if not preceding and messages:
            raise ContractError("No-history/first-turn request contains history")
        if preceding and not messages:
            raise ContractError("History-bearing request missing history messages")
        expected_messages = []
        for ref, sample in zip(refs, preceding):
            previous = predictions.get((key[0], sample["interaction_id"], key[2]))
            if not is_sha256(ref.get("prediction_sha256")):
                raise ContractError("History prior prediction hash required")
            if predictions and (not previous or previous["status"] != "ok"):
                raise ContractError("History depends on missing/failed own prediction")
            if previous:
                if previous["generation_config_sha256"] != row["generation_config_sha256"]:
                    raise ContractError("History prediction uses different generation configuration")
                if ref["prediction_sha256"] != query_sha256(previous["prediction"]):
                    raise ContractError("History references another or modified answer")
                expected_messages.extend([
                    {"role": "user", "content": self.questions[sample["interaction_id"]]["query"]},
                    {"role": "assistant", "content": previous["prediction"]}])
        if predictions and strategy in ("full", "window2") and messages != expected_messages:
            raise ContractError("History messages differ from own previous question/answers")

    def check_scores(self):
        configs = set()
        for key, row in self.rows["scores"].items():
            config_hash = row.get("evaluation_config_sha256")
            if not is_sha256(config_hash):
                raise ContractError("Score evaluation_config_sha256 required")
            configs.add(config_hash)
            planned_hash = self.plan.get("evaluation", {}).get("judge_config_sha256") if self.plan else None
            if planned_hash is not None and planned_hash != config_hash:
                raise ContractError("Score evaluation_config_sha256 differs from plan judge config")
            prediction = self.rows["predictions"].get(key)
            reference_missing = row["interaction_id"] in self.missing_references
            if row["status"] == "unscored" and (not reference_missing or row.get("error_code") != "reference_missing"):
                raise ContractError("Only missing public references can be recorded as unscored")
            if row["status"] == "ok":
                if reference_missing:
                    raise ContractError("Cannot score a question without a public reference")
                if row.get("verdict") not in ("CORRECT", "WRONG", "MISSING"):
                    raise ContractError("Invalid score verdict")
                if not is_sha256(row.get("prediction_sha256")):
                    raise ContractError("Score prediction_sha256 required")
                if prediction and (prediction["status"] != "ok" or row["prediction_sha256"] != query_sha256(prediction["prediction"])):
                    raise ContractError("Score does not match successful prediction")
            elif row.get("verdict") is not None:
                raise ContractError("Technical scoring failure must have null verdict")
        if len(configs) > 1:
            raise ContractError("Compared scores must share evaluation_config_sha256")

    def check_reuse(self):
        source_requests = {}
        source_predictions = {}
        for kind, target, paths in (("requests", source_requests, self.args.reuse_requests),
                                    ("predictions", source_predictions, self.args.reuse_predictions)):
            for path in paths:
                for row in self.read(path, lines=True):
                    if row.get("schema_version") != SCHEMA_VERSION or not nonempty(row.get("run_id")):
                        raise ContractError("Invalid reuse source row")
                    ident = (row["run_id"], *row_key(row))
                    if ident in target:
                        raise ContractError("Duplicate reuse source record")
                    target[ident] = row
        for key, row in self.rows["predictions"].items():
            ref = row.get("reused_from")
            if ref is None:
                continue
            if not isinstance(ref, dict):
                raise ContractError("reused_from must be object")
            try:
                source_key = (ref["run_id"], ref["condition_id"], ref["interaction_id"], ref["image_variant"])
            except KeyError as exc:
                raise ContractError("Incomplete reuse source identity") from exc
            source = source_predictions.get(source_key)
            original = source_requests.get(source_key)
            request = self.rows["requests"].get(key)
            if not source or not original or not request:
                raise ContractError("Reuse requires source predictions AND requests plus current request")
            if source.get("status") != "ok" or row["status"] != "ok" or row.get("prediction") != source.get("prediction"):
                raise ContractError("Reused answer differs from successful source")
            if original.get("request_sha256") != request_sha256(original.get("effective_input", {})):
                raise ContractError("Reuse source request hash invalid")
            if source.get("request_sha256") != original["request_sha256"] or request["effective_input"] != original["effective_input"]:
                raise ContractError("Reuse changed effective image/evidence/history/prompt/model/config")

    def run(self):
        try:
            self.initialize()
            for kind in ("evidence", "requests", "predictions", "scores"):
                self.rows[kind] = self.read_stage(kind)
            self.check_evidence()
            self.check_requests_predictions()
            self.check_scores()
            self.check_reuse()
            if self.args.require_complete and self.report["missing_stages"]:
                self.issue("missing_stages", "Complete acceptance requires answers/evidence/requests/predictions/scores.")
            if self.args.require_complete and self.manifest["classification"] == "synthetic":
                self.issue("synthetic_formal", "Synthetic data cannot pass formal acceptance.")
            if self.report["missing_stages"]:
                self.issue("partial", "Only supplied stages checked; remaining stages await handoff.", warning=True)
        except (ContractError, OSError, KeyError, TypeError, ValueError) as exc:
            # Expected messages carry field names, never input values or credentials.
            detail = str(exc) if isinstance(exc, ContractError) else "Malformed structure or unreadable file; inspect specified inputs."
            self.issue("contract", detail)
        self.report["technical_failures"] = self.technical_failures
        self.report["valid"] = not self.report["errors"]
        # This command cannot authenticate the provider or certify freeze/source audits.
        self.report["formal_ready"] = False
        self.report["structural_handoff_complete"] = (self.report["valid"] and not self.report["missing_stages"]
            and not self.technical_failures)
        return 1 if self.report["errors"] else 2 if self.technical_failures else 0


def main(argv=None):
    args = parser().parse_args(argv)
    if args.report and args.report.exists():
        print(json.dumps({"valid": False, "errors": [{"code": "report_exists",
            "detail": "Choose a new report path; existing inputs and reports are never overwritten."}]}))
        return 1
    checker = Checker(args)
    exit_code = checker.run()
    content = json.dumps(checker.report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
        except OSError:
            print(json.dumps({"valid": False, "errors": [{"code": "report_write",
                "detail": "Unable to create report; no existing file was overwritten."}]}))
            return 1
    print(content)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
