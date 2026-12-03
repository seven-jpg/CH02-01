"""A's offline experiment policy. No provider calls or performance claims.

Defaults are engineering choices until a dated snapshot binds actual inputs.
A configuration snapshot does not certify generation/evaluation artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import Any

from src.contracts.m3 import (
    ContractError, config_sha256, file_sha256, find_secret_keys, load_json,
)
from src.contracts.m4 import IMAGE_VARIANTS, SCHEMA_VERSION, is_sha256, read_jsonl, reference_fields, row_key

EXPECTED = {
    "text_web_none": (False, "web", "none"),
    "vision_web_none": (True, "web", "none"),
    "vision_fusion_none": (True, "fusion_fixed", "none"),
    "vision_fusion_full": (True, "fusion_fixed", "full"),
    "vision_fusion_summary": (True, "fusion_fixed", "summary"),
    "vision_fusion_window2": (True, "fusion_fixed", "window2"),
    "vision_adaptive_none": (True, "fusion_adaptive", "none"),
}
VARIANTS = list(IMAGE_VARIANTS)
COURSE_EXPERIMENTS = tuple(f"exp{i}" for i in range(1, 7))
IMAGE_ONLY_CONDITION = (True, "image", "none")
PUBLIC_TEST_TRACKS = {
    "public_task1": ("vision_image_none", "single_eval"),
    "public_task2": ("vision_fusion_none", "single_eval"),
    "public_task3": ("vision_fusion_summary", "multi_eval"),
}
VALIDATION_TRACKS = {"validation_task1": ("vision_image_none", "single_eval")}
BENCHMARK_TRACKS = {"public_test": PUBLIC_TEST_TRACKS, "validation": VALIDATION_TRACKS}
PUBLIC_TEST_DATASETS = {
    "single_eval": "crag-mm-2025/crag-mm-single-turn-public",
    "multi_eval": "crag-mm-2025/crag-mm-multi-turn-public",
}
GENERATION_SNAPSHOT_EXPERIMENTS = set(COURSE_EXPERIMENTS) | set(PUBLIC_TEST_TRACKS) | set(VALIDATION_TRACKS)
# source_dev/target_dev/quality_dev are manifest roles, not split values.
DEV_SPLITS = {"dev"}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_plan(plan: dict, conditions: dict) -> None:
    _require(isinstance(plan, dict) and isinstance(conditions, dict), "Plan and conditions must be objects")
    _require(not find_secret_keys(plan) and not find_secret_keys(conditions), "Do not put credentials in shared config")
    _require(plan.get("schema_version") == conditions.get("schema_version") == "m4.v1", "Expected m4.v1")
    benchmark_split = plan.get("benchmark_split")
    _require(benchmark_split is None or benchmark_split in BENCHMARK_TRACKS, "Unknown benchmark split")
    tracks = BENCHMARK_TRACKS.get(benchmark_split)
    expected_conditions = EXPECTED
    if tracks:
        track_conditions = {"vision_image_none": IMAGE_ONLY_CONDITION, **EXPECTED}
        expected_conditions = {ident: track_conditions[ident] for ident, _ in tracks.values()}
    rows = conditions.get("conditions", [])
    _require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), "conditions must be objects")
    mapping = {row.get("condition_id"): row for row in rows}
    _require(len(rows) == len(mapping) and set(mapping) == set(expected_conditions), "Expected condition IDs without duplicates")
    for ident, expected in expected_conditions.items():
        row = mapping[ident]
        actual = (row.get("uses_image"), row.get("evidence_mode"), row.get("history_strategy"))
        _require(type(row.get("uses_image")) is bool and actual == expected, "Condition semantics changed: " + ident)
    exps = plan.get("experiments", [])
    expected_experiments = set(tracks or COURSE_EXPERIMENTS)
    _require(isinstance(exps, list) and len(exps) == len(expected_experiments)
             and all(isinstance(exp, dict) for exp in exps)
             and {exp.get("experiment_id") for exp in exps} == expected_experiments,
             "Expected experiment IDs without duplicates")
    for exp in exps:
        ids = exp.get("conditions", [])
        _require(bool(ids) and len(ids) == len(set(ids)) and set(ids) <= set(expected_conditions), "Invalid experiment conditions")
        _require(bool(exp.get("manifest_roles")), "Manifest roles required")
        variants = exp.get("variants", [])
        _require(bool(variants) and len(variants) == len(set(variants)) and set(variants) <= set(VARIANTS), "Unknown or repeated image variant")
        if tracks:
            condition, role = tracks[exp["experiment_id"]]
            _require(ids == [condition] and exp["manifest_roles"] == [role]
                     and variants == ["clean"] and "new_conditions" not in exp,
                     "Benchmark tracks require their designated condition, role and original images")
        elif exp["experiment_id"] in ("exp4", "exp6"):
            _require(set(variants) == set(VARIANTS), "Experiments 4 and 6 require all six image variants")
    _require(plan.get("image_variants") == VARIANTS, "Expected six shared image variants")
    profiles = plan.get("scale_profiles", {})
    _require(bool(tracks) or plan.get("active_scale") in profiles, "Unknown active scale")
    for size in profiles.values():
        _require(all(type(size.get(k)) is int and size[k] > 0 for k in ("single_questions", "multi_sessions", "robust_questions")), "Positive integer sizes required")
        _require(size["robust_questions"] <= size["single_questions"], "Robustness questions must be a subset of single-turn questions")
    retrieval = plan["retrieval"]
    total = retrieval["total_evidence_chars"]
    _require(type(total) is int and total > 0, "Positive shared evidence character budget required")
    _require(retrieval.get("evidence_budget_unit") == "unicode_characters", "Character budget must not be called a token budget")
    allocation_names = ("fixed_allocation", "adaptive_allocation", "web_only_allocation")
    if tracks:
        allocation_names += ("image_only_allocation",)
    for name in allocation_names:
        quotas = retrieval[name]
        _require(set(quotas) == {"web", "image"} and all(type(v) is int and v >= 0 for v in quotas.values()) and sum(quotas.values()) == total, "Source quotas must equal the shared budget")
    if tracks:
        _require(retrieval.get("image_only_allocation") == {"web": 0, "image": total},
                 "Task 1 assigns its evidence budget to Image-KG only")
    if benchmark_split == "validation":
        _require(is_sha256(plan.get("validation_subset_manifest_sha256")),
                 "Validation Task 1 needs the frozen course single_eval manifest hash")
    _require(not retrieval.get("use_history_in_query") and not retrieval.get("use_reference_answers"), "Current experiments keep retrieval independent of history and reference answers")
    _require(plan["history"]["window_turns"] == 2, "window2 means two completed question-answer turns")
    _require(plan["evaluation"]["response_max_tokens"] == 75, "Evaluation response cap must remain 75 tokens")
    for key in ("brightness_threshold", "sharpness_threshold"):
        value = plan["adaptive"].get(key)
        _require(value is None or (_number(value) and value >= 0), "Quality thresholds must be finite and nonnegative")


def plan_report(plan: dict, conditions: dict, experiments: list[str] | None = None) -> dict:
    validate_plan(plan, conditions)
    available = list(BENCHMARK_TRACKS.get(plan.get("benchmark_split")) or COURSE_EXPERIMENTS)
    selected = experiments or available
    _require(bool(selected) and len(selected) == len(set(selected)) and set(selected) <= set(available), "Unknown or repeated experiment")
    pending: list[dict] = []
    def need(ok: bool, field: str, owner: str, explanation: str) -> None:
        if not ok:
            pending.append({"field": field, "from": owner, "required_input": explanation})
    for key in ("provider", "model", "endpoint"):
        need(isinstance(plan["generation"].get(key), str) and bool(plan["generation"][key].strip()), "generation." + key, "D 熊天赐", "Actual common vision generation configuration after capability check")
    need(plan["generation"].get("vision_verified") is True, "generation.vision_verified", "D 熊天赐", "Verify one real image request; attach its request log at handoff")
    for key in ("judge_provider", "judge_model", "judge_config_sha256"):
        value = plan["evaluation"].get(key)
        valid = isinstance(value, str) and bool(value.strip())
        if key.endswith("sha256"):
            valid = valid and bool(re.fullmatch(r"[0-9a-f]{64}", value))
        need(valid, "evaluation." + key, "E 张子轩", "Current common judging configuration and its canonical hash")
    if set(selected) & {"exp2", "exp3", "public_task3"}:
        limit = plan["history"].get("max_input_tokens")
        need(type(limit) is int and limit > plan["generation"]["max_tokens"], "history.max_input_tokens", "D 熊天赐", "Model context budget including image/request overhead; full history never silently truncated")
        need(bool(plan["history"].get("token_counter_id")), "history.token_counter_id", "D 熊天赐", "Real tokenizer/counting implementation compatible with chosen model")
    if "exp5" in selected:
        domain = plan["cross_domain"]
        for field in ("source_domain", "target_domain"):
            need(bool(domain.get(field)), "cross_domain." + field, "B 林一方 → A", "Domain counts and disjoint source_dev/target_dev/target_test manifests")
        need(not domain.get("source_domain") or domain.get("source_domain") != domain.get("target_domain"), "cross_domain.distinct", "A", "Source and target must be different domains")
    if "exp6" in selected:
        for field in ("brightness_threshold", "sharpness_threshold", "quality_dev_manifest_sha256"):
            value = plan["adaptive"].get(field)
            need(value is not None and (not field.endswith("sha256") or bool(re.fullmatch(r"[0-9a-f]{64}", str(value)))), "adaptive." + field, "B 林一方 → A", "Calibrate only on disjoint development image quality records")
    roles = sorted({role for exp in plan["experiments"] if exp["experiment_id"] in selected for role in exp["manifest_roles"]})
    return {"schema_version": "m4.v1", "structurally_valid": True,
            "selected_experiments": selected, "plan_sha256": config_sha256(plan),
            "conditions_sha256": config_sha256(conditions), "pending_settings": pending,
            "settings_complete": not pending, "required_manifest_roles": roles,
            "formal_run_ready": False,
            "acceptance_note": "This checks configuration only. B/C/D/E artifacts and provider logs require check_m4_artifacts and scientific review."}


def estimate_calls(plan: dict, *, turns: int | None = None) -> dict:
    _require(plan.get("benchmark_split") is None,
             "Benchmark workload is set by its frozen dataset, not a course scale profile")
    size = plan["scale_profiles"][plan["active_scale"]]
    sessions = size["multi_sessions"]
    turn_count = turns if turns is not None else sessions * 5
    _require(type(turn_count) is int and turn_count >= sessions, "Total multi-turn question count cannot be below session count")
    experiments = {exp["experiment_id"]: exp for exp in plan["experiments"]}
    exp4 = experiments["exp4"]
    exp6 = experiments["exp6"]
    calls = {"exp1": 3 * size["single_questions"], "exp2_answers": 4 * turn_count,
             "exp2_summaries": turn_count - sessions, "exp3_new": turn_count,
             "exp4_new_if_clean_reused": len(exp4["conditions"]) * sum(v != "clean" for v in exp4["variants"]) * size["robust_questions"],
             "exp6_new_upper_bound": len(exp6["variants"]) * size["robust_questions"]}
    return {"scale": plan["active_scale"], "sizes": size, "multi_turn_count": turn_count,
            "turn_count_is_estimate": turns is None, "generation_calls": calls,
            "total_excluding_exp5_dev_retries_and_judge": sum(calls.values()),
            "not_included": ["exp5 additional coverage", "dev", "retries", "judge calls"],
            "note": "Counts are requests, not money or guaranteed elapsed time; reuse requires identical effective inputs."}


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def calibrate_quality(rows: list[dict], *, manifest_sha256: str, quantile: float = 0.2) -> dict:
    """Predeclared heuristic calibration, not validation-set optimization.

    Only unique clean development images establish low-brightness/sharpness
    thresholds. Perturbed and formal-test images are excluded by rejection.
    """
    _require(bool(re.fullmatch(r"[0-9a-f]{64}", manifest_sha256)), "Expected dev manifest SHA256")
    _require(_number(quantile) and 0 < quantile < 1, "Quantile must lie strictly between 0 and 1")
    unique: dict[str, tuple[float, float]] = {}
    _require(bool(rows), "Development quality data is empty")
    for row in rows:
        _require(row.get("split") in DEV_SPLITS and row.get("image_variant") == "clean", "Calibration accepts clean development images only")
        _require(row.get("manifest_sha256") == manifest_sha256 and row.get("status") == "ok", "Quality provenance or status mismatch")
        digest = row.get("image_sha256", "")
        _require(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)), "Actual image SHA256 required")
        brightness, sharpness = row.get("brightness"), row.get("sharpness")
        _require(_number(brightness) and 0 <= brightness <= 255 and _number(sharpness) and sharpness >= 0, "Invalid image quality values")
        values = (float(brightness), float(sharpness))
        _require(digest not in unique or unique[digest] == values, "Same image hash has inconsistent quality metrics")
        unique[digest] = values
    _require(len(unique) >= 5, "At least five distinct dev images required; more recommended")
    return {"schema_version": "m4.v1", "rule": "linear_quantile_of_unique_clean_dev_images",
            "quantile": quantile, "unique_clean_images": len(unique),
            "brightness_threshold": _quantile([v[0] for v in unique.values()], quantile),
            "sharpness_threshold": _quantile([v[1] for v in unique.values()], quantile),
            "quality_dev_manifest_sha256": manifest_sha256,
            "metric_method": "preprocessing.eda._image_proxies/PIL_uint8_Laplacian_v1",
            "trigger": "brightness < brightness_threshold OR sharpness < sharpness_threshold",
            "claim": "Heuristic calibration only; robustness benefit remains to be measured."}


def select_dev_condition(rows: list[dict], *, expected_ids: list[str]) -> dict:
    """E may call this after scoring a single domain's dev split.

    A complete paired set is required; technical failures cannot win selection
    by shrinking the denominator. Targets or evaluation labels are rejected.
    """
    candidates = ["vision_web_none", "vision_fusion_none"]
    _require(bool(expected_ids) and len(expected_ids) == len(set(expected_ids)), "Expected IDs must be nonempty and unique")
    indexed: dict[str, dict[str, str]] = {key: {} for key in candidates}
    manifests, splits, domains = set(), set(), set()
    for row in rows:
        _require(row.get("split") in DEV_SPLITS, "Only development scores can select domain configuration")
        condition, ident = row.get("condition_id"), row.get("interaction_id")
        _require(condition in indexed and ident in expected_ids and ident not in indexed[condition], "Unexpected or duplicate selection score")
        _require(row.get("status") == "ok" and row.get("verdict") in {"CORRECT", "WRONG", "MISSING"}, "Resolve technical scoring failures before selection")
        indexed[condition][ident] = row["verdict"]
        manifests.add(row.get("manifest_sha256"))
        splits.add(row["split"])
        domains.add(row.get("domain"))
    _require(len(manifests) == 1 and isinstance(next(iter(manifests)), str) and bool(re.fullmatch(r"[0-9a-f]{64}", next(iter(manifests)))), "Selection must bind one manifest")
    _require(len(splits) == 1 and len(domains) == 1 and isinstance(next(iter(domains)), str) and bool(next(iter(domains))), "Select separately in each domain and split")
    metrics = []
    for condition in candidates:
        labels = indexed[condition]
        _require(set(labels) == set(expected_ids), "Both candidate conditions need complete paired dev scores")
        correct, wrong = sum(v == "CORRECT" for v in labels.values()), sum(v == "WRONG" for v in labels.values())
        metrics.append({"condition_id": condition, "n": len(labels), "correct": correct, "wrong": wrong,
                        "truthfulness": (correct - wrong) / len(labels), "wrong_rate": wrong / len(labels)})
    winner = min(metrics, key=lambda x: (-x["truthfulness"], x["wrong_rate"], candidates.index(x["condition_id"])))
    return {"selected_condition_id": winner["condition_id"], "metrics": metrics,
            "manifest_sha256": next(iter(manifests)), "split": next(iter(splits)), "domain": next(iter(domains)),
            "rule": "highest truthfulness; lowest wrong rate; prefer vision_web_none"}


def _validate_dev_configuration(handoff_dir: Path, dev_path: Path, entry: dict, dev: dict,
                                target_snapshot: dict) -> None:
    role = dev["manifest_role"]
    evaluation = load_json(dev_path.with_name("evaluation.json"))
    snapshot_input = evaluation["inputs"]["snapshot"]
    _require(evaluation["experiment_id"] == "exp5"
             and evaluation["source_generation_run_id"] == dev["source_generation_run_id"]
             and evaluation["evaluation_config_sha256"] == dev["evaluation_config_sha256"]
             and evaluation["inputs"]["manifest"]["sha256"] == dev["manifest_sha256"]
             and evaluation["outputs_sha256"]["scores.jsonl"] == dev["scores_file_sha256"],
             f"{role}: development evaluation metadata does not bind these scores")

    relative_snapshot = Path(snapshot_input["path"])
    snapshot_path = (dev_path.parent / relative_snapshot).resolve()
    _require(not relative_snapshot.anchor and snapshot_path.is_relative_to(handoff_dir.resolve()),
             f"{role}: development snapshot must be within the handoff directory")
    reference = entry.get("generation_snapshot")
    if reference is not None:
        relative_reference = Path(reference["path"])
        _require(not relative_reference.anchor and ".." not in relative_reference.parts
                 and (handoff_dir / relative_reference).resolve() == snapshot_path
                 and reference["sha256"] == snapshot_input["sha256"],
                 f"{role}: development snapshot reference differs from the scoring input")
    _require(snapshot_path.is_file() and file_sha256(snapshot_path) == snapshot_input["sha256"],
             f"{role}: development generation snapshot is missing or its hash differs")
    development = load_json(snapshot_path)
    _require(development["record_type"] == "generation_snapshot" and development["generation_frozen"] is True
             and development["selected_experiments"] == ["exp5"] and development["generation_manifest_role"] == role
             and development["manifests"][role]["file_sha256"] == dev["manifest_sha256"]
             and development["plan_sha256"] == config_sha256(development["plan"])
             and development["conditions_sha256"] == config_sha256(development["conditions"]),
             f"{role}: invalid development generation snapshot")
    for section in ("generation", "retrieval"):
        _require(development["plan"][section] == target_snapshot["plan"][section],
                 f"{role}: target test {section} settings differ from development")
    _require(development["conditions"] == target_snapshot["conditions"],
             f"{role}: target test condition definitions differ from development")


def validate_target_selection(path: Path, target_snapshot: dict, conditions: list[str], *,
                              manifest_paths: dict[str, Path]) -> dict:
    """Verify target selection and configuration against the scored development runs."""
    manifests = target_snapshot["manifests"]
    selection = load_json(path)
    _require(isinstance(selection, dict) and not find_secret_keys(selection)
             and selection.get("schema_version") == SCHEMA_VERSION
             and selection.get("record_type") == "domain_selection_handoff"
             and selection.get("experiment_id") == "exp5"
             and is_sha256(selection.get("evaluation_config_sha256")),
             "Invalid experiment 5 selection handoff")
    target, by_role = selection["target_test"], selection["selections"]
    _require(isinstance(target, dict) and isinstance(by_role, dict)
             and set(by_role) == {"source_dev", "target_dev"}
             and all(isinstance(entry, dict) for entry in by_role.values()),
             "Target selection requires both development roles and a test selection")
    selected = sorted({entry["selected_condition_id"] for entry in by_role.values()})
    _require(target["selected_conditions"] == selected and set(selected) <= set(conditions)
             and target["manifest_sha256"] == manifests["target_test"]["file_sha256"]
             and target["n_questions"] == manifests["target_test"]["samples"]
             and is_sha256(target["evidence_sha256"]),
             "Target selection does not match the frozen test manifest and conditions")
    for role, entry in by_role.items():
        relative_path = Path(entry["path"])
        _require(not relative_path.anchor and ".." not in relative_path.parts,
                 f"{role}: selection file must be relative to the handoff directory")
        dev_path = path.parent / relative_path
        scores_path = dev_path.with_name("scores.jsonl")
        _require(dev_path.is_file() and file_sha256(dev_path) == entry["sha256"],
                 f"{role}: development selection file is missing or its hash differs")
        _require(scores_path.is_file() and file_sha256(scores_path) == entry["scores_sha256"],
                 f"{role}: development scores file is missing or its hash differs")
        manifest_path = manifest_paths[role]
        manifest_hash = manifests[role]["file_sha256"]
        _require(file_sha256(manifest_path) == manifest_hash,
                 f"{role}: development manifest differs from the snapshot")
        dev = load_json(dev_path)
        expected = {
            "manifest_role": role, "manifest_sha256": manifest_hash,
            "domain": entry["domain"], "selected_condition_id": entry["selected_condition_id"],
            "scores_file_sha256": entry["scores_sha256"],
            "evaluation_config_sha256": selection["evaluation_config_sha256"],
        }
        _require(isinstance(dev, dict) and entry["manifest_sha256"] == manifest_hash
                 and all(dev.get(name) == value for name, value in expected.items()),
                 f"{role}: development selection metadata differs from the handoff")
        samples = load_json(manifest_path)["samples"]
        scores = read_jsonl(scores_path)
        recomputed = select_dev_condition(scores, expected_ids=[sample["interaction_id"] for sample in samples])
        _require(recomputed["manifest_sha256"] == manifest_hash
                 and all(sample["domain"] == recomputed["domain"] and sample["split"] == recomputed["split"]
                         for sample in samples)
                 and all(row.get("evaluation_config_sha256") == selection["evaluation_config_sha256"]
                         for row in scores),
                 f"{role}: development scores differ from the manifest or evaluation method")
        _require(all(dev.get(name) == value for name, value in recomputed.items()),
                 f"{role}: development selection differs from recomputed scores")
        _validate_dev_configuration(path.parent, dev_path, entry, dev, target_snapshot)
    return selection


def validate_target_evidence(full_evidence: Path, selected_evidence: Path, target: dict) -> None:
    """Require the exact selected rows from the bound full evidence file."""
    _require(file_sha256(full_evidence) == target["evidence_sha256"],
             "Target selection does not match the precomputed test evidence")
    conditions = set(target["selected_conditions"])
    original = [row for row in read_jsonl(full_evidence) if row["condition_id"] in conditions]
    expected = {row_key(row): row for row in original}
    actual = read_jsonl(selected_evidence)
    _require(len(actual) == len(original) == len(expected) == target["n_questions"] * len(conditions)
             and {row["condition_id"] for row in original} == conditions
             and {row_key(row): row for row in actual} == expected,
             "Target evidence must match the precomputed rows for the chosen conditions")


def snapshot(plan_path: Path, conditions_path: Path, manifests: dict[str, Path], experiments: list[str],
             *, generation_inputs: dict[str, Path] | None = None, generation_role: str | None = None,
             target_selection: Path | None = None, full_evidence: Path | None = None) -> dict:
    plan, conditions = load_json(plan_path), load_json(conditions_path)
    report = plan_report(plan, conditions, experiments)
    pending = report["pending_settings"]
    required_roles = report["required_manifest_roles"]
    if generation_inputs is not None:
        _require(len(experiments) == 1 and experiments[0] in GENERATION_SNAPSHOT_EXPERIMENTS
                 and set(generation_inputs) == {"questions", "evidence"},
                 "A generation snapshot requires one supported experiment, questions and evidence")
        if generation_role is None and len(required_roles) == 1:
            generation_role = required_roles[0]
        _require(generation_role in required_roles, "Specify which experiment manifest role the generation inputs belong to")
        _require(experiments != ["exp6"] or generation_role == "robust_eval",
                 "Exp6 generation uses robust_eval; quality_dev is for threshold calibration")
        pending = [item for item in pending if not item["field"].startswith("evaluation.")]
        if experiments == ["exp3"]:
            # Only the new text condition runs here; history outputs come from exp2.
            pending = [item for item in pending if not item["field"].startswith("history.")]
    target_generation = generation_inputs is not None and generation_role == "target_test"
    if target_generation:
        _require(target_selection is not None and full_evidence is not None,
                 "Target test generation snapshot requires --target-selection and --full-evidence")
    else:
        _require(target_selection is None and full_evidence is None,
                 "--target-selection and --full-evidence are only used for target_test generation")
    _require(not pending, "Settings are pending; run check and obtain the listed team inputs first")
    _require(set(manifests) == set(required_roles), "Bind exactly the selected experiments' required manifest roles")
    bound = {}
    groups: dict[tuple[str, str], set[str]] = {}
    for role, path in manifests.items():
        manifest = load_json(path)
        _require(isinstance(manifest, dict) and manifest.get("schema_version") == "m4.v1", "Expected M4 manifest")
        _require(manifest.get("classification") == "official", "Synthetic fixtures cannot freeze a formal configuration")
        if plan.get("benchmark_split") == "public_test":
            _require(manifest.get("source_split") == "public_test" and manifest.get("dataset_id") == PUBLIC_TEST_DATASETS[role],
                     "The public benchmark requires the official public_test manifest for this role")
        elif plan.get("benchmark_split") == "validation":
            _require(manifest.get("dataset_id") == PUBLIC_TEST_DATASETS[role]
                     and manifest.get("source_split", "validation") == "validation"
                     and file_sha256(path) == plan["validation_subset_manifest_sha256"],
                     "Validation Task 1 requires the same frozen course single_eval manifest")
        _require(not find_secret_keys(manifest), "Manifest must not contain credential fields")
        _require(not reference_fields(manifest), "Problem-side manifest must not contain reference answers")
        _require(isinstance(manifest.get("revision"), str) and bool(re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", manifest["revision"])), "Immutable dataset revision required")
        _require(isinstance(manifest.get("samples"), list) and bool(manifest["samples"]), "Manifest samples required")
        expected_split = "dev" if role in {"source_dev", "target_dev", "quality_dev"} else "eval"
        expected_domain = plan["cross_domain"].get("source_domain" if role == "source_dev" else "target_domain") if role in {"source_dev", "target_dev", "target_test"} else None
        seen = set()
        for sample in manifest["samples"]:
            _require(isinstance(sample, dict) and sample.get("split") == expected_split, "Manifest role and dev/eval split disagree")
            _require(expected_domain is None or sample.get("domain") == expected_domain, "Manifest domain does not match selected source/target domain")
            ident = sample.get("interaction_id")
            _require(isinstance(ident, str) and bool(ident) and ident not in seen, "Manifest IDs must be nonempty and unique")
            seen.add(ident)
            _require(isinstance(sample.get("session_id"), str) and bool(sample["session_id"]), "Manifest session_id required")
            clean = sample.get("images", {}).get("clean", {})
            _require(is_sha256(clean.get("image_sha256")), "Manifest clean image hash required")
            for key, value in (("id", ident), ("session", sample["session_id"]), ("image", clean["image_sha256"]), ("image_group", sample.get("image_group_id"))):
                if value:
                    groups.setdefault((key, value), set()).add(expected_split)
        bound[role] = {"filename": path.name, "file_sha256": file_sha256(path), "samples": len(manifest["samples"])}
    _require(all(len(splits) == 1 for splits in groups.values()), "Bound manifests leak IDs/sessions/images across dev and eval")
    if "exp6" in experiments:
        _require(bound["quality_dev"]["file_sha256"] == plan["adaptive"]["quality_dev_manifest_sha256"], "Adaptive thresholds were calibrated on a different dev manifest")
    result = {"schema_version": "m4.v1", "record_type": "configuration_snapshot",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "selected_experiments": experiments,
            "configuration_frozen": True, "data_and_run_acceptance_complete": False,
            "scope": "Binds settings and supplied manifest bytes only; use check_m4_artifacts on actual data, source requests and results before acceptance.",
            "plan": plan, "conditions": conditions,
            "plan_file_sha256": file_sha256(plan_path), "conditions_file_sha256": file_sha256(conditions_path),
            "plan_sha256": config_sha256(plan), "conditions_sha256": config_sha256(conditions), "manifests": bound}
    if generation_inputs is not None:
        result.update(record_type="generation_snapshot", configuration_frozen=False,
                      generation_frozen=True, scope="Binds generation settings, conditions and data. Evaluation remains separate.",
                      generation_manifest_role=generation_role,
                      generation_inputs={name: file_sha256(path) for name, path in generation_inputs.items()})
    if target_selection is not None:
        experiment = next(entry for entry in plan["experiments"] if entry["experiment_id"] == "exp5")
        selection = validate_target_selection(target_selection, result, experiment["conditions"],
                                              manifest_paths=manifests)
        target = selection["target_test"]
        validate_target_evidence(full_evidence, generation_inputs["evidence"], target)
        result.update(target_selection_sha256=file_sha256(target_selection),
                      target_full_evidence_sha256=target["evidence_sha256"],
                      target_selected_conditions=target["selected_conditions"])
    return result
