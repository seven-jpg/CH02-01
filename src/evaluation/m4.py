"""Bind M4 handoffs and score the original predictions with the M3 text rubric."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path

from scripts.check_m4_artifacts import Checker, parser as checker_parser
from src.contracts.m4 import (
    ContractError, SCHEMA_VERSION, config_sha256, file_sha256, find_secret_keys,
    load_json, query_sha256, read_jsonl, row_key,
)
from src.evaluation.score import cache_key, deterministic, messages, truncate
from src.experiments.m4 import (
    COURSE_EXPERIMENTS, PUBLIC_TEST_TRACKS, VALIDATION_TRACKS, validate_target_evidence, validate_target_selection,
)
from src.retrieval.fusion import FusionError, adaptive_quality_payload


COMMON = ("schema_version", "condition_id", "interaction_id", "image_variant",
          "manifest_sha256", "session_id", "turn_index", "split")
POINTS = {"CORRECT": 1, "WRONG": -1, "MISSING": 0}
SCORING_EXPERIMENTS = (*COURSE_EXPERIMENTS, *PUBLIC_TEST_TRACKS, *VALIDATION_TRACKS)
DOMAIN_ROLES = ("source_dev", "target_dev", "target_test")
FIXED_FUSION = "vision_fusion_none"
ADAPTIVE_FUSION = "vision_adaptive_none"


def relative(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def stage_paths(run_dir):
    return {
        "evidence": run_dir / "C_retrieval/evidence.jsonl",
        "requests": run_dir / "D_generation/requests.jsonl",
        "predictions": run_dir / "D_generation/predictions.jsonl",
    }


class Handoff:
    def __init__(self, experiment, run_dir, snapshot_path, data_root, source_run_dir=None, *,
                 target_selection=None, evidence_path=None):
        snapshot = load_json(snapshot_path)
        self.plan, conditions = snapshot["plan"], snapshot["conditions"]
        if (find_secret_keys(snapshot) or snapshot.get("record_type") != "generation_snapshot"
                or snapshot.get("generation_frozen") is not True
                or snapshot.get("selected_experiments") != [experiment]
                or snapshot.get("plan_sha256") != config_sha256(self.plan)
                or snapshot.get("conditions_sha256") != config_sha256(conditions)):
            raise ContractError("Generation snapshot does not bind this experiment")
        self.experiment = next(entry for entry in self.plan["experiments"]
                               if entry["experiment_id"] == experiment)
        roles = self.experiment["manifest_roles"]
        role = snapshot.get("generation_manifest_role") or (roles[0] if len(roles) == 1 else None)
        if role not in roles:
            raise ContractError("Generation snapshot must identify this run's manifest role")
        self.role = role
        data = data_root / role
        self.paths = {**stage_paths(run_dir), "snapshot": snapshot_path,
                      "manifest": data / "manifest.json", "questions": data / "questions.jsonl",
                      "answers": data / "answers.jsonl"}
        self.target_selection = None
        if role == "target_test":
            self._bind_test_selection(snapshot, target_selection, evidence_path, data_root)
        elif target_selection is not None or evidence_path is not None:
            raise ContractError("Selected evidence and development choices are only used for target_test")
        self.hashes = {name: file_sha256(path) for name, path in self.paths.items()}
        if (snapshot["manifests"][role]["file_sha256"] != self.hashes["manifest"]
                or any(snapshot["generation_inputs"][name] != self.hashes[name]
                       for name in ("questions", "evidence"))):
            raise ContractError("Snapshot does not match the manifest, questions or evidence")
        self.run_dir = run_dir
        args = checker_parser().parse_args([
            "--conditions", str(snapshot_path), "--image-root", str(data_root),
            *[value for name in ("manifest", "questions", "answers", "evidence", "requests", "predictions")
              for value in ("--" + name, str(self.paths[name]))],
        ])
        args.variant = self.experiment["variants"]
        args.condition = self.experiment.get("new_conditions", self.experiment["conditions"])
        args.allow_missing_public_references = experiment in PUBLIC_TEST_TRACKS
        if experiment == "exp6":
            quality_dev = data_root / "quality_dev/manifest.json"
            quality_dev_hash = file_sha256(quality_dev)
            if (role != "robust_eval" or quality_dev_hash != snapshot["manifests"]["quality_dev"]["file_sha256"]
                    or quality_dev_hash != self.plan["adaptive"]["quality_dev_manifest_sha256"]):
                raise ContractError("Experiment 6 must bind the robust evaluation and quality dev manifests")
            args.other_manifest = [quality_dev]
            self.paths["quality_dev_manifest"] = quality_dev
            self.hashes["quality_dev_manifest"] = quality_dev_hash
        self.checker = checker = Checker(args)
        checker.initialize(conditions_config=conditions)
        checker.plan = self.plan
        if checker.manifest["classification"] != "official":
            raise ContractError("M4 formal scoring requires the official manifest")
        for kind in ("evidence", "requests", "predictions"):
            checker.rows[kind] = checker.read_stage(kind)
        run_ids = {row["run_id"] for kind in ("requests", "predictions")
                   for row in checker.rows[kind].values()}
        if len(run_ids) != 1 or (experiment != "exp5" and run_ids != {run_dir.name}):
            raise ContractError("Requests and predictions must bind the same generation run")
        self.generation_run_id, = run_ids
        self.new_predictions = dict(checker.rows["predictions"])
        self.reuse = {}
        self.summaries = {}
        self.source_run_dir = source_run_dir
        if experiment in ("exp2", "public_task3"):
            self._read_summaries(run_dir / "D_generation/summaries.jsonl")
        elif experiment == "exp3":
            if source_run_dir is None:
                raise ContractError("Experiment 3 requires --source-run-dir for experiment 2")
            self._load_reuse(conditions)
        elif experiment == "exp6":
            self._load_adaptive_reuse(data / "quality.jsonl")
        checker.check_evidence()
        checker.check_requests_predictions()
        checker.check_reuse()
        self.answers = {row["interaction_id"]: row["answer"] for row in read_jsonl(self.paths["answers"])}

    def _load_adaptive_reuse(self, quality_path):
        source = self.source_run_dir
        if source is None:
            raise ContractError("Experiment 6 requires --source-run-dir for experiment 4")
        checker = self.checker
        for kind, path in stage_paths(source).items():
            self.paths["source_" + kind] = path
            self.hashes["source_" + kind] = file_sha256(path)
        checker.args.reuse_requests = [self.paths["source_requests"]]
        checker.args.reuse_predictions = [self.paths["source_predictions"]]

        quality_rows = read_jsonl(quality_path)
        quality = {(row["interaction_id"], row["image_variant"]): row for row in quality_rows}
        if len(quality) != len(quality_rows) or not quality.keys() <= {key[1:] for key in checker.expected}:
            raise ContractError("Experiment 6 quality records must use unique expected question and image keys")
        self.paths["quality"] = quality_path
        self.hashes["quality"] = file_sha256(quality_path)

        for key, prediction in checker.rows["predictions"].items():
            if key[0] == ADAPTIVE_FUSION:
                measured = quality.get(key[1:])
                evidence = checker.rows["evidence"][key]
                image_sha = checker.samples[key[1]]["images"][key[2]]["image_sha256"]
                try:
                    expected_quality = adaptive_quality_payload(measured, image_sha)
                except FusionError as exc:
                    raise ContractError(str(exc)) from exc
                if evidence.get("quality") != expected_quality:
                    raise ContractError("Adaptive evidence quality differs from the normalized measurement")
                if expected_quality["status"] == "error":
                    checker.check_evidence_budget(key, evidence, checker.conditions[key[0]])
            ref = prediction.get("reused_from")
            if ref is None and key[0] == ADAPTIVE_FUSION:
                continue
            if (not isinstance(ref, dict) or ref.get("run_id") != source.name
                    or row_key(ref) != (FIXED_FUSION, *key[1:])):
                raise ContractError("Experiment 6 reuse must refer to the matching fixed-fusion prediction")
            self.reuse[key] = ref
            del self.new_predictions[key]

    def _bind_test_selection(self, snapshot, selection_path, selected_evidence, data_root):
        if selection_path is None:
            raise ContractError("Target test requires the frozen development choices")
        if snapshot.get("target_selection_sha256") != file_sha256(selection_path):
            raise ContractError("Target selection handoff does not match the frozen snapshot")
        full_evidence = self.paths["evidence"]
        allowed = self.experiment["conditions"]
        dev_manifests = {role: data_root / role / "manifest.json" for role in ("source_dev", "target_dev")}
        selection = validate_target_selection(selection_path, snapshot, allowed,
                                              manifest_paths=dev_manifests)
        target = selection["target_test"]
        if snapshot.get("target_selected_conditions", target["selected_conditions"]) != target["selected_conditions"]:
            raise ContractError("Frozen target test conditions differ from the development choices")
        if snapshot.get("target_full_evidence_sha256") != target["evidence_sha256"]:
            raise ContractError("Target test snapshot does not bind the precomputed evidence")
        selected_evidence = selected_evidence or full_evidence
        validate_target_evidence(full_evidence, selected_evidence, target)
        self.experiment = {**self.experiment, "conditions": [name for name in allowed
                                                           if name in target["selected_conditions"]]}
        self.paths.update(target_selection=selection_path, full_evidence=full_evidence, evidence=selected_evidence)
        self.target_selection = selection

    def _read_summaries(self, path):
        self.paths["summaries"] = path
        self.hashes["summaries"] = file_sha256(path)
        checker = self.checker
        for row in checker.read(path, lines=True):
            checker.common(row, "requests")
            key = row_key(row)
            request = checker.rows["requests"][key]
            history = request.get("history_audit") or {}
            state = row.get("summary_state") or {}
            if (key in self.summaries or key[0] != "vision_fusion_summary" or row["turn_index"] == 0
                    or row["run_id"] != request["run_id"]
                    or row["generation_config_sha256"] != request["generation_config_sha256"]
                    or row["status"] not in ("ok", "error", "blocked")):
                raise ContractError("Summary usage row does not match its generation turn")
            if row["status"] == request["status"] == "ok" and any(
                state.get(field) != history.get(field) or state.get(field) is None
                for field in ("summary_request_sha256", "summary_sha256", "source_sha256")
            ):
                raise ContractError("Summary does not match the actual generation history")
            if row["status"] != "ok" and request["status"] == "ok":
                raise ContractError("Successful summary-history turn has a failed summary")
            self.summaries[key] = row
        expected = {key for key, row in checker.rows["requests"].items()
                    if key[0] == "vision_fusion_summary" and row["turn_index"] > 0 and row["status"] == "ok"}
        if not expected <= self.summaries.keys():
            raise ContractError("Missing summary call logs for successful later turns")

    def _load_reuse(self, conditions):
        checker = self.checker
        source = self.source_run_dir
        path = self.run_dir / "D_generation/reuse_map.json"
        self.paths["reuse_map"] = path
        self.hashes["reuse_map"] = file_sha256(path)
        mapping = load_json(path)
        if (find_secret_keys(mapping) or mapping.get("schema_version") != SCHEMA_VERSION
                or mapping.get("experiment_id") != "exp3"
                or mapping.get("manifest_sha256") != checker.manifest_hash
                or mapping.get("run_id") != self.run_dir.name or mapping.get("source_experiment") != "exp2"
                or mapping.get("source_run_id") != source.name):
            raise ContractError("Experiment 3 reuse map has a different manifest or run")
        source_files = stage_paths(source)
        for prefix, paths in (("new", stage_paths(self.run_dir)), ("source", {
                **source_files, "summaries": source / "D_generation/summaries.jsonl"})):
            for kind, artifact in paths.items():
                name = f"{prefix}_{kind}"
                digest = file_sha256(artifact)
                if (kind != "evidence" and mapping[name]["sha256"] != digest):
                    raise ContractError(f"Reuse map byte hash mismatch for {name}")
                if prefix == "source":
                    self.paths[name], self.hashes[name] = artifact, digest
        # Read the source as a separate condition scope before comparing all five groups.
        selected = self.experiment["conditions"]
        source_conditions = [name for name in selected if name not in checker.conditions]
        definitions = {row["condition_id"]: row for row in conditions["conditions"]}
        checker.conditions.update({name: definitions[name] for name in source_conditions})
        new_expected = checker.expected
        checker.expected = {(name, ident, variant) for name in source_conditions
                            for _, ident, variant in new_expected}
        for kind, artifact in source_files.items():
            setattr(checker.args, kind, artifact)
            rows = checker.read_stage(kind)
            if kind != "evidence" and {row["run_id"] for row in rows.values()} != {source.name}:
                raise ContractError(f"Reused {kind} run ID differs from source")
            checker.rows[kind].update(rows)
        for row in mapping["rows"]:
            key = row_key(row)
            ref = row["reused_from"]
            if (key in self.reuse or key not in checker.expected
                    or row_key(ref) != key or ref["run_id"] != source.name
                    or row["request_sha256"] != checker.rows["requests"][key]["request_sha256"]):
                raise ContractError("Reuse row does not match the original request and condition key")
            self.reuse[key] = ref
        if self.reuse.keys() != checker.expected:
            raise ContractError("Experiment 3 reuse map is incomplete")
        if mapping["coverage"] != {
            "new_conditions": dict(Counter(key[0] for key in new_expected)),
            "reused_conditions": dict(Counter(key[0] for key in checker.expected)),
            "total": len(new_expected) + len(checker.expected),
        }:
            raise ContractError("Reuse map coverage does not match its verified condition keys")
        checker.expected |= new_expected
        self._read_summaries(source / "D_generation/summaries.jsonl")

    def prepare(self, config, tokenizer, predictions=None):
        predictions = self.new_predictions if predictions is None else predictions
        ok = {key: row["prediction"] for key, row in predictions.items() if row["status"] == "ok"}
        texts = dict(zip(ok, truncate(tokenizer, list(ok.values()))))
        prepared = {}
        pending = {}
        for key, prediction in predictions.items():
            text = texts.get(key)
            ident = prediction["interaction_id"]
            verdict, method, judge_key = None, "unscored", None
            if prediction["status"] == "ok" and ident in self.checker.missing_references:
                method = "reference_missing"
            elif prediction["status"] == "ok":
                query = self.checker.questions[ident]["query"]
                truth = self.answers[ident]
                direct = deterministic(text, truth)
                if direct:
                    verdict, method = direct
                else:
                    method = "llm"
                    judge_key = cache_key(self.checker.manifest_hash, ident, query, truth, text, config)
                    if judge_key not in pending:
                        pending[judge_key] = messages(config, query, truth, text)
            prepared[key] = (text, verdict, method, judge_key)
        return prepared, pending


def score_row(prediction, prepared, config_hash, run_id, result, *, domain=None):
    text, verdict, method, key = prepared
    row = {field: prediction[field] for field in COMMON}
    error = prediction.get("error_code")
    status = prediction["status"]
    if method == "reference_missing":
        status, error = "unscored", "reference_missing"
    elif key is not None:
        if result and result.get("verdict"):
            verdict = result["verdict"]
        else:
            status, error = "error", (result or {}).get("error_code", "judge_result_missing")
    row.update(run_id=run_id, source_generation_run_id=prediction["run_id"], status=status,
               verdict=verdict, score=POINTS.get(verdict), error_code=error,
               prediction_sha256=query_sha256(prediction["prediction"]) if text is not None else None,
               request_sha256=prediction["request_sha256"], evaluation_config_sha256=config_hash,
               agent_response_scored=text, scoring_method=method, judge_key=key,
               judge_reason=(result or {}).get("content") if verdict and key else None)
    if domain is not None:
        row["domain"] = domain
    return row


def score_domain(handoff, prediction):
    if handoff.role in DOMAIN_ROLES:
        return handoff.checker.samples[prediction["interaction_id"]]["domain"]
    return None


def check_target_method(handoff, config_hash):
    if handoff.target_selection and handoff.target_selection["evaluation_config_sha256"] != config_hash:
        raise ContractError("Target test must use the development scoring method")


def verify_scores(handoff, scores, prepared, config_hash, run_id, judge):
    if scores.keys() != prepared.keys():
        raise ContractError("Score keys do not cover their source predictions")
    for key, row in scores.items():
        item = prepared[key]
        result = judge.cached(item[3]) if item[3] else None
        prediction = handoff.checker.rows["predictions"][key]
        expected = score_row(prediction, item, config_hash, run_id, result,
                             domain=score_domain(handoff, prediction))
        if row != expected:
            raise ContractError("Saved score differs from the original prediction, rules or judge audit")
