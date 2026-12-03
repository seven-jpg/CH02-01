#!/usr/bin/env python3
"""Score M4 course experiments or public test tasks with a resumable judge ledger."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import exclusive
from src.contracts.m4 import (
    ContractError, SCHEMA_VERSION, canonical_json, config_sha256, file_sha256, load_json, read_jsonl,
    query_sha256, row_key,
)
from src.evaluation.m4 import (
    COMMON, FIXED_FUSION, Handoff, SCORING_EXPERIMENTS, check_target_method, relative, score_domain, score_row,
    verify_scores,
)
from src.experiments.m4 import PUBLIC_TEST_TRACKS
from src.evaluation.score import Judge, load_tokenizer, local_settings, validate_config, write_new


OUTPUT_FILES = ("scores.jsonl", "judge_requests.jsonl")
PAID_IDENTITY = "paid_run_identity.json"
RECOVERY_HINT = "Rebuild offline with the same judge ledger and a fresh --output-dir"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=SCORING_EXPERIMENTS)
    for name in ("run-dir", "snapshot", "cache"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--data-root", type=Path, default=Path("data/processed/m4"))
    p.add_argument("--config", type=Path, default=Path("experiments/m3/evaluation_4096.json"))
    p.add_argument("--source-run-dir", type=Path)
    p.add_argument("--target-selection", type=Path, help="Frozen development choices for experiment 5 target_test")
    p.add_argument("--evidence", type=Path, help="Selected evidence file bound by the target_test snapshot")
    p.add_argument("--output-dir", type=Path, help="Defaults to E_evaluation in the run directory")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--allow-paid-api", action="store_true")
    p.add_argument("--max-api-requests", type=int, help="Cumulative cap for this shared ledger")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--retry-invalid", action="store_true",
                   help="Once per key, retry a previously received response with invalid format")
    p.add_argument("--finalize-incomplete", action="store_true",
                   help="Export remaining unresolved judge inputs as technical failures")
    return p


def source_scores(handoff, config, settings, tokenizer):
    source = handoff.source_run_dir / "E_evaluation"
    meta = load_json(source / "evaluation.json")
    digest = config_sha256(config)
    adaptive = handoff.experiment["experiment_id"] == "exp6"
    source_experiment = "exp4" if adaptive else "exp2"
    if (meta["experiment_id"] != source_experiment or meta["evaluation_config_sha256"] != digest
            or meta["source_generation_run_id"] != handoff.source_run_dir.name):
        raise ContractError("Source scores have a different experiment, run or evaluation method")
    for field in ("manifest", "questions", "answers"):
        if meta["inputs"][field]["sha256"] != handoff.hashes[field]:
            raise ContractError(f"Source scores use a different {field} file")
    source_fields = ("predictions", "requests", "evidence") if adaptive else (
        "predictions", "requests", "evidence", "summaries")
    for field in source_fields:
        if meta["inputs"][field]["sha256"] != handoff.hashes["source_" + field]:
            raise ContractError(f"Source scores use different {field}")
    for name in ("scores.jsonl", "judge_requests.jsonl"):
        if file_sha256(source / name) != meta["outputs_sha256"][name]:
            raise ContractError(f"Source scoring output hash mismatch: {name}")
    if adaptive:
        source_run = handoff.source_run_dir
        snapshot = source_run / "A_acceptance/generation_snapshot.json"
        source_handoff = Handoff(source_experiment, source_run, snapshot, handoff.paths["manifest"].parents[1])
        if meta["inputs"]["snapshot"]["sha256"] != source_handoff.hashes["snapshot"]:
            raise ContractError("Experiment 4 scores use a different generation snapshot")
        source_evidence = source_handoff.checker.rows["evidence"]
        for key, evidence in handoff.checker.rows["evidence"].items():
            fixed = source_evidence.get((FIXED_FUSION, *key[1:]))
            if fixed is None or evidence["candidates"] != fixed["candidates"]:
                raise ContractError("Experiment 6 candidate pools differ from experiment 4 fixed fusion")
        handoff.paths["source_snapshot"] = snapshot
        handoff.hashes["source_snapshot"] = source_handoff.hashes["snapshot"]
        prepared, source_pending = source_handoff.prepare(config, tokenizer)
    else:
        source_handoff = handoff
        predictions = {key: handoff.checker.rows["predictions"][key] for key in handoff.reuse}
        prepared, source_pending = handoff.prepare(config, tokenizer, predictions)
    original = read_jsonl(source / "scores.jsonl")
    indexed = {row_key(row): row for row in original}
    if len(indexed) != len(original):
        raise ContractError("Duplicate source score keys")
    source_judge = Judge(config, settings, source / "judge_requests.jsonl", "replay")
    verify_scores(source_handoff, indexed, prepared, digest, meta["run_id"], source_judge)
    for name in ("evaluation.json", "scores.jsonl", "judge_requests.jsonl"):
        path = source / name
        handoff.paths["source_" + name] = path
        handoff.hashes["source_" + name] = file_sha256(path)
    events = [event for event in source_judge.events if event.get("key") in source_pending]
    return {key: indexed[row_key(ref)] for key, ref in handoff.reuse.items()}, events


def reused_score_row(handoff, key, source, run_id):
    row = {**source, "run_id": run_id,
           "reused_from": {**handoff.reuse[key], "run_id": source["run_id"],
                           "source_generation_run_id": source["source_generation_run_id"]}}
    if handoff.experiment["experiment_id"] == "exp6":
        prediction = handoff.checker.rows["predictions"][key]
        row.update({field: prediction[field] for field in COMMON})
        row["source_generation_run_id"] = prediction["run_id"]
    return row


def emit(path, value, *, lines=False):
    if path.exists():
        current = read_jsonl(path) if lines else load_json(path)
        if canonical_json(current) != canonical_json(value):
            raise ContractError(f"Existing output differs: {path.name}")
    else:
        write_new(path, value, jsonl=lines)


def input_provenance(handoff, output):
    inputs = {}
    for name, path in handoff.paths.items():
        entry = {"sha256": handoff.hashes[name]}
        try:
            entry["path"] = relative(path, output)
        except ValueError:
            try:
                entry["path"] = relative(path, ROOT)
            except ValueError:
                raise ContractError(
                    "Inputs must share a volume with the output directory or repository"
                ) from None
            entry["path_base"] = "repository"
        inputs[name] = entry
    return inputs


def ledger_location_sha256(cache, output):
    try:
        location = "relative:" + relative(cache, output)
    except ValueError:
        # Windows cannot express a relative path across volumes.
        location = str(cache)
    return query_sha256(os.path.normcase(location))


def execute(args):
    if (args.allow_paid_api != (args.max_api_requests is not None)
            or (args.max_api_requests is not None and args.max_api_requests <= 0)):
        raise ContractError("Paid API requires --allow-paid-api and a positive cumulative --max-api-requests")
    if args.preflight and (args.allow_paid_api or args.finalize_incomplete):
        raise ContractError("Preflight is offline and writes no scores")
    config = load_json(args.config)
    validate_config(config)
    config_hash = config_sha256(config)
    settings = local_settings(config)
    tokenizer = load_tokenizer(settings)
    handoff = Handoff(args.experiment, args.run_dir, args.snapshot, args.data_root, args.source_run_dir,
                      target_selection=args.target_selection, evidence_path=args.evidence)
    check_target_method(handoff, config_hash)
    planned = handoff.plan["evaluation"]
    for plan_key, config_key in (("response_max_tokens", "response_max_tokens"),
                                 ("response_tokenizer", "response_tokenizer"),
                                 ("judge_provider", "judge_provider"), ("judge_model", "judge_model")):
        if planned.get(plan_key) not in (None, config[config_key]):
            raise ContractError(f"Judge method differs from the plan for {plan_key}")
    if planned.get("judge_config_sha256") not in (None, config_hash):
        raise ContractError("Judge method differs from the planned evaluation config hash")
    prepared, pending = handoff.prepare(config, tokenizer)
    original, source_events = {}, []
    if handoff.reuse and (not args.preflight or args.experiment == "exp6"):
        original, source_events = source_scores(handoff, config, settings, tokenizer)
    source_results = {}
    if args.experiment == "exp6":
        source_results = {event["key"]: event for event in source_events
                          if event.get("key") in pending and event.get("event") == "completed"}
    output = (args.output_dir or args.run_dir / "E_evaluation").resolve()
    cache = args.cache.resolve()
    output_lock = (output / "evaluation.lock").resolve()
    identity_path = output / PAID_IDENTITY
    cache_lock = cache.with_name(cache.name + ".lock").resolve()
    inputs = input_provenance(handoff, output) if not args.preflight else {}
    protected = {path.resolve() for path in handoff.paths.values()}
    protected.update((args.config.resolve(), (ROOT / ".env").resolve(),
                      (ROOT / settings["RESPONSE_TOKENIZER_PATH"]).resolve()))
    if not args.preflight and (output_lock in protected or output_lock == cache):
        raise ContractError("The output lock must be separate from the evaluation inputs and judge ledger")
    if args.allow_paid_api:
        published_audit = (cache.name == "judge_requests.jsonl"
                           and (cache.parent / "evaluation.json").is_file())
        if (cache.parent == output or cache in protected or published_audit
                or cache_lock in protected or cache_lock == output_lock
                or identity_path.resolve() in (cache, cache_lock)):
            raise ContractError("Use a local judge ledger separate from the handoff files and output directory")
    with ExitStack() as locks:
        existing = set()
        published = False
        metadata_path = output / "evaluation.json"
        if not args.preflight:
            locks.enter_context(exclusive(output_lock))
            existing = {name for name in OUTPUT_FILES if (output / name).exists()}
            published = metadata_path.exists()
            if published:
                if args.allow_paid_api:
                    raise ContractError(f"Paid calls require a run without an existing evaluation.json. {RECOVERY_HINT}")
                if existing != set(OUTPUT_FILES):
                    raise ContractError(f"The published evaluation is missing scoring files. {RECOVERY_HINT}")
        if args.allow_paid_api:
            locks.enter_context(exclusive(cache_lock))
            identity = {
                "experiment_id": args.experiment, "source_generation_run_id": handoff.generation_run_id,
                "evaluation_config_sha256": config_hash, "input_sha256": handoff.hashes,
                "ledger_location_sha256": ledger_location_sha256(cache, output),
            }
            if identity_path.exists():
                if load_json(identity_path) != identity:
                    raise ContractError("Paid resume requires the original judge ledger and evaluation inputs")
                if not cache.is_file():
                    raise ContractError("The original judge ledger is missing; restore it before paid resume")
        recovering = bool(existing) and not published
        can_pay = args.allow_paid_api and not recovering
        judge = Judge(config, settings, cache, "m4-exp1-3", allow_paid=can_pay,
                      max_requests=args.max_api_requests)
        if args.allow_paid_api and any(
            event.get("run_id") != judge.run_id or event.get("evaluation_config_sha256") != config_hash
            for event in judge.events
        ):
            raise ContractError("The paid ledger must belong to this M4 evaluation and method")
        local_results = {key: judge.cached(key, retry_invalid=args.retry_invalid) for key in pending}
        inherited = {key: result for key, result in source_results.items()
                     if "verdict" not in (local_results[key] or {})}
        eligible = [key for key, result in local_results.items() if result is None and key not in inherited]
        rules = Counter(item[2] for item in prepared.values())
        preflight = {"experiment": args.experiment, "predictions": len(prepared),
                     "reused_score_rows": len(handoff.reuse), "scoring_methods": dict(rules),
                     "unique_judge_inputs": len(pending), "new_requests_needed": len(eligible),
                     "cached_successes": len(inherited) + sum("verdict" in (result or {})
                                                              for result in local_results.values()),
                     "requests_started_in_ledger": judge.used}
        if args.experiment in PUBLIC_TEST_TRACKS:
            preflight["missing_reference_ids"] = sorted(handoff.checker.missing_references)
        print(json.dumps(preflight, ensure_ascii=False), flush=True)
        if args.preflight:
            return 0
        to_send = eligible[:max(args.max_api_requests - judge.used, 0)] if can_pay else []
        if to_send:
            if not identity_path.exists():
                if not cache.exists():
                    write_new(cache, [], jsonl=True)
                write_new(identity_path, identity)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(
                    lambda key: judge.evaluate(key, pending[key], retry_invalid=args.retry_invalid,
                                               continue_on_invalid=True),
                    to_send,
                ):
                    pass
        results = {key: inherited.get(key) or judge.cached(key) for key in pending}
        unresolved = sum("verdict" not in (result or {}) for result in results.values())
        print(json.dumps({"requests_started_in_ledger": judge.used, "unresolved_judge_inputs": unresolved,
                          "stopped_after_request_error": judge.stopped}), flush=True)
        if unresolved and not args.finalize_incomplete:
            if recovering:
                raise ContractError(f"Partial export has unresolved judge inputs. {RECOVERY_HINT}")
            return 2
        run_id = f"e-{handoff.generation_run_id}-{config['max_tokens']}-v1"
        rows = {}
        for key, item in prepared.items():
            prediction = handoff.new_predictions[key]
            rows[key] = score_row(prediction, item, config_hash, run_id, results.get(item[3]),
                                  domain=score_domain(handoff, prediction))
        for key, row in original.items():
            rows[key] = reused_score_row(handoff, key, row, run_id)
        checker = handoff.checker
        checker.rows["scores"] = rows
        checker.check_scores()
        events = [event for event in judge.events if event.get("key") in pending]
        # A new request can use the same judge key as a source request.
        source_records = {canonical_json(event) for event in source_events}
        own_events = [event for event in events if canonical_json(event) not in source_records]
        attempts = [event for event in own_events if event["event"] == "started"]
        terminal = [event for event in own_events if event["event"] in ("completed", "failed")]
        tokens = [event.get("usage", {}).get("total_tokens") if event.get("usage") else None
                  for event in terminal]
        audited = {canonical_json(event) for event in events}
        inherited_events = [event for event in source_events if event.get("key") in inherited
                            and canonical_json(event) not in audited]
        payloads = {"scores.jsonl": [rows[key] for key in sorted(rows)],
                    "judge_requests.jsonl": events + inherited_events}
        # Verify every surviving file before creating any missing files.
        for name in OUTPUT_FILES:
            if name in existing:
                try:
                    emit(output / name, payloads[name], lines=True)
                except ContractError as exc:
                    raise ContractError(f"Cannot verify existing {name}. {RECOVERY_HINT}") from exc
        for name in OUTPUT_FILES:
            if name not in existing:
                write_new(output / name, payloads[name], jsonl=True)
        meta = {
            "schema_version": SCHEMA_VERSION, "experiment_id": args.experiment, "run_id": run_id,
            "source_generation_run_id": handoff.generation_run_id, "evaluation_config_sha256": config_hash,
            "evaluation_config": config,
            "runtime_versions": {name: version(name) for name in ("tokenizers", "openai", "python-dotenv")},
            "source_code_sha256": {name: file_sha256(ROOT / name) for name in
                                   ("scripts/evaluate_m4.py", "scripts/evaluate.py", "src/contracts/m4.py",
                                    "src/evaluation/m4.py", "src/evaluation/score.py", "src/retrieval/fusion.py")},
            "inputs": inputs,
            "outputs_sha256": {name: file_sha256(output / name) for name in OUTPUT_FILES},
            "counts": {"expected": len(rows), "reused": len(original),
                       "scoring_status": dict(Counter(row["status"] for row in rows.values()))},
            "judge_usage": {"new_attempts": len(attempts),
                            "completed_responses": sum(event["event"] == "completed" for event in terminal),
                            "failed_responses": sum(event["event"] == "failed" for event in terminal),
                            "responses_with_known_tokens": sum(value is not None for value in tokens),
                            "known_total_tokens": sum(value for value in tokens if value is not None)},
        }
        if args.experiment in PUBLIC_TEST_TRACKS:
            meta["counts"]["missing_reference_ids"] = sorted(checker.missing_references)
        # Publish the completion marker only once scores and their audit are present.
        try:
            emit(metadata_path, meta)
        except ContractError as exc:
            raise ContractError(f"Cannot verify existing evaluation.json. {RECOVERY_HINT}") from exc
        return 2 if any(row["status"] in ("error", "blocked") for row in rows.values()) else 0


def main():
    try:
        return execute(parser().parse_args())
    except (ContractError, OSError, KeyError, TypeError, ValueError, StopIteration) as exc:
        print(f"Evaluation stopped: {exc if isinstance(exc, ContractError) else type(exc).__name__}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
