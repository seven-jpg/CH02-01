#!/usr/bin/env python3
"""Verify and summarize M4 scores, including the experiment 3 reuse audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_m4 import emit, source_scores
from src.contracts.m4 import ContractError, config_sha256, file_sha256, load_json, object_sha256, read_jsonl, row_key
from src.evaluation.m4 import Handoff, SCORING_EXPERIMENTS, check_target_method, verify_scores
from src.evaluation.m4_analysis import compare_session_truthfulness, paired, summarize
from src.evaluation.m4_plots import render
from src.evaluation.score import Judge, load_tokenizer, local_settings, validate_config, write_new
from src.experiments.m4 import select_dev_condition


def local_plot(analysis, path, *, new=False):
    audit = path.with_name(path.name + ".sha256.json")
    analysis_hash = object_sha256(analysis)
    if path.exists() or audit.exists():
        if new:
            raise ContractError("Choose a new --plot-output path; a PNG or its hash record already exists")
        try:
            hashes = {"png_sha256": file_sha256(path), "analysis_sha256": analysis_hash}
            if load_json(audit) == hashes:
                return
        except (ContractError, OSError):
            pass
        raise ContractError("Local comparison PNG or its hash record is missing or differs; redraw with a new --plot-output")
    render(analysis, path)
    write_new(audit, {"png_sha256": file_sha256(path), "analysis_sha256": analysis_hash})


def comparison_plot(analysis, output, redraw):
    path = output / "comparison.png"
    report = ROOT / "results/m4/checks/E_exp1-3_scoring.json"
    if report.is_file():
        for experiment in load_json(report)["experiments"]:
            artifact = experiment["artifacts"]["comparison.png"]
            if (report.parent.parent / artifact["path"]).resolve() == path.resolve():
                if not path.is_file() or file_sha256(path) != artifact["sha256"]:
                    raise ContractError("Published comparison.png does not match its acceptance record")
                if redraw is None:
                    return
                break
    local_plot(analysis, redraw or path, new=redraw is not None)


def compare_baseline(output, handoff, scores, config_hash, baseline):
    old = baseline / "E_evaluation"
    meta = load_json(old / "evaluation.json")
    score_hash = file_sha256(old / "scores.jsonl")
    if (meta["experiment_id"] != handoff.experiment["experiment_id"]
            or meta["source_generation_run_id"] != baseline.name
            or meta["evaluation_config_sha256"] != config_hash
            or meta["outputs_sha256"]["scores.jsonl"] != score_hash
            or any(meta["inputs"][name]["sha256"] != handoff.hashes[name]
                   for name in ("manifest", "questions", "answers"))):
        raise ContractError("Baseline must use the same questions, answers and scoring method")
    original = read_jsonl(old / "scores.jsonl")
    if {row_key(row) for row in original} != {row_key(row) for row in scores}:
        raise ContractError("Baseline and final scores must cover the same conditions and question keys")
    comparisons = {}
    for condition in handoff.experiment["conditions"]:
        before = [row for row in original if row["condition_id"] == condition]
        after = [row for row in scores if row["condition_id"] == condition]
        comparisons[condition] = {"all": paired(before, after)}
        if handoff.experiment["experiment_id"] in ("exp2", "exp3"):
            comparisons[condition]["turns_2_plus"] = paired(
                [row for row in before if row["turn_index"] > 0],
                [row for row in after if row["turn_index"] > 0],
            )
    emit(output / "retrieval_comparison.json", {
        "baseline_generation_run_id": baseline.name,
        "final_generation_run_id": handoff.generation_run_id,
        "baseline_scores_sha256": score_hash,
        "final_scores_sha256": file_sha256(output / "scores.jsonl"),
        "evaluation_config_sha256": config_hash,
        "by_condition": comparisons,
    })


def execute(args):
    output = args.output_dir or args.run_dir / "E_evaluation"
    meta = load_json(output / "evaluation.json")
    config = meta["evaluation_config"]
    validate_config(config)
    config_hash = config_sha256(config)
    handoff = Handoff(args.experiment, args.run_dir, args.snapshot, args.data_root, args.source_run_dir,
                      target_selection=args.target_selection, evidence_path=args.evidence)
    check_target_method(handoff, config_hash)
    if (meta["evaluation_config_sha256"] != config_hash or meta["experiment_id"] != args.experiment
            or meta["source_generation_run_id"] != handoff.generation_run_id):
        raise ContractError("Score metadata does not match the evaluation selected")
    settings = local_settings(config)
    tokenizer = load_tokenizer(settings)
    original = {}
    if handoff.reuse:
        original, _ = source_scores(handoff, config, settings, tokenizer)
    for name, digest in handoff.hashes.items():
        if meta["inputs"][name]["sha256"] != digest:
            raise ContractError(f"Analysis input differs from scoring input: {name}")
    for name in ("scores.jsonl", "judge_requests.jsonl"):
        if meta["outputs_sha256"][name] != file_sha256(output / name):
            raise ContractError(f"Scoring output hash mismatch: {name}")
    scores = read_jsonl(output / "scores.jsonl")
    indexed = {row_key(row): row for row in scores}
    if len(scores) != len(indexed) or indexed.keys() != handoff.checker.expected:
        raise ContractError("Analysis requires one score per condition, question and variant")
    prepared, _ = handoff.prepare(config, tokenizer)
    verify_scores(handoff, {key: indexed[key] for key in prepared}, prepared, config_hash, meta["run_id"],
                  Judge(config, settings, output / "judge_requests.jsonl", "replay"))
    for key, row in original.items():
        expected = {**row, "run_id": meta["run_id"],
                    "reused_from": {**handoff.reuse[key], "run_id": row["run_id"],
                                    "source_generation_run_id": row["source_generation_run_id"]}}
        if indexed[key] != expected:
            raise ContractError("Reused score differs from the verified experiment 2 score")
    handoff.checker.rows["scores"] = indexed
    handoff.checker.check_scores()
    analysis, sessions = summarize(handoff, scores)
    analysis["evaluation_config_sha256"] = config_hash
    analysis["scores_file_sha256"] = file_sha256(output / "scores.jsonl")
    emit(output / "analysis.json", analysis)
    if sessions:
        emit(output / "sessions.jsonl", sessions, lines=True)
        comparison = compare_session_truthfulness(indexed, sessions, analysis["sessions"]["all"]["pairs"])
        comparison.update(experiment_id=args.experiment, source_generation_run_id=handoff.generation_run_id,
                          scores_file_sha256=analysis["scores_file_sha256"],
                          evaluation_config_sha256=config_hash)
        emit(output / "session_comparison.json", comparison)
    if args.baseline_run_dir is not None:
        compare_baseline(output, handoff, scores, config_hash, args.baseline_run_dir)
    if args.experiment == "exp5" and handoff.role in ("source_dev", "target_dev") and not analysis["failures"]:
        selection = select_dev_condition(scores, expected_ids=list(handoff.checker.samples))
        selection.update(manifest_role=handoff.role, scores_file_sha256=analysis["scores_file_sha256"],
                         evaluation_config_sha256=config_hash, source_generation_run_id=handoff.generation_run_id)
        emit(output / "domain_selection.json", selection)
    if not args.no_plot:
        comparison_plot(analysis, output, args.plot_output)
    print(json.dumps({"experiment": args.experiment, "verified_scores": len(scores),
                      "reused_scores": len(original), "technical_failures": len(analysis["failures"])}))
    return 2 if analysis["failures"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=SCORING_EXPERIMENTS)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/m4"))
    parser.add_argument("--source-run-dir", type=Path)
    parser.add_argument("--target-selection", type=Path, help="Frozen development choices for experiment 5 target_test")
    parser.add_argument("--evidence", type=Path, help="Selected evidence file bound by the target_test snapshot")
    parser.add_argument("--baseline-run-dir", type=Path, help="Compare scored rows with an earlier retrieval run")
    parser.add_argument("--output-dir", type=Path)
    plot = parser.add_mutually_exclusive_group()
    plot.add_argument("--no-plot", action="store_true", help="Only verify scores and statistics")
    plot.add_argument("--plot-output", type=Path, help="Draw a comparison PNG at a new path")
    try:
        return execute(parser.parse_args())
    except (ContractError, OSError, KeyError, TypeError, ValueError, ImportError, StopIteration) as exc:
        print(f"Analysis stopped: {exc if isinstance(exc, ContractError) else type(exc).__name__}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
