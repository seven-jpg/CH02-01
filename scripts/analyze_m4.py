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
from src.evaluation.m4 import Handoff, verify_scores
from src.evaluation.m4_analysis import summarize
from src.evaluation.m4_plots import render
from src.evaluation.score import Judge, load_tokenizer, local_settings, validate_config, write_new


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


def execute(args):
    output = args.output_dir or args.run_dir / "E_evaluation"
    meta = load_json(output / "evaluation.json")
    config = meta["evaluation_config"]
    validate_config(config)
    config_hash = config_sha256(config)
    if (meta["evaluation_config_sha256"] != config_hash or meta["experiment_id"] != args.experiment
            or meta["source_generation_run_id"] != args.run_dir.name):
        raise ContractError("Score metadata does not match the evaluation selected")
    handoff = Handoff(args.experiment, args.run_dir, args.snapshot, args.data_root, args.source_run_dir)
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
    if not args.no_plot:
        comparison_plot(analysis, output, args.plot_output)
    print(json.dumps({"experiment": args.experiment, "verified_scores": len(scores),
                      "reused_scores": len(original), "technical_failures": len(analysis["failures"])}))
    return 2 if analysis["failures"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("exp1", "exp2", "exp3"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/m4"))
    parser.add_argument("--source-run-dir", type=Path)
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
