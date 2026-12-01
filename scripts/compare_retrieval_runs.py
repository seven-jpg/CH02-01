#!/usr/bin/env python3
"""Compare completed M4 baseline and final runs on exactly the same scored rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contracts.m4 import (ContractError, config_sha256, file_sha256, is_sha256,
                              load_json, read_jsonl, row_key)
from src.evaluation.m4_analysis import paired
from src.evaluation.score import write_new


POINTS = {"CORRECT": 1, "WRONG": -1, "MISSING": 0}


def read_completed(directory: Path):
    meta = load_json(directory / "evaluation.json")
    manifest = meta["inputs"]["manifest"]["sha256"]
    config_hash = meta["evaluation_config_sha256"]
    if (meta.get("schema_version") != "m4.v1" or not is_sha256(manifest)
            or config_sha256(meta["evaluation_config"]) != config_hash):
        raise ContractError(f"{directory}: invalid manifest or judge configuration")
    scores_path = directory / "scores.jsonl"
    digest = file_sha256(scores_path)
    # Exp3's inputs also cite exp2's source_scores.jsonl. Only the output digest
    # here covers the complete five-condition scores file being compared.
    output_hashes = meta.get("outputs_sha256", {})
    if "scores.jsonl" in output_hashes and output_hashes["scores.jsonl"] != digest:
        raise ContractError(f"{directory}: scores.jsonl differs from evaluation.json")
    analysis_path = directory / "analysis.json"
    if analysis_path.is_file():
        analysis = load_json(analysis_path)
        if "scores_file_sha256" in analysis and analysis["scores_file_sha256"] != digest:
            raise ContractError(f"{directory}: scores.jsonl differs from analysis.json")

    rows = read_jsonl(scores_path)
    if not rows or len(rows) != meta["counts"]["expected"]:
        raise ContractError(f"{directory}: incomplete score coverage")
    indexed = {}
    for row in rows:
        key = row_key(row)
        if not all(isinstance(part, str) and part.strip() for part in key) or key in indexed:
            raise ContractError(f"{directory}: invalid or repeated score key {key}")
        if (row["manifest_sha256"] != manifest or row["evaluation_config_sha256"] != config_hash
                or row["run_id"] != meta["run_id"]):
            raise ContractError(f"{directory}: score provenance mismatch for {key}")
        if (row["status"] != "ok" or row["verdict"] not in POINTS
                or type(row["score"]) is not int or row["score"] != POINTS[row["verdict"]]
                or not is_sha256(row.get("request_sha256")) or not is_sha256(row.get("prediction_sha256"))):
            raise ContractError(f"{directory}: incomplete or invalid verdict for {key}")
        indexed[key] = row
    return meta, indexed, digest


def compare(baseline_dir: Path, final_dir: Path) -> dict:
    base_meta, before, base_hash = read_completed(baseline_dir)
    final_meta, after, final_hash = read_completed(final_dir)
    manifest = base_meta["inputs"]["manifest"]["sha256"]
    if (base_meta["experiment_id"] != final_meta["experiment_id"]
            or manifest != final_meta["inputs"]["manifest"]["sha256"]
            or base_meta["evaluation_config_sha256"] != final_meta["evaluation_config_sha256"]):
        raise ContractError("Experiment, manifest and judge configuration must match")
    for name in ("questions", "answers"):
        if base_meta["inputs"].get(name, {}).get("sha256") != final_meta["inputs"].get(name, {}).get("sha256"):
            raise ContractError(f"Evaluation {name} hashes differ")
    if before.keys() != after.keys():
        raise ContractError(f"Paired coverage differs: {len(before.keys() - after.keys())} baseline-only, "
                            f"{len(after.keys() - before.keys())} final-only")

    conditions = {}
    for condition in sorted({key[0] for key in before}):
        keys = sorted(key for key in before if key[0] == condition)
        left = [before[key] for key in keys]
        right = [after[key] for key in keys]
        for old, new in zip(left, right):
            if any(old[field] != new[field] for field in ("session_id", "turn_index", "split")):
                raise ContractError(f"Turn metadata changed for {row_key(old)}")
        result = paired(left, right)
        conditions[condition] = {
            "paired_rows": result["common_scored"],
            "baseline": result["first"],
            "final": result["second"],
            "accuracy_delta_pp": 100 * result["accuracy_delta"],
            "truthfulness_delta": result["truthfulness_delta"],
            "verdict_transitions": result["verdict_transitions"],
            "changed_request_hashes": sum(a["request_sha256"] != b["request_sha256"] for a, b in zip(left, right)),
            "changed_prediction_hashes": sum(a["prediction_sha256"] != b["prediction_sha256"] for a, b in zip(left, right)),
            "changed_verdicts": sum(a["verdict"] != b["verdict"] for a, b in zip(left, right)),
        }
    return {
        "experiment_id": base_meta["experiment_id"], "manifest_sha256": manifest,
        "evaluation_config_sha256": base_meta["evaluation_config_sha256"],
        "baseline": {"run_id": base_meta["run_id"], "scores_sha256": base_hash},
        "final": {"run_id": final_meta["run_id"], "scores_sha256": final_hash},
        "conditions": conditions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline E_evaluation directory")
    parser.add_argument("--final", type=Path, required=True, help="Final E_evaluation directory")
    parser.add_argument("--output", type=Path, help="Write JSON to a new file instead of stdout")
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.final)
        if args.output:
            write_new(args.output, report)
        else:
            print(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False))
    except (ContractError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Comparison failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
