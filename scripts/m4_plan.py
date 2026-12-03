#!/usr/bin/env python3
"""Offline A tools: check, workload, calibrate-quality, select-domain, snapshot.

No API calls. A successful check reports configuration structure, not a real
experiment result. Pending settings are listed explicitly. Exit 1 is an error.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contracts.m3 import ContractError, file_sha256, load_json, parse_json
from src.experiments.m4 import (
    COURSE_EXPERIMENTS, PUBLIC_TEST_TRACKS, calibrate_quality, estimate_calls, plan_report,
    select_dev_condition, snapshot,
)


def rows(path: Path) -> list[dict]:
    values = [parse_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not all(isinstance(value, dict) for value in values):
        raise ContractError("JSONL rows must be objects")
    return values


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=["check", "workload", "calibrate-quality", "select-domain", "snapshot", "snapshot-generation"])
    result.add_argument("--plan", type=Path, default=ROOT / "experiments/m4/plan.json")
    result.add_argument("--conditions", type=Path, default=ROOT / "experiments/m4/conditions.json")
    result.add_argument("--experiment", action="append", choices=[*COURSE_EXPERIMENTS, *PUBLIC_TEST_TRACKS])
    result.add_argument("--manifest", action="append", default=[], metavar="ROLE=PATH")
    result.add_argument("--quality", type=Path)
    result.add_argument("--scores", type=Path)
    result.add_argument("--questions", type=Path)
    result.add_argument("--evidence", type=Path)
    result.add_argument("--role", help="Manifest role for the questions and evidence in a generation snapshot")
    result.add_argument("--target-selection", type=Path, help="Development selection handoff for target_test generation")
    result.add_argument("--full-evidence", type=Path, help="Precomputed test evidence for all candidate conditions")
    result.add_argument("--turns", type=int, help="Actual total turns in selected complete multi-turn sessions")
    result.add_argument("--output", type=Path, help="Write a new JSON file; never overwrite existing output")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        plan, conditions = load_json(args.plan), load_json(args.conditions)
        report = plan_report(plan, conditions, args.experiment)
        manifests: dict[str, Path] = {}
        for value in args.manifest:
            role, separator, path = value.partition("=")
            if not separator or not role or not path or role in manifests:
                raise ContractError("Use unique --manifest ROLE=PATH entries")
            manifests[role] = Path(path)
        if args.command == "check":
            result = report
        elif args.command == "workload":
            result = estimate_calls(plan, turns=args.turns)
        elif args.command == "calibrate-quality":
            if args.quality is None or set(manifests) != {"quality_dev"}:
                raise ContractError("Provide --quality and --manifest quality_dev=PATH")
            manifest_path = manifests["quality_dev"]
            manifest = load_json(manifest_path)
            quality_rows = rows(args.quality)
            samples = {sample["interaction_id"]: sample for sample in manifest["samples"]}
            if len(samples) != len(manifest["samples"]):
                raise ContractError("Repeated manifest interaction_id")
            if not samples or {row.get("interaction_id") for row in quality_rows} != set(samples):
                raise ContractError("Quality file must cover exactly the clean dev manifest IDs")
            if len(quality_rows) != len(samples):
                raise ContractError("Duplicate quality records")
            for row in quality_rows:
                sample = samples[row["interaction_id"]]
                if row.get("split") != sample["split"] or row.get("image_sha256") != sample["images"]["clean"]["image_sha256"]:
                    raise ContractError("Quality record differs from dev manifest")
            result = calibrate_quality(quality_rows, manifest_sha256=file_sha256(manifest_path), quantile=plan["adaptive"]["quantile"])
            result["quality_file_sha256"] = file_sha256(args.quality)
            result["source_classification"] = manifest.get("classification", "unverified")
        elif args.command == "select-domain":
            if args.scores is None or len(manifests) != 1 or not set(manifests) <= {"source_dev", "target_dev"}:
                raise ContractError("Provide --scores and exactly one source_dev/target_dev manifest")
            role, path = next(iter(manifests.items()))
            manifest = load_json(path)
            score_rows = rows(args.scores)
            samples = {sample["interaction_id"]: sample for sample in manifest["samples"]}
            selected_domain = plan["cross_domain"].get("source_domain" if role == "source_dev" else "target_domain")
            if selected_domain and any(sample.get("domain") != selected_domain for sample in samples.values()):
                raise ContractError("Selection manifest domain does not match configured source/target role")
            if len(samples) != len(manifest["samples"]):
                raise ContractError("Duplicate manifest IDs")
            for row in score_rows:
                sample = samples.get(row.get("interaction_id"))
                if not sample or row.get("manifest_sha256") != file_sha256(path) or row.get("split") != sample["split"] or row.get("domain") != sample["domain"]:
                    raise ContractError("Selection score differs from declared manifest")
            result = select_dev_condition(score_rows, expected_ids=list(samples))
            result["manifest_role"] = role
            result["scores_file_sha256"] = file_sha256(args.scores)
        else:
            if args.output is None or not args.experiment:
                raise ContractError("snapshot requires --output and at least one --experiment")
            generation_inputs = None
            if args.command == "snapshot-generation":
                if args.questions is None or args.evidence is None:
                    raise ContractError("snapshot-generation requires --questions and --evidence")
                generation_inputs = {"questions": args.questions, "evidence": args.evidence}
            result = snapshot(args.plan, args.conditions, manifests, args.experiment,
                              generation_inputs=generation_inputs, generation_role=args.role,
                              target_selection=args.target_selection, full_evidence=args.full_evidence)
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
        print(output, end="")
        return 0
    except (ContractError, OSError, KeyError, TypeError, ValueError) as exc:
        # Never echo unknown input content or credential values.
        message = str(exc) if isinstance(exc, ContractError) else "Unable to read/write input or invalid configuration shape (" + type(exc).__name__ + ")"
        print(json.dumps({"error": message}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
