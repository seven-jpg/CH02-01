"""Run local retrieval and offline generation preflight for CRAG-MM public_test."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/m4/public_test"
TASKS = {
    "task1": ("single_eval", "vision_image_none"),
    "task2": ("single_eval", "vision_fusion_none"),
    "task3": ("multi_eval", "vision_fusion_summary"),
}


def call(script, *args):
    return subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                          cwd=ROOT, check=False).returncode


def run_task(task, args):
    role, condition = TASKS[task]
    exp = "public_" + task
    data = args.prepared / role
    run = args.output / task
    retrieval = run / "C_retrieval"
    plan, conditions = CONFIG / "plan.json", CONFIG / "conditions.json"
    input_args = ("--manifest", data / "manifest.json", "--questions", data / "questions.jsonl",
                  "--image-root", args.prepared)
    selected = ("--conditions", conditions, "--condition", condition, "--variant", "clean")
    evidence = retrieval / "evidence.jsonl"
    print(f"[{task}] {role}: {condition}", flush=True)
    if not (retrieval / "run_meta_retrieval.json").is_file():
        options = ["--device", args.device, "--image-index-path", args.image_index, "--clip-path", args.clip]
        if task != "task1":
            options.extend(("--web-index-path", args.web_index, "--ground-web-with-image",
                            "--reranker-model", args.reranker))
        image_cache = args.output / "task1/C_retrieval/candidates.jsonl"
        if task == "task2" and image_cache.is_file():
            options.extend(("--image-candidates", image_cache))
        status = call("retrieve_final.py", *input_args, *selected, "--plan", plan,
                      "--output-dir", retrieval, "--run-id-prefix", f"public-{task}",
                      "--checkpoint", args.work / f"{task}.sqlite", *options)
        if status:
            return status

    acceptance = run / "A_acceptance"
    acceptance.mkdir(parents=True, exist_ok=True)
    final_plan = retrieval / "plan_final.json"
    report = acceptance / "offline_checks.json"
    report_args = () if report.is_file() else ("--report", report)
    answers = data / "answers.jsonl"
    answer_args = ("--answers", answers, "--allow-missing-public-references") if answers.is_file() else ()
    status = call("check_m4_artifacts.py", *input_args, *selected, "--plan", final_plan,
                  "--evidence", evidence, *answer_args, *report_args)
    if status:
        return status
    snapshot = acceptance / "generation_snapshot.json"
    if not snapshot.is_file():
        status = call("m4_plan.py", "snapshot-generation", "--experiment", exp, "--role", role,
                      "--plan", final_plan, "--conditions", conditions,
                      "--manifest", f"{role}={data / 'manifest.json'}",
                      "--questions", data / "questions.jsonl", "--evidence", evidence, "--output", snapshot)
        if status:
            return status
    tokenizer = ("--tokenizer-dir", args.tokenizer) if task == "task3" and args.tokenizer else ()
    return call("generate_m4.py", "run", "--experiment", exp, "--role", role, "--run-id", task,
                "--snapshot", snapshot, *input_args, "--evidence", evidence, "--output", run / "D_generation",
                *tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args_root = ROOT / "search_indices"
    assets = args_root / "public_test"
    parser.add_argument("--task", action="append", choices=TASKS, help="Repeat to select tasks. Default: all three.")
    parser.add_argument("--prepared", type=Path, default=assets / "prepared")
    parser.add_argument("--work", type=Path, default=assets / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "results/m4/public_test")
    parser.add_argument("--image-index", type=Path, default=assets / "image_index")
    parser.add_argument("--clip", type=Path, default=assets / "clip")
    parser.add_argument("--web-index", type=Path, default=args_root / "index_working")
    parser.add_argument("--hf-home", type=Path, default=args_root / "hf_home")
    parser.add_argument("--reranker", type=Path, help="Local BGE cross-encoder, required for Tasks 2 and 3.")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    tasks = list(dict.fromkeys(args.task or TASKS))
    if any(task != "task1" for task in tasks) and args.reranker is None:
        parser.error("Tasks 2 and 3 require --reranker")
    if "task3" in tasks and args.tokenizer is None:
        parser.error("Task 3 offline generation preflight requires --tokenizer")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    os.environ.update(HF_HOME=str(args.hf_home), HF_HUB_CACHE=str(args.hf_home / "hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      PYTHONIOENCODING="utf-8")
    statuses = {task: run_task(task, args) for task in tasks}
    print(json.dumps(statuses), flush=True)
    return int(any(statuses.values()))


if __name__ == "__main__":
    sys.exit(main())
