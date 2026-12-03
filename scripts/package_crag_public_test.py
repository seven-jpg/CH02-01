"""Package CRAG-MM public_test handoffs without credentials or retrieval assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_m4_artifacts as artifacts
from scripts.prepare_crag_public_test import DATASETS, ROLES
from scripts.run_crag_public_retrieval import CONFIG, TASKS
from src.contracts.m4 import ContractError, config_sha256, file_sha256, find_secret_keys, load_json, read_jsonl


DATA_PATH = Path("search_indices/public_test/prepared")
RUNS_PATH = Path("results/m4/public_test")
QUESTION_FILES = ("manifest.json", "questions.jsonl")
SCORING_FILES = (*QUESTION_FILES, "answers.jsonl", "coverage.json", "excluded_sessions.jsonl")
ROLE_DATASETS = {role: DATASETS[kind] for kind, role in ROLES.items()}


def checked_data(prepared: Path, role: str, condition: str):
    data = prepared / role
    check = artifacts.Checker(artifacts.parser().parse_args([
        "--conditions", str(CONFIG / "conditions.json"), "--condition", condition, "--variant", "clean",
        "--manifest", str(data / "manifest.json"), "--questions", str(data / "questions.jsonl"),
        "--answers", str(data / "answers.jsonl"), "--image-root", str(prepared),
        "--allow-missing-public-references",
    ]))
    check.initialize()
    manifest = check.manifest
    if (manifest.get("classification") != "official" or manifest.get("source_split") != "public_test"
            or manifest.get("dataset_id") != ROLE_DATASETS[role]):
        raise ContractError(f"{role} is not an official public_test manifest")

    coverage = check.read(data / "coverage.json")
    exclusions = read_jsonl(data / "excluded_sessions.jsonl")
    counts = check.report["counts"]
    expected_coverage = {
        "role": role,
        "source_split": "public_test",
        "source_revision": manifest["revision"],
        "manifest_sha256": check.manifest_hash,
        "exported_turns": len(check.samples),
        "reference_count": counts["answers"]["rows"],
        "missing_references": len(counts["answers"]["missing_ids"]),
        "excluded_sessions": len(exclusions),
        "excluded_turns": sum(row["turn_count"] for row in exclusions),
    }
    if (any(coverage.get(key) != expected for key, expected in expected_coverage.items())
            or coverage.get("source_turns") != len(check.samples) + expected_coverage["excluded_turns"]):
        raise ContractError(f"{role} coverage does not match the prepared files")

    images = {}
    for sample in check.samples.values():
        clean = sample["images"]["clean"]
        name = Path(clean["image_path"])
        if name.parent != Path("images") or name.stem != clean["image_sha256"] or name.suffix not in (".jpg", ".png"):
            raise ContractError(f"{role} contains a noncanonical prepared image path")
        images[(DATA_PATH / name).as_posix()] = prepared / name
    files = {(DATA_PATH / role / name).as_posix(): data / name for name in SCORING_FILES}
    return check, files, images


def ready_handoff(runs_root: Path, task: str, data_check: artifacts.Checker):
    run = runs_root / task
    evidence = run / "C_retrieval/evidence.jsonl"
    metadata = run / "C_retrieval/run_meta_retrieval.json"
    report = run / "A_acceptance/offline_checks.json"
    snapshot = run / "A_acceptance/generation_snapshot.json"
    if not all(path.is_file() for path in (evidence, metadata, report, snapshot)):
        return {}

    role, condition = TASKS[task]
    size = len(data_check.samples)
    manifest_sha = data_check.manifest_hash
    questions_sha = file_sha256(data_check.args.questions)
    evidence_sha = file_sha256(evidence)
    meta, acceptance, frozen = map(load_json, (metadata, report, snapshot))
    if any(find_secret_keys(value) for value in (meta, acceptance, frozen)):
        raise ContractError(f"{task} retrieval handoff contains credential fields")
    if (meta.get("manifest_sha256") != manifest_sha or meta.get("questions_sha256") != questions_sha
            or meta.get("conditions") != [condition] or meta.get("variants") != ["clean"]
            or meta.get("evidence_rows") != size or meta.get("technical_failures") != 0
            or meta.get("failed_web_queries") != 0):
        raise ContractError(f"{task} retrieval was not completed against this full public_test manifest")
    accepted_hashes = acceptance.get("input_files_sha256", {}).values()
    if (acceptance.get("valid") is not True or acceptance.get("technical_failures") != 0
            or acceptance.get("counts", {}).get("evidence", {}).get("rows") != size
            or any(digest not in accepted_hashes for digest in (manifest_sha, questions_sha, evidence_sha))):
        raise ContractError(f"{task} evidence is missing a matching successful offline acceptance")
    if (frozen.get("record_type") != "generation_snapshot" or frozen.get("generation_frozen") is not True
            or frozen.get("selected_experiments") != [f"public_{task}"]
            or frozen.get("generation_manifest_role") != role
            or frozen.get("manifests", {}).get(role, {}).get("file_sha256") != manifest_sha
            or frozen.get("generation_inputs") != {"questions": questions_sha, "evidence": evidence_sha}
            or frozen.get("plan_sha256") != config_sha256(frozen["plan"])
            or frozen.get("conditions_sha256") != config_sha256(frozen["conditions"])
            or frozen["plan"].get("benchmark_split") != "public_test"):
        raise ContractError(f"{task} generation snapshot does not bind this evidence and data")
    return {(RUNS_PATH / task / path.relative_to(run)).as_posix(): path for path in (evidence, snapshot)}


def readme(tasks, ready, manifests, *, scoring: bool) -> str:
    paths = ["把本压缩包解压到 CH02-01 仓库根目录，保留目录结构。", ""]
    for task in tasks:
        state = "已附通过离线验收的完整证据与生成快照" if task in ready else "等待完整证据与生成快照"
        paths.append(f"{task.upper()}  {state}")
    if scoring:
        paths += ["", "张子轩按任务解压对应的生成压缩包以取得原图，再把熊天赐的 D_generation 归档到对应任务目录。",
                  "官方参考答案只在评分包内。coverage.json 和 excluded_sessions.jsonl 记录评分题目覆盖。"]
    else:
        paths += ["", "熊天赐使用仓库中的公开测试集交接说明和自己的运行环境。Task 3 的生成分词器使用现有的本地目录。"]
    paths += ["", "数据来源与许可", "CRAG-MM Team (2025)，官方 Round 1 public_test 数据。供课程非商业评测。",
              "本包适配课程的数据格式，具体采用的公开数据版本如下。"]
    for manifest in manifests:
        paths.append(f"https://huggingface.co/datasets/{manifest['dataset_id']}/tree/{manifest['revision']}")
    paths += ["数据集许可 CC BY-NC 4.0  https://creativecommons.org/licenses/by-nc/4.0/",
              "Wikimedia 等通过链接提供的原图保留其各自来源的署名与许可条款，原始链接见对应版本的数据集 `image_url` 字段。"]
    return "\n".join(paths) + "\n"


def publish_packages(output: Path, packages) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crag-package-", dir=output) as staging:
        temp = Path(staging)
        for name, files, note in packages:
            if (output / name).exists():
                raise FileExistsError(f"Choose a new output folder. Existing archive: {name}")
            readme_name = name.removesuffix(".zip") + "_README.txt"
            with ZipFile(temp / name, "x", compression=ZIP_DEFLATED, compresslevel=5) as archive:
                for member, source in sorted(files.items()):
                    compression = ZIP_STORED if member.startswith((DATA_PATH / "images").as_posix() + "/") else ZIP_DEFLATED
                    archive.write(source, member, compress_type=compression)
                archive.writestr(readme_name, note)
            with ZipFile(temp / name) as archive:
                if set(archive.namelist()) != {*files, readme_name}:
                    raise ContractError(f"Staged archive does not contain all expected files: {name}")
        for name, _, _ in packages:
            (temp / name).replace(output / name)


def package(args):
    tasks = [task for task in TASKS if not args.task or task in args.task]
    data = {}
    handoffs = {}
    for task in tasks:
        role, condition = TASKS[task]
        if role not in data:
            data[role] = checked_data(args.prepared, role, condition)
        handoffs[task] = ready_handoff(args.runs_root, task, data[role][0])
    ready = [task for task in tasks if handoffs[task]]
    pending = [task for task in tasks if not handoffs[task]]
    if args.require_ready and pending:
        raise ContractError(f"Still waiting for complete accepted retrieval and frozen snapshots: {', '.join(pending)}")

    packages = []
    scoring_files = {}
    for role, (_, files, images) in data.items():
        grouped_tasks = [task for task in tasks if TASKS[task][0] == role]
        generation_files = {name: source for name, source in files.items() if source.name in QUESTION_FILES}
        generation_files.update(images)
        scoring_files.update(files)
        for task in grouped_tasks:
            generation_files.update(handoffs[task])
            scoring_files.update(handoffs[task])
        packages.append((f"crag_mm_public_generation_{'_'.join(grouped_tasks)}.zip", generation_files,
                         readme(grouped_tasks, ready, [data[role][0].manifest], scoring=False)))
    manifests = [check.manifest for check, _, _ in data.values()]
    packages.append((f"crag_mm_public_scoring_{'_'.join(tasks)}.zip", scoring_files,
                     readme(tasks, ready, manifests, scoring=True)))
    publish_packages(args.output_dir, packages)
    print(json.dumps({"packages": [str(args.output_dir / name) for name, _, _ in packages],
                      "ready": ready, "pending": pending}, ensure_ascii=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=TASKS, help="Repeat to select tasks. Default: all three.")
    parser.add_argument("--prepared", type=Path, default=ROOT / DATA_PATH)
    parser.add_argument("--runs-root", type=Path, default=ROOT / RUNS_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-ready", action="store_true", help="Package only when every selected task has an accepted full retrieval and frozen snapshot.")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    try:
        package(args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Public test packaging failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
