"""Run the versioned M4 retrieval pipeline without generation or judging APIs."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import retrieve_m4 as m4
from src.retrieval.checkpoint import open_checkpoint, read_candidates, save_candidate
from src.retrieval.final_retrieval import plan_queries, rank_web_candidates
from src.retrieval.local_reranker import LocalReranker


PROFILE = {
    "strategy": "champion_inspired_v1",
    "max_queries": 4,
    "web_hits_per_query": 6,
    "web_evidence_limit": 3,
}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "questions", "image-root", "output-dir"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--plan", type=Path, default=Path("experiments/m4/plan.json"))
    cli.add_argument("--conditions", type=Path, default=Path("experiments/m4/conditions.json"))
    cli.add_argument("--config", type=Path, default=Path("experiments/m4/retrieval.json"))
    for name in ("condition", "variant"):
        cli.add_argument(f"--{name}", action="append", default=[])
    cli.add_argument("--ids", nargs="+")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--run-id-prefix")
    cli.add_argument("--web-index-path", type=Path)
    cli.add_argument("--image-index-path", type=Path)
    cli.add_argument("--clip-path", type=Path)
    cli.add_argument("--quality", type=Path)
    cli.add_argument("--reranker-model", type=Path, help="Directory containing a local BGE cross-encoder")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--ground-web-with-image", action="store_true")
    cache = cli.add_mutually_exclusive_group()
    cache.add_argument("--image-candidates", type=Path, help="Reuse only Image-KG hits from the same manifest")
    cache.add_argument("--candidate-cache", type=Path, help="Reuse full candidates from the same final profile")
    cli.add_argument("--checkpoint", type=Path, help="Resume a local run from its SQLite question checkpoint")
    cli.add_argument("--dry-run", action="store_true")
    return cli


def model_files(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    if not path.is_dir():
        raise m4.StructuralError("--reranker-model 必须是本地模型目录")
    names = {
        "config.json", "model.safetensors", "model.safetensors.index.json",
        "pytorch_model.bin", "pytorch_model.bin.index.json", "tokenizer.json",
        "tokenizer_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
    }
    files = sorted(item for item in path.iterdir() if item.is_file() and
                   (item.name in names or item.suffix == ".safetensors"))
    if not any(item.suffix in (".safetensors", ".bin") for item in files):
        raise m4.StructuralError("--reranker-model 缺少可加载的模型权重")
    return {item.name: m4.file_sha256(item) for item in files}


def run(args: argparse.Namespace) -> int:
    with ExitStack() as checkpoint_cleanup:
        return retrieve(args, checkpoint_cleanup)


def retrieve(args: argparse.Namespace, checkpoint_cleanup: ExitStack) -> int:
    plan = m4.load_plan(args.plan)
    args.conditions_doc, conditions = m4.load_condition_config(args.conditions)
    m4.validate_plan(plan, args.conditions_doc)
    manifest, samples, manifest_sha = m4.load_manifest(args.manifest)
    questions = m4.load_questions(args.questions, manifest_sha, samples)
    condition_ids, _, variants, expected = m4.resolve_selection(args, manifest, samples, conditions)
    candidate_keys = list(dict.fromkeys((ident, variant) for _, ident, variant in expected))
    selected_conditions = [conditions[condition] for condition in condition_ids]
    needs_web = any(condition["evidence_mode"] != "image" for condition in selected_conditions)
    use_adaptive = any(condition["evidence_mode"] == "fusion_adaptive" for condition in selected_conditions)
    ground_web_with_image = needs_web and args.ground_web_with_image
    needs_image_search = ground_web_with_image or any(
        condition["evidence_mode"] != "web" for condition in selected_conditions
    )
    needs_image_file = needs_image_search or any(condition["uses_image"] for condition in selected_conditions)

    quality = None
    quality_sha = None
    if use_adaptive:
        thresholds = [plan["adaptive"][key] for key in ("brightness_threshold", "sharpness_threshold")]
        if not args.quality or not all(type(value) in (int, float) and math.isfinite(value) for value in thresholds):
            raise m4.StructuralError("自适应融合需要冻结后的亮度和清晰度阈值，以及 --quality")
        quality, quality_sha = m4.load_quality(args.quality, manifest_sha, samples)

    base_config, _ = m4.load_retrieval_config(args.config)
    web_settings = None
    web_config = None
    if needs_web:
        web_settings = {**base_config["web"], "top_k": PROFILE["web_hits_per_query"]}
        web_config = m4.RetrievalConfig.from_dict(web_settings)
    image_config = m4.image_config(base_config, plan)
    final_profile = {**PROFILE, "ground_web_with_image": ground_web_with_image,
                     "reranker": model_files(args.reranker_model) if needs_web else None}
    if not needs_web:
        final_profile.update(max_queries=0, web_hits_per_query=0, web_evidence_limit=0)
    config = {**base_config, "web": web_settings, "final_retrieval": final_profile}
    config_sha = m4.config_sha256(config)
    plan["retrieval"].update(
        web_top_k=final_profile["web_evidence_limit"],
        pipeline=PROFILE["strategy"],
    )
    questions_sha = m4.file_sha256(args.questions)
    summary = {
        "schema_version": "m4.v1", "manifest_sha256": manifest_sha, "questions_sha256": questions_sha,
        "retrieval_config_sha256": config_sha, "final_retrieval": final_profile,
        "conditions": condition_ids, "variants": variants, "candidate_rows": len(candidate_keys),
        "evidence_rows": len(expected),
    }
    if args.dry_run:
        print(json.dumps({**summary, "dry_run": True}, ensure_ascii=False, indent=2))
        return m4.EXIT_OK
    if args.output_dir.exists():
        raise m4.StructuralError("请使用新输出目录，保留旧实验和已运行结果")

    source = args.candidate_cache or args.image_candidates
    source_sha = None
    cached_candidates = {}
    cached_images = {}
    if source:
        source_sha = m4.file_sha256(source)
        source_snapshot = m4.load_json(source.with_name("retrieval_config.json"))
        source_rows = m4.load_candidate_cache(source, manifest_sha, samples, questions)
        if args.candidate_cache:
            if (source_snapshot.get("retrieval_config_sha256") != config_sha
                    or source_snapshot.get("config") != config
                    or source_snapshot.get("questions_sha256") != questions_sha):
                raise m4.StructuralError("完整候选缓存与改进版的配置或题目文件不一致")
            cached_candidates = {
                key: row for key, row in source_rows.items()
                if row.get("retrieval_config_sha256") == config_sha
                and isinstance(row.get("search_queries"), list)
                and m4.candidate_usable(
                    row, need_web_query=needs_web, need_image_query=needs_image_search,
                )
            }
        else:
            if source_snapshot.get("config", {}).get("image") != config["image"]:
                raise m4.StructuralError("图像候选缓存与本次的 Image-KG 配置不一致")
            cached_images = {
                row["image_sha256"]: row["image"] for row in source_rows.values()
                if row.get("image_file_status") == "ok" and row["image"]["status"] in ("ok", "empty")
            }

    checkpoint = None
    checkpoint_count = 0
    if args.checkpoint:
        signature = m4.config_sha256({
            **summary, "candidate_keys": candidate_keys, "plan": plan, "quality_sha256": quality_sha,
            "conditions_sha256": m4.file_sha256(args.conditions), "source_candidates_sha256": source_sha,
            "paths": [str(path.resolve()) if path else None for path in
                      (args.image_root, args.web_index_path, args.image_index_path, args.clip_path)],
        })
        checkpoint = checkpoint_cleanup.enter_context(open_checkpoint(args.checkpoint, signature))
        resumed_rows = read_candidates(checkpoint)
        cached_candidates.update(resumed_rows)
        checkpoint_count = len(resumed_rows)
        for row in resumed_rows.values():
            if row["image"]["status"] in ("ok", "empty"):
                cached_images[row["image_sha256"]] = row["image"]

    missing = [key for key in candidate_keys if key not in cached_candidates]
    live_images = needs_image_search and any(
        samples[ident]["images"][variant]["image_sha256"] not in cached_images
        for ident, variant in missing
    )
    if needs_web and missing and (not args.web_index_path or not args.web_index_path.is_dir()):
        raise m4.StructuralError("需要有效的 --web-index-path")
    if live_images and any(path is None or not path.is_dir() for path in (args.image_index_path, args.clip_path)):
        raise m4.StructuralError("图像候选覆盖不足，需要 --image-index-path 和 --clip-path")

    web_cache = {}
    image_cache = dict(cached_images)
    checked_images = {}
    image_reuse_count = 0
    rows = {}
    with ExitStack() as cleanup:
        web_retriever = None
        image_retriever = None
        rerank = None
        if needs_web and missing:
            web_retriever = m4.WebTextRetriever(web_config, args.web_index_path, device=args.device)
            cleanup.callback(web_retriever.close)
            web_retriever.load()
            if args.reranker_model:
                ranker = LocalReranker(args.reranker_model, device=args.device)
                cleanup.callback(ranker.close)
                rerank = ranker.score
        if live_images:
            image_retriever = m4.ImageKGRetriever(
                image_config, args.image_index_path, model_path=args.clip_path, device=args.device
            )
            cleanup.callback(image_retriever.close)
            image_retriever.load()

        for number, (ident, variant) in enumerate(candidate_keys, 1):
            key = (ident, variant)
            if key in cached_candidates:
                rows[key] = cached_candidates[key]
                continue

            sample, question = samples[ident], questions[ident]
            image = sample["images"][variant]
            image_sha = image["image_sha256"]
            image_state = m4._state("not_requested", [])
            image_status = "not_requested"
            image_error = None
            image_cache_hit = False
            if needs_image_file:
                image_key = (image["image_path"], image_sha)
                if image_key not in checked_images:
                    checked_images[image_key] = m4.resolve_image_file(args.image_root, image)
                image_path, image_error = checked_images[image_key]
                image_status = "ok" if image_path is not None else "blocked"
                if needs_image_search:
                    if image_path is None:
                        image_state = m4._state("blocked", [], error_code=image_error)
                    elif image_sha in image_cache:
                        image_state = image_cache[image_sha]
                        image_cache_hit = True
                        image_reuse_count += image_sha in cached_images
                    else:
                        image_state = m4.query_image(image_retriever, image_path)
                        image_cache[image_sha] = image_state

            query_plans = []
            web_states = []
            ranking = []
            web_state = m4._state("not_requested", [])
            if needs_web:
                query_plans = plan_queries(
                    question["query"],
                    image_state["docs"] if ground_web_with_image else [],
                    [], max_queries=PROFILE["max_queries"],
                )
                for query_plan in query_plans:
                    search_text = query_plan["text"]
                    if search_text not in web_cache:
                        web_cache[search_text] = m4.query_web(web_retriever, search_text)
                    web_states.append(web_cache[search_text])
                docs, ranking = rank_web_candidates(
                    query_plans, [state["docs"] for state in web_states],
                    limit=PROFILE["web_evidence_limit"], rerank=rerank,
                )
                failed = sum(state["status"] == "error" for state in web_states)
                web_status = "ok" if docs else ("error" if failed else "empty")
                web_state = m4._state(web_status, docs, error_code="web_retrieval_error" if failed else None)
            row = m4.build_candidate_row(
                sample=sample, question=question, variant=variant, manifest_sha=manifest_sha,
                web_state=web_state, image_state=image_state, image_file_status=image_status,
                image_file_error=image_error, cache={"image": "hit" if image_cache_hit else image_state["status"]},
            )
            row.update(
                retrieval_config_sha256=config_sha,
                search_queries=[
                    {**search, "status": state["status"], "hits": len(state["docs"])}
                    for search, state in zip(query_plans, web_states, strict=True)
                ],
                web_ranking=ranking,
            )
            rows[key] = row
            if checkpoint is not None and failed_query_count(row) == 0 and m4.candidate_usable(
                row, need_web_query=needs_web, need_image_query=needs_image_search,
            ):
                save_candidate(checkpoint, key, row)
            print(
                f"[{number}/{len(candidate_keys)}] {ident[:8]} {variant} "
                f"web={web_state['status']} ({len(web_state['docs'])}) "
                f"image={image_state['status']} ({len(image_state['docs'])})",
                flush=True,
            )

    prefix = args.run_id_prefix or f"{args.manifest.parent.name}-final-v1"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    final_plan = output / "plan_final.json"
    m4.write_json_atomic(final_plan, plan)
    plan_sha = m4.file_sha256(final_plan)
    evidence_rows = []
    for condition_id, ident, variant in expected:
        candidate = rows[(ident, variant)]
        condition = conditions[condition_id]
        evidence = m4.build_evidence_row(
            key=(condition_id, ident, variant), sample=samples[ident], question=questions[ident],
            condition=condition, candidate=candidate, run_id=f"{prefix}-{condition_id}",
            manifest_sha=manifest_sha, plan_sha=plan_sha, retrieval_config_sha=config_sha,
            plan=plan, quality=quality,
        )
        if condition["evidence_mode"] == "image":
            evidence["search_queries"] = []
        else:
            evidence["search_queries"] = candidate["search_queries"]
            evidence["web_query_scope"] = "image" if ground_web_with_image else "text"
            evidence["web_query_image_sha256"] = candidate["image_sha256"] if ground_web_with_image else None
        evidence_rows.append(evidence)

    failures = [
        {field: row[field] for field in ("condition_id", "interaction_id", "image_variant",
                                         "status", "error_code", "source_status", "degraded")}
        for row in evidence_rows if row["status"] != "ok" or row["degraded"]
    ]
    m4.write_jsonl_atomic(output / "candidates.jsonl", list(rows.values()))
    m4.write_jsonl_atomic(output / "evidence.jsonl", evidence_rows)
    m4.write_jsonl_atomic(output / "failures.jsonl", failures)
    m4.write_json_atomic(output / "retrieval_config.json", {
        **summary, "plan_sha256": plan_sha, "config": config, "quality_sha256": quality_sha,
    })
    partial_web_failures = sum(map(failed_query_count, rows.values()))
    technical = sum(row["status"] in ("error", "blocked") or row["degraded"] for row in evidence_rows)
    meta = {
        **summary, "run_id_prefix": prefix, "plan_sha256": plan_sha, "quality_sha256": quality_sha,
        "status_counts": dict(Counter(row["status"] for row in evidence_rows)),
        "query_kinds": dict(Counter(query["kind"] for row in rows.values() for query in row["search_queries"])),
        "unique_web_searches": len(web_cache), "reused_image_rows": image_reuse_count,
        "reused_candidate_rows": len(candidate_keys) - len(missing),
        "resumed_checkpoint_rows": checkpoint_count,
        "source_candidates": str(source) if source else None, "source_candidates_sha256": source_sha,
        "technical_failures": technical, "failed_web_queries": partial_web_failures,
        "finished_at": m4.utc_now(),
    }
    m4.write_json_atomic(output / "run_meta_retrieval.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return m4.EXIT_TECHNICAL if technical or partial_web_failures else m4.EXIT_OK


def failed_query_count(row: dict) -> int:
    return sum(query["status"] == "error" for query in row["search_queries"])


def main() -> int:
    try:
        return run(parser().parse_args())
    except (m4.StructuralError, m4.ContractError, m4.ConfigError, m4.ImageConfigError, OSError, sqlite3.Error) as exc:
        print(f"[input/output] {exc}", file=sys.stderr, flush=True)
        return m4.EXIT_STRUCTURAL
    except (m4.RetrievalError, m4.ImageRetrievalError, RuntimeError, ValueError) as exc:
        print(f"[retrieval] {exc}", file=sys.stderr, flush=True)
        return m4.EXIT_TECHNICAL


if __name__ == "__main__":
    sys.exit(main())
