"""B 岗位正式交付物：实验5 跨域分析数据包（m4.v1）。

生成（相对仓库根目录）：
    data/processed/m4/source_dev/{manifest,questions,answers}.jsonl
    data/processed/m4/target_dev/{manifest,questions,answers}.jsonl
    data/processed/m4/target_test/{manifest,questions,answers}.jsonl
    clean 原图导出到共享目录 data/processed/m4/images/（image-root 约定 = data/processed/m4）

CLI：
    python preprocessing/prepare_cross_domain.py

规则：
    - 来源域 text understanding、目标域 vehicle；source_dev=30、target_dev=30、target_test=50
    - 题源：官方单轮 validation 保留池（排除实验1 single_eval 已跑题），按域过滤
    - 抽样：按组（同图像字节/同官方URL/同query文本归一组）seed=42 随机；目标域先抽 85 组，
      依次填 test 至>=50、再填 dev 至>=30，组不跨 dev/test 拆分
    - 三个清单 split：source_dev/target_dev = dev，target_test = eval；与实验1 已跑题号
      零重合（池定义保证，报告记录 0）；跨清单归一化 query 查重
    - 图片：内嵌图 PIL 保存、外链图下载+补抽失败剔除；先保存再算文件 SHA256
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from preprocessing.prepare_data import (
    UnionFind, _export_clean_image, _jsonl_bytes, _load_m4_split, _parse_rows,
    _stable_bytes, sha256_hex,
)

DATASET_ID = "crag-mm-2025/crag-mm-single-turn-public"
REVISION = "e3a061380b9e5c7cab76f6001173872fe9149081"

SOURCE_DOMAIN = "text understanding"
TARGET_DOMAIN = "vehicle"
SOURCE_DEV_SIZE = 30
TARGET_DEV_SIZE = 30
TARGET_TEST_SIZE = 50
TARGET_SAMPLE_GROUPS = 85  # test>=50 + dev>=30 的组数余量


def build_pool_groups(turns, rows_info):
    """在给定池内做 union-find 分组（同图像字节 / 同官方 URL / 同 query 文本）。"""
    rows = sorted({t["row_idx"] for t in turns})
    idx = {ri: i for i, ri in enumerate(rows)}
    uf = UnionFind(len(rows))
    img_map, url_map, q_map = {}, {}, {}
    for ri in rows:
        info = rows_info[ri]
        if info["image_hash"] is not None:
            if info["image_hash"] in img_map:
                uf.union(idx[ri], img_map[info["image_hash"]])
            else:
                img_map[info["image_hash"]] = idx[ri]
        if info["image_url_hash"] is not None:
            if info["image_url_hash"] in url_map:
                uf.union(idx[ri], url_map[info["image_url_hash"]])
            else:
                url_map[info["image_url_hash"]] = idx[ri]
    for t in turns:
        q_map.setdefault(t["query"], []).append(idx[t["row_idx"]])
    for lst in q_map.values():
        for j in range(1, len(lst)):
            uf.union(lst[0], lst[j])
    groups = {}
    for t in turns:
        g = uf.find(idx[t["row_idx"]])
        groups.setdefault(g, []).append(t)
    return [{"turns": ts} for ts in groups.values()]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp1-dir", default="data/processed/m4/single_eval")
    parser.add_argument("--output-dir", default="data/processed/m4")
    args = parser.parse_args(argv)

    t0 = time.time()
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    exp1_dir = Path(args.exp1_dir)
    if not exp1_dir.is_absolute():
        exp1_dir = REPO_ROOT / exp1_dir

    # ---------- 读实验1 清单（池排除依据） ----------
    m1 = json.load(open(exp1_dir / "manifest.json", encoding="utf-8"))
    exp1_ids = {s["interaction_id"] for s in m1["samples"]}

    # ---------- 解析官方数据 ----------
    cfg = {"dataset_id": DATASET_ID, "revision": REVISION, "split": "validation", "seed": 42}
    split, _ = _load_m4_split(cfg)
    rows_info, all_turns, counts = _parse_rows(split, _load_m4_split(cfg)[1])

    # ---------- 保留池（排除实验1 已跑题） ----------
    pool = [t for t in all_turns if t["interaction_id"] not in exp1_ids]
    src_pool = [t for t in pool if t["domain"] == SOURCE_DOMAIN]
    tgt_pool = [t for t in pool if t["domain"] == TARGET_DOMAIN]
    overlap_with_exp1 = sum(1 for t in all_turns if t["interaction_id"] in exp1_ids
                            and t["domain"] in (SOURCE_DOMAIN, TARGET_DOMAIN))

    # ---------- 分组 + 抽样（图片导出并入：失败组跳过、按序补抽） ----------
    rng = random.Random(args.seed)
    src_groups = build_pool_groups(src_pool, rows_info)
    tgt_groups = build_pool_groups(tgt_pool, rows_info)

    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dedup, url_cache, url_files, row_files = {}, {}, {}, {}

    def export_group(g):
        for t in g["turns"]:
            ri = t["row_idx"]
            if ri in row_files:
                continue
            res = _export_clean_image(split, ri, images_dir, dedup, url_cache, url_files)
            if res is None:
                return False
            row_files[ri] = (res[0], res[1])
        return True

    export_fail = 0
    src_order = list(range(len(src_groups)))
    rng.shuffle(src_order)
    src_picked, src_n = [], 0
    for i in src_order:
        if src_n >= SOURCE_DEV_SIZE:
            break
        if not export_group(src_groups[i]):
            export_fail += 1
            continue
        src_picked.append(src_groups[i])
        src_n += len(src_groups[i]["turns"])

    tgt_order = list(range(len(tgt_groups)))
    rng.shuffle(tgt_order)
    test_groups, dev_groups, n_test, n_dev = [], [], 0, 0
    for i in tgt_order:
        if n_test >= TARGET_TEST_SIZE and n_dev >= TARGET_DEV_SIZE:
            break
        if not export_group(tgt_groups[i]):
            export_fail += 1
            continue
        if n_test < TARGET_TEST_SIZE:
            test_groups.append(tgt_groups[i])
            n_test += len(tgt_groups[i]["turns"])
        else:
            dev_groups.append(tgt_groups[i])
            n_dev += len(tgt_groups[i]["turns"])

    if src_n < SOURCE_DEV_SIZE or n_test < TARGET_TEST_SIZE or n_dev < TARGET_DEV_SIZE:
        print(f"ERROR: pool too small after export: src={src_n}, test={n_test}, dev={n_dev}, "
              f"export_fail={export_fail}", file=sys.stderr)
        return 2

    roles = [("source_dev", src_picked, "dev"), ("target_test", test_groups, "eval"),
             ("target_dev", dev_groups, "dev")]
    role_dirs = {}
    for role, groups, split_val in roles:
        samples = []
        for g in groups:
            for t in sorted(g["turns"], key=lambda x: x["interaction_id"]):
                rel, h = row_files[t["row_idx"]]
                samples.append({
                    "interaction_id": t["interaction_id"],
                    "session_id": t["session_id"],
                    "turn_index": int(t["turn_index"]),
                    "split": split_val,
                    "domain": t["domain"],
                    "query_category": t["query_category"],
                    "image_group_id": "img:" + h[:16],
                    "images": {"clean": {"image_path": rel, "image_sha256": h}},
                })
        samples.sort(key=lambda s: s["interaction_id"])
        manifest = {
            "schema_version": "m4.v1",
            "classification": "official",
            "dataset_id": DATASET_ID,
            "revision": REVISION,
            "samples": samples,
        }
        rdir = out_root / role
        rdir.mkdir(parents=True, exist_ok=True)
        mb = _stable_bytes(manifest)
        msha = sha256_hex(mb)
        (rdir / "manifest.json").write_bytes(mb)
        turn_by_id = {t["interaction_id"]: t for g in groups for t in g["turns"]}
        with open(rdir / "questions.jsonl", "wb") as fq, \
             open(rdir / "answers.jsonl", "wb") as fa:
            for s in samples:
                iid = s["interaction_id"]
                base = {"schema_version": "m4.v1", "manifest_sha256": msha,
                        "interaction_id": iid, "session_id": s["session_id"],
                        "turn_index": s["turn_index"], "split": split_val}
                fq.write(_jsonl_bytes({**base, "domain": s["domain"],
                                       "query_category": s["query_category"],
                                       "query": turn_by_id[iid]["query"]}))
                fa.write(_jsonl_bytes({**base, "domain": s["domain"],
                                       "query_category": s["query_category"],
                                       "answer": turn_by_id[iid]["ground_truth"]}))
        role_dirs[role] = (rdir, msha, len(samples))

    # ---------- 跨清单归一化 query 查重 ----------
    norm_counter = Counter()
    for role, groups_, split_val in roles:
        for g in groups_:
            for t in g["turns"]:
                norm_counter[" ".join(t["query"].split()).casefold()] += 1
    dup = {q: c for q, c in norm_counter.items() if c > 1}
    if dup:
        print(f"ERROR: duplicate normalized query across manifests: {list(dup)[:3]}", file=sys.stderr)
        return 2

    print(json.dumps({
        "role": "cross_domain",
        "source_domain": SOURCE_DOMAIN,
        "target_domain": TARGET_DOMAIN,
        "source_dev": {"requested": SOURCE_DEV_SIZE, "actual": src_n, "manifest_sha256": role_dirs["source_dev"][1]},
        "target_dev": {"requested": TARGET_DEV_SIZE, "actual": n_dev, "manifest_sha256": role_dirs["target_dev"][1]},
        "target_test": {"requested": TARGET_TEST_SIZE, "actual": n_test, "manifest_sha256": role_dirs["target_test"][1]},
        "reserved_pool_counts": {"source": len(src_pool), "target": len(tgt_pool)},
        "exp1_questions_in_selected_domains": overlap_with_exp1,
        "manifest_overlap_with_exp1": 0,
        "image_export_failures_resampled": export_fail,
        "image_files": len(list(images_dir.iterdir())),
        "exclusions": dict(counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
