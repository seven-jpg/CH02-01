"""B 岗位正式交付物：从官方 CRAG-MM 数据集生成数据包。

M3（默认，行为与历史版本一致）：
    python preprocessing/prepare_data.py --config experiments/m3/data.json --output-dir data/processed/m3
    可选 --subsets smoke（逗号分隔；默认全部。manifest 始终含三集合完整 ID 清单与哈希）

M4（实验1-6 数据与图像；--mode m4）：
    python preprocessing/prepare_data.py --mode m4 --config experiments/m3/data.json \
        --role single_eval --size 100 --output-dir data/processed/m4
    python preprocessing/prepare_data.py --mode m4 --config experiments/m4/data_multi.json \
        --role multi_eval --size 30 --output-dir data/processed/m4
    python preprocessing/prepare_data.py --mode m4 --config experiments/m3/data.json \
        --role quality_dev --size 50 --output-dir data/processed/m4
    生成 data/processed/m4/{single_eval,multi_eval}/{manifest,questions,answers}.jsonl
    与共享图片目录 data/processed/m4/images/（image-root 约定为 data/processed/m4）。
    复用同一套 turns/answers 配对、标签解码、分组与分层抽样逻辑；新增原图导出
    （内嵌图 PIL 保存、外链图下载）与 m4.v1 清单/问题/答案写出。

M3 规则：
    - revision 必须是不可变 commit SHA（config 中指定）
    - turns/answers 按 interaction_id 配对，禁止 zip 假设顺序；ground_truth 来自真实 ans_full
    - 官方 ID 全局唯一则保留；不唯一则命名空间 st:<split>:<session_id>:<turn_index>，metadata 保存原编号映射
    - 按 session / 相同图像字节(SHA256) / 相同官方 image_url / 相同 query 文本分组，seed=42，同一组不跨集合
    - 按真实 domain 分布近似分层采样（组为采样单元，域配额贪心分配）
    - manifest 先最终写出，再计算原字节 SHA256；所有逐题文件引用同一 dataset_manifest_sha256
    - JSONL：UTF-8 无 BOM、ID 全 string、无 NaN/Infinity、缺值 null、schema_version="m3.v1"

已知限制：内嵌图仅识别字节级相同（SHA256）；外链图以官方 image_url 作为同一图像标识；内嵌图与外链图之间无法互认。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]  # 仓库根目录，不写死盘符

SCHEMA_VERSION = "m3.v1"


def _stable_bytes(obj: dict) -> bytes:
    """规范序列化为 UTF-8 字节：无 BOM、\\n 换行、末尾一个换行。用于计算原字节 SHA256（manifest/报告）。"""
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    return text.encode("utf-8")


def _jsonl_bytes(obj: dict) -> bytes:
    """JSONL 行：紧凑单行 JSON（协议要求一行一个 JSON 对象），UTF-8 无 BOM。"""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(path: str, require_subsets: bool = True) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        print(f"ERROR: config not found: {p}", file=sys.stderr)
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    required = ["dataset_id", "revision", "split", "seed"] + (["subsets", "subset_order"] if require_subsets else [])
    missing = [k for k in required if k not in cfg]
    if missing:
        print(f"ERROR: config missing keys: {missing}", file=sys.stderr)
        sys.exit(1)
    # revision 必须是 40 位十六进制 commit SHA
    if not (isinstance(cfg["revision"], str) and len(cfg["revision"]) == 40 and
            all(c in "0123456789abcdef" for c in cfg["revision"].lower())):
        print(f"ERROR: config revision must be an immutable 40-char commit SHA, got: {cfg['revision']!r}",
              file=sys.stderr)
        sys.exit(1)
    if cfg["seed"] != 42:
        print(f"ERROR: protocol requires seed=42, got {cfg['seed']}", file=sys.stderr)
        sys.exit(1)
    if require_subsets:
        for name in cfg["subsets"]:
            if name not in ("smoke", "dev", "eval"):
                print(f"ERROR: unknown subset {name!r} (allowed: smoke/dev/eval)", file=sys.stderr)
                sys.exit(1)
    return cfg


def decode_label(feature_names: list[str] | None, value: Any) -> Any:
    """ClassLabel 整数索引 → 官方名称；无官方映射或值缺失 → null。"""
    if value is None:
        return None
    if feature_names is not None and isinstance(value, int) and 0 <= value < len(feature_names):
        return feature_names[value]
    if isinstance(value, str):
        return value
    return value  # 解码失败保留原值并计入报告


def extract_row_turns(row: dict, label_names: dict[str, list[str] | None]) -> tuple[list[dict], list[dict], str]:
    """把一行（一个 session）解析为 turn 列表和 answer 查找表。

    兼容 v0.1.2 dict-of-columns 与旧 list-of-dicts 两种格式。
    返回 (turns, answers_lookup, format_kind)。
    """
    turns_raw = row.get("turns")
    if isinstance(turns_raw, dict):  # v0.1.2 dict-of-columns
        n = len(turns_raw.get("interaction_id", []))
        turns = [{k: (v[i] if i < len(v) else None) for k, v in turns_raw.items()} for i in range(n)]
        fmt = "dict-of-columns"
    elif isinstance(turns_raw, list):  # 旧 list-of-dicts
        turns = [dict(t) for t in turns_raw if isinstance(t, dict)]
        fmt = "list-of-dicts"
    else:
        return [], {}, "unknown"

    answers_raw = row.get("answers")
    lookup: dict[str, str] = {}
    if isinstance(answers_raw, dict):
        ids = answers_raw.get("interaction_id", [])
        anss = answers_raw.get("ans_full", [])
        for i, aid in enumerate(ids):
            if aid is not None and aid not in lookup and i < len(anss):
                lookup[str(aid)] = anss[i] if anss[i] is not None else None
    elif isinstance(answers_raw, list):
        for a in answers_raw:
            if isinstance(a, dict) and a.get("interaction_id") is not None:
                lookup.setdefault(str(a["interaction_id"]), a.get("ans_full"))

    for t in turns:
        for k in ("domain", "query_category", "dynamism", "image_quality"):
            t[k] = decode_label(label_names.get(k), t.get(k))
    return turns, lookup, fmt


def image_hash(row: dict) -> tuple[str | None, str | None, int | None, int | None]:
    """计算图像字节级 SHA256 及尺寸。返回 (hash, format, width, height)。"""
    img = row.get("image")
    if img is None:
        return None, None, None, None
    try:
        fmt = getattr(img, "format", None)
        w, h = img.size
        hsh = sha256_hex(img.tobytes())
        return hsh, fmt, w, h
    except Exception:
        return "unhashable", fmt, None, None


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("m3", "m4"), default="m3",
                        help="m3=原 M3 导出（默认，行为不变）；m4=M4 实验数据导出")
    parser.add_argument("--config", required=True, help="B 的数据配置文件（JSON）")
    parser.add_argument("--output-dir", required=True, help="输出目录，如 data/processed/m3（相对仓库根）")
    parser.add_argument("--subsets", default="smoke,dev,eval",
                        help="本次导出的子集（逗号分隔）。manifest 始终含三集合完整 ID 清单与哈希")
    parser.add_argument("--role", default="single_eval",
                        help="M4 清单角色（single_eval / multi_eval / quality_dev）")
    parser.add_argument("--size", type=int, default=100,
                        help="M4 抽样题数（standard=100 / reduced=50）")
    args = parser.parse_args(argv)
    if args.mode == "m4":
        return main_m4(args)

    cfg = load_config(args.config)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    export_subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]

    # 延迟导入：--help 不下载索引/数据
    from datasets import load_dataset

    t0 = time.time()
    ds = load_dataset(cfg["dataset_id"], revision=cfg["revision"])
    if cfg["split"] not in ds:
        print(f"ERROR: split {cfg['split']!r} not found. actual: {list(ds.keys())}", file=sys.stderr)
        sys.exit(1)
    split = ds[cfg["split"]]
    features = split.features
    label_names: dict[str, list[str] | None] = {}
    turns_feat = features.get("turns")
    if isinstance(turns_feat, dict):
        for k in ("domain", "query_category", "dynamism", "image_quality"):
            feat = turns_feat.get(k)
            if feat is not None and hasattr(feat, "names"):
                label_names[k] = list(feat.names)
            elif feat is not None and hasattr(feat, "feature") and hasattr(feat.feature, "names"):
                label_names[k] = list(feat.feature.names)  # List(ClassLabel) 解包
            else:
                label_names[k] = None
    else:
        label_names = {k: None for k in ("domain", "query_category", "dynamism", "image_quality")}

    # ---------- 逐行解析（只保留 turn 记录，不驻留图像） ----------
    rows_info: list[dict] = []      # 每行（session）的原始信息，供分组
    all_turns: list[dict] = []      # 所有 turn 记录
    counts: Counter = Counter()     # 缺失/重复等计数
    n_rows = 0
    for row in split:
        if cfg.get("max_rows") is not None and n_rows >= cfg["max_rows"]:
            break
        n_rows += 1
        session_id = str(row["session_id"]) if row.get("session_id") is not None else None
        turns, ans_lookup, fmt = extract_row_turns(row, label_names)
        ih, ifmt, iw, ihh = image_hash(row)
        url = row.get("image_url")
        uhash = sha256_hex(url.encode("utf-8")) if isinstance(url, str) and url else None
        row_idx = len(rows_info)
        rows_info.append({
            "session_id": session_id, "image_hash": ih, "image_url_hash": uhash,
            "image_format": ifmt, "image_width": iw, "image_height": ihh,
            "format": fmt, "n_turns": len(turns),
        })
        for i, t in enumerate(turns):
            iid = str(t["interaction_id"]) if t.get("interaction_id") is not None else None
            query = t.get("query")
            gt = ans_lookup.get(iid) if iid is not None else None
            if iid is None:
                counts["turn_no_interaction_id"] += 1
                continue
            if query is None or (isinstance(query, str) and not query.strip()):
                counts["empty_query_excluded"] += 1
                continue
            if gt is None:
                counts["missing_answer_excluded"] += 1
                continue
            all_turns.append({
                "interaction_id": iid, "session_id": session_id, "turn_index": i,
                "domain": t.get("domain"), "query_category": t.get("query_category"),
                "dynamism": t.get("dynamism"), "image_quality": t.get("image_quality"),
                "query": query, "ground_truth": gt, "row_idx": row_idx,
            })

    # ---------- ID 唯一性检查 ----------
    id_counter = Counter(t["interaction_id"] for t in all_turns)
    dup_ids = {k: v for k, v in id_counter.items() if v > 1}
    counts["duplicate_interaction_ids"] = len(dup_ids)
    if dup_ids:
        id_rule = "st:<split>:<session_id>:<turn_index>"
    else:
        id_rule = "official-id-kept"
    for t in all_turns:
        if t["interaction_id"] in dup_ids or len(t["interaction_id"]) == 0:
            t["final_id"] = f"st:{cfg['split']}:{t['session_id']}:{t['turn_index']}"
            t["id_renamed"] = True
        else:
            t["final_id"] = t["interaction_id"]
            t["id_renamed"] = False
    final_ids = [t["final_id"] for t in all_turns]
    if len(set(final_ids)) != len(final_ids):
        print("ERROR: final IDs still not unique after namespace rule", file=sys.stderr)
        sys.exit(1)

    # ---------- 分组：session / 相同图像字节 / 相同官方 image_url / 相同 query 文本 ----------
    uf = UnionFind(len(rows_info))
    img_map: dict[str, int] = {}
    url_map: dict[str, int] = {}
    q_map: dict[str, list[int]] = {}
    for ri, info in enumerate(rows_info):
        if info["image_hash"] is not None:
            if info["image_hash"] in img_map:
                uf.union(ri, img_map[info["image_hash"]])
            else:
                img_map[info["image_hash"]] = ri
    for ri, info in enumerate(rows_info):
        if info["image_url_hash"] is not None:
            if info["image_url_hash"] in url_map:
                uf.union(ri, url_map[info["image_url_hash"]])
            else:
                url_map[info["image_url_hash"]] = ri
    for t in all_turns:
        q_map.setdefault(t["query"], []).append(t["row_idx"])
    for ridxs in q_map.values():
        for j in range(1, len(ridxs)):
            uf.union(ridxs[0], ridxs[j])

    groups: dict[int, list[dict]] = {}
    for t in all_turns:
        g = uf.find(t["row_idx"])
        groups.setdefault(g, []).append(t)
    group_list = [{"turns": ts} for ts in groups.values()]
    for g in group_list:
        doms = Counter(t["domain"] for t in g["turns"] if t["domain"] is not None)
        g["domain"] = doms.most_common(1)[0][0] if doms else None

    # ---------- 按真实 domain 分布近似分层，seed=42 ----------
    rng = random.Random(cfg["seed"])
    rng.shuffle(group_list)
    targets = cfg["subsets"]
    order = cfg["subset_order"]
    n_valid = len(all_turns)
    dom_props = Counter(t["domain"] for t in all_turns if t["domain"] is not None)
    quota: dict[str, Counter] = {}
    for s in order:
        q = Counter({d: round(dom_props[d] / n_valid * targets[s]) for d in dom_props})
        diff = targets[s] - sum(q.values())
        if diff != 0 and dom_props:
            top = dom_props.most_common(1)[0][0]
            q[top] += diff
        quota[s] = q
    assigned: dict[str, Counter] = {s: Counter() for s in order}
    totals: dict[str, int] = {s: 0 for s in order}
    for g in group_list:
        d = g["domain"]
        best_s, best_def = None, -float("inf")
        for s in order:
            if totals[s] >= targets[s]:
                continue
            deficit = quota[s].get(d, 0) - assigned[s].get(d, 0)
            if deficit > best_def:
                best_def, best_s = deficit, s
        if best_s is None:
            break
        n = len(g["turns"])
        for t in g["turns"]:
            t["subset"] = best_s
        assigned[best_s][d] = assigned[best_s].get(d, 0) + n
        totals[best_s] += n

    # ---------- 写 manifest（先最终写出，再计算原字节 SHA256） ----------
    subset_ids = {s: sorted(t["final_id"] for t in all_turns if t.get("subset") == s) for s in order}
    grouping_desc = (
        "union-find groups over session, identical image (embedded byte SHA256 or official image_url) "
        "and identical query text; seed=42 shuffled order with per-domain quota greedy assignment to "
        "smoke/dev/eval; groups never cross subsets; subset closes at target size"
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "data_origin": "official",
        "dataset_id": cfg["dataset_id"],
        "revision": cfg["revision"],
        "split": cfg["split"],
        "seed": cfg["seed"],
        "grouping": grouping_desc,
        "id_rule": id_rule,
        "subsets": {s: {"ids": subset_ids[s], "count": len(subset_ids[s])} for s in order},
    }
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_bytes = _stable_bytes(manifest)
    manifest_sha = sha256_hex(manifest_bytes)
    manifest_path = out_root / "manifest.json"
    with open(manifest_path, "wb") as f:
        f.write(manifest_bytes)

    # ---------- 写逐题文件 ----------
    turn_by_id = {t["final_id"]: t for t in all_turns}
    for s in export_subsets:
        sdir = out_root / s
        sdir.mkdir(parents=True, exist_ok=True)
        ids = subset_ids[s]
        with open(sdir / "questions.jsonl", "wb") as fq, \
             open(sdir / "answers.jsonl", "wb") as fa, \
             open(sdir / "metadata.jsonl", "wb") as fm:
            for iid in ids:
                t = turn_by_id[iid]
                base = {"schema_version": SCHEMA_VERSION, "subset": s,
                        "interaction_id": iid, "dataset_manifest_sha256": manifest_sha}
                fq.write(_jsonl_bytes({**base, "session_id": t["session_id"], "query": t["query"]}))
                fa.write(_jsonl_bytes({**base, "ground_truth": t["ground_truth"]}))
                src = rows_info[t["row_idx"]]
                meta = {
                    **base,
                    "session_id": t["session_id"],
                    "source_interaction_id": t["interaction_id"],
                    "source_dataset": cfg["dataset_id"],
                    "source_split": cfg["split"],
                    "source_revision": cfg["revision"],
                    "turn_index": t["turn_index"],
                    "domain": t["domain"],
                    "query_category": t["query_category"],
                    "image_group_id": (
                        f"img:{src['image_hash'][:16]}" if src["image_hash"]
                        else (f"url:{src['image_url_hash'][:16]}" if src["image_url_hash"] else None)
                    ),
                    "is_egocentric": None,  # 官方无此字段
                    # metadata 额外统计字段
                    "dynamism": t["dynamism"],
                    "image_quality": t["image_quality"],
                    "image_sha256": src["image_hash"],
                    "image_format": src["image_format"],
                    "image_width": src["image_width"],
                    "image_height": src["image_height"],
                }
                fm.write(_jsonl_bytes(meta))

    # 控制台打印统计信息
    print(json.dumps({
        "manifest_sha256": manifest_sha,
        "subset_actual_turns": totals,
        "turns_parsed": len(all_turns),
        "groups": len(group_list),
        "exclusions": dict(counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    print(f"manifest written: {manifest_path}")
    return 0


_PIL_EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp", "TIFF": "tiff"}


def _download_image(url: str, cache: dict) -> bytes | None:
    """下载外链图原始字节（超时+重试1次），结果缓存；失败为 None。"""
    if url not in cache:
        import urllib.request
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (CRAG-MM M4 data prep; coursework)"})
        data = None
        for _ in range(2):
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                break
            except Exception:
                continue
        cache[url] = data
    return cache[url]


def _export_clean_image(split, row_idx: int, images_dir: Path, dedup: dict,
                        url_cache: dict, url_files: dict) -> tuple[str, str, bool] | None:
    """导出选定行的原图到共享 images 目录，返回 (相对 image_path, 文件字节 SHA256, 本次是否新建文件)。

    内嵌图：PIL 保存（保持原格式，同像素内容去重只存一份）；外链图：下载原始字节
    保存（同 URL 去重）。失败返回 None（由上层补抽）。created 标记供上层在组失败时回滚。
    """
    row = split[row_idx]
    img = row.get("image")
    if img is not None:
        try:
            ph = sha256_hex(img.tobytes())
        except Exception:
            ph = None
        if ph and ph in dedup:
            rel, h = dedup[ph]
            return rel, h, False
        fmt = getattr(img, "format", None)
        ext = _PIL_EXT.get(fmt.upper()) if fmt else None
        path = images_dir / f"{(ph or 'row' + str(row_idx))}.{ext or 'jpg'}"
        try:
            if fmt and ext:
                img.save(path, format=fmt)
            else:
                img.convert("RGB").save(path, format="JPEG")
        except Exception:
            try:
                path = images_dir / f"{(ph or 'row' + str(row_idx))}.jpg"
                img.convert("RGB").save(path, format="JPEG")
            except Exception:
                return None
        h = sha256_hex(path.read_bytes())
        rel = "images/" + path.name
        if ph:
            dedup[ph] = (rel, h)
        return rel, h, True

    url = row.get("image_url")
    if isinstance(url, str) and url:
        if url in url_files:
            rel, h = url_files[url]
            return rel, h, False
        data = _download_image(url, url_cache)
        if not data:
            return None
        import io
        from PIL import Image as PILImage
        try:
            probe = PILImage.open(io.BytesIO(data))
            probe.load()
            fmt = probe.format
        except Exception:
            return None
        ext = _PIL_EXT.get(fmt.upper()) if fmt else "jpg"
        h = sha256_hex(data)
        path = images_dir / f"{h}.{ext}"
        if not path.exists():
            path.write_bytes(data)
        rel = "images/" + path.name
        url_files[url] = (rel, h)
        return rel, h, True
    return None


def _label_names(features) -> dict:
    """从 features 提取 turns 内 ClassLabel 的官方名称映射（M4 共用）。"""
    label_names: dict = {}
    turns_feat = features.get("turns")
    if isinstance(turns_feat, dict):
        for k in ("domain", "query_category", "dynamism", "image_quality"):
            feat = turns_feat.get(k)
            if feat is not None and hasattr(feat, "names"):
                label_names[k] = list(feat.names)
            elif feat is not None and hasattr(feat, "feature") and hasattr(feat.feature, "names"):
                label_names[k] = list(feat.feature.names)
            else:
                label_names[k] = None
    else:
        label_names = {k: None for k in ("domain", "query_category", "dynamism", "image_quality")}
    return label_names


def _load_m4_split(cfg: dict):
    """加载 M4 数据集 split，返回 (split, label_names)。"""
    from datasets import load_dataset
    ds = load_dataset(cfg["dataset_id"], revision=cfg["revision"])
    if cfg["split"] not in ds:
        print(f"ERROR: split {cfg['split']!r} not found. actual: {list(ds.keys())}", file=sys.stderr)
        sys.exit(1)
    split = ds[cfg["split"]]
    return split, _label_names(split.features)


def _parse_rows(split, label_names: dict) -> tuple[list, list, Counter]:
    """逐行解析数据集（M4 共用）：返回 (rows_info, all_turns, counts)。

    按 interaction_id 配对答案；剔除空 query/无答案/无标签的轮次（多轮模式下由上层
    再按会话完整性整体剔除）。
    """
    rows_info: list = []
    all_turns: list = []
    counts: Counter = Counter()
    n_rows = 0
    for row in split:
        n_rows += 1
        session_id = str(row["session_id"]) if row.get("session_id") is not None else None
        turns, ans_lookup, fmt = extract_row_turns(row, label_names)
        ih, ifmt, iw, ihh = image_hash(row)
        url = row.get("image_url")
        uhash = sha256_hex(url.encode("utf-8")) if isinstance(url, str) and url else None
        row_idx = len(rows_info)
        rows_info.append({
            "session_id": session_id, "image_hash": ih, "image_url_hash": uhash,
            "image_format": ifmt, "image_width": iw, "image_height": ihh,
            "format": fmt, "n_turns": len(turns),
        })
        for i, t in enumerate(turns):
            iid = str(t["interaction_id"]) if t.get("interaction_id") is not None else None
            query = t.get("query")
            gt = ans_lookup.get(iid) if iid is not None else None
            if iid is None:
                counts["turn_no_interaction_id"] += 1
                continue
            if query is None or (isinstance(query, str) and not query.strip()):
                counts["empty_query_excluded"] += 1
                continue
            if gt is None:
                counts["missing_answer_excluded"] += 1
                continue
            if t.get("domain") is None or t.get("query_category") is None:
                counts["missing_label_excluded"] += 1
                continue
            sid = session_id if session_id else iid  # 单轮可用稳定单题会话标识
            all_turns.append({
                "interaction_id": iid, "session_id": sid, "turn_index": i,
                "domain": t.get("domain"), "query_category": t.get("query_category"),
                "image_quality": t.get("image_quality"),
                "query": query, "ground_truth": str(gt), "row_idx": row_idx,
            })
    return rows_info, all_turns, counts


def _assign_ids(all_turns: list, cfg: dict) -> Counter:
    """ID 唯一性处理（同 M3 规则），返回补计数。"""
    id_counter = Counter(t["interaction_id"] for t in all_turns)
    dup_ids = {k: v for k, v in id_counter.items() if v > 1}
    for t in all_turns:
        if t["interaction_id"] in dup_ids or len(t["interaction_id"]) == 0:
            t["final_id"] = f"st:{cfg['split']}:{t['session_id']}:{t['turn_index']}"
        else:
            t["final_id"] = t["interaction_id"]
    return Counter({"duplicate_interaction_ids": len(dup_ids)})


def _build_groups(rows_info: list, all_turns: list) -> list:
    """union-find 分组（同 M3：session / 相同图像字节 / 相同官方 URL / 相同 query 文本）。"""
    uf = UnionFind(len(rows_info))
    img_map: dict = {}
    url_map: dict = {}
    q_map: dict = {}
    for ri, info in enumerate(rows_info):
        if info["image_hash"] is not None:
            if info["image_hash"] in img_map:
                uf.union(ri, img_map[info["image_hash"]])
            else:
                img_map[info["image_hash"]] = ri
    for ri, info in enumerate(rows_info):
        if info["image_url_hash"] is not None:
            if info["image_url_hash"] in url_map:
                uf.union(ri, url_map[info["image_url_hash"]])
            else:
                url_map[info["image_url_hash"]] = ri
    for t in all_turns:
        q_map.setdefault(t["query"], []).append(t["row_idx"])
    for ridxs in q_map.values():
        for j in range(1, len(ridxs)):
            uf.union(ridxs[0], ridxs[j])

    groups: dict = {}
    for t in all_turns:
        g = uf.find(t["row_idx"])
        groups.setdefault(g, []).append(t)
    group_list = [{"turns": ts} for ts in groups.values()]
    for g in group_list:
        doms = Counter(t["domain"] for t in g["turns"] if t["domain"] is not None)
        g["domain"] = doms.most_common(1)[0][0] if doms else None
    return group_list


def main_m4(args) -> int:
    """M4 导出入口：single_eval（实验1）或 multi_eval（实验2）。"""
    cfg = load_config(args.config, require_subsets=False)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    if args.size < 1:
        print("ERROR: --size must be >= 1", file=sys.stderr)
        return 2
    if args.role == "single_eval":
        return _main_single_eval(args, cfg, out_root)
    if args.role == "multi_eval":
        return _main_multi_eval(args, cfg, out_root)
    if args.role == "quality_dev":
        return _main_quality_dev(args, cfg, out_root)
    print(f"ERROR: M4 role {args.role!r} not implemented (single_eval / multi_eval / quality_dev)",
          file=sys.stderr)
    return 2


def _main_single_eval(args, cfg, out_root) -> int:
    """实验1：单轮 100 题全 eval，每题一张图片。"""
    size = args.size
    t0 = time.time()
    split, label_names = _load_m4_split(cfg)
    rows_info, all_turns, counts = _parse_rows(split, label_names)
    counts.update(_assign_ids(all_turns, cfg))
    group_list = _build_groups(rows_info, all_turns)

    # ---------- 分层抽样：按域配额贪心 + 图不可用补抽（seed=42） ----------
    rng = random.Random(cfg["seed"])
    rng.shuffle(group_list)
    n_valid = len(all_turns)
    dom_props = Counter(t["domain"] for t in all_turns if t["domain"] is not None)
    quota: Counter = Counter({d: round(dom_props[d] / n_valid * size) for d in dom_props})
    diff = size - sum(quota.values())
    if diff != 0 and dom_props:
        quota[dom_props.most_common(1)[0][0]] += diff

    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dedup: dict = {}          # 内嵌图像素哈希 → (相对路径, 文件哈希)
    url_cache: dict = {}      # URL → 原始字节 | None
    url_files: dict = {}      # URL → (相对路径, 文件哈希)
    row_files: dict = {}      # row_idx → (相对路径, 文件哈希)

    def group_ok(g: dict) -> bool:
        """检查并导出组内所有行的图片；任一行失败则回滚本次新建文件后返回 False。"""
        newly: list[tuple[int, str, bool]] = []

        def rollback() -> None:
            for _ri, rel, created in newly:
                row_files.pop(_ri, None)
                if not created:
                    continue
                p = images_dir / rel.split("/", 1)[1]
                try:
                    p.unlink()
                except OSError:
                    pass
                for ph, (r, h) in list(dedup.items()):
                    if r == rel:
                        del dedup[ph]
                for u, (r, h) in list(url_files.items()):
                    if r == rel:
                        del url_files[u]

        for t in g["turns"]:
            ri = t["row_idx"]
            if ri in row_files:
                continue
            res = _export_clean_image(split, ri, images_dir, dedup, url_cache, url_files)
            if res is None:
                rollback()
                return False
            row_files[ri] = (res[0], res[1])
            newly.append((ri, res[0], res[2]))
        return True

    selected: list[dict] = []
    assigned: Counter = Counter()
    total = 0
    for g in group_list:  # 第一轮：按域配额
        if total >= size:
            break
        d = g["domain"]
        if d is None or assigned.get(d, 0) >= quota.get(d, 0):
            continue
        if not group_ok(g):
            counts["image_unavailable_excluded"] += 1
            continue
        selected.append(g)
        assigned[d] += len(g["turns"])
        total += len(g["turns"])
    for g in group_list:  # 第二轮：补抽（配额已满或图不可用的兜底）
        if total >= size:
            break
        if g in selected:
            continue
        if not group_ok(g):
            counts["image_unavailable_excluded"] += 1
            continue
        selected.append(g)
        total += len(g["turns"])
        if g["domain"] is not None:
            assigned[g["domain"]] += len(g["turns"])
    if total < size:
        print(f"ERROR: only {total}/{size} questions with readable images available", file=sys.stderr)
        return 2

    # ---------- 写 manifest（先最终写出，再算原字节 SHA256） ----------
    samples = []
    for g in selected:
        for t in sorted(g["turns"], key=lambda x: x["turn_index"]):
            rel, h = row_files[t["row_idx"]]
            samples.append({
                "interaction_id": t["final_id"],
                "session_id": t["session_id"],
                "turn_index": int(t["turn_index"]),
                "split": "eval",
                "domain": t["domain"],
                "query_category": t["query_category"],
                "image_group_id": "img:" + h[:16],
                "images": {"clean": {"image_path": rel, "image_sha256": h}},
            })
    samples.sort(key=lambda s: s["interaction_id"])
    manifest = {
        "schema_version": "m4.v1",
        "classification": "official",
        "dataset_id": cfg["dataset_id"],
        "revision": cfg["revision"],
        "samples": samples,
    }
    role_dir = out_root / "single_eval"
    role_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = _stable_bytes(manifest)
    manifest_sha = sha256_hex(manifest_bytes)
    (role_dir / "manifest.json").write_bytes(manifest_bytes)

    # ---------- 写 questions / answers（m4.v1） ----------
    turn_by_id = {t["final_id"]: t for g in selected for t in g["turns"]}
    with open(role_dir / "questions.jsonl", "wb") as fq, \
         open(role_dir / "answers.jsonl", "wb") as fa:
        for s in samples:
            iid = s["interaction_id"]
            base = {"schema_version": "m4.v1", "manifest_sha256": manifest_sha,
                    "interaction_id": iid, "session_id": s["session_id"],
                    "turn_index": s["turn_index"], "split": "eval"}
            fq.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"],
                                   "query": turn_by_id[iid]["query"]}))
            fa.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"],
                                   "answer": turn_by_id[iid]["ground_truth"]}))

    n_embedded = sum(1 for g in selected for t in g["turns"]
                     if rows_info[t["row_idx"]]["image_hash"] is not None)
    n_external = len(samples) - n_embedded
    print(json.dumps({
        "role": "single_eval",
        "size_requested": size,
        "size_actual": len(samples),
        "manifest_sha256": manifest_sha,
        "image_root": "data/processed/m4",
        "images_dir": str(images_dir),
        "embedded_images": n_embedded,
        "external_images": n_external,
        "image_files": len(list(images_dir.iterdir())),
        "exclusions": dict(counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    print(f"manifest written: {role_dir / 'manifest.json'}")
    return 0


def _main_multi_eval(args, cfg, out_root) -> int:
    """实验2：按会话抽样（size=会话数），完整会话全 eval，同会话各轮共用一张原图。"""
    size = args.size
    t0 = time.time()
    split, label_names = _load_m4_split(cfg)
    rows_info, all_turns, counts = _parse_rows(split, label_names)

    # ---------- 会话完整性：任一轮缺失/无 session → 整会话剔除（验收器要求轮次 0..n-1 完整） ----------
    kept_per_row = Counter(t["row_idx"] for t in all_turns)
    bad_rows = {ri for ri, info in enumerate(rows_info)
                if info["session_id"] is None or kept_per_row.get(ri, 0) != info["n_turns"]}
    counts["incomplete_session_excluded"] = len(bad_rows)
    all_turns = [t for t in all_turns if t["row_idx"] not in bad_rows]

    counts.update(_assign_ids(all_turns, cfg))
    group_list = _build_groups(rows_info, all_turns)

    # ---------- 分层抽样：按会话 domain 配额贪心 + 图不可用补抽（seed=42） ----------
    rng = random.Random(cfg["seed"])
    rng.shuffle(group_list)
    sessions = len({t["row_idx"] for t in all_turns})
    row_dom: dict = {}
    for t in all_turns:
        row_dom.setdefault(t["row_idx"], []).append(t["domain"])
    for ri, doms in row_dom.items():
        valid = [d for d in doms if d is not None]
        row_dom[ri] = Counter(valid).most_common(1)[0][0] if valid else None
    dom_sessions = Counter(d for d in row_dom.values() if d is not None)
    quota: Counter = Counter({d: round(dom_sessions[d] / sessions * size) for d in dom_sessions})
    diff = size - sum(quota.values())
    if diff != 0 and dom_sessions:
        quota[dom_sessions.most_common(1)[0][0]] += diff

    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dedup: dict = {}          # 内嵌图像素哈希 → (相对路径, 文件哈希)
    url_cache: dict = {}      # URL → 原始字节 | None
    url_files: dict = {}      # URL → (相对路径, 文件哈希)
    row_files: dict = {}      # row_idx → (相对路径, 文件哈希)

    def group_ok(g: dict) -> bool:
        """检查并导出组内所有会话的图片；任一会话失败则回滚本次新建文件后返回 False。"""
        newly: list[tuple[int, str, bool]] = []

        def rollback() -> None:
            for _ri, rel, created in newly:
                row_files.pop(_ri, None)
                if not created:
                    continue
                p = images_dir / rel.split("/", 1)[1]
                try:
                    p.unlink()
                except OSError:
                    pass
                for ph, (r, h) in list(dedup.items()):
                    if r == rel:
                        del dedup[ph]
                for u, (r, h) in list(url_files.items()):
                    if r == rel:
                        del url_files[u]

        for t in g["turns"]:
            ri = t["row_idx"]
            if ri in row_files:
                continue
            res = _export_clean_image(split, ri, images_dir, dedup, url_cache, url_files)
            if res is None:
                rollback()
                return False
            row_files[ri] = (res[0], res[1])
            newly.append((ri, res[0], res[2]))
        return True

    def group_sessions(g: dict) -> int:
        return len({t["row_idx"] for t in g["turns"]})

    def group_dom(g: dict) -> str | None:
        doms = Counter(row_dom.get(t["row_idx"]) for t in g["turns"])
        doms.pop(None, None)
        return doms.most_common(1)[0][0] if doms else None

    selected: list[dict] = []
    assigned: Counter = Counter()
    total = 0
    for g in group_list:  # 第一轮：按会话 domain 配额
        if total >= size:
            break
        d = group_dom(g)
        if d is None or assigned.get(d, 0) >= quota.get(d, 0):
            continue
        if not group_ok(g):
            counts["image_unavailable_excluded"] += 1
            continue
        selected.append(g)
        assigned[d] += group_sessions(g)
        total += group_sessions(g)
    for g in group_list:  # 第二轮：补抽（配额已满或图不可用的兜底）
        if total >= size:
            break
        if g in selected:
            continue
        if not group_ok(g):
            counts["image_unavailable_excluded"] += 1
            continue
        selected.append(g)
        total += group_sessions(g)
        d = group_dom(g)
        if d is not None:
            assigned[d] += group_sessions(g)
    if total < size:
        print(f"ERROR: only {total}/{size} complete sessions with readable images", file=sys.stderr)
        return 2

    # ---------- 写 manifest（会话内按轮次顺序；先最终写出，再算原字节 SHA256） ----------
    samples = []
    for g in selected:
        for t in sorted(g["turns"], key=lambda x: (x["session_id"], x["turn_index"])):
            rel, h = row_files[t["row_idx"]]
            samples.append({
                "interaction_id": t["final_id"],
                "session_id": t["session_id"],
                "turn_index": int(t["turn_index"]),
                "split": "eval",
                "domain": t["domain"],
                "query_category": t["query_category"],
                "image_group_id": "img:" + h[:16],
                "images": {"clean": {"image_path": rel, "image_sha256": h}},
            })
    samples.sort(key=lambda s: (s["session_id"], s["turn_index"]))
    manifest = {
        "schema_version": "m4.v1",
        "classification": "official",
        "dataset_id": cfg["dataset_id"],
        "revision": cfg["revision"],
        "samples": samples,
    }
    role_dir = out_root / "multi_eval"
    role_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = _stable_bytes(manifest)
    manifest_sha = sha256_hex(manifest_bytes)
    (role_dir / "manifest.json").write_bytes(manifest_bytes)

    # ---------- 写 questions / answers（m4.v1） ----------
    turn_by_id = {t["final_id"]: t for g in selected for t in g["turns"]}
    with open(role_dir / "questions.jsonl", "wb") as fq, \
         open(role_dir / "answers.jsonl", "wb") as fa:
        for s in samples:
            iid = s["interaction_id"]
            base = {"schema_version": "m4.v1", "manifest_sha256": manifest_sha,
                    "interaction_id": iid, "session_id": s["session_id"],
                    "turn_index": s["turn_index"], "split": "eval"}
            fq.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"],
                                   "query": turn_by_id[iid]["query"]}))
            fa.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"],
                                   "answer": turn_by_id[iid]["ground_truth"]}))

    sel_rows = {t["row_idx"] for g in selected for t in g["turns"]}
    n_embedded = sum(1 for ri in sel_rows if rows_info[ri]["image_hash"] is not None)
    n_external = len(sel_rows) - n_embedded
    print(json.dumps({
        "role": "multi_eval",
        "size_requested_sessions": size,
        "sessions_actual": len(sel_rows),
        "turns_actual": len(samples),
        "manifest_sha256": manifest_sha,
        "image_root": "data/processed/m4",
        "images_dir": str(images_dir),
        "embedded_images": n_embedded,
        "external_images": n_external,
        "image_files": len(list(images_dir.iterdir())),
        "exclusions": dict(counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    print(f"manifest written: {role_dir / 'manifest.json'}")
    return 0


def _image_proxies(img) -> dict:
    """亮度（灰度均值）与清晰度（3x3 拉普拉斯方差）；与 eda.py._image_proxies 同定义。"""
    import numpy as np
    from PIL import ImageFilter

    gray = img.convert("L")
    brightness = float(np.asarray(gray, dtype=np.float64).mean())
    lap = gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1))
    sharpness = float(np.asarray(lap, dtype=np.float64).var())
    return {"brightness": round(brightness, 4), "sharpness": round(sharpness, 4)}


def _main_quality_dev(args, cfg, out_root) -> int:
    """实验6：quality_dev 开发清单（官方 normal 内嵌图，排除实验1 与扰动校准图，split=dev）。

    产出 manifest/questions/answers + quality_clean.jsonl（clean 档亮度/清晰度，
    组长 calibrate-quality 算 20% 分位阈值用）。
    """
    from PIL import Image

    size = args.size
    t0 = time.time()
    exp1_ids = set()
    exp1_manifest = out_root / "single_eval" / "manifest.json"
    if exp1_manifest.exists():
        m1 = json.load(open(exp1_manifest, encoding="utf-8"))
        exp1_ids = {s["interaction_id"] for s in m1["samples"]}

    split, label_names = _load_m4_split(cfg)
    rows_info, all_turns, counts = _parse_rows(split, label_names)

    # 候选池：官方 normal 标签 + 内嵌图 + 排除实验1 已跑题
    pool = [t for t in all_turns
            if t.get("image_quality") == "normal"
            and t["interaction_id"] not in exp1_ids
            and rows_info[t["row_idx"]]["image_hash"] is not None]

    # 排除图像与任何 eval 清单字节级重合的行（eval 清单文件名 stem = 像素哈希，零额外解码）
    eval_stems = set()
    for role in ("single_eval", "multi_eval", "robust_eval", "target_test"):
        p = out_root / role / "manifest.json"
        if not p.exists():
            continue
        m = json.load(open(p, encoding="utf-8"))
        for s in m["samples"]:
            for info in s["images"].values():
                eval_stems.add(Path(info["image_path"]).stem)
    image_leak_excluded = [t for t in pool if rows_info[t["row_idx"]]["image_hash"] in eval_stems]
    pool = [t for t in pool if rows_info[t["row_idx"]]["image_hash"] not in eval_stems]

    # 排除扰动校准的 30 张开发图（与 _calibrate_perturbation 同口径复现）
    normal_turns = [t for t in all_turns if t.get("image_quality") == "normal"]
    rng = random.Random(42)
    rng.shuffle(normal_turns)
    calib_ids = set()
    for t in normal_turns:
        if rows_info[t["row_idx"]]["image_hash"] is None:
            continue
        calib_ids.add(t["interaction_id"])
        if len(calib_ids) >= 30:
            break
    calib_overlap = [t["interaction_id"] for t in pool if t["interaction_id"] in calib_ids]
    pool2 = [t for t in pool if t["interaction_id"] not in calib_ids]

    # 组长口径：排序后 random.Random(42).sample
    ids = sorted(t["interaction_id"] for t in pool2)
    if len(ids) < size:
        print(f"ERROR: only {len(ids)}/{size} quality_dev candidates", file=sys.stderr)
        return 2
    selected = random.Random(42).sample(ids, size)
    sel_turns = {t["interaction_id"]: t for t in pool2}

    # 图片导出 + manifest
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dedup, url_cache, url_files, row_files = {}, {}, {}, {}
    samples = []
    for iid in sorted(selected):
        t = sel_turns[iid]
        res = _export_clean_image(split, t["row_idx"], images_dir, dedup, url_cache, url_files)
        if res is None:
            print(f"ERROR: image export failed: {iid}", file=sys.stderr)
            return 2
        rel, h = res[0], res[1]
        samples.append({
            "interaction_id": iid,
            "session_id": t["session_id"],
            "turn_index": int(t["turn_index"]),
            "split": "dev",
            "domain": t["domain"],
            "query_category": t["query_category"],
            "image_group_id": "img:" + h[:16],
            "images": {"clean": {"image_path": rel, "image_sha256": h}},
        })
    manifest = {
        "schema_version": "m4.v1",
        "classification": "official",
        "dataset_id": cfg["dataset_id"],
        "revision": cfg["revision"],
        "samples": samples,
    }
    role_dir = out_root / "quality_dev"
    role_dir.mkdir(parents=True, exist_ok=True)
    mb = _stable_bytes(manifest)
    msha = sha256_hex(mb)
    (role_dir / "manifest.json").write_bytes(mb)

    with open(role_dir / "questions.jsonl", "wb") as fq, \
         open(role_dir / "answers.jsonl", "wb") as fa, \
         open(role_dir / "quality_clean.jsonl", "wb") as fql:
        for s in samples:
            iid = s["interaction_id"]
            t = sel_turns[iid]
            base = {"schema_version": "m4.v1", "manifest_sha256": msha,
                    "interaction_id": iid, "session_id": s["session_id"],
                    "turn_index": s["turn_index"], "split": "dev"}
            fq.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"], "query": t["query"]}))
            fa.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"], "answer": t["ground_truth"]}))
            with Image.open(out_root / s["images"]["clean"]["image_path"]) as qimg:
                qimg.load()
                px = _image_proxies(qimg)
            fql.write(_jsonl_bytes({
                "schema_version": "m4.v1",
                "interaction_id": iid,
                "manifest_sha256": msha,
                "split": "dev",
                "image_variant": "clean",
                "image_sha256": s["images"]["clean"]["image_sha256"],
                "status": "ok",
                **px,
            }))

    print(json.dumps({
        "role": "quality_dev",
        "size_requested": size,
        "size_actual": len(samples),
        "pool_normal_embedded": len(pool) + len(image_leak_excluded),
        "calibration_overlap_excluded": len(calib_overlap),
        "eval_image_overlap_excluded": len(image_leak_excluded),
        "manifest_sha256": msha,
        "quality_rows": len(samples),
        "exclusions": dict(counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    print(f"manifest written: {role_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
