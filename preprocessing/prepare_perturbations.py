"""B 岗位正式交付物：实验4 图像扰动生成 + robust_eval 数据包（m4.v1）。

生成（相对仓库根目录）：
    data/processed/m4/robust_eval/{manifest,questions,answers,variants}.jsonl
    扰动图片写入共享目录 data/processed/m4/images/（image-root 约定 = data/processed/m4）

CLI：
    python preprocessing/prepare_perturbations.py --size 50 --output-dir data/processed/m4

规则：
    - 题目来源（实验1 single_eval 清单中官方 image_quality=normal 的题，先排除与扰动校准开发图重叠的
      题号，再按字符串排序、用 random.Random(42).sample 抽 --size 题，全部 split=eval
    - clean 变体：直接引用实验1 的图片文件（同路径、同字节 SHA256，不重新导出）
    - 每个版本（含 clean）输出实际质量值 brightness/sharpness（eda.py _image_proxies
      同定义：灰度均值 / 3x3 拉普拉斯方差），写入 quality.jsonl
    - 扰动参数写死在本文件 VARIANT_PARAMS（2026-12-01 与组长确定）：
        blur            = 运动模糊 长度 L=5   （官方 blurred 锚点对齐档，960x1280 消费尺度校准）
        blur_strong     = 运动模糊 长度 L=21  （设计档，明显拖影）
        low_light       = Brightness factor 0.58         （官方 low light 锚点闭式解）
        low_light_strong= Brightness factor 0.25         （设计档，更黑）
        occlusion       = 中心矩形 0.4x0.4 纯黑           （设计档，不校准）
    - 输出 PNG、保持原尺寸；扰动从 clean 独立生成（不链式叠加）；全部参数确定、无随机
    - 质检（每张变体硬校验）：可解码、尺寸与 clean 一致、像素确实变化、PNG 格式
    - variants.jsonl 记录每张变体的实际参数/哈希/官方质量标签（审计清单，交 C/D/E）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from preprocessing.prepare_data import _jsonl_bytes, _load_m4_split, _stable_bytes, sha256_hex

DATASET_ID = "crag-mm-2025/crag-mm-single-turn-public"
REVISION = "e3a061380b9e5c7cab76f6001173872fe9149081"

# 扰动参数（写死，2026-12-01 与组长确定；变体名与 contracts/m4.py IMAGE_VARIANTS 一致）
VARIANT_PARAMS = {
    "blur": {"method": "motion_blur", "params": {"length": 5}},
    "blur_strong": {"method": "motion_blur", "params": {"length": 21}},
    "low_light": {"method": "Brightness", "params": {"factor": 0.58}},
    "low_light_strong": {"method": "Brightness", "params": {"factor": 0.25}},
    "occlusion": {"method": "center_rectangle",
                  "params": {"width_fraction": 0.4, "height_fraction": 0.4, "fill_rgb": [0, 0, 0]}},
}
VARIANT_ORDER = ["blur", "blur_strong", "low_light", "low_light_strong", "occlusion"]


def _decode_quality_names(features):
    tf = features.get("turns")
    if not isinstance(tf, dict):
        return None
    f = tf.get("image_quality")
    if f is not None and hasattr(f, "names"):
        return list(f.names)
    if f is not None and hasattr(f, "feature") and hasattr(f.feature, "names"):
        return list(f.feature.names)
    return None


def build_quality_lookup(split) -> dict:
    """interaction_id -> 官方 image_quality 标签（只读标签，不解码图像）。"""
    names = _decode_quality_names(split.features)

    def dec(v):
        if names and isinstance(v, int) and 0 <= v < len(names):
            return names[v]
        return v

    lookup = {}
    row_idx = {}
    for idx, row in enumerate(split):
        turns = row.get("turns")
        if not isinstance(turns, dict):
            continue
        ids = turns.get("interaction_id", [])
        quals = turns.get("image_quality", [None] * len(ids))
        for i, iid in enumerate(ids):
            if iid is None:
                continue
            sid = str(iid)
            lookup[sid] = dec(quals[i] if i < len(quals) else None)
            row_idx[sid] = idx
    return lookup, row_idx


def apply_variant(img, method: str, params: dict):
    """从 clean 独立生成单个扰动变体。"""
    import numpy as np
    from PIL import Image, ImageEnhance

    if method == "motion_blur":
        # 横向运动模糊：滑动窗口均值（cumsum 实现，确定性无随机）
        L = int(params["length"])
        arr = np.asarray(img, dtype=np.float64)
        lo = L // 2
        hi = L - lo  # 左补 lo、右补 L-lo，总宽 W+L，窗口像素 i 覆盖 [i-lo, i+hi)
        padded = np.pad(arr, ((0, 0), (lo, hi), (0, 0)), mode="edge")
        cs = np.cumsum(padded, axis=1)
        out = (cs[:, L:, :] - cs[:, :-L, :]) / L
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if method == "Brightness":
        return ImageEnhance.Brightness(img).enhance(params["factor"])
    if method == "center_rectangle":
        w, h = img.size
        w2 = int(w * params["width_fraction"])
        h2 = int(h * params["height_fraction"])
        out = img.copy()
        black = Image.new("RGB", (w2, h2), tuple(params["fill_rgb"]))
        out.paste(black, ((w - w2) // 2, (h - h2) // 2))
        return out
    raise ValueError(f"unknown method {method!r}")


def qc_variant(path: Path, clean_path: Path, method: str) -> dict:
    """硬校验：可解码、PNG、尺寸一致、像素确实变化。返回变化比例。"""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        img.load()
        fmt = img.format
        size = img.size
    if fmt != "PNG":
        raise RuntimeError(f"{path.name}: not PNG (got {fmt})")
    with Image.open(clean_path) as cimg:
        cimg.load()
        csize = cimg.size
        carr = np.asarray(cimg.convert("RGB"))
    if size != csize:
        raise RuntimeError(f"{path.name}: size {size} != clean {csize}")
    arr = np.asarray(Image.open(path).convert("RGB"))
    changed = float(np.any(arr != carr, axis=2).mean())
    # 按扰动类型设阈值：运动模糊为滑动均值，8-bit 下变化比例视长度而定
    if method == "center_rectangle":
        if not (0.10 <= changed <= 0.22):
            raise RuntimeError(f"{path.name}: occlusion changed fraction {changed:.3f} outside [0.10, 0.22]")
    elif method == "motion_blur":
        if changed < 0.01:
            raise RuntimeError(f"{path.name}: motion blur changed fraction {changed:.4f} too small")
    else:  # Brightness
        if changed < 0.5:
            raise RuntimeError(f"{path.name}: brightness changed fraction {changed:.3f} too small")
    return {"changed_fraction": round(changed, 4), "size": list(size), "format": fmt}


def image_proxies(img) -> dict:
    """亮度（灰度均值）与清晰度（3x3 拉普拉斯方差）；与 eda.py._image_proxies 同定义。"""
    import numpy as np
    from PIL import ImageFilter

    gray = img.convert("L")
    brightness = float(np.asarray(gray, dtype=np.float64).mean())
    lap = gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1))
    sharpness = float(np.asarray(lap, dtype=np.float64).var())
    return {"brightness": round(brightness, 4), "sharpness": round(sharpness, 4)}


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=50, help="从 normal 候选池抽取的题数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp1-dir", default="data/processed/m4/single_eval",
                        help="实验1 清单目录（clean 引用与题目答案复用来源）")
    parser.add_argument("--output-dir", default="data/processed/m4",
                        help="输出根目录（robust_eval/ 与 images/ 均在其下）")
    args = parser.parse_args(argv)

    import random

    from PIL import Image

    t0 = time.time()
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    exp1_dir = Path(args.exp1_dir)
    if not exp1_dir.is_absolute():
        exp1_dir = REPO_ROOT / exp1_dir

    # ---------- 读实验1 清单/题目/答案 ----------
    m1 = json.load(open(exp1_dir / "manifest.json", encoding="utf-8"))
    s1 = {s["interaction_id"]: s for s in m1["samples"]}
    q1 = {}
    for line in (exp1_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        q1[row["interaction_id"]] = row
    a1 = {}
    for line in (exp1_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        a1[row["interaction_id"]] = row

    # ---------- 官方 image_quality 标签，筛 normal 候选 ----------
    cfg = {"dataset_id": DATASET_ID, "revision": REVISION, "split": "validation", "seed": 42}
    split, _ = _load_m4_split(cfg)
    quality, quality_row = build_quality_lookup(split)
    exp1_normal = [iid for iid in s1 if quality.get(iid) == "normal"]
    counts = Counter(quality.get(iid) for iid in s1)

    # ---------- 排除与扰动校准开发图重叠的题（与 _calibrate_perturbation 同口径） ----------
    # 校准开发图 = 官方全部 normal 候选（数据集行序）经 seed=42 shuffle 后取前 30 张内嵌图
    normal_rows = [i for i, q in quality.items() if q == "normal"]
    rng = random.Random(args.seed)
    rng.shuffle(normal_rows)
    calib_ids = set()
    for iid in normal_rows:
        if split[int(quality_row[iid])].get("image") is None:
            continue
        calib_ids.add(iid)
        if len(calib_ids) >= 30:
            break
    calib_overlap = [i for i in exp1_normal if i in calib_ids]

    # ---------- 组长口径：排除重叠后排序，random.Random(42).sample 抽 size 题 ----------
    pool = sorted(i for i in exp1_normal if i not in calib_ids)
    if len(pool) < args.size:
        print(f"ERROR: only {len(pool)}/{args.size} candidates after calibration exclusion", file=sys.stderr)
        return 2
    selected = random.Random(args.seed).sample(pool, args.size)

    # ---------- 生成变体 + 质检 ----------
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    variant_rows = []
    quality_rows = []
    qc_fail = 0
    for iid in sorted(selected):
        s = s1[iid]
        clean_rel = s["images"]["clean"]["image_path"]
        clean_sha = s["images"]["clean"]["image_sha256"]
        clean_path = out_root / clean_rel
        if not clean_path.is_file():
            print(f"ERROR: clean file missing: {clean_path}", file=sys.stderr)
            return 2
        if sha256_hex(clean_path.read_bytes()) != clean_sha:
            print(f"ERROR: clean file hash mismatch: {iid}", file=sys.stderr)
            return 2
        stem = Path(clean_rel).stem
        images = {"clean": {"image_path": clean_rel, "image_sha256": clean_sha}}
        with Image.open(clean_path) as cimg:
            cimg.load()
            clean_img = cimg.convert("RGB")
            for vname in VARIANT_ORDER:
                spec = VARIANT_PARAMS[vname]
                vimg = apply_variant(clean_img, spec["method"], spec["params"])
                vpath = images_dir / f"{vname}_{stem}.png"
                vimg.save(vpath, format="PNG")
                try:
                    qc = qc_variant(vpath, clean_path, spec["method"])
                except RuntimeError as exc:
                    qc_fail += 1
                    print(f"QC FAIL {iid} {vname}: {exc}", file=sys.stderr)
                    continue
                vsha = sha256_hex(vpath.read_bytes())
                images[vname] = {"image_path": "images/" + vpath.name, "image_sha256": vsha}
                variant_rows.append({
                    "schema_version": "m4.v1",
                    "interaction_id": iid,
                    "image_variant": vname,
                    "method": spec["method"],
                    "params": spec["params"],
                    "rng": "deterministic-no-random",
                    "official_image_quality": quality.get(iid),
                    "clean_sha256": clean_sha,
                    "variant_sha256": vsha,
                    "image_path": "images/" + vpath.name,
                    "qc": qc,
                })
        samples.append({
            "interaction_id": iid,
            "session_id": s["session_id"],
            "turn_index": s["turn_index"],
            "split": "eval",
            "domain": s["domain"],
            "query_category": s["query_category"],
            "image_group_id": "img:" + clean_sha[:16],
            "images": images,
        })
        # ---------- 每版本实际质量值（亮度/清晰度，供实验6 与组长验收） ----------
        for vname, vinfo in images.items():
            vpath = clean_path if vname == "clean" else out_root / vinfo["image_path"]
            with Image.open(vpath) as qimg:
                qimg.load()
                px = image_proxies(qimg)
            quality_rows.append({
                "schema_version": "m4.v1",
                "interaction_id": iid,
                "image_variant": vname,
                "image_sha256": vinfo["image_sha256"],
                "status": "ok",
                **px,
            })
    if qc_fail:
        print(f"ERROR: {qc_fail} variants failed QC", file=sys.stderr)
        return 2

    # ---------- 写 manifest（先最终写出，再算原字节 SHA256） ----------
    manifest = {
        "schema_version": "m4.v1",
        "classification": "official",
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "samples": samples,
    }
    role_dir = out_root / "robust_eval"
    role_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = _stable_bytes(manifest)
    manifest_sha = sha256_hex(manifest_bytes)
    (role_dir / "manifest.json").write_bytes(manifest_bytes)

    # ---------- 写 questions / answers / variants / quality（复用实验1 原文，换 manifest_sha256） ----------
    with open(role_dir / "questions.jsonl", "wb") as fq, \
         open(role_dir / "answers.jsonl", "wb") as fa, \
         open(role_dir / "variants.jsonl", "wb") as fv, \
         open(role_dir / "quality.jsonl", "wb") as fql:
        for s in samples:
            iid = s["interaction_id"]
            base = {"schema_version": "m4.v1", "manifest_sha256": manifest_sha,
                    "interaction_id": iid, "session_id": s["session_id"],
                    "turn_index": s["turn_index"], "split": "eval"}
            fq.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"], "query": q1[iid]["query"]}))
            fa.write(_jsonl_bytes({**base, "domain": s["domain"],
                                   "query_category": s["query_category"], "answer": a1[iid]["answer"]}))
        for row in variant_rows:
            fv.write(_jsonl_bytes(row))
        for row in quality_rows:
            fql.write(_jsonl_bytes(row))

    print(json.dumps({
        "role": "robust_eval",
        "size_requested": args.size,
        "size_actual": len(samples),
        "exp1_normal_candidates": len(exp1_normal),
        "calibration_overlap_excluded": len(calib_overlap),
        "selection": "sorted ids + random.Random(42).sample",
        "exp1_quality_counts": dict(counts),
        "selected_domain_counts": dict(Counter(s1[i]["domain"] for i in selected)),
        "manifest_sha256": manifest_sha,
        "variants_per_question": VARIANT_ORDER,
        "variant_files": len(variant_rows),
        "quality_rows": len(quality_rows),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))
    print(f"manifest written: {role_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
