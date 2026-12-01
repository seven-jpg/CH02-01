"""B 辅助脚本：实验4 扰动参数选参（最终版，2026-12-01，与交付参数一致）。

方法：
    1. low_light 目标锚点：官方 low light 类 brightness 中位 / normal 类中位（M3 EDA，
       results/eda/eda_report.json，全量内嵌图）。亮度比率是尺度不变量（灰度均值在任意
       分辨率下近似不变），故无需按消费尺度重算。PIL Brightness.enhance(f) 为逐像素
       乘法（f<1 无截断）→ 闭式解 f* = 锚点比率，实测验证一次。
    2. blur 目标锚点：官方 blurred 类 sharpness 中位 / normal 类中位，在消费尺度
       960x1280（官方开源 agent 输入尺寸）上实测：seed=42 随机 60 张 normal + 全部
       blurred 内嵌图，各自缩到 960x1280 算 3x3 拉普拉斯方差中位。
    3. blur 反解：运动模糊（横向滑动窗口均值）。测量链 = 全分辨率扰动 → 缩到 960x1280
       → 清晰度比率；二分迭代反解 L*（默认 30 张 seed=42 随机 normal 开发图）。
    4. occlusion：不校准（官方遮挡无量化锚点），仅输出信息性比率。
    5. 压低档为设计档（low_light 0.25 / blur L=21），非校准结果。

运行：
    python preprocessing/_calibrate_perturbation.py [--n-images 30] [--max-iter 5] [--tol 0.01]
        [--output data/processed/m4/robust_eval/calibration_record.json]

默认只打印控制台；--output 给定时把报告写入指定 JSON 文件（交付组长的校准记录）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DATASET_ID = "crag-mm-2025/crag-mm-single-turn-public"
REVISION = "e3a061380b9e5c7cab76f6001173872fe9149081"
EDA_REPORT = REPO_ROOT / "results" / "eda" / "eda_report.json"
CONSUMPTION_SIZE = (960, 1280)  # 官方开源 agent 的输入尺度（max_pixels 1280x960）

PRESSED_LOW_LIGHT = 0.25   # 设计档（用户与组长确认）
PRESSED_BLUR_L = 21        # 设计档（用户与组长确认）


def sharpness(img) -> float:
    """清晰度（3x3 拉普拉斯方差）代理指标；与 eda.py._image_proxies 同定义。"""
    from PIL import ImageFilter

    gray = img.convert("L")
    lap = gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1))
    return float(np.asarray(lap, dtype=np.float64).var())


def motion_blur(img, L: int):
    """横向运动模糊：滑动窗口均值（cumsum 实现，确定性无随机；与交付脚本同实现）。"""
    arr = np.asarray(img, dtype=np.float64)
    lo = L // 2
    hi = L - lo
    padded = np.pad(arr, ((0, 0), (lo, hi), (0, 0)), mode="edge")
    cs = np.cumsum(padded, axis=1)
    out = (cs[:, L:, :] - cs[:, :-L, :]) / L
    from PIL import Image
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _decode_names(features):
    tf = features.get("turns")
    if not isinstance(tf, dict):
        return None
    f = tf.get("image_quality")
    if f is not None and hasattr(f, "names"):
        return list(f.names)
    if f is not None and hasattr(f, "feature") and hasattr(f.feature, "names"):
        return list(f.feature.names)
    return None


def load_brightness_target() -> dict:
    """从 M3 EDA 报告读亮度锚点（尺度不变量）。"""
    if not EDA_REPORT.exists():
        print(f"ERROR: EDA report not found: {EDA_REPORT}", file=sys.stderr)
        sys.exit(1)
    r = json.load(open(EDA_REPORT, encoding="utf-8"))
    pq = r["datasets"]["single-turn"]["proxy_by_quality"]
    b_normal = pq["normal"]["brightness_median"]
    b_low = pq["low light"]["brightness_median"]
    return {
        "target": b_low / b_normal,
        "eda": {"low_light_brightness_median": b_low, "normal_brightness_median": b_normal},
    }


def load_sharpness_target(seed: int = 42) -> dict:
    """在 960x1280 消费尺度实测官方 blurred/normal 清晰度中位比率。"""
    import random

    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, revision=REVISION)
    split = ds["validation"]
    names = _decode_names(split.features)

    def dec(v):
        if names and isinstance(v, int) and 0 <= v < len(names):
            return names[v]
        return v

    norm_idx, blur_idx = [], []
    for i, row in enumerate(split):
        turns = row.get("turns")
        if not isinstance(turns, dict):
            continue
        qs = turns.get("image_quality", [None])
        q = dec(qs[0]) if qs else None
        if q == "normal":
            norm_idx.append(i)
        elif q == "blurred":
            blur_idx.append(i)
    rng = random.Random(seed)
    rng.shuffle(norm_idx)
    norm_idx = norm_idx[:60]

    def med_sharp(idxs):
        vals = []
        for i in idxs:
            img = split[int(i)].get("image")
            if img is None:
                continue
            vals.append(sharpness(img.resize(CONSUMPTION_SIZE)))
        return float(np.median(vals))

    n_med, b_med = med_sharp(norm_idx), med_sharp(blur_idx)
    return {
        "target": b_med / n_med,
        "measured": {
            "normal_sharpness_median_at_960x1280": round(n_med, 2),
            "blurred_sharpness_median_at_960x1280": round(b_med, 2),
            "normal_n": len(norm_idx),
            "blurred_n": len(blur_idx),
        },
    }


def collect_normal_images(n: int, seed: int = 42):
    """seed 随机抽取 n 张官方标签为 normal 的内嵌图作为开发图。"""
    import random

    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, revision=REVISION)
    split = ds["validation"]
    names = _decode_names(split.features)

    def dec(v):
        if names and isinstance(v, int) and 0 <= v < len(names):
            return names[v]
        return v

    candidates = []
    for idx, row in enumerate(split):
        turns = row.get("turns")
        q = None
        if isinstance(turns, dict):
            qs = turns.get("image_quality", [None])
            if qs:
                q = dec(qs[0])
        if q == "normal":
            candidates.append(idx)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    imgs = []
    for idx in candidates:
        img = split[int(idx)].get("image")
        if img is None:
            continue
        imgs.append(img)
        if len(imgs) >= n:
            break
    return imgs


def ratio_motion(L: int, imgs) -> float:
    """全分辨率运动模糊 → 缩到 960x1280 → 清晰度比率中位数。"""
    vals = []
    for img in imgs:
        s0 = sharpness(img.resize(CONSUMPTION_SIZE))
        s1 = sharpness(motion_blur(img, L).resize(CONSUMPTION_SIZE))
        if s0:
            vals.append(s1 / s0)
    return float(np.median(vals)) if vals else float("nan")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-images", type=int, default=30, help="开发图数量（官方 normal 内嵌图）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=6, help="blur 二分迭代上限")
    parser.add_argument("--tol", type=float, default=0.015, help="blur 二分收敛容差（比率）")
    parser.add_argument("--output", type=Path, default=None, help="可选：把报告写入该 JSON 文件")
    args = parser.parse_args(argv)

    from PIL import Image, ImageEnhance

    bt_info = load_brightness_target()
    st_info = load_sharpness_target(seed=args.seed)
    imgs = collect_normal_images(args.n_images, seed=args.seed)
    if len(imgs) < 5:
        print(f"ERROR: only {len(imgs)} normal dev images collected", file=sys.stderr)
        return 2

    # ---------- low_light：闭式解 + 一次验证 ----------
    f_star = bt_info["target"]
    b_ratios = []
    for img in imgs:
        import numpy as np
        b0 = float(np.asarray(img.convert("L"), dtype=np.float64).mean())
        b = float(np.asarray(ImageEnhance.Brightness(img).enhance(f_star).convert("L"),
                            dtype=np.float64).mean())
        if b0:
            b_ratios.append(b / b0)
    b_measured = float(np.median(b_ratios))

    # ---------- blur：运动模糊二分反解（960x1280 消费尺度） ----------
    lo, hi = 2, 40
    mid, ratio_mid = None, None
    for _ in range(args.max_iter):
        mid = (lo + hi) // 2
        ratio_mid = ratio_motion(mid, imgs)
        if abs(ratio_mid - st_info["target"]) < args.tol:
            break
        if ratio_mid > st_info["target"]:
            lo = mid
        else:
            hi = mid

    # ---------- occlusion：信息性检查（不校准） ----------
    def occlude(img):
        w, h = img.size
        w2, h2 = int(w * 0.4), int(h * 0.4)
        out = img.copy()
        black = Image.new("RGB", (w2, h2), (0, 0, 0))
        out.paste(black, ((w - w2) // 2, (h - h2) // 2))
        return out

    occ_ratios = []
    for img in imgs:
        s0 = sharpness(img)
        s = sharpness(occlude(img))
        if s0:
            occ_ratios.append(s / s0)
    occ_ratio = float(np.median(occ_ratios))

    report = {
        "method": "low_light closed-form from EDA median ratio; blur motion-length bisection "
                  "on 960x1280 consumption-scale sharpness ratio",
        "consumption_scale": list(CONSUMPTION_SIZE),
        "anchors": {
            "brightness": bt_info,
            "sharpness_at_960x1280": st_info,
        },
        "selected": {
            "low_light_factor": round(f_star, 4),
            "low_light_measured_ratio": round(b_measured, 4),
            "low_light_recommended": round(f_star, 2),
            "blur_motion_length_inverted": int(mid) if mid is not None else None,
            "blur_measured_ratio": round(ratio_mid, 4) if ratio_mid is not None else None,
            "blur_recommended": int(mid) if mid is not None else None,
        },
        "pressed_design_levels": {
            "low_light": PRESSED_LOW_LIGHT,
            "blur_motion_length": PRESSED_BLUR_L,
            "rationale": "design points beyond the aligned level, agreed with the team lead",
        },
        "occlusion_informational_ratio": round(occ_ratio, 4),
        "occlusion_note": "no official quantitative anchor; keep 0.4x0.4 center black",
        "n_dev_images": len(imgs),
        "dev_sample_seed": args.seed,
        "provenance": f"brightness anchor from {EDA_REPORT.relative_to(REPO_ROOT)}; "
                      "sharpness anchor measured live at 960x1280; dev images official quality=normal",
    }
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(content, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
        print(f"report written: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
