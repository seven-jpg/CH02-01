# quality_dev 数据包交付说明（实验6 质量开发集，B：林一方）

生成日期：2026-12-01。图片根目录约定：**`image-root` = `data/processed/m4`**。

## 文件

| 文件 | 说明 |
|---|---|
| `manifest.json` | m4.v1 清单，50 个样本、全部 `split=dev`，每样本含 `images.clean` |
| `questions.jsonl` / `answers.jsonl` | 50 行；答案仅 A/E |
| `quality_clean.jsonl` | 50 行：interaction_id / manifest_sha256 / split=dev / image_variant=clean / image_sha256 / status=ok / brightness / sharpness——组长 `calibrate-quality` 的输入 |
| `../images/` | 本包新增 50 张 clean 原图 |

## 题源与隔离

- 题源：官方单轮 validation 保留池中**官方 image_quality=normal 的内嵌图**（阈值语义为"相对正常图的异常边界"），排除：
  - 实验1 已跑题（100 题）
  - 扰动校准的 30 张开发图（27 张在池内被排除）
  - 与任何 eval 清单**图像字节级重合**的行（39 行被排除）
- 抽样：排序后 `random.Random(42).sample(50)`，全部 split=dev
- 隔离验收：验收器 valid=true、0 错误（对 single_eval / multi_eval / robust_eval / source_dev / target_dev / target_test 六份清单全量互查）

## 阈值试算（本地 dry-run，正式值由组长计算）

- 命令：`python scripts/m4_plan.py calibrate-quality --manifest quality_dev=data/processed/m4/quality_dev/manifest.json --quality data/processed/m4/quality_dev/quality_clean.jsonl --output <新文件>`
- 试算结果：brightness_threshold ≈ 107.64、sharpness_threshold ≈ 38.63（20% 分位）
- manifest SHA：`53efd54291bf3e1738da3d07cb43ef935d23725438336ad2dc754190c88b6a52`

## 复跑命令

```powershell
python preprocessing/prepare_data.py --mode m4 --config experiments/m3/data.json --role quality_dev --size 50 --output-dir data/processed/m4
```
