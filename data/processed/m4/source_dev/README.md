# source_dev 数据包交付说明（实验5 来源域开发集，B：林一方）

生成日期：2026-12-01。图片根目录约定：**`image-root` = `data/processed/m4`**。

- 清单角色：source_dev（来源域 = text understanding），30 题，全部 `split=dev`
- 题源：官方单轮 validation 保留池（排除实验1 已跑题）中 text understanding 域，按组（同图/同URL/同query）seed=42 随机抽 30 题；与实验1 已跑题零重合
- 图片：30 张 clean 原图（该域保留池全内嵌）；先保存再算文件 SHA256
- 文件：manifest.json / questions.jsonl / answers.jsonl（答案仅 A/E）
- 验收：valid=true、0 错误，与 target_test 及全部 eval 清单隔离检查通过
- 复跑：`python preprocessing/prepare_cross_domain.py`
