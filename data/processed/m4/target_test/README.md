# target_test 数据包交付说明（实验5 目标域测试集，B：林一方）

生成日期：2026-12-01。图片根目录约定：**`image-root` = `data/processed/m4`**。

- 清单角色：target_test（目标域 = vehicle），50 题，全部 `split=eval`
- 题源：官方单轮 validation 保留池（排除实验1 已跑题）中 vehicle 域，按组（同图/同URL/同query）seed=42 随机抽 50 题；与 target_dev 按组不拆分、零重合；与实验1 已跑题零重合（2026-12-01 确认新抽口径，不复用实验1 评测题）
- 图片：50 张 clean 原图（外链下载失败自动补抽）；先保存再算文件 SHA256
- 文件：manifest.json / questions.jsonl / answers.jsonl（答案仅 A/E）
- 验收：valid=true、0 错误，与 source_dev/target_dev 及全部 eval 清单隔离检查通过
- 复跑：`python preprocessing/prepare_cross_domain.py`
