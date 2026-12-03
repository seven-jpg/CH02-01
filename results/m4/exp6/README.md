# 实验6 图像质量自适应 结果

50 道题、六种图片版本的固定融合与自适应融合各评完 300 条。自适应在模糊、强模糊分别多答对 1、2 题，其余四种版本的净正确数持平。 [实验入口](../../../experiments/m4/exp6/README.md) · [六版本协议](../../../docs/M4_execution/实验4与6_六版本更新说明.md)

## 同题配对结果

每个版本均为同一批 50 道题，两组均有 50/50 条有效评分，拒答和技术失败都是 0。触发规则使用独立开发集 50 张原图的 20% 分位数。亮度低于 107.64216 或清晰度低于 38.6315 时，Web/Image-KG 字符配额从 3000/3000 调到 4500/1500。检索使用两组共用的候选池。 [冻结配置](exp6-final-v1/C_retrieval/plan_final.json) · [质量开发集](../../../data/processed/m4/quality_dev/README.md)

| 图像版本 | 触发数 | 有效请求改变 | 正确率 固定 → 自适应 | Truthfulness 固定 → 自适应 | 相对各自原图的正确率变化 固定 / 自适应 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原图 | 24/50 | 19 | 20% → 20% | −0.600 → −0.600 | 0 / 0 |
| 模糊 | 36/50 | 31 | 20% → 22% | −0.600 → −0.560 | 0 / +2 个百分点 |
| 强模糊 | 45/50 | 37 | 22% → 26% | −0.560 → −0.480 | +2 / +6 个百分点 |
| 低光照 | 50/50 | 41 | 22% → 22% | −0.560 → −0.560 | +2 / +2 个百分点 |
| 强低光照 | 50/50 | 41 | 20% → 20% | −0.600 → −0.600 | 0 / 0 |
| 遮挡 | 42/50 | 35 | 24% → 24% | −0.520 → −0.520 | +4 / +4 个百分点 |

247 次触发中有 204 次实际改变了有效请求。横跨六个版本的 300 个题目–版本配对中，自适应使 9 条错答改对、6 条正确回答改错，正确率从 21.33% 升至 22.33%，Truthfulness 从 −0.573 升至 −0.553。各版本使用重复的 50 道题，汇总描述的是本批样本。改进集中在两档模糊，现有结果不足以说明自适应能普遍提高鲁棒性。

[逐题评分](exp6-final-v1/E_evaluation/scores.jsonl) · [分版本配对、转移和原图差值](exp6-final-v1/E_evaluation/analysis.json) · [图表](exp6-final-v1/E_evaluation/comparison.png) · [结构验收](../checks/E_exp6_adaptive_scoring.json)

## 典型案例

- **强模糊，错答改对。** 一题比较图中面板所用技术与蓝牙的先后。固定融合把面板技术识别为 Cricut，回答蓝牙更早。自适应将 Cricut 证据由 3000 字符裁至 1500 字符，并加入第三条 Web 片段，回答面板技术更早，与参考方向一致。 [固定请求](exp6-final-v1/D_generation/requests.jsonl#L392) · [自适应请求](exp6-final-v1/D_generation/requests.jsonl#L92) · [自适应评分](exp6-final-v1/E_evaluation/scores.jsonl#L248)
- **低光照，正确回答改错。** 一题问散尾葵的换盆周期，两组都答 2–3 年。实际请求都含另一种植物的 Image-KG 条目。自适应答案明确将对象错认成该条目的苏铁，裁判据此判错。 [固定请求](exp6-final-v1/D_generation/requests.jsonl#L470) · [自适应请求](exp6-final-v1/D_generation/requests.jsonl#L170) · [自适应评分](exp6-final-v1/E_evaluation/scores.jsonl#L118)
- **遮挡，规则未触发。** 一题遮挡图的亮度为 115.85、清晰度为 65.24，均高于阈值，两组复用同一请求和预测。参考答案讨论宾汉姆顿大学，预测对象是检索片段中的密歇根大学，两组均判错。 [固定请求](exp6-final-v1/D_generation/requests.jsonl#L588) · [自适应请求](exp6-final-v1/D_generation/requests.jsonl#L288) · [自适应评分](exp6-final-v1/E_evaluation/scores.jsonl#L228)

## 评分复现

实验 4 的 300 条固定融合记录和 96 条请求与预测完全相同的自适应记录复用源评分。其余 204 条对应 126 个不同裁判输入，其中 52 个复用实验 4 的判词，新增 74 次请求，合计 195,293 token。 [评分元数据](exp6-final-v1/E_evaluation/evaluation.json)

评分入口按题号和图片版本核对两组候选池与实验 4 固定融合的候选池。用空本地账本预检时，会从 `--source-run-dir` 复用已校验的成功判词。质量记录沿用检索的归一化规则。缺测和测量失败时核对回退标记与固定配额，并计入对应版本的 `quality_failures`。

在 `ch0201-e-score` 环境中，从仓库根目录运行以下命令核对已交付评分。

```powershell
$run = 'results/m4/exp6/exp6-final-v1'
$source = 'results/m4/exp4/exp4-final-rag-v1'
$params = @('--experiment', 'exp6', '--run-dir', $run,
            '--snapshot', "$run/A_acceptance/generation_snapshot.json",
            '--source-run-dir', $source)
python -X utf8 -B scripts/analyze_m4.py @params
```

重建逐题评分时，把同一组 `$params` 传给 `evaluate_m4.py`，另加 `--cache "$run/E_evaluation/judge_requests.jsonl"` 并用 `--output-dir` 指定新目录。使用相同输出目录重跑 `analyze_m4.py` 可重建统计。

每次完整实验使用独立 `<run_id>/` 子目录。目录中的运行编号与文件内记录保持可追溯；C/D/E 各阶段实际运行编号仍分别记录。D 的请求和预测必须使用同一个生成运行编号。

| 子目录 | 谁交付 | 文件 |
|---|---|---|
| `<run_id>/C_retrieval/` | 耿源 | `evidence.jsonl`（分路候选和有序选中证据）、检索配置、索引/模型版本、失败记录 |
| `<run_id>/D_generation/` | 熊天赐 | `requests.jsonl`、`predictions.jsonl`、生成配置、耗时与用量、涉及摘要时的摘要日志 |
| `<run_id>/E_evaluation/` | 张子轩 | `scores.jsonl`、评分配置、指标表、配对比较、图表、案例及结论 |
| `<run_id>/A_acceptance/` | 组长 | 配置/清单快照、验收报告、逐条复用映射和缺项说明 |

B 的清单、题目、答案及图片位于共用数据目录，不复制到每个运行。图表与结论注明实际题数及覆盖率。阶段文件需完整覆盖本实验所选条件，技术失败保留明确状态。

复用实验4图片、两路候选、固定融合预测和评分。有效请求完全一致时复用预测，记录原请求来源。

提交 Git 前清理 API 密钥、授权头及带签名 URL。大图片、索引和权重按组内数据渠道交接；本目录提交脱敏且适合版本管理的产物。带文件哈希的 JSON/JSONL 不要重新排版或改换行。新验收报告使用新文件名，避免覆盖已有输入和结果。
