# 实验5 跨域分析 结果

两个开发集各自选出 `vision_fusion_none`。两条选参路径共用一次目标域测试，在 50 道车辆题上答对 9 道，正确率 18.0%，Truthfulness 为 −0.640。 [选参交接](E_domain_selection.json) · [实验入口](../../../experiments/m4/exp5/README.md)

## 新版开发集选参

| 划分 | 条件 | 正确 / 错误 / 拒答 | 正确率 | Truthfulness | 是否选中 |
| --- | --- | ---: | ---: | ---: | --- |
| 来源域 text understanding | 有图＋Web | 6 / 24 / 0 | 20.00% | −0.600 | |
| 来源域 text understanding | 有图＋固定融合 | 6 / 23 / 1 | 20.00% | −0.567 | 是 |
| 目标域 vehicle | 有图＋Web | 4 / 26 / 0 | 13.33% | −0.733 | |
| 目标域 vehicle | 有图＋固定融合 | 5 / 25 / 0 | 16.67% | −0.667 | 是 |

各划分的共同评分分母为 30，覆盖率 100%，技术失败 0。优先选 Truthfulness 更高的条件，持平时依次看更低错误率、是否为有图＋Web。来源域的正确数持平，融合组少 1 个错误、多 1 个拒答，Truthfulness 增加 0.033。目标域的融合组 3 道错题改对、2 道对题改错，Truthfulness 增加 0.067。

[来源域逐题评分](source_dev-final-rag-v1/E_evaluation/scores.jsonl) · [来源域图表](source_dev-final-rag-v1/E_evaluation/comparison.png) · [目标域逐题评分](target_dev-final-rag-v1/E_evaluation/scores.jsonl) · [目标域图表](target_dev-final-rag-v1/E_evaluation/comparison.png)

## 目标测试交接

冻结和评分使用两个开发集的清单与逐题评分重算选参，并逐条核对选中的 50 条融合证据。选参交接记录两份开发集生成快照的相对路径和 SHA-256，冻结时对照原评分元数据，并检查目标测试沿用相同的生成配置、检索配置和条件定义。 [选参交接](E_domain_selection.json) · [冻结快照](target_test-final-rag-v1/A_acceptance/generation_snapshot.json) · [选中证据](target_test-final-rag-v1/C_retrieval/evidence_selected.jsonl)

从仓库根目录重新冻结时，显式使用目标测试运行目录内的 `plan_final.json`，并将快照写到新文件供复核。

```powershell
$run = 'results/m4/exp5/target_test-final-rag-v1'
$data = 'data/processed/m4'
$freeze = @(
    '--experiment', 'exp5', '--role', 'target_test',
    '--plan', "$run/C_retrieval/plan_final.json",
    '--manifest', "source_dev=$data/source_dev/manifest.json",
    '--manifest', "target_dev=$data/target_dev/manifest.json",
    '--manifest', "target_test=$data/target_test/manifest.json",
    '--questions', "$data/target_test/questions.jsonl",
    '--target-selection', 'results/m4/exp5/E_domain_selection.json',
    '--full-evidence', "$run/C_retrieval/evidence.jsonl",
    '--evidence', "$run/C_retrieval/evidence_selected.jsonl",
    '--output', "$run/A_acceptance/generation_snapshot_replay.json"
)
python -X utf8 -B scripts/m4_plan.py snapshot-generation @freeze
```

D 将请求、预测和生成配置交到本运行的 `D_generation/`。

从仓库根目录运行以下 PowerShell 命令可重复预检。生成入口默认使用快照里的 `target_selected_conditions`。如显式传入 `--condition`，参数应覆盖冻结的全部条件。正式生成时按 D 的 Cloudflare 授权额度传入 `--max-api-requests`。

```powershell
$run = 'results/m4/exp5/target_test-final-rag-v1'
$data = 'data/processed/m4'
$params = @(
    '--experiment', 'exp5', '--role', 'target_test',
    '--run-id', 'exp5-target_test-final-rag-v1',
    '--manifest', "$data/target_test/manifest.json",
    '--questions', "$data/target_test/questions.jsonl",
    '--evidence', "$run/C_retrieval/evidence_selected.jsonl",
    '--snapshot', "$run/A_acceptance/generation_snapshot.json",
    '--image-root', $data, '--output', "$run/D_generation"
)
python -X utf8 -B scripts/generate_m4.py run @params
```

## 目标域测试评分

目标测试使用 50 道独立抽取的 `vehicle` 题及对应原图。评分沿用开发集的前 75 token 和 DeepSeek-V4.1-Flash 配置。50 次裁判请求全部成功，合计 126,929 token。 [测试集说明](../../../data/processed/m4/target_test/README.md) · [评分元数据](target_test-final-rag-v1/E_evaluation/evaluation.json)

| 选参来源 | 测试条件 | 覆盖 | 正确 / 错误 / 拒答 | 技术失败 | 正确率 | Truthfulness |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 来源域开发、目标域开发 | 有图＋固定融合 | 50/50 | 9 / 41 / 0 | 0 | 18.0% | −0.640 |

两个开发域的条件选择一致，所以本次目标测试只产生一份成绩。两条路径的测试差值为 0，反映它们复用了相同配置和预测。这次实验无法估计改用目标域开发数据选参的收益，也无法估计融合相对 Web 在目标测试上的增益。

[逐题评分](target_test-final-rag-v1/E_evaluation/scores.jsonl) · [汇总](target_test-final-rag-v1/E_evaluation/analysis.json) · [图表](target_test-final-rag-v1/E_evaluation/comparison.png) · [结构验收](../checks/E_exp5_target_test_scoring.json)

**实体与证据一致。** 一题问图中车辆制造商总部所在城市。实际请求同时包含 Image-KG 的 Kia K5 条目与 Web 片段中的 Kia 总部信息，模型回答韩国首尔，与参考一致。 [生成请求](target_test-final-rag-v1/D_generation/requests.jsonl#L28) · [评分](target_test-final-rag-v1/E_evaluation/scores.jsonl#L28)

**检索内容指向同品牌的另一车型。** 一题问图中车型 2022 年销量第三的国家，参考为日产 Kicks 在日本。实际请求的 Image-KG 与两条 Web 片段均指向日产 Rogue，模型也按 Rogue 回答加拿大，裁判判错。 [生成请求](target_test-final-rag-v1/D_generation/requests.jsonl#L35) · [评分](target_test-final-rag-v1/E_evaluation/scores.jsonl#L35)

在 `ch0201-e-score` 环境中，从仓库根目录可离线核对逐题评分及统计，无需裁判凭证。

```powershell
$run = 'results/m4/exp5/target_test-final-rag-v1'
$score = @('--experiment', 'exp5', '--run-dir', $run,
           '--snapshot', "$run/A_acceptance/generation_snapshot.json",
           '--target-selection', 'results/m4/exp5/E_domain_selection.json',
           '--evidence', "$run/C_retrieval/evidence_selected.jsonl")
python -X utf8 -B scripts/analyze_m4.py @score
```

要重建逐题评分，在 `evaluate_m4.py` 中使用同一组 `$score` 参数，另外传入 `--cache "$run/E_evaluation/judge_requests.jsonl"` 和指向新目录的 `--output-dir`。离线重建的逐题评分、裁判审计和统计文件均与交付文件逐字节一致。

## 正式题的领域分布与得分

使用新版实验 1 已评分的 100 道单轮题。每格为正确数 / 错误数 / 拒答数，两组均覆盖表中全部题目。样本少的领域只作描述。 [逐领域指标与配对](../exp1/exp1-final-rag-v1/E_evaluation/analysis.json)

| 领域 | 题数 | 有图＋Web | 有图＋固定融合 |
| --- | ---: | ---: | ---: |
| animal | 8 | 3 / 5 / 0 | 3 / 5 / 0 |
| book | 2 | 1 / 1 / 0 | 1 / 1 / 0 |
| food | 12 | 1 / 11 / 0 | 2 / 10 / 0 |
| general object recognition | 8 | 2 / 6 / 0 | 2 / 6 / 0 |
| local | 14 | 2 / 12 / 0 | 3 / 11 / 0 |
| math and science | 3 | 3 / 0 / 0 | 3 / 0 / 0 |
| other | 6 | 1 / 5 / 0 | 1 / 5 / 0 |
| plants and gardening | 17 | 2 / 15 / 0 | 2 / 15 / 0 |
| shopping | 9 | 1 / 8 / 0 | 1 / 8 / 0 |
| text understanding | 7 | 2 / 5 / 0 | 2 / 5 / 0 |
| vehicle | 14 | 3 / 11 / 0 | 2 / 12 / 0 |

表中有成绩的领域覆盖官方 13 类中的 11 类。所用 validation 中，`style and fashion` 和 `sports and games` 均为 0 题。 [M2 领域核查](../../../docs/M2/data_eda_template.md)

开发集学到的配置仍要用独立测试集验证。以车辆为例，两组在开发集上的排序和实验 1 的 14 道正式车类题不同，两批题分开报告。

来源域的一道公交题问红线和蓝线哪条站点更多。参考为红线 13 站、蓝线 7 站。有图 Web 答对方向却填错两条线的站数，融合组答“红线更多”，判对。车辆开发集有一道题问 Ford Transit 的油箱容量，参考 25 加仑。有图 Web 给出的数值判对，融合组沿 Image-KG 命中把车型具体化为 Ford Transit Connect，判错。 [公交 Web 请求](source_dev-final-rag-v1/D_generation/requests.jsonl#L50) · [公交融合请求](source_dev-final-rag-v1/D_generation/requests.jsonl#L20) · [车辆 Web 请求](target_dev-final-rag-v1/D_generation/requests.jsonl#L42) · [车辆融合请求](target_dev-final-rag-v1/D_generation/requests.jsonl#L12)

每次完整实验使用独立 `<run_id>/` 子目录。目录中的运行编号与文件内记录保持可追溯；C/D/E 各阶段实际运行编号仍分别记录。D 的请求和预测必须使用同一个生成运行编号。

| 子目录 | 谁交付 | 文件 |
|---|---|---|
| `<run_id>/C_retrieval/` | 耿源 | `evidence.jsonl`（分路候选和有序选中证据）、检索配置、索引/模型版本、失败记录 |
| `<run_id>/D_generation/` | 熊天赐 | `requests.jsonl`、`predictions.jsonl`、生成配置、耗时与用量、涉及摘要时的摘要日志 |
| `<run_id>/E_evaluation/` | 张子轩 | `scores.jsonl`、评分配置、指标表、配对比较、图表、案例及结论 |
| `<run_id>/A_acceptance/` | 组长 | 配置/清单快照、验收报告、逐条复用映射和缺项说明 |

B 的清单、题目、答案及图片位于共用数据目录，不复制到每个运行。图表与结论注明实际题数及覆盖率。阶段文件需完整覆盖本实验所选条件，技术失败保留明确状态。

本次实验 1 的正式结果用于分领域统计。目标测试使用独立抽取的 50 题，两条选参路径共用同一次固定融合测试成绩。 [目标测试清单说明](../../../data/processed/m4/target_test/README.md)

提交 Git 前清理 API 密钥、授权头及带签名 URL。大图片、索引和权重按组内数据渠道交接；本目录提交脱敏且适合版本管理的产物。带文件哈希的 JSON/JSONL 不要重新排版或改换行。新验收报告使用新文件名，避免覆盖已有输入和结果。
