# Task 1 的课程验证集补测

复用实验一已经冻结的 100 道单轮验证题、原图和参考答案。每题的模型输入只包含问题、原图和 Top-1 Image-KG 证据。沿用实验一最终版的 Cloudflare Llama 3.2 11B Vision 生成配置，评测用 AutoDL DeepSeek-V4.1-Flash、75 token 截断和 Truthfulness。汇报口径为「Task 1 单源设置，课程验证集 100 题」，官方榜单成绩可同时作为参照。

检索证据沿用实验一最终版的图像候选。仓库已保存输入快照、逐题请求与预测，可据此离线复核。 [检索来源与哈希](C_retrieval/run_meta_retrieval.json) · [生成快照](A_acceptance/generation_snapshot.json) · [请求](D_generation/requests.jsonl) · [预测](D_generation/predictions.jsonl)

## 生成预检

在仓库根目录使用项目 Python 环境，离线核对 100 题的生成输入。

```powershell
$Data = 'data/processed/m4'
$Run = 'results/m4/validation_task1/task1-validation-image-kg-v1'
$Snapshot = "$Run/A_acceptance/generation_snapshot.json"
$GenerationArgs = @(
  'run', '--experiment', 'validation_task1', '--role', 'single_eval',
  '--run-id', (Split-Path $Run -Leaf), '--snapshot', $Snapshot,
  '--manifest', "$Data/single_eval/manifest.json", '--questions', "$Data/single_eval/questions.jsonl",
  '--evidence', "$Run/C_retrieval/evidence.jsonl", '--image-root', $Data, '--output', "$Run/D_generation"
)
python scripts/generate_m4.py @GenerationArgs
```

重新生成时，设置 `CLOUDFLARE_ACCOUNT_ID` 和 `CLOUDFLARE_API_TOKEN`，将 `--output` 指向独立目录，并加 `--max-api-requests 100`。

## 评分与离线复核

100/100 题通过评分和结构验收，技术失败为 0。15 题正确，82 题计为 −1 分，3 题按规则识别为拒答。正确率为 15.00%，Truthfulness 为 −0.670。未命中拒答规则的回答由裁判判定，其中部分其他措辞的拒答也计为 −1 分。 [逐题评分](E_evaluation/scores.jsonl) · [指标汇总](E_evaluation/analysis.json) · [结构验收](E_evaluation/acceptance.json)

在仓库根目录使用 Miniforge 的 `ch0201-e-score` 环境和固定分词器，离线复核交付的逐题评分、裁判审计和统计。 [分词器配置](../../../../docs/M3/evaluation_paid_4096_v1/run.md)

```powershell
$Run = 'results/m4/validation_task1/task1-validation-image-kg-v1'
$ScoreArgs = @('--experiment', 'validation_task1', '--run-dir', $Run,
               '--snapshot', "$Run/A_acceptance/generation_snapshot.json")
python -X utf8 -B scripts/analyze_m4.py @ScoreArgs --no-plot
```

离线重建逐题评分时，将交付的 `E_evaluation/judge_requests.jsonl` 用作 `evaluate_m4.py` 的 `--cache`，沿用 `$ScoreArgs` 并通过 `--output-dir` 指定新目录。两种复核均无需裁判凭证。

本次 97 个裁判输入中有 15 个命中历史裁判记录。实际新增 84 次请求，含 2 次补试，共 222,758 token。`evaluation.json` 的 `judge_usage` 汇总整份审计，含历史请求。新付费运行使用独立本地账本和新输出目录，先以 `--preflight` 核对待判数及账本已有请求数。补试沿用原账本和输出目录，加 `--retry-invalid`，预算按账本中的累计请求计数。 [付费与续跑参数](../../README.md#离线复现)
