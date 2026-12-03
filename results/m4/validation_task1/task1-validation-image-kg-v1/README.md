# Task 1 的课程验证集补测

复用实验一已经冻结的 100 道单轮验证题、原图和参考答案。每题的模型输入只包含问题、原图和 Top-1 Image-KG 证据。沿用实验一最终版的 Cloudflare Llama 3.2 11B Vision 生成配置，评测用 AutoDL DeepSeek-V4.1-Flash、75 token 截断和 Truthfulness。汇报口径为「Task 1 单源设置，课程验证集 100 题」，官方榜单成绩可同时作为参照。

100 条检索证据已从同一批题的最终版图像候选重组并验收，来源和文件哈希见 `C_retrieval/run_meta_retrieval.json`。生成预检覆盖 100 题，题目清单、问题和证据字节绑定在 `A_acceptance/generation_snapshot.json`。仓库已有这批原图、题目和参考答案。若收到的是交接 ZIP，从 `main` 提交 `0b9523a` 或后续兼容版本取出仓库，把 ZIP 解压到仓库根目录，保留目录结构。

## 熊天赐生成

在仓库根目录使用现有项目 Python 环境。第一条运行命令只做离线预检。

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

确认现有 Cloudflare 账号额度后，在具有原有 `CLOUDFLARE_ACCOUNT_ID` 和 `CLOUDFLARE_API_TOKEN` 的进程里运行。100 题各答一次。按历史同模型记录估算约 3,300 Neurons，实际用量以 `requests.jsonl` 和账号后台为准。调用预算耗尽时保留同一目录的检查点，确认额度后续跑。完成后交 `D_generation/requests.jsonl`、`predictions.jsonl` 和 `generation.json`。

```powershell
python scripts/generate_m4.py @GenerationArgs --max-api-requests 100
```

## 张子轩评分

拿到生成记录后，沿用实验一的裁判配置、评分分词器和 `JUDGE_API_KEY`。先跑预检确认要发给裁判的题数，按账户额度执行正式评分。规则直接判分与命中评分缓存的题可以节省调用。

```powershell
$Data = 'data/processed/m4'
$Run = 'results/m4/validation_task1/task1-validation-image-kg-v1'
$Snapshot = "$Run/A_acceptance/generation_snapshot.json"
$JudgeArgs = @(
  '--experiment', 'validation_task1', '--run-dir', $Run, '--snapshot', $Snapshot,
  '--data-root', $Data, '--config', 'experiments/m3/evaluation_4096.json',
  '--cache', 'search_indices/validation_task1/judge.jsonl'
)
python scripts/evaluate_m4.py @JudgeArgs --preflight
python scripts/evaluate_m4.py @JudgeArgs --allow-paid-api --max-api-requests 100
python scripts/analyze_m4.py --experiment validation_task1 --run-dir $Run --snapshot $Snapshot --data-root $Data --no-plot
```

交回 `E_evaluation/analysis.json` 的正确率、错误率、拒答率、Truthfulness 及实际评分覆盖。原始逐题标签见 `E_evaluation/scores.jsonl`。
