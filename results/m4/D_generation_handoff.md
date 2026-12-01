# M4 实验 1–3 生成交接

| 实验 | 已校验的生成交付 | 运行编号 |
|---|---|---|
| 实验 1 | [300 条预测](exp1/exp1-k1-v1/D_generation/predictions.jsonl)、[请求与用量](exp1/exp1-k1-v1/D_generation/requests.jsonl)、[校验报告](checks/exp1_generation_final.json) | `exp1-k1-v1` |
| 实验 2 | [552 条预测](exp2/exp2-k1-v1/D_generation/predictions.jsonl)、[请求与历史](exp2/exp2-k1-v1/D_generation/requests.jsonl)、[108 条摘要](exp2/exp2-k1-v1/D_generation/summaries.jsonl)、[校验报告](checks/exp2_generation_final.json) | `exp2-k1-v1` |
| 实验 3 | [138 条新增预测](exp3/exp3-k1-v1/D_generation/predictions.jsonl)、[新增请求与用量](exp3/exp3-k1-v1/D_generation/requests.jsonl)、[552 条逐条复用映射](exp3/exp3-k1-v1/D_generation/reuse_map.json)、[新增组校验报告](checks/exp3_generation_final.json) | `exp3-k1-v1` |

实验三评分用新增的纯文字＋Web 组，以及复用映射指向的实验二四组。三项技术失败均为 0。`session_id`、`turn_index`、`condition_id` 位于请求和预测记录中。耗时、token 和 Neurons 位于请求及摘要的 `usage` 字段。实验二续跑时切换了 Cloudflare 账号，恢复后的实际端点哈希保留在请求和摘要记录中。

生成设置采用 [实验 1](freezes/exp1_generation_v1.json)、[实验 2](freezes/exp2_generation_v1.json) 和 [实验 3](freezes/exp3_generation_v1.json) 的生成快照。每份快照固定模型、生成参数、条件表及清单、问题与证据的文件哈希。裁判配置和评分由下游补充。

## 复现输入校验与生成

从仓库根目录在 PowerShell 中运行。实验 2 需要 `tokenizers` 和固定的 [Llama 3.2 Vision 分词器](https://huggingface.co/unsloth/Llama-3.2-11B-Vision-Instruct/resolve/677b0c1b7008230a0fb88708c5550748e72b9a83/tokenizer.json)。将文件保存为 `results/development/m4_llama_tokenizer/tokenizer.json`。入口会核对该文件的 SHA-256。词表已逐条与 [Meta 官方分词器](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3/tokenizer.model) 核对。

```powershell
$experiments = 1, 2, 3
foreach ($number in $experiments) {
    $role = if ($number -eq 1) { 'single_eval' } else { 'multi_eval' }
    $sourceRun = "exp${number}-k1-v1"
    $replayRun = "exp${number}-replay-v1"
    $data = "data/processed/m4/$role"
    $runArgs = @(
        'scripts/generate_m4.py', 'run',
        '--snapshot', "results/m4/freezes/exp${number}_generation_v1.json",
        '--manifest', "$data/manifest.json", '--questions', "$data/questions.jsonl",
        '--image-root', 'data/processed/m4',
        '--evidence', "results/m4/exp${number}/$sourceRun/C_retrieval/evidence.jsonl",
        '--output', "results/m4/exp${number}/$replayRun/D_generation",
        '--experiment', "exp$number", '--role', $role, '--run-id', $replayRun
    )
    if ($number -eq 2) {
        $runArgs += @('--tokenizer-dir', 'results/development/m4_llama_tokenizer')
    }
    python -X utf8 -B @runArgs
    if ($LASTEXITCODE -ne 0) { break }
}
```

上述命令默认离线校验。正式复现某一项时，将 `$experiments` 设为该实验编号，在当前进程设置已开通模型许可的 `CLOUDFLARE_ACCOUNT_ID` 和 `CLOUDFLARE_API_TOKEN`，再在 `python` 调用末尾追加 `--max-api-requests 800 --max-neurons 9000`。已有当日用量时按剩余额度下调。达到额度暂停后，使用同一个复现运行编号、输出目录和快照续跑。实验 3 只调用新增组，其余四组取自同一批实验 2 的产物。
