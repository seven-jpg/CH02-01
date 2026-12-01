# 新阶段实验结果目录

- [exp1 多模态与纯文本](exp1/README.md)
- [exp2 上下文策略](exp2/README.md)
- [exp3 消融](exp3/README.md)
- [exp4 鲁棒性](exp4/README.md)
- [exp5 跨域分析](exp5/README.md)
- [exp6 图像质量自适应](exp6/README.md)

各实验目录按运行编号组织 C 的证据、D 的预测、E 的评分和图表、A 的验收报告。重复使用的原始数据与已有预测通过清单和复用记录引用。

`a_preparation/` 是组长离线准备检查记录，使用合成联调数据，不是六个实验的正式成绩。[实验配置入口](../../experiments/m4/README.md)列出了共用配置和各实验的条件。

## 实验 1–3 评分口径与验收

沿用 [M3 的 4096-token 裁判配置](../../experiments/m3/evaluation_4096.json)。对生成答案用固定的 Llama 3.2 1B 分词器截取前 75 token。按 M3 规则先识别 “I don't know” 或 “I do not know” 类拒答，再检查与参考答案的精确匹配，剩余由 AutoDL 上的 DeepSeek-V4.1-Flash 使用固定提示判分。表中的拒答指规则匹配到的回答。其他措辞可能由裁判作为错误计分。参考答案仅进入评分。裁判模型修订号由提供商接口留空。

正确、错误、正常拒答分别记 +1、−1、0。正确率为正确数除以已评分数，Truthfulness 为逐题分数均值。生成或裁判技术失败单列，覆盖率分母是全部预期记录。题级比较取双方共同成功评分的题号和图片版本。会话比较取双方共同完整会话，每个会话内先做逐轮平均，再等权汇总会话。本次保留真实会话的全部轮次，每轮独立判分。课程使用的固定样本、第三方裁判和三档计分与公开排行榜的设置有差异。[竞赛评价说明](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025#evaluation-metrics)

| 实验 | 正式评分 | 本实验新增裁判调用 | 结构验收 |
| --- | ---: | ---: | --- |
| 1 | 300 / 300 | 224，含 2 次补试 | 通过 |
| 2 | 552 / 552 | 332，含 2 次补试 | 通过 |
| 3 | 690 / 690，含 552 条复用 | 72 | 通过 |

共调用 628 次，含 4 次返回不完整后的补试。最终技术失败为 0。提供商返回的累计裁判用量为 1,560,857 token，包含失败尝试。[验收记录](checks/E_exp1-3_scoring.json)与各运行的 `evaluation.json` 记录配置及文件哈希。实验 3 的 552 条复用分来自实验 2 原评分，新增组另有两条裁判输入与实验 2 相同，直接读取成功缓存。

## 离线复现

从仓库根目录在 Miniforge 的 `ch0201-e-score` 环境运行。分词器沿用 [M3 本地配置](../../docs/M3/evaluation_paid_4096_v1/run.md)。重绘 PNG 需要 Matplotlib，交付图使用 3.11.2 生成。

```powershell
conda activate ch0201-e-score
foreach ($number in 1, 2, 3) {
    $run = "results/m4/exp$number/exp$number-k1-v1"
    $params = @('--experiment', "exp$number", '--run-dir', $run,
                '--snapshot', "results/m4/freezes/exp${number}_generation_v1.json")
    if ($number -eq 3) { $params += @('--source-run-dir', 'results/m4/exp2/exp2-k1-v1') }
    python -X utf8 -B scripts/analyze_m4.py @params
    if ($LASTEXITCODE -ne 0) { break }
}
```

`analyze_m4.py` 逐条重放规则与裁判审计，复算 `analysis.json` 和多轮 `sessions.jsonl`。交付图按验收记录的 SHA-256 核验，重绘图旁会记录图和统计的 SHA-256。已有重绘图缺少记录或校验失败时，用 `--plot-output <新的PNG路径>` 另存。仅复核评分和统计时加 `--no-plot`。

`evaluate_m4.py` 使用相同输入参数。加 `--cache "$run/E_evaluation/judge_requests.jsonl" --preflight` 可离线检查输入和缓存。省略 `--preflight` 并指定独立的 `--output-dir`，可用同一审计文件重建评分。正式 `evaluation.json` 保留原运行的源码哈希，新目录的元数据记录复现所用的源码哈希。实验 1–3 离线重建的逐题评分、裁判审计和统计文件与交付文件逐字节一致。

调用裁判时，使用单独的本地账本，并显式提供 `--allow-paid-api --max-api-requests <累计授权上限>`。首次调用前，输出目录会记录绑定的账本位置和评分输入。续跑必须沿用原账本，`--retry-invalid` 允许对已收到但格式无效的响应补试一次。若导出中断且已有评分或审计文件，入口会用同一账本离线补齐经核验的产物，最后写入 `evaluation.json`。已有文件残缺或内容不一致时，使用同一账本和新的 `--output-dir` 离线重建。
