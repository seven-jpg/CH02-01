# 新阶段实验结果目录

- [exp1 多模态与纯文本](exp1/README.md)
- [exp2 上下文策略](exp2/README.md)
- [exp3 消融](exp3/README.md)
- [exp4 鲁棒性](exp4/README.md)
- [exp5 跨域分析](exp5/README.md)
- [exp6 图像质量自适应](exp6/README.md)

各实验目录按运行编号组织 C 的证据、D 的预测、E 的评分和图表、A 的验收报告。重复使用的原始数据与已有预测通过清单和复用记录引用。

`a_preparation/` 是组长离线准备检查记录，使用合成联调数据，不是六个实验的正式成绩。[实验配置入口](../../experiments/m4/README.md)列出了共用配置和各实验的条件。

## 评分口径与原版验收

沿用 [M3 的 4096-token 裁判配置](../../experiments/m3/evaluation_4096.json)。对生成答案用固定的 Llama 3.2 1B 分词器截取前 75 token。按 M3 规则先识别 “I don't know” 或 “I do not know” 类拒答，再检查与参考答案的精确匹配，剩余由 AutoDL 上的 DeepSeek-V4.1-Flash 使用固定提示判分。表中的拒答指规则匹配到的回答。其他措辞可能由裁判作为错误计分。参考答案仅进入评分。裁判模型修订号由提供商接口留空。

正确、错误、正常拒答分别记 +1、−1、0，与官方自动评测一致。正确率为正确数除以已评分数，Truthfulness 为逐题分数均值。生成或裁判技术失败单列，覆盖率分母是全部预期记录。题级比较取双方共同成功评分的题号和图片版本。会话比较取双方共同完整会话，每个会话内先做逐轮平均，再等权汇总会话。课设使用固定样本和第三方裁判，比赛终评还包括人工全文审核。 [竞赛评价说明](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/challenge_rules)

实验 2 和 3 的 `session_comparison.json` 并列记录全轮 Truthfulness 和按官方提前停止规则复算的会话 Truthfulness。两列使用同一批完整会话和同一批裁判判词。官方聚合从连续两轮未答对之后开始，将其余轮次计为缺失 0 分，会话分母仍为全部轮次。正常拒答也计入连续未答对，技术失败所在会话按完整覆盖规则排除。成对差值使用两个条件共同完整的会话。 [官方公开聚合函数](https://github.com/facebookresearch/CRAG-MM/blob/main/evaluation/evaluation_utils.py)

| 实验 | 正式评分 | 本实验新增裁判调用 | 结构验收 |
| --- | ---: | ---: | --- |
| 1 | 300 / 300 | 224，含 2 次补试 | 通过 |
| 2 | 552 / 552 | 332，含 2 次补试 | 通过 |
| 3 | 690 / 690，含 552 条复用 | 72 | 通过 |

共调用 628 次，含 4 次返回不完整后的补试。最终技术失败为 0。提供商返回的累计裁判用量为 1,560,857 token，包含失败尝试。[验收记录](checks/E_exp1-3_scoring.json)与各运行的 `evaluation.json` 记录配置及文件哈希。实验 3 的 552 条复用分来自实验 2 原评分，新增组另有两条裁判输入与实验 2 相同，直接读取成功缓存。

## 与竞赛公开成绩对照

本组 Task 1 使用原图与 Top-1 Image-KG，Task 2 取新版单轮多源条件中表现最好的固定融合，Task 3 取有图多轮上下文策略中表现最好的摘要。双方成绩并列用于课设阶段比较。

| 竞赛任务 | 本组条件与评分范围 | 本组正确率 / Truthfulness | AIcrowd 公开榜首正确率 / Truthfulness | 榜首与本组的 Truthfulness 分差 |
| --- | --- | ---: | ---: | ---: |
| Task 1 单源增强 | 课程单轮验证集，原图＋Top-1 Image-KG，100/100 题 | 15.00% / −0.670 | Dianping-Trust-Safety，18.1% / +0.073 | +0.743 |
| Task 2 多源增强 | 实验 1，有图＋固定融合，100/100 题 | 22.00% / −0.560 | db3，21.8% / +0.124 | +0.684 |
| Task 3 多轮问答 | 实验 2，摘要，138/138 轮、30/30 个完整会话 | 36.96% / −0.246 | BlackPearl，26.9% / +0.175 | +0.421 |

本组用公开 validation 的固定抽样和 DeepSeek-V4.1-Flash 裁判，官方参考实现的默认裁判是 GPT-4o。AIcrowd Phase 2 公开榜显示私有测试集的自动评测结果，获奖结果另经人工终评。 [官方参考裁判配置](https://github.com/facebookresearch/CRAG-MM/blob/main/evaluation/config.py#L16) · [Phase 2 公告](https://discourse.aicrowd.com/t/phase-2-now-open-important-updates-and-announcements/17080) · [自动评测与终评规则](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/challenge_rules) · [Task 1 公开榜](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/problems/single-source-augmentation/leaderboards) · [Task 2 公开榜](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/problems/multi-source-augmentation/leaderboards) · [Task 3 公开榜](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/problems/multi-turn-qa/leaderboards)

表中本组单轮按题、多轮按全部 138 轮计算正确率和 Truthfulness。Task 3 榜首的 Truthfulness 与榜上正确率减错误率的数值一致。摘要组按公开参考代码的提前停止规则复算后，会话等权的 Truthfulness 为 −0.095，详见会话对照。表中分差仅供课设参考。 [实验 1 逐题统计](exp1/exp1-final-rag-v1/E_evaluation/analysis.json) · [实验 2 逐轮统计](exp2/exp2-final-rag-v1/E_evaluation/analysis.json) · [实验 2 会话复算](exp2/exp2-final-rag-v1/E_evaluation/session_comparison.json)

两项单轮任务的正确率与对应榜首接近。本组 Task 1 和 Task 2 分别有 82.0% 和 78.0% 的回答计为 −1 分，其中包含部分未命中规则的拒答。两项任务按规则识别的拒答分别占 3.0% 和 0.0%。对应榜首的 Hallucination 分别为 10.8% 和 9.4%，Missing 分别为 71.1% 和 68.8%。两边计入 −1 分的比例差异在算式上解释了大部分 Truthfulness 分差。 [Task 1 评分与复核](validation_task1/task1-validation-image-kg-v1/README.md#评分与离线复核) · [Task 2 本组结果](exp1/exp1-final-rag-v1/E_evaluation/README.md)

## 离线复现

从仓库根目录在 Miniforge 的 `ch0201-e-score` 环境运行。需要为新运行出图或重绘时，运行 `python -m pip install matplotlib==3.11.2`，与交付图使用的版本一致。 [分词器本地配置](../../docs/M3/evaluation_paid_4096_v1/run.md)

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

## 新版检索评分复核

新版评分仍使用同一方法。取各运行目录内的 `A_acceptance/generation_snapshot.json`，实验 3 和实验 6 的复用源分别取新版实验 2 和实验 4。下面复核已交付的实验 1–6，无需裁判凭证。

实验 1–4 有效评分分别为 300/300、551/552、689/690 和 600/600。实验 3 的技术失败来自实验 2 的同一条记录。实验 5 两个开发集各 60/60，目标测试为 50/50。实验 1–4 和实验 5 开发集实付裁判请求 938 次，含 3 次补试。目标测试另用 50 次，无补试。 [实验 5 目标测试](exp5/README.md#目标域测试评分) · [新版验收与用量](checks/E_final_rag_scoring.json)

实验 6 有效评分 600/600，直接复用实验 4 的 396 条评分，其余评分共新增 74 次裁判请求，无补试。 [实验 6 结果](exp6/README.md) · [结构验收](checks/E_exp6_adaptive_scoring.json)

```powershell
foreach ($number in 1, 2, 3, 4, 5, 6) {
    $experiment = "exp$number"
    $names = if ($number -eq 5) { 'source_dev', 'target_dev', 'target_test' } else { $experiment }
    foreach ($name in $names) {
        $version = if ($number -eq 6) { 'final-v1' } else { 'final-rag-v1' }
        $run = "results/m4/$experiment/$name-$version"
        $params = @('--experiment', $experiment, '--run-dir', $run,
                    '--snapshot', "$run/A_acceptance/generation_snapshot.json")
        if ($number -eq 3) { $params += @('--source-run-dir', 'results/m4/exp2/exp2-final-rag-v1') }
        if ($number -eq 6) { $params += @('--source-run-dir', 'results/m4/exp4/exp4-final-rag-v1') }
        if ($number -le 3) {
            $params += @('--baseline-run-dir', "results/m4/$experiment/$experiment-k1-v1")
        }
        if ($name -eq 'target_test') {
            $params += @('--target-selection', 'results/m4/exp5/E_domain_selection.json',
                         '--evidence', "$run/C_retrieval/evidence_selected.jsonl")
        }
        python -X utf8 -B scripts/analyze_m4.py @params
        if ($LASTEXITCODE -notin 0, 2) { throw "复核失败：$run" }
    }
}
```

`analyze_m4.py` 返回 2 表示评分记录核验通过且含技术失败。实验 1–3 的 `retrieval_comparison.json` 给出同条件、同题的新旧差值。实验 4 在每种方法内按题号配对原图和扰动图，比较绝对成绩和相对原图变化。实验 5 的开发集须满足完整覆盖再选参，两个选择及目标测试证据的哈希记录在 [E 的选参交接](exp5/E_domain_selection.json) 中。

离线重建新版实验 2 时，用交付的裁判审计作 `--cache`，加 `--finalize-incomplete` 保留一条裁判技术失败，再复核新目录。

```powershell
$run = 'results/m4/exp2/exp2-final-rag-v1'
$output = 'results/m4/exp2/exp2-final-rag-v1-replay'
$params = @('--experiment', 'exp2', '--run-dir', $run,
            '--snapshot', "$run/A_acceptance/generation_snapshot.json", '--output-dir', $output)
python -X utf8 -B scripts/evaluate_m4.py @params --cache "$run/E_evaluation/judge_requests.jsonl" --finalize-incomplete
if ($LASTEXITCODE -notin 0, 2 -or -not (Test-Path -LiteralPath "$output/evaluation.json")) { throw '评分导出失败' }
python -X utf8 -B scripts/analyze_m4.py @params --baseline-run-dir results/m4/exp2/exp2-k1-v1 --no-plot
```
