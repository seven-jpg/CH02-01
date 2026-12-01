# 实验1至6目录

共用配置在 [plan.json](plan.json)，条件定义在 [conditions.json](conditions.json)。每个实验有独立入口和结果目录，数据按实际清单角色共用。

| 实验入口 | 数据角色 | 结果 |
|---|---|---|
| [实验1 多模态与纯文本](exp1/README.md) | single_eval | [结果目录](../../results/m4/exp1/README.md) |
| [实验2 上下文策略](exp2/README.md) | multi_eval | [结果目录](../../results/m4/exp2/README.md) |
| [实验3 消融](exp3/README.md) | multi_eval | [结果目录](../../results/m4/exp3/README.md) |
| [实验4 鲁棒性](exp4/README.md) | robust_eval | [结果目录](../../results/m4/exp4/README.md) |
| [实验5 跨域分析](exp5/README.md) | source_dev、target_dev、target_test | [结果目录](../../results/m4/exp5/README.md) |
| [实验6 图像质量自适应](exp6/README.md) | robust_eval、quality_dev | [结果目录](../../results/m4/exp6/README.md) |

`exp*/entry.json` 仅指向共用计划与结果目录，不复制模型参数。共用历史、接口和验收代码在 `src/history/`、`src/contracts/m4.py`、`scripts/check_m4_artifacts.py`。

数据目录统一使用 `data/processed/m4/single_eval/`、`multi_eval/`、`robust_eval/`、`source_dev/`、`target_dev/`、`target_test/`、`quality_dev/`。这些名字是清单角色，行内 `split` 仍为 `dev` 或 `eval`。

详细交接见[组长代码说明](../../docs/M4_execution/06_组长代码交付与运行.md)和[总分工](../../docs/M4_execution/00_总分工与交接计划.md)。各自实验产物做齐后交下一环节，共用配置在正式运行前统一冻结。

2026年12月1日，实验4与6改为 normal 子集的六种图片版本。下游先读[六版本更新说明](../../docs/M4_execution/实验4与6_六版本更新说明.md)，同步代码、参数和数据清单后再运行。
