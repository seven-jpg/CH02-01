# multi_eval 数据包交付说明（实验2，B：林一方）

生成日期：2026-11-30。全组共用图片根目录约定：**`image-root` = `data/processed/m4`**（五台电脑上此路径起点可不同，清单内图片路径均从该根目录起的 POSIX 相对路径）。

## 文件

| 文件 | 说明 |
|---|---|
| `manifest.json` | m4.v1 清单，30 个完整会话、138 个样本（逐轮），全部 `split=eval`，每样本含 `images.clean`（相对路径 + 文件字节 SHA256） |
| `questions.jsonl` | 138 行，每轮一行（图片版本不重复问题行） |
| `answers.jsonl` | 138 行，逐轮独立参考答案，**仅交 A（组长）、E（张子轩）** |
| `../images/` | 共享图片目录（与 single_eval 共用），本包新增 30 张会话图 |

## 数据源与抽样

- 数据集：`crag-mm-2025/crag-mm-multi-turn-public`，revision `5f87aed919b7bb35a00a518ea401e1fb70a02d20`（不可变 commit），split `validation`
- 抽样：seed=42；按 session / 相同图像字节 / 相同 query 文本做 union-find 分组，再按会话的 domain 分布近似分层（配额贪心），30 组会话全部 `split=eval`
- 会话完整性：任一环节（答案/问题/标签/session 号）缺失的会话整体剔除，不截断；本包 0 剔除
- 图片：每会话一张原图，该会话所有轮次共用同一 `image_path`/`image_sha256`（检索侧同图只查一次）；内嵌图由 PIL 按原格式保存，**先保存再计算文件 SHA256** 填入清单

## 最终计数

- 会话 30（全部完整，轮次从 0 连续）
- 样本（轮次）138；轮次分布：2 轮×2 / 3 轮×2 / 4 轮×7 / 5 轮×14 / 6 轮×5
- 图片：30 张内嵌图（多轮数据集无外链图），每会话一张
- domain 分布（按轮次）：other 36 / shopping 22 / general object recognition 16 / animal 14 / food 13 / book 8 / plants and gardening 8 / math and science 6 / local 6 / vehicle 6 / text understanding 3

## 复跑命令

```powershell
python preprocessing/prepare_data.py --mode m4 --config experiments/m4/data_multi.json --role multi_eval --size 30 --output-dir data/processed/m4
```

注：解析阶段会对 validation 全量 586 会话逐张解码算图像哈希（约 3-4 分钟无输出，属正常，勿中断）。缩量方案用 `--size 12`。

## 验收

```powershell
python scripts/check_m4_artifacts.py --manifest data/processed/m4/multi_eval/manifest.json --questions data/processed/m4/multi_eval/questions.jsonl --answers data/processed/m4/multi_eval/answers.jsonl --image-root data/processed/m4 --conditions experiments/m4/conditions.json --condition vision_fusion_none --condition vision_fusion_full --condition vision_fusion_summary --condition vision_fusion_window2 --variant clean --report results/m4/checks/exp2_data.json
```

结果：`valid=true`，0 错误，会话轮次完整性与图片字节哈希核对一致；missing_stages 为 C/D/E 后续阶段（预期）。

## 已知限制

- 内嵌图为 PIL 重编码字节（非官方原始编码字节），清单哈希以本包文件为准
- manifest_sha256 = `4ac37ca1003061d4cd597f857d950caafacbd85a39b0da5bf293f6792d68605b`（本文件写入时）
