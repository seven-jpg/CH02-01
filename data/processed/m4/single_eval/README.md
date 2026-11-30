# single_eval 数据包交付说明（实验1，B：林一方）

生成日期：2026-11-30。全组共用图片根目录约定：**`image-root` = `data/processed/m4`**（五台电脑上此路径起点可不同，清单内图片路径均从该根目录起的 POSIX 相对路径）。

## 文件

| 文件 | 说明 |
|---|---|
| `manifest.json` | m4.v1 清单，100 个样本，全部 `split=eval`，每样本含 `images.clean`（相对路径 + 文件字节 SHA256） |
| `questions.jsonl` | 100 行，每题一行（图片版本不重复问题行） |
| `answers.jsonl` | 100 行，独立参考答案，**仅交 A（组长）、E（张子轩）** |
| `../images/` | 共享图片目录，100 个文件（每题一张唯一图片） |

## 数据源与抽样

- 数据集：`crag-mm-2025/crag-mm-single-turn-public`，revision `e3a061380b9e5c7cab76f6001173872fe9149081`（不可变 commit），split `validation`
- 抽样：seed=42；先按 session / 相同图像字节 / 相同官方 image_url / 相同 query 文本做 union-find 分组，再按真实 domain 分布近似分层（配额贪心），100 题全部 `split=eval`
- 外链图：选中的外链题逐个下载（15s 超时、重试 1 次）并解码验证；失败则按抽样顺序补抽，直至满 100
- 图片：内嵌图由 PIL 按原格式保存；外链图保存下载原始字节；**先保存再计算文件 SHA256** 填入清单

## 最终计数

- 样本 100（100 个独立会话，turn_index 均为 0）
- 内嵌图 93 / 外链图 7（下载成功）
- 唯一图片文件 100（每题一张）
- domain 分布：plants and gardening 17 / vehicle 14 / local 14 / food 12 / shopping 9 / general object recognition 8 / animal 8 / text understanding 7 / other 6 / math and science 3 / book 2（fashion、sports 官方单轮本为 0）
- query_category：simple-knowledge 47 / multi-hop 17 / aggregation 14 / comparison 14 / reasoning 6 / simple-recognition 2

## 复跑命令

```powershell
python preprocessing/prepare_data.py --mode m4 --config experiments/m3/data.json --role single_eval --size 100 --output-dir data/processed/m4
```

注：解析阶段会对 validation 全量 1938 行逐张解码算图像哈希（约 5-7 分钟无输出，属正常，勿中断）。缩量方案用 `--size 50`。

## 验收

```powershell
python scripts/check_m4_artifacts.py --manifest data/processed/m4/single_eval/manifest.json --questions data/processed/m4/single_eval/questions.jsonl --answers data/processed/m4/single_eval/answers.jsonl --image-root data/processed/m4 --conditions experiments/m4/conditions.json --condition text_web_none --condition vision_web_none --condition vision_fusion_none --variant clean --report results/m4/checks/exp1_data.json
```

结果：`valid=true`，0 错误，图片字节哈希核对一致；missing_stages 为 C/D/E 后续阶段（预期）。

## 已知限制

- 内嵌图为 PIL 重编码字节（非官方原始编码字节），清单哈希以本包文件为准
- 外链图仅 7 张成功；内嵌与外链图之间不做跨来源内容去重
- manifest_sha256 = `f2d11f1862f898489c18faf62ef1a98dd7622a8271779aad4e0776fa154c5397`（本文件写入时）
