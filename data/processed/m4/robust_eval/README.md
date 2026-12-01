# robust_eval 数据包交付说明（实验4，B：林一方）

生成日期：2026-12-01。全组共用图片根目录约定：**`image-root` = `data/processed/m4`**（五台电脑上此路径起点可不同，清单内图片路径均从该根目录起的 POSIX 相对路径）。

## 文件

| 文件 | 说明 |
|---|---|
| `manifest.json` | m4.v1 清单，50 个样本、全部 `split=eval`，每样本含 6 个变体（clean 引用实验1 原文件，其余 5 个为本包生成） |
| `questions.jsonl` | 50 行（复用实验1 原题文本与标签，manifest_sha256 已更新） |
| `answers.jsonl` | 50 行，独立参考答案，**仅交 A（组长）、E（张子轩）** |
| `variants.jsonl` | 250 行审计清单：每张变体的方法/实际参数/原图哈希/变体哈希/QC 结果/官方质量标签（交 C/D/E 共用） |
| `quality.jsonl` | 300 行：每题每个版本的实际质量值（brightness=灰度均值、sharpness=3×3 拉普拉斯方差，与 eda.py `_image_proxies` 同定义），供实验6 与组长验收 |
| `calibration_record.json` | 选参校准记录（锚点/方法/实测值/开发图口径），对应脚本 preprocessing/_calibrate_perturbation.py |
| `../images/` | 本包新增 250 个变体文件（`<变体>_<原图哈希>.png`）；clean 直接引用实验1 的文件，不重复存储 |

## 变体方案（六档，与组长确认）

每档与 clean 成对比较。**"对齐档"与"压低档（strong）"两层的含义**：

| 变体 | 参数 | 档位含义 |
|---|---|---|
| `clean` | 实验1 原文件（同路径同字节哈希，供复用核验） | 基准 |
| `blur` | 运动模糊 长度 **L=5** | **对齐档**：按官方 blurred 类的观感水平校准（见下） |
| `blur_strong` | 运动模糊 长度 **L=21** | **压低档**：设计档，明显拖影、与对齐档拉开差距 |
| `low_light` | 亮度系数 **0.58** | **对齐档**：官方 low light 类亮度中位比率的闭式解 |
| `low_light_strong` | 亮度系数 **0.25** | **压低档**：设计档，更黑 |
| `occlusion` | 中心矩形 0.4×0.4 纯黑（面积 16%） | 设计档（官方遮挡无量化锚点，不校准） |

**为什么 blur 改用运动模糊（替换原计划的高斯模糊）**：官方 blurred 类的模糊主要来自真实拍摄的手抖/移动拖影，方向性运动模糊比各向同性的高斯模糊更接近真实退化形态；且校准目标一致（见下），方法参数更直观（单一长度 L）。

## 选参依据（简述）

- **锚点**：官方退化类 vs normal 类的代理指标中位比率（M3 EDA 全量统计）——low light 亮度比率 69.01/118.86 = 0.5806；blurred 清晰度比率在 960×1280 消费尺度下实测 0.7073
- **low_light**：PIL Brightness 为逐像素乘法，亮度比率严格等于系数 → 对齐档取闭式解 0.58
- **blur**：在 30 张官方 normal 开发图（seed=42 随机）上对运动模糊长度做二分反解，目标是"全分辨率扰动 → 缩到 960×1280（官方开源 agent 的消费尺度）→ 清晰度比率 ≈ 0.7073"→ L=5（实测 0.709）
- **压低档**：0.25 / L=21 为设计档（明显强于对齐档、不毁灭信息），不声称与任何官方分布对齐
- 全部参数确定、无随机；扰动一律从 clean 独立生成（不链式叠加）；输出 PNG、保持原尺寸

## 最终计数

- 题源（组长口径）：实验1 100 题中官方 image_quality=normal 的题（候选 84），先排除与扰动校准开发图重叠的题（2 题），剩余按字符串排序、`random.Random(42).sample` 抽 50，全部 split=eval
- 选中题的 domain 分布：food 10 / plants and gardening 8 / local 5 / vehicle 5 / shopping 5 / other 4 / text understanding 4 / general object recognition 4 / animal 4 / math and science 1
- 图片：250 个变体文件 + clean 引用实验1 文件；每张变体通过质检（可解码 / PNG / 尺寸一致 / 像素确实变化）
- 质量值：300 行（50 题 × 6 版本），全部 status=ok
- 官方质量标签分布（50 题全部为 normal，设计如此）

## 复跑命令

```powershell
python preprocessing/prepare_perturbations.py --size 50 --output-dir data/processed/m4
```

参数写死在脚本 `VARIANT_PARAMS` 字典中（一行可改）。

## 验收

```powershell
python scripts/check_m4_artifacts.py --manifest data/processed/m4/robust_eval/manifest.json --questions data/processed/m4/robust_eval/questions.jsonl --answers data/processed/m4/robust_eval/answers.jsonl --image-root data/processed/m4 --conditions experiments/m4/conditions.json --condition vision_web_none --condition vision_fusion_none --report results/m4/checks/exp4_data.json
```

结果：`valid=true`，0 错误，6 变体 × 50 题全部图片字节哈希核对一致。

## 需要组长配合修改的文件

本包使用了两个新变体名，需要组长在以下两处同步（B 已在本地改过 contracts，组长远端修改后全组生效）：

1. `src/contracts/m4.py` 的 `IMAGE_VARIANTS`：加入 `blur_strong`、`low_light_strong`（验收器的 `--variant` choices 自动跟随该常量，无需另改）
2. `experiments/m4/plan.json`：`perturbations` 段参数更新（motion_blur L=5/21、low_light 0.58/0.25）、exp4 与 exp6 两处的 `variants` 列表同步加两个新名

## 已知限制

- 对齐档的模糊/低光按官方标注水平本身就较轻微（官方 blurred/low light 为轻度退化）；压低档承担"明显退化"的角色
- 消费尺度假设为 960×1280（官方开源 agent 输入尺寸）；若 D 的生成 API 输入尺度显著不同，参数字典调整后重跑即可
- manifest_sha256 = `79d3332b23f05c1c335f83ad27cc6df071ad69422ea302c75148374f03295fad`（本文件写入时）
