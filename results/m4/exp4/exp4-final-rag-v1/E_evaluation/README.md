# 实验 4 图像鲁棒性｜新版检索

50 道题来自官方质量标为 normal 的原图，统一生成五种扰动。每种方法对每个变体均有效评分 50/50，技术失败 0。配对单位是题目，每一行相对本方法原图计算差值。

| 图片版本 | 有图＋Web 正确率 / Truthfulness | Web Δ正确率（百分点） / ΔTruthfulness | 有图＋固定融合 正确率 / Truthfulness | 融合 Δ正确率（百分点） / ΔTruthfulness |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 26% / −0.48 | 0 / 0.00 | 20% / −0.60 | 0 / 0.00 |
| 轻模糊 | 24% / −0.52 | −2 / −0.04 | 20% / −0.60 | 0 / 0.00 |
| 强模糊 | 24% / −0.52 | −2 / −0.04 | 22% / −0.56 | +2 / +0.04 |
| 低光 | 24% / −0.52 | −2 / −0.04 | 22% / −0.56 | +2 / +0.04 |
| 强低光 | 24% / −0.52 | −2 / −0.04 | 20% / −0.60 | 0 / 0.00 |
| 遮挡 | 22% / −0.56 | −4 / −0.08 | 24% / −0.52 | +4 / +0.08 |

**RQ3。** Web 组在本批扰动图上少答对 1–2 题，遮挡下降最多。固定融合组相对自身原图持平或净增 1–2 题。遮挡时融合组由 4 道错题改对、2 道对题改错，净增 2 道，且比同版 Web 组多对 1 道。其余五个版本的绝对成绩均是 Web 组更高。六版合计，Web 正确 72/300、融合正确 64/300。

扰动改变了生成图像，也可能改变实际检索证据。遮挡时，融合组有 18/50 题的 Web 证据和 34/50 题的 Image-KG 证据发生变化。原图与遮挡的 50 对请求中，Web 组 0 对使用同一 Cloudflare 端点，融合组 10 对使用同一端点。每题占 2 个百分点，遮挡下的净增是本批条件的实测结果。端点也在变化，现有数据无法单独估计融合对抗遮挡能力的影响。 [生成请求](../D_generation/requests.jsonl)

## 原图与遮挡案例

- **标识读取变差，`14972d23-8b98-4427-864b-98a88436f482`。** 参考为 DKNY 指 Donna Karan New York。融合组原图答对，遮挡后把标识读成 DKNA 并答 Denim Jeans。两次 Web 都命中“缩写”的通用网页，Image-KG 实体由 puma 变为 muji。 [原图](../../../../../data/processed/m4/images/7fbb8095cdae56486216a2e1965cddb9a2d7b2deece9d07ddd0772a68b39e94e.jpg) · [遮挡图](../../../../../data/processed/m4/images/occlusion_7fbb8095cdae56486216a2e1965cddb9a2d7b2deece9d07ddd0772a68b39e94e.png) · [原图请求](../D_generation/requests.jsonl#L107) · [遮挡请求](../D_generation/requests.jsonl#L257)
- **物种断言消失，`595fe661-967b-44b5-a06e-de7dd2c98eee`。** 参考为槟榔棕每 2–3 年换盆。原图融合沿 `Majesty palm` 命中说错物种，遮挡组答每 2–3 年且省去物种断言，按题目所问判对。 [原图](../../../../../data/processed/m4/images/66b23ddf157e45a54e71fd023f23a874a067842d9951b83d58d37c0fe08e658d.jpg) · [遮挡图](../../../../../data/processed/m4/images/occlusion_66b23ddf157e45a54e71fd023f23a874a067842d9951b83d58d37c0fe08e658d.png) · [原图请求](../D_generation/requests.jsonl#L120) · [遮挡请求](../D_generation/requests.jsonl#L270)

[600 条逐题评分](scores.jsonl) · [分版本和相对原图配对](analysis.json) · [成对降幅图](comparison.png)
