# finqa-table-qa

在 **FinQA**（财报表格 + 正文的数值推理，需输出可执行程序）上，用 **Qwen3-4B-Instruct + LoRA** 自建
"解析 → 单元化 → 检索/重排 → 候选约束 → 程序生成 → 执行判分"全链路，
**dev 883 题严格 exe acc 61.38%**，与论文 FinQANet 的 61.24% 同档（同一 dev 883 集；+0.14pp 在统计上无意义，不是“超过”）。

> End-to-end table QA on FinQA with a Qwen3-4B + LoRA generator and a self-built retrieval layer.
> Strict exe acc **61.38%** on dev 883 — on par with the paper's FinQANet 61.24% on the same dev 883 split (+0.14 pp, not statistically meaningful).

---

## 1. 成绩（官方严格 exe acc 口径，dev 883）

| 阶段 | 严格 Exe | 容忍（×1/×100/×0.01） | 整题齐备 | 条件准确率 |
|---|---|---|---|---|
| 句子版事实（FinQA 原协议，给 gold 行，未训练） | 18.80% | 40.32% | 90.8% | 48.9% |
| cell 级候选（5 条，未训练） | 14.72% | 33.52% | 68.6% | 48.2% |
| + LoRA（4,217 样本） | 53.23% | 54.47% | 68.6% | **75.6%** |
| + 微调 reranker | 55.83% | 56.74% | 73.0% | 74.4% |
| + 统一池（cell + 正文句） | 55.38% | 56.29% | 75.3% | 72.6% |
| + 修复多级表头切列 | 57.87% | 58.66% | 76.8% | 73.0% |
| + 修复数值格式解析 | 59.23% | 60.02% | 81.1% | 71.1% |
| **+ 用新候选重训 adapter** | **61.38%** | **62.74%** | 81.1% | 74.3% |

口径：严格 = `round(x,5) == exe_ans`；“容忍”= 在因子 `f∈{1, 100, 0.01}` 之一、相对误差 `1e-4` 内命中（吸收百分号约定差异，不是 ±100 绝对误差）；条件准确率 = cov_full 题内命中率，含容忍 532/716 = 74.3%，仅严格 515/716 = 71.9%；cov_full 716/883 = 81.1%（有金标数字的 845 题中 84.7%）。

与论文对照：

| 指标 | 论文 FinQANet | 本项目 |
|---|---|---|
| 端到端 Exe | 61.24%（dev 883） | **61.38%**（dev 883） |
| 给 gold 事实 | 70.00% | — |
| 数字级召回 @k=3 | **89.66%** | 79.6% |
| 数字级召回 @k=8 | 未报告 | **90.0%** |
| 条件准确率 | ≈68.3% | **74.3%**（含容忍；严格 71.9%） |
| 人类专家 | 91.16% | — |

**结论**：检索弱 7–10pp（同名额），模型强 6pp，端到端打平。

## 2. 架构

```
① 解析        用清洗版 table 取单元格；table_ori 前两行合并出多级表头；
              to_num 兜住 51.2% / $ -233 ( 233 ) / (1,234) / 非断空格 / 377.0(a)
       ↓
② 单元化      表格 cell → "the {行标签} of {列头} is {值}"；正文 → 一句一数字
              dev 共 25,127 个单元，平均 28.5 个/题
       ↓
③ 召回        BM25 + BAAI/bge-m3(568M) → RRF → 池深 24
              （实测：每题池子只有 28.5 个单元，这一层是负收益，见 §5）
       ↓
④ 重排        Qwen3-Reranker-0.6B（cross-encoder，score = logit(yes) − logit(no)）
              41,840 对（11,739 正 / 30,101 负）微调 2 epoch → 取 top-8
       ↓
⑤ 候选模板    A1 = 637 [table | American Express | Payments Volume = 637]
              模型只能引用 A 编号，不许写裸数字 → 结构上消灭幻觉数字
       ↓
⑥ 生成        Qwen3-4B-Instruct-2507 + LoRA（r=16, α=32, 33M 可训练参数=0.8%）
              5,164 条样本 × 2 epoch，prompt 部分 label 全 -100
       ↓
⑦ 执行判分    宽容执行器（A→值、#N、const_N、中缀）→ round(x,5)==exe_ans
```

详细报告：[`report/finqa_report.html`](report/finqa_report.html)、[`report/finqa_report.pdf`](report/finqa_report.pdf)

## 3. 目录

```
l2l3_extract_eval2.py        解析 + 单元化 + to_num（核心，多处复用）
build_unified_candidates.py  统一池 → 重排 → top-k 候选（推断入口）
build_unified_pairs.py       reranker 训练对（gold 引用即正样本，零人工标注）
train_reranker.py            Qwen3-Reranker 全参微调（BCE on logit(yes)-logit(no)）
build_train_data_unified.py  与推理同构的 SFT 数据（含执行校验）
train_lora.py                Qwen3-4B LoRA 训练（只学 answer 部分）
qwen3_finqa_v2.py            宽容执行器（A/#N/const/%）+ gold 构造
qwen3_finqa_v4.py            推理 + 判分（严格 / 容忍 ×1/×100/0.01 双口径）
cell_level_retrieval.py      cell 级检索评测（召回曲线）
diag_*.py                    归因脚本（召回 vs 重排、池子规模、脏格式）
samples/                     候选与训练样本示例（各 10 / 50 条）
results/                     全部 8 个阶段的逐题输出（§1 表每一行）
experiments/scale_control/   负结果：scale（量级）标注三档对照（逐题输出 + 复核脚本）
report/                      汇报材料
```

## 4. 复现

```bash
# 1) 取数据（不随仓库分发）
curl -L -o finqa_dev.json   https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json
curl -L -o finqa_train.json https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json
# 国内网络：加 -x http://127.0.0.1:18081

# 2) 依赖
pip install -r requirements.txt

# 3) reranker 训练数据 + 微调（约 1 小时；当前解析器产出 42,668 对，历史 41,840 对是旧解析器产物）
python build_unified_pairs.py
python train_reranker.py --pairs train_data/reranker_pairs_unified.jsonl --epochs 2 --out models/qwen3_reranker_unified

# 4) 生成器训练数据（约 40 分钟）+ LoRA（约 2.5 小时）
python build_train_data_unified.py
python train_lora.py --data train_data/train_unified.jsonl --epochs 2 --out models/lora_finqa_v2

# 5) 评测
python build_unified_candidates.py            # 生成 candidates_unified8.json
python qwen3_finqa_v4.py --cand extract_eval/candidates_unified8.json \
                         --adapter models/lora_finqa_v2
```

路径默认相对于当前工作目录；可用环境变量覆盖：`FINQA_DEV`、`FINQA_TRAIN`、`FINQA_EXTRACT_DIR`、`FINQA_OUT_DIR`、`FINQA_RESULTS_DIR`、`FT_MODEL`、`GEN_BASE`、`RERANK_BASE`。

硬件：单卡 16GB（RTX 5070 Ti 实测）。reranker 训练峰值 6.8GB，LoRA 训练峰值 9.5GB。

## 5. 五条工程发现（比数字更有用）

1. **解析 bug 值 3.86pp**：`table_ori` 多级表头只有 2 列时按它截断会整列丢数（如 338,240）；
   脏数值格式（`51.2%`、`$ -233 ( 233 )`、非断空格）被整格丢弃。修这两处，整题齐备 75.3%→81.1%。
2. **候选分布一改，adapter 必失配**：同一 adapter、格式不变、只换候选内容，613 题上掉 4.4pp；
   用新候选重训后收回并净赚 2.15pp。**换检索器必须重训生成器。**
3. **百分号约定是"假差距"**：金标程序只有 7.8%(train)/10.4%(dev) 用 `const_100`，整体是"不换算"；
   未训练模型套自己的先验（问百分比就 ×100）→ 严格与容忍口径差 18.8pp，训练后收敛到 1.4pp。
4. **RRF 粗筛在本题规模是负收益**：每题池子仅 28.5 个单元，粗筛到 24 只省 15% 计算却漏 4.4% 金标数字。
5. **容量不是瓶颈**：失败题中 94.1% 含数字错、算子错仅 2.5%；把取数从模型手里拿走（A 编号约束）后，
   条件准确率 74.3%（含容忍；严格 71.9%），高于论文 355M 专用模型的 68.3%。

## 6. 负结果：专门做 scale（千 / 百万 / 十亿量级）标注没有净收益

FinQA 的表格常在列头写明 `in thousands` / `in millions`，部分金标程序用 `const_1000` /
`const_1000000` 换算。我们把量级写进检索单元文本、候选 ctx 与 prompt，并因此重训 reranker 和
LoRA；对照组用**同一当前解析器、但不做任何 scale 标注**（同样重训两个模型），在 dev 883 上对比：

| 变体 | 解析器 | 严格 Exe | 容忍（×1/×100/×0.01） | 整题齐备 | 条件准确率 |
|---|---|---|---|---|---|
| baseline（旧解析器） | 旧 `table_ori` 截断 | 61.38% | 62.74% | 716 | 71.9% |
| control（当前解析器，无 scale） | 当前 | 62.17% | 62.97% | 719 | 72.9% |
| scale（当前解析器 + scale，B 版） | 当前 + scale 标注 | 63.08% | 63.99% | 722 | 73.0% |

- 净效果：解析器重训 **+0.79pp（+7 题，p=0.48）**；**scale 仅 +0.91pp（+8 题，p=0.45，不显著）**；
  合计 +1.70pp（+15 题，p=0.12）。883 题的分辨率约 ±2pp。
- 量级换算题（`const_1000` + `const_1000000`，46 题）：baseline 6/46 → control 13/46 → scale 11/46；
  scale 在量级题上反而少 2 题，它的 +8 题全部来自非量级题（非量级 837 题 536 → 546）。
  量级题的表观提升应记在"当前解析器重训"（补回旧版整列丢失与脏数字）账上。
- 教训：scale 版 prompt 明显变长（`prompt+answer` token 中位数 641 → 877，p95 1,014）；沿用
  `max_len=768` 会把 **88.7%** 样本的答案截成全 `-100` 标签，首版 LoRA 只有 53.68%。按 token
  分布把 `max_len` 抬到 1280 后才得到 63.08%。

逐题输出、三档拆解与离线复核脚本见 [`experiments/scale_control/`](experiments/scale_control/README.md)
（`python experiments/scale_control/verify_scale_control.py`；加 `--dev finqa_dev.json` 同时复算分桶）。

## 7. 局限（随数字一起报）

- 论文 61.24/58.86 报在 **FinQA dev 883**（同一评测集；public test 巧合同为 61.24/58.86，摘要 65.05 才是 private test）；我们 61.38% 与其同档（+0.14pp），不是"超过"。
- 聚合类题（`table_sum/average`，35 题）只有 48.6%：候选语法里没有整行聚合算子，补"行聚合候选"预计 +0.5~0.8pp。
- 单数据集验证，未做跨域（TAT-QA / AIT-QA / 自有报表）。"一句一数字"的切分是 FinQA 专属，
  通用文档需换成"带绑定的事实六元组 + ±1 句上下文"。
- 8 个金标数字在表格与正文中确实不存在，任何系统都会错。
- 当前解析器的两个已知缺口：① 无条件合并 `table_ori` 前两行，约 806/883 单行表头表的列头会带出首个数据值（如 Visa `Payments Volume (billions) $2,457`），只影响文本质量不影响数值覆盖；② 只遍历 `table` 行，164/883 dev 题 `table` 行数少于 `table_ori`，比旧版少 212 个可用 cell（train 少 1,319；修列截断 +2,065 / 修 `to_num` +630 后净 +2,483）。详见 `experiments/scale_control/README.md` 的 Parser delta 一节。

## 8. 许可

代码 MIT。FinQA 数据集版权归原作者（Chen et al., EMNLP 2021, arXiv:2109.00122），本仓库不重新分发数据。
