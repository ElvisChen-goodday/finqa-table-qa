# finqa-table-qa

End-to-end table QA on **FinQA** (financial tables + text, answer = an executable program) with a
self-built **parse → unitize → retrieve/rerank → candidate-constrained → generate → execute/score**
pipeline built on **Qwen3-4B-Instruct + LoRA**.

**Strict exe acc on dev 883: 61.38%** — on par with the paper's FinQANet 61.24% on the same dev 883
split (+0.14 pp, not statistically meaningful).

---

## 1. Results (official strict exe acc, dev 883)

| Stage | Strict exe | Tolerant (×1/×100/×0.01) | cov_full | Conditional acc |
|---|---|---|---|---|
| Sentence facts (FinQA protocol, gold rows given, untrained) | 18.80% | 40.32% | 90.8% | 48.9% |
| Cell-level candidates (top-5, untrained) | 14.72% | 33.52% | 68.6% | 48.2% |
| + LoRA (4,217 samples) | 53.23% | 54.47% | 68.6% | **75.6%** |
| + fine-tuned reranker | 55.83% | 56.74% | 73.0% | 74.4% |
| + unified pool (cells + text sentences) | 55.38% | 56.29% | 75.3% | 72.6% |
| + multi-level header fix | 57.87% | 58.66% | 76.8% | 73.0% |
| + dirty-number `to_num` fix | 59.23% | 60.02% | 81.1% | 71.1% |
| **+ adapter retrained on new candidates** | **61.38%** | **62.74%** | 81.1% | 74.3% |

Metrics: strict = `round(x,5) == exe_ans`; "tolerant" = matches at any factor
`f ∈ {1, 100, 0.01}` within `1e-4` relative error (this absorbs percent-convention differences; it
is **not** an absolute ±100 tolerance). Conditional accuracy = hit rate inside `cov_full`
(questions whose required numbers are all in the candidate list): tolerant 532/716 = 74.3%, strict
515/716 = 71.9%. `cov_full` = 716/883 = 81.1% (84.7% of the 845 questions that have required
numbers).

Comparison with the paper:

| Metric | FinQANet | This project |
|---|---|---|
| End-to-end exe | 61.24% (dev 883) | **61.38%** (dev 883) |
| Gold facts given | 70.00% | — |
| Numeric recall @k=3 | **89.66%** | 79.6% |
| Numeric recall @k=8 | not reported | **90.0%** |
| Conditional acc | ≈68.3% | **74.3%** (incl. tolerant; strict 71.9%) |
| Human expert | 91.16% | — |

**Conclusion**: retrieval is 7–10 pp weaker at equal candidate budget, the generator is ~6 pp
stronger, and end-to-end they tie. FinQANet dev 883 = 61.24/58.86 (same dev set; public test
coincidentally also 61.24/58.86; the abstract's 65.05 is private test).

## 2. Architecture

```
① Parse       cells from cleaned `table`; merge the first two `table_ori` rows into multi-level
              headers; to_num handles 51.2% / $ -233 ( 233 ) / (1,234) / NBSP / 377.0(a)
       ↓
② Unitize     table cell → "the {row label} of {column header} is {value}"; text → one number
              per sentence; dev pool 25,127 units (28.5 per question on average)
       ↓
③ Recall      BM25 + BAAI/bge-m3(568M) → RRF → pool depth 24
              (measured negative at this pool size; see finding 4)
       ↓
④ Rerank      Qwen3-Reranker-0.6B (cross-encoder, score = logit(yes) − logit(no))
              fine-tuned 2 epochs on 41,840 pairs (11,739 pos / 30,101 neg) → top-8
       ↓
⑤ Candidates  A1 = 637 [table | American Express | Payments Volume = 637]
              the model may cite only A ids, never a raw number → hallucinated numbers
              are structurally impossible
       ↓
⑥ Generate    Qwen3-4B-Instruct-2507 + LoRA (r=16, α=32, 33M trainable = 0.8%)
              5,164 samples × 2 epochs, labels -100 on prompt tokens
       ↓
⑦ Execute     tolerant executor (A → value, #N, const_N, infix) → round(x,5) == exe_ans
```

Full report: [`report/finqa_report.html`](report/finqa_report.html), [`report/finqa_report.pdf`](report/finqa_report.pdf)

## 3. Layout

```
l2l3_extract_eval2.py        parser + unitizer + to_num (core, reused everywhere)
build_unified_candidates.py  unified pool → rerank → top-k candidates (inference entry point)
build_unified_pairs.py       reranker training pairs (gold-cited = positive, no manual labels)
train_reranker.py            Qwen3-Reranker full fine-tune (BCE on logit(yes)-logit(no))
build_train_data_unified.py  inference-identical SFT data (with execution check)
train_lora.py                Qwen3-4B LoRA training (answer tokens only)
qwen3_finqa_v2.py            tolerant executor (A/#N/const/%) + gold construction
qwen3_finqa_v4.py            inference + scoring (strict / tolerant ×1/×100/0.01)
cell_level_retrieval.py      cell-level retrieval evaluation (recall curves)
diag_*.py                    attribution scripts (recall vs rerank, pool size, dirty format)
samples/                     candidate and training samples (10 / 50 rows)
results/                     per-question outputs for all 8 stages (one per row of §1)
experiments/scale_control/   negative result: scale (thousands/millions) three-way comparison
report/                      report artifacts
```

## 4. Reproduce

```bash
# 1) data (not redistributed)
curl -L -o finqa_dev.json   https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json
curl -L -o finqa_train.json https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json

# 2) dependencies
pip install -r requirements.txt

# 3) reranker pairs + fine-tune (~1 h; the current parser yields 42,668 pairs; the historical
#    41,840 pairs were built with the old parser)
python build_unified_pairs.py
python train_reranker.py --pairs train_data/reranker_pairs_unified.jsonl --epochs 2 --out models/qwen3_reranker_unified

# 4) generator SFT data (~40 min) + LoRA (~2.5 h)
python build_train_data_unified.py
python train_lora.py --data train_data/train_unified.jsonl --epochs 2 --out models/lora_finqa_v2

# 5) evaluate
python build_unified_candidates.py            # writes candidates_unified8.json
python qwen3_finqa_v4.py --cand extract_eval/candidates_unified8.json \
                         --adapter models/lora_finqa_v2
```

Paths default relative to the current working directory and can be overridden via env vars:
`FINQA_DEV`, `FINQA_TRAIN`, `FINQA_EXTRACT_DIR`, `FINQA_OUT_DIR`, `FINQA_RESULTS_DIR`, `FT_MODEL`,
`GEN_BASE`, `RERANK_BASE`.

Hardware: a single 16 GB GPU (RTX 5070 Ti measured). Reranker training peak 6.8 GB, LoRA training
peak 9.5 GB.

## 5. Five engineering findings (more useful than the headline number)

1. **Parser bugs were worth 3.86 pp**: truncating `table_ori` rows to the first header row dropped
   entire columns when a multi-level header row had only 2 cells (e.g. 338,240); dirty numeric
   formats (`51.2%`, `$ -233 ( 233 )`, NBSP) were dropped wholesale. Fixing both took `cov_full`
   from 75.3% to 81.1%.
2. **Change the candidate distribution and the adapter must be retrained**: the same adapter,
   same format, only different candidate content lost 4.4 pp on 613 shared questions; retraining on
   the new candidates recovered it and netted +2.15 pp. **A new retriever requires a new
   generator.**
3. **The percent convention is a "fake gap"**: only 7.8% (train) / 10.4% (dev) of gold programs use
   `const_100` — the dataset does not rescale by default. An untrained model applies its own prior
   (×100 whenever asked for a percentage) → strict vs tolerant gap of 18.8 pp; after training it
   shrinks to 1.4 pp.
4. **RRF coarse pruning is a negative at this pool size**: with only 28.5 units per question,
   pruning to 24 saves 15% compute but misses 4.4% of gold numbers.
5. **Capacity is not the bottleneck**: 94.1% of failures contain a wrong number, only 2.5% a wrong
   operator; after moving number selection out of the model (A-id constraint), conditional accuracy
   is 74.3% (incl. tolerant; strict 71.9%), above the paper's 355M task-specific 68.3%.

## 6. Negative result: explicit scale (thousands / millions / billions) annotations give no net gain

FinQA tables often state `in thousands` / `in millions` in a column header, and some gold programs
convert with `const_1000` / `const_1000000`. We put the scale into the retrieval unit text, the
candidate ctx and the prompt, and retrained both the reranker and LoRA accordingly. The control
uses the **same current parser without any scale annotation** and retrains both models the same
way; comparison on dev 883:

| Variant | Parser | Strict exe | Tolerant (×1/×100/×0.01) | cov_full | Conditional acc |
|---|---|---|---|---|---|
| baseline (old parser) | old `table_ori` truncation | 61.38% | 62.74% | 716 | 71.9% |
| control (current parser, no scale) | current | 62.17% | 62.97% | 719 | 72.9% |
| scale (current parser + scale, variant B) | current + scale annotations | 63.08% | 63.99% | 722 | 73.0% |

- Net effects: parser retrain **+0.79 pp (+7 q, p=0.48)**; **scale only +0.91pp (+8 q, p=0.45,
  not significant)**; total +1.70 pp (+15 q, p=0.12). Resolution at n=883 is about ±2 pp.
- Scale-conversion questions (`const_1000` + `const_1000000`, 46 q): baseline 6/46 → control 13/46
  → scale 11/46; scale is 2 questions *worse* on the very questions it targets, and its +8 net
  questions all come from non-scale questions (non-scale 837 q: 536 → 546). The apparent gain on
  scale questions belongs to the current-parser retrain (restored columns + dirty numbers).
- Lesson: the scale prompt is much longer (`prompt+answer` tokens median 641 → 877, p95 1,014);
  reusing `max_len=768` truncates **88.7%** of training answers to all-`-100` labels and the first
  LoRA scored only 53.68%; raising `max_len` to 1280 yields 63.08%.

Per-question outputs, three-way breakdown and an offline verifier:
[`experiments/scale_control/`](experiments/scale_control/README.md)
(`python experiments/scale_control/verify_scale_control.py`; add `--dev finqa_dev.json` to also
recompute buckets).

## 7. Limitations (report alongside the number)

- The paper's 61.24/58.86 is on **FinQA dev 883** (same evaluation set; public test happens to be
  the same 61.24/58.86, while the abstract's 65.05 is private test); our 61.38% is on par
  (+0.14 pp), not "better than".
- Aggregation questions (`table_sum/average`, 35 q) are only 48.6%: the candidate grammar has no
  whole-row aggregation operator; adding "row-aggregate candidates" is estimated at +0.5–0.8 pp.
- One dataset only, no cross-domain check (TAT-QA / AIT-QA / proprietary statements). "One number
  per sentence" is FinQA-specific; general documents need bound fact tuples + ±1 sentence context.
- Eight gold numbers truly do not exist in the table or text; any system gets them wrong.
- Two known gaps in the current parser: (1) it unconditionally merges the first two `table_ori`
  rows, so on ~806/883 single-header tables the first data value is appended to the column header
  (e.g. Visa `Payments Volume (billions) $2,457`); this hurts text quality but not cell coverage.
  (2) it iterates only `table` rows; 164/883 dev questions have fewer rows in `table` than in
  `table_ori`, losing 212 old-available cells (1,319 in train; net +2,483 after +2,065 from column
  restoration and +630 from `to_num`). See the Parser delta section of
  `experiments/scale_control/README.md`.

## 8. License

Code: MIT. The FinQA dataset belongs to its original authors (Chen et al., EMNLP 2021,
arXiv:2109.00122) and is not redistributed here.
