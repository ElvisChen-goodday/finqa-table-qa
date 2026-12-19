# Scale (thousands / millions / billions) annotation — negative result

**Question.** FinQA tables often report amounts in thousands or millions (e.g. a column header
`in millions`), and the gold program sometimes converts units with `const_1000` / `const_1000000`.
Does explicitly modelling that scale in the pipeline — retrieval text, generator context and
prompt — improve end-to-end accuracy?

**Answer (dev 883).** No meaningful net gain. Against an otherwise identical control that uses the
same current parser and retrains both models **without** any scale annotation, scale adds
**+0.91 pp (8 questions, McNemar p = 0.445)**. The questions whose gold program actually converts
scale do **not** improve (`const_1000`/`const_1000000`: 13/46 control vs 11/46 scale). The visible
gain on those questions (6/46 baseline → 13/46 control) comes from the parser fix, not from scale.

## Three-way design (same train/dev split, same seed, same scoring)

All three rows use the official FinQA **train 6,251 / dev 883** split; ids, dev order and scoring
(`round(x,5) == exe_ans`, tolerant = `×1 / ×100 / ×0.01` within `1e-4` relative) are identical.
Only the pipeline variant differs.

| variant | parser | reranker pairs | SFT samples | prompt | strict | tolerant | cov_full | cond (strict) |
|---|---|---|---|---|---|---|---|---|
| **baseline** (`results/qwen3_4b_lora_v2.json`) | old (`table_ori` truncated; 70,888 train cells) | 41,840 | 5,164 | baseline | 61.38% (542) | 62.74% (554) | 716 (81.1%) | 71.9% |
| **control** (current parser, no scale) | current (`table` cells, multi-level header merge, hardened `to_num`; 86,019 cells) | 42,668 | 5,172 | baseline | 62.17% (549) | 62.97% (556) | 719 (81.4%) | 72.9% |
| **scale** (B bundle) | current + scale annotations | 42,614 | 5,147 | scale rule + Example 3 | **63.08% (557)** | **63.99% (565)** | 722 (81.8%) | 73.0% |

Checkpoint gap decomposition:

| comparison | strict delta | question flips | McNemar exact p |
|---|---|---|---|
| parser retrain only: baseline → control | +0.79 pp (+7 q) | 40 gain / 33 loss | 0.483 |
| **scale only: control → scale** | **+0.91 pp (+8 q)** | 46 gain / 38 loss | 0.445 |
| total: baseline → scale | +1.70 pp (+15 q) | 49 gain / 34 loss | 0.124 |

## Scale-related subsets (strict)

| subset | baseline | control | scale |
|---|---|---|---|
| `const_1000` in gold program (34 q) | 5/34 (14.7%) | **10/34 (29.4%)** | 8/34 (23.5%) |
| `const_1000000` in gold program (12 q) | 1/12 (8.3%) | **3/12 (25.0%)** | 3/12 (25.0%) |
| `const_100` percentage questions (92 q) | 37/92 (40.2%) | 39/92 (42.4%) | 39/92 (42.4%) |
| tables with a detected scale word (634 q) | 387/634 (61.0%) | 395/634 (62.3%) | 393/634 (62.0%) |
| no scale conversion in gold (837 q) | 536/837 (64.0%) | 536/837 (64.0%) | **546/837 (65.2%)** |

So scale's +8 net questions all come from non-scale questions; on the 46 unit-conversion questions
it is 2 questions *worse* than control. Individual gains/losses are ordinary ratio/order/percent
mistakes (e.g. `SNPS/2006/page_69.pdf-2`: `const_1000` changed to `const_100`), i.e. noise at the
883-question resolution (±~2 pp).

## What "scale" changed (B bundle)

1. **Retrieval text.** A table-cell unit `the {row label} of {column header} is {value}` gets
   ` (amounts in thousands|millions|billions)` appended when the column header itself does not
   contain the scale word. Scale is detected from the first two rows of `table_ori`/`table`, else
   the last 250 chars of `pre_text` / first 250 chars of `post_text`. Applied to 57,137/86,019
   train cells and 8,182/12,270 dev cells; 648/883 dev tables have a detectable scale.
2. **Generator context.** The same suffix is appended to each table candidate `ctx`.
3. **Prompt.** Adds a conversion rule (`divide(x, const_1000)` / `divide(x, const_1000000)` /
   `multiply(x, const_1000000)`) and a third few-shot example (`divide(A1, const_1000)`).
4. **Both models retrained** on the modified pipeline: reranker (Qwen3-Reranker-0.6B full FT,
   2 epochs, batch 16, lr 2e-5, max_len 512, 5,328 steps, 1,475 s, peak 6.8 GB) and LoRA
   (Qwen3-4B-Instruct-2507, r=16 α=32, lr 1e-4, 2 epochs, effective batch 8, **max_len 1280**,
   1,288 steps, 4,154 s, loss 0.1874, peak 17.6 GB).

Control retrains the same two models with the same hyper-parameters and the baseline prompt
(reranker 5,334 steps, 1,473 s; LoRA 1,294 steps, 3,061 s, loss 0.1865, max_len 768). Fine-tuning
ran on a remote 40 GB GPU; data building and all dev evaluation ran locally.

## Pitfall: prompt growth vs `max_len`

The scale prompt is much longer: `prompt + answer` token length median 641 → **877**, p95 1,014.
Reusing the baseline `max_len=768` truncated **88.7%** of training answers to `-100` labels
(4,563/5,147 samples had `prompt ≥ 768`); that adapter scored only **53.68%** and was discarded
(archived locally, not included here). Measured truncation by limit: 768 → 88.7% no-answer,
1024 → 3.0%, 1152 → 0.3%, 1280 → 0.02%. Retraining with `max_len=1280` gives the 63.08% reported
above. Control keeps `max_len=768` because its prompt length matches the baseline (median 643,
5.8% samples with `prompt ≥ 768`).

## Parser delta: baseline (old parser) vs control (current parser), no scale

Run side by side on the official splits (old `l2l3_extract_eval.py` vs current
`l2l3_extract_eval2.py`; cells kept only when `to_num` returns a number):

| item | dev 883 | train 6,251 |
|---|---|---|
| numeric cells, old → current | 9,787 → **12,270** (+2,483, +25.4%) | 70,888 → **86,019** (+15,131, +21.3%) |
| questions with more cells | 316 / 883 | 2,002 / 6,251 |
| new cells from restoring columns truncated by a short header row | +2,065 | +11,631 |
| new cells rescued by hardened `to_num` | +630 | +4,819 |
| old cells lost because `table` has fewer rows than `table_ori` | −212 (164 questions) | −1,319 |
| cells present in both but raw/val normalized (`table` vs `table_ori`) | 6,626 | 49,691 |
| questions whose header string changed | 875 / 883 | 6,111 / 6,251 |

What changed: old parser took both cells and headers from `table_ori`, iterating
`range(1, min(len(row), len(header_row)))` (a 2-column multi-level header row silently drops every
later column) and used a simple `to_num`; current parser takes values from the cleaned `table`
field, sets `ncol = max(len(r) for r in table + table_ori)`, merges the first two `table_ori`
rows per column into the header, and uses a tiered `to_num` (HTML tags, non-breaking spaces,
`(1,234)`, `$ -233 ( 233 )`, `1,425-1,500`, `377.0(a)`, dates → None).

Known gaps in the current parser (not fixed here; fixing requires retraining + re-evaluation):
- **Unconditional two-row header merge.** About 806/883 dev tables have only a single real header
  row, so the first data value is appended to the column header (e.g. `V/2008/page_17.pdf-1`
  header becomes `Payments Volume (billions) $2,457`). This affects text quality, not cell values.
- **Only `table` rows are iterated.** When `table` has fewer rows than `table_ori` (164/883 dev
  questions), trailing rows' cells disappear: 212 dev / 1,319 train old cells are lost. Iterating
  the union of rows (falling back to `table_ori` rows) would recover them.

## Files

| file | content |
|---|---|
| `results/scale_full_v2.json` | per-question predictions/replies/values for the scale variant (883) |
| `results/control_full_v2.json` | per-question predictions for the current-parser no-scale control (883) |
| `results/summary.json` | all numbers, configs, token-length stats, flips, buckets |
| `results/../verify_scale_control.py` | stdlib verification (checks every headline number; optional `--dev finqa_dev.json` for buckets) |
| `../../../results/qwen3_4b_lora_v2.json` | baseline per-question output already in this repo |

Pre-computed summaries:

```bash
python experiments/scale_control/verify_scale_control.py
# with FinQA dev.json to also check bucket counts:
python experiments/scale_control/verify_scale_control.py --dev finqa_dev.json
```

## Scope and caveats

- Only FinQA dev 883 is evaluated; ±2 pp resolution; neither the parser effect (p=0.48) nor the
  scale effect (p=0.45) is statistically significant on its own.
- "Scale" here is the full bundle (retrieval text + ctx + prompt + retrained reranker/LoRA); it is
  not an ablation of retrieval-only scaling. Earlier local double-check showed retrieval-text
  scaling without retraining is also neutral (cov 716→714 at k=8).
- A scorer-side relaxation that rescales predictions by the detected table scale could rescue
  ~14/883 errors, but that changes the grading tolerance rather than the model, so it is not a
  pipeline improvement and is not included in the headline metric.
- Reproduce scripts are the repo scripts with the modifications listed above; the current
  parsing/scale logic lives in the author's local workspace (`scale_exp/`, `ctrl_exp/`) and is
  summarized here so the result can be audited from the per-question outputs alone.
