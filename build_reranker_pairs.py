#!/usr/bin/env python3
"""构造 Qwen3-Reranker 的微调数据对（无需人工标注）。

每条样本：
  query    = 问题原文
  document = cell 句子 "the {行标签} of {列头} is {原值}"（与建索引时完全一致）
  label    = 1 当该 cell 的值出现在 gold 程序的数字里（精确匹配 1e-9）

候选池 = RRF(BM25 + BGE-M3 dense) 的 top-12（向量已缓存），
负样本 = 池内其余（最难的）+ 同表随机 2 个（防退化成数字匹配器）。

输出：train_data/reranker_pairs.jsonl
"""
import os
import json, time, random
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_TRAIN", "finqa_train.json"))
CACHE = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
OUT = Path(os.environ.get("FINQA_OUT_DIR", "train_data")) / "reranker_pairs.jsonl"
POOL, NEG_HARD, NEG_RAND, MAX_POS = 12, 4, 2, 4
random.seed(0)


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    texts, offsets, vals = [], [], []
    for rec in recs:
        hdr, rows = X.build_rows(rec)
        start = len(texts)
        for r in rows:
            label = r["label"].lower()
            for c in r["cells"]:
                texts.append(f"the {label} of {str(c['header']).lower()} is {c['raw']}")
                vals.append(abs(c["val"]))
        offsets.append((start, len(texts)))
    print(f"题 {len(recs)}｜cell {len(texts)}", flush=True)

    E = np.load(CACHE / "train_cell_emb.npy")
    Q = np.load(CACHE / "train_cell_qemb.npy")
    assert E.shape[0] == len(texts), (E.shape, len(texts))

    toks = [X.tokens(t) for t in texts]
    from rank_bm25 import BM25Okapi
    qs = [r["qa"]["question"] for r in recs]
    gold = [X.program_numbers(r["qa"]["program"]) for r in recs]

    pairs, n_pos, n_neg = [], 0, 0
    t0 = time.time()
    for i, (a, b) in enumerate(offsets):
        if b - a == 0:
            continue
        sl = slice(a, b)
        dv = E[sl] @ Q[i]
        bm = BM25Okapi(toks[sl]).get_scores(X.tokens(qs[i]))
        r_d = np.argsort(np.argsort(-dv))
        r_l = np.argsort(np.argsort(-bm))
        order = np.argsort(r_d + r_l)
        pool = order[:POOL]
        need = gold[i]
        pos_idx = [j for j in range(b - a) if any(abs(vals[a + j] - v) <= 1e-9 * max(1.0, v) for v in need)]
        pos_in = [j for j in pos_idx if j in set(pool.tolist())][:MAX_POS]
        neg_hard = [j for j in pool if j not in set(pos_idx)][:NEG_HARD]
        outside = [j for j in range(b - a) if j not in set(pool.tolist())]
        neg_rand = random.sample(outside, min(NEG_RAND, len(outside))) if outside else []
        for j in pos_in:
            pairs.append({"q": qs[i], "doc": texts[a + j], "label": 1}); n_pos += 1
        for j in neg_hard + neg_rand:
            pairs.append({"q": qs[i], "doc": texts[a + j], "label": 0}); n_neg += 1
    print(f"对 {len(pairs)}：正 {n_pos}｜负 {n_neg}｜耗时 {time.time()-t0:.0f}s", flush=True)
    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8")
    print("wrote", OUT)
    # 抽样检查
    pos = [p for p in pairs if p["label"] == 1][:3]
    neg = [p for p in pairs if p["label"] == 0][:3]
    print("\n正例抽样:")
    for p in pos: print("  ", p["q"][:60], "||", p["doc"][:70])
    print("负例抽样:")
    for p in neg: print("  ", p["q"][:60], "||", p["doc"][:70])


if __name__ == "__main__":
    main()
