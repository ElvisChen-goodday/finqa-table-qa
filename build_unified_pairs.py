#!/usr/bin/env python3
"""构造【统一池】reranker 训练对：表格 cell + 正文「一句一数字」，同一个池、同一个打分器。

与旧版（只含 cell）的区别：
- 池子 = cell 单元 + 正文句单元，RRF(BM25+dense) 统一排序后取 top-12
- 正样本因此包含"只在正文里出现的数字"（旧版这类题目没有正例）
输出：train_data/reranker_pairs_unified.jsonl
"""
import os
import json, re, time, random
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_TRAIN", "finqa_train.json"))
CACHE = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
OUT = Path(os.environ.get("FINQA_OUT_DIR", "train_data")) / "reranker_pairs_unified.jsonl"
POOL, NEG_HARD, NEG_RAND, MAX_POS = 12, 4, 1, 3
random.seed(0)


def split_sents(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if s.strip()]


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    docs, vals, kinds, offsets = [], [], [], []
    for rec in recs:
        start = len(docs)
        hdr, rows = X.build_rows(rec)
        for r in rows:
            label = r["label"].lower()
            for c in r["cells"]:
                docs.append(f"the {label} of {str(c['header']).lower()} is {c['raw']}")
                vals.append(abs(c["val"])); kinds.append("table")
        for t in (rec["pre_text"] + rec["post_text"]):
            for sent in split_sents(t):
                for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", sent):
                    v = X.to_num(m.group(0))
                    if v is None or abs(v) == 0:
                        continue
                    a = abs(v)
                    if 1900 <= a <= 2100 and float(a).is_integer():
                        continue
                    if a < 32 and float(a).is_integer():
                        continue
                    docs.append(sent[:200]); vals.append(a); kinds.append("text")
        offsets.append((start, len(docs)))
    print(f"题 {len(recs)}｜单元 {len(docs)}（表 {kinds.count('table')} / 文 {kinds.count('text')}）", flush=True)

    # 编码：cell 复用已有缓存，正文句新编码
    from sentence_transformers import SentenceTransformer
    import torch
    mask = np.array([k == "text" for k in kinds])
    text_docs = [d for d, k in zip(docs, kinds) if k == "text"]
    ep, qp = CACHE / "train_unified_text_emb.npy", CACHE / "train_unified_text_qemb.npy"
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    if ep.exists() and np.load(ep).shape[0] == len(text_docs):
        Et, Q = np.load(ep), np.load(qp)
        print("复用正文句向量", flush=True)
    else:
        t0 = time.time()
        print(f"编码正文句 {len(text_docs)} 条…", flush=True)
        Et = enc.encode(text_docs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode([r["qa"]["question"] for r in recs], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=False)
        np.save(ep, Et); np.save(qp, Q)
        print(f"  编码完成 {time.time()-t0:.0f}s", flush=True)
    del enc; torch.cuda.empty_cache()
    Ec = np.load(CACHE / "train_cell_emb_v2.npy")
    E = np.zeros((len(docs), 1024), dtype=np.float32)
    E[mask] = Et; E[~mask] = Ec
    print("向量就绪", E.shape, flush=True)

    toks = [X.tokens(d) for d in docs]
    from rank_bm25 import BM25Okapi
    pairs, n_pos, n_neg = [], 0, 0
    for i, (a, b) in enumerate(offsets):
        if b - a == 0:
            continue
        dv = E[a:b] @ Q[i]
        bm = BM25Okapi(toks[a:b]).get_scores(X.tokens(recs[i]["qa"]["question"]))
        r = np.argsort(np.argsort(-dv)) + np.argsort(np.argsort(-bm))
        pool = [a + j for j in np.argsort(r)[:POOL]]
        need = X.program_numbers(recs[i]["qa"]["program"])
        pos = [k for k in range(a, b) if any(abs(vals[k] - v) <= 1e-9 * max(1.0, v) for v in need)]
        pos_in = [k for k in pool if k in set(pos)][:MAX_POS]
        neg_h = [k for k in pool if k not in set(pos)][:NEG_HARD]
        outside = [k for k in range(a, b) if k not in set(pool)]
        neg_r = random.sample(outside, min(NEG_RAND, len(outside))) if outside else []
        for k in pos_in:
            pairs.append({"q": recs[i]["qa"]["question"], "doc": docs[k], "label": 1}); n_pos += 1
        for k in neg_h + neg_r:
            pairs.append({"q": recs[i]["qa"]["question"], "doc": docs[k], "label": 0}); n_neg += 1
    print(f"对 {len(pairs)}：正 {n_pos}｜负 {n_neg}", flush=True)
    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
