#!/usr/bin/env python3
"""cell 级检索评测：把检索单元从"行"改成"cell"（the {行标签} of {列头} is {值}）。

对比：
  行级（top-3 行 → 规则挑列）   全中率 68.6%
  行级（top-3 行，行内全算）    全中率 85.1%
  本脚本：cell 级直接检索        → 目标 85%

流程：BM25 + BGE-M3 dense → RRF → bge-reranker-v2-m3 重排 → 取 top-k cell。
指标：数字级覆盖、全中率、部分命中、全未命中（k=1/3/5/10）。
"""
import os
import json, time
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
OUT = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
OUT.mkdir(exist_ok=True)
CE_DEPTH = 10
BATCH = 32


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    meta, bank = [], []          # bank: (qi, row, col, text, val)
    for qi, rec in enumerate(recs):
        hdr, rows = X.build_rows(rec)
        need = X.program_numbers(rec["qa"]["program"])
        meta.append({"q": rec["qa"]["question"], "need": need, "hdr": hdr, "rows": rows})
        for r in rows:
            label = r["label"].lower()
            for c in r["cells"]:
                text = f"the {label} of {str(c['header']).lower()} is {c['raw']}"
                bank.append((qi, r["idx"], c["col"], text, abs(c["val"])))
    gi = np.array([b[0] for b in bank])
    print(f"题 {len(meta)}｜cell 总数 {len(bank)}（{len(bank)/len(meta):.1f}/表）", flush=True)

    from sentence_transformers import SentenceTransformer
    import torch, gc
    ep, qp = OUT / "cell_emb.npy", OUT / "cell_qemb.npy"
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    if ep.exists() and qp.exists() and np.load(ep).shape[0] == len(bank):
        E, Q = np.load(ep), np.load(qp)
        print("复用 cell 向量缓存", E.shape, flush=True)
    else:
        t0 = time.time()
        print("编码 cell 句子…", flush=True)
        E = enc.encode([b[3] for b in bank], batch_size=BATCH,
                       normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode([m["q"] for m in meta], batch_size=BATCH,
                       normalize_embeddings=True, show_progress_bar=False)
        np.save(ep, E); np.save(qp, Q)
        print(f"  编码完成 {time.time()-t0:.0f}s", flush=True)
    del enc; gc.collect(); torch.cuda.empty_cache()

    sims = (Q @ E.T).astype(np.float32)
    n_q, n_c = len(meta), len(bank)
    dense = np.full((n_q, n_c), -9e9, dtype=np.float32)
    for i in range(n_q):
        mk = gi == i
        dense[i, mk] = sims[i, mk]

    from rank_bm25 import BM25Okapi
    lex = np.full((n_q, n_c), -9e9, dtype=np.float32)
    for i in range(n_q):
        idx = np.where(gi == i)[0]
        bm = BM25Okapi([X.tokens(bank[k][3]) for k in idx])
        lex[i, idx] = bm.get_scores(X.tokens(meta[i]["q"]))

    rrf = X.rrf(dense, lex)
    for i in range(n_q):
        rrf[i, gi != i] = -9e9

    ce_path = OUT / "cell_ce.npy"
    if ce_path.exists() and np.load(ce_path).shape == rrf.shape:
        ce = np.load(ce_path)
        print("复用 CE 分数缓存", flush=True)
    else:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512)
        ce = np.full_like(rrf, -9e9)
        pairs, keys = [], []
        for i in range(n_q):
            for k in np.argsort(-rrf[i])[:CE_DEPTH]:
                if rrf[i][k] > -1e8:
                    pairs.append((meta[i]["q"], bank[k][3])); keys.append((i, k))
        print(f"CE 打分 {len(pairs)} 对…", flush=True)
        t0 = time.time()
        sc = model.predict(pairs, batch_size=BATCH, show_progress_bar=False)
        for (i, k), s in zip(keys, sc):
            ce[i, k] = float(s)
        np.save(ce_path, ce)
        del model; gc.collect(); torch.cuda.empty_cache()
        print(f"  重排完成 {time.time()-t0:.0f}s", flush=True)

    def report(name, M):
        import collections
        cov = collections.Counter(); full = collections.Counter()
        part = collections.Counter(); zero = collections.Counter(); n = 0
        for i, m in enumerate(meta):
            tvals = {round(b[4], 4) for b in bank if b[0] == i}
            need = [v for v in m["need"] if any(X.close(v, x) for x in tvals)]
            if not need:
                continue
            n += 1
            order = [k for k in np.argsort(-M[i]) if M[i][k] > -1e8]
            for K in (1, 3, 5, 10):
                vals = [bank[k][4] for k in order[:K]]
                hit = sum(1 for v in need if any(X.close(v, x) for x in vals))
                cov[K] += hit / len(need)
                if hit == len(need):
                    full[K] += 1
                elif hit:
                    part[K] += 1
                else:
                    zero[K] += 1
        print(f"\n== {name}（n={n}）==")
        print(f"{'k':>3} {'数字级覆盖':>10} {'全中率':>8} {'部分命中':>9} {'全未命中':>9}")
        for K in (1, 3, 5, 10):
            print(f"{K:>3} {100*cov[K]/n:>9.1f}% {100*full[K]/n:>7.1f}% "
                  f"{100*part[K]/n:>8.1f}% {100*zero[K]/n:>8.1f}%")

    report("cell 级：BM25", lex)
    report("cell 级：BGE-M3 dense", dense)
    report("cell 级：RRF", rrf)
    report("cell 级：RRF + bge-reranker", ce)


if __name__ == "__main__":
    main()
