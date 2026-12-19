#!/usr/bin/env python3
"""cell 级检索：把重排器换成 Qwen3-Reranker-0.6B，其余完全不变。

同一批 cell、同一 RRF 候选（depth 10）、同一指标；与已缓存的 bge-reranker-v2-m3
分数（extract_eval/cell_ce.npy）并列对比。
"""
import os, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
OUT = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
QWEN = os.environ.get("RERANK_BASE", "models/Qwen3-Reranker-0.6B")
CE_DEPTH = 10
BATCH = 8
INSTRUCT = "Given a financial question, retrieve the table cell that answers it"


def build():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    meta, bank = [], []
    for qi, rec in enumerate(recs):
        hdr, rows = X.build_rows(rec)
        meta.append({"q": rec["qa"]["question"], "need": X.program_numbers(rec["qa"]["program"])})
        for r in rows:
            label = r["label"].lower()
            for c in r["cells"]:
                bank.append((qi, f"the {label} of {str(c['header']).lower()} is {c['raw']}",
                             abs(c["val"])))
    return meta, bank


def report(name, M, meta, bank, gi):
    import collections
    cov, full, part, zero = (collections.Counter() for _ in range(4))
    n = 0
    for i, m in enumerate(meta):
        tvals = {round(b[2], 4) for b in bank if b[0] == i}
        need = [v for v in m["need"] if any(X.close(v, x) for x in tvals)]
        if not need:
            continue
        n += 1
        order = [k for k in np.argsort(-M[i]) if M[i][k] > -1e8]
        for K in (1, 3, 5, 10):
            vals = [bank[k][2] for k in order[:K]]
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
    return {K: (100 * cov[K] / n, 100 * full[K] / n) for K in (1, 3, 5, 10)}


def main():
    meta, bank = build()
    gi = np.array([b[0] for b in bank])
    print(f"题 {len(meta)}｜cell {len(bank)}", flush=True)

    E = np.load(OUT / "cell_emb.npy"); Q = np.load(OUT / "cell_qemb.npy")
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
        bm = BM25Okapi([X.tokens(bank[k][1]) for k in idx])
        lex[i, idx] = bm.get_scores(X.tokens(meta[i]["q"]))
    rrf = X.rrf(dense, lex)
    for i in range(n_q):
        rrf[i, gi != i] = -9e9

    qpath = OUT / "cell_ce_qwen3.npy"
    if qpath.exists() and np.load(qpath).shape == rrf.shape:
        qwen = np.load(qpath)
        print("复用 Qwen3 重排缓存", flush=True)
    else:
        import torch
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(QWEN, device="cuda", max_length=1024)
        qwen = np.full_like(rrf, -9e9)
        pairs, keys = [], []
        for i in range(n_q):
            for k in np.argsort(-rrf[i])[:CE_DEPTH]:
                if rrf[i][k] > -1e8:
                    pairs.append((meta[i]["q"], bank[k][1])); keys.append((i, k))
        print(f"Qwen3-Reranker 打分 {len(pairs)} 对…", flush=True)
        t0 = time.time()
        vals = ce.predict(pairs, prompt=INSTRUCT, batch_size=BATCH, show_progress_bar=False)
        for (i, k), s in zip(keys, np.asarray(vals, dtype=float).ravel()):
            qwen[i, k] = float(s)
        np.save(qpath, qwen)
        el = time.time() - t0
        print(f"  完成 {el:.0f}s（{len(pairs)/el:.1f} 对/秒）", flush=True)
        del ce
        torch.cuda.empty_cache()

    bge = np.load(OUT / "cell_ce.npy")
    r_bge = report("bge-reranker-v2-m3", bge, meta, bank, gi)
    r_qwen = report("Qwen3-Reranker-0.6B", qwen, meta, bank, gi)

    print("\n=== 汇总（数字级覆盖 / 全中率）===")
    print(f"{'k':>3} {'bge':>16} {'qwen3':>16} {'差值':>14}")
    for K in (1, 3, 5, 10):
        b, q = r_bge[K], r_qwen[K]
        print(f"{K:>3} {b[0]:6.1f}% /{b[1]:5.1f}% {q[0]:6.1f}% /{q[1]:5.1f}% "
              f"{q[1]-b[1]:+8.1f}pp(全中)")

    # 逐题胜负
    wins = {"qwen": 0, "bge": 0, "tie": 0}
    for i, m in enumerate(meta):
        tvals = {round(b[2], 4) for b in bank if b[0] == i}
        need = [v for v in m["need"] if any(X.close(v, x) for x in tvals)]
        if not need:
            continue
        def score(M):
            vals = [bank[k][2] for k in [j for j in np.argsort(-M[i]) if M[i][j] > -1e8][:5]]
            return sum(1 for v in need if any(X.close(v, x) for x in vals))
        a, b = score(bge), score(qwen)
        wins["qwen" if a > b else ("bge" if a < b else "tie")] += 1
    print(f"逐题（top-5 命中数）：qwen 更好 {wins['qwen']}｜bge 更好 {wins['bge']}｜持平 {wins['tie']}")


if __name__ == "__main__":
    main()
