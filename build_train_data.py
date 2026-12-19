#!/usr/bin/env python3
"""Step 1：把 FinQA 原始数据翻译成"我们推理时的输入格式"，产出 SFT 训练数据。

每个样本：
  prompt = FEWSHOT + PROMPT(候选列表, 问题)      ← 与推理完全相同的模板
  answer = gold 程序，但数字全部换成 A 编号      ← 从结构上禁止编数字

过滤规则（不满足就丢样本）：
  ① 程序里每个数字都能在候选里找到对应值
  ② 把 A 编号换回数值后，执行器算出的结果 == exe_ans（严格 round5）
  ③ exe_ans 是数值（yes/no 的 124 条丢弃）

用法：python build_train_data.py --split both
"""
import os
import argparse, json, re, time
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X
import qwen3_finqa_v2 as V2
import qwen3_finqa_v4 as V4

OUT = Path(os.environ.get("FINQA_OUT_DIR", "train_data")); OUT.mkdir(exist_ok=True)
CACHE = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
INSTRUCT = "Given a financial question, retrieve the table cell that answers it"
N_CELL, N_PARA, CE_CELL, CE_PARA, MAX_CAND = 5, 3, 10, 5, 12
BATCH = 8
NUM = re.compile(r"(?<![\w#.])(-?\d+(?:\.\d+)?)(?![\d.]|\s*%)")


def texts_and_cells(rec):
    hdr, rows = X.build_rows(rec)
    cells = []
    for r in rows:
        for c in r["cells"]:
            cells.append((f"the {r['label'].lower()} of {str(c['header']).lower()} is {c['raw']}",
                          f"{r['label']} | {c['header']} = {c['raw']}", abs(c["val"])))
    paras = [t for t in (rec["pre_text"] + rec["post_text"])]
    return cells, paras


def nums_in_text(t):
    out = []
    for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", str(t)):
        v = X.to_num(m.group(0))
        if v is not None and abs(v) > 0:
            out.append(abs(v))
    return out


def topk_dense(qvec, E, k):
    if len(E) == 0:
        return []
    s = E @ qvec
    k = min(k, len(s))
    return list(np.argpartition(-s, k - 1)[:k][np.argsort(-s[np.argpartition(-s, k - 1)[:k]])])


def build_split(path, tag):
    recs = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"\n[{tag}] {len(recs)} 条", flush=True)

    # 1) 展开 cell / 段落
    packs = [texts_and_cells(r) for r in recs]
    cell_texts = [c[0] for p in packs for c in p[0]]
    para_texts = [t for p in packs for t in p[1]]
    print(f"  cell {len(cell_texts)}｜段落 {len(para_texts)}", flush=True)

    # 2) 编码（缓存）
    from sentence_transformers import SentenceTransformer
    import torch, gc
    ec, eq = CACHE / f"{tag}_cell_emb.npy", CACHE / f"{tag}_cell_qemb.npy"
    ep, epq = CACHE / f"{tag}_para_emb.npy", CACHE / f"{tag}_para_qemb.npy"
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    qs = [r["qa"]["question"] for r in recs]
    if ec.exists() and np.load(ec).shape[0] == len(cell_texts):
        Ec, Q = np.load(ec), np.load(eq)
        print("  复用 cell 向量", flush=True)
    else:
        t0 = time.time()
        Ec = enc.encode(cell_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode(qs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(ec, Ec); np.save(eq, Q); print(f"  cell 编码 {time.time()-t0:.0f}s", flush=True)
    if ep.exists() and np.load(ep).shape[0] == len(para_texts):
        Ep = np.load(ep)
        print("  复用 para 向量", flush=True)
    else:
        t0 = time.time()
        Ep = enc.encode(para_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(ep, Ep); print(f"  para 编码 {time.time()-t0:.0f}s", flush=True)
    del enc; gc.collect(); torch.cuda.empty_cache()

    # 3) 每题：dense 粗排 + BM25 → RRF → 重排
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(os.environ.get("RERANK_BASE", "models/Qwen3-Reranker-0.6B"), device="cuda", max_length=1024)

    co = np.cumsum([0] + [len(p[0]) for p in packs])
    po = np.cumsum([0] + [len(p[1]) for p in packs])
    pools = []          # (cells_local_idx[:k], paras_local_idx[:k])
    pairs, keys = [], []
    for i in range(len(recs)):
        cl = list(range(co[i], co[i + 1])); pl = list(range(po[i], po[i + 1]))
        if cl:
            dv = Ec[cl] @ Q[i]
            bm = BM25Okapi([X.tokens(cell_texts[k]) for k in cl]).get_scores(X.tokens(qs[i]))
            r_d = {j: r for r, j in enumerate(np.argsort(-dv))}
            r_l = {j: r for r, j in enumerate(np.argsort(-bm))}
            pool = sorted(cl, key=lambda k: r_d.get(k - co[i], 999) + r_l.get(k - co[i], 999))[:CE_CELL]
            for k in pool:
                pairs.append((qs[i], cell_texts[k])); keys.append(("c", i, k))
            pools.append(pool)
        else:
            pools.append([])
        if pl:
            dv = Ep[pl] @ Q[i]
            bm = BM25Okapi([X.tokens(para_texts[k]) for k in pl]).get_scores(X.tokens(qs[i]))
            r_d = {j: r for r, j in enumerate(np.argsort(-dv))}
            r_l = {j: r for r, j in enumerate(np.argsort(-bm))}
            pool = sorted(pl, key=lambda k: r_d.get(k - po[i], 999) + r_l.get(k - po[i], 999))[:CE_PARA]
            for k in pool:
                pairs.append((qs[i], para_texts[k])); keys.append(("p", i, k))
        else:
            pools.append([])

    print(f"  重排 {len(pairs)} 对…", flush=True)
    t0 = time.time()
    scores = ce.predict(pairs, batch_size=BATCH, show_progress_bar=False)
    print(f"  重排完成 {time.time()-t0:.0f}s", flush=True)
    del ce; gc.collect(); torch.cuda.empty_cache()

    best = {}
    for (kind, i, k), s in zip(keys, np.asarray(scores, dtype=float).ravel()):
        best.setdefault(i, {"c": [], "p": []})[kind].append((float(s), k))

    # 4) 组装候选 + 把 gold 程序里的数字换成 A 编号
    samples, drop = [], {"no_cand": 0, "exec_mismatch": 0, "non_numeric_ans": 0, "aggregate": 0}
    for i, rec in enumerate(recs):
        gold = V2.gold_value(rec)
        if re.search(r"table_(sum|average|max|min)", str(rec["qa"]["program"])):
            drop["aggregate"] += 1; continue
        if gold is None:
            drop["non_numeric_ans"] += 1; continue
        cs = sorted(best.get(i, {}).get("c", []), reverse=True)[:N_CELL]
        ps = sorted(best.get(i, {}).get("p", []), reverse=True)[:N_PARA]
        cands, seen = [], set()
        for _, k in cs:
            text, ctx, val = packs[i][0][k - co[i]]
            if round(val, 4) in seen:
                continue
            seen.add(round(val, 4))
            cands.append({"val": float(val), "ctx": ctx, "kind": "table", "addr": ""})
        tvals = {round(abs(c[2]), 4) for c in packs[i][0]}
        for _, k in ps:
            for v in nums_in_text(para_texts[k]):
                if round(v, 4) in seen or round(v, 4) in tvals:
                    continue
                if 1900 <= v <= 2100 and float(v).is_integer():
                    continue
                if v < 32 and float(v).is_integer():
                    continue
                seen.add(round(v, 4))
                cands.append({"val": float(v), "ctx": para_texts[k][:150], "kind": "text", "addr": "text"})
                if len(cands) >= MAX_CAND:
                    break
        if not cands:
            drop["no_cand"] += 1; continue
        cands = cands[:MAX_CAND]
        for n, c in enumerate(cands):
            c["aid"] = f"A{n+1}"

        # 数字 → A 编号（const_N 里的数字不参与，因为前面是字母/下划线）
        prog = str(rec["qa"]["program"])
        missing = []

        def to_aid(mm):
            tok = mm.group(0)
            v = abs(float(tok))
            hit = next((c["aid"] for c in cands
                        if abs(v - c["val"]) <= 1e-9 * max(1.0, v)), None)
            if hit is None:
                missing.append(tok)
                return tok
            mapping[tok] = hit
            return f"-{hit}" if tok.startswith("-") else hit

        mapping = {}
        ans = NUM.sub(to_aid, prog)
        if missing:
            drop["no_cand"] += 1
            continue

        # 执行校验：A→数值
        chk, _ = V4.substitute(ans, cands)
        val = V2.evaluate(chk)
        if val is None or round(val, 5) != round(gold, 5):
            drop["exec_mismatch"] += 1
            if drop["exec_mismatch"] <= 6:
                print(f"    [MISMATCH] prog={prog}  ans={ans}  val={val}  gold={gold}"
                      f"  cands={[(c['aid'], c['val']) for c in cands]}", flush=True)
            continue

        prompt = V4.FEWSHOT + V4.PROMPT.format(cands=V4.render_cands(cands), q=rec["qa"]["question"])
        samples.append({"id": rec["id"], "prompt": prompt, "answer": ans.strip(),
                        "ncand": len(cands), "need": len(mapping)})

    p = OUT / f"{tag}.jsonl"
    p.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8")
    n = len(recs)
    print(f"  保留 {len(samples)}/{n} = {100*len(samples)/n:.1f}%")
    print(f"  丢弃原因: 找不到候选 {drop['no_cand']}｜执行不一致 {drop['exec_mismatch']}｜"
          f"聚合类(table_*) {drop['aggregate']}｜答案非数值 {drop['non_numeric_ans']}")
    print(f"  → {p}")
    return len(samples), n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["train", "dev", "both"])
    a = ap.parse_args()
    if a.split in ("dev", "both"):
        build_split(os.environ.get("FINQA_DEV", "finqa_dev.json"), "dev")
    if a.split in ("train", "both"):
        build_split(os.environ.get("FINQA_TRAIN", "finqa_train.json"), "train")
