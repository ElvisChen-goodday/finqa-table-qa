#!/usr/bin/env python3
"""L2+L3 取数层评测 v2（纯检索/解析，不调生成模型）。

关键事实（v2 新增）：金标程序要的数字里，只有 66.3% 出现在表格里，
27.0% 只出现在 pre_text/post_text 正文里。所以"取数层"必须同时检索
  ① 表格行（→ 列定位 → cell）
  ② 正文段落
本脚本分别评测，并给合并覆盖率。

指标（逐题 macro）：
  cellR@k   表格侧：top-k cell 覆盖的"表内金标数字"比例
  paraR@k   正文侧：top-k 段落覆盖的"仅正文金标数字"比例
  comb@k    两侧合并后覆盖的"全部金标数字"比例（端到端取数能力）
  all@k     全部金标数字都被覆盖的题占比
"""
import os
import argparse, json, re
from pathlib import Path
import numpy as np

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
OUTDIR = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
OUTDIR.mkdir(exist_ok=True)

YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
CHANGE_W = ("change", "increase", "decrease", "growth", "difference", "variance",
            "improve", "decline", "rise", "drop")
PCT_W = ("percent", "percentage", "rate", "ratio", "margin")
STOP = set("the of a an and or in to for from is was were what how much many did does "
           "by on at as with percent percentage".split())


TAG = re.compile(r"<[^>]+>")


def to_num(s):
    """把单元格字符串解析成数值。覆盖财报里常见的脏格式：
    '51.2%' / '$ 377.0' / '$ -233 ( 233 )' / '(1,234)' / '1,425-1,500' / '377.0(a)'
    以及非断空格、HTML 标签。日期、纯标签一律返回 None（避免把 '31-Dec-2012' 读成 31）。
    """
    t = TAG.sub(" ", str(s))
    for ch in ("\xa0", "\u2007", "\u202f", "\u2009", "\u200b"):
        t = t.replace(ch, " ")
    t = t.replace("\u2014", "-").replace("\u2013", "-")
    t = t.replace("$", "").replace("%", "").replace(" ", "").strip()
    if not t or not re.search(r"\d", t):
        return None

    def _val(tok):
        neg = tok.startswith("(") and tok.endswith(")")
        try:
            v = float(tok.strip("()"))
        except ValueError:
            return None
        return -abs(v) if neg else v

    if re.fullmatch(r"\(?-?\d+(?:\.\d+)?\)?", t):          # 纯数字 / 括号负数
        return _val(t)
    if re.fullmatch(r"-?\d+(?:\.\d+)?\(-?\d+(?:\.\d+)?\)", t):   # '-233(233)'
        return _val(re.match(r"-?\d+(?:\.\d+)?", t).group(0))
    if re.fullmatch(r"[\d.\-–—,()]+", t):                   # 范围 1,425-1,500 / 多值
        m = re.search(r"\(?-?\d[\d,]*(?:\.\d+)?\)?", t)
        if m:
            return _val(m.group(0).replace(",", ""))
        return None
    if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?\((?:[a-z]|\d{1,2})\)", t):   # '377.0(a)' / '5(1)'
        m = re.match(r"-?\d[\d,]*(?:\.\d+)?", t)
        return _val(m.group(0).replace(",", "")) if m else None
    if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?[a-z]{1,3}", t):   # '377.0x' / '5a'
        return _val(re.match(r"-?\d[\d,]*(?:\.\d+)?", t).group(0).replace(",", ""))
    return None


def nums_in(text):
    return [abs(float(x)) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))]


def program_numbers(prog):
    p = re.sub(r"const_-?\d+", " ", re.sub(r"#\w+", " ", str(prog)))
    return sorted({abs(float(t)) for t in re.findall(r"-?\d+(?:\.\d+)?", p) if abs(float(t)) > 0})


def tokens(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 1]


def close(a, b):
    return abs(a - b) <= 1e-4 * max(1.0, abs(a))


def build_rows(rec):
    """单元格用清洗过的 `table` 字段（列数完整），列名用 `table_ori` 的多级表头合并。

    修复点：`table_ori` 的第 0 行常只有 2 列（多级表头的上半层），
    按它截断会整列丢失数据（如 CME 2016 年那列）。
    """
    tab = rec.get("table") or rec["table_ori"]
    ori = rec.get("table_ori") or tab
    ncol = max([len(r) for r in tab] + [len(r) for r in ori])
    hdr = []
    for j in range(ncol):
        parts = []
        for r in ori[:2]:                      # 合并前两行作为列名
            if j < len(r):
                s = str(r[j]).strip()
                if s and s.lower() not in [p.lower() for p in parts]:
                    parts.append(s)
        hdr.append(" ".join(parts) if parts else f"col{j}")
    items = []
    for i in range(1, len(tab)):
        row = tab[i]
        label = str(row[0]).strip()
        cells, parts = [], []
        for j in range(1, ncol):
            v = str(row[j]).strip() if j < len(row) else ""
            if not v:
                continue
            h = hdr[j] or f"col{j}"
            parts.append(f"the {label.lower()} of {h.lower()} is {v}")
            n = to_num(v)
            if n is not None:
                cells.append({"row": i, "col": j, "header": h, "raw": v, "val": n})
        items.append({"idx": i, "label": label, "text": " ; ".join(parts), "cells": cells})
    return hdr, items


def score_columns(q, hdr):
    qt = set(tokens(q))
    yrs = YEARS.findall(q)
    want_change = any(w in q.lower() for w in CHANGE_W)
    want_pct = any(w in q.lower() for w in PCT_W)
    out = []
    for j in range(1, len(hdr)):
        h = str(hdr[j]); hl = h.lower(); ht = set(tokens(h))
        s = 3.0 * sum(1 for y in yrs if y in h)
        if want_change and any(w in hl for w in CHANGE_W):
            s += 2.0
        if want_pct and any(w in hl for w in PCT_W):
            s += 2.0
        s += 1.0 * len(qt & ht)
        if j == 1:
            s += 0.3
        out.append((j, s))
    if not any(s > 0 for _, s in out):
        return [(j, 0.1) for j, _ in out]
    return out


def rrf(*mats, k=60):
    out = np.zeros_like(mats[0])
    for M in mats:
        order = np.argsort(-M, axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.tile(np.arange(M.shape[1]), (M.shape[0], 1)), axis=1)
        out += 1.0 / (k + rank)
    return out


def unit_scores(texts, questions, gi, batch=32, tag="row"):
    """返回 (dense, lexical)，均为 [n_q, n_items]，非本题条目置 -9e9"""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    ep, qp = OUTDIR / f"{tag}_emb.npy", OUTDIR / f"{tag}_qemb.npy"
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    if ep.exists() and qp.exists() and np.load(ep).shape[0] == len(texts):
        E, Q = np.load(ep), np.load(qp)
        print(f"  复用 {tag} 向量缓存 {E.shape}", flush=True)
    else:
        print(f"  编码 {tag}（{len(texts)} 条）…", flush=True)
        E = enc.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode(questions, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
        np.save(ep, E); np.save(qp, Q)
    del enc
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()

    n_q, n_it = len(questions), len(texts)
    dense = np.full((n_q, n_it), -9e9, dtype=np.float32)
    sims = (Q @ E.T).astype(np.float32)
    for i in range(n_q):
        mk = gi == i
        dense[i, mk] = sims[i, mk]

    from rank_bm25 import BM25Okapi
    lex = np.full((n_q, n_it), -9e9, dtype=np.float32)
    for i in range(n_q):
        idx = np.where(gi == i)[0]
        if len(idx) < 2:
            lex[i, idx] = 0.0
            continue
        bm = BM25Okapi([tokens(texts[k]) for k in idx])
        lex[i, idx] = bm.get_scores(tokens(questions[i]))
    return dense, lex


def masked_rrf(dense, lex, gi, n_q):
    M = rrf(dense, lex)
    for i in range(n_q):
        M[i, gi != i] = -9e9
    return M


def ce_rerank(base, questions, texts, gi, depth, batch=32):
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512)
    out = np.full_like(base, -9e9)
    pairs, keys = [], []
    for i in range(len(questions)):
        for k in np.argsort(-base[i])[:depth]:
            if base[i][k] > -1e8:
                pairs.append((questions[i], texts[k])); keys.append((i, k))
    print(f"  CE 打分 {len(pairs)} 对…", flush=True)
    sc = ce.predict(pairs, batch_size=batch, show_progress_bar=False)
    for (i, k), s in zip(keys, sc):
        out[i, k] = float(s)
    del ce
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=883)
    ap.add_argument("--no-ce", action="store_true")
    ap.add_argument("--row-k", type=int, default=3)
    ap.add_argument("--para-k", type=int, default=4)
    a = ap.parse_args()

    recs = json.loads(DATA.read_text(encoding="utf-8"))[:a.n]
    meta, rbank, tbank = [], [], []
    for qi, rec in enumerate(recs):
        hdr, rows = build_rows(rec)
        texts = [str(t) for t in rec["pre_text"] + rec["post_text"]]
        meta.append({"q": rec["qa"]["question"], "hdr": hdr, "rows": rows,
                     "texts": texts, "need": program_numbers(rec["qa"]["program"]), "id": rec["id"]})
        for r in rows:
            rbank.append((qi, r["idx"], r["text"]))
        for ti, t in enumerate(texts):
            tbank.append((qi, ti, t))
    rgi = np.array([b[0] for b in rbank]); tgi = np.array([b[0] for b in tbank])
    qs = [m["q"] for m in meta]
    print(f"题目 {len(meta)}｜行 {len(rbank)}｜正文段 {len(tbank)}", flush=True)

    # 金标数字分区：表内 vs 仅正文 vs 找不到
    for m in meta:
        tvals = [c["val"] for r in m["rows"] for c in r["cells"]]
        xvals = nums_in(" ".join(m["texts"]))
        m["need_tbl"], m["need_txt"], m["need_na"] = [], [], []
        for v in m["need"]:
            if any(close(v, x) for x in tvals):
                m["need_tbl"].append(v)
            elif any(close(v, x) for x in xvals):
                m["need_txt"].append(v)
            else:
                m["need_na"].append(v)
    n_need = sum(len(m["need"]) for m in meta)
    n_tbl = sum(len(m["need_tbl"]) for m in meta)
    n_txt = sum(len(m["need_txt"]) for m in meta)
    print(f"金标数字 {n_need}：表内 {n_tbl}（{100*n_tbl/n_need:.1f}%）仅正文 {n_txt}"
          f"（{100*n_txt/n_need:.1f}%）找不到 {n_need-n_tbl-n_txt}", flush=True)

    print("\n[表格侧] 检索行", flush=True)
    d_r, l_r = unit_scores([b[2] for b in rbank], qs, rgi, tag="row")
    row_sc = {"lexical": l_r, "dense": d_r, "rrf": masked_rrf(d_r, l_r, rgi, len(meta))}
    if not a.no_ce:
        row_sc["rrf+ce"] = ce_rerank(row_sc["rrf"], qs, [b[2] for b in rbank], rgi, 8)

    print("[正文侧] 检索段落", flush=True)
    d_t, l_t = unit_scores([b[2] for b in tbank], qs, tgi, tag="para")
    para_sc = {"lexical": l_t, "dense": d_t, "rrf": masked_rrf(d_t, l_t, tgi, len(meta))}
    if not a.no_ce:
        para_sc["rrf+ce"] = ce_rerank(para_sc["rrf"], qs, [b[2] for b in tbank], tgi, 8)

    rowmap = [{r["idx"]: r for r in m["rows"]} for m in meta]
    tmap = {i: {b[1]: b[2] for b in tbank if b[0] == i} for i in range(len(meta))}

    def cell_rank(i, rs):
        cols = score_columns(meta[i]["q"], meta[i]["hdr"])
        cmax = max(s for _, s in cols) or 1.0
        order = [k for k in np.argsort(-rs[i]) if rs[i][k] > -1e8][:a.row_k]
        if not order:
            return []
        rmax = max(rs[i][k] for k in order) or 1.0
        cells = []
        for k in order:
            row = rowmap[i].get(rbank[k][1])
            if not row:
                continue
            rn = rs[i][k] / rmax
            for j, cs in cols:
                for c in row["cells"]:
                    if c["col"] == j:
                        cells.append((c, 0.6 * rn + 0.4 * (cs / cmax)))
        cells.sort(key=lambda x: -x[1])
        return cells

    def evaluate(rs, ps, label):
        cell = {k: [] for k in (1, 3, 5, 10)}
        para = {k: [] for k in (1, 3, 5)}
        comb, allc, prec3 = [], [], []
        for i, m in enumerate(meta):
            if not m["need"]:
                continue
            cells = cell_rank(i, rs) if rs is not None else []
            porder = ([k for k in np.argsort(-ps[i]) if ps[i][k] > -1e8][:5]
                      if ps is not None else [])
            if m["need_tbl"]:
                for k in (1, 3, 5, 10):
                    vals = [abs(c["val"]) for c, _ in cells[:k]]
                    hit = sum(1 for v in m["need_tbl"] if any(close(v, x) for x in vals))
                    cell[k].append(hit / len(m["need_tbl"]))
                t3 = [abs(c["val"]) for c, _ in cells[:3]]
                prec3.append(sum(1 for x in t3 if any(close(v, x) for v in m["need_tbl"])) / max(len(t3), 1))
            if m["need_txt"]:
                for k in (1, 3, 5):
                    pv = [v for kk in porder[:k] for v in nums_in(tmap[i][tbank[kk][1]])]
                    hit = sum(1 for v in m["need_txt"] if any(close(v, x) for x in pv))
                    para[k].append(hit / len(m["need_txt"]))
            cv = ([abs(c["val"]) for c, _ in cells[:5]]
                  + [v for kk in porder[:3] for v in nums_in(tmap[i][tbank[kk][1]])])
            hit = sum(1 for v in m["need"] if any(close(v, x) for x in cv))
            comb.append(hit / len(m["need"]))
            allc.append(1.0 if hit == len(m["need"]) else 0.0)
        f = lambda L: (100 * sum(L) / len(L)) if L else 0.0
        print(f"{label:10s} | 表 cellR@1 {f(cell[1]):5.1f} @3 {f(cell[3]):5.1f} @5 {f(cell[5]):5.1f} "
              f"@10 {f(cell[10]):5.1f} (n={len(cell[1])}, prec@3 {f(prec3):4.1f}) | "
              f"文 paraR@1 {f(para[1]):5.1f} @3 {f(para[3]):5.1f} @5 {f(para[5]):5.1f} (n={len(para[1])}) "
              f"| 合并 {f(comb):5.1f} 全中 {f(allc):5.1f}", flush=True)
        return {"cell": {k: f(v) for k, v in cell.items()}, "para": {k: f(v) for k, v in para.items()},
                "prec3": f(prec3), "comb": f(comb), "all": f(allc),
                "n_cell": len(cell[1]), "n_para": len(para[1])}

    print("\n==== 结果 ====", flush=True)
    out = {}
    for name in row_sc:
        out[name] = evaluate(row_sc[name], para_sc[name], name)
    # 隔离：行全给（只测列定位）
    oracle = np.full((len(meta), len(rbank)), -9e9, dtype=np.float32)
    for i in range(len(meta)):
        oracle[i, rgi == i] = 0.0
    out["oracle_rows"] = evaluate(oracle, para_sc["rrf"], "oracle行")

    (OUTDIR / f"metrics_v2_{a.n}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    print("\nwrote", OUTDIR / f"metrics_v2_{a.n}.json")


if __name__ == "__main__":
    main()
