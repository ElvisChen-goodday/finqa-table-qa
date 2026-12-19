#!/usr/bin/env python3
"""统一池候选：表格 cell 与正文「一句一数字」放进同一个池，统一重排后取 top-5。

对齐论文做法：事实总数固定为 5，表格/正文各占几条由排序决定（不是 5+3 硬配额）。
打分器 = 微调后的 Qwen3-Reranker（models/qwen3_reranker_finqa）。
输出：extract_eval/candidates_unified5.json（格式与 candidates_top5*.json 完全一致）
"""
import os, json, re
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import torch
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
OUT = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
FT = os.environ.get("FT_MODEL", "models/qwen3_reranker_unified")
TAG = os.environ.get("TAG", "unified")
INSTRUCT = "Given a financial question, retrieve the table cell that answers it"
TEMPLATE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
YES, NO = 9693, 2152
DEPTH = int(os.environ.get("DEPTH", "24"))
TOP, B = 5, 16


def split_sents(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if s.strip()]


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    docs, vals, kinds, ctxs, offsets, meta = [], [], [], [], [], []
    for rec in recs:
        hdr, rows = X.build_rows(rec)
        start = len(docs)
        for r in rows:                      # 表格 cell
            label = r["label"].lower()
            for c in r["cells"]:
                docs.append(f"the {label} of {str(c['header']).lower()} is {c['raw']}")
                vals.append(abs(c["val"])); kinds.append("table")
                ctxs.append(f"{r['label']} | {c['header']} = {c['raw']}")
        texts = [str(t) for t in rec["pre_text"] + rec["post_text"]]
        for t in texts:                     # 正文：一句一数字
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
                    docs.append(sent[:200])
                    vals.append(a); kinds.append("text")
                    ctxs.append(sent[:150])
        offsets.append((start, len(docs)))
        meta.append({"id": rec["id"], "q": rec["qa"]["question"],
                     "need": X.program_numbers(rec["qa"]["program"])})
    print(f"题 {len(recs)}｜候选单元 {len(docs)}（表 {kinds.count('table')} / 文 {kinds.count('text')}）", flush=True)

    # 编码（正文单元未缓存，单独存）
    from sentence_transformers import SentenceTransformer
    ep, qp = OUT / "unified_text_emb.npy", OUT / "unified_text_qemb.npy"
    mask = np.array([k == "text" for k in kinds])
    text_docs = [d for d, k in zip(docs, kinds) if k == "text"]
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    if ep.exists() and np.load(ep).shape[0] == len(text_docs):
        Et, Q = np.load(ep), np.load(qp)
        print("复用正文单元向量", flush=True)
    else:
        print("编码正文单元…", flush=True)
        Et = enc.encode(text_docs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode([m["q"] for m in meta], batch_size=32, normalize_embeddings=True,
                       show_progress_bar=False)
        np.save(ep, Et); np.save(qp, Q)
    del enc; torch.cuda.empty_cache()
    cell_path = OUT / "cell_emb.npy"
    if cell_path.exists() and np.load(cell_path).shape[0] == int((~mask).sum()):
        E_cell = np.load(cell_path)
    else:
        print("编码表格 cell…", flush=True)
        cell_docs = [d for d, k in zip(docs, kinds) if k == "table"]
        from sentence_transformers import SentenceTransformer as ST2
        e2 = ST2("BAAI/bge-m3", device="cuda")
        E_cell = e2.encode(cell_docs, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False)
        np.save(cell_path, E_cell)
        del e2
        torch.cuda.empty_cache()
    # 把两类向量拼回与 docs 同序
    E = np.zeros((len(docs), 1024), dtype=np.float32)
    E[mask] = Et
    E[~mask] = E_cell
    print("向量就绪", E.shape, flush=True)

    toks = [X.tokens(d) for d in docs]
    from rank_bm25 import BM25Okapi
    pools = []
    for i, (a, b) in enumerate(offsets):
        if b - a <= 0:
            pools.append([]); continue
        dv = E[a:b] @ Q[i]
        bm = BM25Okapi(toks[a:b]).get_scores(X.tokens(meta[i]["q"]))
        r = np.argsort(np.argsort(-dv)) + np.argsort(np.argsort(-bm))
        pools.append([a + j for j in np.argsort(r)[:DEPTH]])

    keys = [(i, k) for i, p in enumerate(pools) for k in p]
    print(f"统一重排 {len(keys)} 对…", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(FT)
    mdl = AutoModelForCausalLM.from_pretrained(FT, torch_dtype=torch.bfloat16,
                                               device_map="cuda").eval()
    sc_map = {}
    with torch.no_grad():
        for s in range(0, len(keys), B):
            chunk = keys[s:s + B]
            enc = tok([TEMPLATE.format(ins=INSTRUCT, q=meta[i]["q"], d=docs[k])
                       for i, k in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
            out = mdl(**enc)
            last = enc["attention_mask"].sum(1) - 1
            lg = out.logits[torch.arange(len(chunk)), last]
            sc = (lg[:, YES] - lg[:, NO]).float().cpu().numpy()
            for (i, k), v in zip(chunk, sc):
                sc_map[(i, k)] = float(v)
    del mdl; torch.cuda.empty_cache()
    print("重排完成", flush=True)

    sc_arr = np.full((len(meta), len(docs)), -9e9, dtype=np.float32)
    for (i, k), v in sc_map.items():
        sc_arr[i, k] = v
    np.save(OUT / "unified_scores.npy", sc_arr)

    for KK in (5, 8, 10):
        out = []
        for i, m in enumerate(meta):
            order = sorted(pools[i], key=lambda k: -sc_map.get((i, k), -9e9))[:KK]
            cands, seen = [], set()
            for k in order:
                key = round(vals[k], 4)
                if key in seen:
                    continue
                seen.add(key)
                cands.append({"val": float(vals[k]), "ctx": ctxs[k], "kind": kinds[k],
                              "addr": "text" if kinds[k] == "text" else ""})
            out.append({"id": m["id"], "q": m["q"], "need": m["need"],
                        "cands": [dict(c, aid=f"A{n+1}") for n, c in enumerate(cands)]})
        (OUT / f"candidates_unified{KK}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        tot = sum(len(o["need"]) for o in out)
        got = sum(1 for o in out for v in o["need"] if any(X.close(v, c["val"]) for c in o["cands"]))
        hask = [o for o in out if o["need"]]
        full = sum(1 for o in hask if all(any(X.close(v, c["val"]) for c in o["cands"]) for v in o["need"]))
        print(f"k={KK}: 数字级覆盖 {100*got/tot:.1f}%｜整题齐备 {full}/{len(hask)} = "
              f"{100*full/len(hask):.1f}%（占全部 {100*full/len(out):.1f}%）")


if __name__ == "__main__":
    main()
