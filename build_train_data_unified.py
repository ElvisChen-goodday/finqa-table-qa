#!/usr/bin/env python3
"""构造与【推理完全一致】的训练数据：统一池（cell + 正文句）→ 深池重排 → top-8 → A 编号。

与旧版 build_train_data.py 的差别：
  1) 单元格用修复后的解析器（多级表头 + 脏格式数字）
  2) 候选来自统一池、且由微调后的 reranker 选出（与推理同一条链）
  3) 条数固定 8（与推理 k=8 一致）

输出：train_data/train_unified.jsonl
"""
import os, json, re, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import torch
import l2l3_extract_eval2 as X
import qwen3_finqa_v2 as V2
import qwen3_finqa_v4 as V4

DATA = Path(os.environ.get("FINQA_TRAIN", "finqa_train.json"))
CACHE = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
OUT = Path(os.environ.get("FINQA_OUT_DIR", "train_data")) / "train_unified.jsonl"
FT = os.environ.get("FT_MODEL", "models/qwen3_reranker_unified")
INSTRUCT = "Given a financial question, retrieve the table cell that answers it"
TEMPLATE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
YES, NO = 9693, 2152
DEPTH, TOP, B = 16, 8, 16


def sents(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if s.strip()]


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    docs, vals, kinds, ctxs, offsets = [], [], [], [], []
    for rec in recs:
        a = len(docs)
        for r in X.build_rows(rec)[1]:
            for c in r["cells"]:
                docs.append(f"the {r['label'].lower()} of {str(c['header']).lower()} is {c['raw']}")
                vals.append(abs(c["val"])); kinds.append("table")
                ctxs.append(f"{r['label']} | {c['header']} = {c['raw']}")
        for t in (rec["pre_text"] + rec["post_text"]):
            for s in sents(t):
                for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", s):
                    v = X.to_num(m.group(0))
                    if v is None or abs(v) == 0:
                        continue
                    q = abs(v)
                    if 1900 <= q <= 2100 and float(q).is_integer():
                        continue
                    if q < 32 and float(q).is_integer():
                        continue
                    docs.append(s[:200]); vals.append(q); kinds.append("text"); ctxs.append(s[:150])
        offsets.append((a, len(docs)))
    print(f"题 {len(recs)}｜单元 {len(docs)}（表 {kinds.count('table')} / 文 {kinds.count('text')}）", flush=True)

    from sentence_transformers import SentenceTransformer
    mask = np.array([k == "text" for k in kinds])
    cell_docs = [d for d, k in zip(docs, kinds) if k == "table"]
    text_docs = [d for d, k in zip(docs, kinds) if k == "text"]
    qs = [r["qa"]["question"] for r in recs]

    ec, eq = CACHE / "train_cell_emb_v2.npy", CACHE / "train_qemb_v2.npy"
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    if ec.exists() and np.load(ec).shape[0] == len(cell_docs) and eq.exists():
        Ec, Q = np.load(ec), np.load(eq)
        print("复用 cell/问题向量", flush=True)
    else:
        t0 = time.time()
        print("编码 cell 与问题…", flush=True)
        Ec = enc.encode(cell_docs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        Q = enc.encode(qs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(ec, Ec); np.save(eq, Q)
        print(f"  {time.time()-t0:.0f}s", flush=True)
    ep, epq = CACHE / "train_text_emb_v2.npy", CACHE / "train_text_qemb_v2.npy"
    if ep.exists() and np.load(ep).shape[0] == len(text_docs):
        Et = np.load(ep)
        print("复用正文句向量", flush=True)
    else:
        t0 = time.time()
        print(f"编码正文句 {len(text_docs)}…", flush=True)
        Et = enc.encode(text_docs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(ep, Et); np.save(epq, Q)
        print(f"  {time.time()-t0:.0f}s", flush=True)
    del enc; torch.cuda.empty_cache()

    E = np.zeros((len(docs), 1024), dtype=np.float32)
    E[mask] = Et; E[~mask] = Ec
    toks = [X.tokens(d) for d in docs]
    from rank_bm25 import BM25Okapi
    pools = []
    for i, (a, b) in enumerate(offsets):
        if b - a == 0:
            pools.append([]); continue
        dv = E[a:b] @ Q[i]
        bm = BM25Okapi(toks[a:b]).get_scores(X.tokens(qs[i]))
        r = np.argsort(np.argsort(-dv)) + np.argsort(np.argsort(-bm))
        pools.append([a + j for j in np.argsort(r)[:DEPTH]])

    keys = [(i, k) for i, p in enumerate(pools) for k in p]
    print(f"重排 {len(keys)} 对…", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(FT)
    mdl = AutoModelForCausalLM.from_pretrained(FT, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    sc_map = {}
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(keys), B):
            chunk = keys[s:s + B]
            encb = tok([TEMPLATE.format(ins=INSTRUCT, q=qs[i], d=docs[k]) for i, k in chunk],
                       return_tensors="pt", padding=True, truncation=True, max_length=1024,
                       add_special_tokens=False).to("cuda")
            out = mdl(**encb)
            last = encb["attention_mask"].sum(1) - 1
            lg = out.logits[torch.arange(len(chunk)), last]
            sc = (lg[:, YES] - lg[:, NO]).float().cpu().numpy()
            for (i, k), v in zip(chunk, sc):
                sc_map[(i, k)] = float(v)
    del mdl; torch.cuda.empty_cache()
    print(f"重排完成 {time.time()-t0:.0f}s", flush=True)

    NUM = re.compile(r"(?<![\w#.])(-?\d+(?:\.\d+)?)(?![\d.]|\s*%)")
    samples, drop = [], {"no_cand": 0, "exec": 0, "agg": 0, "nonnum": 0}
    for i, rec in enumerate(recs):
        if re.search(r"table_(sum|average|max|min)", str(rec["qa"]["program"])):
            drop["agg"] += 1; continue
        gold = V2.gold_value(rec)
        if gold is None:
            drop["nonnum"] += 1; continue
        order = sorted(pools[i], key=lambda k: -sc_map.get((i, k), -9e9))[:TOP]
        cands, seen = [], set()
        for k in order:
            key = round(vals[k], 4)
            if key in seen:
                continue
            seen.add(key)
            cands.append({"val": float(vals[k]), "ctx": ctxs[k], "kind": kinds[k], "addr": ""})
        if not cands:
            drop["no_cand"] += 1; continue
        cands = [dict(c, aid=f"A{n+1}") for n, c in enumerate(cands)]

        missing = []
        mapping = {}

        def to_aid(mm):
            v = abs(float(mm.group(0)))
            hit = next((c["aid"] for c in cands if abs(v - c["val"]) <= 1e-9 * max(1.0, v)), None)
            if hit is None:
                missing.append(mm.group(0)); return mm.group(0)
            mapping[mm.group(0)] = hit
            return f"-{hit}" if mm.group(0).startswith("-") else hit

        ans = NUM.sub(to_aid, str(rec["qa"]["program"]))
        if missing:
            drop["no_cand"] += 1; continue

        chk, _ = V4.substitute(ans, cands)
        val = V2.evaluate(chk)
        if val is None or round(val, 5) != round(gold, 5):
            drop["exec"] += 1; continue

        prompt = V4.FEWSHOT + V4.PROMPT.format(cands=V4.render_cands(cands), q=rec["qa"]["question"])
        samples.append({"id": rec["id"], "prompt": prompt, "answer": ans.strip(),
                        "ncand": len(cands), "need": len(mapping)})

    OUT.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8")
    n = len(recs)
    print(f"\n保留 {len(samples)}/{n} = {100*len(samples)/n:.1f}%")
    print(f"丢弃: 候选缺数字 {drop['no_cand']}｜执行不一致 {drop['exec']}｜聚合 {drop['agg']}｜非数值 {drop['nonnum']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
