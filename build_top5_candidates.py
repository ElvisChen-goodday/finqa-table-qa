#!/usr/bin/env python3
"""生成 cell 级 top-5 候选（+ 少量正文数字），用于和 v4 的 14 条行级候选对照。

- 表格侧：cell 级检索（BM25+dense→RRF→Qwen3-Reranker），每题取 top-5 cell
- 正文侧：复用已有段落检索结果里的数字（最多 3 个，剔除年份/页码）
输出 extract_eval/candidates_top5.json，格式与 candidates_883.json 一致。
"""
import json
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
OUT = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))
TOP_CELLS, MAX_TEXT = 5, 99


def main():
    recs = json.loads(DATA.read_text(encoding="utf-8"))
    meta, bank = [], []
    for qi, rec in enumerate(recs):
        hdr, rows = X.build_rows(rec)
        meta.append({"q": rec["qa"]["question"], "need": X.program_numbers(rec["qa"]["program"]),
                     "id": rec["id"]})
        for r in rows:
            label = r["label"]
            for c in r["cells"]:
                bank.append((qi, f"{label} | {c['header']}", abs(c["val"]), c["raw"],
                             f"R{c['row']}C{c['col']}"))
    gi = np.array([b[0] for b in bank])
    print(f"题 {len(meta)}｜cell {len(bank)}", flush=True)

    import os
    scores_file = os.environ.get("SCORES", "cell_ce_qwen3.npy")
    ce = np.load(OUT / scores_file)
    old = {r["id"]: r for r in json.loads(
        (OUT / "candidates_883.json").read_text(encoding="utf-8"))}

    out = []
    for i, m in enumerate(meta):
        order = [k for k in np.argsort(-ce[i]) if ce[i][k] > -1e8][:TOP_CELLS]
        cands, seen = [], set()
        for k in order:
            _, ctx, val, raw, addr = bank[k]
            if round(val, 4) in seen:
                continue
            seen.add(round(val, 4))
            cands.append({"val": float(val), "ctx": f"{ctx} = {raw}", "kind": "table", "addr": addr})
        # 正文数字（复用已有候选里的 text 条目）
        tvals = {round(b[2], 4) for b in bank if b[0] == i}
        for c in old.get(m["id"], {}).get("cands", []):
            if c["kind"] != "text" or len(cands) >= TOP_CELLS + MAX_TEXT:
                continue
            if round(c["val"], 4) in seen or round(c["val"], 4) in tvals:
                continue
            seen.add(round(c["val"], 4))
            cands.append({"val": c["val"], "ctx": c["ctx"], "kind": "text", "addr": "text"})
        out.append({"id": m["id"], "q": m["q"], "need": m["need"],
                    "cands": [dict(c, aid=f"A{n+1}") for n, c in enumerate(cands)]})

    import os
    outp = os.environ.get("OUTFILE", "candidates_top5.json")
    (OUT / outp).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = sum(len(o["need"]) for o in out)
    got = sum(1 for o in out for v in o["need"] if any(X.close(v, c["val"]) for c in o["cands"]))
    has = [o for o in out if o["need"]]
    full = sum(1 for o in has if all(any(X.close(v, c["val"]) for c in o["cands"]) for v in o["need"]))
    print(f"数字级覆盖 {100*got/tot:.1f}%　整题齐备 {full}/{len(has)} = {100*full/len(has):.1f}%"
          f"（占全部题 {100*full/len(out):.1f}%）")
    print(f"平均候选数 {sum(len(o['cands']) for o in out)/len(out):.1f}")


if __name__ == "__main__":
    main()
