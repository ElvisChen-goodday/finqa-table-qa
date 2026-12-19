#!/usr/bin/env python3
"""用已缓存的重排分数，算"top-3 cell 里金标数字全部命中"的题占比（全中率）。
不重新检索、不跑 GPU。"""
import os
import json
from pathlib import Path
import numpy as np
import l2l3_extract_eval2 as X

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
CF = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval"))

recs = json.loads(DATA.read_text(encoding="utf-8"))
meta, rbank = [], []
for qi, rec in enumerate(recs):
    hdr, rows = X.build_rows(rec)
    meta.append({"q": rec["qa"]["question"], "hdr": hdr, "rows": rows,
                 "need": X.program_numbers(rec["qa"]["program"])})
    for r in rows:
        rbank.append((qi, r["idx"], r["text"]))
rsc = np.load(CF / "rsc.npy")
rowmap = [{r["idx"]: r for r in m["rows"]} for m in meta]

import collections
need_tbl_cnt = 0
REC = collections.Counter(); FULL = collections.Counter()
PART = collections.Counter(); ZERO = collections.Counter()
for i, m in enumerate(meta):
    tvals = {round(abs(c["val"]), 4) for r in m["rows"] for c in r["cells"]}
    need_tbl = [v for v in m["need"] if any(X.close(v, x) for x in tvals)]
    if not need_tbl:
        continue
    need_tbl_cnt += 1
    cols = X.score_columns(m["q"], m["hdr"])
    cmax = max(s for _, s in cols) or 1.0
    order = [k for k in np.argsort(-rsc[i]) if rsc[i][k] > -1e8][:3]
    rmax = max([rsc[i][k] for k in order] or [1.0]) or 1.0
    cells = []
    for k in order:
        row = rowmap[i].get(rbank[k][1])
        if not row:
            continue
        rn = rsc[i][k] / rmax
        for j, cs in cols:
            for c in row["cells"]:
                if c["col"] == j:
                    cells.append((abs(c["val"]), 0.6 * rn + 0.4 * (cs / cmax)))
    cells.sort(key=lambda x: -x[1])
    for K in (1, 3, 5, 10):
        topk = [v for v, _ in cells[:K]]
        hit = sum(1 for v in need_tbl if any(X.close(v, x) for x in topk))
        REC[K] += hit / len(need_tbl)
        if hit == len(need_tbl):
            FULL[K] += 1
        elif hit:
            PART[K] += 1
        else:
            ZERO[K] += 1

n = need_tbl_cnt
print(f"有表内金标数字的题: {n}")
print(f"{'k':>3} {'数字级覆盖':>10} {'全中率':>8} {'部分命中':>9} {'全未命中':>9}")
for K in (1, 3, 5, 10):
    print(f"{K:>3} {100*REC[K]/n:>9.1f}% {100*FULL[K]/n:>7.1f}% "
          f"{100*PART[K]/n:>8.1f}% {100*ZERO[K]/n:>8.1f}%")
