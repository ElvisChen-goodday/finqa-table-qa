import os
from pathlib import Path
import json, re, collections
import numpy as np
import l2l3_extract_eval2 as X

recs = json.load(open(os.environ.get("FINQA_DEV", "finqa_dev.json"), encoding='utf-8'))
docs, vals, offsets, meta = [], [], [], []


def sents(t):
    return [s.strip() for s in re.split(r'(?<=[.;])\s+', str(t)) if s.strip()]


for rec in recs:
    a = len(docs)
    for r in X.build_rows(rec)[1]:
        for c in r['cells']:
            docs.append(c['raw']); vals.append(abs(c['val']))
    for t in rec['pre_text'] + rec['post_text']:
        for s in sents(t):
            for m in re.finditer(r'-?\d[\d,]*(?:\.\d+)?', s):
                v = X.to_num(m.group(0))
                if v is None or abs(v) == 0:
                    continue
                q = abs(v)
                if 1900 <= q <= 2100 and float(q).is_integer():
                    continue
                if q < 32 and float(q).is_integer():
                    continue
                docs.append(s); vals.append(q)
    offsets.append((a, len(docs))); meta.append(X.program_numbers(rec['qa']['program']))

S = np.load(str(Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval")) / "unified_scores.npy"))
print("scores", S.shape, "docs", len(docs))


def cl(a, b):
    return abs(a - b) <= 1e-4 * max(1, abs(a))


for K in (1, 3, 5, 8, 10):
    num_hit = num_tot = 0
    full = qn = 0
    for i, (a, b) in enumerate(offsets):
        need = meta[i]
        if not need:
            continue
        qn += 1
        pool = [k for k in range(a, b) if S[i, k] > -1e8]
        order = sorted(pool, key=lambda k: -S[i, k])[:K]
        top = [vals[k] for k in order]
        hit = sum(1 for v in need if any(cl(v, x) for x in top))
        num_hit += hit; num_tot += len(need)
        if hit == len(need):
            full += 1
    print(f"k={K:2d}: 数字级召回 {100*num_hit/num_tot:5.1f}%｜题目级全齐备 {100*full/qn:5.1f}%")
