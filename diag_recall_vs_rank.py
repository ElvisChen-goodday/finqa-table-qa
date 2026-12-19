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


c = collections.Counter(); n = 0
for i, (a, b) in enumerate(offsets):
    need = meta[i]
    if not need:
        continue
    pool = [k for k in range(a, b) if S[i, k] > -1e8]
    order = sorted(pool, key=lambda k: -S[i, k])
    for v in need:
        n += 1
        in5 = any(cl(v, vals[k]) for k in order[:5])
        in8 = any(cl(v, vals[k]) for k in order[:8])
        inpool = any(cl(v, vals[k]) for k in pool)
        if in5:
            c['进了 top-5'] += 1
        elif in8:
            c['在池里但排在 6-8 名'] += 1
        elif inpool:
            c['在池里但排在 9 名之后'] += 1
        else:
            c['根本没进候选池'] += 1
print(f"\n金标数字 {n} 个的落点：")
for k, v in c.most_common():
    print(f"  {k}: {v} ({100*v/n:.1f}%)")

# 再把"没进池"的拆开：是原文里就没有，还是检索漏了
import re as _re
miss_exist = miss_absent = 0
for i, (a, b) in enumerate(offsets):
    need = meta[i]
    if not need:
        continue
    rec = recs[i]
    pool = [k for k in range(a, b) if S[i, k] > -1e8]
    tbl = [abs(c["val"]) for r in X.build_rows(rec)[1] for c in r["cells"]]
    txt = [abs(float(m)) for m in _re.findall(r"-?\d+(?:\.\d+)?",
                                              " ".join(rec["pre_text"] + rec["post_text"]).replace(",", ""))]
    for v in need:
        if any(cl(v, vals[k]) for k in pool):
            continue
        if any(cl(v, x) for x in tbl) or any(cl(v, x) for x in txt):
            miss_exist += 1        # 原文有，检索没召回到
        else:
            miss_absent += 1       # 原文里根本没有
print(f"\n『没进池』的 {miss_exist + miss_absent} 个再拆：")
print(f"  原文里有、但检索没召回: {miss_exist} ({100*miss_exist/n:.1f}% of 全部)")
print(f"  原文里根本没有（数据/解析上限）: {miss_absent} ({100*miss_absent/n:.1f}% of 全部)")

# 把"原文里没有"再拆：小整数多半是常量 const_N，不算真缺
small = big = 0
for i, (a, b) in enumerate(offsets):
    need = meta[i]
    if not need:
        continue
    rec = recs[i]
    pool = [k for k in range(a, b) if S[i, k] > -1e8]
    tbl = [abs(c["val"]) for r in X.build_rows(rec)[1] for c in r["cells"]]
    txt = [abs(float(m)) for m in _re.findall(r"-?\d+(?:\.\d+)?",
                                              " ".join(rec["pre_text"] + rec["post_text"]).replace(",", ""))]
    for v in need:
        if any(cl(v, vals[k]) for k in pool):
            continue
        if any(cl(v, x) for x in tbl) or any(cl(v, x) for x in txt):
            continue
        if v <= 100 and float(v).is_integer():
            small += 1
        else:
            big += 1
print(f"\n其中『原文里没有』的 {small + big} 个再拆：")
print(f"  小整数 ≤100（多半是常量 const_N，模型可自写）: {small}")
print(f"  真数据缺失（>100 或小数）: {big} ({100*big/n:.1f}% of 全部)")
