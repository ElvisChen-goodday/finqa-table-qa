import os
from pathlib import Path
import json, re
import l2l3_extract_eval2 as X

recs = json.load(open(os.environ.get("FINQA_DEV", "finqa_dev.json"), encoding='utf-8'))


def sents(t):
    return [s.strip() for s in re.split(r'(?<=[.;])\s+', str(t)) if s.strip()]


sizes = []
cell_n = text_n = 0
for rec in recs:
    c = sum(len(r['cells']) for r in X.build_rows(rec)[1])
    t = 0
    for p in rec['pre_text'] + rec['post_text']:
        for s in sents(p):
            for m in re.finditer(r'-?\d[\d,]*(?:\.\d+)?', s):
                v = X.to_num(m.group(0))
                if v is None or abs(v) == 0:
                    continue
                q = abs(v)
                if 1900 <= q <= 2100 and float(q).is_integer():
                    continue
                if q < 32 and float(q).is_integer():
                    continue
                t += 1
    sizes.append(c + t)
    cell_n += c; text_n += t
sizes.sort()
print(f"每题候选单元数：平均 {sum(sizes)/len(sizes):.1f}｜中位 {sizes[len(sizes)//2]}｜P90 {sizes[int(.9*len(sizes))]}｜最大 {sizes[-1]}")
print(f"合计单元 {sum(sizes)}（cell {cell_n} / 正文 {text_n}）")
print(f"若每题对【全部】自身单元做 cross-encoder：总对数 = {sum(sizes)}（当前只排 top-24，共 {883*24}）")
