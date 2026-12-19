import os
from pathlib import Path
import json, re

A = {r['id']: r for r in json.load(open(str(Path(os.environ.get("FINQA_RESULTS_DIR", "results")) / "qwen3_4b_lora_tonum8.json"), encoding='utf-8'))}
B = {r['id']: r for r in json.load(open(str(Path(os.environ.get("FINQA_RESULTS_DIR", "results")) / "qwen3_4b_lora_v2.json"), encoding='utf-8'))}
dev = {r['id']: r for r in json.load(open(os.environ.get("FINQA_DEV", "finqa_dev.json"), encoding='utf-8'))}

acc = lambda ids, D: 100 * sum(1 for i in ids if D[i]['ok']) / max(len(ids), 1)
cov = [i for i in B if B[i]['cov_full']]
print(f"候选齐全 {len(cov)} 题: 旧 adapter {acc(cov, A):.1f}% → 新 adapter {acc(cov, B):.1f}%")
print(f"总体: 旧 {acc(list(A), A):.2f}% → 新 {acc(list(B), B):.2f}%")

agg = [i for i in B if re.search(r'table_(sum|average|max|min)', str(dev[i]['qa']['program']))]
print(f"聚合类 {len(agg)} 题: {acc(agg, B):.1f}%")
non = [i for i in B if i not in agg]
print(f"非聚合 {len(non)} 题: {acc(non, B):.2f}%")

# 算子序列一致率
import collections
OP = re.compile(r'\b(add|subtract|multiply|divide|exp|greater)\s*\(')
same = sum(1 for i in B if OP.findall(B[i]['reply']) == OP.findall(str(dev[i]['qa']['program'])))
print(f"算子序列与 gold 一致: {100*same/len(B):.1f}%")
