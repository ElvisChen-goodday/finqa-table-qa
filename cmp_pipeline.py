import os
from pathlib import Path
import json

A = {r['id']: r for r in json.load(open(str(Path(os.environ.get("FINQA_RESULTS_DIR", "results")) / "qwen3_4b_lora_top5ft.json"), encoding='utf-8'))}
B = {r['id']: r for r in json.load(open(str(Path(os.environ.get("FINQA_RESULTS_DIR", "results")) / "qwen3_4b_lora_tonum8.json"), encoding='utf-8'))}
dev = {r['id']: r for r in json.load(open(os.environ.get("FINQA_DEV", "finqa_dev.json"), encoding='utf-8'))}

both_cov = [i for i in B if B[i]['cov_full'] and A[i]['cov_full']]
new_cov = [i for i in B if B[i]['cov_full'] and not A[i]['cov_full']]
lost = [i for i in B if not B[i]['cov_full'] and A[i]['cov_full']]

acc = lambda ids, D: 100 * sum(1 for i in ids if D[i]['ok']) / max(len(ids), 1)
print(f"两版都齐备的题 {len(both_cov)}: 旧 {acc(both_cov, A):.2f}% → 新 {acc(both_cov, B):.2f}%")
print(f"新版新增齐备的题 {len(new_cov)}: 旧 {acc(new_cov, A):.1f}% → 新 {acc(new_cov, B):.1f}%")
print(f"新版反而丢失齐备的题 {len(lost)}: 旧 {acc(lost, A):.1f}% → 新 {acc(lost, B):.1f}%")
print(f"\n总体: 旧 {acc(list(A), A):.2f}% → 新 {acc(list(B), B):.2f}%")

import re
agg = [i for i in B if re.search(r'table_(sum|average|max|min)', str(dev[i]['qa']['program']))]
print(f"\n聚合类题 {len(agg)}: {acc(agg, B):.1f}%")
non = [i for i in B if i not in agg]
print(f"非聚合题 {len(non)}: {acc(non, B):.2f}%")
