import os
from pathlib import Path
import json, re, collections
import l2l3_extract_eval2 as X

recs = json.load(open(os.environ.get("FINQA_DEV", "finqa_dev.json"), encoding='utf-8'))
TAG = re.compile(r'<[^>]+>')
FACTORS = [1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9]


def cl(a, b):
    return abs(a - b) <= 1e-9 * max(1, abs(a))


def robust(s):
    t = TAG.sub('', str(s)).strip()
    t = t.replace('\u2014', '-').replace('\u2013', '-').replace('\xa0', ' ')
    t = re.sub(r'\((?:[a-z]|\d{1,2})\)$', '', t).strip()
    t = t.replace('$', '').replace('%', '').replace(',', '').strip()
    t = re.sub(r'[a-zA-Z]+$', '', t).strip()
    try:
        return abs(float(t))
    except Exception:
        return None


cat = collections.Counter()
ex = collections.defaultdict(list)
for rec in recs:
    need = X.program_numbers(rec['qa']['program'])
    cells = [abs(c['val']) for r in X.build_rows(rec)[1] for c in r['cells']]
    raw = [str(x) for row in rec['table'] for x in row] + [str(x) for row in rec['table_ori'] for x in row]
    txt = ' '.join(rec['pre_text'] + rec['post_text'])
    tnums = [abs(float(m)) for m in re.findall(r'-?\d+(?:\.\d+)?', txt.replace(',', ''))]
    for v in need:
        if any(cl(v, x) for x in cells) or any(cl(v, x) for x in tnums):
            continue
        if v <= 100 and float(v).is_integer():
            continue          # 常量，跳过
        # 1) 单位缩放：表里/正文里有 ×/÷ 10^n 的同值
        f_hit = next((f for f in FACTORS
                      if any(cl(v * f, x) for x in cells + tnums)), None)
        if f_hit:
            cat['单位缩放（可修，需教换算）'] += 1
            if len(ex['s']) < 4:
                ex['s'].append((rec['id'], v, f_hit))
            continue
        # 2) 表里字符串能被"修复解析"出来（含范围/尾注）
        r_hit = next((s for s in raw if (robust(s) is not None and cl(v, robust(s)))), None)
        if r_hit:
            cat['解析器仍漏（可修）'] += 1
            if len(ex['p']) < 4:
                ex['p'].append((rec['id'], v, r_hit[:36]))
            continue
        # 3) 数字出现在字符串里但被别的数包着（范围、日期、编号）
        s_hit = next((s for s in raw if re.search(r'(?<![\d.])' + re.escape(f'{v:g}'.rstrip('0').rstrip('.')) + r'(?![\d.])', TAG.sub('', s).replace(',', ''))), None)
        if s_hit:
            cat['数字在文本里但格式特殊'] += 1
            if len(ex['t']) < 4:
                ex['t'].append((rec['id'], v, s_hit[:36]))
            continue
        cat['原文确实没有'] += 1
        if len(ex['n']) < 6:
            ex['n'].append((rec['id'], v, rec['qa']['program'][:44]))

tot = sum(cat.values())
print(f"被判『原文没有』的真数据数字 {tot} 个：")
for k, v in cat.most_common():
    print(f"  {k}: {v} ({100*v/tot:.0f}%)")
for key, label in (('s', '单位缩放'), ('p', '解析漏'), ('t', '格式特殊'), ('n', '确实没有')):
    if ex[key]:
        print(f"\n{label} 例：")
        for e in ex[key]:
            print("   ", e)
