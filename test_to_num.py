import json, os
from pathlib import Path
import l2l3_extract_eval2 as X

tests = [
    ('51.2%', 51.2), ('$ 377.0', 377.0), ('$ -233 ( 233 )', -233.0),
    ('-0.3 ( 0.3 )', -0.3), ('(1,234)', -1234.0), ('1,425-1,500', 1425.0),
    ('377.0(a)', 377.0), ('1,000,000', 1000000.0), ('\xa01,234', 1234.0),
    ('50.3<i></i>', 50.3), ('31-Dec-2012', None), ('December 31,', None),
    ('—', None), ('', None), ('( in thousands', None),
    ('$4,134', 4134.0), ('3,822', 3822.0), ('(377.0)', -377.0),
]
bad = 0
for s, exp in tests:
    got = X.to_num(s)
    ok = (got is None and exp is None) or (got is not None and exp is not None and abs(got - exp) < 1e-6)
    if not ok:
        bad += 1
        print(f"  FAIL {s!r}: got {got} expect {exp}")
print(f"to_num 测试：{len(tests)-bad}/{len(tests)} 通过")

dev_path = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
if not dev_path.exists():
    print(f"skip dev coverage check (missing {dev_path}; set FINQA_DEV to enable)")
    raise SystemExit(0 if bad == 0 else 1)
dev = json.load(open(dev_path, encoding='utf-8'))


def cl(a, b):
    return abs(a - b) <= 1e-4 * max(1, abs(a))


full = tot = 0
for rec in dev:
    need = X.program_numbers(rec['qa']['program'])
    if not need:
        continue
    tot += 1
    vals = [abs(c['val']) for r in X.build_rows(rec)[1] for c in r['cells']]
    full += all(any(cl(v, x) for x in vals) for v in need)
print(f"表内数字齐全的题: {full}/{tot} = {100*full/tot:.1f}%（上一版 60.4%）")
