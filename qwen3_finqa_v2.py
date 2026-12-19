#!/usr/bin/env python3
"""Qwen3-4B on FinQA (gold facts) — 宽容执行器版本。

模型常自己发明记号（#0: 637 / #2 = divide(#0,#1) / divide(...)*100），
本版执行器支持：
  · 一行多步（顶层逗号分隔）或多行、`#k: value` / `#k = expr` 定义
  · 数字 —— add/subtract/multiply/divide/exp/greater 函数调用可任意嵌套
  · const_N 常量、% 百分比、`* 100` 之类的中缀运算
最终的"结果"=最后一个可求值步骤的值，round(x,5) 与 exe_ans 严格比较。
"""
import argparse, json, re, sys, time
from pathlib import Path
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DATA = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))
TAG = re.compile(r"<[^>]+>")
FUNCS = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
         "multiply": lambda a, b: a * b, "exp": lambda a, b: a ** b,
         "greater": lambda a, b: 1.0 if a > b else 0.0}


def div(a, b):
    if b == 0:
        raise ZeroDivisionError
    return a / b


FUNCS["divide"] = div
OPS = "|".join(FUNCS)


def gold_value(rec):
    v = rec["qa"].get("exe_ans")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    if s in ("yes", "no"):
        return 1.0 if s == "yes" else 0.0
    return None


def clean(s):
    return re.sub(r"\s+", " ", TAG.sub(" ", str(s))).strip()


# ---------- facts（与 FinQA 模板一致：the {行标签} of {列头} is {值}） ----------
def build_facts(rec):
    rows = rec["table_ori"]
    hdr = rows[0]
    facts = []
    gold_rows = sorted({int(x) for x in (rec["qa"].get("ann_table_rows") or [])})
    for idx in gold_rows:
        if idx == 0 or idx >= len(rows):
            continue
        row = rows[idx]
        label = clean(row[0]).lower()
        for j in range(1, len(row)):
            v = clean(row[j])
            if not v or not re.search(r"\d", v):
                continue
            col = clean(hdr[j]).lower() if j < len(hdr) else f"col{j}"
            facts.append(f"the {label} of {col} is {v}")
    texts = [clean(t) for t in (rec["pre_text"] + rec["post_text"])]
    for idx in sorted({int(x) for x in (rec["qa"].get("ann_text_rows") or [])}):
        if 0 <= idx < len(texts):
            facts.append(texts[idx])
    return facts


# ---------- 宽容执行器 ----------
SEG_OK = re.compile(rf"({OPS})\s*\(|^[\d\.,\s`]+$|^#\w+$|^#\w+\s*[:=]")


def split_segments(text):
    segs, buf, depth = [], "", 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in "\n;":
            segs.append(buf); buf = ""
            depth = 0
            continue
        if ch == "," and depth == 0:
            segs.append(buf); buf = ""
            continue
        buf += ch
    if buf:
        segs.append(buf)
    return segs


def to_py(expr, env):
    s = expr.strip().strip("`")
    s = re.sub(r"[×✕]", "*", s).replace("÷", "/")
    def _ref(m):
        key = m.group(0)
        if key in env:
            return f"({env[key]})"
        k = int(re.sub(r"\D", "", key))
        alt = f"{key[0]}{k-1}" if key[1:2].isalpha() else f"#{k-1}"   # 1-based → 0-based 兜底
        if alt in env:
            return f"({env[alt]})"
        return key
    s = re.sub(r"#([A-Za-z]?\d+)", _ref, s)
    s = re.sub(r"const_m(\d+)", r"(-\1)", s)
    s = re.sub(r"const_(-?\d+)", r"(\1)", s)
    s = s.replace("$", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)   # 只删千分位逗号，保留参数分隔符
    s = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100.0)", s)
    return s


def allowed(py):
    s = re.sub(rf"\b(?:{OPS})\b", "", py)
    return re.fullmatch(r"[\d\.eE\+\-\*/(),\s]*", s) is not None


def evaluate(prog_text):
    env, last, step = {}, None, 0
    for seg in split_segments(prog_text):
        seg = seg.strip().strip(",`")
        if not seg or not SEG_OK.search(seg):
            continue
        m = re.match(r"^(#[A-Za-z]?\d+|\w+)\s*[:=]\s*(.+)$", seg)
        lhs, rhs = (m.group(1), m.group(2)) if m else (None, seg)
        py = to_py(rhs, env)
        if not allowed(py):
            continue
        try:
            val = eval(py, {"__builtins__": {}}, dict(FUNCS))  # noqa: S307
        except Exception:
            continue
        if val is None:
            continue
        val = float(val)
        if lhs:
            env[lhs] = val
        env[f"#{step}"] = val          # 位置语义：第 k 步就是 #k
        step += 1
        last = val
    return last


# ---------- prompt ----------
FEWSHOT = """Example 1
Context:
the 2020 of revenue is 500 ; the 2021 of revenue is 600
Question: what is the percentage change in revenue from 2020 to 2021?
Program: subtract(600, 500), divide(#0, 500), multiply(#1, const_100)

Example 2
Context:
the american express of payments volume is 637 ; the american express of total transactions is 5.0
Question: what is the average payment volume per transaction for american express?
Program: divide(637, 5.0)

"""

PROMPT = """Write a program that answers the question using numbers from the context.

Output format: one line only, no explanation, no code fence.
- Steps are separated by commas, executed in order.
- Each step is op(a, b) with op in {{add, subtract, multiply, divide}}.
- Use #N to refer to the result of step N (0-based). const_N is the constant N.

Context:
{facts}

Question: {q}
Program:"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--n", type=int, default=883)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--out", default="qwen3_4b_finqa_goldfacts.json")
    a = ap.parse_args()

    recs = json.loads(DATA.read_text(encoding="utf-8"))[a.offset:a.offset + a.n]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                               device_map="cuda").eval()

    ok = ok_tol = exec_fail = no_val = skipped = 0
    rows = []
    ckpt = Path(str(a.out) + ".jsonl")
    done = set()
    if ckpt.exists():
        for line in ckpt.open(encoding="utf-8"):
            try:
                r0 = json.loads(line)
                rows.append(r0); done.add(r0["id"])
            except json.JSONDecodeError:
                pass
        ok = sum(1 for r0 in rows if r0.get("ok"))
        ok_tol = sum(1 for r0 in rows if r0.get("ok_tol"))
        print(f"resume: 已有 {len(done)} 条（exe={100*ok/max(len(done),1):.1f}%）", flush=True)
    ck = ckpt.open("a", encoding="utf-8")
    t0 = time.time()
    for k, rec in enumerate(recs, 1):
        if rec["id"] in done:
            continue
        gold = gold_value(rec)
        if gold is None:
            skipped += 1
            continue
        facts = build_facts(rec)
        tail = PROMPT.format(facts="\n".join(facts[:40]), q=rec["qa"]["question"])
        prompt = (FEWSHOT + tail) if a.shots else tail
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt", truncation=True, max_length=3072).to("cuda")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        val = evaluate(reply)
        gold = round(gold, 5)
        good = (val is not None and round(val, 5) == gold)
        tol = val is not None and any(
            abs(round(val, 5) - round(gold * f, 5)) <= 1e-4 * max(1, abs(gold * f))
            for f in (1.0, 100.0, 0.01)) if gold else False
        ok += good
        ok_tol += tol
        if val is None:
            no_val += 1
        elif not good:
            exec_fail += 1
        row = {"id": rec["id"], "q": rec["qa"]["question"], "reply": reply[:300],
                     "val": val, "gold": gold, "gold_prog": rec["qa"]["program"],
                     "ok": good, "ok_tol": bool(tol)}
        rows.append(row)
        ck.write(json.dumps(row, ensure_ascii=False) + "\n"); ck.flush()
        if k % 25 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(recs)}  exe={100*ok/k:.1f}%  unparsed={no_val}  "
                  f"{el:.0f}s  eta {el/k*(len(recs)-k):.0f}s", flush=True)

    n = len(rows)
    print(f"\nmodel={a.model}  gold-facts  n={n}")
    print(f"  Exe Acc（严格，官方口径）= {100*ok/n:.2f}%")
    print(f"  Exe Acc（容忍 ±100 倍百分号约定）= {100*ok_tol/n:.2f}%")
    print(f"  （未解析出数值 {no_val}, 数值不等 {exec_fail}）")
    print("FinQA 论文对照：FinQANet(RoBERTa-large) 全管道 61.24% / 给 gold facts 70.00%")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
