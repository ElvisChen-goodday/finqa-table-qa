#!/usr/bin/env python3
"""阶段2：Qwen3-4B 只在"已核验候选数量"里选算子与组合（取数由检索层完成）。

输入：extract_eval/candidates_883.json（A1..A10，每个值都已核验存在于表格/正文）
输出：模型给 `subtract(A1, A2), divide(#0, A2), multiply(#1, const_100)`
判分：把 A_k 换成数值后走与 v2 相同的宽容执行器；严格 + 容忍 ±100 两个口径。
"""
import argparse, json, re, time
from pathlib import Path
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import qwen3_finqa_v2 as V2

CAND = Path(os.environ.get("FINQA_EXTRACT_DIR", "extract_eval")) / "candidates_883.json"

FEWSHOT = """Example 1
Quantities:
A1 = 500      [table | revenue | 2020]
A2 = 600      [table | revenue | 2021]
Question: what is the percentage change in revenue from 2020 to 2021?
Program: subtract(A2, A1), divide(#0, A1), multiply(#1, const_100)

Example 2
Quantities:
A1 = 637      [table | american express | payments volume]
A2 = 5.0      [table | american express | total transactions]
Question: what is the average payment volume per transaction for american express?
Program: divide(A1, A2)

"""

PROMPT = """Answer the question with a program that uses ONLY the verified quantities below.
Rules:
- Output one line, no explanation, no code fence.
- Reference a quantity by its id (A1, A2, ...). Never write a number that is not an id or const_N.
- Steps are separated by commas, executed in order: op(x, y) with op in {{add, subtract, multiply, divide}}.
- #N refers to the result of step N (0-based). const_N is the constant N.
- If the question asks for a percentage, multiply by const_100 at the end.

Quantities:
{cands}

Question: {q}
Program:"""


def render_cands(cands):
    lines = []
    for c in cands:
        tag = "table" if c["kind"] == "table" else "text"
        lines.append(f"{c['aid']} = {c['val']:g}   [{tag} | {c['ctx']}]")
    return "\n".join(lines) if lines else "(no verified quantity found)"


def substitute(prog, cands):
    """A_k → 数值；返回 (新程序, 用到的 aid 列表)"""
    amap = {c["aid"]: c for c in cands}
    used = []

    def rep(m):
        k = m.group(0)
        if k in amap:
            used.append(k)
            return f"({amap[k]['val']})"
        return k

    return re.sub(r"\bA\d+\b", rep, prog), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--n", type=int, default=883)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--out", default="qwen3_4b_finqa_v4_cands.json")
    ap.add_argument("--cand", default=str(CAND))
    ap.add_argument("--adapter", default="")
    a = ap.parse_args()

    recs = json.loads(Path(a.cand).read_text(encoding="utf-8"))[:a.n]
    dev = {r["id"]: r for r in json.loads(
        Path(os.environ.get("FINQA_DEV", "finqa_dev.json")).read_text(encoding="utf-8"))}
    print(f"题目 {len(recs)}", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                               device_map="cuda").eval()
    if a.adapter:
        from peft import PeftModel
        mdl = PeftModel.from_pretrained(mdl, a.adapter).eval()
        print("已加载 LoRA adapter:", a.adapter, flush=True)

    ckpt = Path(str(a.out) + ".jsonl")
    rows, done = [], set()
    if ckpt.exists():
        for line in ckpt.open(encoding="utf-8"):
            try:
                r0 = json.loads(line); rows.append(r0); done.add(r0["id"])
            except json.JSONDecodeError:
                pass
        print(f"resume: 已有 {len(done)}", flush=True)
    ck = ckpt.open("a", encoding="utf-8")

    ok = ok_tol = cov_full = cov_full_ok = no_val = 0
    t0 = time.time()
    for k, rec in enumerate(recs, 1):
        if rec["id"] in done:
            continue
        gold = V2.gold_value(dev[rec["id"]])
        if gold is None:
            continue
        cands = rec["cands"]
        prompt = FEWSHOT + PROMPT.format(cands=render_cands(cands), q=rec["q"])
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt", truncation=True, max_length=3072).to("cuda")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        prog, used = substitute(reply, cands)
        val = V2.evaluate(prog)
        gold = round(gold, 5)
        good = val is not None and round(val, 5) == gold
        tol = val is not None and bool(gold) and any(
            abs(round(val, 5) - round(gold * f, 5)) <= 1e-4 * max(1, abs(gold * f))
            for f in (1.0, 100.0, 0.01))
        full = bool(rec["need"]) and all(
            any(abs(v - c["val"]) <= 1e-4 * max(1.0, abs(v)) for c in cands)
            for v in rec["need"])
        ok += good; ok_tol += tol; no_val += (val is None)
        if full:
            cov_full += 1
            cov_full_ok += (good or tol)
        row = {"id": rec["id"], "q": rec["q"], "reply": reply[:300], "prog": prog[:300],
               "used": used, "val": val, "gold": gold, "ok": good, "ok_tol": tol,
               "cov_full": full, "ncand": len(cands)}
        rows.append(row)
        ck.write(json.dumps(row, ensure_ascii=False) + "\n"); ck.flush()
        if k % 25 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(recs)} exe={100*ok/k:.1f}% tol={100*ok_tol/k:.1f}% "
                  f"unparsed={no_val} {el:.0f}s eta {el/k*(len(recs)-k):.0f}s", flush=True)

    n = len(rows)
    print(f"\nmodel={a.model}  候选约束版  n={n}")
    print(f"  Exe Acc（严格）= {100*ok/n:.2f}%")
    print(f"  Exe Acc（容忍 ±100）= {100*ok_tol/n:.2f}%")
    print(f"  候选齐全的题 {cov_full}（{100*cov_full/n:.1f}%），其中命中 {100*cov_full_ok/max(cov_full,1):.1f}%")
    print(f"  未解析 {no_val}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
