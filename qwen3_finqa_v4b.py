#!/usr/bin/env python3
"""v4 的批量解码版：同一套候选约束 prompt，一次喂 batch 条，提升 GPU 利用率。

- left padding（decoder-only 批量生成的正确做法）
- 贪心解码，结果与 batch=1 一致（仅在极端并列时可能有数值级差异）
- 逐条落盘 + 断点续跑
用法：python qwen3_finqa_v4b.py --n 883 --batch 12
"""
import argparse, json, time
from pathlib import Path
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import qwen3_finqa_v2 as V2
import qwen3_finqa_v4 as V4

CAND = V4.CAND
DEV = Path(os.environ.get("FINQA_DEV", "finqa_dev.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--n", type=int, default=883)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--out", default="qwen3_4b_finqa_v4b.json")
    a = ap.parse_args()

    recs = json.loads(CAND.read_text(encoding="utf-8"))[:a.n]
    dev = {r["id"]: r for r in json.loads(DEV.read_text(encoding="utf-8"))}

    ckpt = Path(str(a.out) + ".jsonl")
    rows, done = [], set()
    if ckpt.exists():
        for line in ckpt.open(encoding="utf-8"):
            try:
                r0 = json.loads(line); rows.append(r0); done.add(r0["id"])
            except json.JSONDecodeError:
                pass
        print(f"resume: 已有 {len(done)}", flush=True)

    todo = [r for r in recs if r["id"] not in done and V2.gold_value(dev[r["id"]]) is not None]
    print(f"待跑 {len(todo)} / 总 {len(recs)}｜batch={a.batch}", flush=True)
    if not todo:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                               device_map="cuda").eval()

    ck = ckpt.open("a", encoding="utf-8")
    t0 = time.time()
    ntok = 0
    for start in range(0, len(todo), a.batch):
        chunk = todo[start:start + a.batch]
        prompts = [V4.FEWSHOT + V4.PROMPT.format(cands=V4.render_cands(r["cands"]), q=r["q"])
                   for r in chunk]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=3072).to("cuda")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        gen = out[:, inp["input_ids"].shape[1]:]
        ntok += int((gen != tok.pad_token_id).sum())
        replies = tok.batch_decode(gen, skip_special_tokens=True)

        for rec, reply in zip(chunk, replies):
            gold = round(V2.gold_value(dev[rec["id"]]), 5)
            prog, used = V4.substitute(reply, rec["cands"])
            val = V2.evaluate(prog)
            good = val is not None and round(val, 5) == gold
            tol = val is not None and bool(gold) and any(
                abs(round(val, 5) - round(gold * f, 5)) <= 1e-4 * max(1, abs(gold * f))
                for f in (1.0, 100.0, 0.01))
            full = bool(rec["need"]) and all(
                any(abs(v - c["val"]) <= 1e-4 * max(1.0, abs(v)) for c in rec["cands"])
                for v in rec["need"])
            row = {"id": rec["id"], "q": rec["q"], "reply": reply[:300], "prog": prog[:300],
                   "used": used, "val": val, "gold": gold, "ok": good, "ok_tol": tol,
                   "cov_full": full, "ncand": len(rec["cands"])}
            rows.append(row)
            ck.write(json.dumps(row, ensure_ascii=False) + "\n")
        ck.flush()

        k = start + len(chunk)
        el = time.time() - t0
        ok = sum(r["ok"] for r in rows); tol = sum(r["ok_tol"] for r in rows)
        print(f"  {k}/{len(todo)}  exe={100*ok/len(rows):.1f}% tol={100*tol/len(rows):.1f}%  "
              f"{el:.0f}s  {ntok/el:.0f} tok/s  eta {el/k*(len(todo)-k):.0f}s", flush=True)

    n = len(rows)
    ok = sum(r["ok"] for r in rows); tol = sum(r["ok_tol"] for r in rows)
    cf = [r for r in rows if r["cov_full"]]
    print(f"\nmodel={a.model}  候选约束版(batch={a.batch})  n={n}")
    print(f"  Exe Acc（严格）= {100*ok/n:.2f}%")
    print(f"  Exe Acc（容忍 ±100）= {100*tol/n:.2f}%")
    print(f"  候选齐全 {len(cf)} 题（{100*len(cf)/n:.1f}%），其中命中 {100*sum(1 for r in cf if r['ok_tol'])/max(len(cf),1):.1f}%")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
