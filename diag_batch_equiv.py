#!/usr/bin/env python3
"""诊断：为什么 batch=12 的输出和 batch=1 不同（15% 一致）。

对比三种解码方式在同一批 prompt 上的输出：
  A) batch=1 逐条
  B) batch 左填充（当前做法，不显式给 position_ids）
  C) batch 左填充 + 显式 position_ids = attention_mask.cumsum(-1)-1
"""
import json, os
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import qwen3_finqa_v4 as V4

MODEL = os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507")
cands = json.loads(V4.CAND.read_text(encoding="utf-8"))[:8]
prompts = [V4.FEWSHOT + V4.PROMPT.format(cands=V4.render_cands(c["cands"]), q=c["q"])
           for c in cands]

tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                           device_map="cuda").eval()

# A) 逐条
singles = []
for p in prompts:
    inp = tok(p, return_tensors="pt", truncation=True, max_length=3072).to("cuda")
    with torch.no_grad():
        out = mdl.generate(**inp, max_new_tokens=80, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    singles.append(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip())

# B) 左填充批量（当前做法）
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to("cuda")
with torch.no_grad():
    out = mdl.generate(**inp, max_new_tokens=80, do_sample=False,
                       pad_token_id=tok.pad_token_id)
batch_plain = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

# C) 左填充 + 显式 position_ids
pos = inp["attention_mask"].long().cumsum(-1) - 1
pos.masked_fill_(inp["attention_mask"] == 0, 1)
with torch.no_grad():
    out = mdl(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
ctx = None
with torch.no_grad():
    gen = mdl.generate(**inp, max_new_tokens=80, do_sample=False,
                       pad_token_id=tok.pad_token_id, position_ids=pos)
batch_pos = tok.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

eq_b = sum(1 for s, b in zip(singles, batch_plain) if s.strip() == b.strip())
eq_c = sum(1 for s, b in zip(singles, batch_pos) if s.strip() == b.strip())
print(f"prompt 长度: {[int(m.sum()) for m in inp['attention_mask']]}")
print(f"B) 左填充无 position_ids：与逐条一致 {eq_b}/{len(prompts)}")
print(f"C) 左填充 + position_ids：与逐条一致 {eq_c}/{len(prompts)}")
for i, (s, b, c) in enumerate(zip(singles, batch_plain, batch_pos)):
    print(f"--- q{i}\n  single : {s[:90]!r}\n  batchB : {b[:90]!r}\n  batchC : {c[:90]!r}")
