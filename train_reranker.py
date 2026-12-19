#!/usr/bin/env python3
"""全参微调 Qwen3-Reranker-0.6B（FinQA cell 选择）。

score = logit("yes") − logit("no")，BCEWithLogitsLoss（不是回归，别用 MSE）。
用法：python train_reranker.py --epochs 2 --out models/qwen3_reranker_unified
"""
import argparse, json, os, time, math
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("RERANK_BASE", "models/Qwen3-Reranker-0.6B")
PAIRS = Path(os.environ.get("FINQA_OUT_DIR", "train_data")) / "reranker_pairs.jsonl"
INSTRUCT = "Given a financial question, retrieve the table cell that answers it"
YES, NO = 9693, 2152

TEMPLATE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
    "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class Pairs(Dataset):
    def __init__(self, path, tok, max_len=512):
        rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
        self.items = []
        self.max_len = max_len
        t0 = time.time()
        for r in rows:
            text = TEMPLATE.format(ins=INSTRUCT, q=r["q"], d=r["doc"])
            ids = tok(text, add_special_tokens=False, truncation=True,
                      max_length=max_len)["input_ids"]
            self.items.append((ids, int(r["label"])))
        print(f"tokenize {len(self.items)} 条 {time.time()-t0:.0f}s", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    m = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    am = torch.zeros((len(batch), m), dtype=torch.long)
    for k, (x, _) in enumerate(batch):
        ids[k, :len(x)] = torch.tensor(x)
        am[k, :len(x)] = 1
    labels = torch.tensor([y for _, y in batch], dtype=torch.float)
    return ids, am, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", default="models/qwen3_reranker_unified")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--pairs", default=str(PAIRS))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    ds = Pairs(a.pairs, tok, a.max_len)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=0,
                    collate_fn=lambda b: collate(b, tok.pad_token_id or tok.eos_token_id))
    total = math.ceil(len(dl) * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total,
                                                pct_start=0.05)

    t0, step, run = time.time(), 0, []
    model.train()
    for ep in range(int(math.ceil(a.epochs))):
        for ids, am, y in dl:
            ids, am, y = ids.cuda(), am.cuda(), y.cuda()
            out = model(input_ids=ids, attention_mask=am)
            last = am.sum(1) - 1
            logits = out.logits[torch.arange(ids.size(0)), last]
            score = logits[:, YES] - logits[:, NO]
            loss = F.binary_cross_entropy_with_logits(score.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1; run.append(loss.item())
            if step % 50 == 0:
                el = time.time() - t0
                p = 100 * sum(1 for _, yy in ds.items if yy == 1) / len(ds)
                print(f"  [{step}/{total}] ep{ep} loss={sum(run[-50:])/50:.4f} "
                      f"pos_frac={p:.0f}% {el:.0f}s eta {el/step*(total-step):.0f}s", flush=True)

    print(f"\n训练完成 {step} 步，用时 {time.time()-t0:.0f}s，峰值显存 "
          f"{torch.cuda.max_memory_allocated()/1024**3:.1f} GB", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
