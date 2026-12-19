#!/usr/bin/env python3
"""Step 2：Qwen3-4B-Instruct 的 LoRA 微调（只训 answer 部分）。

用法：
  python train_lora.py --n 500 --epochs 1 --out models/lora_smoke   # 冒烟
  python train_lora.py --epochs 2 --out models/lora_finqa           # 全量
训练完自动：保存 adapter → 重新加载 → 生成 2 条样例做自检。
"""
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, default_data_collator)
from peft import LoraConfig, get_peft_model, PeftModel

BASE = os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507")
DATA = Path(os.environ.get("FINQA_OUT_DIR", "train_data")) / "train.jsonl"


class SFT(Dataset):
    def __init__(self, path, tok, n=0, max_len=768):
        self.rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
        if n:
            self.rows = self.rows[:n]
        self.tok = tok
        self.max_len = max_len
        self.feats = [self._enc(r) for r in self.rows]

    def _enc(self, r):
        head = self.tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                            tokenize=False, add_generation_prompt=True)
        p = self.tok(head, add_special_tokens=False)["input_ids"]
        a = self.tok(r["answer"] + self.tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p + a)[: self.max_len]
        labels = [-100] * len(p) + a
        labels = labels[: len(ids)]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return self.feats[i]


def collate(batch, pad_id):
    m = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        k = m - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * k)
        out["labels"].append(b["labels"] + [-100] * k)
        out["attention_mask"].append(b["attention_mask"] + [0] * k)
    return {k: torch.tensor(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--out", default="models/lora_finqa")
    ap.add_argument("--data", default=str(DATA))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = SFT(a.data, tok, a.n, a.max_len)
    print(f"训练样本 {len(ds)}｜最长 {max(len(f['input_ids']) for f in ds.feats)} token", flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.config.use_cache = False
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    total_steps = max(1, int(len(ds) / a.accum * a.epochs))
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=a.accum,
        learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)),
        bf16=True, logging_steps=5, save_strategy="no", report_to=[],
        gradient_checkpointing=True, optim="adamw_torch",
        max_grad_norm=1.0, remove_unused_columns=False,
    )

    t0 = time.time()
    tr = Trainer(model=model, args=args, train_dataset=ds,
                 data_collator=lambda b: collate(b, tok.pad_token_id))
    tr.train()
    el = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\n训练完成 {el:.0f}s｜峰值显存 {peak:.1f} GB", flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    tr.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("adapter 已保存:", a.out, flush=True)

    # 自检：重新加载 + 生成
    del tr, model
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    tuned = PeftModel.from_pretrained(base, a.out).eval()
    for r in ds.rows[:2]:
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt", truncation=True, max_length=768).to("cuda")
        with torch.no_grad():
            out = tuned.generate(**inp, max_new_tokens=48, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        pred = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"\nGOLD : {r['answer']}\nPRED : {pred}")


if __name__ == "__main__":
    main()
