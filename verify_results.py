#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline verification of every stage's dev-883 result shipped in results/ (stdlib only).

Recomputes strict / tolerant / cov_full / conditional accuracy from the per-question JSONs and
checks them against the constants printed in README.md. Also invokes the scale/control verifier.

Usage:
  python verify_results.py
  python verify_results.py --dev finqa_dev.json    # also checks const_* buckets
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
README = ROOT / "README.md"

# Expected values in README section 1 (dev 883, official strict exe acc).
# cond_both = (ok or ok_tol) / cov_full  (the "conditional accuracy" column in README)
EXPECT = {
    "qwen3_4b_finqa_goldfacts.json": dict(strict=18.80, tol=40.32),
    "qwen3_4b_top5.json": dict(strict=14.72, tol=33.52, cov=606, cond_both=48.2),
    "qwen3_4b_lora_top5.json": dict(strict=53.23, tol=54.47, cov=606, cond_both=75.6),
    "qwen3_4b_lora_top5ft.json": dict(strict=55.83, tol=56.74, cov=645, cond_both=74.4),
    "qwen3_4b_lora_unified8.json": dict(strict=55.38, tol=56.29, cov=665, cond_both=72.6),
    "qwen3_4b_lora_fixed8.json": dict(strict=57.87, tol=58.66, cov=678, cond_both=73.0),
    "qwen3_4b_lora_tonum8.json": dict(strict=59.23, tol=60.02, cov=716, cond_both=71.1),
    "qwen3_4b_lora_v2.json": dict(strict=61.38, tol=62.74, cov=716, cond_both=74.3,
                                  cond_strict=71.9, unparsed=4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="", help="optional path to FinQA dev.json for scale bucket checks")
    a = ap.parse_args()
    checks = 0

    def ok(cond, msg):
        nonlocal checks
        assert cond, msg
        checks += 1

    readme = README.read_text(encoding="utf-8")
    ids_ref = None
    for fname, exp in EXPECT.items():
        path = RESULTS / fname
        ok(path.exists(), f"missing {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        n = len(rows)
        ids = [r["id"] for r in rows]
        ok(n == 883 and len(set(ids)) == 883, f"{fname}: n={n}")
        if ids_ref is None:
            ids_ref = ids
        else:
            ok(ids == ids_ref, f"{fname}: id/order differs from {list(EXPECT)[0]}")
        strict = sum(bool(r.get("ok")) for r in rows)
        tol = sum(bool(r.get("ok_tol")) for r in rows)
        ok(round(100 * strict / n, 2) == exp["strict"], f"{fname}: strict")
        ok(round(100 * tol / n, 2) == exp["tol"], f"{fname}: tol")
        ok(f"{exp['strict']:.2f}%" in readme and f"{exp['tol']:.2f}%" in readme,
           f"{fname}: README numbers")
        if "cov" in exp:
            cov_rows = [r for r in rows if r.get("cov_full")]
            cov = len(cov_rows)
            ok(cov == exp["cov"], f"{fname}: cov {cov}")
            ok(f"{100 * cov / n:.1f}%" in readme, f"{fname}: README cov pct")
            cond_both = sum(1 for r in cov_rows if r.get("ok") or r.get("ok_tol"))
            ok(round(100 * cond_both / cov, 1) == exp["cond_both"], f"{fname}: cond_both")
        if "cond_strict" in exp:
            cov_rows = [r for r in rows if r.get("cov_full")]
            cond_strict = sum(1 for r in cov_rows if r.get("ok"))
            ok(round(100 * cond_strict / len(cov_rows), 1) == exp["cond_strict"],
               f"{fname}: cond_strict")
        if "unparsed" in exp:
            unparsed = sum(r.get("val") is None for r in rows)
            ok(unparsed == exp["unparsed"], f"{fname}: unparsed {unparsed}")

    # README scale-experiment anchor numbers (verified in detail by the scale verifier).
    for s in ("61.38%", "62.17%", "63.08%", "+0.91pp", "11/46", "88.7%"):
        ok(s in readme, f"README missing scale anchor {s}")

    # Delegate the three-way scale/control verifier.
    cmd = [sys.executable, str(ROOT / "experiments" / "scale_control" / "verify_scale_control.py")]
    if a.dev:
        cmd += ["--dev", a.dev]
    out = subprocess.run(cmd, capture_output=True, text=True)
    ok(out.returncode == 0, f"scale verifier failed:\n{out.stdout}\n{out.stderr}")
    print(f"OK: {checks} checks passed (8 result files + README anchors + scale verifier)")
    print("  " + out.stdout.strip())


if __name__ == "__main__":
    main()
