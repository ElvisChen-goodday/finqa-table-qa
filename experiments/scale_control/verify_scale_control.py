#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline verification of the scale / control three-way numbers (stdlib only).

Checks every headline number in experiments/scale_control/README.md and summary.json
directly from the three per-question result files:
  results/qwen3_4b_lora_v2.json                     (baseline, old parser)
  experiments/scale_control/results/control_full_v2.json  (current parser, no scale)
  experiments/scale_control/results/scale_full_v2.json    (current parser + scale, B)

Usage:
  python experiments/scale_control/verify_scale_control.py
  python experiments/scale_control/verify_scale_control.py --dev finqa_dev.json   # also checks buckets
"""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "baseline": ROOT / "results" / "qwen3_4b_lora_v2.json",
    "control": ROOT / "experiments" / "scale_control" / "results" / "control_full_v2.json",
    "scale": ROOT / "experiments" / "scale_control" / "results" / "scale_full_v2.json",
}
SUMMARY = ROOT / "experiments" / "scale_control" / "results" / "summary.json"
SCALE_RE = re.compile(r"\b(thousands?|millions?|billions?)\b", re.I)


def detect_scale(rec):
    for row in (rec.get("table_ori") or rec.get("table") or [])[:2]:
        for c in row:
            if SCALE_RE.search(str(c)):
                return True
    for txt in ((" ".join(rec.get("pre_text") or []))[-250:],
                (" ".join(rec.get("post_text") or []))[:250]):
        if SCALE_RE.search(txt):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="", help="optional path to FinQA dev.json for bucket checks")
    a = ap.parse_args()
    rows = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in FILES.items()}
    R = {k: {r["id"]: r for r in v} for k, v in rows.items()}
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    ids = [r["id"] for r in rows["baseline"]]
    assert len(ids) == 883 and len(set(ids)) == 883
    for k in ("control", "scale"):
        assert set(rows[k][0].keys()) >= {"id", "ok", "ok_tol", "cov_full", "val"}
        assert [r["id"] for r in rows[k]] == ids, f"{k} id/order differs from baseline"
    checks = 0

    def ok(cond, msg):
        nonlocal checks
        assert cond, msg
        checks += 1

    def calc(k):
        rr = R[k]
        n = len(ids)
        s = sum(rr[i]["ok"] for i in ids)
        t = sum(rr[i]["ok_tol"] for i in ids)
        c = sum(rr[i]["cov_full"] for i in ids)
        sc = sum(rr[i]["ok"] for i in ids if rr[i]["cov_full"])
        return dict(strict_n=s, strict_pct=round(100 * s / n, 2), tol_n=t, tol_pct=round(100 * t / n, 2),
                    cov_full=c, cov_pct=round(100 * c / n, 1), cond_strict_pct=round(100 * sc / c, 1),
                    unparsed=sum(rr[i]["val"] is None for i in ids))

    M = {k: calc(k) for k in ("baseline", "control", "scale")}
    for k in M:
        for key, v in M[k].items():
            ok(summary["variants"][k]["metrics"][key] == v, f"{k}.{key}: {v}")
    # headline anchors
    ok(M["baseline"]["strict_pct"] == 61.38 and M["control"]["strict_pct"] == 62.17 and M["scale"]["strict_pct"] == 63.08,
       "headline strict")
    ok(M["baseline"]["strict_n"] == 542 and M["control"]["strict_n"] == 549 and M["scale"]["strict_n"] == 557, "strict counts")
    ok(M["baseline"]["cov_full"] == 716 and M["control"]["cov_full"] == 719 and M["scale"]["cov_full"] == 722, "cov")

    def flips(x, y):
        g = sum(1 for i in ids if R[y][i]["ok"] and not R[x][i]["ok"])
        l = sum(1 for i in ids if R[x][i]["ok"] and not R[y][i]["ok"])
        return g, l

    for name, x, y in (("baseline_to_control", "baseline", "control"),
                       ("control_to_scale", "control", "scale"),
                       ("baseline_to_scale", "baseline", "scale")):
        g, l = flips(x, y)
        ok(summary["flips"][name]["gain"] == g and summary["flips"][name]["loss"] == l and
           summary["flips"][name]["net"] == g - l, f"flips {name}: {g}/{l}")
    ok(flips("control", "scale") == (46, 38), "control->scale flips")
    ok(flips("baseline", "control") == (40, 33), "baseline->control flips")
    ok(flips("baseline", "scale") == (49, 34), "baseline->scale flips")

    if a.dev:
        dev = json.loads(Path(a.dev).read_text(encoding="utf-8"))
        for tok, key in (("const_1000", "const_1000_questions_34"),
                         ("const_1000000", "const_1000000_questions_12"),
                         ("const_100", "const_100_questions_92")):
            tids = [r["id"] for r in dev if tok in r["qa"]["program"]]
            for k in ("baseline", "control", "scale"):
                got = f"{sum(R[k][i]['ok'] for i in tids)}/{len(tids)}"
                ok(summary["buckets_strict"][key][k] == got, f"bucket {key}.{k}: {got}")
        det = [r["id"] for r in dev if detect_scale(r)]
        ok(len(det) == 634, f"scale-detected count {len(det)}")
        for k in ("baseline", "control", "scale"):
            got = f"{sum(R[k][i]['ok'] for i in det)}/{len(det)}"
            ok(summary["buckets_strict"]["scale_detected_tables_634"][k] == got, f"detected.{k}: {got}")

    print(f"OK: {checks} checks passed" + (" (incl. dev buckets)" if a.dev else " (overall metrics only; pass --dev for buckets)"))


if __name__ == "__main__":
    main()
