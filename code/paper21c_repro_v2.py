#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""
Paper 21: how far does a retrained cell move from the cell it replaces?

    uv run paper21c_repro_v2.py --old <cell.npz> --new <cell.npz> [--json out.json]

Seconds. Compares two cell files at every checkpoint and era they share.

VERSION 2 — WHAT CHANGED FROM v1
  1. Every package pinned (header).
  2. For each shared array it also prints the mean reciprocal rank of both cells
     and their difference, so a failed bit-identity check shows its size.
  3. It compares the training-sample SHA-1 lists when both cells store them
     (v7 and v8 cells). A different training sample is a data problem, not
     run-to-run variation, and gets its own exit code.
  4. --json writes the comparison for the record.
  On the Apple GPU two runs with the same code, software and seeds are not
  bit-identical (Paper 21 diagnostic, 25 Nov 2026), so exit 3 is expected there.
  The calling script logs it; exits 2 and 5 stop a run.

Exit codes:
    0  identical: every shared array equal, bit for bit
    2  the query fingerprints differ (different queries: not comparable)
    3  same queries and training sample, but at least one per-query rank differs
    4  nothing to compare (no shared checkpoint)
    5  same queries, but the training samples differ
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(path: Path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"].item()))
    rr = {}
    for k in z.files:
        if k.startswith("rr__"):
            _, s, e = k.split("__")
            rr[(int(s), e)] = z[k]
    sha = [str(x) for x in z["train_sha1"]] if "train_sha1" in z.files else None
    return meta, rr, sha


def main() -> int:
    p = argparse.ArgumentParser(description="Cell reproduction check (v2)")
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    for f in (a.old, a.new):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    mo, ro, so = load(a.old)
    mn, rn, sn = load(a.new)
    rec = {"old": str(a.old), "new": str(a.new), "arrays": []}

    def done(rc, msg):
        print(msg)
        rec.update(exit=rc, verdict=msg)
        if a.json:
            a.json.write_text(json.dumps(rec, indent=1))
        return rc

    if mo.get("qhashes") != mn.get("qhashes"):
        return done(2, f"QUERY FINGERPRINTS DIFFER: old {mo.get('qhashes')} "
                       f"new {mn.get('qhashes')}")
    if so is not None and sn is not None:
        same_s = so == sn
        rec["train_sample"] = "identical" if same_s else "DIFFERENT"
        print(f"  training sample ({len(sn):,} notes): "
              f"{'identical' if same_s else 'DIFFERENT'}")
        if not same_s:
            return done(5, "TRAINING SAMPLES DIFFER: not run-to-run variation")
    else:
        rec["train_sample"] = "not stored in both cells"
        print("  training sample: not stored in both cells, not compared")
    shared = sorted(set(ro) & set(rn))
    if not shared:
        return done(4, "no shared checkpoint and era")
    bad = 0
    for key in shared:
        x, y = np.asarray(ro[key], float), np.asarray(rn[key], float)
        same = x.shape == y.shape and np.array_equal(x, y)
        nd = int(np.sum(x != y)) if x.shape == y.shape else -1
        md = float(np.max(np.abs(x - y))) if x.shape == y.shape else float("nan")
        mx, my = float(x.mean()), float(y.mean())
        print(f"  step {key[0]:>5}  {key[1]:<20} {'identical' if same else 'DIFFERENT'}"
              f"  MRR old {mx:.4f} new {my:.4f} diff {my - mx:+.4f}"
              f"{'' if same else f'  ({nd} queries, max |diff| {md:.6f})'}")
        rec["arrays"].append({"step": key[0], "era": key[1], "identical": same,
                              "n_differ": nd, "max_abs_diff": md,
                              "mrr_old": mx, "mrr_new": my})
        bad += 0 if same else 1
    if bad:
        return done(3, f"REPRODUCTION FAILED: {bad} of {len(shared)} arrays differ")
    return done(0, f"REPRODUCED: all {len(shared)} arrays identical")


if __name__ == "__main__":
    sys.exit(main())
