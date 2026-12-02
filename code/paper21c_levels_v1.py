#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""
Paper 21: absolute retrieval levels for every stored system and condition.

    uv run paper21c_levels_v1.py
    uv run paper21c_levels_v1.py --ranks ~/projects/paper21e_store/ranks.npz \
        --out ~/projects/paper21e_results/levels_v1.json

Reads only ranks.npz, the per-query target ranks that paper21c_expand_eval_v2.py
stored (key: system__seed__trained-on__condition__era; rank 1 = best). Trains
nothing, encodes nothing, reads no note text and writes none. Seconds.

For every stored array it computes MRR@10 (reciprocal rank inside the top 10,
zero outside) and recall at 1, 5, 10 and 100. It then summarises each system,
condition and era by role:
    unadapted   the untrained model (dense) or untuned index (BM25), seed None
    matched     trained (or tuned) on the era being retrieved
    mismatched  trained (or tuned) on the other era
    pooled      trained on both eras (all-mpnet-base-v2 only)
as the mean over training seeds with a 95% t interval across seeds. For the
fused systems it also gives, per seed, fused minus BM25 tuned on the same era
and fused minus the dense encoder adapted on the same era, summarised the same
way.

Output: --out (JSON) and a CSV of the summary beside it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228}
METRICS = ("MRR@10", "recall@1", "recall@5", "recall@10", "recall@100")
ERAS = ("mimic3", "mimic4")


def metrics(rank: np.ndarray) -> dict:
    rank = np.asarray(rank, dtype=np.int64)
    if rank.size == 0 or rank.min() < 1:
        raise SystemExit("a stored rank array is empty or holds a rank below 1")
    return {"MRR@10": float(np.where(rank <= 10, 1.0 / rank, 0.0).mean()),
            "recall@1": float((rank <= 1).mean()),
            "recall@5": float((rank <= 5).mean()),
            "recall@10": float((rank <= 10).mean()),
            "recall@100": float((rank <= 100).mean()),
            "n": int(rank.size)}


def summarise(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"n": n, "mean": m}
    sd = float(v.std(ddof=1))
    half = T975[n - 1] * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "t_lo": m - half, "t_hi": m + half,
            "n_pos": int((v > 0).sum()), "n_neg": int((v < 0).sum())}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--ranks", type=Path, default=Path("~/projects/paper21e_store/ranks.npz"))
    p.add_argument("--out", type=Path, default=Path("~/projects/paper21e_results/levels_v1.json"))
    a = p.parse_args()
    src, out = a.ranks.expanduser(), a.out.expanduser()
    if not src.exists():
        raise SystemExit(f"missing {src}")
    z = np.load(src, allow_pickle=False)

    per_key, roles = {}, defaultdict(lambda: defaultdict(dict))
    for key in z.files:
        parts = key.split("__")
        if len(parts) != 5:
            raise SystemExit(f"unexpected key {key!r}: expected system__seed__trained__cond__era")
        system, seed, trained, cond, era = parts
        if era not in ERAS:
            raise SystemExit(f"unexpected era in {key!r}")
        mt = metrics(z[key])
        per_key[key] = mt
        if trained == "unadapted":
            role = "unadapted"
        elif trained == era:
            role = "matched"
        elif trained in ERAS:
            role = "mismatched"
        else:
            role = "pooled"
        roles[(system, cond, era, role)][seed] = mt
    print(f"read {len(z.files):,} rank arrays from {src}")

    summary = {}
    for (system, cond, era, role), by_seed in sorted(roles.items()):
        summary[f"{system}|{cond}|{era}|{role}"] = {
            m: summarise([v[m] for v in by_seed.values()]) for m in METRICS} | {
            "seeds": sorted(by_seed)}

    # fused minus its two components, per seed, matched role only
    contrasts = {}
    for fam in ("mpnet", "e5"):
        hy = f"hybrid_{fam}"
        for cond in sorted({c for (s, c, _, _) in roles if s == hy}):
            for era in ERAS:
                h = roles.get((hy, cond, era, "matched"), {})
                b = roles.get(("bm25", cond, era, "matched"), {})
                d = roles.get((fam, cond, era, "matched"), {})
                seeds = sorted(set(h) & set(b) & set(d))
                if len(seeds) < 2:
                    continue
                for m in METRICS:
                    contrasts[f"{hy}|{cond}|{era}|fused-minus-bm25|{m}"] = summarise(
                        [h[s][m] - b[s][m] for s in seeds])
                    contrasts[f"{hy}|{cond}|{era}|fused-minus-dense|{m}"] = summarise(
                        [h[s][m] - d[s][m] for s in seeds])

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": str(src), "per_key": per_key, "summary": summary,
                               "fused_contrasts": contrasts}, indent=1))
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "condition", "era", "role", "metric", "n_seeds", "mean", "t_lo", "t_hi"])
        for k, v in summary.items():
            system, cond, era, role = k.split("|")
            for m in METRICS:
                s = v[m]
                w.writerow([system, cond, era, role, m, s["n"], f"{s['mean']:.4f}",
                            f"{s['t_lo']:.4f}" if "t_lo" in s else "", f"{s['t_hi']:.4f}" if "t_hi" in s else ""])

    print("\nFUSED SYSTEMS, own-era pools, MRR@10 and recall@10 (mean over seeds)")
    for fam in ("mpnet", "e5"):
        for era in ERAS:
            for role in ("unadapted", "mismatched", "matched"):
                k = f"hybrid_{fam}|prim_own|{era}|{role}"
                if k in summary:
                    s = summary[k]
                    print(f"  hybrid_{fam:5s} {era} {role:10s} MRR@10 {s['MRR@10']['mean']:.4f}  "
                          f"recall@10 {s['recall@10']['mean']:.4f}")
    for k, v in contrasts.items():
        if "|prim_own|" in k and (k.endswith("|MRR@10") or k.endswith("|recall@10")):
            print(f"  {k:62s} {v['mean']:+.4f} [{v['t_lo']:+.4f}, {v['t_hi']:+.4f}] "
                  f"{v['n_pos']}/{v['n_neg']}")
    print(f"\nwrote {out} and {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
