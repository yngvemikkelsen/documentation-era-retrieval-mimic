#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_seeds_v1.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (none). Computation unchanged. One option added: --scrubbed reads the
placeholder-removed cells.

Between-run variation of the asymmetry D, across training seeds.

    uv run paper21c_seeds_v2.py \
        --runs 42=~/projects/paper21c_v8,43=~/projects/paper21c_v8_seed43,... \
        --clustered-dir ~/projects/paper21c_seeds_results \
        --out ~/projects/paper21c_seeds_results/seeds_summary.json

Seconds. Reads stored cells only. No GPU, no training, no pair rebuild.
Writes only --out and a CSV next to it.

WHAT IT ANSWERS
---------------
Every interval in the manuscript resamples queries or patients. None of them
carries variation between training runs. This script takes the same two
contrastive cells trained under several training seeds, all scored on the SAME
1,000 queries per era, and reports how much d(earlier), d(later), D and I move
from run to run.

    d(e) = own-era adapted - cross-era adapted, on era e records
    D    = d(earlier) - d(later)       the asymmetry
    I    = d(earlier) + d(later)       the interaction

The arithmetic is the arithmetic of paper21c_asym_v1.py and
paper21c_interaction_v1.py: means of per-query differences. Only the summary
across runs is new.

WHAT IS REPORTED, PER DOSE AND METRIC
-------------------------------------
  per run:      the point estimate from that run
  across runs:  n, mean, SD, 95% t-interval for the mean (n - 1 df),
                minimum, maximum, number positive,
                exact two-sided sign test on the sign of the run estimates

With six runs all of one sign the sign test gives p = 0.031. With five it can
give no less than 0.0625. The t-interval assumes the run estimates are roughly
normal; with n = 6 that is an assumption, not a check, so the sign test and the
range are reported beside it.

If --clustered-dir is given, the patient-clustered interval on D at the top
dose is read from each run's paper21c_robust_v2.py output and listed per run.

INTEGRITY CHECKS (any failure stops the script)
-----------------------------------------------
  * both cells present in every run, not partial, not collapsed, every
    requested checkpoint present
  * model, restriction, pool, split seed and scrub flag identical across runs
  * training seeds all different
  * query fingerprints identical across every run and cell, per era
  * the unadapted step-0 vectors identical across runs, per era: the baseline
    involves no training, so any difference means the runs did not score the
    same documents the same way
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

KS = (1, 3, 5, 10)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}


def load_cell(path: Path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"].item()))
    rr: dict[int, dict[str, np.ndarray]] = {}
    for k in z.files:
        if not k.startswith("rr__"):
            continue
        _, s, e = k.split("__")
        rr.setdefault(int(s), {})[e] = np.asarray(z[k], np.float64)
    return meta, rr


def hit_at(x, k: int) -> np.ndarray:
    return (np.asarray(x, np.float64) >= (1.0 / k) - 1e-6).astype(np.float64)


def sign_p(values) -> tuple[int, int, float]:
    """Exact two-sided sign test. Zeros are ties and are dropped."""
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    n = pos + neg
    if n == 0:
        return pos, neg, float("nan")
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return pos, neg, min(1.0, 2 * tail)


def summarise(values) -> dict:
    v = np.asarray(values, np.float64)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    t = T975.get(n - 1)
    half = t * sd / math.sqrt(n) if (t and n > 1) else float("nan")
    pos, neg, p = sign_p(v)
    return {"n": n, "mean": m, "sd": sd, "t_lo": m - half, "t_hi": m + half,
            "min": float(v.min()), "max": float(v.max()),
            "n_pos": pos, "n_neg": neg, "sign_p": p}


def main() -> int:
    p = argparse.ArgumentParser(description="Across-seed summary of D")
    p.add_argument("--runs", required=True,
                   help="comma-separated train_seed=workdir pairs")
    p.add_argument("--eras", default="mimic3,mimic4",
                   help="earlier,later; D = d(first) - d(second)")
    p.add_argument("--objective", default="contrastive")
    p.add_argument("--checkpoints", default="250,500,1000,2500")
    p.add_argument("--clustered-dir", type=Path, default=None,
                   help="folder holding seed<S>_robust.json from paper21c_robust_v2.py")
    p.add_argument("--scrubbed", action="store_true",
                   help="v2: read the placeholder-removed cells (<name>_scrubbed.npz)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    eras = [e.strip() for e in a.eras.split(",") if e.strip()]
    if len(eras) != 2:
        raise SystemExit("--eras needs exactly two")
    e0, e1 = eras
    want = sorted(int(x) for x in a.checkpoints.split(",") if x.strip())

    runs: list[tuple[int, Path]] = []
    for item in a.runs.split(","):
        item = item.strip()
        if not item:
            continue
        s, w = item.split("=", 1)
        runs.append((int(s), Path(w).expanduser()))
    if len({s for s, _ in runs}) != len(runs):
        raise SystemExit("two runs share a training seed")
    if len(runs) < 2:
        raise SystemExit("need at least two runs")

    # ---- load and check every cell -----------------------------------------
    data: dict[int, dict[str, tuple[dict, dict]]] = {}
    ref_cfg, ref_hash, ref_base = None, None, None
    print("=" * 100)
    print("INTEGRITY")
    print("=" * 100)
    for seed, wd in runs:
        data[seed] = {}
        for e in eras:
            f = wd / f"cell_{a.objective}_{e}{'_scrubbed' if a.scrubbed else ''}.npz"
            if not f.exists():
                raise SystemExit(f"missing {f}")
            meta, rr = load_cell(f)
            if meta.get("partial"):
                raise SystemExit(f"{f} is partial: the run did not finish")
            if meta.get("collapsed_at_step"):
                raise SystemExit(f"{f} collapsed at step {meta['collapsed_at_step']}; "
                                 "a collapsed run must not enter the summary")
            missing = [s for s in want if s not in rr]
            if missing:
                raise SystemExit(f"{f} lacks checkpoints {missing}")
            ts = meta.get("train_seed", meta.get("seed"))
            if ts != seed:
                raise SystemExit(f"{f} records train_seed {ts}, but --runs says {seed}")
            cfg = {k: meta.get(k) for k in
                   ("model", "mimic4_min_year", "pool", "seed", "scrub_deid")}
            cfg["scrub_deid"] = bool(cfg["scrub_deid"])
            if ref_cfg is None:
                ref_cfg = cfg
            elif cfg != ref_cfg:
                raise SystemExit(f"{f} configuration {cfg} differs from {ref_cfg}")
            data[seed][e] = (meta, rr)
        hashes = {e: {data[seed][c][0].get("qhashes", {}).get(e) for c in eras}
                  for e in eras}
        for e in eras:
            if len(hashes[e]) != 1 or None in hashes[e]:
                raise SystemExit(f"run {seed}: query hashes for {e} are {hashes[e]}")
        h = {e: next(iter(hashes[e])) for e in eras}
        if ref_hash is None:
            ref_hash = h
        elif h != ref_hash:
            raise SystemExit(f"run {seed}: query hashes {h} differ from {ref_hash}; "
                             "the runs did not score the same queries")
        base = {e: data[seed][e][1][0][e] for e in eras}
        if ref_base is None:
            ref_base = base
        else:
            for e in eras:
                mx = float(np.max(np.abs(base[e] - ref_base[e])))
                if mx > 1e-6:
                    raise SystemExit(f"run {seed}: unadapted step-0 ranks on {e} differ "
                                     f"from the first run by {mx:.6f}")
        print(f"  train seed {seed:>4}  {wd}  sample seed "
              f"{data[seed][e0][0].get('sample_seed', seed)}  OK")
    print(f"  configuration {ref_cfg}")
    print(f"  query hashes {ref_hash}, identical in every run")
    print("  unadapted baseline identical in every run")

    # ---- per-run estimates --------------------------------------------------
    metrics = [("MRR", None), *[(f"recall@{k}", k) for k in KS]]
    per: dict[str, dict[int, dict[str, float]]] = {}
    for name, k in metrics:
        for s in want:
            key = f"{name}|{s}"
            per[key] = {}
            for seed, _ in runs:
                def v(cell_era, rec_era):
                    x = data[seed][cell_era][1][s][rec_era]
                    return x if k is None else hit_at(x, k)
                de = (v(e0, e0) - v(e1, e0)).mean()
                dl = (v(e1, e1) - v(e0, e1)).mean()
                per[key][seed] = {"d_earlier": float(de), "d_later": float(dl),
                                  "D": float(de - dl), "I": float(de + dl)}

    # ---- clustered D per run, if available ----------------------------------
    clustered: dict[int, dict] = {}
    if a.clustered_dir:
        for seed, _ in runs:
            f = a.clustered_dir / f"seed{seed}_robust.json"
            if f.exists():
                j = json.loads(f.read_text())
                clustered[seed] = {m: j.get(f"D|{m}", {}).get("patient")
                                   for m in ("MRR", "recall@10")}

    # ---- summary ------------------------------------------------------------
    out: dict = {"runs": {str(s): str(w) for s, w in runs}, "config": ref_cfg,
                 "query_hashes": ref_hash, "per_run": per, "summary": {},
                 "clustered_D_top_dose": {str(k): v for k, v in clustered.items()}}
    seeds = [s for s, _ in runs]
    for name, _ in metrics:
        print("\n" + "=" * 100)
        print(f"{name}")
        print("=" * 100)
        print("  dose  quantity      " + "".join(f"{s:>9}" for s in seeds)
              + "      mean      SD   95% t-interval       range        +/-  sign p")
        for s in want:
            key = f"{name}|{s}"
            for q in ("d_earlier", "d_later", "D", "I"):
                vals = [per[key][sd][q] for sd in seeds]
                sm = summarise(vals)
                out["summary"].setdefault(key, {})[q] = sm
                print(f"  {s:>5}  {q:<12}" + "".join(f"{x:>+9.4f}" for x in vals)
                      + f"  {sm['mean']:>+8.4f} {sm['sd']:>7.4f}"
                      f"  [{sm['t_lo']:+.4f},{sm['t_hi']:+.4f}]"
                      f"  [{sm['min']:+.4f},{sm['max']:+.4f}]"
                      f"  {sm['n_pos']}/{sm['n_neg']}  {sm['sign_p']:.3f}")
            print()

    if clustered:
        top = want[-1]
        print("=" * 100)
        print(f"PATIENT-CLUSTERED D PER RUN, step {top:,} (from paper21c_robust_v2.py)")
        print("=" * 100)
        for seed in seeds:
            c = clustered.get(seed)
            if not c:
                print(f"  {seed:>4}  not available")
                continue
            row = f"  {seed:>4}"
            for m in ("MRR", "recall@10"):
                t = c.get(m)
                row += (f"   {m} {t[0]:+.4f} [{t[1]:+.4f},{t[2]:+.4f}]" if t
                        else f"   {m} n/a")
            print(row)

    print("\n" + "=" * 100)
    print("READING IT")
    print("=" * 100)
    print("""
  The primary rows are D at the top dose, in MRR and at recall@10, because those
  are the two the manuscript's directional claim rests on.

  'sign p' tests only whether the runs agree in sign. Six runs of one sign give
  p = 0.031. It says nothing about size.

  The t-interval is the between-run interval for the mean of D across runs. It
  is not the same quantity as the query- or patient-level intervals already in
  the manuscript, which hold the trained model fixed. Report both, and say which
  is which.

  A run that collapsed is not in this table. The run script replaced it with the
  next seed and logged it; that count belongs in the Methods.
""")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=float))
    csv_path = a.out.with_suffix(".csv")
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "dose", "quantity", *[f"seed{s}" for s in seeds],
                    "n", "mean", "sd", "t_lo", "t_hi", "min", "max",
                    "n_pos", "n_neg", "sign_p"])
        for name, _ in metrics:
            for s in want:
                key = f"{name}|{s}"
                for q in ("d_earlier", "d_later", "D", "I"):
                    sm = out["summary"][key][q]
                    w.writerow([name, s, q, *[per[key][sd][q] for sd in seeds],
                                sm["n"], sm["mean"], sm["sd"], sm["t_lo"], sm["t_hi"],
                                sm["min"], sm["max"], sm["n_pos"], sm["n_neg"],
                                sm["sign_p"]])
    print(f"wrote {a.out}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
