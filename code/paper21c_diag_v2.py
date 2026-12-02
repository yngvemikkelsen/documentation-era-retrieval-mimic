#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1",
#     "python-dateutil==4.0.0", "tzdata==2026.6", "scipy==1.18.1",
#     "snowballstemmer==3.1.1"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_diag_v1.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (paper21c_bm25tune_v2, paper21c_crossover_v8, paper21c_robust_v3). Computation unchanged.

Paper 21: exploratory diagnostics of the matched-era shortfall d, per query.

    uv run paper21c_diag_v2.py --two-site ~/projects/paper9/two_site.py \
        --out ~/projects/paper21c_diag_v1.json

About 5-10 minutes, CPU only. Reads notes.parquet, cohort.csv and the stored
contrastive cells of the six training runs. Trains nothing. Writes --out (JSON)
and a CSV of the tables beside it. Prints no note text and writes none.

WHAT IT ASKS
------------
Is the backward shortfall concentrated in particular kinds of query or target,
and does the asymmetry D survive when the two eras are compared on the same mix
of those kinds? Exploratory: it can show where the shortfall sits, not why.

OUTCOME
-------
Per query q of era e, at the top dose:
    d_q = score(encoder adapted on e) - score(encoder adapted on the other era)
for MRR@10 and recall@10, averaged over the six training runs (the queries are
identical in every run, so the average removes training-run noise per query).
Seed 42 alone is also kept in the JSON.

FEATURES (computed per query, from the text actually scored)
-------------------------------------------------------------
  target_words     words in the target after the query sentences were removed
  query_words      words in the query
  overlap          share of the query's distinct words that occur in the target
  bm25_rank        untuned BM25 (k1 1.5, b 0.75): rank 1 / rank 2-10 / beyond 10,
                   recomputed with paper21c_robust_v2.bm25_rr on the same queries
  headings_per_kw  heading-like lines ("Word words:") per 1,000 target words
  deid_per_kw      de-identification markers per 1,000 target words
                   ([** **] in MIMIC-III, ___ in MIMIC-IV-Note)
  other_era_oov    share of target word tokens whose word occurs in fewer than
                   two held-out notes of the OTHER era: how foreign the target's
                   vocabulary is to the notes the mismatched encoder trained from

ANALYSES
--------
A  Within each era: d by tertile of each feature (bm25_rank by its three
   classes), patient-clustered 95% intervals, and the Spearman correlation
   between feature and d_q with a patient-clustered interval.
B  Across eras, for every feature except deid_per_kw (the two eras use
   different marker conventions, so that feature has no common support):
   strata from tertile cut points of both eras pooled, then
       D_raw = d(earlier) - d(later)
       D_std = sum over strata of w_s * (d_s(earlier) - d_s(later))
   with w_s the pooled share of queries in stratum s. D_std asks what the
   asymmetry would be if both eras had the same mix of that feature. Each era is
   resampled by patient separately, as for D in the manuscript.

GATES
-----
The evaluation pairs are rebuilt with the same draw as the cells and their
fingerprint must match every cell of every run, or the script stops.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 42
N_BOOT = 2000
WORD = re.compile(r"[a-z0-9]+")
HEAD = re.compile(r"(?m)^\s*[A-Za-z][A-Za-z /&()\-]{2,40}:")
DEID = {"mimic3": re.compile(r"\[\*\*.*?\*\*\]"), "mimic4": re.compile(r"_{3,}")}
FEATURES = ["target_words", "query_words", "overlap", "bm25_rank",
            "headings_per_kw", "deid_per_kw", "other_era_oov"]
NO_COMMON_SUPPORT = {"deid_per_kw"}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(path: Path, name: str):
    if not path.exists():
        raise SystemExit(f"missing {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def hit10(rr) -> np.ndarray:
    return (np.asarray(rr, np.float64) >= 0.1 - 1e-6).astype(np.float64)


class Clusters:
    """Patient-resampling indices for one era, drawn once and reused."""

    def __init__(self, groups, seed, n=N_BOOT):
        idx = defaultdict(list)
        for i, g in enumerate(groups):
            idx[g].append(i)
        mem = [np.asarray(v) for v in idx.values()]
        r = np.random.default_rng(seed)
        self.draws = [np.concatenate([mem[j] for j in r.integers(0, len(mem), len(mem))])
                      for _ in range(n)]


def strat_means(x, s, k, idx=None):
    if idx is not None:
        x, s = x[idx], s[idx]
    n = np.bincount(s, minlength=k).astype(np.float64)
    t = np.bincount(s, weights=x, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t / n, n


def ci(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(len(v))


def spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def tertile_labels(v, cuts):
    return np.digitize(v, cuts, right=True).astype(np.int64)  # 0,1,2


def main() -> int:
    p = argparse.ArgumentParser(description="Paper 21 diagnostics of d per query (v1)")
    p.add_argument("--two-site", type=Path,
                   default=Path.home() / "projects" / "paper9" / "two_site.py")
    p.add_argument("--crossover", type=Path, default=HERE / "paper21c_crossover_v8.py")
    p.add_argument("--robust", type=Path, default=HERE / "paper21c_robust_v3.py")
    p.add_argument("--tune", type=Path, default=HERE / "paper21c_bm25tune_v2.py")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--runs", default="",
                   help="train_seed=workdir pairs; default: seed 42 in paper21c_v8 and "
                        "43-47 in paper21c_v8_seed<S>")
    p.add_argument("--eras", default="mimic3,mimic4", help="earlier,later")
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--mimic4-min-year", type=int, default=2013)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    e0, e1 = [e.strip() for e in a.eras.split(",")]
    eras = [e0, e1]
    other = {e0: e1, e1: e0}
    if a.runs:
        runs = {int(k): Path(v).expanduser() for k, v in
                (x.split("=", 1) for x in a.runs.split(",") if x.strip())}
    else:
        base = Path.home() / "projects"
        runs = {42: base / "paper21c_v8"}
        runs.update({s: base / f"paper21c_v8_seed{s}" for s in range(43, 48)})

    X = load_module(a.crossover, "paper21c_crossover_v8")
    R = load_module(a.robust, "paper21c_robust_v3")
    T = load_module(a.tune, "paper21c_bm25tune_v2")
    ts = X.load_two_site(a.two_site)

    notes = pd.read_parquet(a.outdir / "notes.parquet")
    cohort = pd.read_csv(a.outdir / "cohort.csv", low_memory=False)
    if "subject_id" not in notes.columns:
        notes = notes.merge(cohort[["hadm_id", "subject_id"]].drop_duplicates("hadm_id"),
                            on="hadm_id", how="left")
    t2s = dict(zip(notes["text"], notes["subject_id"]))
    eval_pools, train_pools = X.load_cohort(a.outdir, a.pool, a.seed, a.mimic4_min_year,
                                            False, None, None)

    # ---- cells of every run --------------------------------------------------
    cells = {}
    for s, wd in runs.items():
        for e in eras:
            path = wd / f"cell_contrastive_{e}.npz"
            if not path.exists():
                raise SystemExit(f"missing {path}")
            meta, rr = R.load_cell(path)
            if meta.get("collapsed_at_step") is not None:
                raise SystemExit(f"{path} records a collapse")
            cells[(s, e)] = (meta, rr)
    top = min(max(st for st in rr if st) for (_, rr) in cells.values())
    log(f"{len(runs)} runs, top dose {top:,} steps")

    # ---- evaluation pairs, exactly as scored --------------------------------
    log("rebuilding the evaluation pairs (same draw as the cells)")
    rng = np.random.default_rng(a.seed)
    ev, subj = {}, {}
    for e in eras:
        pr, sj = T.build_set(X, ts, eval_pools[e], a.pool, rng, t2s, f"eval {e}")
        h = X.qhash(pr)
        for (s, ce), (meta, _) in cells.items():
            if meta.get("qhashes", {}).get(e) != h:
                raise SystemExit(f"eval {e}: rebuilt hash {h} does not match run {s} "
                                 f"cell {ce}")
        ev[e], subj[e] = pr, np.asarray(sj)
        log(f"  eval {e}: hash {h} matches all {len(cells)} cells")

    # ---- per-query outcome ---------------------------------------------------
    out_q = {}
    for e in eras:
        per = {"MRR": [], "recall@10": []}
        for s in runs:
            m = np.asarray(cells[(s, e)][1][top][e], np.float64)
            x = np.asarray(cells[(s, other[e])][1][top][e], np.float64)
            per["MRR"].append(m - x)
            per["recall@10"].append(hit10(m) - hit10(x))
        out_q[e] = {k: np.vstack(v) for k, v in per.items()}  # runs x queries
    seeds = list(runs)

    # ---- features ------------------------------------------------------------
    log("other-era vocabularies (word in at least two held-out notes)")
    vocab = {}
    for e in eras:
        df = Counter()
        for t in train_pools[e]:
            df.update(set(WORD.findall(t.lower())))
        vocab[e] = {w for w, c in df.items() if c >= 2}
        log(f"  {e}: {len(train_pools[e]):,} notes, {len(vocab[e]):,} words")

    log("untuned BM25 on the evaluation queries")
    feats = {}
    for e in eras:
        docs = [d for d, _ in ev[e]]
        qs = [q for _, q in ev[e]]
        bm = np.asarray(R.bm25_rr(docs, qs, k1=1.5, b=0.75), np.float64)
        f = defaultdict(list)
        for d, q in ev[e]:
            dt = WORD.findall(d.lower())
            qt = set(WORD.findall(q.lower()))
            nw = max(len(dt), 1)
            f["target_words"].append(len(dt))
            f["query_words"].append(len(WORD.findall(q.lower())))
            f["overlap"].append(len(qt & set(dt)) / max(len(qt), 1))
            f["headings_per_kw"].append(1000 * len(HEAD.findall(d)) / nw)
            f["deid_per_kw"].append(1000 * len(DEID[e].findall(d)) / nw)
            f["other_era_oov"].append(sum(w not in vocab[other[e]] for w in dt) / nw)
        f["bm25_rank"] = list(np.where(bm >= 1 - 1e-6, 0, np.where(bm > 0, 1, 2)))
        feats[e] = {k: np.asarray(v, np.float64) for k, v in f.items()}

    cl = {e: Clusters(subj[e], a.seed + i) for i, e in enumerate(eras)}
    res = {"runs": {str(s): str(w) for s, w in runs.items()}, "top_dose": top,
           "query_hashes": {e: X.qhash(ev[e]) for e in eras},
           "feature_summary": {}, "A_within_era": {}, "B_standardised_D": {},
           "per_run_D": {}}
    rows = []

    for e in eras:
        res["feature_summary"][e] = {
            k: {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                "p75": float(np.percentile(v, 75))} for k, v in feats[e].items()}

    for metric in ("MRR", "recall@10"):
        dq = {e: out_q[e][metric].mean(0) for e in eras}
        d42 = {e: out_q[e][metric][seeds.index(42)] for e in eras} if 42 in seeds else None
        res["per_run_D"][metric] = {str(s): float(out_q[e0][metric][i].mean()
                                                  - out_q[e1][metric][i].mean())
                                    for i, s in enumerate(seeds)}

        # A: within era
        for e in eras:
            for fn in FEATURES:
                v = feats[e][fn]
                if fn == "bm25_rank":
                    lab, cuts, names = v.astype(np.int64), None, ["rank 1", "rank 2-10", "beyond 10"]
                else:
                    cuts = list(np.percentile(v, [100 / 3, 200 / 3]))
                    if cuts[0] == cuts[1]:
                        log(f"  {metric} {e} {fn}: tertile cut points coincide; skipped")
                        continue
                    lab, names = tertile_labels(v, cuts), ["low", "middle", "high"]
                mean, n = strat_means(dq[e], lab, 3)
                boots = np.vstack([strat_means(dq[e], lab, 3, ix)[0] for ix in cl[e].draws])
                rho = spearman(v, dq[e])
                rb = [spearman(v[ix], dq[e][ix]) for ix in cl[e].draws]
                strata = []
                for k in range(3):
                    lo, hi, nb = ci(boots[:, k])
                    strata.append({"stratum": names[k], "n": int(n[k]), "d": float(mean[k]),
                                   "ci": [lo, hi]})
                    rows.append(["A", metric, e, fn, names[k], int(n[k]), f"{mean[k]:.4f}",
                                 f"{lo:.4f}", f"{hi:.4f}", "", "", ""])
                rlo, rhi, _ = ci(rb)
                res["A_within_era"].setdefault(metric, {}).setdefault(e, {})[fn] = {
                    "cuts": cuts, "strata": strata, "spearman": rho, "spearman_ci": [rlo, rhi]}
                rows.append(["A", metric, e, fn, "spearman", len(v), f"{rho:.4f}",
                             f"{rlo:.4f}", f"{rhi:.4f}", "", "", ""])

        # B: standardised D
        draws_raw = np.array([dq[e0][i0].mean() - dq[e1][i1].mean()
                              for i0, i1 in zip(cl[e0].draws, cl[e1].draws)])
        D_raw = float(dq[e0].mean() - dq[e1].mean())
        rlo, rhi, _ = ci(draws_raw)
        res["B_standardised_D"].setdefault(metric, {})["raw"] = {
            "D": D_raw, "ci": [rlo, rhi],
            "D_seed42": (float(d42[e0].mean() - d42[e1].mean()) if d42 else None)}
        rows.append(["B", metric, "both", "none", "D_raw", 2 * a.pool, f"{D_raw:.4f}",
                     f"{rlo:.4f}", f"{rhi:.4f}", "", "", ""])
        for fn in FEATURES:
            if fn in NO_COMMON_SUPPORT:
                continue
            if fn == "bm25_rank":
                lab = {e: feats[e][fn].astype(np.int64) for e in eras}
                cuts = None
            else:
                pooled = np.concatenate([feats[e0][fn], feats[e1][fn]])
                cuts = list(np.percentile(pooled, [100 / 3, 200 / 3]))
                if cuts[0] == cuts[1]:
                    continue
                lab = {e: tertile_labels(feats[e][fn], cuts) for e in eras}
            n0 = np.bincount(lab[e0], minlength=3).astype(float)
            n1 = np.bincount(lab[e1], minlength=3).astype(float)
            w = (n0 + n1) / (n0.sum() + n1.sum())
            m0, _ = strat_means(dq[e0], lab[e0], 3)
            m1, _ = strat_means(dq[e1], lab[e1], 3)
            D_std = float(np.nansum(w * (m0 - m1)))
            bd = []
            for i0, i1 in zip(cl[e0].draws, cl[e1].draws):
                b0, _ = strat_means(dq[e0], lab[e0], 3, i0)
                b1, _ = strat_means(dq[e1], lab[e1], 3, i1)
                diff = b0 - b1
                bd.append(float(np.sum(w * diff)) if np.all(np.isfinite(diff)) else np.nan)
            lo, hi, nb = ci(bd)
            thin = bool(min(n0.min(), n1.min()) < 30)
            res["B_standardised_D"][metric][fn] = {
                "cuts": cuts, "n_earlier": n0.tolist(), "n_later": n1.tolist(),
                "weights": w.tolist(), "d_earlier_by_stratum": m0.tolist(),
                "d_later_by_stratum": m1.tolist(), "D_std": D_std, "ci": [lo, hi],
                "valid_draws": nb, "D_std_minus_D_raw": D_std - D_raw,
                "thin_stratum": thin}
            rows.append(["B", metric, "both", fn, "D_std", 2 * a.pool, f"{D_std:.4f}",
                         f"{lo:.4f}", f"{hi:.4f}", f"{D_std - D_raw:+.4f}",
                         "/".join(str(int(x)) for x in n0) + " vs " +
                         "/".join(str(int(x)) for x in n1), "thin" if thin else ""])

    # ---- report ---------------------------------------------------------------
    print("\n" + "=" * 100)
    print("FEATURE DISTRIBUTIONS (median [IQR])")
    print("=" * 100)
    for fn in FEATURES:
        s0, s1 = res["feature_summary"][e0][fn], res["feature_summary"][e1][fn]
        print(f"  {fn:<17}{e0} {s0['median']:9.3f} [{s0['p25']:.3f}, {s0['p75']:.3f}]"
              f"   {e1} {s1['median']:9.3f} [{s1['p25']:.3f}, {s1['p75']:.3f}]")
    for metric in ("MRR", "recall@10"):
        print("\n" + "=" * 100)
        print(f"A  d BY STRATUM WITHIN EACH ERA, {metric}, mean over {len(seeds)} runs, "
              "patient-clustered 95% CI")
        print("=" * 100)
        for e in eras:
            print(f"\n  {e}")
            for fn, r in res["A_within_era"][metric][e].items():
                cells_ = "  ".join(f"{s['stratum']}: {s['d']:+.4f} [{s['ci'][0]:+.4f},"
                                   f"{s['ci'][1]:+.4f}] n={s['n']}" for s in r["strata"])
                print(f"    {fn:<17}{cells_}")
                print(f"    {'':<17}Spearman {r['spearman']:+.3f} "
                      f"[{r['spearman_ci'][0]:+.3f},{r['spearman_ci'][1]:+.3f}]")
        b = res["B_standardised_D"][metric]
        print("\n" + "=" * 100)
        print(f"B  D STANDARDISED TO A COMMON FEATURE MIX, {metric}")
        print("=" * 100)
        print(f"  raw D (mean over runs) {b['raw']['D']:+.4f} "
              f"[{b['raw']['ci'][0]:+.4f},{b['raw']['ci'][1]:+.4f}]"
              f"   seed 42 alone {b['raw']['D_seed42']:+.4f}")
        for fn, r in b.items():
            if fn == "raw":
                continue
            print(f"  {fn:<17}D_std {r['D_std']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]"
                  f"  change {r['D_std_minus_D_raw']:+.4f}  n {r['n_earlier']} vs "
                  f"{r['n_later']}{'  THIN STRATUM' if r['thin_stratum'] else ''}")
    print("""
READING IT
  Exploratory. A gradient in A says where the shortfall sits within an era, not
  why. In B, a D_std close to the raw D says the asymmetry is not explained by
  a different mix of that feature between the eras; a D_std much smaller says
  the eras differ in that feature and the shortfall tracks it. Neither is causal.
  A THIN STRATUM has fewer than 30 queries in one era; read that row with care.
  The raw D here is the mean of per-query differences over the six runs, so it
  should equal the across-run mean D of paper21c_seeds_v1.py.
""")
    a.out.write_text(json.dumps(res, indent=2))
    csv_path = a.out.with_suffix(".csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["analysis", "metric", "era", "feature", "stratum_or_stat", "n",
                    "estimate", "ci_low", "ci_high", "change_vs_raw_D",
                    "n_by_stratum", "flag"])
        w.writerows(rows)
    log(f"wrote {a.out} and {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
