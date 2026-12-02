#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1",
#     "python-dateutil==4.0.0", "tzdata==2026.6", "scipy==1.18.1",
#     "snowballstemmer==3.1.1"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_bm25proto_v2.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (paper21c_bm25tune_v2, paper21c_crossover_v8, paper21c_robust_v3). Computation unchanged unless stated below.

VERSION 3 — WHAT CHANGED FROM v2
  When --dense-runs names the dense cell of a training seed and that cell stores
  its training-sample SHA-1 list (v7 and v8 cells), the rebuilt BM25 tuning
  sample is compared with it note by note; a difference stops the run. The
  pooled (mixed) BM25 cell still draws its pool with --seed, which equals the
  dense pooled draw at seed 42 only, so --mixdir must be the seed-42 pooled run.

BM25 under the same protocol as the dense encoders.

VERSION 2 — WHAT CHANGED FROM v1, AND NOTHING ELSE
--------------------------------------------------
  1. k1 grid widened from 0.4-2.0 to 0.4-4.0 (steps of 0.2). In v1, five of the
     twelve per-era selections sat at k1 = 2.0, the top of the grid, so the
     optimum could lie above it. b stays 0.1-1.0: 1.0 is its natural maximum.
     Any selection at the new top (4.0) is flagged.
  2. Stemmed settings are now checked by both implementations. The original
     bm25_rr has no stemmer, so the texts are stemmed first (same tokeniser,
     same Snowball stemmer), joined with spaces and passed to bm25_rr, which
     re-tokenises them into exactly the same tokens. It must agree with the
     sparse Index on every query, as the unstemmed settings must.

    uv run paper21c_bm25proto_v3.py --two-site ~/projects/paper9/two_site.py \
        --out ~/projects/paper21c_bm25proto.json

About 55 minutes, CPU only (the wider v2 grid adds about 15). Reads
notes.parquet, cohort.csv and the stored dense cells. Writes only --out, a CSV of the per-seed BM25 asymmetry next to it, and
the seed-42 BM25 per-query ranks.

WHY
---
The dense design adapts an encoder on one era's training data and scores it on
both eras: matched and mismatched cells, b, c, d, the asymmetry D and the
interaction I. A reviewer can ask whether the asymmetry is a property of dense
adaptation or of the two corpora. Answering that requires the lexical baseline
to go through the SAME protocol. paper21c_bm25tune_v1.py did not do that: it
tuned one setting on both eras at once, which corresponds to the pooled arm,
not to the matched and mismatched cells.

THE PROTOCOL, CELL BY CELL
--------------------------
  dense unadapted encoder      ->  BM25 at the library default (--default, 1.5/0.75)
  dense adapted on era X       ->  BM25 with k1, b and stemming chosen on query
                                   pairs built from the SAME training sample the
                                   dense cell trained on: load_cohort's training
                                   pool for era X, the same 18,000-note draw as
                                   prep_contrastive (rng(train_seed).choice), the
                                   first 3 x --pool notes of that draw turned into
                                   pairs by the same build_pairs
  dense pooled arm (mixed)     ->  BM25 chosen on the same mixed pool, rebuilt as
                                   paper21c_crossover_v5.py builds it (seed 42 only,
                                   because the dense mixed cell exists only there)
  training seeds 42..47        ->  the training sample is redrawn per seed, exactly
                                   as the dense training sample is
  dose ladder                  ->  no counterpart; BM25 has no training steps

Every BM25 cell is scored on the same 1,000 evaluation queries per era that the
dense cells were scored on (fingerprint checked). Selection uses tuning queries
only; the evaluation queries are scored once per selected setting.

THE CONTRASTS, DEFINED AS FOR THE DENSE CELLS
---------------------------------------------
  b(e) = own-era tuned - default        c(e) = other-era tuned - default
  d(e) = own-era tuned - other-era tuned
  D    = d(earlier) - d(later)           I = d(earlier) + d(later)
Per-era contrasts are paired over queries and patient-clustered. D and I combine
two disjoint query sets, so each era is resampled by patient independently, as in
paper21c_robust_v2.py.

If both eras select the same setting, d = 0 in both eras and D = 0 exactly. The
script says so: that is a result (lexical tuning carries no era-specific
advantage), not a failure.

THE DIRECT ANSWER
-----------------
At seed 42 and the top dose:
  * like for like, patient-clustered: unadapted dense - default BM25, matched
    dense - own-era-tuned BM25, mismatched dense - other-era-tuned BM25, pooled
    dense - pooled-tuned BM25
  * D_dense, D_BM25 and D_dense - D_BM25 on the same queries, patient-clustered:
    per query and era, (dense d) - (BM25 d), each era resampled by patient
Across seeds: D_BM25 per seed with the summary paper21c_seeds_v1.py uses; with
--dense-runs, D_dense - D_BM25 per seed, pairing dense and BM25 runs that drew
the same training sample.

CHECKS (any failure stops the script)
-------------------------------------
  * evaluation pairs match the cell fingerprints
  * tuning patients never contribute an evaluation query
  * every setting used, stemmed or not, is scored by BOTH implementations (the
    original bm25_rr in paper21c_robust_v2.py and the sparse Index in
    paper21c_bm25tune_v1.py) and they must agree on every query
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 42
N_BOOT = 2000
KS = (1, 5, 10)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228}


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


def hit_at(rr, k: int) -> np.ndarray:
    return (np.asarray(rr, np.float64) >= (1.0 / k) - 1e-6).astype(np.float64)


def metric(v, k):
    return np.asarray(v, np.float64) if k is None else hit_at(v, k)


def cluster_draws(x, groups, seed, n=N_BOOT):
    """Patient-resampled means, as in paper21c_robust_v2.py."""
    x = np.asarray(x, np.float64)
    idx = defaultdict(list)
    for i, g_ in enumerate(groups):
        idx[g_].append(i)
    keys = list(idx)
    mem = [np.asarray(idx[k]) for k in keys]
    r = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        pick = r.integers(0, len(keys), size=len(keys))
        out[b] = x[np.concatenate([mem[j] for j in pick])].mean()
    return out


def ci(draws) -> tuple[float, float]:
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def fmt(m, lo, hi) -> str:
    s = "*" if not lo <= 0 <= hi else " "
    return f"{m:+.4f}{s}[{lo:+.4f},{hi:+.4f}]"


def sign_p(values):
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    n = pos + neg
    if n == 0:
        return pos, neg, float("nan")
    k = min(pos, neg)
    return pos, neg, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summarise(values) -> dict:
    v = np.asarray(values, np.float64)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    t = T975.get(n - 1)
    half = t * sd / math.sqrt(n) if (t and n > 1 and sd == sd) else float("nan")
    pos, neg, p = sign_p(v)
    return {"n": n, "mean": m, "sd": sd, "t_lo": m - half, "t_hi": m + half,
            "min": float(v.min()), "max": float(v.max()),
            "n_pos": pos, "n_neg": neg, "sign_p": p}


def main() -> int:
    p = argparse.ArgumentParser(description="BM25 under the dense protocol (v2)")
    p.add_argument("--two-site", type=Path,
                   default=Path.home() / "projects" / "paper9" / "two_site.py")
    p.add_argument("--crossover", type=Path, default=HERE / "paper21c_crossover_v8.py")
    p.add_argument("--robust", type=Path, default=HERE / "paper21c_robust_v3.py")
    p.add_argument("--tune", type=Path, default=HERE / "paper21c_bm25tune_v2.py")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--workdir", type=Path,
                   default=Path.home() / "projects" / "paper21c_v8")
    p.add_argument("--mixdir", type=Path,
                   default=Path.home() / "projects" / "paper21c_v8_mix",
                   help="dense pooled-arm workdir; skipped if its cell is absent")
    p.add_argument("--eras", default="mimic3,mimic4", help="earlier,later")
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED,
                   help="patient split and evaluation queries, as for the dense cells")
    p.add_argument("--train-seeds", default="42,43,44,45,46,47",
                   help="the training-sample seeds; 42 must be first")
    p.add_argument("--train-pool", type=int, default=18000,
                   help="TRAINPOOL_CROSS from v8_preflight.env")
    p.add_argument("--mimic4-min-year", type=int, default=2013)
    p.add_argument("--default", default="1.5,0.75",
                   help="k1,b of the untuned BM25 that mirrors the unadapted encoder")
    p.add_argument("--dense-runs", default="",
                   help="optional train_seed=workdir pairs for the dense seed runs, "
                        "to give D_dense - D_BM25 per seed")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    eras = [e.strip() for e in a.eras.split(",") if e.strip()]
    if len(eras) != 2:
        raise SystemExit("--eras needs exactly two")
    e0, e1 = eras
    seeds = [int(s) for s in a.train_seeds.split(",") if s.strip()]
    if seeds[0] != SEED:
        raise SystemExit("--train-seeds must start with 42, the primary run")
    dk1, db = (float(x) for x in a.default.split(","))
    default = (dk1, db, False)

    X = load_module(a.crossover, "paper21c_crossover_v8")
    R = load_module(a.robust, "paper21c_robust_v3")
    T = load_module(a.tune, "paper21c_bm25tune_v2")
    ts = X.load_two_site(a.two_site)
    import snowballstemmer
    stemmer = snowballstemmer.stemmer("english")

    notes = pd.read_parquet(a.outdir / "notes.parquet")
    cohort = pd.read_csv(a.outdir / "cohort.csv", low_memory=False)
    if "subject_id" not in notes.columns:
        notes = notes.merge(cohort[["hadm_id", "subject_id"]].drop_duplicates("hadm_id"),
                            on="hadm_id", how="left")
    t2s = dict(zip(notes["text"], notes["subject_id"]))
    eval_pools, train_pools = X.load_cohort(a.outdir, a.pool, a.seed, a.mimic4_min_year,
                                            False, None, None)
    cells = {e: R.load_cell(a.workdir / f"cell_contrastive_{e}.npz") for e in eras}
    top = sorted((set(cells[e0][1]) & set(cells[e1][1])) - {0})[-1]

    # ---- evaluation pairs, exactly as scored -------------------------------
    log("rebuilding the evaluation pairs (same draw as the cells)")
    rng = np.random.default_rng(a.seed)
    ev, ev_subj = {}, {}
    for era in eras:
        pr, sj = T.build_set(X, ts, eval_pools[era], a.pool, rng, t2s, f"eval {era}")
        h = X.qhash(pr)
        if cells[era][0].get("qhashes", {}).get(era) != h:
            raise SystemExit(f"eval {era}: rebuilt hash {h} does not match the cells")
        ev[era], ev_subj[era] = pr, sj
        log(f"  eval {era}: hash {h} OK")
    ev_idx = {(era, stem): T.Index([d for d, _ in ev[era]], [q for _, q in ev[era]],
                                   stem, stemmer)
              for era in eras for stem in (False, True)}

    dense_wd = {}                                   # v3: for the sample check
    for item in (a.dense_runs or "").split(","):
        if item.strip():
            sd_, wd_ = item.split("=", 1)
            dense_wd[int(sd_)] = Path(wd_).expanduser()

    def tuning_pairs(texts: list[str], sample_seed: int, label: str, forbid: set,
                     era: str | None = None):
        """The dense training sample (prep_contrastive's draw), first 3 x pool notes
        of it turned into pairs by build_pairs, first --pool pairs kept."""
        r = np.random.default_rng(sample_seed)
        take = min(len(texts), a.train_pool)
        sample = [texts[i] for i in r.choice(len(texts), take, replace=False)]
        wd_ = dense_wd.get(sample_seed)             # v3: checked, not assumed
        if wd_ is not None and era is not None:
            z_ = np.load(wd_ / f"cell_contrastive_{era}.npz", allow_pickle=True)
            if "train_sha1" in z_.files:
                if [str(x) for x in z_["train_sha1"]] != [X.sha1_text(t) for t in sample]:
                    raise SystemExit(f"{label}: the rebuilt training sample is not the "
                                     f"one stored in {wd_} for {era}")
                log(f"  {label}: training sample equals the dense cell's stored "
                    f"SHA-1 list ({take:,} notes)")
        cand = sample[: a.pool * 3]
        pr = X.build_pairs(ts, cand)[: a.pool]
        df = ts.build_df(cand)
        src = [t for t in cand if ts.narrative_query(t, df)][: a.pool]
        if len(src) != len(pr):
            raise SystemExit(f"{label}: pair-to-note mapping is not one-to-one")
        sj = [t2s.get(t, -1) for t in src]
        if any(s == -1 for s in sj):
            raise SystemExit(f"{label}: unattributed tuning query")
        shared = set(sj) & forbid
        if shared:
            raise SystemExit(f"{label}: {len(shared)} tuning patient(s) also give "
                             "evaluation queries")
        return pr

    K1 = [round(0.4 + 0.2 * i, 1) for i in range(19)]     # 0.4 .. 4.0
    B = T.B_GRID                                          # 0.1 .. 1.0
    K1_TOP = K1[-1]
    stem_cache: dict[str, str] = {}

    def stem_text(t: str) -> str:
        out = []
        for w in T.WORD.findall(t.lower()):
            s_ = stem_cache.get(w)
            if s_ is None:
                s_ = stemmer.stemWord(w)
                stem_cache[w] = s_
            out.append(s_)
        return " ".join(out)

    stemmed_text: dict[str, tuple[list[str], list[str]]] = {}

    def select(pr):
        """Best (k1, b, stem) by MRR@10 on one tuning set."""
        best, best_v = None, -1.0
        for stem in (False, True):
            ix = T.Index([d for d, _ in pr], [q for _, q in pr], stem, stemmer)
            for k1 in K1:
                for b in B:
                    v = float(ix.rr(k1, b).mean())
                    if v > best_v:
                        best, best_v = (k1, b, stem), v
        return best, best_v

    scored: dict[tuple, np.ndarray] = {}
    impl_checked: set = set()

    def eval_rr(era, setting):
        """Score a setting on the evaluation queries with BOTH implementations."""
        key = (era, setting)
        if key in scored:
            return scored[key]
        k1, b, stem = setting
        new = ev_idx[(era, stem)].rr(k1, b)
        docs = [d for d, _ in ev[era]]
        qs = [q for _, q in ev[era]]
        if stem:
            if era not in stemmed_text:
                stemmed_text[era] = ([stem_text(d) for d in docs],
                                     [stem_text(q) for q in qs])
            docs, qs = stemmed_text[era]
        orig = R.bm25_rr(docs, qs, k1=k1, b=b)
        nd = int(np.sum(np.abs(orig - new) > 1e-6))
        if nd:
            raise SystemExit(f"{era} {setting}: original and new BM25 differ on "
                             f"{nd} queries; stopping")
        impl_checked.add(key)
        scored[key] = new
        return new

    def label(s):
        return f"{s[0]}/{s[1]}{' stem' if s[2] else ''}"

    # ---- per seed: select per era, score the 2x2 ----------------------------
    per_seed: dict[int, dict] = {}
    for sd in seeds:
        log(f"training-sample seed {sd}: building tuning pairs and selecting")
        sel = {}
        for era in eras:
            pr = tuning_pairs(train_pools[era], sd, f"seed {sd} {era}", set(ev_subj[era]),
                              era)
            sel[era], tv = select(pr)
            edge = "   AT THE TOP OF THE k1 GRID" if sel[era][0] == K1_TOP else ""
            log(f"  tuned on {era}: {label(sel[era])}  (tuning MRR {tv:.4f}){edge}")
        res = {"selected": {e: list(sel[e]) for e in eras}, "metrics": {}}
        for mname, k in (("MRR", None), *[(f"recall@{x}", x) for x in KS]):
            m_ = {}
            for rec in eras:
                for tr in eras:
                    m_[(tr, rec)] = metric(eval_rr(rec, sel[tr]), k)
            de = m_[(e0, e0)] - m_[(e1, e0)]
            dl = m_[(e1, e1)] - m_[(e0, e1)]
            res["metrics"][mname] = {"d_earlier": float(de.mean()),
                                     "d_later": float(dl.mean()),
                                     "D": float(de.mean() - dl.mean()),
                                     "I": float(de.mean() + dl.mean())}
        res["collapsed"] = sel[e0] == sel[e1]
        per_seed[sd] = res

    # ---- seed 42: full contrasts, patient-clustered --------------------------
    s42 = {e: tuple(per_seed[SEED]["selected"][e]) for e in eras}
    out: dict = {"default": list(default), "per_seed": {str(k): v for k, v in per_seed.items()},
                 "seed42": {}, "like_for_like": {}, "dense_vs_bm25_D": {}}
    print("\n" + "=" * 104)
    print(f"SEED 42 — BM25 2x2 under the dense protocol; default {label(default)}")
    print("=" * 104)
    print(f"  tuned on {e0}: {label(s42[e0])}    tuned on {e1}: {label(s42[e1])}")
    if s42[e0] == s42[e1]:
        print("  BOTH ERAS SELECTED THE SAME SETTING: d = 0 in both eras and D = 0 "
              "exactly. Lexical tuning carries no era-specific advantage here.")
    for era in eras:
        other = e1 if era == e0 else e0
        print(f"\n  {era} records:  b = own-tuned - default, c = other-tuned - default, "
              "d = own - other")
        print("    " + "metric".ljust(11) + "b".rjust(28) + "c".rjust(28) + "d".rjust(28))
        for mname, k in (("MRR", None), *[(f"recall@{x}", x) for x in KS]):
            base = metric(eval_rr(era, default), k)
            own = metric(eval_rr(era, s42[era]), k)
            oth = metric(eval_rr(era, s42[other]), k)
            row = f"    {mname:<11}"
            for cname, v in (("b", own - base), ("c", oth - base), ("d", own - oth)):
                lo, hi = ci(cluster_draws(v, ev_subj[era], SEED))
                row += fmt(float(v.mean()), lo, hi).rjust(28)
                out["seed42"][f"{era}|{mname}|{cname}"] = [float(v.mean()), lo, hi]
            print(row)

    # ---- like for like and D_dense vs D_BM25 ---------------------------------
    mixcell = a.mixdir / "cell_contrastive_mixed.npz"
    mix = R.load_cell(mixcell) if mixcell.exists() else None
    mix_sel = None
    if mix is not None:
        if mix[0].get("qhashes") != cells[e0][0].get("qhashes"):
            raise SystemExit("the dense mixed cell scored different queries")
        # the mixed pool exactly as paper21c_crossover_v5.py main() builds it
        per = max(a.train_pool // len(eras), 1)
        g = np.random.default_rng(a.seed)
        merged = []
        for e in eras:
            src = train_pools[e]
            merged += [src[i] for i in g.choice(len(src), min(len(src), per), replace=False)]
        g.shuffle(merged)
        pr = tuning_pairs(merged, SEED, "mixed",
                          set(ev_subj[e0]) | set(ev_subj[e1]))
        mix_sel, tv = select(pr)
        edge = "   AT THE TOP OF THE k1 GRID" if mix_sel[0] == K1_TOP else ""
        log(f"  tuned on the mixed pool: {label(mix_sel)}  (tuning MRR {tv:.4f}){edge}")
        out["mixed_selected"] = list(mix_sel)
    else:
        log(f"  {mixcell} not found; the pooled comparison is skipped")

    print("\n" + "=" * 104)
    print(f"LIKE FOR LIKE, seed 42, dense step {top:,}: dense cell minus its BM25 "
          "counterpart, patient-clustered")
    print("=" * 104)
    for era in eras:
        other = e1 if era == e0 else e0
        pairs_ = [("unadapted - default", cells[era][1][0][era], default),
                  ("matched - own-tuned", cells[era][1][top][era], s42[era]),
                  ("mismatched - other-tuned", cells[other][1][top][era], s42[other])]
        if mix is not None:
            pairs_.append(("pooled - pooled-tuned", mix[1][top][era], mix_sel))
        print(f"\n  {era} records")
        print("    " + "metric".ljust(11) + "".join(n.rjust(30) for n, _, _ in pairs_))
        for mname, k in (("MRR", None), *[(f"recall@{x}", x) for x in KS]):
            row = f"    {mname:<11}"
            for n, dense, setting in pairs_:
                v = metric(dense, k) - metric(eval_rr(era, setting), k)
                lo, hi = ci(cluster_draws(v, ev_subj[era], SEED))
                row += fmt(float(v.mean()), lo, hi).rjust(30)
                out["like_for_like"][f"{era}|{mname}|{n}"] = [float(v.mean()), lo, hi]
            print(row)

    print("\n" + "=" * 104)
    print(f"THE ASYMMETRY, seed 42, dense step {top:,}: D_dense, D_BM25 and their "
          "difference on the same queries")
    print("=" * 104)
    print("  each era resampled by patient independently, as for D in the manuscript\n")
    print("    " + "metric".ljust(11) + "D dense".rjust(28) + "D BM25".rjust(28)
          + "D dense - D BM25".rjust(28))
    for mname, k in (("MRR", None), *[(f"recall@{x}", x) for x in KS]):
        def dvec_dense(era, other):
            return metric(cells[era][1][top][era], k) - metric(cells[other][1][top][era], k)

        def dvec_bm(era, other):
            return metric(eval_rr(era, s42[era]), k) - metric(eval_rr(era, s42[other]), k)

        dd0, dd1 = dvec_dense(e0, e1), dvec_dense(e1, e0)
        db0, db1 = dvec_bm(e0, e1), dvec_bm(e1, e0)
        row = f"    {mname:<11}"
        for name, x0, x1 in (("D dense", dd0, dd1), ("D BM25", db0, db1),
                             ("difference", dd0 - db0, dd1 - db1)):
            draws = (cluster_draws(x0, ev_subj[e0], SEED)
                     - cluster_draws(x1, ev_subj[e1], SEED + 1))
            m = float(x0.mean() - x1.mean())
            lo, hi = ci(draws)
            row += fmt(m, lo, hi).rjust(28)
            out["dense_vs_bm25_D"][f"{mname}|{name}"] = [m, lo, hi]
        print(row)

    # ---- across seeds ---------------------------------------------------------
    print("\n" + "=" * 104)
    print("ACROSS TRAINING-SAMPLE SEEDS — BM25 selected settings and D_BM25")
    print("=" * 104)
    for sd in seeds:
        s = per_seed[sd]["selected"]
        print(f"  seed {sd}: tuned on {e0} {label(tuple(s[e0]))}, on {e1} "
              f"{label(tuple(s[e1]))}"
              + ("   same setting: D = 0 exactly" if per_seed[sd]["collapsed"] else ""))
    dense_D: dict[int, dict[str, float]] = {}
    if a.dense_runs:
        for item in a.dense_runs.split(","):
            if not item.strip():
                continue
            sd, wd = item.split("=", 1)
            sd, wd = int(sd), Path(wd).expanduser()
            dc = {e: R.load_cell(wd / f"cell_contrastive_{e}.npz") for e in eras}
            for e in eras:
                if dc[e][0].get("qhashes") != cells[e][0].get("qhashes"):
                    raise SystemExit(f"dense run {sd} scored different queries")
            dense_D[sd] = {}
            for mname, k in (("MRR", None), *[(f"recall@{x}", x) for x in KS]):
                de = (metric(dc[e0][1][top][e0], k) - metric(dc[e1][1][top][e0], k)).mean()
                dl = (metric(dc[e1][1][top][e1], k) - metric(dc[e0][1][top][e1], k)).mean()
                dense_D[sd][mname] = float(de - dl)
    rows_csv = []
    for mname in ("MRR", *[f"recall@{x}" for x in KS]):
        vals = [per_seed[sd]["metrics"][mname]["D"] for sd in seeds]
        sm = summarise(vals)
        out.setdefault("across_seeds", {})[f"D_BM25|{mname}"] = sm
        print(f"\n  D_BM25 {mname:<10}" + "".join(f"{v:>+9.4f}" for v in vals)
              + f"   mean {sm['mean']:+.4f}  SD {sm['sd']:.4f}  range "
              f"[{sm['min']:+.4f},{sm['max']:+.4f}]")
        rows_csv.append(["D_BM25", mname, *vals])
        common = [sd for sd in seeds if sd in dense_D]
        if common:
            diff = [dense_D[sd][mname] - per_seed[sd]["metrics"][mname]["D"] for sd in common]
            sm2 = summarise(diff)
            out["across_seeds"][f"D_dense-D_BM25|{mname}"] = {**sm2, "seeds": common}
            print(f"  D_dense - D_BM25 {mname:<4}" + "".join(f"{v:>+9.4f}" for v in diff)
                  + f"   mean {sm2['mean']:+.4f}  SD {sm2['sd']:.4f}  t95 "
                  f"[{sm2['t_lo']:+.4f},{sm2['t_hi']:+.4f}]  sign {sm2['n_pos']}/"
                  f"{sm2['n_neg']} p={sm2['sign_p']:.3f}  (seeds {common})")
            rows_csv.append(["D_dense-D_BM25", mname, *diff])

    print("\n" + "=" * 104)
    n_st = sum(1 for k in impl_checked if k[1][2])
    print(f"IMPLEMENTATION CHECK: {len(impl_checked)} (era, setting) pairs scored by both "
          f"implementations ({n_st} stemmed), all identical")
    picks = [tuple(v) for sd in seeds for v in per_seed[sd]["selected"].values()]
    if mix_sel is not None:
        picks.append(mix_sel)
    at_top = sum(1 for p_ in picks if p_[0] == K1_TOP)
    print(f"k1 GRID EDGE: {at_top} of {len(picks)} selections at k1 = {K1_TOP}"
          + ("  -- the optimum may lie above the grid" if at_top else ""))
    out["k1_grid"] = K1
    out["selections_at_k1_top"] = at_top
    print("=" * 104)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=float))
    with a.out.with_suffix(".seeds.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "metric", *[f"seed{s}" for s in seeds]])
        w.writerows(rows_csv)
    for era in eras:
        for name, setting in (("default", default), ("own", s42[era]),
                              ("other", s42[e1 if era == e0 else e0])):
            np.save(a.out.with_suffix(f".seed42.{name}.{era}.npy"), eval_rr(era, setting))
    print(f"wrote {a.out}")
    print(f"wrote {a.out.with_suffix('.seeds.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
