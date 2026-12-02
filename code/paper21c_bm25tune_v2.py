#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1",
#     "python-dateutil==4.0.0", "tzdata==2026.6", "scipy==1.18.1",
#     "snowballstemmer==3.1.1"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_bm25tune_v1.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (paper21c_crossover_v8). Computation unchanged.

BM25 tuned on held-out queries, with the defaults and the full grid reported.

    uv run paper21c_bm25tune_v2.py --two-site ~/projects/paper9/two_site.py \
        --out ~/projects/paper21c_bm25tune.json

About 15 to 30 minutes, almost all of it rebuilding query pairs. CPU only, no
GPU. Reads notes.parquet, cohort.csv and the two stored seed-42 cells. Writes
only --out, a CSV of the grid next to it, and the tuned per-query reciprocal
ranks (one .npy per era).

WHY
---
The manuscript's BM25 is one setting (k1 = 1.5, b = 0.75, no stemming), stated
as untuned. A reader from information retrieval will ask whether a tuned BM25
changes the comparison. BM25 has no training and is identical in every cell, so
nothing here can create or change the asymmetry D. It only moves the lexical
reference line.

HOW THE SETTING IS CHOSEN WITHOUT TOUCHING THE TEST QUERIES
-----------------------------------------------------------
Choosing k1 and b on the 1,000 evaluation queries would fit BM25 to the test
set. This script builds a separate set of TUNING queries, the same way the
evaluation queries are built, from the training-pool patients. load_cohort
splits by patient, so those patients never contribute an evaluation query; the
script checks that the two patient sets are disjoint and stops if not.

  1. Tuning: every grid setting is scored on the tuning queries. The setting
     with the highest MRR@10, averaged over the two eras, is selected. One
     setting for both eras: it is one retrieval system.
  2. Evaluation: the selected setting is scored ONCE on the evaluation queries.
  3. Reported beside it, on the evaluation queries: the manuscript setting
     (1.5/0.75), the Lucene and Elasticsearch default (1.2/0.75), the Anserini
     and Pyserini default (0.9/0.4), and the minimum and maximum over the whole
     grid. The grid range is descriptive only; it was not used to choose.

GRID
----
k1 0.4 to 2.0 in steps of 0.2 (9 values), b 0.1 to 1.0 in steps of 0.1 (10
values), stemming off and on (Snowball English): 180 settings. The scoring
function, the IDF form log(1 + (N - df + 0.5) / (df + 0.5)), the tokeniser and
the treatment of query terms as a set are those of paper21c_robust_v2.py.

CHECKS (any failure stops the script)
-------------------------------------
  * the rebuilt evaluation queries match the SHA-256 fingerprint in both cells
  * every evaluation and tuning query maps to exactly one patient
  * no patient contributes both a tuning and an evaluation query
  * the manuscript setting, recomputed here, matches the BM25 ranks saved by
    paper21c_robust_v2.py (if that file is found); a mismatch means this
    implementation differs from the one behind the manuscript

COMPARISON WITH THE ENCODERS
----------------------------
At the top dose, every model minus the tuned BM25, per query, with
patient-clustered 95% intervals: the same resampling paper21c_robust_v2.py uses
for the manuscript's BM25 comparison.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_BOOT = 2000
SEED = 42
TOP_K = 10
KS = (1, 5, 10)
WORD = re.compile(r"[a-z0-9]+")
K1_GRID = [round(0.4 + 0.2 * i, 1) for i in range(9)]       # 0.4 .. 2.0
B_GRID = [round(0.1 * i, 1) for i in range(1, 11)]          # 0.1 .. 1.0
NAMED = {"manuscript (1.5/0.75)": (1.5, 0.75, False),
         "Lucene/Elasticsearch default (1.2/0.75)": (1.2, 0.75, False),
         "Anserini/Pyserini default (0.9/0.4)": (0.9, 0.4, False)}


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


def load_cell(path: Path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"].item()))
    rr = {}
    for k in z.files:
        if not k.startswith("rr__"):
            continue
        _, s, e = k.split("__")
        rr.setdefault(int(s), {})[e] = z[k]
    return meta, rr


def hit_at(rr, k: int) -> np.ndarray:
    return (np.asarray(rr, np.float64) >= (1.0 / k) - 1e-6).astype(np.float64)


def boot_cluster(x, groups, n=N_BOOT, seed=SEED):
    """As in paper21c_robust_v2.py: resample patients, all their queries enter."""
    x = np.asarray(x, np.float64)
    idx = defaultdict(list)
    for i, g_ in enumerate(groups):
        idx[g_].append(i)
    keys = list(idx)
    members = [np.asarray(idx[k]) for k in keys]
    g = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        pick = g.integers(0, len(keys), size=len(keys))
        out[b] = x[np.concatenate([members[j] for j in pick])].mean()
    return float(x.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def star(lo, hi) -> str:
    return "*" if not lo <= 0 <= hi else " "


# --------------------------------------------------------------- BM25 index --
class Index:
    """Sparse BM25 index over one candidate set. Query i's target is document i."""

    def __init__(self, docs: list[str], queries: list[str], stem: bool, stemmer):
        from scipy import sparse
        cache: dict[str, str] = {}

        def toks(t: str) -> list[str]:
            w = WORD.findall(t.lower())
            if not stem:
                return w
            out = []
            for x in w:
                s = cache.get(x)
                if s is None:
                    s = stemmer.stemWord(x)
                    cache[x] = s
                out.append(s)
            return out

        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        dl = np.zeros(len(docs), np.float64)
        for j, d in enumerate(docs):
            tk = toks(d)
            dl[j] = len(tk)
            cnt: dict[int, int] = defaultdict(int)
            for w in tk:
                cnt[vocab.setdefault(w, len(vocab))] += 1
            for c, f in cnt.items():
                rows.append(j); cols.append(c); vals.append(f)
        V = len(vocab)
        self.tf = sparse.csr_matrix((np.asarray(vals, np.float64), (rows, cols)),
                                    shape=(len(docs), V))
        self.dl = dl
        self.avgdl = dl.mean() if len(dl) else 1.0
        N = len(docs)
        df = np.bincount(self.tf.indices, minlength=V).astype(np.float64)
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        qr, qc = [], []
        for i, q in enumerate(queries):
            for w in set(toks(q)):
                c = vocab.get(w)
                if c is not None:
                    qr.append(i); qc.append(c)
        self.Q = sparse.csr_matrix((np.ones(len(qr)), (qr, qc)), shape=(len(queries), V))
        self.row_dl = np.repeat(dl, np.diff(self.tf.indptr))

    def rr(self, k1: float, b: float) -> np.ndarray:
        from scipy import sparse
        f = self.tf.data
        w = self.idf[self.tf.indices] * (f * (k1 + 1)) / (
            f + k1 * (1 - b + b * self.row_dl / self.avgdl))
        W = sparse.csr_matrix((w, self.tf.indices, self.tf.indptr), shape=self.tf.shape)
        S = (self.Q @ W.T).toarray()
        N = S.shape[1]
        out = np.zeros(S.shape[0], np.float32)
        kk = min(TOP_K, N - 1)
        for i in range(S.shape[0]):          # same ranking rule as robust_v2
            sc = S[i]
            t = np.argpartition(-sc, kk)[: kk + 1]
            for r, j in enumerate(t[np.argsort(-sc[t])][:TOP_K]):
                if j == i:
                    out[i] = 1.0 / (r + 1)
                    break
        return out


# ------------------------------------------------------------ pair building --
def build_set(X, ts, texts, n, rng, t2s, label):
    """Draw pool*3 notes, build pairs, keep the first n, attribute to patients."""
    take = min(len(texts), n * 3)
    sel = [texts[i] for i in rng.choice(len(texts), take, replace=False)]
    pr = X.build_pairs(ts, sel)[:n]
    df = ts.build_df(sel)
    src = [t for t in sel if ts.narrative_query(t, df)][:n]
    if len(src) != len(pr):
        raise SystemExit(f"{label}: {len(src)} source notes for {len(pr)} pairs; the "
                         "mapping is not one-to-one")
    subj = [t2s.get(t, -1) for t in src]
    if any(s == -1 for s in subj):
        raise SystemExit(f"{label}: some queries could not be attributed to a patient")
    if len(pr) < n:
        log(f"  WARNING: {label} yielded {len(pr):,} pairs, fewer than {n:,}")
    return pr, subj


def main() -> int:
    p = argparse.ArgumentParser(description="BM25 tuned on held-out queries")
    p.add_argument("--two-site", type=Path,
                   default=Path.home() / "projects" / "paper9" / "two_site.py")
    p.add_argument("--crossover", type=Path, default=HERE / "paper21c_crossover_v8.py")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--workdir", type=Path,
                   default=Path.home() / "projects" / "paper21c_v8")
    p.add_argument("--eras", default="mimic3,mimic4")
    p.add_argument("--objective", default="contrastive")
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--tune-seed", type=int, default=SEED + 1000,
                   help="draws the tuning notes from the training-pool patients")
    p.add_argument("--mimic4-min-year", type=int, default=2013)
    p.add_argument("--check-bm25", type=Path, default=HERE / "paper21c_bm25",
                   help="prefix of the robust_v2 export (<prefix>.<era>.npy) to "
                        "check the manuscript setting against")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    import snowballstemmer
    stemmer = snowballstemmer.stemmer("english")

    eras = [e.strip() for e in a.eras.split(",") if e.strip()]
    X = load_module(a.crossover, "paper21c_crossover_v8")
    ts = X.load_two_site(a.two_site)

    notes = pd.read_parquet(a.outdir / "notes.parquet")
    cohort = pd.read_csv(a.outdir / "cohort.csv", low_memory=False)
    if "subject_id" not in notes.columns:
        notes = notes.merge(cohort[["hadm_id", "subject_id"]].drop_duplicates("hadm_id"),
                            on="hadm_id", how="left")
    t2s = dict(zip(notes["text"], notes["subject_id"]))

    eval_pools, train_pools = X.load_cohort(a.outdir, a.pool, a.seed, a.mimic4_min_year,
                                            False, None, None)
    cells = {}
    for e in eras:
        f = a.workdir / f"cell_{a.objective}_{e}.npz"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        cells[e] = load_cell(f)

    # ---- evaluation queries: exactly as the cells were scored -------------
    log("rebuilding the evaluation pairs (same draw as the cells)")
    rng = np.random.default_rng(a.seed)
    ev, ev_subj = {}, {}
    for era in eras:
        pr, subj = build_set(X, ts, eval_pools[era], a.pool, rng, t2s, f"eval {era}")
        h = X.qhash(pr)
        stored = cells[era][0].get("qhashes", {}).get(era)
        if stored != h:
            raise SystemExit(f"eval {era}: rebuilt hash {h} != stored {stored}")
        ev[era], ev_subj[era] = pr, subj
        log(f"  eval {era}: hash {h} OK, {len(set(subj)):,} patients")

    # ---- tuning queries: training-pool patients only -----------------------
    log("building the tuning pairs from training-pool patients")
    trng = np.random.default_rng(a.tune_seed)
    tu = {}
    for era in eras:
        pr, subj = build_set(X, ts, train_pools[era], a.pool, trng, t2s, f"tune {era}")
        shared = set(subj) & set(ev_subj[era])
        if shared:
            raise SystemExit(f"tune {era}: {len(shared)} patient(s) also contribute "
                             "evaluation queries; the tuning set is not held out")
        tu[era] = pr
        log(f"  tune {era}: {len(pr):,} pairs, {len(set(subj)):,} patients, "
            "no patient shared with evaluation")

    # ---- indexes -----------------------------------------------------------
    log("indexing (stemming off and on)")
    idx = {}
    for stem in (False, True):
        for era in eras:
            for split, prs in (("tune", tu[era]), ("eval", ev[era])):
                idx[(split, era, stem)] = Index([d for d, _ in prs], [q for _, q in prs],
                                                stem, stemmer)

    # ---- check against the manuscript's BM25 --------------------------------
    print("\n" + "=" * 100)
    print("CHECK — manuscript setting recomputed here vs paper21c_robust_v2.py export")
    print("=" * 100)
    for era in eras:
        mine = idx[("eval", era, False)].rr(1.5, 0.75)
        f = Path(f"{a.check_bm25}.{era}.npy")
        if not f.exists():
            print(f"  {era}: {f} not found; check skipped (MRR here {mine.mean():.4f})")
            continue
        ref = np.load(f)
        diff = int(np.sum(np.abs(mine - ref) > 1e-6))
        print(f"  {era}: MRR here {mine.mean():.4f}, saved {ref.mean():.4f}, "
              f"{diff} of {len(ref):,} queries differ")
        if diff > 0.01 * len(ref):
            raise SystemExit(f"{era}: more than 1% of queries differ from the saved "
                             "BM25; this implementation does not reproduce the "
                             "manuscript's and nothing below should be used")

    # ---- tuning grid --------------------------------------------------------
    log(f"scoring {len(K1_GRID) * len(B_GRID) * 2} settings on tuning and evaluation queries")
    grid = []
    for stem in (False, True):
        for k1 in K1_GRID:
            for b in B_GRID:
                row = {"k1": k1, "b": b, "stem": stem}
                for split in ("tune", "eval"):
                    for era in eras:
                        row[f"{split}_{era}"] = float(idx[(split, era, stem)].rr(k1, b).mean())
                    row[f"{split}_mean"] = float(np.mean([row[f"{split}_{e}"] for e in eras]))
                grid.append(row)
    best = max(grid, key=lambda r: r["tune_mean"])
    sel = (best["k1"], best["b"], best["stem"])

    print("\n" + "=" * 100)
    print("TUNING — MRR@10 on held-out tuning queries, top 10 settings")
    print("=" * 100)
    print("  " + "k1".rjust(5) + "b".rjust(6) + "stem".rjust(7)
          + "".join(f"tune {e}".rjust(14) for e in eras) + "tune mean".rjust(12))
    for r in sorted(grid, key=lambda r: -r["tune_mean"])[:10]:
        print(f"  {r['k1']:>5.1f}{r['b']:>6.1f}{('yes' if r['stem'] else 'no'):>7}"
              + "".join(f"{r[f'tune_{e}']:>14.4f}" for e in eras) + f"{r['tune_mean']:>12.4f}")
    print(f"\n  SELECTED: k1 = {sel[0]}, b = {sel[1]}, stemming {'on' if sel[2] else 'off'}")

    # ---- evaluation ---------------------------------------------------------
    settings = dict(NAMED)
    settings[f"tuned ({sel[0]}/{sel[1]}{', stemmed' if sel[2] else ''})"] = sel
    results: dict = {"selected": {"k1": sel[0], "b": sel[1], "stem": sel[2]},
                     "evaluation": {}, "grid": grid, "versus_models": {}}
    print("\n" + "=" * 100)
    print("EVALUATION QUERIES — each setting scored once")
    print("=" * 100)
    print("  " + "setting".ljust(44) + "era".ljust(8) + "MRR".rjust(8)
          + "".join(f"r@{k}".rjust(8) for k in KS))
    tuned_rr = {}
    for name, (k1, b, stem) in settings.items():
        for era in eras:
            rr = idx[("eval", era, stem)].rr(k1, b)
            if name.startswith("tuned"):
                tuned_rr[era] = rr
            vals = {"MRR": float(rr.mean()), **{f"r@{k}": float(hit_at(rr, k).mean()) for k in KS}}
            results["evaluation"][f"{name}|{era}"] = vals
            print(f"  {name:<44}{era:<8}{vals['MRR']:>8.4f}"
                  + "".join(f"{vals[f'r@{k}']:>8.4f}" for k in KS))
    for era in eras:
        col = [r[f"eval_{era}"] for r in grid]
        print(f"  {'whole grid, min to max (descriptive only)':<44}{era:<8}"
              f"{min(col):>8.4f} to {max(col):.4f}")
        results["evaluation"][f"grid_range|{era}"] = [min(col), max(col)]

    # ---- tuned BM25 against the encoders, patient-clustered -----------------
    doses = sorted((set(cells[eras[0]][1]) & set(cells[eras[1]][1])) - {0})
    top = doses[-1]
    print("\n" + "=" * 100)
    print(f"EVERY MODEL MINUS TUNED BM25, step {top:,}, patient-clustered 95% intervals")
    print("=" * 100)
    for era in eras:
        other = [x for x in eras if x != era][0]
        base = np.asarray(cells[era][1][0][era], np.float64)
        own = np.asarray(cells[era][1][top][era], np.float64)
        cross = np.asarray(cells[other][1][top][era], np.float64)
        R0 = tuned_rr[era]
        print(f"\n  {era} records")
        print("    " + "metric".ljust(11) + "unadapted - BM25".rjust(28)
              + "cross - BM25".rjust(28) + "own - BM25".rjust(28))
        for mname, fn in (("MRR", None), *[(f"recall@{k}", k) for k in KS]):
            R = R0 if fn is None else hit_at(R0, fn)
            row = f"    {mname:<11}"
            for nm, v in (("unadapted", base), ("cross", cross), ("own", own)):
                V = v if fn is None else hit_at(v, fn)
                m, lo, hi = boot_cluster(V - R, ev_subj[era])
                row += f"{m:+.4f}{star(lo, hi)}[{lo:+.4f},{hi:+.4f}]".rjust(28)
                results["versus_models"][f"{era}|{mname}|{nm}"] = [m, lo, hi]
            print(row)
        np.save(a.out.with_suffix(f".tuned.{era}.npy"), R0)

    print("\n" + "=" * 100)
    print("READING IT")
    print("=" * 100)
    print("""
  Report the tuned setting as the BM25 baseline and the three named defaults
  beside it, with the statement that k1, b and stemming were chosen on
  held-out queries from training-pool patients and scored once on the
  evaluation queries. The grid range shows how much the choice matters; it was
  not used to choose.

  None of this bears on D. BM25 is the same in every cell, so it cannot create
  or remove the asymmetry. It bears on the lexical-task statement in the
  Discussion and replaces the 'BM25 was untuned' limitation.
""")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, default=float))
    with a.out.with_suffix(".grid.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid[0].keys()))
        w.writeheader()
        w.writerows(grid)
    print(f"wrote {a.out}")
    print(f"wrote {a.out.with_suffix('.grid.csv')}")
    print(f"wrote {a.out.with_suffix('.tuned.<era>.npy')} for {', '.join(eras)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
