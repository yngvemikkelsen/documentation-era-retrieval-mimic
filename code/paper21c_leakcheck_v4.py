#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1",
#     "python-dateutil==4.0.0", "tzdata==2026.6"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_leakcheck_v3.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (paper21c_crossover_v8, paper21c_overlap_v5). Computation unchanged unless stated below.

VERSION 4 — WHAT CHANGED FROM v3
  1. The training set of each cell is taken from the SHA-1 list the cell stores
     (v7 and v8 cells), not rebuilt with a random generator. v3 rebuilt it with
     --seed, which is right only when the training sample used the split seed;
     at training seeds 43-47 it would audit the wrong notes. Every stored SHA-1
     must be found in the rebuilt held-out pools, or the audit stops.
  2. Every cell in --workdir is audited, including the pooled (mixed) cell. Each
     era's evaluated targets are compared with the cell's training notes that
     come from any other era. Same-era notes are patient-disjoint by the split.
  3. --within, --split-year and --notes-name, for the within-era and ICU-system
     cells. --train-pool is no longer needed.
  4. No note text is printed (--show removed). --json writes the counts.

How many of the 1,000 evaluated documents were in the other era's training set?

    uv run paper21c_leakcheck_v4.py --two-site ~/projects/paper9/two_site.py

No GPU, no model, no training. Reads notes.parquet, cohort.csv and the stored
cells.

WHY THIS AND NOT A RE-RUN
-------------------------
paper21c_overlap_v2.py established that MIMIC-III and MIMIC-IV share source
documents: 115 pairs at Jaccard 0.50 or above, against zero within MIMIC-III
under identical settings. That is a property of the two corpora.

It is not yet a property of THIS experiment. Contamination can only bias a
result if a contaminated document was actually evaluated. The cells evaluate
1,000 documents per era, drawn from a patient-disjoint evaluation pool, and the
training sets hold 20,000 notes drawn from the complementary pool. A leak
requires one specific coincidence: a document that is among era A's 1,000
evaluated targets AND whose twin is among era B's 20,000 training notes.

This script counts those documents exactly. The count, not an argument about
probability, is what decides whether the cells have to be re-run.

WHY THE RECONSTRUCTION CAN BE TRUSTED
-------------------------------------
Nothing here re-implements the experiment's sampling. The crossover script is
imported and its own load_cohort, build_pairs and qhash are called, with the
same seed, in the same order. The evaluation rng is created once and consumed in
era order exactly as the crossover script consumes it; the training rng is
created fresh per era exactly as prep_contrastive creates it.

The reconstruction is then CHECKED, not assumed. Each cell stores a SHA-256
fingerprint of its query list. If the reconstructed fingerprint does not match
the stored one, the run aborts and reports the mismatch: a reconstruction that
is not byte-identical to the experiment cannot be used to audit it.

WHAT IT MEASURES, AND WHAT IT DOES NOT
--------------------------------------
Measured: each evaluated target against every training note of the other era,
by the same near-duplicate detector, imported from paper21c_overlap_v2.py.

Not measured: patient-level overlap that shares no text. The same patient can
appear in both corpora through different admissions. No text comparison can see
that, and only a date restriction excludes it.

Conservative on the training side: the training notes are compared as whole
notes, not as the query-stripped targets the model actually saw. Whole notes
contain more text, so a match is easier to find, not harder.

EXIT CODE (new in v2)
---------------------
    0   no evaluated document was in the other era's training set
    2   at least one was, so the cells carry contamination

v1 always returned 0, so a run script could not act on the result. A calling
script must stop on 2: the count is the whole point of running this.

READING THE RESULT
------------------
  0 contaminated targets   The corpora overlap; this experiment did not sample
                           any of it. Nothing to re-run. Report the count.
  few contaminated targets Report the count, and the bound it puts on the
                           effect: one query moving from rank 11+ to rank 1
                           moves a 1,000-query mean by 0.001.
  many                     Re-run with those documents removed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(path: Path, name: str):
    """Import a sibling script so its functions are reused, not re-implemented."""
    if not path.exists():
        raise SystemExit(
            f"{name} not found at {path}\n"
            f"Put paper21c_crossover_v5.py and paper21c_overlap_v2.py in the same "
            f"directory as this script, or pass --crossover / --overlap.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    p = argparse.ArgumentParser(
        description="Exact count of evaluated documents present in another "
                    "era's part of a cell's training set (v4)")
    p.add_argument("--two-site", type=Path,
                   default=Path.home() / "projects" / "paper9" / "two_site.py")
    p.add_argument("--crossover", type=Path,
                   default=HERE / "paper21c_crossover_v8.py")
    p.add_argument("--overlap", type=Path, default=HERE / "paper21c_overlap_v5.py",
                   help="the detector whose functions are reused: the same detector "
                        "the run gated on")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--workdir", type=Path, required=True,
                   help="every cell_<objective>_*.npz in it is audited")
    p.add_argument("--eras", default="mimic3,mimic4")
    p.add_argument("--objective", default="contrastive")
    p.add_argument("--pool", type=int, default=1000,
                   help="must equal the --pool the cells were run with")
    p.add_argument("--seed", type=int, default=42, help="split and query seed")
    p.add_argument("--mimic4-min-year", type=int, default=None)
    p.add_argument("--scrub-deid", action="store_true")
    p.add_argument("--within", default=None)
    p.add_argument("--split-year", type=int, default=None)
    p.add_argument("--notes-name", default="notes.parquet")
    p.add_argument("--min-shared", type=int, default=8,
                   help="sketch values shared before an exact score. 8 of 64 is "
                        "an estimated Jaccard near 0.13, far below the 0.50 that "
                        "counts as a duplicate")
    p.add_argument("--dup-threshold", type=float, default=0.50)
    p.add_argument("--max-postings", type=int, default=1000)
    p.add_argument("--export", type=Path, default=None,
                   help="CSV of contaminated query indices, for an exclusion re-run")
    p.add_argument("--json", type=Path, default=None, help="write the counts here")
    a = p.parse_args()

    eras = [e.strip() for e in a.eras.split(",") if e.strip()]
    if len(eras) != 2:
        raise SystemExit("--eras needs exactly two")

    X = load_module(a.crossover, "paper21c_crossover_v8")
    O = load_module(a.overlap, "paper21c_overlap_v5")
    tag = X.cell_tag(a.scrub_deid)
    cells = sorted(f for f in a.workdir.glob(f"cell_{a.objective}_*{tag}.npz")
                   if a.scrub_deid or not f.stem.endswith("_scrubbed"))
    if not cells:
        raise SystemExit(f"no cell_{a.objective}_*{tag}.npz in {a.workdir}")

    log("loading two_site.py and the cohort")
    ts = X.load_two_site(a.two_site)
    eval_pools, train_pools = X.load_cohort(
        a.outdir, a.pool, a.seed, a.mimic4_min_year, a.scrub_deid, a.within,
        a.split_year, a.notes_name)
    for e in eras:
        if e not in eval_pools:
            raise SystemExit(f"no evaluation pool for era {e!r}; "
                             f"have {sorted(eval_pools)}")

    # ---- the evaluated targets, rebuilt as the crossover script builds them ----
    log("rebuilding the evaluation pairs")
    rng = np.random.default_rng(a.seed)
    pairs_by_era, hashes = {}, {}
    for era in eras:
        texts = eval_pools[era]
        take = min(len(texts), a.pool * 3)
        sel = [texts[i] for i in rng.choice(len(texts), take, replace=False)]
        pr = X.build_pairs(ts, sel)[: a.pool]
        pairs_by_era[era] = pr
        hashes[era] = X.qhash(pr)
        log(f"  {era}: {len(pr):,} pairs, hash {hashes[era]}")

    # ---- every held-out training note, by SHA-1, with the era it came from ----
    by_sha: dict[str, set] = {}
    text_of: dict[str, str] = {}
    for era, texts in train_pools.items():
        for t in texts:
            h = X.sha1_text(t)
            by_sha.setdefault(h, set()).add(era)
            text_of[h] = t
    multi = sum(1 for v in by_sha.values() if len(v) > 1)
    if multi:
        print(f"  NOTE: {multi} training-note text(s) occur verbatim in more than one "
              "era's training pool")

    print("\n" + "=" * 92)
    print("RECONSTRUCTION AND TRAINING-SAMPLE CHECK")
    print("=" * 92)
    samples = {}
    for f in cells:
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"].item()))
        for e2 in eras:
            stored = meta.get("qhashes", {}).get(e2)
            if stored != hashes[e2]:
                raise SystemExit(
                    f"{f.name}: stored query hash {stored} for {e2}, rebuilt "
                    f"{hashes[e2]}. The rebuilt query list is not the one the cell "
                    "evaluated; the audit cannot proceed. Check --pool, --seed, "
                    "--mimic4-min-year, --scrub-deid, --within, --split-year and "
                    "--notes-name against the cell.")
        if "train_sha1" not in z.files:
            raise SystemExit(f"{f.name} stores no training-sample SHA-1 list (a cell "
                             "from before v7); v4 cannot audit it")
        sha = [str(x) for x in z["train_sha1"]]
        missing = [h for h in set(sha) if h not in by_sha]
        if missing:
            raise SystemExit(f"{f.name}: {len(missing)} of its training notes are not "
                             "in any held-out training pool rebuilt here. The cohort "
                             "differs from the run's; the audit cannot proceed.")
        samples[f.name] = (meta.get("train_on"), sha)
        print(f"  {f.name}: query hashes match; {len(sha):,} training notes, all "
              "found in the rebuilt held-out pools")

    # ---- the census: each era's targets against every OTHER era's training notes ----
    print("\n" + "=" * 92)
    print("EVALUATED TARGETS FOUND IN ANOTHER ERA'S PART OF A TRAINING SET")
    print("=" * 92)
    vocab: dict[str, int] = {}
    sk_targets = {}
    for era in eras:
        targets = [t for t, _ in pairs_by_era[era]]
        sk_targets[era] = [O.sketch(O.shingles(x, vocab)) for x in targets]
    done_sets: dict = {}
    summary, rows = {}, []
    for name, (train_on, sha) in samples.items():
        for era in eras:
            other = sorted({h for h in set(sha) if era not in by_sha[h]
                            or len(by_sha[h]) > 1})
            key = (era, hash(tuple(other)))
            if key in done_sets:
                hit = done_sets[key]
                print(f"\n  {name}: {era} targets against {len(other):,} notes from "
                      f"other eras: same note set as an earlier cell, {len(hit)} hit(s)")
            else:
                targets = [t for t, _ in pairs_by_era[era]]
                tsel = [text_of[h] for h in other]
                log(f"{name}: {era} targets ({len(targets):,}) against "
                    f"{len(tsel):,} training notes from other eras")
                if tsel:
                    sk_r = O.build(tsel, vocab, f"{name} other-era train")
                    cand = O.candidates(sk_targets[era], sk_r, a.min_shared,
                                        a.max_postings)
                    O.report(f"{era} evaluated targets against {name} other-era "
                             "training notes", cand,
                             lambda i: O.shingles(targets[i], vocab),
                             lambda j: O.shingles(tsel[j], vocab),
                             targets, tsel, 20, a.dup_threshold, 0, None)
                    hit = sorted({i for (i, j) in cand
                                  if O.jaccard(O.shingles(targets[i], vocab),
                                               O.shingles(tsel[j], vocab))
                                  >= a.dup_threshold})
                    del sk_r, cand
                else:
                    hit = []
                done_sets[key] = hit
            summary[f"{name}:{era}"] = {"train_on": train_on, "other_era_notes": len(other),
                                        "contaminated": len(hit), "query_indices": hit}
            rows += [(name, era, i) for i in hit]
            print(f"  >>> {name}: {len(hit)} of {len(pairs_by_era[era]):,} {era} "
                  "evaluated targets are near-duplicates of a training note from "
                  "another era")

    tot = sum(v["contaminated"] for v in summary.values())
    rc = 2 if tot else 0
    print("\n" + "=" * 92)
    for k, v in summary.items():
        print(f"  {k:<52} {v['contaminated']:>4} contaminated "
              f"(bound on MRR {v['contaminated'] / max(a.pool, 1):.4f})")
    print(f"\n  EXIT {rc} — " + ("PASS. No evaluated document was in another era's "
                               "part of any training set." if rc == 0 else
                               f"FAIL. {tot} contaminated evaluated target(s)."))
    print("  Not addressed: patient-level overlap without shared text, which only the "
          "date restriction excludes.")
    print("=" * 92)
    if a.json:
        a.json.write_text(json.dumps({"workdir": str(a.workdir), "exit": rc,
                                      "cells": summary}, indent=1))
    if a.export and rows:
        import csv
        with open(a.export, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cell", "era", "query_index"])
            w.writerows(rows)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
