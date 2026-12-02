#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1", "pyarrow==26.0.1",
#     "python-dateutil==4.0.0", "tzdata==2026.6"]
# ///
"""
PINNED COPY (Paper 21, 25 Nov 2026): paper21c_m3split_v1.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (none). Computation unchanged.

Paper 21: build the notes file for the MIMIC-III split by ICU information system.

    uv run paper21c_m3split_v2.py \
        --icustays ~/physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz

Seconds to a minute. Reads notes.parquet, cohort.csv and ICUSTAYS. Writes
notes_m3split.parquet beside notes.parquet (hadm_id, subject_id, corpus, text)
and a JSON summary. Prints no note text.

RULES, FIXED BEFORE ANY CELL IS TRAINED
---------------------------------------
  * MIMIC-III discharge summaries only, at least 400 characters (the design's
    filter).
  * Each admission is labelled from ICUSTAYS.DBSOURCE: carevue only ->
    mimic3_carevue, metavision only -> mimic3_metavision.
  * Dropped: admissions with stays under both systems or with DBSOURCE 'both';
    admissions with no ICU stay.
  * Dropped: every patient with admissions under both systems, so the
    patient-level split of the runner keeps each patient on one side.
  * The cell runner then splits patients into evaluation and training pools
    within each side exactly as for the other eras.

The near-duplicate gate (paper21c_overlap_v4.py on this file) must pass before
any cell is trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

MIN_CHARS = 400


def main() -> int:
    p = argparse.ArgumentParser(description="MIMIC-III split by ICU system (v1)")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--icustays", type=Path, required=True)
    p.add_argument("--name", default="notes_m3split.parquet")
    a = p.parse_args()

    for f in (a.outdir / "notes.parquet", a.outdir / "cohort.csv", a.icustays):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    notes = pd.read_parquet(a.outdir / "notes.parquet")
    cohort = pd.read_csv(a.outdir / "cohort.csv", low_memory=False)
    cohort = cohort.drop_duplicates(subset="hadm_id", keep="first")
    bring = [c for c in ("subject_id", "corpus") if c not in notes.columns]
    if bring:
        n0 = len(notes)
        notes = notes.merge(cohort[["hadm_id", *bring]], on="hadm_id", how="left")
        if len(notes) != n0:
            raise SystemExit("the cohort merge changed the note count")
    notes = notes.dropna(subset=["subject_id", "text", "corpus", "hadm_id"])
    m3 = notes[(notes["corpus"] == "mimic3") & (notes["text"].str.len() >= MIN_CHARS)].copy()
    m3["hadm_id"] = m3["hadm_id"].astype("int64")
    if m3["hadm_id"].duplicated().any():
        raise SystemExit("more than one MIMIC-III note per admission; the split "
                         "labels admissions, so this must be resolved first")

    icu = pd.read_csv(a.icustays)
    icu.columns = [c.upper() for c in icu.columns]
    for c in ("HADM_ID", "DBSOURCE"):
        if c not in icu.columns:
            raise SystemExit(f"ICUSTAYS has no {c}")
    src = icu.groupby("HADM_ID")["DBSOURCE"].agg(
        lambda s: frozenset(s.astype(str).str.lower()))

    def label(h):
        s = src.get(h)
        if s is None:
            return "no_icu_stay"
        if s == frozenset({"carevue"}):
            return "mimic3_carevue"
        if s == frozenset({"metavision"}):
            return "mimic3_metavision"
        return "mixed"

    m3["corpus"] = m3["hadm_id"].map(label)
    n_label = m3["corpus"].value_counts().to_dict()
    keep = m3[m3["corpus"].isin(["mimic3_carevue", "mimic3_metavision"])]
    per_pat = keep.groupby("subject_id")["corpus"].nunique()
    both = set(per_pat[per_pat > 1].index)
    out = keep[~keep["subject_id"].isin(both)][["hadm_id", "subject_id", "corpus", "text"]]
    out = out.reset_index(drop=True)
    if (out.groupby("subject_id")["corpus"].nunique() > 1).any():
        raise SystemExit("a patient is still on both sides; stopping")

    dest = a.outdir / a.name
    out.to_parquet(dest, index=False)
    summ = {"labels_before_exclusion": {k: int(v) for k, v in n_label.items()},
            "patients_in_both_systems_dropped": len(both),
            "notes_dropped_with_them": int(keep["subject_id"].isin(both).sum()),
            "final": {c: {"notes": int((out["corpus"] == c).sum()),
                          "patients": int(out.loc[out["corpus"] == c, "subject_id"].nunique())}
                      for c in ("mimic3_carevue", "mimic3_metavision")},
            "file": str(dest)}
    (a.outdir / (Path(a.name).stem + "_summary.json")).write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
