#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.1"]
# ///
"""
Paper 21: the note-selection flow behind notes.parquet, step by step.

    uv run paper21c_cohort_flow_v1.py

Recomputes, from the raw PhysioNet files, how many discharge summaries survive
each selection step of the cohort builder (paper21a_domain_ladder v2-v13, whose
build_mimic3 / build_mimic4 / stage_cohort code is identical), and checks the
result against the admissions actually in cohort.csv. Trains nothing. Reads note
text only to measure its length; prints and writes counts only, never text.

MIMIC-III (NOTEEVENTS, ADMISSIONS, ICUSTAYS)
  1 notes in the discharge summary category
  2 not flagged ISERROR
  3 linked to an admission (HADM_ID present)
  4 one per admission (the longest note kept)
  5 admission present in ADMISSIONS
  6 longest note at least 400 characters           (the training/evaluation rule)
  also: how many of these admissions have no ICU stay

MIMIC-IV-Note discharge + MIMIC-IV (admissions, patients, icustays)
  1 discharge notes with note_type starting "DS"
  2 linked to an admission
  3 one per admission
  4 admission present in admissions
  5 admission has at least one ICU stay
  6 per-admission real-year lower bound after 2012
       lower bound = first year of anchor_year_group + (admission year - anchor_year)
  7 longest note at least 400 characters
  8 anchor_year_group starting 2014 or later        (the 2014-onward restriction)

CHECKS
  * the admissions after step 6 (MIMIC-IV) and step 5 (MIMIC-III) are compared,
    as sets, with the admissions of each corpus in cohort.csv
  * the smallest real-year lower bound among the cohort's MIMIC-IV admissions,
    and the number at or before 2012

Output: --out (JSON) and the same table on screen. About 3-6 minutes, CPU only,
most of it spent streaming the two note files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CHUNK = 200_000
LAST_MIMIC3_YEAR = 2012
MIN_CHARS = 400


def find(root: Path, *names: str) -> Path:
    for name in names:
        for stem in (name, name.lower(), name.upper()):
            for sub in ("", "hosp", "icu", "core", "note"):
                for suf in (".csv.gz", ".csv"):
                    p = (root / sub / f"{stem}{suf}") if sub else (root / f"{stem}{suf}")
                    if p.exists():
                        return p
    raise SystemExit(f"cannot find {names} under {root}")


def read(path: Path, usecols) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c.lower() in usecols, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    return df


def stream_notes(path: Path, keep_cols: set, filt) -> pd.DataFrame:
    """Stream a note file; keep the id columns and the text LENGTH only."""
    parts = []
    for ch in pd.read_csv(path, usecols=lambda c: c.lower() in keep_cols | {"text"},
                          chunksize=CHUNK, low_memory=False):
        ch.columns = [c.lower() for c in ch.columns]
        ch = filt(ch)
        ch["n_char"] = ch["text"].astype(str).str.len()
        ch.loc[ch["text"].isna(), "n_char"] = 0
        parts.append(ch.drop(columns=["text"]))
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic3", type=Path, default=Path("~/physionet.org/files/mimiciii/1.4"))
    p.add_argument("--mimic4", type=Path, default=Path("~/physionet.org/files/mimiciv/3.1"))
    p.add_argument("--mimic4-notes", type=Path, default=Path("~/physionet.org/files/mimic-iv-note/2.2/note"))
    p.add_argument("--cohort", type=Path, default=Path("~/projects/paper21a/out/cohort.csv"))
    p.add_argument("--out", type=Path, default=Path("~/projects/paper21e_results/cohort_flow_v1.json"))
    a = p.parse_args()
    m3root, m4root = a.mimic3.expanduser(), a.mimic4.expanduser()
    m4notes, cohort_p, out = a.mimic4_notes.expanduser(), a.cohort.expanduser(), a.out.expanduser()
    for x in (m3root, m4root, m4notes, cohort_p):
        if not x.exists():
            raise SystemExit(f"missing {x}")
    res = {"mimic3": [], "mimic4": [], "checks": {}}

    def step(corpus, label, df, key="hadm_id"):
        n_rows = int(len(df))
        n_adm = int(df[key].nunique()) if key in df.columns else None
        res[corpus].append({"step": label, "rows": n_rows, "admissions": n_adm})
        print(f"  {corpus}  {label:<58} rows {n_rows:>9,}" + (f"   admissions {n_adm:>8,}" if n_adm is not None else ""))

    cohort = pd.read_csv(cohort_p, usecols=lambda c: c in {"hadm_id", "corpus", "year_group"}, low_memory=False)
    print(f"cohort.csv: {len(cohort):,} rows; by corpus {cohort['corpus'].value_counts().to_dict()}")

    # ------------------------------------------------------------- MIMIC-III
    print("\nMIMIC-III")
    n3 = stream_notes(find(m3root, "NOTEEVENTS"), {"subject_id", "hadm_id", "category", "iserror"},
                      lambda c: c[c["category"].astype(str).str.strip().str.lower() == "discharge summary"])
    step("mimic3", "1 discharge summary category", n3)
    n3 = n3[n3["iserror"].isna()] if "iserror" in n3.columns else n3
    step("mimic3", "2 not flagged as error", n3)
    n3 = n3.dropna(subset=["hadm_id"]).copy()
    n3["hadm_id"] = n3["hadm_id"].astype("int64")
    step("mimic3", "3 linked to an admission", n3)
    n3 = n3.sort_values("n_char", ascending=False).drop_duplicates("hadm_id")
    step("mimic3", "4 one per admission (longest)", n3)
    adm3 = read(find(m3root, "ADMISSIONS"), {"subject_id", "hadm_id"})
    n3 = n3.merge(adm3, on=["subject_id", "hadm_id"], how="inner")
    step("mimic3", "5 admission present in ADMISSIONS", n3)
    icu3 = set(read(find(m3root, "ICUSTAYS"), {"hadm_id"})["hadm_id"].dropna().astype("int64"))
    c3 = set(cohort.loc[cohort["corpus"] == "mimic3", "hadm_id"].astype("int64"))
    s3 = set(n3["hadm_id"])
    res["checks"]["mimic3_cohort_admissions"] = len(c3)
    res["checks"]["mimic3_step5_equals_cohort"] = s3 == c3
    res["checks"]["mimic3_in_cohort_not_step5"] = len(c3 - s3)
    res["checks"]["mimic3_in_step5_not_cohort"] = len(s3 - c3)
    n3 = n3[n3["n_char"] >= MIN_CHARS]
    step("mimic3", f"6 longest note at least {MIN_CHARS} characters", n3)
    res["checks"]["mimic3_final_without_icu_stay"] = int((~n3["hadm_id"].isin(icu3)).sum())

    # ------------------------------------------------------------- MIMIC-IV
    print("\nMIMIC-IV")
    n4 = stream_notes(find(m4notes, "discharge"), {"subject_id", "hadm_id", "note_type"},
                      lambda c: c)
    step("mimic4", "0 all discharge notes", n4)
    if "note_type" in n4.columns:
        n4 = n4[n4["note_type"].astype(str).str.upper().str.startswith("DS")]
    step("mimic4", "1 note_type DS", n4)
    n4 = n4.dropna(subset=["hadm_id"]).copy()
    n4["hadm_id"] = n4["hadm_id"].astype("int64")
    step("mimic4", "2 linked to an admission", n4)
    n4 = n4.sort_values("n_char", ascending=False).drop_duplicates("hadm_id")
    step("mimic4", "3 one per admission (longest)", n4)
    adm4 = read(find(m4root, "admissions"), {"subject_id", "hadm_id", "admittime"})
    pat4 = read(find(m4root, "patients"), {"subject_id", "anchor_year", "anchor_year_group"})
    n4 = n4.merge(adm4, on=["subject_id", "hadm_id"], how="inner")
    step("mimic4", "4 admission present in admissions", n4)
    icu4 = set(read(find(m4root, "icustays"), {"hadm_id"})["hadm_id"].dropna().astype("int64"))
    n4 = n4[n4["hadm_id"].isin(icu4)].merge(pat4, on="subject_id", how="left")
    step("mimic4", "5 admission has an ICU stay", n4)
    band_lo = n4["anchor_year_group"].astype(str).str.extract(r"(\d{4})")[0].astype(float)
    offset = pd.to_datetime(n4["admittime"], errors="coerce").dt.year - n4["anchor_year"]
    n4["real_year_lower"] = band_lo + offset
    n4["band_lo"] = band_lo
    n4 = n4[n4["real_year_lower"] > LAST_MIMIC3_YEAR]
    step("mimic4", f"6 real-year lower bound after {LAST_MIMIC3_YEAR}", n4)
    c4 = set(cohort.loc[cohort["corpus"] == "mimic4", "hadm_id"].astype("int64"))
    s4 = set(n4["hadm_id"])
    res["checks"]["mimic4_cohort_admissions"] = len(c4)
    res["checks"]["mimic4_step6_equals_cohort"] = s4 == c4
    res["checks"]["mimic4_in_cohort_not_step6"] = len(c4 - s4)
    res["checks"]["mimic4_in_step6_not_cohort"] = len(s4 - c4)
    # lower bound for the cohort's own MIMIC-IV admissions, computed independently of step 6
    allc = adm4[adm4["hadm_id"].isin(c4)].merge(pat4, on="subject_id", how="left")
    lo_c = (allc["anchor_year_group"].astype(str).str.extract(r"(\d{4})")[0].astype(float)
            + pd.to_datetime(allc["admittime"], errors="coerce").dt.year - allc["anchor_year"])
    res["checks"]["mimic4_cohort_min_real_year_lower"] = float(lo_c.min())
    res["checks"]["mimic4_cohort_n_lower_at_or_before_2012"] = int((lo_c <= LAST_MIMIC3_YEAR).sum())
    res["checks"]["mimic4_cohort_by_band"] = allc["anchor_year_group"].astype(str).value_counts().sort_index().to_dict()
    n4 = n4[n4["n_char"] >= MIN_CHARS]
    step("mimic4", f"7 longest note at least {MIN_CHARS} characters", n4)
    res["checks"]["mimic4_step7_min_lower_by_band"] = {
        str(k): float(v) for k, v in n4.groupby("anchor_year_group")["real_year_lower"].min().items()}
    n4 = n4[n4["band_lo"] >= 2014]
    step("mimic4", "8 anchor_year_group 2014 or later", n4)

    print("\nCHECKS")
    for k, v in res["checks"].items():
        print(f"  {k:<44} {v}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
