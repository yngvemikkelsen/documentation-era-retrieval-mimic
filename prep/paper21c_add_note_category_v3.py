#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "numpy", "pyarrow"]
# ///
"""
Add the note category to the existing cohort without touching it.

    uv run paper21c_add_note_category_v1.py --outdir ~/projects/paper21a/out

Writes notes_with_category.parquet beside notes.parquet. The original is opened
read-only and never rewritten: the per-query reciprocal ranks on disk are keyed
to the exact row order and content of notes.parquet, so changing it would make
every cell in the 2x2 unusable.

WHY
---
The own-corpus advantage decomposes into an era-independent floor of about
+0.03, present in both corpora at matched register, plus a MIMIC-III-only
subpopulation at +0.1430 that carries 74% of MIMIC-III's total. Second-person
register locates that subpopulation but does not cause it: MIMIC-IV's
zero-second-person notes (n=113) sit at +0.0023, so the same register value
produces nothing there. With all properties held against each other the
surviving MIMIC-III predictors are structural -- caps runs -0.0358
[-0.0635,-0.0086] and colon labels -0.0259 [-0.0490,-0.0029] -- and the register
strata are non-monotone, which is what a categorical variable looks like when
measured through a continuous proxy.

Zero second person, few caps runs, few colon labels, telegraphic prose: that is a
note-category description. MIMIC-III's extract spans Nursing, Physician,
Radiology and discharge summaries; MIMIC-IV-Note holds discharge summaries and
radiology. Note-type composition is the live candidate and the cohort file has no
column for it.

HOW THE JOIN IS CHECKED RATHER THAN ASSUMED
-------------------------------------------
Whether an exact-text join works depends on what the extract did to `text`, which
this script determines instead of taking on trust. It tries three keys in order
and reports the match rate for each:

  exact        the text verbatim -- works if the extract stored raw note text
  normalised   whitespace collapsed -- works if the extract normalised it
  prefix       first 200 characters, normalised -- works if the text was truncated

A key is accepted only if it matches at least --min-match of the rows (default
95%). If none reaches that, nothing is written and the rates are reported, which
localises what the extract changed.

Raw sources are streamed in chunks and only the hashes present in the cohort are
retained, so memory does not scale with NOTEEVENTS. Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import re
import sys
import time
from pathlib import Path

import pandas as pd

WS_RE = re.compile(r"\s+")
PREFIX_N = 200
CHUNK = 50_000

M3_PATTERNS = ("NOTEEVENTS*.csv*", "noteevents*.csv*")
M4_FILES = {"discharge": "Discharge summary", "radiology": "Radiology"}
SKIP_DIRS = {"Library", "Applications", ".Trash", "node_modules", ".git", ".venv",
             "site-packages", "Pictures", "Music", "Movies", ".cache", ".cargo"}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def keys(t: str) -> tuple[str, str, str]:
    """The three candidate join keys for one text."""
    norm = WS_RE.sub(" ", t).strip()
    return (hashlib.sha1(t.encode("utf-8", "replace")).hexdigest(),
            hashlib.sha1(norm.encode("utf-8", "replace")).hexdigest(),
            hashlib.sha1(norm[:PREFIX_N].encode("utf-8", "replace")).hexdigest())


def find_files(roots: list[Path], depth: int) -> dict[str, list[Path]]:
    """Bounded search for the raw note sources."""
    found: dict[str, list[Path]] = {"mimic3": [], "discharge": [], "radiology": []}

    def walk(d: Path, level: int):
        if level > depth:
            return
        try:
            entries = list(d.iterdir())
        except (PermissionError, OSError):
            return
        for e in entries:
            if e.is_dir():
                if e.name not in SKIP_DIRS and not e.name.startswith("."):
                    walk(e, level + 1)
            else:
                low = e.name.lower()
                if "_detail" in low or "detail." in low:
                    continue            # discharge_detail / radiology_detail hold
                                        # per-field metadata, not note text
                if low.startswith("noteevents") and ".csv" in low:
                    found["mimic3"].append(e)
                elif low.startswith("discharge") and ".csv" in low:
                    found["discharge"].append(e)
                elif low.startswith("radiology") and ".csv" in low:
                    found["radiology"].append(e)

    for r in roots:
        if r.exists():
            walk(r, 0)
    return found


def opentext(p: Path):
    if p.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", errors="replace")
    return open(p, encoding="utf-8", errors="replace")


def col(df: pd.DataFrame, *names: str) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def scan(path: Path, need: set[str], fixed: str | None,
         hits: dict[str, str], clash: set[str], with_desc: bool = False) -> None:
    """Stream one raw source, keeping only categories for texts in the cohort.
    Fills hits (hash -> category) over all three key kinds, and records in clash
    any hash two raw notes claim with different categories. That matters for the
    prefix key above all: MIMIC notes of the same kind often share a boilerplate
    opening, so a colliding prefix would silently take the first category seen."""
    rows = 0
    with opentext(path) as fh:
        for chunk in pd.read_csv(fh, chunksize=CHUNK, low_memory=False,
                                 dtype=str, on_bad_lines="skip"):
            rows += len(chunk)
            tcol = col(chunk, "text")
            if tcol is None:
                log(f"    skip {path.name}: no text column (columns are "
                    f"{list(chunk.columns)})")
                return
            if fixed is not None:
                cats = [fixed] * len(chunk)
            else:
                ccol = col(chunk, "category", "note_type")
                dcol = col(chunk, "description") if with_desc else None
                if ccol is None:
                    log(f"    skip {path.name}: no category/note_type column")
                    return
                base = chunk[ccol].fillna("?").astype(str).str.strip()
                if dcol is not None:
                    desc = chunk[dcol].fillna("").astype(str).str.strip()
                    cats = [f"{b} / {d}" if d else b for b, d in zip(base, desc)]
                else:
                    cats = base.tolist()
            for t, c in zip(chunk[tcol].fillna(""), cats):
                for k in keys(t):
                    if k not in need:
                        continue
                    if k not in hits:
                        hits[k] = c
                    elif hits[k] != c:
                        clash.add(k)
    log(f"    {path.name}: {rows:,} rows scanned, {len(hits):,} cohort hashes matched")


def main() -> int:
    p = argparse.ArgumentParser(description="Join note category onto the cohort")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--mimic3-notes", type=Path, default=None,
                   help="NOTEEVENTS.csv(.gz); auto-discovered when omitted")
    p.add_argument("--mimic4-discharge", type=Path, default=None)
    p.add_argument("--mimic4-radiology", type=Path, default=None)
    p.add_argument("--search-root", type=Path, action="append", default=None,
                   help="where to look for the raw files; repeatable")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--min-match", type=float, default=0.95)
    p.add_argument("--allow-partial", action="store_true",
                   help="write the column even when a corpus did not match; its "
                        "notes are marked UNMATCHED")
    p.add_argument("--with-description", action="store_true",
                   help="append MIMIC-III DESCRIPTION to CATEGORY. Off by default: "
                        "DESCRIPTION has hundreds of values and would shatter the "
                        "categories into strata too small to estimate d in")
    p.add_argument("--out-name", default="notes_with_category.parquet")
    a = p.parse_args()

    src = a.outdir / "notes.parquet"
    if not src.exists():
        raise SystemExit(f"missing {src}")
    notes = pd.read_parquet(src)
    log(f"cohort: {len(notes):,} notes, columns {list(notes.columns)}")
    if "text" not in notes.columns:
        raise SystemExit("notes.parquet has no text column")
    existing = [c for c in ("category", "note_type") if c in notes.columns]
    if existing:
        log(f"  note: already carries {existing}; writing a copy anyway is harmless "
            "but the stratifier would have found it")

    log("hashing cohort texts under all three candidate keys")
    k_exact, k_norm, k_pref = [], [], []
    for t in notes["text"].astype(str):
        e, n, pr = keys(t)
        k_exact.append(e)
        k_norm.append(n)
        k_pref.append(pr)
    need = set(k_exact) | set(k_norm) | set(k_pref)
    log(f"  {len(need):,} distinct hashes to look for")

    roots = a.search_root or [Path.home() / "physionet.org", Path.home() / "projects",
                              Path.home() / "data", Path.home() / "Documents",
                              Path.home() / "mimic", Path.home() / "Downloads",
                              Path.home()]
    sources: list[tuple[Path, str | None]] = []
    if a.mimic3_notes or a.mimic4_discharge or a.mimic4_radiology:
        if a.mimic3_notes:
            sources.append((a.mimic3_notes, None))
        if a.mimic4_discharge:
            sources.append((a.mimic4_discharge, M4_FILES["discharge"]))
        if a.mimic4_radiology:
            sources.append((a.mimic4_radiology, M4_FILES["radiology"]))
    else:
        log(f"searching for the raw note files under {', '.join(str(r) for r in roots)} "
            f"(depth {a.depth})")
        found = find_files(roots, a.depth)
        for kind, paths in found.items():
            for q in sorted(set(paths)):
                log(f"  found {kind}: {q}")
        if not any(found.values()):
            raise SystemExit(
                "no raw note files found.\n"
                "  Pass them directly, e.g.\n"
                "    --mimic3-notes /path/NOTEEVENTS.csv.gz \\\n"
                "    --mimic4-discharge /path/discharge.csv.gz \\\n"
                "    --mimic4-radiology /path/radiology.csv.gz\n"
                "  or widen the search with --search-root /path --depth 6")
        for q in sorted(set(found["mimic3"])):
            sources.append((q, None))
        for q in sorted(set(found["discharge"])):
            sources.append((q, M4_FILES["discharge"]))
        for q in sorted(set(found["radiology"])):
            sources.append((q, M4_FILES["radiology"]))

    log("scanning raw sources (streamed; memory does not scale with file size)")
    log("  the full MIMIC-III NOTEEVENTS is ~2.1M rows, so allow a few minutes")
    hits: dict[str, str] = {}
    clash: set[str] = set()
    for q, fixed in sources:
        if not q.exists():
            log(f"    skip {q}: not found")
            continue
        if len(hits) >= len(need):
            log(f"    skip {q.name}: every cohort hash is already matched")
            continue
        scan(q, need, fixed, hits, clash, a.with_description)

    rates, bad = {}, {}
    for name, ks in (("exact", k_exact), ("normalised", k_norm), ("prefix", k_pref)):
        hit = [k for k in ks if k in hits]
        rates[name] = len(hit) / max(len(ks), 1)
        bad[name] = sum(1 for k in hit if k in clash) / max(len(hit), 1)
    print("\n  join key match rates, and the share of matches whose key two raw notes")
    print("  claim with different categories")
    print("    " + "key".ljust(12) + "matched".rjust(10) + "ambiguous".rjust(12))
    for name in rates:
        print(f"    {name:<12}{rates[name]:>10.1%}{bad[name]:>12.1%}")

    ok = {n: r for n, r in rates.items() if bad[n] <= 0.01}
    if not ok:
        print("\n  Every key that matches is ambiguous for more than 1% of rows, so the\n"
              "  category it would assign is not reliable. Nothing written.")
        return 1
    if len(ok) < len(rates):
        log(f"  excluding ambiguous keys: "
            f"{', '.join(n for n in rates if n not in ok)}")
    best = max(ok, key=lambda n: ok[n])

    # Per corpus. A corpus near 100% and another near 0% means that corpus's raw
    # source was not read, not that the text was modified: the two have opposite
    # remedies, so they are reported apart.
    by_corpus: dict[str, float] = {}
    if "corpus" in notes.columns:
        kb = {"exact": k_exact, "normalised": k_norm, "prefix": k_pref}[best]
        arr = notes["corpus"].astype(str).to_numpy()
        print(f"\n  match rate per corpus, on the {best} key")
        for cname in sorted(set(arr)):
            idx = [i for i, c in enumerate(arr) if c == cname]
            r = sum(1 for i in idx if kb[i] in hits) / max(len(idx), 1)
            by_corpus[cname] = r
            print(f"    {cname:<12}{r:>10.1%}   ({len(idx):,} notes)")
        missing = [c for c, r in by_corpus.items() if r < a.min_match]
        fine = [c for c, r in by_corpus.items() if r >= a.min_match]
        if missing and fine:
            print(f"\n  {', '.join(fine)} matched but {', '.join(missing)} did not. Where a "
                  "note was found\n  the text is byte-identical, so the extract did not "
                  "modify it -- the raw source\n  for " + ", ".join(missing) +
                  " was simply not read. Check the 'found' lines above:\n"
                  "  MIMIC-IV-Note lives at physionet.org/files/mimic-iv-note/<ver>/note/,\n"
                  "  one level deeper than MIMIC-III, so widen --depth or pass\n"
                  "    --mimic4-discharge <path>/discharge.csv.gz \\\n"
                  "    --mimic4-radiology <path>/radiology.csv.gz")

    if rates[best] < a.min_match and not a.allow_partial:
        print(f"\n  No key reaches {a.min_match:.0%}. Nothing written.\n"
              "  If the per-corpus rates above show one corpus matched and another did\n"
              "  not, the remedy is the missing raw source, not the join key. If every\n"
              "  corpus is low on all three keys, the extract changed the text beyond\n"
              "  whitespace and the category has to come from the extract step instead,\n"
              "  so send the script that built notes.parquet.\n"
              "  To proceed with the corpora that did match, add --allow-partial: the\n"
              "  rest is marked UNMATCHED, the within-corpus category test still runs,\n"
              "  and the matched-category and composition tests are skipped for want of\n"
              "  the second corpus.")
        return 1

    ks = {"exact": k_exact, "normalised": k_norm, "prefix": k_pref}[best]
    log(f"using the {best} key at {rates[best]:.1%}"
        + ("  (partial, by request)" if rates[best] < a.min_match else ""))
    out = notes.copy()
    out["category"] = [hits.get(k, "UNMATCHED") for k in ks]
    if len(out) != len(notes) or not out["text"].equals(notes["text"]):
        raise SystemExit("row order or content changed; refusing to write")

    dest = a.outdir / a.out_name
    out.to_parquet(dest, index=False)
    print(f"\n  wrote {dest}")
    print(f"  rows {len(out):,} (unchanged), order preserved, {src.name} untouched\n")
    print("  category mix")
    for corpus, g in out.groupby("corpus"):
        print(f"    {corpus}")
        vc = g["category"].value_counts()
        for name, n in vc.head(12).items():
            print(f"      {str(name)[:44]:<46}{n:>8,}{n / len(g):>8.1%}")
        if len(vc) > 12:
            print(f"      ... and {len(vc) - 12} more")
    print("\n  next:")
    print("    uv run paper21c_mechanism_strata_v3.py "
          "--two-site ~/projects/paper9/two_site.py \\")
    print(f"        --workdir ~/projects/paper21c_x --notes-name {a.out_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
