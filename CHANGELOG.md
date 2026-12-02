# Changelog

## v2.0.0 — 2026-12-02

Matches the six-run manuscript ("Local contrastive adaptation of clinical
retrieval encoders transfers asymmetrically between documentation eras for
same-note-derived queries: experimental study").

- Every arm trained six times (seeds 42 to 47) under one pinned environment,
  through `code/run_expand_v3.sh`: the primary encoder, pooled training,
  e5-base-v2, pubmedbert-base-embeddings, MIMIC-III placeholders removed, the
  MIMIC-III CareVue/MetaVision split and the cohorts within MIMIC-IV.
- BM25 tuned under the dense protocol, reciprocal-rank fusion, the single two-era
  index, enlarged candidate pools and cross-note-derived queries from radiology
  impressions (`paper21c_expand_eval_v2.py`).
- `paper21c_expand_eval_v3.py`: the same evaluation with ties ordered
  independently of the target, and the tie frequencies; v2 counted ties in the
  target's favor. Only fused retrieval changed, by at most 0.006 in MRR@10.
- `paper21c_levels_v1.py`: absolute retrieval levels from the stored ranks.
- `prep/`: the cohort builder, the note-category check and
  `paper21c_cohort_flow_v1.py`, which recounts the note selection from the raw
  files and matches `cohort.csv` exactly.
- `analysis/`: the scripts that compute the manuscript's derived numbers,
  tables and Figure 1 from `results/`.
- `results/`: the aggregate result files of the six-run analysis.
- Version 1.0.0 is moved, unchanged, to `archive/v1.0.0/`.

## v1.0.0 — 2026-11-19

First release, matching the submitted manuscript.

The code is the code that produced the reported results, unmodified. It is the
v8 run of 18-19 November 2026: nine cells, 11.3 hours wall clock, every gate and
both verifications passed.

Nothing from any earlier run is included. Every cell produced before the
calendar restriction was in place is contaminated by cross-corpus record overlap
and must not be used; those workdirs (`paper21c_x`, `_v5`, `_v6`, `_v7`) are not
reproduced here and no number from them appears in the manuscript.
