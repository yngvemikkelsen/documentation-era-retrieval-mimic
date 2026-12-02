# documentation-era-retrieval-mimic

Analysis code and aggregate results for:

> Mikkelsen Y. **Local contrastive adaptation of clinical retrieval encoders
> transfers asymmetrically between documentation eras for same-note-derived
> queries: experimental study.** Manuscript submitted for publication, 2026.

The study asks whether adapting a dense retrieval encoder on one documentation
era transfers equally to records written in another era, inside one institution.
It is a complete within-unit 2×2 on discharge summaries from Beth Israel
Deaconess Medical Center, reached through MIMIC-III (2001–2012) and
MIMIC-IV-Note (2014 onward): each era supplies the training notes in turn, and
both eras are evaluated in every cell. Every arm was trained six times (seeds
42 to 47).

This repository holds the code that produced the reported results and the
aggregate result files from which every value in the manuscript is taken.
**It holds no clinical text and no per-note or per-query data of any kind.**

Version 2.0.0 corresponds to the six-run manuscript. The single-run code and
results of version 1.0.0 are kept unchanged under `archive/v1.0.0/`; no number
from them appears in the current manuscript.

---

## What is here

```
prep/       building the cohort and notes files from the PhysioNet downloads
code/       the six-run pipeline, exactly as it ran, and the two re-evaluations
analysis/   the manuscript's derived numbers, tables and Figure 1 from results/
results/    aggregate result files only: counts, means, intervals and summaries
archive/    version 1.0.0, unchanged
REPRODUCE.md  the run order, the gates and the commands
```

### `prep/`

| File | What it does |
|---|---|
| `paper21a_domain_ladder_v13.py` | Writes `cohort.csv` and `notes.parquet` (`--stage cohort`; the other stages belong to a separate study). The note-selection code is identical in versions 2 to 13 of this script. |
| `paper21c_add_note_category_v3.py` | Joins each note to its note category in the source files by exact text, under three candidate keys, and reports the match rate of each. |
| `paper21c_cohort_flow_v1.py` | Recounts the notes left after each selection step from the raw files and checks the result against `cohort.csv`. Reads note text only to measure its length. |

### `code/`

| File | What it does |
|---|---|
| `run_expand_v3.sh` | The single entry point of the six-run expansion: preflight, the seven trained arms at seeds 42 to 47, a leak audit after each, the contrasts, the BM25 protocol, the diagnostics and the evaluation of the kept checkpoints. Resumable; stops at the first failure and says why. |
| `paper21c_crossover_v9.py` | The cell runner: patient-level split, query construction, contrastive fine-tuning, per-query evaluation at each checkpoint. Computes what v8 computes unless `--exclude-near-dup-targets` is given. |
| `paper21c_crossover_v8.py` | The previous cell runner. Its data and query functions are loaded by the BM25, diagnostic, robustness, leak-audit and evaluation scripts. |
| `two_site.py` | The query convention (`sentences`, `build_df`, `narrative_query`, `is_prose`), imported from the companion cross-site study. |
| `paper21c_m3split_v2.py` | Builds the MIMIC-III CareVue/MetaVision split. |
| `paper21c_overlap_v5.py` | Near-duplicate detection with a planted-duplicate control; loaded by the cell runner and the leak audit. |
| `paper21c_leakcheck_v4.py` | Per-run audit: no evaluated target may have a near-duplicate among the other era's training notes. |
| `paper21c_repro_v2.py` | Compares re-trained cells with earlier ones and logs the size of any difference. |
| `paper21c_margin_v2.py` | The contrasts b, c and d and the check that b = c + d. |
| `paper21c_asym_v2.py` | The asymmetry D within one run. |
| `paper21c_interaction_v2.py` | The interaction I alongside D. |
| `paper21c_mixed_v2.py` | The pooled-training arm against both single-era arms. |
| `paper21c_flux_v2.py` | Records entering and leaving the top 10 under each model change. |
| `paper21c_robust_v3.py` | Patient-clustered intervals and the untuned BM25 baseline. |
| `paper21c_seeds_v2.py` | Between-run summaries across the six training runs. |
| `paper21c_bm25tune_v2.py` | The BM25 implementation and tuning grid. |
| `paper21c_bm25proto_v3.py` | BM25 tuned under the dense protocol at each run and era. |
| `paper21c_diag_v2.py` | Per-query diagnostics and direct standardization of D. |
| `paper21c_expand_eval_v2.py` | Evaluation of every kept checkpoint: lexical and fused systems, the single two-era index, the enlarged pools and the cross-note-derived queries. |
| `paper21c_expand_eval_v3.py` | The same evaluation from the stored score matrices, under a tie rule that does not depend on the target, with tie frequencies. Its optimistic ranks must equal the v2 ranks exactly (gate 7). |
| `paper21c_levels_v1.py` | Absolute retrieval levels per system, condition and era from the stored ranks. |

### `analysis/`

| File | What it does |
|---|---|
| `paper21c_merge_eval_v1.py` | Combines the v3 evaluation with the v2 dense enlarged-pool values that v3 could not recompute. |
| `paper21c_rev_numbers_v1.py` | Normalized shortfalls, record exits, recovery under pooled training, the pooled-training thresholds, the fused-system contrasts and the tie summary. |
| `paper21c_tables_v1.py` | Every value in Tables 2 to 5 and Supplementary Tables S1 to S6. |
| `paper21c_figure1_v1.py` | Figure 1 and the values it plots. |

Run on `results/`, these four scripts reproduce `results/expand_eval_v3_merged.json`
and the files in `results/derived/` exactly.

### `results/`

| File or folder | Contents |
|---|---|
| `*_seeds_summary.json/.csv/.log` | Between-run summaries for each trained arm: mpnet (primary), e5, pubmed, scrub (MIMIC-III placeholders removed), m3split (periods within MIMIC-III), within (cohorts within MIMIC-IV). |
| `contrasts/` | Per-run contrasts, asymmetry, interaction, pooled training and record flux. |
| `robust/` | Per-run patient-clustered intervals for the primary and second encoders. |
| `leak/` | Per-run leak audits; every one passed. |
| `repro2/`, `reprodiag/`, `reprodiag2/`, `repro*_status.txt` | Run-to-run reproducibility checks on the training hardware. |
| `bm25proto_v3.json` | BM25 settings selected at each run and era. |
| `diag_v2.json/.csv` | Per-query diagnostics, summarized by tertile and standardized. |
| `expand_eval_v2.json/.csv` | Evaluation of every kept checkpoint, ties counted in the target's favor. |
| `expand_eval_v3_random.json/.csv/.log` | The same evaluation with ties ordered independently of the target, and the tie frequencies. |
| `expand_eval_v3_merged.json` | What the manuscript reports from the evaluation pipeline. |
| `levels_v1.json/.csv` | Absolute retrieval levels. |
| `cohort_flow_v1.json` | Note counts at each selection step. |
| `derived/` | `rev_numbers.json`, `tables.json`, `figure1_values.json`, `Figure1.png`, `Figure1.tif`. |

Logs record local paths of the machine the run used; they contain no clinical text.

---

## Data access

The two corpora are not redistributed here and cannot be. Both are available
from PhysioNet to credentialed investigators who have completed the required
training and signed the data use agreement:

- MIMIC-III v1.4 — https://doi.org/10.13026/C2XW26
- MIMIC-IV v3.1 — https://doi.org/10.13026/kpb9-mt58
- MIMIC-IV-Note v2.2 — https://doi.org/10.13026/1n74-ne17

---

## Requirements

Every script carries a PEP 723 header, so `uv run <script>` resolves its own
dependencies. The pipeline scripts pin exact versions: Python 3.12.13,
torch 2.15.0, transformers 5.24.1, numpy 2.5.5, pandas 3.1.1, tokenizers 0.23.3.
`run_expand_v3.sh` runs uv offline and checks the versions and the three model
commits before any work:

- `sentence-transformers/all-mpnet-base-v2` at e8c3b32edf5434bc2275fc9bab85f82640a19130
- `intfloat/e5-base-v2` at f52bf8ec8c7124536f0efb74aca902b2995e5bcd
- `NeuML/pubmedbert-base-embeddings` at b79526d6ef3645e0df4530322e266f24c829f5ef

The reported runs used an Apple M2 Max with the PyTorch Metal Performance
Shaders backend.

---

## Reproducibility, stated accurately

**Not bit-identical.** On the training hardware two runs of the same script with
the same seeds gave different per-query ranks at the first checkpoint, although
the unadapted baseline was identical (`reprodiag2/`). Each arm was therefore
trained six times, with seeds 42 to 47, each changing both the training seed and
the draw of training notes, and the manuscript reports between-run intervals.

**Two interval types.** Between-run t intervals are conditional on the fixed
evaluation queries; patient-clustered bootstrap intervals are conditional on the
trained encoders. The manuscript reports both for the primary estimand.

**Ties.** The training-run evaluation ranks by sorting, which does not depend on
which candidate is the target. `paper21c_expand_eval_v2.py` counted ties in the
target's favor; `paper21c_expand_eval_v3.py` orders them by a fixed random order
of documents and reports how often they occur. Only fused retrieval had ties
that changed a value, by at most 0.006 in MRR@10. The dense enlarged-pool scores
were stored at half precision, so v3 does not recompute those; their values come
from v2.

**Defaults.** Several scripts default their paths to folders under `~/projects/`.
Pass the paths explicitly, as `run_expand_v3.sh` does.

---

## License

MIT, see `LICENSE`. The license covers this code only. The MIMIC corpora are
governed by the PhysioNet data use agreement.
