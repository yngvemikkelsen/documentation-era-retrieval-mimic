# Reproducing the six-run analysis

Everything below assumes the PhysioNet downloads under your own credentials (see
**Data access** in `README.md`). The paths are the ones the reported run used;
change them to suit and pass them explicitly rather than relying on defaults.

---

## 1. Prepare the cohort and notes files

```bash
uv run prep/paper21a_domain_ladder_v13.py --stage cohort --outdir ~/projects/paper21a/out
uv run prep/paper21c_add_note_category_v3.py --outdir ~/projects/paper21a/out
```

The first writes `cohort.csv` and `notes.parquet`: MIMIC-III discharge summaries,
longest note per admission; MIMIC-IV-Note discharge summaries for admissions with an
ICU stay whose earliest possible real admission year is after 2012. The second
checks note categories by exact-text joins and writes `notes_with_category.parquet`
beside the notes file without changing it.

The runner then keeps only MIMIC-IV notes in anchor-year groups from 2014 onward
(`--mimic4-min-year 2013`, set as `MINYEAR` in `run_expand_v3.sh`): 26,203 of the
37,055 MIMIC-IV notes. The recount below reports every step.

To recount the selection from the raw files and check it against `cohort.csv`
(about 3 to 6 minutes, CPU only; prints and writes counts only):

```bash
uv run prep/paper21c_cohort_flow_v1.py --out results/cohort_flow_v1.json
```

## 2. Train and evaluate: the six-run expansion

The wrapper runs from its own folder, so keep the scripts in `code/` together. It
reads `two_site.py` from `$HOME/projects/paper9/`; edit `TWO_SITE` and the other paths at the top of
the script if yours differ.

```bash
bash code/run_expand_v3.sh smoke    # optional: every stage on tiny pools
bash code/run_expand_v3.sh          # the run; resumable, re-issue to continue
```

Stages, in order:

| Stage | What runs |
|---|---|
| 0 | Preflight: scripts, data, software versions, model commits, disk |
| 1 | Primary encoder, seeds 42 to 47, checkpoints kept, then a leak audit |
| 2 | Pooled training (9,000 notes per era), seeds 42 to 47, checkpoints kept, leak audit |
| 3 | MIMIC-III CareVue/MetaVision split: notes file, near-duplicate gate, seeds 42 to 47 |
| 4 | e5-base-v2, seeds 42 to 47, checkpoints kept, leak audit |
| 5 | Cohorts within MIMIC-IV, seeds 42 to 47, leak audit |
| 6 | pubmedbert-base-embeddings, seeds 42 to 47, leak audit |
| 7 | MIMIC-III placeholders removed, seeds 42 to 47, leak audit |
| 8 | Contrasts, patient-clustered intervals, between-run summaries, record flux |
| 9 | BM25 under the dense protocol at seeds 42 to 47, then the per-query diagnostics |
| 10 | Evaluation of every kept checkpoint (`paper21c_expand_eval_v2.py`) |

A collapsed cell is not replaced, because runs must pair across arms; the wrapper
stops and names it. Every leak audit must find no contaminated evaluated target.

## 3. Re-evaluations after the run

Absolute levels from the stored ranks:

```bash
uv run code/paper21c_levels_v1.py --ranks ~/projects/paper21e_store/ranks.npz \
    --out results/levels_v1.json
```

The evaluation under a tie rule that does not depend on the target, from the stored
score matrices (encodes nothing). Its gate 7 requires the optimistic ranks to equal
the v2 ranks exactly in every condition it rebuilds. Run it from `code/`:

```bash
cd code
P=~/projects
MP=""; MIX=""; E5=""
for S in 42 43 44 45 46 47; do MP="$MP,$S=$P/paper21e_mpnet_seed$S"; MIX="$MIX,$S=$P/paper21e_mpnet_mix_seed$S"; E5="$E5,$S=$P/paper21e_e5_seed$S"; done
UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --python 3.12.13 paper21c_expand_eval_v3.py \
    --two-site $P/paper9/two_site.py --outdir $P/paper21a/out \
    --mpnet-runs "${MP#,}" --mpnet-mix-runs "${MIX#,}" --e5-runs "${E5#,}" \
    --bm25proto $P/paper21e_results/bm25proto_v3.json --store $P/paper21e_store \
    --scores-from-store --tie-rule random --out $P/paper21e_results/expand_eval_v3_random.json
```

## 4. The manuscript's numbers, tables and Figure 1

From `analysis/`, on the `results/` folder:

```bash
uv run paper21c_merge_eval_v1.py --results ../results
uv run paper21c_rev_numbers_v1.py ../results
uv run paper21c_tables_v1.py ../results
uv run paper21c_figure1_v1.py ../results ../results/derived
```

These read aggregate files only and run in seconds. On the files in this
repository they reproduce `results/expand_eval_v3_merged.json` and every file in
`results/derived/` exactly.
