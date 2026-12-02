#!/usr/bin/env bash
# Paper 21 — the expansion run, version 3: every arm of the manuscript at training
# seeds 42-47 under one pinned software environment, then the evaluation.
#
#   bash run_expand_v3.sh           # resumes the v2 run; about 55 h left at 29 Nov
#   bash run_expand_v3.sh smoke     # every stage on tiny pools (not needed to resume)
#
# Run from the folder holding the scripts. Re-issuing the same command resumes:
# finished cells are skipped (the training script checks their configuration AND
# their software versions), passed gates are recorded and not repeated. Stop with
# Ctrl-C just after a "cell done" line.
#
# WHAT CHANGED FROM v2
#   1. Training uses paper21c_crossover_v9.py. Without the new option it computes
#      exactly what v8 computes, and it resumes the v8 cells already on disk.
#   2. The within-era control trains with --exclude-near-dup-targets 0.5: every
#      held-out MIMIC-IV training note whose Jaccard with an evaluated target of
#      the other band is >= 0.50 is removed before sampling. Both bands are
#      MIMIC-IV, so no date restriction can separate them; the v2 leak audit
#      found one such target at seed 42 (Jaccard 0.52) and stopped the run.
#      The leak audit still runs after every seed, unchanged.
#   3. A within-era workdir holding cells made without the exclusion is renamed
#      to <workdir>_unfiltered (kept, not deleted) before training starts.
#
# WHAT CHANGED FROM v1
#   1. Every script is a pinned copy (exact versions in its header). uv runs
#      offline (UV_OFFLINE=1), so nothing newer can be installed during the run,
#      and the Hugging Face Hub is offline, so no model can be re-downloaded.
#      Stage 0 checks the versions and the three model commits before any work.
#   2. The comparison with the manuscript's old cells no longer stops the run.
#      On the Apple GPU two identical runs are not bit-identical (diagnostic of
#      25 Nov 2026), so the comparison is logged with its size. Different query
#      fingerprints or different training samples still stop the run: those are
#      data errors, not run-to-run variation.
#   3. The three controls are added at seeds 42-47: within-era MIMIC-IV,
#      PubMedBERT, placeholders removed. So every number in the paper comes
#      from one environment.
#   4. A leak audit (paper21c_leakcheck_v4.py) runs on every workdir after its
#      cells are trained, at every seed. Any contaminated evaluated target stops
#      the run.
#   5. The analyses are rerun on the new cells: contrasts, patient-clustered
#      intervals, seed summaries, BM25 protocol (paper21c_bm25proto_v3.py, whose
#      selections the evaluation then uses), diagnostics.
#
# ORDER
#   0  preflight: scripts, data, software versions, model commits, disk
#   1  MPNet primary          seeds 42-47, checkpoints kept     + leak audit
#   2  MPNet pooled           seeds 42-47, checkpoints kept     + leak audit
#   3  MIMIC-III ICU split    notes file, near-duplicate gate, seeds 42-47, kept
#   4  E5                     seeds 42-47, checkpoints kept     + leak audit
#   5  within-era MIMIC-IV    seeds 42-47                       + leak audit
#   6  PubMedBERT             seeds 42-47                       + leak audit
#   7  placeholders removed   seeds 42-47                       + leak audit
#   8  contrasts, clustered intervals, seed summaries, record flux
#   9  BM25 protocol at seeds 42-47, then the per-query diagnostics
#  10  evaluation of every kept checkpoint
# Checkpoints of the controls (5-7) are kept only with KEEP_CONTROLS=1, because
# they need about 63 GB more. Their per-query ranks at every checkpoint are kept
# in any case; that is all the manuscript reports for them.
#
# A cell that collapses is NOT replaced: seeds must pair across arms. The run
# stops and says which cell collapsed.

set -uo pipefail

MODE="${1:-full}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
P="$HOME/projects"
TWO_SITE="$P/paper9/two_site.py"
OUT="$P/paper21a/out"
ICU="$HOME/physionet.org/files/mimiciii/1.4/ICUSTAYS.csv.gz"
NOTEEV="$HOME/physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz"
RAD4="$HOME/physionet.org/files/mimic-iv-note/2.2/note/radiology.csv.gz"
MPNET="sentence-transformers/all-mpnet-base-v2"
E5="intfloat/e5-base-v2"
PUBMED="NeuML/pubmedbert-base-embeddings"
SEEDS="42 43 44 45 46 47"
POOL=1000; SPLITSEED=42; MINYEAR=2013; STEPS=2500; CKPTS="250,500,1000,2500"
TRAINPOOL_CROSS=18000; TRAINPOOL_SPLIT=8000
TRAINPOOL_WITHIN=8000; SPLITYEAR=2016        # as computed by the v8 preflight
KEEP_CONTROLS="${KEEP_CONTROLS:-0}"
RES="$P/paper21e_results"; LOGDIR="$RES/logs"; STORE="$P/paper21e_store"
LEAK="$RES/leak"; CON="$RES/contrasts"; ROB="$RES/robust"; REP="$RES/repro2"
mkdir -p "$RES" "$LOGDIR" "$LEAK" "$CON" "$ROB/mpnet" "$ROB/e5" "$REP"

# The pinned environment: versions and model commits recorded on 25 Nov 2026.
PY=3.12.13
WANT_ENV="python 3.12.13|torch 2.15.0|transformers 5.24.1|numpy 2.5.5|pandas 3.1.1|tokenizers 0.23.3"
COMMIT_MPNET=e8c3b32edf5434bc2275fc9bab85f82640a19130
COMMIT_E5=f52bf8ec8c7124536f0efb74aca902b2995e5bcd
COMMIT_PUBMED=b79526d6ef3645e0df4530322e266f24c829f5ef
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

stamp() { date "+%Y-%m-%d %H:%M:%S"; }
die() { echo; echo "### $(stamp)  STOPPED: $*"; exit 1; }
say() { echo "### $(stamp)  $*"; }
run() { uv run --python "$PY" "$@"; }        # every script through its pinned header

# ------------------------------------------------------------------ preflight
say "STAGE 0  preflight"
for f in paper21c_crossover_v9.py paper21c_crossover_v8.py paper21c_expand_eval_v2.py paper21c_m3split_v2.py \
         paper21c_repro_v2.py paper21c_overlap_v5.py paper21c_bm25tune_v2.py \
         paper21c_margin_v2.py paper21c_asym_v2.py paper21c_interaction_v2.py \
         paper21c_robust_v3.py paper21c_seeds_v2.py paper21c_mixed_v2.py \
         paper21c_flux_v2.py paper21c_leakcheck_v4.py paper21c_bm25proto_v3.py \
         paper21c_diag_v2.py; do
  [ -f "$HERE/$f" ] || die "missing $HERE/$f"
done
for f in "$TWO_SITE" "$OUT/notes.parquet" "$OUT/cohort.csv" "$ICU" "$NOTEEV" "$RAD4"; do
  [ -e "$f" ] || die "missing $f"
done
ENVF="$P/paper21c_logs/v8_preflight.env"
if [ -f "$ENVF" ]; then
  grep -q "^TRAINPOOL_WITHIN=$TRAINPOOL_WITHIN$" "$ENVF" && grep -q "^SPLITYEAR=$SPLITYEAR$" "$ENVF" \
    || die "$ENVF does not say TRAINPOOL_WITHIN=$TRAINPOOL_WITHIN and SPLITYEAR=$SPLITYEAR"
fi
envcheck() {   # envcheck <model> <expected commit>
  local got; got=$(run paper21c_crossover_v9.py --print-env --model "$1" 2>/dev/null) \
    || die "the pinned environment does not start offline for $1. Send the output of:
       uv run --python $PY paper21c_crossover_v9.py --print-env --model $1"
  local line
  IFS='|' read -ra WANT <<< "$WANT_ENV"
  for line in "${WANT[@]}"; do
    echo "$got" | grep -qx "$line" || die "environment: expected '$line', got:
$got"
  done
  echo "$got" | grep -q "commit $2$" || die "model $1: expected commit $2, got:
$(echo "$got" | tail -1)"
}
envcheck "$MPNET" "$COMMIT_MPNET"
envcheck "$E5" "$COMMIT_E5"
envcheck "$PUBMED" "$COMMIT_PUBMED"
say "environment and the three model commits are as pinned"

cells() {   # cells <workdir> <log name> <keep 0|1> <args...>
  local wd="$1" name="$2" keep="$3"; shift 3
  local k=(); [ "$keep" = 1 ] && k=(--keep-checkpoints)
  say "TRAIN $name -> $wd"
  run paper21c_crossover_v9.py --two-site "$TWO_SITE" --outdir "$OUT" --workdir "$wd" \
      --seed "$SPLITSEED" ${k[@]+"${k[@]}"} "$@" 2>&1 | tee "$LOGDIR/$name.log"
}
check_cells() {   # check_cells <workdir> <tag> <cell names...>: complete, not collapsed
  local wd="$1" tag="$2"; shift 2
  run --with numpy==2.5.5 python - "$wd" "$tag" "$@" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
wd, tag = Path(sys.argv[1]), sys.argv[2]
for name in sys.argv[3:]:
    f = wd / f"cell_contrastive_{name}{tag}.npz"
    if not f.exists():
        print(f"MISSING {f}"); sys.exit(1)
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
    if m.get("collapsed_at_step") is not None:
        print(f"COLLAPSED {f} at step {m['collapsed_at_step']}"); sys.exit(1)
    if m.get("partial"):
        print(f"INCOMPLETE {f}"); sys.exit(1)
print("OK")
PY
}
compare_old() {   # compare_old <old cell> <new cell> <label>: logged, not a gate
  [ -f "$1" ] || { echo "$3 no-old-cell" >> "$RES/repro2_status.txt"; return 0; }
  run paper21c_repro_v2.py --old "$1" --new "$2" --json "$REP/$3.json" > "$REP/$3.log" 2>&1
  local rc=$?
  echo "$3 $rc" >> "$RES/repro2_status.txt"
  echo "    vs the manuscript's old cell: $(tail -1 "$REP/$3.log")"
  case $rc in
    2) die "$3: the query fingerprints differ from the old cell. Send $REP/$3.log";;
    5) die "$3: the training sample differs from the old cell. Send $REP/$3.log";;
  esac
  return 0
}
leak() {   # leak <workdir> <label> <args...>: stops the run on any contaminated target
  local wd="$1" label="$2"; shift 2
  local flag="$LEAK/$label.passed"
  if [ -f "$flag" ] && [ -z "$(find "$wd" -maxdepth 1 -name 'cell_*.npz' -newer "$flag")" ]; then
    return 0
  fi
  say "leak audit $label"
  run paper21c_leakcheck_v4.py --two-site "$TWO_SITE" --outdir "$OUT" --workdir "$wd" \
      --pool "$POOL" --seed "$SPLITSEED" --json "$LEAK/$label.json" "$@" \
      > "$LEAK/$label.log" 2>&1
  local rc=$?
  tail -2 "$LEAK/$label.log" | head -1
  [ $rc -eq 0 ] || die "leak audit $label exited $rc; read $LEAK/$label.log"
  touch "$flag"
}

# ====================================================================== SMOKE
if [ "$MODE" = smoke ]; then
  [ -f "$P/paper21c_bm25proto_v2.json" ] || die "missing $P/paper21c_bm25proto_v2.json (smoke only)"
  SM="$P/paper21e_smoke2"; rm -rf "$SM"; mkdir -p "$SM"
  LEAK="$SM/leak"; mkdir -p "$LEAK"
  SMOKE_ARGS="--pool 24 --train-pool 200 --con-steps 4 --con-checkpoints 2,4 --con-batch 4 --warmup 2"
  LK=(--pool 24)
  cells "$SM/mp" smoke2_mp 1 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$MPNET" --cells contrastive:mimic3,contrastive:mimic4 || die "smoke mpnet"
  cells "$SM/mix" smoke2_mix 1 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$MPNET" --cells contrastive:mixed || die "smoke mixed"
  cells "$SM/e5" smoke2_e5 1 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$E5" --query-prefix "query: " --passage-prefix "passage: " \
      --cells contrastive:mimic3,contrastive:mimic4 || die "smoke e5"
  cells "$SM/within" smoke2_within 0 --train-seed 43 $SMOKE_ARGS --model "$MPNET" \
      --within mimic4 --split-year $SPLITYEAR --eras mimic4_early,mimic4_late \
      --exclude-near-dup-targets 0.5 \
      --cells contrastive:mimic4_early,contrastive:mimic4_late || die "smoke within"
  cells "$SM/pubmed" smoke2_pubmed 0 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$PUBMED" --cells contrastive:mimic3,contrastive:mimic4 || die "smoke pubmed"
  cells "$SM/scrub" smoke2_scrub 0 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$MPNET" --scrub-deid --cells contrastive:mimic3,contrastive:mimic4 || die "smoke scrub"
  for d in mp e5 pubmed; do check_cells "$SM/$d" "" mimic3 mimic4 || die "smoke $d cells"; done
  check_cells "$SM/mix" "" mixed || die "smoke mixed cell"
  check_cells "$SM/within" "" mimic4_early mimic4_late || die "smoke within cells"
  check_cells "$SM/scrub" _scrubbed mimic3 mimic4 || die "smoke scrub cells"
  # the resume check: a second call must skip both cells
  cells "$SM/mp" smoke2_mp_resume 1 --train-seed 43 --mimic4-min-year $MINYEAR $SMOKE_ARGS \
      --model "$MPNET" --cells contrastive:mimic3,contrastive:mimic4
  [ "$(grep -c "SKIP contrastive" "$LOGDIR/smoke2_mp_resume.log")" -eq 2 ] \
      || die "smoke: the resume did not skip the two finished cells"
  leak "$SM/mp" smoke_mp "${LK[@]}" --mimic4-min-year $MINYEAR
  leak "$SM/mix" smoke_mix "${LK[@]}" --mimic4-min-year $MINYEAR
  leak "$SM/within" smoke_within "${LK[@]}" --within mimic4 --split-year $SPLITYEAR \
      --eras mimic4_early,mimic4_late
  leak "$SM/scrub" smoke_scrub "${LK[@]}" --mimic4-min-year $MINYEAR --scrub-deid
  run paper21c_m3split_v2.py --outdir "$OUT" --icustays "$ICU" --name notes_m3split_smoke.parquet \
      2>&1 | tee "$LOGDIR/smoke2_m3split.log" || die "smoke m3split"
  cells "$SM/split" smoke2_split 1 --train-seed 43 $SMOKE_ARGS --model "$MPNET" \
      --notes-name notes_m3split_smoke.parquet --eras mimic3_carevue,mimic3_metavision \
      --cells contrastive:mimic3_carevue,contrastive:mimic3_metavision || die "smoke split"
  check_cells "$SM/split" "" mimic3_carevue mimic3_metavision || die "smoke split cells"
  leak "$SM/split" smoke_split "${LK[@]}" --notes-name notes_m3split_smoke.parquet \
      --eras mimic3_carevue,mimic3_metavision
  say "SMOKE contrasts"
  for d in mp e5 pubmed; do
    run paper21c_margin_v2.py --workdir "$SM/$d" > "$SM/margin_$d.log" 2>&1 || die "smoke margin $d"
    run paper21c_asym_v2.py --workdir "$SM/$d" --out "$SM/asym_$d.json" > /dev/null 2>&1 || die "smoke asym $d"
  done
  run paper21c_interaction_v2.py --workdir "$SM/scrub" --scrubbed > /dev/null 2>&1 || die "smoke interaction scrub"
  run paper21c_mixed_v2.py --workdir "$SM/mp" --mixdir "$SM/mix" > /dev/null 2>&1 || die "smoke mixed_v2"
  run paper21c_robust_v3.py --two-site "$TWO_SITE" --outdir "$OUT" --workdir "$SM/e5" \
      --pool 24 --seed $SPLITSEED --mimic4-min-year $MINYEAR --out "$SM/robust_e5.json" \
      > "$SM/robust_e5.log" 2>&1 || die "smoke robust_v3; read $SM/robust_e5.log"
  run paper21c_bm25proto_v3.py --help > /dev/null 2>&1 || die "smoke bm25proto_v3 does not start"
  run paper21c_diag_v2.py --help > /dev/null 2>&1 || die "smoke diag_v2 does not start"
  say "SMOKE evaluation"
  run paper21c_expand_eval_v2.py --two-site "$TWO_SITE" --outdir "$OUT" \
      --mpnet-runs "43=$SM/mp" --mpnet-mix-runs "43=$SM/mix" \
      --e5-runs "43=$SM/e5" --bm25proto "$P/paper21c_bm25proto_v2.json" --pool 24 --step 4 \
      --large-seed 43 --large-sizes 36,48 --rad-pool 24 --smoke \
      --store "$SM/store" --out "$SM/eval_smoke.json" 2>&1 | tee "$LOGDIR/smoke2_eval.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "smoke evaluation failed; read $LOGDIR/smoke2_eval.log"
  rm -f "$OUT/notes_m3split_smoke.parquet" "$OUT/notes_m3split_smoke_summary.json"
  say "SMOKE PASSED. Send $LOGDIR/smoke2_eval.log and $SM/leak/*.log (no note text in either)."
  exit 0
fi

# ---------------------------------------------------------------- disk check
CK1=$(du -sk "$P/paper21e_mpnet_seed42"/ck_contrastive_mimic3_* 2>/dev/null | awk '{s+=$1} END {print int(s/1024/1024+0.999)}')
[ "${CK1:-0}" -ge 1 ] || CK1=2                 # GB per kept cell; measured when possible
KEPT=()
for S in $SEEDS; do
  KEPT+=("$P/paper21e_mpnet_seed$S/cell_contrastive_mimic3.npz" "$P/paper21e_mpnet_seed$S/cell_contrastive_mimic4.npz"
         "$P/paper21e_mpnet_mix_seed$S/cell_contrastive_mixed.npz"
         "$P/paper21e_m3split_seed$S/cell_contrastive_mimic3_carevue.npz"
         "$P/paper21e_m3split_seed$S/cell_contrastive_mimic3_metavision.npz"
         "$P/paper21e_e5_seed$S/cell_contrastive_mimic3.npz" "$P/paper21e_e5_seed$S/cell_contrastive_mimic4.npz")
done
KEPT_LEFT=$(run --with numpy==2.5.5 python - "${KEPT[@]}" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
left = 0
for f in map(Path, sys.argv[1:]):
    if not f.exists():
        left += 1
        continue
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
    left += bool(m.get("partial"))
print(left)
PY
) || die "could not count the cells still to train"
NEED=$((KEPT_LEFT * CK1 + 25))
[ "$KEEP_CONTROLS" = 1 ] && NEED=$((NEED + 36 * CK1))
FREE_GB=$(df -Pk "$HOME" | awk 'NR==2 {print int($4/1024/1024)}')
say "kept cells still to train: $KEPT_LEFT at about $CK1 GB each; need about $NEED GB, free $FREE_GB GB"
[ "$FREE_GB" -ge "$NEED" ] || die "not enough free disk (need about $NEED GB)"

# ================================================================= 1 PRIMARY
: > "$RES/repro2_status.txt"
for S in $SEEDS; do
  WD="$P/paper21e_mpnet_seed$S"
  cells "$WD" mpnet_seed$S 1 --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --mimic4-min-year $MINYEAR --train-pool $TRAINPOOL_CROSS \
      --model "$MPNET" --cells contrastive:mimic3,contrastive:mimic4
  check_cells "$WD" "" mimic3 mimic4 || die "MPNet seed $S: cells not complete or collapsed"
  if [ "$S" = 42 ]; then REF="$P/paper21c_v8"; else REF="$P/paper21c_v8_seed$S"; fi
  for e in mimic3 mimic4; do
    compare_old "$REF/cell_contrastive_$e.npz" "$WD/cell_contrastive_$e.npz" "mpnet_seed${S}_$e"
  done
  leak "$WD" mpnet_seed$S --mimic4-min-year $MINYEAR
done

# ================================================================== 2 POOLED
for S in $SEEDS; do
  WD="$P/paper21e_mpnet_mix_seed$S"
  cells "$WD" mpnet_mix_seed$S 1 --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --mimic4-min-year $MINYEAR --train-pool $TRAINPOOL_CROSS \
      --model "$MPNET" --cells contrastive:mixed
  check_cells "$WD" "" mixed || die "pooled seed $S: cell not complete or collapsed"
  [ "$S" = 42 ] && compare_old "$P/paper21c_v8_mix/cell_contrastive_mixed.npz" \
      "$WD/cell_contrastive_mixed.npz" "mpnet_mix_seed42"
  leak "$WD" mix_seed$S --mimic4-min-year $MINYEAR
done

# =========================================================== 3 MIMIC-III SPLIT
if [ ! -f "$RES/m3split_v2_gate_passed" ]; then
  run paper21c_m3split_v2.py --outdir "$OUT" --icustays "$ICU" \
      2>&1 | tee "$LOGDIR/m3split.log" || die "m3split failed"
  say "near-duplicate gate between the CareVue and MetaVision sides (about 15 min)"
  run paper21c_overlap_v5.py --outdir "$OUT" --notes-name notes_m3split.parquet \
      --eras mimic3_carevue,mimic3_metavision --show 0 2>&1 | tee "$LOGDIR/m3split_overlap.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "the near-duplicate gate did not pass; read $LOGDIR/m3split_overlap.log"
  touch "$RES/m3split_v2_gate_passed"
fi
for S in $SEEDS; do
  WD="$P/paper21e_m3split_seed$S"
  cells "$WD" m3split_seed$S 1 --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --train-pool $TRAINPOOL_SPLIT --model "$MPNET" \
      --notes-name notes_m3split.parquet --eras mimic3_carevue,mimic3_metavision \
      --cells contrastive:mimic3_carevue,contrastive:mimic3_metavision
  check_cells "$WD" "" mimic3_carevue mimic3_metavision || die "split seed $S: cells not complete or collapsed"
  leak "$WD" m3split_seed$S --notes-name notes_m3split.parquet --eras mimic3_carevue,mimic3_metavision
done

# ======================================================================= 4 E5
for S in $SEEDS; do
  WD="$P/paper21e_e5_seed$S"
  cells "$WD" e5_seed$S 1 --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --mimic4-min-year $MINYEAR --train-pool $TRAINPOOL_CROSS \
      --model "$E5" --query-prefix "query: " --passage-prefix "passage: " \
      --cells contrastive:mimic3,contrastive:mimic4
  check_cells "$WD" "" mimic3 mimic4 || die "E5 seed $S: cells not complete or collapsed"
  leak "$WD" e5_seed$S --mimic4-min-year $MINYEAR
done

# ========================================================= 5 WITHIN-ERA CONTROL
unfiltered() {   # unfiltered <workdir>: exit 0 if it holds a cell made without the exclusion
  run --with numpy==2.5.5 python - "$1" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
for f in Path(sys.argv[1]).glob("cell_*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
    if m.get("near_dup_exclusion") != 0.5:
        sys.exit(0)
sys.exit(1)
PY
}
# No --mimic4-min-year, as in the manuscript: MIMIC-IV only, so no MIMIC-III note
# is present, and the restriction would cut the 2008-2019 span the control needs.
for S in $SEEDS; do
  WD="$P/paper21e_within_seed$S"
  if [ -d "$WD" ] && unfiltered "$WD"; then
    [ -e "${WD}_unfiltered" ] && die "both $WD and ${WD}_unfiltered exist; move one away"
    say "renaming $WD to ${WD}_unfiltered: made without the near-duplicate exclusion"
    mv "$WD" "${WD}_unfiltered"
    rm -f "$LEAK/within_seed$S.passed"
  fi
  cells "$WD" within_seed$S "$KEEP_CONTROLS" --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --train-pool $TRAINPOOL_WITHIN --model "$MPNET" \
      --within mimic4 --split-year $SPLITYEAR --eras mimic4_early,mimic4_late \
      --exclude-near-dup-targets 0.5 \
      --cells contrastive:mimic4_early,contrastive:mimic4_late
  check_cells "$WD" "" mimic4_early mimic4_late || die "within seed $S: cells not complete or collapsed"
  if [ "$S" = 42 ]; then for e in mimic4_early mimic4_late; do
    compare_old "$P/paper21c_v8_within/cell_contrastive_$e.npz" "$WD/cell_contrastive_$e.npz" "within_seed42_$e"
  done; fi
  leak "$WD" within_seed$S --within mimic4 --split-year $SPLITYEAR --eras mimic4_early,mimic4_late
done

# ============================================================= 6 PUBMEDBERT
for S in $SEEDS; do
  WD="$P/paper21e_pubmed_seed$S"
  cells "$WD" pubmed_seed$S "$KEEP_CONTROLS" --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --mimic4-min-year $MINYEAR --train-pool $TRAINPOOL_CROSS \
      --model "$PUBMED" --cells contrastive:mimic3,contrastive:mimic4
  check_cells "$WD" "" mimic3 mimic4 || die "PubMedBERT seed $S: cells not complete or collapsed"
  if [ "$S" = 42 ]; then for e in mimic3 mimic4; do
    compare_old "$P/paper21c_v8_pubmed/cell_contrastive_$e.npz" "$WD/cell_contrastive_$e.npz" "pubmed_seed42_$e"
  done; fi
  leak "$WD" pubmed_seed$S --mimic4-min-year $MINYEAR
done

# ==================================================== 7 PLACEHOLDERS REMOVED
for S in $SEEDS; do
  WD="$P/paper21e_scrub_seed$S"
  cells "$WD" scrub_seed$S "$KEEP_CONTROLS" --train-seed "$S" --pool $POOL --con-steps $STEPS \
      --con-checkpoints "$CKPTS" --mimic4-min-year $MINYEAR --train-pool $TRAINPOOL_CROSS \
      --model "$MPNET" --scrub-deid --cells contrastive:mimic3,contrastive:mimic4
  check_cells "$WD" _scrubbed mimic3 mimic4 || die "scrub seed $S: cells not complete or collapsed"
  if [ "$S" = 42 ]; then for e in mimic3 mimic4; do
    compare_old "$P/paper21c_v8/cell_contrastive_${e}_scrubbed.npz" \
        "$WD/cell_contrastive_${e}_scrubbed.npz" "scrub_seed42_$e"
  done; fi
  leak "$WD" scrub_seed$S --mimic4-min-year $MINYEAR --scrub-deid
done

# ============================================================== 8 CONTRASTS
say "STAGE 8  contrasts, clustered intervals, seed summaries"
fam_eras() { case "$1" in m3split) echo mimic3_carevue,mimic3_metavision;;
                          within) echo mimic4_early,mimic4_late;; *) echo mimic3,mimic4;; esac; }
for fam in mpnet e5 m3split within pubmed scrub; do
  ERAS=$(fam_eras $fam); SC=(); [ "$fam" = scrub ] && SC=(--scrubbed)
  RUNS=""
  for S in $SEEDS; do
    WD="$P/paper21e_${fam}_seed$S"
    RUNS="$RUNS,$S=$WD"
    B="$CON/${fam}_seed$S"
    run paper21c_margin_v2.py --workdir "$WD" --eras "$ERAS" ${SC[@]+"${SC[@]}"} \
        --out "${B}_margin.json" > "${B}_margin.log" 2>&1 || die "margin_v2 $fam seed $S"
    run paper21c_asym_v2.py --workdir "$WD" --eras "$ERAS" ${SC[@]+"${SC[@]}"} \
        --label "${fam}_seed$S" --out "${B}_asym.json" > "${B}_asym.log" 2>&1 || die "asym_v2 $fam seed $S"
    run paper21c_interaction_v2.py --workdir "$WD" --eras "$ERAS" ${SC[@]+"${SC[@]}"} \
        --out "${B}_interaction.json" > "${B}_interaction.log" 2>&1 || die "interaction_v2 $fam seed $S"
    if [ "$fam" = mpnet ] || [ "$fam" = e5 ]; then
      run paper21c_robust_v3.py --two-site "$TWO_SITE" --outdir "$OUT" --workdir "$WD" \
          --pool $POOL --seed $SPLITSEED --mimic4-min-year $MINYEAR \
          --out "$ROB/$fam/seed${S}_robust.json" > "$ROB/$fam/seed${S}_robust.log" 2>&1 \
          || die "robust_v3 $fam seed $S; read $ROB/$fam/seed${S}_robust.log"
    fi
    if [ "$fam" = mpnet ]; then
      run paper21c_mixed_v2.py --workdir "$WD" --mixdir "$P/paper21e_mpnet_mix_seed$S" \
          --out "$CON/mix_seed$S.json" > "$CON/mix_seed$S.log" 2>&1 || die "mixed_v2 seed $S"
      run paper21c_flux_v2.py --workdir "$WD" --mixdir "$P/paper21e_mpnet_mix_seed$S" \
          --out "$CON/flux_seed$S.json" > "$CON/flux_seed$S.log" 2>&1 || die "flux_v2 seed $S"
    fi
  done
  CL=(); { [ "$fam" = mpnet ] || [ "$fam" = e5 ]; } && CL=(--clustered-dir "$ROB/$fam")
  run paper21c_seeds_v2.py --runs "${RUNS#,}" --eras "$ERAS" --checkpoints "$CKPTS" \
      ${SC[@]+"${SC[@]}"} ${CL[@]+"${CL[@]}"} --out "$RES/${fam}_seeds_summary.json" \
      > "$RES/${fam}_seeds_summary.log" 2>&1 || die "seeds_v2 $fam; read $RES/${fam}_seeds_summary.log"
done

# ======================================================== 9 BM25 + DIAGNOSTICS
RUNS_MP=""; RUNS_MIX=""; RUNS_E5=""
for S in $SEEDS; do
  RUNS_MP="$RUNS_MP,$S=$P/paper21e_mpnet_seed$S"
  RUNS_MIX="$RUNS_MIX,$S=$P/paper21e_mpnet_mix_seed$S"
  RUNS_E5="$RUNS_E5,$S=$P/paper21e_e5_seed$S"
done
PROTO="$RES/bm25proto_v3.json"
if [ ! -f "$PROTO" ]; then
  say "STAGE 9  BM25 under the same protocol, seeds 42-47 (CPU)"
  run paper21c_bm25proto_v3.py --two-site "$TWO_SITE" --outdir "$OUT" \
      --workdir "$P/paper21e_mpnet_seed42" --mixdir "$P/paper21e_mpnet_mix_seed42" \
      --pool $POOL --seed $SPLITSEED --train-seeds 42,43,44,45,46,47 \
      --train-pool $TRAINPOOL_CROSS --mimic4-min-year $MINYEAR --dense-runs "${RUNS_MP#,}" \
      --out "$PROTO.tmp" > "$LOGDIR/bm25proto_v3.log" 2>&1 \
      || die "bm25proto_v3 failed; read $LOGDIR/bm25proto_v3.log"
  mv "$PROTO.tmp" "$PROTO"
fi
if [ ! -f "$RES/diag_v2.json" ]; then
  say "per-query diagnostics"
  run paper21c_diag_v2.py --two-site "$TWO_SITE" --outdir "$OUT" --runs "${RUNS_MP#,}" \
      --pool $POOL --seed $SPLITSEED --mimic4-min-year $MINYEAR --out "$RES/diag_v2.json" \
      > "$LOGDIR/diag_v2.log" 2>&1 || die "diag_v2 failed; read $LOGDIR/diag_v2.log"
fi

# =========================================================== 10 EVALUATION
say "STAGE 10  evaluation of every kept checkpoint"
run paper21c_expand_eval_v2.py --two-site "$TWO_SITE" --outdir "$OUT" \
    --mpnet-runs "${RUNS_MP#,}" --mpnet-mix-runs "${RUNS_MIX#,}" --e5-runs "${RUNS_E5#,}" \
    --bm25proto "$PROTO" --store "$STORE" --out "$RES/expand_eval_v2.json" \
    2>&1 | tee "$LOGDIR/expand_eval_v2.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "the evaluation failed; read $LOGDIR/expand_eval_v2.log"

say "FINISHED. Send one zip of $RES without the store: everything in it is counts,
     ranks and summaries, no note text."
