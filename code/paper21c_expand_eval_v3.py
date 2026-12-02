#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.13"
# dependencies = ["annotated-doc==0.0.7", "annotated-types==0.8.0", "anyio==4.16.0",
#     "click==8.5.1", "filelock==4.3.1", "fsspec==2026.9.0", "h11==0.16.0",
#     "hf-xet==1.8.0", "httpcore2==2.16.2", "httpx2==2.16.2", "huggingface_hub==2.4.0",
#     "idna==3.20", "Jinja2==3.1.6", "markdown-it-py==4.3.0", "MarkupSafe==3.0.4",
#     "mdurl==0.1.2", "mpmath==1.3.0", "networkx==3.7", "numpy==2.5.5",
#     "packaging==26.4", "pandas==3.1.1", "pyarrow==26.0.1", "pydantic==2.14.4",
#     "pydantic_core==2.50.5", "Pygments==2.21.0", "python-dateutil==4.0.0",
#     "PyYAML==6.0.4", "regex==2026.11.24", "rich==15.0.0", "safetensors==0.8.0",
#     "setuptools==84.2.1", "shellingham==1.5.4", "sympy==1.14.0",
#     "tokenizers==0.23.3", "torch==2.15.0", "tqdm==4.70.1", "transformers==5.24.1",
#     "truststore==0.10.5", "typer==0.29.2", "typing-inspection==0.4.5",
#     "typing_extensions==4.16.0", "tzdata==2026.6", "scipy==1.18.1",
#     "snowballstemmer==3.1.1"]
# ///
"""
VERSION 3 (Paper 21, 1 Dec 2026): paper21c_expand_eval_v2.py with a tie rule and a
mode that reads the stored score matrices instead of re-encoding.

  * v2 ranked a target by the candidates scoring strictly higher than it, so a tie
    with the target counted in the target's favour. v3 computes every rank under
    three rules and analyses the one chosen with --tie-rule:
        optimistic   the v2 rule (ties counted in the target's favour)
        random       ties ordered by a fixed random order of the documents, drawn
                     once per score matrix (--tie-seed) and independent of which
                     document is the target
        pessimistic  ties counted against the target
  * --scores-from-store loads each dense model's float32 score matrices for the
    own-era and mixed pools and the radiology pools from --store (written by v2)
    and encodes nothing. The large-pool dense scores were stored at half
    precision, so the dense large-pool conditions are not recomputed in this
    mode; BM25 is recomputed exactly in every condition.
  * GATE 7: the optimistic ranks must equal the ranks v2 stored (ranks.npz) for
    every condition recomputed, exactly. This checks that the evaluation data,
    BM25 and fusion were rebuilt identically before anything new is trusted.
  * "ties" in the output: per system and condition, how often the target's score
    is tied, how often a tie straddles rank 10, and the means of MRR@10 and
    recall@1/5/10 under the three rules and under the expectation over a uniform
    random order of the tied candidates; and D under each.
  * Ranks are written to --store as ranks_v3_<rule>.npz. ranks.npz and the model
    files are never written in --scores-from-store mode, and without that mode the
    run refuses to start if --store already holds model files.
  * The CSV has an extra block: rows tagged "ties". Prints counts and summaries
    only; no note text.

PINNED COPY (Paper 21, 25 Nov 2026): paper21c_expand_eval_v1.py with every package pinned to an
exact version in the header, and default script paths pointing at the pinned
copies (paper21c_bm25tune_v2, paper21c_crossover_v8). Computation unchanged.

Paper 21: evaluation of the kept checkpoints under new conditions. Trains nothing.

    uv run paper21c_expand_eval_v2.py --two-site ~/projects/paper9/two_site.py \
        --mpnet-runs 42=<wd>,43=<wd>,... --mpnet-mix-runs 42=<wd>,... \
        --e5-runs 42=<wd>,... --bm25proto ~/projects/paper21c_bm25proto_v2.json \
        --store ~/projects/paper21e_store --out ~/projects/paper21e_eval_v1.json

run_expand_v1.sh passes every argument. Use --smoke first: it measures the time
per document on this machine and projects the full run.

CONDITIONS
----------
  prim_own     the existing design: each era's 1,000 queries against its own
               1,000 targets. Recomputed from the kept checkpoints and checked
               against the ranks the runner stored (a gate: the evaluation code
               must reproduce the runner before anything new is trusted).
  prim_mixed   each era's queries against both eras' targets, 2,000 candidates:
               one index holding historical and current notes.
  large_<N>    N candidates per era, both eras in one index (seed 42 models only):
               the 1,000 targets plus further evaluation-patient notes of the same
               era as distractors. Pools are nested, so every size is a subset of
               the largest. A distractor is never one of the notes the queries
               were drawn from.
  rad_own      queries from another note of the same admission: the impression
  rad_mixed    of the admission's last radiology report that has one. Targets are
               that admission's discharge summary with every passage it shares
               with the query removed (5-word sequences, lowercase, punctuation
               ignored), so no query is in its target. Own-era pool and mixed pool.
  rad_*_excl   the same, restricted to admissions whose impression shared no
               5-word sequence with the summary before removal (exclusion variant).

SYSTEMS
-------
  mpnet, e5    unadapted, adapted on each era at each seed, and (mpnet) pooled.
  bm25         untuned (k1 1.5, b 0.75) and, per seed, the settings selected on
               each era's training sample (from paper21c_bm25proto_v2.json).
  hybrid_*     reciprocal-rank fusion (k = 60) of a dense system and the BM25
               counterpart under the same protocol: unadapted with untuned BM25,
               adapted on an era with BM25 tuned on that era's training sample.

GATES (any failure stops the run)
---------------------------------
  * every checkpoint and cell exists, finished, did not collapse, and was made
    with the expected configuration
  * the rebuilt query lists match the fingerprint of every cell
  * no note scored here (query source, target, distractor, radiology admission
    summary) is in any training sample of any cell used (SHA-1, from the cells)
  * every radiology query shares no 5-word sequence with its target
  * prim_own reproduces the runner's stored ranks (differences only at ties)
  * the two BM25 implementations agree on every query (differences only at ties)

OUTPUT
------
  --out      every contrast, per seed and across seeds (JSON), and a CSV beside it
  --store    per model: embeddings and candidate score matrices (float16/32); per
             condition: full per-query ranks. No note text anywhere.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 42
N_BOOT = 2000
RRF_K = 60
KS = (1, 5, 10, 20, 50, 100)
WORD = re.compile(r"[a-z0-9]+")
IMPR = re.compile(r"(?is)\bIMPRESSION\s*:\s*(.*)")
NEXT_HEAD = re.compile(r"\n\s*[A-Z][A-Z /&()\-]{2,40}:")
NGRAM = 5
MIN_IMPR_WORDS = 10
MAX_SAME_IMPR = 3
MIN_TARGET = 100
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228}
CHUNK = 200_000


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


def sha1(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8", "replace")).hexdigest()


def parse_runs(s: str) -> dict[int, Path]:
    out = {}
    for item in (s or "").split(","):
        item = item.strip()
        if item:
            k, v = item.split("=", 1)
            out[int(k)] = Path(v).expanduser()
    return out


# ------------------------------------------------------------- statistics ---
class Clusters:
    def __init__(self, groups, seed, n=N_BOOT):
        idx = defaultdict(list)
        for i, g in enumerate(groups):
            idx[g].append(i)
        mem = [np.asarray(v) for v in idx.values()]
        r = np.random.default_rng(seed)
        self.draws = [np.concatenate([mem[j] for j in r.integers(0, len(mem), len(mem))])
                      for _ in range(n)]


def ci_mean(x, cl):
    x = np.asarray(x, np.float64)
    b = np.array([x[i].mean() for i in cl.draws])
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ci_diff(x0, cl0, x1, cl1):
    x0, x1 = np.asarray(x0, np.float64), np.asarray(x1, np.float64)
    b = np.array([x0[i].mean() - x1[j].mean() for i, j in zip(cl0.draws, cl1.draws)])
    return (float(x0.mean() - x1.mean()), float(np.percentile(b, 2.5)),
            float(np.percentile(b, 97.5)))


def ci_sum(x0, cl0, x1, cl1):
    x0, x1 = np.asarray(x0, np.float64), np.asarray(x1, np.float64)
    b = np.array([x0[i].mean() + x1[j].mean() for i, j in zip(cl0.draws, cl1.draws)])
    return (float(x0.mean() + x1.mean()), float(np.percentile(b, 2.5)),
            float(np.percentile(b, 97.5)))


def sign_p(v):
    pos = int(sum(1 for x in v if x > 0))
    neg = int(sum(1 for x in v if x < 0))
    n = pos + neg
    if n == 0:
        return pos, neg, float("nan")
    k = min(pos, neg)
    return pos, neg, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summarise(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0}
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    t = T975.get(n - 1)
    half = t * sd / math.sqrt(n) if (t and n > 1) else float("nan")
    pos, neg, p = sign_p(v)
    return {"n": n, "mean": m, "sd": sd, "t_lo": m - half, "t_hi": m + half,
            "min": float(v.min()), "max": float(v.max()), "n_pos": pos, "n_neg": neg,
            "sign_p": p}


def metric(rank, name):
    rank = np.asarray(rank)
    if name == "MRR":
        return np.where(rank <= 10, 1.0 / rank, 0.0)
    k = int(name.split("@")[1])
    return (rank <= k).astype(np.float64)


METRICS = ["MRR"] + [f"recall@{k}" for k in KS]


# ----------------------------------------------------------- text helpers ---
def tokens_with_spans(text: str):
    low = text.lower()
    return [(m.group(), m.start(), m.end()) for m in WORD.finditer(low)]


def ngram_set(toks: list[str]) -> set:
    return {tuple(toks[i:i + NGRAM]) for i in range(len(toks) - NGRAM + 1)}


def remove_shared(target: str, query: str, max_pass: int = 10):
    """Delete from target every run of words covered by a 5-word sequence it shares
    with the query; repeat until none is left. Returns (text, removed_chars,
    had_any_initially)."""
    qn = ngram_set(WORD.findall(query.lower()))
    t = target
    initial = None
    for _ in range(max_pass):
        tk = tokens_with_spans(t)
        words = [w for w, _, _ in tk]
        cover = np.zeros(len(words), bool)
        hit = False
        for i in range(len(words) - NGRAM + 1):
            if tuple(words[i:i + NGRAM]) in qn:
                cover[i:i + NGRAM] = True
                hit = True
        if initial is None:
            initial = hit
        if not hit:
            break
        pieces, pos, i = [], 0, 0
        while i < len(words):
            if cover[i]:
                j = i
                while j + 1 < len(words) and cover[j + 1]:
                    j += 1
                pieces.append(t[pos:tk[i][1]])
                pos = tk[j][2]
                i = j + 1
            else:
                i += 1
        pieces.append(t[pos:])
        t = " ".join(p.strip() for p in pieces if p.strip())
    return t, len(target) - len(t), bool(initial)


def shared_ngrams(a: str, b: str) -> int:
    return len(ngram_set(WORD.findall(a.lower())) & ngram_set(WORD.findall(b.lower())))


def impression(text: str):
    m = IMPR.search(text)
    if not m:
        return None
    body = m.group(1)
    h = NEXT_HEAD.search(body)
    if h:
        body = body[: h.start()]
    body = re.sub(r"\s+", " ", body).strip()
    return body or None


# ------------------------------------------------------------------ BM25 ---
def bm25_scores(ix, k1: float, b: float) -> np.ndarray:
    """Full score matrix with exactly the weighting of paper21c_bm25tune_v1.Index.rr."""
    from scipy import sparse
    f = ix.tf.data
    w = ix.idf[ix.tf.indices] * (f * (k1 + 1)) / (f + k1 * (1 - b + b * ix.row_dl / ix.avgdl))
    W = sparse.csr_matrix((w, ix.tf.indices, ix.tf.indptr), shape=ix.tf.shape)
    return (ix.Q @ W.T).toarray().astype(np.float64)


# --------------------------------------------------------------- ranking ---
TIE_RULES = ("optimistic", "random", "pessimistic")
TIE = {"rule": "optimistic", "seed": SEED + 9000, "pri": {}}


def pri_for(n_cols: int) -> np.ndarray:
    """A fixed random order of the n_cols documents of a score matrix (lower value =
    placed first among tied candidates). It depends only on the number of columns and
    the tie seed, never on which document is a query's target."""
    if n_cols not in TIE["pri"]:
        r = np.random.default_rng([TIE["seed"], n_cols])
        TIE["pri"][n_cols] = r.permutation(n_cols)
    return TIE["pri"][n_cols]


def rank_set(above, tied_mask, pri_c, tpri) -> dict:
    """Ranks under the three rules from: candidates strictly above the target, a mask
    of candidates tied with it (target excluded), the candidates' tie priorities and
    the target's."""
    hi = above.astype(np.int64)
    eq = tied_mask.sum(1).astype(np.int64)
    ahead = (tied_mask & (pri_c[None, :] < tpri[:, None])).sum(1).astype(np.int64)
    return {"optimistic": 1 + hi, "random": 1 + hi + ahead, "pessimistic": 1 + hi + eq,
            "hi": hi, "eq": eq}


def target_rank_set(S: np.ndarray, cand: np.ndarray, target: np.ndarray) -> dict:
    """Ranks of each query's target among cand (1 = best) under every tie rule."""
    target = np.asarray(target)
    sub = S[:, cand]
    ts = S[np.arange(len(S)), target][:, None]
    tied = (sub == ts) & (cand[None, :] != target[:, None])
    pri = pri_for(S.shape[1])
    return rank_set((sub > ts).sum(1), tied, pri[cand], pri[target])


def target_ranks(S: np.ndarray, cand: np.ndarray, target: np.ndarray,
                 rule: str | None = None) -> np.ndarray:
    """Rank of each query's target among cand (1 = best) under one tie rule."""
    return target_rank_set(S, cand, target)[rule or TIE["rule"]]


def all_ranks(S_sub: np.ndarray) -> np.ndarray:
    """Rank of every candidate per query (1 = best), ties broken by order."""
    order = np.argsort(-S_sub, axis=1, kind="stable")
    r = np.empty_like(order)
    rows = np.arange(S_sub.shape[0])[:, None]
    r[rows, order] = np.arange(1, S_sub.shape[1] + 1)[None, :]
    return r


def rrf_target_rank_set(Sd, Sb, cand, target) -> dict:
    """Fused ranks of each query's target under every tie rule. The component ranks
    are as in v2 (ties within a component broken by document order, which does not
    depend on the target); the tie rule applies to ties in the fused score."""
    rd = all_ranks(Sd[:, cand])
    rb = all_ranks(Sb[:, cand])
    F = 1.0 / (RRF_K + rd) + 1.0 / (RRF_K + rb)
    pos = {c: i for i, c in enumerate(cand)}
    tcol = np.array([pos[t] for t in target])
    rows = np.arange(len(F))
    ft = F[rows, tcol][:, None]
    tied = F == ft
    tied[rows, tcol] = False
    pri_c = pri_for(Sd.shape[1])[cand]
    return rank_set((F > ft).sum(1), tied, pri_c, pri_c[tcol])


def rrf_target_ranks(Sd, Sb, cand, target, rule: str | None = None):
    return rrf_target_rank_set(Sd, Sb, cand, target)[rule or TIE["rule"]]


H10 = np.r_[0.0, np.cumsum(1.0 / np.arange(1, 11))]      # H10[n] = 1 + 1/2 + ... + 1/n


def expected_metric(hi, eq, name):
    """Expectation of a metric when the target's position among its tied candidates
    is uniform: ranks 1+hi ... 1+hi+eq, each with probability 1/(eq+1)."""
    lo = 1 + np.asarray(hi, np.int64)
    top = lo + np.asarray(eq, np.int64)
    n = top - lo + 1
    if name == "MRR":
        a_ = np.minimum(lo - 1, 10)
        b_ = np.minimum(top, 10)
        return np.where(lo <= 10, (H10[b_] - H10[a_]) / n, 0.0)
    k = int(name.split("@")[1])
    return np.clip(np.minimum(top, k) - lo + 1, 0, None) / n


def top10(S: np.ndarray, cand: np.ndarray) -> np.ndarray:
    sub = S[:, cand]
    k = min(10, sub.shape[1])
    t = np.argpartition(-sub, k - 1, axis=1)[:, :k]
    return cand[t]


def rr10_from_rank(rank):
    rank = np.asarray(rank)
    return np.where(rank <= 10, 1.0 / rank, 0.0).astype(np.float32)


def tie_ok(S_row: np.ndarray, cand: np.ndarray, t: int, tol: float) -> bool:
    d = np.abs(S_row[cand] - S_row[t])
    d[cand == t] = np.inf
    return bool(d.min() <= tol)


# ------------------------------------------------------------------- main ---
def main() -> int:
    p = argparse.ArgumentParser(description="Paper 21 evaluation of kept checkpoints (v3)")
    p.add_argument("--two-site", type=Path,
                   default=Path.home() / "projects" / "paper9" / "two_site.py")
    p.add_argument("--crossover", type=Path, default=HERE / "paper21c_crossover_v8.py")
    p.add_argument("--tune", type=Path, default=HERE / "paper21c_bm25tune_v2.py")
    p.add_argument("--outdir", type=Path,
                   default=Path.home() / "projects" / "paper21a" / "out")
    p.add_argument("--mimic3", type=Path,
                   default=Path.home() / "physionet.org" / "files" / "mimiciii" / "1.4")
    p.add_argument("--mimic4-note", type=Path,
                   default=Path.home() / "physionet.org" / "files" / "mimic-iv-note" / "2.2"
                   / "note")
    p.add_argument("--mpnet-model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--e5-model", default="intfloat/e5-base-v2")
    p.add_argument("--e5-query-prefix", default="query: ")
    p.add_argument("--e5-passage-prefix", default="passage: ")
    p.add_argument("--mpnet-runs", default="")
    p.add_argument("--mpnet-mix-runs", default="")
    p.add_argument("--e5-runs", default="")
    p.add_argument("--bm25proto", type=Path, required=True)
    p.add_argument("--eras", default="mimic3,mimic4")
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--mimic4-min-year", type=int, default=2013)
    p.add_argument("--step", type=int, default=2500)
    p.add_argument("--large-seed", type=int, default=42)
    p.add_argument("--large-sizes", default="2500,5000,max",
                   help="candidates per era; 'max' = all available, balanced")
    p.add_argument("--rad-pool", type=int, default=1000)
    p.add_argument("--rad-max-rows", type=int, default=0,
                   help="read at most this many rows of each radiology file (smoke)")
    p.add_argument("--encode-batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--tie-tol", type=float, default=1e-6,
                   help="score gap within which a rank difference counts as a tie")
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tie-rule", choices=TIE_RULES, default="random",
                   help="the rule the contrasts are computed under (all three are reported)")
    p.add_argument("--tie-seed", type=int, default=SEED + 9000,
                   help="seed of the fixed random document order used by --tie-rule random")
    p.add_argument("--scores-from-store", action="store_true",
                   help="read the dense score matrices v2 stored instead of encoding")
    p.add_argument("--reference-ranks", type=Path, default=None,
                   help="v2 ranks for GATE 7 (default: <store>/ranks.npz)")
    a = p.parse_args()
    TIE["rule"], TIE["seed"] = a.tie_rule, a.tie_seed
    if a.scores_from_store:
        ref_path = a.reference_ranks or (a.store / "ranks.npz")
        if not ref_path.exists():
            raise SystemExit(f"missing {ref_path}: GATE 7 needs the v2 ranks")
    elif a.store.exists() and any(a.store.glob("model_*.npz")):
        raise SystemExit(f"{a.store} already holds model files; use --scores-from-store "
                         "or another --store, so nothing stored is overwritten")
    t_start = time.time()
    e0, e1 = [e.strip() for e in a.eras.split(",")]
    eras = [e0, e1]
    other = {e0: e1, e1: e0}
    a.store.mkdir(parents=True, exist_ok=True)

    X = load_module(a.crossover, "paper21c_crossover_v8")
    T = load_module(a.tune, "paper21c_bm25tune_v2")
    ts = X.load_two_site(a.two_site)
    import snowballstemmer
    stemmer = snowballstemmer.stemmer("english")
    import torch
    device = a.device or ("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    fams = {"mpnet": {"model": a.mpnet_model, "qp": "", "pp": "",
                      "runs": parse_runs(a.mpnet_runs), "mix": parse_runs(a.mpnet_mix_runs)},
            "e5": {"model": a.e5_model, "qp": a.e5_query_prefix, "pp": a.e5_passage_prefix,
                   "runs": parse_runs(a.e5_runs), "mix": {}}}
    fams = {k: v for k, v in fams.items() if v["runs"]}
    if not fams:
        raise SystemExit("no runs given")

    # ======================================================== models and gates
    log("GATE 1: cells and checkpoints")
    models, train_sha = [], set()
    for fam, f in fams.items():
        models.append({"name": f"{fam}|unadapted", "fam": fam, "seed": None,
                       "train_on": "unadapted", "path": f["model"], "cell": None})
        for seed, wd in sorted(f["runs"].items()):
            for t_on in eras + ([X.MIXED_NAME] if seed in f["mix"] else []):
                base = f["mix"][seed] if t_on == X.MIXED_NAME else wd
                cell = base / f"cell_contrastive_{t_on}.npz"
                ck = base / f"ck_contrastive_{t_on}_{a.step}"
                for q in (cell, ck):
                    if not q.exists():
                        raise SystemExit(f"missing {q}")
                z = np.load(cell, allow_pickle=True)
                meta = json.loads(str(z["meta"].item()))
                want = {"model": f["model"], "seed": a.seed, "pool": a.pool,
                        "mimic4_min_year": a.mimic4_min_year, "train_seed": seed,
                        "query_prefix": f["qp"], "passage_prefix": f["pp"],
                        "notes_name": "notes.parquet"}
                bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
                if bad:
                    raise SystemExit(f"{cell}: configuration differs: {bad}")
                if meta.get("partial") or meta.get("collapsed_at_step") is not None:
                    raise SystemExit(f"{cell}: partial or collapsed")
                if a.step not in meta.get("steps_done", []):
                    raise SystemExit(f"{cell}: step {a.step} not done")
                if "train_sha1" not in z.files:
                    raise SystemExit(f"{cell}: no training-sample SHA-1s (made before v7?)")
                train_sha.update(str(x) for x in z["train_sha1"])
                rr_cell = {int(k.split("__")[1]): {} for k in z.files if k.startswith("rr__")}
                for k in z.files:
                    if k.startswith("rr__"):
                        _, s_, e_ = k.split("__")
                        rr_cell[int(s_)][e_] = np.asarray(z[k])
                models.append({"name": f"{fam}|{seed}|{t_on}", "fam": fam, "seed": seed,
                               "train_on": t_on, "path": str(ck), "cell": cell,
                               "qhashes": meta.get("qhashes"), "rr": rr_cell})
    log(f"  {len(models)} models; {len(train_sha):,} distinct training notes across cells")

    # ============================================================ evaluation data
    log("building the evaluation data (same draw as the cells)")
    eval_pools, _ = X.load_cohort(a.outdir, a.pool, a.seed, a.mimic4_min_year,
                                  False, None, None)
    notes = pd.read_parquet(a.outdir / "notes.parquet")
    cohort = pd.read_csv(a.outdir / "cohort.csv", low_memory=False)
    if "subject_id" not in notes.columns:
        notes = notes.merge(cohort[["hadm_id", "subject_id"]].drop_duplicates("hadm_id"),
                            on="hadm_id", how="left")
    notes = notes.dropna(subset=["hadm_id", "subject_id", "text"])
    t2s = dict(zip(notes["text"], notes["subject_id"]))
    t2h = dict(zip(notes["text"], notes["hadm_id"].astype("int64")))
    rng = np.random.default_rng(a.seed)
    prim, sel_all = {}, {}
    for e in eras:
        texts = eval_pools[e]
        take = min(len(texts), a.pool * 3)
        sel = [texts[i] for i in rng.choice(len(texts), take, replace=False)]
        pr = X.build_pairs(ts, sel)[: a.pool]
        df = ts.build_df(sel)
        src = [t for t in sel if ts.narrative_query(t, df)][: a.pool]
        if len(src) != len(pr):
            raise SystemExit(f"{e}: source notes do not map one-to-one to pairs")
        h = X.qhash(pr)
        for m in models:
            if m["cell"] is not None and m["qhashes"].get(e) != h:
                raise SystemExit(f"GATE 2 failed: {e} hash {h} differs from {m['cell']}")
        prim[e] = {"docs": [d for d, _ in pr], "queries": [q for _, q in pr],
                   "subj": np.asarray([t2s[t] for t in src])}
        sel_all[e] = sel
        log(f"  GATE 2: {e} queries rebuilt, hash {h} matches every cell")

    # distractors for the large pools
    rng2 = np.random.default_rng(a.seed + 4200)
    extras = {}
    for e in eras:
        drop = set(sel_all[e])
        cand = [t for t in eval_pools[e] if t not in drop]
        extras[e] = [cand[i] for i in rng2.permutation(len(cand))]
    n_extra_max = min(len(extras[e0]), len(extras[e1]))
    sizes = []
    for s in a.large_sizes.split(","):
        s = s.strip()
        n = a.pool + n_extra_max if s == "max" else int(s)
        if n < a.pool or n > a.pool + n_extra_max:
            raise SystemExit(f"large size {s} outside {a.pool}..{a.pool + n_extra_max}")
        sizes.append(n)
    sizes = sorted(set(sizes))
    n_extra = max(sizes) - a.pool
    for e in eras:
        extras[e] = extras[e][:n_extra]
    log(f"  large pools per era: {sizes} (distractors per era up to {n_extra:,})")

    # radiology queries
    log("radiology queries (item 5)")
    used_h = {e: {t2h[t] for t in sel_all[e] if t in t2h} for e in eras}
    ds_by_h = {e: {} for e in eras}
    for e in eras:
        for t in eval_pools[e]:
            h = t2h.get(t)
            if h is not None and h not in used_h[e]:
                ds_by_h[e][h] = t
    want_h = {e: set(ds_by_h[e]) for e in eras}

    def read_reports(path, cols, hcol, tcols, filt, e):
        keep, n = [], 0
        for ch in pd.read_csv(path, usecols=lambda c: c in cols, chunksize=CHUNK,
                              low_memory=False):
            n += len(ch)
            if filt is not None:
                ch = ch[filt(ch)]
            ch = ch.dropna(subset=[hcol])
            ch = ch[ch[hcol].astype("int64").isin(want_h[e])]
            if len(ch):
                keep.append(ch)
            if a.rad_max_rows and n >= a.rad_max_rows:
                break
        df_ = pd.concat(keep) if keep else pd.DataFrame(columns=list(cols))
        df_["_h"] = df_[hcol].astype("int64")
        df_["_t"] = pd.NaT
        for c in tcols:
            if c in df_.columns:
                df_["_t"] = df_["_t"].fillna(pd.to_datetime(df_[c], errors="coerce"))
        return df_

    if e0 != "mimic3" or e1 != "mimic4":
        raise SystemExit("the radiology readers assume eras mimic3,mimic4")
    rep = {
        e0: read_reports(a.mimic3 / "NOTEEVENTS.csv.gz",
                         {"HADM_ID", "CATEGORY", "CHARTDATE", "CHARTTIME", "ISERROR",
                          "TEXT"}, "HADM_ID", ("CHARTTIME", "CHARTDATE"),
                         lambda c: (c["CATEGORY"].astype(str).str.strip().str.lower()
                                    == "radiology") & c["ISERROR"].isna(), e0)
        .rename(columns={"TEXT": "_x"}),
        e1: read_reports(a.mimic4_note / "radiology.csv.gz",
                         {"hadm_id", "charttime", "text"}, "hadm_id", ("charttime",),
                         None, e1).rename(columns={"text": "_x"}),
    }
    rad = {}
    rng3 = np.random.default_rng(a.seed + 7)
    for e in eras:
        r = rep[e].sort_values(["_h", "_t"])
        last = {}
        for h, x in zip(r["_h"], r["_x"].astype(str)):
            im = impression(x)
            if im and len(WORD.findall(im.lower())) >= MIN_IMPR_WORDS:
                last[h] = im                    # sorted by time: the last one wins
        norm = {h: " ".join(WORD.findall(v.lower())) for h, v in last.items()}
        cnt = defaultdict(int)
        for v in norm.values():
            cnt[v] += 1
        elig = sorted(h for h in last if cnt[norm[h]] <= MAX_SAME_IMPR)
        order = rng3.permutation(len(elig))
        docs, queries, subj, hs, removed, copied, uni = [], [], [], [], [], [], []
        for k in order:
            h = elig[k]
            ds = ds_by_h[e][h]
            tgt, rem, had = remove_shared(ds, last[h])
            if len(tgt) < MIN_TARGET:
                continue
            docs.append(tgt); queries.append(last[h]); subj.append(t2s[ds]); hs.append(h)
            removed.append(rem / max(len(ds), 1)); copied.append(had)
            qset = set(WORD.findall(last[h].lower()))
            uni.append(len(qset & set(WORD.findall(tgt.lower()))) / max(len(qset), 1))
            if len(docs) >= a.rad_pool:
                break
        if len(docs) < a.rad_pool:
            raise SystemExit(f"{e}: only {len(docs)} radiology queries; wanted {a.rad_pool}")
        for d, q in zip(docs, queries):
            if shared_ngrams(d, q):
                raise SystemExit("GATE 4 failed: a radiology query still shares a "
                                 "5-word sequence with its target")
        rad[e] = {"docs": docs, "queries": queries, "subj": np.asarray(subj),
                  "hadm": hs, "removed_share": np.asarray(removed),
                  "copied": np.asarray(copied), "unigram_overlap": np.asarray(uni),
                  "src_sha": [sha1(ds_by_h[e][h]) for h in hs]}
        log(f"  {e}: {len(docs):,} queries from {len(elig):,} eligible admissions; "
            f"{100 * np.mean(copied):.1f}% had copied text removed (median "
            f"{100 * np.median(removed):.2f}% of the summary); GATE 4 passed")

    # GATE 3: nothing scored is in any training sample
    scored = set()
    for e in eras:
        scored.update(sha1(t) for t in sel_all[e])
        scored.update(sha1(t) for t in extras[e])
        scored.update(rad[e]["src_sha"])
    clash = scored & train_sha
    if clash:
        raise SystemExit(f"GATE 3 failed: {len(clash)} scored notes are in a training sample")
    log(f"GATE 3: none of {len(scored):,} scored notes is in any training sample")

    # ================================================================ encoding
    D_prim = prim[e0]["docs"] + prim[e1]["docs"]
    Q_prim = prim[e0]["queries"] + prim[e1]["queries"]
    D_ext = extras[e0] + extras[e1]
    D_rad = rad[e0]["docs"] + rad[e1]["docs"]
    Q_rad = rad[e0]["queries"] + rad[e1]["queries"]
    P = a.pool
    R = a.rad_pool
    era_of_prim = np.r_[np.zeros(P, int), np.ones(P, int)]
    era_of_rad = np.r_[np.zeros(R, int), np.ones(R, int)]
    # large-pool doc index: [prim docs (2P) | extras e0 (n_extra) | extras e1 (n_extra)]
    era_of_large = np.r_[era_of_prim, np.zeros(n_extra, int), np.ones(n_extra, int)]

    def doc_scores(Q, Dw, owner, n_docs):
        owner = np.asarray(owner)
        if not np.array_equal(np.unique(owner), np.arange(n_docs)) or \
                np.any(np.diff(owner) < 0):
            raise SystemExit("window owners are not contiguous and complete")
        starts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
        out = np.empty((len(Q), n_docs), np.float32)
        for i in range(0, len(Q), 256):
            out[i:i + 256] = np.maximum.reduceat(Q[i:i + 256] @ Dw.T, starts, axis=1)
        return out

    from transformers import AutoModel, AutoTokenizer
    planned = sum(len(Q_prim) + len(D_prim) + len(Q_rad) + len(D_rad)
                  + (len(D_ext) if (m["seed"] in (None, a.large_seed) and n_extra) else 0)
                  for m in models)
    log(f"read {len(models)} models' stored score matrices (no encoding)" if a.scores_from_store
        else f"encoding {len(models)} models, {planned:,} texts in all")
    S = {}           # model name -> {"prim": (2P x 2P), "rad": (2R x 2R), "large": ...}
    timing = []
    for m in models:
        if a.scores_from_store:
            fn = a.store / f"model_{m['name'].replace('|', '__')}.npz"
            if not fn.exists():
                raise SystemExit(f"missing {fn}")
            z = np.load(fn)
            sp, sr = z["S_prim"], z["S_rad"]
            want = {"S_prim": (len(Q_prim), len(D_prim)), "S_rad": (len(Q_rad), len(D_rad))}
            for nm_, arr in (("S_prim", sp), ("S_rad", sr)):
                if arr.dtype != np.float32 or arr.shape != want[nm_]:
                    raise SystemExit(f"{fn}: {nm_} is {arr.dtype} {arr.shape}, wanted "
                                     f"float32 {want[nm_]}")
            S[m["name"]] = {"prim": sp, "rad": sr}
            continue
        f = fams[m["fam"]]
        X.QUERY_PREFIX, X.PASSAGE_PREFIX = f["qp"], f["pp"]
        is_large = m["seed"] in (None, a.large_seed)
        t0 = time.time()
        tok_src = m["path"] if (Path(m["path"]) / "tokenizer_config.json").exists() \
            else f["model"]
        tok = AutoTokenizer.from_pretrained(tok_src)
        mdl = AutoModel.from_pretrained(m["path"]).to(device).eval()
        enc = {}
        enc["qp"], _ = X.encode(Q_prim, mdl, tok, device, True, a.encode_batch)
        enc["dp"], ow_p = X.encode(D_prim, mdl, tok, device, False, a.encode_batch)
        enc["qr"], _ = X.encode(Q_rad, mdl, tok, device, True, a.encode_batch)
        enc["dr"], ow_r = X.encode(D_rad, mdl, tok, device, False, a.encode_batch)
        n_docs = len(D_prim) + len(D_rad)
        if is_large and n_extra:
            enc["dx"], ow_x = X.encode(D_ext, mdl, tok, device, False, a.encode_batch)
            n_docs += len(D_ext)
        del mdl
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        el = time.time() - t0
        timing.append({"model": m["name"], "docs": n_docs, "seconds": el})
        sp = doc_scores(enc["qp"], enc["dp"], ow_p, len(D_prim))
        sr = doc_scores(enc["qr"], enc["dr"], ow_r, len(D_rad))
        S[m["name"]] = {"prim": sp, "rad": sr}
        save = {"emb_q_prim": enc["qp"].astype(np.float16),
                "emb_d_prim": enc["dp"].astype(np.float16), "own_d_prim": ow_p,
                "emb_q_rad": enc["qr"].astype(np.float16),
                "emb_d_rad": enc["dr"].astype(np.float16), "own_d_rad": ow_r,
                "S_prim": sp, "S_rad": sr}
        if is_large and n_extra:
            Dw = np.vstack([enc["dp"], enc["dx"]])
            ow = np.r_[ow_p, np.asarray(ow_x) + len(D_prim)]
            sl = doc_scores(enc["qp"], Dw, ow, len(D_prim) + len(D_ext))
            S[m["name"]]["large"] = sl
            save.update({"emb_d_ext": enc["dx"].astype(np.float16), "own_d_ext": ow_x,
                         "S_large": sl.astype(np.float16)})
        np.savez_compressed(a.store / f"model_{m['name'].replace('|', '__')}.npz", **save)
        n_txt = len(Q_prim) + len(D_prim) + len(Q_rad) + len(D_rad) + \
            (len(D_ext) if (is_large and n_extra) else 0)
        timing[-1]["texts"] = n_txt
        done_t = sum(x["seconds"] for x in timing)
        done_n = sum(x["texts"] for x in timing)
        log(f"  encoded {m['name']}: {n_txt:,} texts in {el / 60:.1f} min; projected "
            f"encoding total {done_t / done_n * planned / 3600:.2f} h, "
            f"{(done_t / done_n * planned - done_t) / 3600:.2f} h left")

    # ================================================== conditions and ranking
    blocks = {e0: np.arange(P), e1: np.arange(P, 2 * P)}
    rblocks = {e0: np.arange(R), e1: np.arange(R, 2 * R)}
    conds = {}
    for e in eras:
        conds[("prim_own", e)] = ("prim", blocks[e], blocks[e], blocks[e])
        conds[("prim_mixed", e)] = ("prim", blocks[e], np.arange(2 * P), blocks[e])
        conds[("rad_own", e)] = ("rad", rblocks[e], rblocks[e], rblocks[e])
        conds[("rad_mixed", e)] = ("rad", rblocks[e], np.arange(2 * R), rblocks[e])
        for n in sizes:
            k = n - P
            cand = np.r_[np.arange(2 * P), 2 * P + np.arange(k),
                         2 * P + n_extra + np.arange(k)]
            conds[(f"large_{n}", e)] = ("large", blocks[e], cand, blocks[e])

    def ranks_for(Sm, cond):
        kind, qi, cand, tgt = conds[cond]
        if kind not in Sm:
            return None
        Sq = Sm[kind][qi]
        return target_rank_set(Sq, cand, tgt)

    ranks = {}       # (system, model-key, cond) -> ranks array under the chosen rule
    parts = {}       # same key -> ranks under every rule, and hi/eq counts
    for m in models:
        for c in conds:
            rs = ranks_for(S[m["name"]], c)
            if rs is not None:
                key = (m["fam"], m["seed"], m["train_on"], c)
                ranks[key], parts[key] = rs[TIE["rule"]], rs

    # GATE 5: prim_own reproduces the runner's stored ranks
    log("GATE 5: prim_own against the runner's stored ranks")
    n_tie = 0
    for m in models:
        if m["cell"] is None:
            continue
        for e in eras:
            stored = {a.step: m["rr"][a.step][e], 0: m["rr"][0][e]}
            mine = rr10_from_rank(ranks[(m["fam"], m["seed"], m["train_on"], ("prim_own", e))])
            diff = np.flatnonzero(np.abs(mine - stored[a.step]) > 1e-6)
            Sq = S[m["name"]]["prim"][blocks[e]]
            for i in diff:
                if not tie_ok(Sq[i], blocks[e], blocks[e][i], a.tie_tol):
                    raise SystemExit(f"GATE 5 failed: {m['name']} {e} query {i}: rank "
                                     "differs from the runner's and is not a tie")
            n_tie += len(diff)
            un = [x for x in models if x["fam"] == m["fam"] and x["seed"] is None][0]
            mine0 = rr10_from_rank(ranks[(un["fam"], None, "unadapted", ("prim_own", e))])
            d0 = np.flatnonzero(np.abs(mine0 - stored[0]) > 1e-6)
            S0 = S[un["name"]]["prim"][blocks[e]]
            for i in d0:
                if not tie_ok(S0[i], blocks[e], blocks[e][i], a.tie_tol):
                    raise SystemExit(f"GATE 5 failed: {un['name']} {e} query {i}")
    log(f"  passed; {n_tie} rank differences, all at near-ties (|score gap| <= {a.tie_tol})")

    # ==================================================================== BM25
    log("BM25 under the same protocol, and the hybrid")
    proto = json.loads(a.bm25proto.read_text())
    sett = {None: {e: (1.5, 0.75, False) for e in eras}}
    for s_ in {m["seed"] for m in models if m["seed"] is not None}:
        ps = proto["per_seed"].get(str(s_))
        if ps is None:
            raise SystemExit(f"bm25proto has no selection for seed {s_}")
        sett[s_] = {e: tuple(ps["selected"][e]) for e in eras}
    needed = {v for d in sett.values() for v in d.values()}
    bm_texts = {"prim": (D_prim, Q_prim), "rad": (D_rad, Q_rad),
                "large": (D_prim + D_ext, Q_prim)}
    SB = defaultdict(dict)       # kind -> setting -> full score matrix
    for kind, (docs, qs) in bm_texts.items():
        if kind == "large" and not n_extra:
            continue
        kneed = needed if kind != "large" else (set(sett[None].values())
                                                | set(sett.get(a.large_seed, {}).values()))
        for stem in (False, True):
            if not any(s_[2] == stem for s_ in kneed):
                continue
            ix = T.Index(docs, qs, stem, stemmer)
            for st in kneed:
                if st[2] != stem:
                    continue
                Sb = bm25_scores(ix, st[0], st[1])
                if kind != "large":          # GATE 6 on the square matrices
                    tg = np.arange(len(qs))
                    mine = rr10_from_rank(target_ranks(Sb, np.arange(len(docs)), tg,
                                                       "optimistic"))
                    ref = ix.rr(st[0], st[1])
                    for i in np.flatnonzero(np.abs(mine - ref) > 1e-6):
                        if not tie_ok(Sb[i], np.arange(len(docs)), i, 1e-9):
                            raise SystemExit(f"GATE 6 failed: BM25 {kind} {st} query {i}")
                SB[kind][st] = Sb
    log("  GATE 6: the two BM25 implementations agree on every query (ties aside)")

    def bm_ranks(seed, t_on, c):
        st = sett[seed][t_on] if t_on != "unadapted" else sett[None][e0]
        kind = conds[c][0]
        if st not in SB.get(kind, {}):
            return None
        return ranks_for({kind: SB[kind][st]}, c)

    hyb_kinds = ("prim", "rad")
    for c in conds:
        kind = c[0].split("_")[0] if not c[0].startswith("large") else "large"
        for s_ in sett:
            for t_on in (["unadapted"] if s_ is None else eras):
                rs = bm_ranks(s_, t_on, c)
                if rs is not None:
                    ranks[("bm25", s_, t_on, c)] = rs[TIE["rule"]]
                    parts[("bm25", s_, t_on, c)] = rs
        if conds[c][0] not in hyb_kinds:
            continue
        for fam in fams:
            for m in [x for x in models if x["fam"] == fam and x["train_on"] != X.MIXED_NAME]:
                st = sett[None][e0] if m["seed"] is None else sett[m["seed"]][m["train_on"]]
                kind_, qi, cand, tgt = conds[c]
                Sd = S[m["name"]][kind_][qi]
                Sb = SB[kind_][st][qi]
                rs = rrf_target_rank_set(Sd, Sb, cand, tgt)
                ranks[(f"hybrid_{fam}", m["seed"], m["train_on"], c)] = rs[TIE["rule"]]
                parts[(f"hybrid_{fam}", m["seed"], m["train_on"], c)] = rs

    # ======================================================= GATE 7 and the ties
    def kname(k):
        return "__".join(str(x) for x in (k[0], k[1], k[2], k[3][0], k[3][1]))

    gate7 = {"checked": 0, "not_recomputed": []}
    if a.scores_from_store:
        ref = np.load(a.reference_ranks or (a.store / "ranks.npz"))
        mine_names = {kname(k): k for k in parts}
        for nm_ in ref.files:
            if nm_ not in mine_names:
                sysn, cnd = nm_.split("__")[0], nm_.split("__")[3]
                if sysn in fams and cnd.startswith("large_"):
                    gate7["not_recomputed"].append(nm_)
                    continue
                raise SystemExit(f"GATE 7 failed: {nm_} is in the v2 ranks but not rebuilt")
            r_ref = np.asarray(ref[nm_])
            r_opt = parts[mine_names[nm_]]["optimistic"]
            if r_ref.shape != r_opt.shape or not np.array_equal(r_ref, r_opt):
                bad = int(np.sum(r_ref != r_opt)) if r_ref.shape == r_opt.shape else -1
                raise SystemExit(f"GATE 7 failed: {nm_}: {bad} ranks differ from v2")
            gate7["checked"] += 1
        extra = sorted(set(mine_names) - set(ref.files))
        if extra:
            raise SystemExit(f"GATE 7 failed: {len(extra)} conditions not in the v2 ranks, "
                             f"e.g. {extra[0]}")
        log(f"GATE 7: optimistic ranks equal the v2 ranks in all {gate7['checked']} "
            f"conditions; {len(gate7['not_recomputed'])} dense large-pool conditions "
            "not recomputed (scores stored at half precision)")

    TIE_METRICS = ("MRR", "recall@1", "recall@5", "recall@10")
    ties = {"rule_analysed": TIE["rule"], "tie_seed": TIE["seed"], "gate7": gate7,
            "by_system": {}, "levels": {}, "D": {}}
    agg = defaultdict(lambda: defaultdict(float))
    for k, rs in parts.items():
        hi, eq = rs["hi"], rs["eq"]
        lo = 1 + hi
        g = agg[(k[0], k[3][0])]
        g["evaluations"] += len(hi)
        g["tied"] += int((eq > 0).sum())
        g["tied_within_top10"] += int(((eq > 0) & (lo <= 10)).sum())
        g["straddles_rank10"] += int(((lo <= 10) & (lo + eq > 10)).sum())
        g["eq_sum_when_tied"] += float(eq[eq > 0].sum())
        g["eq_max"] = max(g["eq_max"], float(eq.max()) if len(eq) else 0.0)
        lv = {}
        for met in TIE_METRICS:
            lv[met] = {"optimistic": float(metric(rs["optimistic"], met).mean()),
                       "random": float(metric(rs["random"], met).mean()),
                       "pessimistic": float(metric(rs["pessimistic"], met).mean()),
                       "expected": float(expected_metric(hi, eq, met).mean())}
        ties["levels"][kname(k)] = lv
    for (sysn, cnd), g in sorted(agg.items()):
        n = g["evaluations"]
        ties["by_system"].setdefault(sysn, {})[cnd] = {
            "evaluations": int(n), "tied_share": g["tied"] / n,
            "tied_within_top10_share": g["tied_within_top10"] / n,
            "straddles_rank10_share": g["straddles_rank10"] / n,
            "mean_tied_when_tied": (g["eq_sum_when_tied"] / g["tied"]) if g["tied"] else 0.0,
            "max_tied": int(g["eq_max"])}
    # D under each rule, per seed and across seeds (between-run t intervals)
    for sysn in sorted({k[0] for k in parts}):
        seeds_ = sorted({k[1] for k in parts if k[0] == sysn and k[1] is not None})
        for cnd in ("prim_own", "prim_mixed", "rad_own", "rad_mixed"):
            have = [s_ for s_ in seeds_ if all((sysn, s_, t, (cnd, e)) in parts
                                                for t in eras for e in eras)]
            if len(have) < 2:
                continue
            o = {}
            for met in ("MRR", "recall@10"):
                for rule in ("optimistic", "random", "pessimistic", "expected"):
                    def lvl(s_, t, e):
                        rs = parts[(sysn, s_, t, (cnd, e))]
                        if rule == "expected":
                            return float(expected_metric(rs["hi"], rs["eq"], met).mean())
                        return float(metric(rs[rule], met).mean())
                    Ds = [(lvl(s_, e0, e0) - lvl(s_, e1, e0)) - (lvl(s_, e1, e1) - lvl(s_, e0, e1))
                          for s_ in have]
                    o[f"{met}|{rule}"] = summarise(Ds)
            ties["D"].setdefault(sysn, {})[cnd] = o

    # ================================================================ analysis
    log("contrasts")
    subj = {("prim", e): prim[e]["subj"] for e in eras}
    subj.update({("rad", e): rad[e]["subj"] for e in eras})
    clusters = {}

    def cl(c, e):
        kind = conds[(c, e)][0]
        key = ("rad" if kind == "rad" else "prim", e)
        if key not in clusters:
            clusters[key] = Clusters(subj[key], a.seed + (0 if e == e0 else 1)
                                     + (10 if key[0] == "rad" else 0))
        return clusters[key]

    def excl_mask(c, e):
        return ~rad[e]["copied"] if c.startswith("rad") else None

    systems = list(fams) + ["bm25"] + [f"hybrid_{f}" for f in fams]
    cond_names = sorted({c for c, _ in conds})
    res = {"per_seed": {}, "summary": {}, "pooled": {}, "flux": {}, "era_share": {},
           "large": {}, "radiology": {}, "timing": timing, "ties": ties}
    rows = []

    def seeds_of(sysname):
        return sorted({k[1] for k in ranks if k[0] == sysname and k[1] is not None})

    for sysname in systems:
        for cn in cond_names:
            for variant in (("all", "excl") if cn.startswith("rad") else ("all",)):
                tag = f"{cn}" + ("_excl" if variant == "excl" else "")
                for s_ in seeds_of(sysname):
                    have = all((sysname, s_, t, (cn, e)) in ranks for t in eras for e in eras)
                    un = all((sysname, None, "unadapted", (cn, e)) in ranks for e in eras)
                    if not (have and un):
                        continue
                    out = {}
                    for met in METRICS:
                        dd, bb, cc = {}, {}, {}
                        for e in eras:
                            mask = excl_mask(cn, e) if variant == "excl" else None
                            sel_ = slice(None) if mask is None else mask
                            r_m = metric(ranks[(sysname, s_, e, (cn, e))], met)[sel_]
                            r_x = metric(ranks[(sysname, s_, other[e], (cn, e))], met)[sel_]
                            r_u = metric(ranks[(sysname, None, "unadapted", (cn, e))], met)[sel_]
                            dd[e], bb[e], cc[e] = r_m - r_x, r_m - r_u, r_x - r_u
                        if variant == "excl":
                            if "excl" not in clusters:
                                clusters["excl"] = (
                                    Clusters(rad[e0]["subj"][~rad[e0]["copied"]], a.seed + 20),
                                    Clusters(rad[e1]["subj"][~rad[e1]["copied"]], a.seed + 21))
                            c0, c1 = clusters["excl"]
                        else:
                            c0, c1 = cl(cn, e0), cl(cn, e1)
                        D = ci_diff(dd[e0], c0, dd[e1], c1)
                        I = ci_sum(dd[e0], c0, dd[e1], c1)
                        de, dl = float(dd[e0].mean()), float(dd[e1].mean())
                        w = dl / (de + dl) if (de + dl) > 0 and de > 0 and dl > 0 else None
                        out[met] = {"d_earlier": ci_mean(dd[e0], c0),
                                    "d_later": ci_mean(dd[e1], c1),
                                    "b_earlier": float(bb[e0].mean()),
                                    "b_later": float(bb[e1].mean()),
                                    "c_earlier": float(cc[e0].mean()),
                                    "c_later": float(cc[e1].mean()),
                                    "D": D, "I": I, "w_star": w,
                                    "n_queries": [int(len(dd[e0])), int(len(dd[e1]))]}
                    res["per_seed"].setdefault(sysname, {}).setdefault(tag, {})[str(s_)] = out
                ps = res["per_seed"].get(sysname, {}).get(tag, {})
                if len(ps) >= 2:
                    sm = {}
                    for met in METRICS:
                        sm[met] = {q: summarise([ps[k][met][q][0] if isinstance(
                            ps[k][met][q], (list, tuple)) else ps[k][met][q] for k in ps])
                            for q in ("D", "I", "d_earlier", "d_later", "w_star",
                                      "c_earlier", "c_later", "b_earlier", "b_later")}
                    res["summary"].setdefault(sysname, {})[tag] = sm
                    for met in ("MRR", "recall@10"):
                        for q in ("D", "d_earlier", "d_later", "w_star"):
                            x = sm[met][q]
                            if x.get("n"):
                                rows.append([sysname, tag, "across_seeds", met, q, x["n"],
                                             f"{x['mean']:.4f}", f"{x['t_lo']:.4f}",
                                             f"{x['t_hi']:.4f}", f"{x['n_pos']}/{x['n_neg']}"])
                for k, v in ps.items():
                    for met in ("MRR", "recall@10"):
                        Dv = v[met]["D"]
                        rows.append([sysname, tag, f"seed{k}", met, "D", "",
                                     f"{Dv[0]:.4f}", f"{Dv[1]:.4f}", f"{Dv[2]:.4f}", ""])

    # pooled arm (mpnet): Pareto and the three pooled contrasts, per seed
    if "mpnet" in fams and fams["mpnet"]["mix"]:
        mixk = X.MIXED_NAME
        for cn in ("prim_own", "prim_mixed", "rad_own", "rad_mixed"):
            per = {}
            for s_ in sorted(fams["mpnet"]["mix"]):
                k = lambda t, e: ("mpnet", s_ if t != "unadapted" else None, t, (cn, e))
                if not all(k(t, e) in ranks for t in eras + [mixk] for e in eras):
                    continue
                o = {}
                for met in METRICS:
                    v = {}
                    for e in eras:
                        own = metric(ranks[k(e, e)], met)
                        cross = metric(ranks[k(other[e], e)], met)
                        mx = metric(ranks[k(mixk, e)], met)
                        un = metric(ranks[("mpnet", None, "unadapted", (cn, e))], met)
                        c_ = cl(cn, e)
                        v[e] = {"mixed_minus_unadapted": ci_mean(mx - un, c_),
                                "own_minus_mixed": ci_mean(own - mx, c_),
                                "mixed_minus_cross": ci_mean(mx - cross, c_),
                                "levels": {"own": float(own.mean()),
                                           "cross": float(cross.mean()),
                                           "mixed": float(mx.mean()),
                                           "unadapted": float(un.mean())}}
                    hist_model = {e0: v[e0]["levels"]["own"], e1: v[e1]["levels"]["cross"]}
                    o[met] = {"by_era": v, "historical_encoder_ge_pooled_both_eras":
                              bool(hist_model[e0] >= v[e0]["levels"]["mixed"]
                                   and hist_model[e1] >= v[e1]["levels"]["mixed"])}
                per[str(s_)] = o
            if per:
                summ = {}
                for met in METRICS:
                    summ[met] = {
                        "historical_ge_pooled_runs": int(sum(per[k][met][
                            "historical_encoder_ge_pooled_both_eras"] for k in per)),
                        "n_runs": len(per)}
                    for e in eras:
                        for q in ("mixed_minus_unadapted", "own_minus_mixed",
                                  "mixed_minus_cross"):
                            summ[met][f"{q}|{e}"] = summarise(
                                [per[k][met]["by_era"][e][q][0] for k in per])
                        summ[met][f"pooled_minus_historical|{e}"] = summarise(
                            [per[k][met]["by_era"][e]["levels"]["mixed"]
                             - (per[k][met]["by_era"][e]["levels"]["own"] if e == e0
                                else per[k][met]["by_era"][e]["levels"]["cross"])
                             for k in per])
                res["pooled"][cn] = {"per_seed": per, "summary": summ}

    # record flux at recall@10 and era share of the top 10 in mixed pools
    for sysname in list(fams):
        for cn in ("prim_own", "prim_mixed", "rad_own", "rad_mixed"):
            fl = defaultdict(list)
            for s_ in seeds_of(sysname):
                def hit(t, e):
                    key = (sysname, s_ if t != "unadapted" else None, t, (cn, e))
                    return metric(ranks[key], "recall@10").astype(bool) if key in ranks else None
                pairs = [("m3_to_m4_on_earlier", e0, e0, e1),
                         ("m4_to_m3_on_later", e1, e1, e0),
                         ("unadapted_to_m4_on_earlier", e0, "unadapted", e1)]
                if sysname == "mpnet" and s_ in fams["mpnet"]["mix"]:
                    pairs.append(("m3_to_mixed_on_earlier", e0, e0, X.MIXED_NAME))
                for nm, e, frm, to in pairs:
                    h0, h1 = hit(frm, e), hit(to, e)
                    if h0 is None or h1 is None:
                        continue
                    fl[nm].append({"seed": s_, "before": int(h0.sum()), "after": int(h1.sum()),
                                   "exits": int((h0 & ~h1).sum()),
                                   "entries": int((~h0 & h1).sum())})
            res["flux"].setdefault(sysname, {})[cn] = {
                k: {"per_seed": v, "exits": summarise([x["exits"] for x in v]),
                    "entries": summarise([x["entries"] for x in v])} for k, v in fl.items()}
        for cn in ("prim_mixed", "rad_mixed"):
            sh = defaultdict(list)
            for m in [x for x in models if x["fam"] == sysname]:
                kind, _, cand, _ = conds[(cn, e0)]
                for e in eras:
                    qi = conds[(cn, e)][1]
                    t10 = top10(S[m["name"]][kind][qi], cand)
                    eo = era_of_prim if kind == "prim" else era_of_rad
                    other_idx = 1 if e == e0 else 0
                    sh[(m["train_on"], e)].append(float(np.mean(eo[t10] == other_idx)))
            res["era_share"].setdefault(sysname, {})[cn] = {
                f"{t}|{e}": summarise(v) for (t, e), v in sh.items()}

    # large pools, seed 42
    for sysname in list(fams) + ["bm25"]:
        for n in sizes:
            cn = f"large_{n}"
            s_ = a.large_seed
            if not all((sysname, s_, t, (cn, e)) in ranks for t in eras for e in eras):
                continue
            o = {}
            for met in ("MRR", "recall@1", "recall@10", "recall@100"):
                dd, lv = {}, {}
                for e in eras:
                    r_m = metric(ranks[(sysname, s_, e, (cn, e))], met)
                    r_x = metric(ranks[(sysname, s_, other[e], (cn, e))], met)
                    r_u = metric(ranks[(sysname, None, "unadapted", (cn, e))], met)
                    dd[e] = r_m - r_x
                    lv[e] = {"matched": float(r_m.mean()), "mismatched": float(r_x.mean()),
                             "unadapted": float(r_u.mean())}
                c0, c1 = cl("prim_own", e0), cl("prim_own", e1)
                o[met] = {"d_earlier": ci_mean(dd[e0], c0), "d_later": ci_mean(dd[e1], c1),
                          "D": ci_diff(dd[e0], c0, dd[e1], c1), "levels": lv}
            res["large"].setdefault(sysname, {})[str(n)] = o
            for met in ("MRR", "recall@10"):
                Dv = o[met]["D"]
                rows.append([sysname, cn, f"seed{s_}", met, "D", "", f"{Dv[0]:.4f}",
                             f"{Dv[1]:.4f}", f"{Dv[2]:.4f}", ""])

    res["radiology"] = {e: {"n": len(rad[e]["docs"]),
                            "copied_share": float(np.mean(rad[e]["copied"])),
                            "removed_share_median": float(np.median(rad[e]["removed_share"])),
                            "removed_share_p90": float(np.percentile(rad[e]["removed_share"], 90)),
                            "unigram_overlap_median": float(np.median(rad[e]["unigram_overlap"])),
                            "n_excl": int((~rad[e]["copied"]).sum())} for e in eras}
    res["config"] = {"pool": P, "rad_pool": R, "sizes": sizes, "n_extra": n_extra,
                     "step": a.step, "seed": a.seed, "large_seed": a.large_seed,
                     "bm25_settings": {str(k): {e: list(v) for e, v in d.items()}
                                       for k, d in sett.items()},
                     "device": device, "smoke": a.smoke, "tie_rule": TIE["rule"],
                     "tie_seed": TIE["seed"], "scores_from_store": a.scores_from_store}

    # store ranks
    np.savez_compressed(a.store / f"ranks_v3_{TIE['rule']}.npz", **{
        "__".join(str(x) for x in (k[0], k[1], k[2], k[3][0], k[3][1])): v
        for k, v in ranks.items()})

    # ================================================================== report
    total = time.time() - t_start
    print("\n" + "=" * 100)
    print("D ACROSS TRAINING SEEDS (mean, between-run 95% CI, runs positive/negative)")
    print("=" * 100)
    for sysname, d in res["summary"].items():
        for tag, sm in sorted(d.items()):
            line = f"  {sysname:<14}{tag:<18}"
            for met in ("MRR", "recall@10"):
                x = sm[met]["D"]
                line += (f"  {met} {x['mean']:+.4f} [{x['t_lo']:+.4f},{x['t_hi']:+.4f}] "
                         f"{x['n_pos']}/{x['n_neg']}")
            w = sm["recall@10"]["w_star"]
            if w.get("n"):
                line += f"  w* {w['mean']:.3f} [{w['t_lo']:.3f},{w['t_hi']:.3f}]"
            print(line)
    if res["pooled"]:
        print("\n  POOLED ARM: runs in which the historical-era encoder >= pooled on both eras")
        for cn, v in res["pooled"].items():
            print(f"    {cn:<12}" + "  ".join(
                f"{met} {v['summary'][met]['historical_ge_pooled_runs']}/"
                f"{v['summary'][met]['n_runs']}" for met in ("MRR", "recall@1", "recall@10")))
    if res["large"]:
        print(f"\n  POOL SIZE, seed {a.large_seed}: D (patient-clustered 95% CI)")
        for sysname, d in res["large"].items():
            for n, o in d.items():
                print(f"    {sysname:<8} {int(n):>6,} per era  " + "  ".join(
                    f"{met} {o[met]['D'][0]:+.4f} [{o[met]['D'][1]:+.4f},{o[met]['D'][2]:+.4f}]"
                    for met in ("MRR", "recall@10")))
    print(f"\n  TIES (contrasts above use the {TIE['rule']} rule)")
    print(f"    {'system':<14}{'condition':<12}{'evals':>9}{'tied':>8}{'tied<=10':>10}"
          f"{'straddle10':>11}{'mean tied':>10}{'max':>7}")
    for sysn, d in ties["by_system"].items():
        for cnd, v in d.items():
            print(f"    {sysn:<14}{cnd:<12}{v['evaluations']:>9,}{100 * v['tied_share']:>7.2f}%"
                  f"{100 * v['tied_within_top10_share']:>9.2f}%"
                  f"{100 * v['straddles_rank10_share']:>10.2f}%"
                  f"{v['mean_tied_when_tied']:>10.1f}{v['max_tied']:>7,}")
    print("    D by rule, mean over runs (optimistic / random / pessimistic / expected)")
    for sysn, d in ties["D"].items():
        for cnd, o in d.items():
            print(f"    {sysn:<14}{cnd:<12}" + "  ".join(
                f"{met} " + " / ".join(f"{o[f'{met}|{r}']['mean']:+.4f}" for r in
                                       ("optimistic", "random", "pessimistic", "expected"))
                for met in ("MRR", "recall@10")))
    print("\n  RADIOLOGY QUERIES")
    for e, v in res["radiology"].items():
        print(f"    {e}: {v['n']:,} queries; {100 * v['copied_share']:.1f}% had copied text "
              f"removed; median {100 * v['removed_share_median']:.2f}% of the summary "
              f"removed; median unigram overlap {v['unigram_overlap_median']:.3f}; "
              f"{v['n_excl']:,} in the exclusion variant")
    secs = sum(x["seconds"] for x in timing)
    docs = sum(x["texts"] for x in timing)
    print(f"\n  TIMING: encoding {secs / 3600:.2f} h for {docs:,} texts "
          f"({secs / max(docs, 1):.4f} s per text); total {total / 3600:.2f} h")
    if a.smoke:
        print("  SMOKE: the numbers above are meaningless. The per-document time is "
              "what to read; run_expand_v1.sh projects the full run from it.")
    a.out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist()
                                if hasattr(o, "tolist") else str(o)))
    with open(a.out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "condition", "run", "metric", "quantity", "n", "estimate",
                    "lo", "hi", "sign"])
        w.writerows(rows)
        for sysn, d in ties["by_system"].items():
            for cnd, v in d.items():
                for q_, x in v.items():
                    w.writerow([sysn, cnd, "ties", "", q_, "", x, "", "", ""])
        for sysn, d in ties["D"].items():
            for cnd, o in d.items():
                for q_, x in o.items():
                    w.writerow([sysn, cnd, "ties", q_.split("|")[0], "D|" + q_.split("|")[1],
                                x.get("n"), x.get("mean"), x.get("t_lo"), x.get("t_hi"),
                                f"{x.get('n_pos')}/{x.get('n_neg')}"])
    log(f"wrote {a.out}, {a.out.with_suffix('.csv')} and {a.store}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
