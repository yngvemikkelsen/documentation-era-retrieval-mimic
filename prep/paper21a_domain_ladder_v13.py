#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "numpy", "pyarrow", "statsmodels", "torch", "transformers", "sentencepiece", "protobuf"]
# ///
"""
Paper 21a -- how much of the in-domain pretraining advantage is specific to the
pretraining corpus rather than transferable clinical knowledge?

    uv run paper21a_domain_ladder_v7.py --stage cohort      # cheap; run first
    uv run paper21a_domain_ladder_v7.py --stage encode --deid normalized
    uv run paper21a_domain_ladder_v7.py --stage probe  --deid normalized --tasks careunit
    uv run paper21a_domain_ladder_v7.py --stage compare --tasks careunit

DESIGN: MATCHED PAIRS
---------------------
Each pair shares a base model and a continued-pretraining recipe and differs
only in whether MIMIC-III was in that continued pretraining:

    BioBERT                  -> Bio_ClinicalBERT             Alsentzer 2019
    BioBERT                  -> Bio_Discharge_Summary_BERT   Alsentzer 2019
    BlueBERT PubMed          -> BlueBERT PubMed+MIMIC        Peng 2019 (NCBI)
    Longformer base-4096     -> Clinical-Longformer          Li 2022
    BigBird RoBERTa base     -> Clinical-BigBird             Li 2022

Five pairs, three architecture families, three independent recipes. The
estimand is the within-pair difference-in-differences,

    DiD = [treated - control] on MIMIC-III - [treated - control] on MIMIC-IV

positive only if the in-domain advantage is specific to the corpus that was in
pretraining. A general representational gain appears in both terms and cancels.

Because every contrast is internal to a pair, the pairs need not share
architecture, tokenizer or sequence length -- which is what lets the
long-context pairs in at all. Cross-pair comparison of the raw advantage
magnitudes is NOT licensed on the same footing; the script says so when the
window schemes differ.

bert-base-uncased is retained as a general-domain reference and belongs to no
pair. GatorTron is a second reference of a different kind: clinical
pretraining on University of Florida Health notes with no MIMIC exposure. If it
reaches the level of the MIMIC-trained models on MIMIC-III, clinical register
rather than MIMIC exposure explains the advantage. Its architecture, size and
vocabulary all differ, so it is descriptive and never a pair member.

CORPORA
-------
    MIMIC-III            in the pretraining corpus of the five treated models
    MIMIC-IV >= 2014     post-dates it; same hospital, same patient population

Holding the institution constant is the point. Moving to eICU or ER-Reason
would change site and domain together and confound them.

WHAT THE v6 PILOT ESTABLISHED  (1,000 docs/corpus, length-matched, care unit)
-----------------------------------------------------------------------------
                                        raw placeholders     normalized
    pair                               adv3   adv4    DiD   adv3   adv4    DiD
    BioBERT -> +MIMIC-III (all)      -0.0020 +0.0016 -0.0036  +0.0013 +0.0019 -0.0006
    BioBERT -> +MIMIC-III (dis.)     +0.0052 +0.0093 -0.0041  +0.0107 +0.0095 +0.0011
    BlueBERT -> +MIMIC-III           +0.0189 +0.0091 +0.0097  +0.0217 +0.0126 +0.0091

1. The de-identification surface form is NOT the mechanism. MIMIC-III writes
   placeholders as [** ... **] and MIMIC-IV as underscore runs. Mapping both to
   one token left the BlueBERT DiD essentially unchanged (+0.0097 -> +0.0091).

2. Normalizing REDUCED NOISE rather than attenuating the effect: within the
   BlueBERT pair the DiD scatter across care units fell from SD 0.0104 to
   0.0031 and all four units turned positive. So --deid normalized is the
   primary analysis and raw is the sensitivity check.

3. The effect is heterogeneous across recipes. The corpus-specific share of the
   advantage was ~42% for BlueBERT and ~10% for Alsentzer's discharge model,
   and there was no advantage at all to decompose in Alsentzer's all-notes
   model. Three pairs cannot say why; training duration, preprocessing and
   baseline distance are mutually confounded. That heterogeneity is the reason
   for five pairs and for grouping them by recipe.

4. A "saturation" reading -- treated models converging to a common ceiling --
   does NOT survive both passes. Treated spread was 0.0077 against naive 0.0183
   under raw, but 0.0145 against 0.0119 under normalized. Pass-dependent, so
   not reported as a finding.

WHY MORTALITY IS EXCLUDED BY DEFAULT
------------------------------------
Frozen mean-pooled embeddings gave AUC 0.9697-0.9953 on in-hospital mortality.
That is not prognosis: discharge summaries of decedents state the outcome
("expired", "withdrawal of care", "pronounced"), so the probe is doing
extraction, and at 0.99 there is no headroom for a domain effect of any size.
Pass --tasks careunit; care unit is the only task with room to move.

WHY NO WASHOUT
--------------
A frozen encoder holds no state across forward passes, so there is no carryover
between conditions and no order effect; full crossing is clean by construction.
Pretraining exposure is in the weights and cannot be washed out at all -- which
is why it is handled by corpus selection and by the matched control, not by a
design period.

THE YEAR WINDOW
---------------
MIMIC-IV dates are shifted per patient. anchor_year_group gives the real-year
range of the ANCHOR year, not of each admission, and the window advances with
the shifted year: if anchor_year 2153 is real 2008-2010, then shifted 2154 is
2009-2011. So the filter is per ADMISSION:

    real_year_lower = anchor_group_lower + (admit_year - anchor_year)

and an admission qualifies as unseen when real_year_lower > MIMIC-III's last
year. Filtering on anchor_year_group alone keeps admissions that drifted late
out and lets early ones in.
"""

from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ constants

MODELS = {
    # general-domain reference, unpaired
    "bert_base": "bert-base-uncased",
    # pair 1 and 2: Alsentzer et al. 2019
    "biobert": "dmis-lab/biobert-v1.1",
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
    "discharge_bert": "emilyalsentzer/Bio_Discharge_Summary_BERT",
    # pair 3: Peng et al. 2019 (NCBI BlueBERT)
    "bluebert_pubmed": "bionlp/bluebert_pubmed_uncased_L-12_H-768_A-12",
    "bluebert_pubmed_mimic": "bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12",
    # pair 4 and 5: Li et al. 2022 (arXiv 2201.11838)
    "longformer_base": "allenai/longformer-base-4096",
    "clinical_longformer": "yikuan8/Clinical-Longformer",
    "bigbird_base": "google/bigbird-roberta-base",
    "clinical_bigbird": "yikuan8/Clinical-BigBird",
    # clinical, NOT MIMIC: University of Florida Health notes. Unpaired.
    "gatortron": "UFNLP/gatortron-base",
}

# (control, treated, label)
PAIRS = [
    ("biobert", "clinicalbert", "BioBERT -> +MIMIC-III (all notes)"),
    ("biobert", "discharge_bert", "BioBERT -> +MIMIC-III (discharge only)"),
    ("bluebert_pubmed", "bluebert_pubmed_mimic", "BlueBERT -> +MIMIC-III"),
    ("longformer_base", "clinical_longformer", "Longformer -> +MIMIC-III"),
    ("bigbird_base", "clinical_bigbird", "BigBird -> +MIMIC-III"),
]

# Pairs sharing a recipe are not independent observations of the exposure.
# The recipe is the honest unit for a group-level claim; there are three.
PAIR_RECIPE = {
    "BioBERT -> +MIMIC-III (all notes)": "Alsentzer 2019",
    "BioBERT -> +MIMIC-III (discharge only)": "Alsentzer 2019",
    "BlueBERT -> +MIMIC-III": "Peng 2019 (NCBI)",
    "Longformer -> +MIMIC-III": "Li 2022",
    "BigBird -> +MIMIC-III": "Li 2022",
}

SAW_MIMIC3 = {
    "bert_base": False,
    "biobert": False,
    "bluebert_pubmed": False,
    "longformer_base": False,
    "bigbird_base": False,
    "gatortron": False,          # clinical, but University of Florida, not MIMIC
    "clinicalbert": True,
    "discharge_bert": True,
    "bluebert_pubmed_mimic": True,
    "clinical_longformer": True,
    "clinical_bigbird": True,
}

# Clinical pretraining without MIMIC exposure: the reference that separates
# "clinical register" from "this corpus". Not a pair member.
CLINICAL_NOT_MIMIC = {"gatortron"}

# Descriptive ladder only; the estimand does not depend on it.
DOMAIN_RANK = {
    "bert_base": 0, "longformer_base": 0, "bigbird_base": 0,
    "biobert": 1, "bluebert_pubmed": 1,
    "clinicalbert": 2, "discharge_bert": 2, "bluebert_pubmed_mimic": 2,
    "clinical_longformer": 2, "clinical_bigbird": 2,
    "gatortron": 2,
}

# Model types for which an explicit BERT load is a safe fallback. Anything else
# must not be coerced into BertModel -- that would silently load a different
# architecture's weights into the wrong graph.
BERT_LIKE = {"bert", "bluebert", "megatron-bert", "megatron_bert", ""}

MIMIC3_LAST_YEAR = 2012  # MIMIC-III covers roughly 2001-2012.

CAREUNIT_MAP = {
    # MIMIC-III short codes
    "MICU": "MICU", "SICU": "SICU", "CCU": "CCU", "CSRU": "CSRU",
    # MIMIC-IV descriptive strings
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)": None,  # ambiguous, dropped
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CSRU",
}
CAREUNIT_CLASSES = ["MICU", "SICU", "CCU", "CSRU"]

# De-identification placeholder forms. MIMIC-III uses [** ... **]; MIMIC-IV
# uses runs of underscores. Both map to one token so the surface difference
# stops being a model-distinguishable cue.
DEID_MIMIC3 = re.compile(r"\[\*\*.*?\*\*\]", flags=re.S)
DEID_MIMIC4 = re.compile(r"_{2,}")
DEID_TOKEN = "[REDACTED]"

# Fixed text used to fingerprint a tokenizer. Within a matched pair the two
# checkpoints share a vocabulary by construction, but the fast and slow
# implementations are selected independently at load time: a repository that
# ships tokenizer.json gets the fast one, while a repository that ships only
# spiece.model falls back to the slow one when the conversion dependencies are
# absent. If the two members tokenize differently they saw different inputs,
# and the within-pair difference is no longer attributable to pretraining.
# The probe stage refuses to run in that case. Deliberately contains clinical
# register, a de-identification placeholder, dates, decimals, units and
# hyphenated drug names -- the places tokenizers diverge.
TOKENIZER_PROBE = (
    "Patient was admitted to the MICU with [REDACTED] severe sepsis on "
    "2101-10-20. WBC 14.3, lactate 2.1 mmol/L, creatinine 1.8 mg/dL. "
    "Started on vancomycin and piperacillin-tazobactam; CVVH initiated."
)


# ------------------------------------------------------------------- helpers


def find_table(root: Path, *names: str) -> Path:
    """Locate a table by any of its spellings, compressed or not.

    MIMIC ships upper- and lower-case names across versions and modules, and
    sometimes gzipped. Fail loudly with what was searched rather than silently
    returning an empty frame.
    """
    tried = []
    for name in names:
        for stem in (name, name.lower(), name.upper()):
            for suffix in (".csv.gz", ".csv"):
                for sub in ("", "hosp", "icu", "core", "note"):
                    p = root / sub / f"{stem}{suffix}" if sub else root / f"{stem}{suffix}"
                    tried.append(str(p))
                    if p.exists():
                        return p
    raise FileNotFoundError(
        f"could not find any of {names} under {root}\n  tried:\n    "
        + "\n    ".join(tried[:24])
        + ("\n    ..." if len(tried) > 24 else "")
    )


def read_table(path: Path, usecols=None, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=usecols, low_memory=False, **kw)
    df.columns = [c.lower() for c in df.columns]
    return df


def require_columns(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{what}: missing column(s) {missing}; present: {sorted(df.columns)}")


def normalize_deid(text: str) -> str:
    text = DEID_MIMIC3.sub(DEID_TOKEN, text)
    text = DEID_MIMIC4.sub(DEID_TOKEN, text)
    return text


def select_keys(spec: str | None) -> list[str]:
    """Resolve --models to a list of model keys, failing loudly on a typo."""
    if not spec:
        return list(MODELS)
    want = [m.strip() for m in spec.split(",") if m.strip()]
    unknown = [m for m in want if m not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model key(s) {unknown}; known: {list(MODELS)}")
    return want


def load_encoder(repo: str, device: str):
    """Tokenizer and frozen encoder for one checkpoint.

    Tokenizer and model are loaded independently, because the two failure modes
    are unrelated. The BlueBERT repositories carry no fast-tokenizer
    serialization, so AutoTokenizer's fast path raises unless sentencepiece is
    present; the slow tokenizer loads fine and is the correct one. That is a
    tokenizer problem and must not force the model onto a fallback path.

    The BERT fallback for the model is gated on model_type. Coercing a
    Longformer or BigBird checkpoint into BertModel would load weights into the
    wrong graph and fail quietly rather than loudly.
    """
    from transformers import (
        AutoConfig, AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizer,
    )

    try:
        tok = AutoTokenizer.from_pretrained(repo)
    except Exception as exc:  # noqa: BLE001 - transformers raises several types here
        print(f"    fast tokenizer unavailable ({type(exc).__name__}); using the slow one")
        try:
            tok = AutoTokenizer.from_pretrained(repo, use_fast=False)
        except Exception:  # noqa: BLE001
            tok = BertTokenizer.from_pretrained(repo, do_lower_case="uncased" in repo.lower())

    try:
        mdl = AutoModel.from_pretrained(repo, output_hidden_states=True)
    except (OSError, KeyError, ValueError) as exc:
        mt = ""
        try:
            mt = (getattr(AutoConfig.from_pretrained(repo), "model_type", "") or "").lower()
        except Exception:  # noqa: BLE001
            pass
        if mt not in BERT_LIKE:
            raise SystemExit(
                f"{repo}: AutoModel failed and model_type={mt!r} is not BERT-like, so "
                f"the explicit BERT fallback would load the wrong architecture.\n  {exc}"
            ) from exc
        print(f"    AutoModel failed ({type(exc).__name__}); explicit BERT load")
        cfg = BertConfig.from_pretrained(repo)
        cfg.output_hidden_states = True
        mdl = BertModel.from_pretrained(repo, config=cfg)

    # Reconcile casing against the vocabulary rather than trusting the default.
    uncased = vocabulary_is_uncased(tok)
    declared = getattr(tok, "do_lower_case", None)
    if uncased is not None and isinstance(declared, bool) and declared != uncased:
        print(f"    casing mismatch: tokenizer lowercases={declared} but the vocabulary "
              f"is {'uncased' if uncased else 'CASED'}; reloading with "
              f"do_lower_case={uncased}")
        try:
            tok = AutoTokenizer.from_pretrained(repo, do_lower_case=uncased)
        except Exception:  # noqa: BLE001
            try:
                tok = AutoTokenizer.from_pretrained(repo, use_fast=False, do_lower_case=uncased)
            except Exception:  # noqa: BLE001
                tok = BertTokenizer.from_pretrained(repo, do_lower_case=uncased)
        if getattr(tok, "do_lower_case", None) != uncased:
            raise SystemExit(
                f"{repo}: could not force do_lower_case={uncased}. Encoding would "
                "tokenize differently from this model's pair partner."
            )

    mdl.config.output_hidden_states = True
    if tok.cls_token_id is None or tok.sep_token_id is None or tok.pad_token_id is None:
        raise SystemExit(
            f"{repo}: tokenizer is missing cls/sep/pad ids; the window construction "
            "assumes a sentence-pair special-token scheme"
        )
    return tok, mdl.to(device).eval()


def vocabulary_is_uncased(tok) -> bool | None:
    """Whether this tokenizer's vocabulary is lowercase-only.

    Returns None when the question does not apply (byte-level BPE, SentencePiece).

    This exists because a checkpoint's casing behaviour is not always declared.
    dmis-lab/biobert-v1.1 ships tokenizer_config.json with do_lower_case false;
    emilyalsentzer/Bio_ClinicalBERT and Bio_Discharge_Summary_BERT ship no
    tokenizer_config at all, so transformers falls back to BertTokenizer's
    default of True -- while carrying BioBERT's CASED vocabulary, byte-identical
    at 213.4 KB across all three. The result is that the two treated models
    lowercase their input before matching a cased vocabulary, and therefore see
    different tokens from their own control. The vocabulary itself is the
    reliable signal, so it is what decides.
    """
    try:
        vocab = tok.get_vocab()
    except Exception:  # noqa: BLE001
        return None
    if not vocab:
        return None
    # Special and reserved tokens carry their own conventions; ignore them.
    ordinary = [t for t in vocab if not (t.startswith("[") and t.endswith("]"))]
    if len(ordinary) < 1000:
        return None

    # Count tokens that BEGIN with an ASCII capital, and judge by proportion.
    #
    # Testing for the presence of any uppercase character fails: an uncased
    # vocabulary still carries Greek and Cyrillic capitals among its unicode
    # entries, so bert-base-uncased, both BlueBERT checkpoints and GatorTron
    # were all misread as cased. Forcing cased matching on them collapsed every
    # uppercase word to [UNK] -- visible as the probe fingerprint dropping from
    # 74 tokens to 68.
    #
    # A genuinely cased vocabulary carries thousands of capitalised word forms
    # (The, New, Hospital); an uncased one carries essentially none. The gap is
    # orders of magnitude, so the threshold is not delicate.
    capitalised = 0
    for t in ordinary:
        first = t[2:3] if t.startswith("##") else t[:1]
        if first and first.isascii() and first.isupper():
            capitalised += 1
    return (capitalised / len(ordinary)) < 0.01


def tokenizer_fingerprint(tok) -> np.ndarray:
    """Token ids for TOKENIZER_PROBE: an identity for this tokenizer's output.

    Compared between the two members of a pair, not across pairs -- different
    pairs legitimately use different vocabularies.
    """
    ids = tok(TOKENIZER_PROBE, add_special_tokens=False, truncation=False)["input_ids"]
    return np.asarray(ids, dtype=np.int64)


def model_window(tok, mdl, cap: int | None) -> int:
    """Usable body length per window for this checkpoint, excluding specials.

    BERT-family is 512 and the long-context pairs are 4096, so one global
    constant cannot serve both. Within a pair the two members share an
    architecture and therefore a window, which is what keeps the DiD internally
    valid; the probe stage verifies that rather than assuming it.

    model_max_length is preferred because it is what the tokenizer will enforce.
    Some older configs leave it at the int32 sentinel, so max_position_embeddings
    is the fallback, less the RoBERTa-family position offset where it applies.
    """
    lim = getattr(tok, "model_max_length", None)
    if not isinstance(lim, int) or lim <= 0 or lim > 1_000_000:
        lim = int(getattr(mdl.config, "max_position_embeddings", 512))
        if (getattr(mdl.config, "model_type", "") or "").lower() in {"longformer", "roberta"}:
            lim -= 2  # positions are offset by padding_idx + 1 in this family
    n_special = tok.num_special_tokens_to_add()
    w = int(lim) - n_special
    if cap:
        w = min(w, cap - n_special)
    return max(w, 16)


# ------------------------------------------------------------ cohort building


def build_mimic3(root: Path, notes_root: Path) -> pd.DataFrame:
    """Discharge summaries from MIMIC-III with care-unit and mortality labels."""
    notes = read_table(
        find_table(notes_root, "NOTEEVENTS"),
        usecols=["ROW_ID", "SUBJECT_ID", "HADM_ID", "CATEGORY", "ISERROR", "TEXT"],
    )
    require_columns(notes, ["subject_id", "hadm_id", "category", "text"], "MIMIC-III NOTEEVENTS")
    notes = notes[notes["category"].str.strip().str.lower() == "discharge summary"]
    if "iserror" in notes.columns:
        notes = notes[notes["iserror"].isna()]
    notes = notes.dropna(subset=["hadm_id"])
    notes["hadm_id"] = notes["hadm_id"].astype(int)
    # One note per admission: keep the longest, which is the substantive one
    # where an admission carries an addendum.
    notes["_len"] = notes["text"].str.len()
    notes = notes.sort_values("_len", ascending=False).drop_duplicates("hadm_id")

    adm = read_table(find_table(root, "ADMISSIONS"), usecols=["SUBJECT_ID", "HADM_ID", "HOSPITAL_EXPIRE_FLAG"])
    icu = read_table(find_table(root, "ICUSTAYS"), usecols=["HADM_ID", "FIRST_CAREUNIT", "INTIME"])
    icu = icu.sort_values("intime").drop_duplicates("hadm_id")  # first ICU stay

    df = notes.merge(adm, on=["subject_id", "hadm_id"], how="inner").merge(
        icu[["hadm_id", "first_careunit"]], on="hadm_id", how="left"
    )
    df["corpus"] = "mimic3"
    df["year_group"] = "2001-2012"
    return df[["subject_id", "hadm_id", "text", "hospital_expire_flag", "first_careunit", "corpus", "year_group"]]


def build_mimic4(root: Path, notes_root: Path, last_seen_year: int, icu_only: bool = True) -> pd.DataFrame:
    """Discharge summaries from MIMIC-IV, with a per-admission real-year lower
    bound so that only admissions post-dating MIMIC-III are marked unseen."""
    notes = read_table(find_table(notes_root, "discharge"), usecols=["subject_id", "hadm_id", "note_type", "text"])
    require_columns(notes, ["subject_id", "hadm_id", "text"], "MIMIC-IV discharge notes")
    if "note_type" in notes.columns:
        notes = notes[notes["note_type"].astype(str).str.upper().str.startswith("DS")]
    notes = notes.dropna(subset=["hadm_id"])
    notes["hadm_id"] = notes["hadm_id"].astype(int)
    notes["_len"] = notes["text"].str.len()
    notes = notes.sort_values("_len", ascending=False).drop_duplicates("hadm_id")

    adm = read_table(
        find_table(root, "admissions"), usecols=["subject_id", "hadm_id", "admittime", "hospital_expire_flag"]
    )
    pat = read_table(find_table(root, "patients"), usecols=["subject_id", "anchor_year", "anchor_year_group"])
    icu = read_table(find_table(root, "icustays"), usecols=["hadm_id", "first_careunit", "intime"])
    icu = icu.sort_values("intime").drop_duplicates("hadm_id")

    df = notes.merge(adm, on=["subject_id", "hadm_id"], how="inner").merge(pat, on="subject_id", how="left")
    # MIMIC-III contains only patients with an ICU stay; MIMIC-IV covers the
    # whole hospital. Without this restriction the two corpora differ in
    # POPULATION, not just documentation, and the mortality base rate diverges
    # roughly fourfold -- a cross-database mismatch of the kind that produced
    # the measurement artefacts in Paper 17.
    how = "inner" if icu_only else "left"
    df = df.merge(icu[["hadm_id", "first_careunit"]], on="hadm_id", how=how)

    # Per-admission real-year lower bound. anchor_year_group is the real range
    # of the ANCHOR year; the window advances with the shifted year.
    lower = df["anchor_year_group"].astype(str).str.extract(r"(\d{4})")[0].astype(float)
    admit_year = pd.to_datetime(df["admittime"], errors="coerce").dt.year
    offset = admit_year - df["anchor_year"]
    df["real_year_lower"] = lower + offset
    df["unseen"] = df["real_year_lower"] > last_seen_year

    df["corpus"] = "mimic4"
    df["year_group"] = df["anchor_year_group"].astype(str)
    return df[
        [
            "subject_id", "hadm_id", "text", "hospital_expire_flag", "first_careunit",
            "corpus", "year_group", "real_year_lower", "unseen",
        ]
    ]


def attach_labels(df: pd.DataFrame, comorbidity_csv: Path | None) -> pd.DataFrame:
    """Care unit (surface), mortality (inferential), comorbidity (semantic).

    The comorbidity flags are NOT derived here. MIMIC-III is ICD-9 only while
    the MIMIC-IV >= 2014 window is overwhelmingly ICD-10, so a cross-corpus
    flag needs a validated mapping with both code sets. Supply your own
    Charlson table (hadm_id plus one binary column per flag) with
    --comorbidity-csv; re-deriving code prefixes here is exactly where a silent
    error would survive into results.
    """
    df = df.copy()
    df["task_careunit"] = df["first_careunit"].map(CAREUNIT_MAP)
    df.loc[~df["task_careunit"].isin(CAREUNIT_CLASSES), "task_careunit"] = np.nan
    df["task_mortality"] = pd.to_numeric(df["hospital_expire_flag"], errors="coerce")

    if comorbidity_csv is not None:
        com = read_table(Path(comorbidity_csv))
        require_columns(com, ["hadm_id"], "comorbidity table")
        flags = [c for c in com.columns if c != "hadm_id"]
        if not flags:
            raise ValueError("comorbidity table has no flag columns besides hadm_id")
        com = com.rename(columns={c: f"task_{c}" for c in flags})
        df = df.merge(com, on="hadm_id", how="left")
    return df


# --------------------------------------------------------------- stage: cohort


def stage_cohort(a) -> pd.DataFrame:
    m3 = build_mimic3(Path(a.mimic3).expanduser(), Path(a.mimic3_notes or a.mimic3).expanduser())
    m4 = build_mimic4(Path(a.mimic4).expanduser(), Path(a.mimic4_notes).expanduser(),
                      MIMIC3_LAST_YEAR, icu_only=not a.all_admissions)

    print(f"MIMIC-III discharge summaries               {len(m3):>8,}")
    print(f"MIMIC-IV  discharge summaries               {len(m4):>8,}")
    print(f"  of which post-date {MIMIC3_LAST_YEAR} (unseen)         {int(m4['unseen'].sum()):>8,}")
    print("\n  admissions by anchor_year_group and unseen flag:")
    print(m4.groupby(["year_group", "unseen"]).size().to_string())
    print(
        "\n  NOTE: confirm the distinct anchor_year_group values above match "
        "the documented set before trusting the lower bounds."
    )

    m4 = m4[m4["unseen"]].drop(columns=["unseen"])
    both = pd.concat([m3, m4], ignore_index=True)
    both = attach_labels(both, Path(a.comorbidity_csv) if a.comorbidity_csv else None)

    both["n_char"] = both["text"].str.len()
    both["n_word"] = both["text"].str.split().str.len()

    print("\nDocument length by corpus (words):")
    print(both.groupby("corpus")["n_word"].describe()[["count", "mean", "50%", "max"]].to_string())
    print(
        "\n  If these differ materially, length is a corpus main effect that may\n"
        "  also interact with model. Consider length-matched cells, as in Paper 20."
    )

    print("\nLabel availability:")
    for col in [c for c in both.columns if c.startswith("task_")]:
        sub = both.dropna(subset=[col])
        print(f"  {col:<24} n={len(sub):>7,}", end="")
        if sub[col].dtype.kind in "ifb" and sub[col].nunique() <= 2:
            rates = sub.groupby("corpus")[col].mean()
            print(f"   positive rate by corpus: {rates.round(3).to_dict()}")
            if len(rates) == 2 and min(rates) > 0 and max(rates) / min(rates) > 1.5:
                print(f"      WARNING: base rates differ {max(rates) / min(rates):.1f}-fold. "
                      "That is a population difference, not a documentation one,\n"
                      "      and it will dominate the corpus main effect. Check the cohort "
                      "definition before encoding.")
        else:
            print(f"   classes: {sorted(sub[col].dropna().unique())}")
    if not any(c.startswith("task_") and c not in ("task_careunit", "task_mortality") for c in both.columns):
        print("\n  Semantic task skipped: no --comorbidity-csv supplied.")

    print("\nDe-identification placeholders per 1000 words:")
    for corpus, g in both.groupby("corpus"):
        s = g["text"].head(500)
        n3 = s.str.count(DEID_MIMIC3.pattern).sum()
        n4 = s.str.count(r"_{2,}").sum()
        w = g["n_word"].head(500).sum()
        print(f"  {corpus:<8} [** **]-style {1000 * n3 / max(w, 1):6.2f}   underscore {1000 * n4 / max(w, 1):6.2f}")

    out = Path(a.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cols = ["subject_id", "hadm_id", "corpus", "year_group", "n_char", "n_word"] + [
        c for c in both.columns if c.startswith("task_")
    ]
    both[cols].to_csv(out / "cohort.csv", index=False)
    both[["hadm_id", "corpus", "text"]].to_parquet(out / "notes.parquet", index=False)
    print(f"\nwrote {out / 'cohort.csv'} and {out / 'notes.parquet'}")
    return both


# --------------------------------------------------------------- stage: encode


def _windows_for(tok, text: str, chunking: str, window: int) -> list[list[int]]:
    """Token windows for one document.

    Tokenize once, window the TOKENS, then add specials per window. Windowing
    the raw string instead is what produced the document-prefix defect
    corrected in Paper 19.

    Specials are added by id. build_inputs_with_special_tokens was removed from
    the public tokenizer API; cls ... sep is the correct form for every
    architecture here (BERT, RoBERTa-family Longformer and BigBird, and
    Megatron-BERT), with the tokenizer supplying the right token ids.
    """
    body = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    wins = [body[s:s + window] for s in range(0, max(len(body), 1), window)] or [[]]
    if chunking == "first":
        wins = wins[:1]
    return [[tok.cls_token_id] + w + [tok.sep_token_id] for w in wins]


def _encode_batch(mdl, tok, device, built: list[list[int]], layer: int, pooling: str,
                  pad_to: int | None = None):
    """One padded forward pass over a flat list of token windows.

    pad_to fixes the sequence dimension at a constant width instead of the
    batch maximum. That costs some wasted compute on short windows and buys
    allocator stability: every forward pass then requests identically shaped
    tensors, so the caching allocator reuses one set of blocks.

    This matters specifically for BigBird. It pads internally to a multiple of
    block_size 64, so a run produces dozens of distinct widths (3008, 3264,
    3328, 3456 ... 4096), each a separate bucket in the MPS allocator. Measured
    on an M2 Max, throughput fell from 0.9 docs/s at calibration to 0.2 over
    2,000 documents, in a freshly started process with no other model loaded --
    169 minutes against a 38-minute projection. Longformer, which pads to
    multiples of attention_window 512 and so produces about eight distinct
    widths, held its projected time exactly in the same runs.
    """
    import torch

    width = max(len(b) for b in built)
    if pad_to:
        width = max(width, pad_to)
    ids_t = torch.full((len(built), width), tok.pad_token_id, dtype=torch.long)
    mask_t = torch.zeros((len(built), width), dtype=torch.long)
    for r, b in enumerate(built):
        ids_t[r, : len(b)] = torch.tensor(b)
        mask_t[r, : len(b)] = 1
    hs = mdl(input_ids=ids_t.to(device), attention_mask=mask_t.to(device)).hidden_states
    lay = hs[layer]
    if pooling == "cls":
        return lay[:, 0, :].float().cpu().numpy()
    m = mask_t.to(device).unsqueeze(-1).float()
    return ((lay * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()


def subsample(notes: pd.DataFrame, max_per_corpus: int | None, seed: int,
              length_match: bool = False, bins: int = 10) -> pd.DataFrame:
    """Deterministic per-corpus cap. A probe on 768 features does not need the
    full corpus, and the cap is what makes the second de-identification pass
    and the long-context models affordable.

    With length_match, the cap is spent on a length-balanced sample instead of
    a random one: documents are binned by word count on the pooled
    distribution and each bin contributes equally from both corpora. Document
    length differs between these corpora and drives the number of windows per
    document, so it is a corpus main effect that can interact with model.
    Matching costs nothing extra because the sample is being drawn anyway.

    The draw is a pure function of (notes, max_per_corpus, seed, length_match),
    which is what lets a later run add a model to a cached grid and still score
    it on exactly the same documents. The probe stage verifies that rather than
    trusting it.
    """
    if not max_per_corpus:
        return notes
    if not length_match:
        parts = [g.sample(n=min(len(g), max_per_corpus), random_state=seed)
                 for _, g in notes.groupby("corpus")]
        return (pd.concat(parts, ignore_index=True)
                .sample(frac=1.0, random_state=seed)
                .reset_index(drop=True))

    work = notes.copy()
    work["_nw"] = work["text"].str.split().str.len()
    work["_bin"] = pd.qcut(work["_nw"], q=bins, labels=False, duplicates="drop")
    per_bin = max_per_corpus // work["_bin"].nunique()
    parts = []
    for b, gb in work.groupby("_bin"):
        avail = gb.groupby("corpus").size()
        take = int(min(per_bin, avail.min()))
        if take <= 0:
            continue
        for _, g in gb.groupby("corpus"):
            parts.append(g.sample(n=take, random_state=seed))
    out = (pd.concat(parts, ignore_index=True)
           .sample(frac=1.0, random_state=seed)
           .reset_index(drop=True))
    print("  length-matched sample, mean words by corpus: "
          f"{out.groupby('corpus')['_nw'].mean().round(0).to_dict()}")
    print(f"  words per document: median {out['_nw'].median():.0f}, "
          f"decile 1 {out['_nw'].quantile(0.1):.0f}, decile 9 {out['_nw'].quantile(0.9):.0f}")
    return out.drop(columns=["_nw", "_bin"])


def release_device_memory(device: str) -> None:
    """Return this model's allocations to the system before loading the next.

    Deleting the module only drops the Python reference; the framework's caching
    allocator keeps the blocks. On CUDA that is usually harmless, but on MPS the
    cache is unified system memory, so across a grid of eleven checkpoints it
    accumulates until the machine swaps -- which is what turned a 39-minute
    projection into 59 minutes for the ninth model and 462 for the tenth.

    torch.mps.empty_cache() exists from torch 2.1; guarded so an older build
    degrades to the gc.collect() alone rather than failing.
    """
    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        empty = getattr(getattr(torch, "mps", None), "empty_cache", None)
        if empty is not None:
            empty()


def stage_encode(a) -> None:
    import time

    import torch

    out = Path(a.outdir).expanduser()
    notes = pd.read_parquet(out / "notes.parquet")
    notes = subsample(notes, a.max_per_corpus, a.seed, a.length_match)
    if a.deid == "normalized":
        notes["text"] = notes["text"].map(normalize_deid)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}   documents: {len(notes):,}   deid: {a.deid}   "
          f"pooling: {a.pooling}   chunking: {a.chunking}")
    print(f"batch budget: {a.batch_tokens:,} tokens, at most {a.batch_windows} windows")
    print(notes.groupby("corpus").size().to_string())

    keys = select_keys(a.models)
    todo, cached = [], []
    for k in keys:
        (todo if a.overwrite or not (out / f"emb_{k}_{a.deid}_{a.pooling}.npz").exists()
         else cached).append(k)
    if cached:
        print(f"\nreusing cached embeddings: {', '.join(cached)}")
        print("  (these must have been encoded with the SAME --max-per-corpus, "
              "--length-match, --seed and --deid;\n   the probe stage aborts if the "
              "document sets do not match)")
    if not todo:
        print("all requested embeddings cached; nothing to do")
        return
    print(f"to encode: {', '.join(todo)}\n")

    estimates: dict[str, float] = {}
    for key in todo:
        repo = MODELS[key]
        dest = out / f"emb_{key}_{a.deid}_{a.pooling}.npz"
        print(f"  {key}  <-  {repo}")
        tok, mdl = load_encoder(repo, device)

        window = model_window(tok, mdl, a.cap_len)
        # Budget the batch in TOKENS, not windows. A 4096-token window is eight
        # times the work of a 512-token one, so a fixed window count that suits
        # BERT-base will exhaust memory on the long-context pairs.
        batch_windows = max(1, min(a.batch_windows, a.batch_tokens // (window + 2)))
        fp = tokenizer_fingerprint(tok)
        # Fix the sequence dimension unless explicitly disabled. See
        # _encode_batch for why variable widths are the problem.
        pad_to = None if a.no_pad_fixed else window + 2
        print(f"    window {window} (+2 specials), {batch_windows} window(s) per forward pass"
              f"{'' if pad_to is None else f', padded to a fixed {pad_to}'}")
        print(f"    tokenizer {type(tok).__name__}, vocab {len(tok):,}, "
              f"probe -> {len(fp)} tokens")

        vecs, ids = [], []
        buf_built, buf_owner, buf_ids = [], [], []
        t0 = time.time()
        calibrated = False
        estimated_only = False

        def flush():
            if not buf_built:
                return
            arr = _encode_batch(mdl, tok, device, buf_built, a.layer, a.pooling, pad_to)
            owner = np.array(buf_owner)
            for j, hid in enumerate(buf_ids):
                vecs.append(arr[owner == j].mean(0))
                ids.append(hid)
            buf_built.clear(); buf_owner.clear(); buf_ids.clear()

        with torch.no_grad():
            for i, row in enumerate(notes.itertuples(index=False), start=1):
                built = _windows_for(tok, row.text, a.chunking, window)
                j = len(buf_ids)
                buf_ids.append(row.hadm_id)
                buf_built.extend(built)
                buf_owner.extend([j] * len(built))
                if len(buf_built) >= batch_windows:
                    flush()
                if not calibrated and i >= a.calibrate_docs:
                    flush()
                    rate = i / (time.time() - t0)
                    per_model = len(notes) / rate
                    estimates[key] = per_model
                    print(f"\n  CALIBRATION on {i} documents: {rate:.1f} docs/s")
                    print(f"  projected {per_model / 60:.0f} min for {key} -- rates differ "
                          "by architecture, so this is per-model, not per-pass\n", flush=True)
                    calibrated = True
                    if a.estimate_only:
                        estimated_only = True
                        break
                if i % 2000 == 0:
                    el = time.time() - t0
                    print(f"    {key}: {i:,}/{len(notes):,}  {el / 60:.0f} min elapsed, "
                          f"{(len(notes) - i) / (i / el) / 60:.0f} min left", flush=True)
            if not estimated_only:
                flush()

        # --estimate-only times every model in the pass rather than stopping at
        # the first. With one architecture that distinction did not matter; with
        # BERT-base, Longformer, BigBird and Megatron-BERT in the same grid, a
        # projection from the first model would be wrong for the other four.
        if estimated_only:
            print(f"  {key}: timing only, nothing written\n")
            del mdl, tok
            release_device_memory(device)
            continue

        emb = np.vstack(vecs)
        np.savez_compressed(
            dest,
            hadm_id=np.array(ids),
            emb=emb,
            window=np.array([window]),
            repo=np.array([repo]),
            tok_fp=fp,
            tok_class=np.array([type(tok).__name__]),
            vocab_size=np.array([len(tok)]),
        )
        rate = len(notes) / max(time.time() - t0, 1e-9)
        print(f"  {key}: wrote {dest.name}  {emb.shape}  window {window}  "
              f"in {(time.time() - t0) / 60:.1f} min ({rate:.1f} docs/s)")
        if key in estimates and estimates[key] > 0:
            actual = time.time() - t0
            if actual > 1.4 * estimates[key]:
                print(f"  WARNING: took {actual / estimates[key]:.1f}x the calibrated "
                      "projection. The device cache is filling across models;\n"
                      "  if this grows, run the remaining models one per process with "
                      "--models <key>.")
        del mdl, tok
        release_device_memory(device)
        print()

    if a.estimate_only and estimates:
        other = "normalized" if a.deid == "raw" else "raw"
        print("=" * 62)
        print(f"PROJECTED RUN TIME   {len(notes):,} documents, --deid {a.deid}")
        print("=" * 62)
        for k, secs in estimates.items():
            print(f"  {k:<24} {secs / 60:>6.0f} min")
        tot = sum(estimates.values())
        print(f"  {'TOTAL':<24} {tot / 60:>6.0f} min   ({tot / 3600:.1f} h)")
        print(f"\n  The --deid {other} pass costs the same again for these models.")
        print("  Nothing was written. Drop --estimate-only to run.")


# ---------------------------------------------------------------- stage: probe


def patient_folds(subject_ids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Assign folds by PATIENT, never by note, so no patient spans train/test."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(subject_ids)
    assign = dict(zip(uniq, rng.integers(0, k, size=len(uniq))))
    return np.array([assign[s] for s in subject_ids])


def fit_probe(X: np.ndarray, y: np.ndarray, folds: np.ndarray, alpha: float) -> float:
    """Cross-validated AUC from an L2-regularized logistic probe (statsmodels).

    Uses GLM(Binomial).fit_regularized with L1_wt=0, i.e. ridge. Logit's own
    fit_regularized defaults to L1, which is a different penalty and, measured
    at these dimensions (n ~ 14,600, p = 768), runs ~100x slower: 81 s per fold
    against 0.8 s, or 4.5 h against 3 min across the full grid.
    """
    import statsmodels.api as sm

    aucs = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        Xtr = sm.add_constant(X[tr], has_constant="add")
        res = sm.GLM(y[tr], Xtr, family=sm.families.Binomial()).fit_regularized(
            alpha=alpha, L1_wt=0
        )
        p = np.asarray(res.predict(sm.add_constant(X[te], has_constant="add")))
        # Mann-Whitney U formulation of AUC; no sklearn.
        order = np.argsort(p)
        ranks = np.empty(len(p), dtype=float)
        ranks[order] = np.arange(1, len(p) + 1)
        pos, neg = y[te] == 1, y[te] == 0
        n1, n0 = pos.sum(), neg.sum()
        aucs.append((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(aucs)) if aucs else float("nan")


def pair_contrasts(res: pd.DataFrame) -> pd.DataFrame:
    """Within-pair difference-in-differences, one row per (pair, task).

        adv_mimic3 = treated - control on MIMIC-III   (the in-domain advantage)
        adv_mimic4 = treated - control on MIMIC-IV    (does it transfer?)
        did        = adv_mimic3 - adv_mimic4          (corpus-specific residual)

    A general representational gain from continued pretraining appears in both
    advantages and cancels in the DiD. Only an advantage tied to the corpus
    that was in pretraining survives.
    """
    piv = res.pivot_table(index="task", columns=["model", "corpus"], values="auc")
    rows = []
    for ctrl, treat, label in PAIRS:
        for task in piv.index:
            try:
                a3 = piv.loc[task, (treat, "mimic3")] - piv.loc[task, (ctrl, "mimic3")]
                a4 = piv.loc[task, (treat, "mimic4")] - piv.loc[task, (ctrl, "mimic4")]
            except KeyError:
                continue
            if pd.isna(a3) or pd.isna(a4):
                continue
            rows.append({"pair": label, "recipe": PAIR_RECIPE[label],
                         "control": ctrl, "treated": treat, "task": task,
                         "adv_mimic3": float(a3), "adv_mimic4": float(a4),
                         "did": float(a3) - float(a4)})
    return pd.DataFrame(rows)


def _ttest(vals: np.ndarray):
    from statsmodels.stats.weightstats import DescrStatsW

    d = DescrStatsW(np.asarray(vals, dtype=float))
    t, pval, dfree = d.ttest_mean(0.0)
    lo, hi = d.tconfint_mean()
    return float(t), float(pval), float(dfree), float(lo), float(hi)


def report_pairs(con: pd.DataFrame, windows: dict[str, int]) -> None:
    print("\n" + "=" * 78)
    print("MATCHED-PAIR CONTRASTS  (the estimand)")
    print("=" * 78)
    print("\nPer pair and task, AUC units:")
    print(con[["pair", "task", "adv_mimic3", "adv_mimic4", "did"]]
          .round(4).to_string(index=False))

    print("\nMean by pair:")
    agg = con.groupby(["recipe", "pair"]).agg(
        n_tasks=("did", "size"),
        adv_mimic3=("adv_mimic3", "mean"),
        adv_mimic4=("adv_mimic4", "mean"),
        did=("did", "mean"),
        did_sd=("did", "std"),
    )
    agg["specific_share"] = (agg["did"] / agg["adv_mimic3"]).where(agg["adv_mimic3"] > 0.002)
    print(agg.round(4).to_string())
    print("\n  specific_share = did / adv_mimic3, i.e. the fraction of the in-domain")
    print("  advantage that does not transfer. Blank where there is no advantage")
    print("  to take a fraction of (adv_mimic3 <= 0.002).")

    print("\n  adv_mimic3 is the PREMISE TEST: is there an in-domain advantage at")
    print("  all on the corpus that was in pretraining? If it is ~0, there is")
    print("  nothing for a corpus-specificity account to explain.")
    print("  did is the ESTIMAND: advantage present on MIMIC-III that does not")
    print("  carry to MIMIC-IV. A general gain cancels here.")

    # Two inferential units, reported together because they bracket the truth.
    vals = con["did"].to_numpy(dtype=float)
    if len(vals) >= 3:
        t, p, dfree, lo, hi = _ttest(vals)
        print(f"\nPooled over {len(vals)} (pair x task) contrasts -- OPTIMISTIC:")
        print(f"  mean DiD {vals.mean():+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   "
              f"t({dfree:.0f}) = {t:.2f}, p = {p:.3f}")
        print("  Tasks within a pair share documents, and pairs within a recipe share")
        print("  a training procedure, so these 12-20 rows are not independent.")

    rec = con.groupby("recipe")["did"].mean()
    if len(rec) >= 3:
        t, p, dfree, lo, hi = _ttest(rec.to_numpy())
        print(f"\nOver {len(rec)} independent recipes -- CONSERVATIVE:")
        print(rec.round(4).to_string())
        print(f"  mean DiD {rec.mean():+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   "
              f"t({dfree:.0f}) = {t:.2f}, p = {p:.3f}")
        print("  This is the unit a reviewer will hold you to. With three or four")
        print("  recipes the interval is wide by construction; report it anyway.")
    elif len(rec):
        print(f"\nRecipe-level means ({len(rec)} recipe(s); need 3 for an interval):")
        print(rec.round(4).to_string())

    a3 = con["adv_mimic3"].to_numpy(dtype=float)
    print(f"\nIn-domain advantage across all pairs: mean {a3.mean():+.4f}, "
          f"range [{a3.min():+.4f}, {a3.max():+.4f}]")

    # Window scheme caveat. The DiD is valid within a pair whatever the window,
    # but the ADVANTAGE MAGNITUDES are not on one footing across pairs if the
    # pairs were encoded at different lengths.
    pair_windows = {}
    for ctrl, treat, label in PAIRS:
        if ctrl in windows and treat in windows:
            pair_windows[label] = (windows[ctrl], windows[treat])
    mismatched = {k: v for k, v in pair_windows.items() if v[0] != v[1]}
    if mismatched:
        raise SystemExit(
            "pair members encoded at different window lengths, so the within-pair "
            f"difference is confounded by the window scheme: {mismatched}\n"
            "Re-encode with --cap-len to force a common length, or --overwrite the "
            "odd member."
        )
    distinct = sorted({v[0] for v in pair_windows.values()})
    if len(distinct) > 1:
        print(f"\n  NOTE: pairs were encoded at different window lengths {distinct}.")
        print("  Each DiD is internally valid, but adv_mimic3 magnitudes are not")
        print("  directly comparable ACROSS pairs. For a like-for-like comparison")
        print("  re-run with --cap-len 512 as a sensitivity analysis.")


def report_reference(res: pd.DataFrame) -> None:
    """GatorTron and the general-domain reference, against the pair members."""
    present = set(res["model"].unique())
    refs = [k for k in CLINICAL_NOT_MIMIC if k in present]
    if not refs:
        return
    treated = [k for k, v in SAW_MIMIC3.items() if v and k in present]
    naive = [k for k, v in SAW_MIMIC3.items()
             if not v and k in present and k not in CLINICAL_NOT_MIMIC]
    if not treated or not naive:
        return

    print("\n" + "-" * 78)
    print("REFERENCE: clinical pretraining WITHOUT MIMIC exposure")
    print("-" * 78)
    rows = []
    for corpus in ["mimic3", "mimic4"]:
        sub = res[res["corpus"] == corpus]
        if sub.empty:
            continue
        row = {"corpus": corpus,
               "naive (no clinical)": sub[sub["model"].isin(naive)]["auc"].mean(),
               "MIMIC-trained": sub[sub["model"].isin(treated)]["auc"].mean()}
        for r in refs:
            row[f"{r} (clinical, no MIMIC)"] = sub[sub["model"] == r]["auc"].mean()
        rows.append(row)
    print(pd.DataFrame(rows).set_index("corpus").round(4).to_string())
    print("\n  If the no-MIMIC clinical model matches the MIMIC-trained ones on")
    print("  MIMIC-III, clinical register rather than exposure to this corpus")
    print("  explains the advantage. Architecture, size and vocabulary all differ")
    print("  here, so this is descriptive and not a controlled contrast.")


def stage_probe(a) -> None:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    out = Path(a.outdir).expanduser()
    cohort = pd.read_csv(out / "cohort.csv")
    tasks = [c for c in cohort.columns if c.startswith("task_")]
    if a.tasks:
        want = [t.strip().lower() for t in a.tasks.split(",") if t.strip()]
        tasks = [t for t in tasks if any(w in t.lower() for w in want)]
        if not tasks:
            raise SystemExit(f"--tasks {a.tasks!r} matched no task column; "
                             f"available: {[c for c in cohort.columns if c.startswith('task_')]}")
    print(f"deid: {a.deid}   tasks: {', '.join(tasks)}")
    if a.deid == "raw":
        print("  NOTE: raw is the sensitivity analysis. The de-identification surface\n"
              "  form differs between the corpora and adds variance; --deid normalized\n"
              "  is the primary analysis.")

    keys = select_keys(a.models)
    loaded, windows, fps, tokclass, missing = {}, {}, {}, {}, []
    for key in keys:
        f = out / f"emb_{key}_{a.deid}_{a.pooling}.npz"
        if not f.exists():
            missing.append(key)
            continue
        z = np.load(f, allow_pickle=False)
        loaded[key] = (z["hadm_id"], z["emb"])
        if "window" in z.files:
            windows[key] = int(z["window"][0])
        if "tok_fp" in z.files:
            fps[key] = z["tok_fp"]
            tokclass[key] = str(z["tok_class"][0]) if "tok_class" in z.files else "?"
    if missing:
        print(f"  no embeddings for: {', '.join(missing)} "
              f"(run --stage encode --deid {a.deid})")
    if not loaded:
        raise SystemExit("no embeddings found at all; run --stage encode first")

    # Every model must have been scored on the same documents, or a contrast
    # between two of them is partly a contrast between two samples. This is the
    # failure mode when a cached grid is extended with different
    # --max-per-corpus or --length-match flags, and it would not announce itself.
    ref_key, (ref_ids, _) = next(iter(loaded.items()))
    ref = set(ref_ids.tolist())
    for key, (ids, _) in loaded.items():
        s = set(ids.tolist())
        if s != ref:
            raise SystemExit(
                f"document-set mismatch: {key} has {len(s):,} hadm_ids, {ref_key} has "
                f"{len(ref):,}, overlap {len(s & ref):,}.\n"
                "The cached embeddings were not all encoded from the same subsample. "
                "Re-run --stage encode with identical --max-per-corpus, --length-match "
                "and --seed (add --overwrite), or move the stale .npz files aside."
            )
    print(f"document set: {len(ref):,} admissions, identical across {len(loaded)} model(s)")
    if windows:
        print("windows: " + ", ".join(f"{k}={v}" for k, v in windows.items()))

    # Within a pair the two checkpoints must tokenize identically. They share a
    # vocabulary by construction, but the fast and slow implementations are
    # chosen independently at load time from whatever each repository happens to
    # ship: google/bigbird-roberta-base carries only spiece.model while
    # Clinical-BigBird carries tokenizer.json, so one member can land on the
    # slow tokenizer and the other on the fast one. If they diverge, the two
    # models saw different token sequences and the within-pair difference is no
    # longer attributable to pretraining. Refuse rather than report it.
    checked, unverifiable = [], []
    for ctrl, treat, label in PAIRS:
        if ctrl not in loaded or treat not in loaded:
            continue
        if ctrl not in fps or treat not in fps:
            unverifiable.append(label)
            continue
        if fps[ctrl].shape != fps[treat].shape or not np.array_equal(fps[ctrl], fps[treat]):
            raise SystemExit(
                f"tokenizer mismatch within pair '{label}':\n"
                f"  {ctrl:<24} {tokclass.get(ctrl, '?')}  probe -> {len(fps[ctrl])} tokens\n"
                f"  {treat:<24} {tokclass.get(treat, '?')}  probe -> {len(fps[treat])} tokens\n"
                "The two members tokenize the same text differently, so their "
                "difference is not attributable to pretraining.\n"
                "Install the tokenizer conversion dependencies (protobuf, "
                "sentencepiece -- both are in this script's header) and re-encode "
                "both members with --overwrite."
            )
        checked.append(label)
    if checked:
        print(f"tokenizer check: {len(checked)} pair(s) verified identical")
    if unverifiable:
        print(f"tokenizer check: NOT verifiable for {unverifiable}")
        print("  (embeddings predate fingerprinting; re-encode with --overwrite to cover them)")
    print()

    rows = []
    for key, (ids, emb) in loaded.items():
        e = pd.DataFrame(emb)
        e["hadm_id"] = ids
        df = cohort.merge(e, on="hadm_id", how="inner")
        feat = [c for c in df.columns if isinstance(c, int)]
        X = df[feat].to_numpy(dtype=float)

        for task in tasks:
            sub = df[task].notna().to_numpy()
            if sub.sum() < a.min_cell:
                continue
            for corpus in df["corpus"].unique():
                sel = sub & (df["corpus"] == corpus).to_numpy()
                if sel.sum() < a.min_cell:
                    continue
                yv = df.loc[sel, task]
                targets = (
                    {task: (yv == 1).astype(int).to_numpy()}
                    if yv.nunique() <= 2
                    else {f"{task}:{c}": (yv == c).astype(int).to_numpy() for c in sorted(yv.unique())}
                )
                folds = patient_folds(df.loc[sel, "subject_id"].to_numpy(), a.folds, a.seed)
                for name, yy in targets.items():
                    if yy.sum() < a.min_pos or (1 - yy).sum() < a.min_pos:
                        continue
                    if a.permute:
                        # Negative control: labels shuffled within the cell.
                        # A well-behaved probe returns AUC ~ 0.50 here.
                        yy = np.random.default_rng(a.seed).permutation(yy)
                    auc = fit_probe(X[sel], yy, folds, a.alpha)
                    rows.append(
                        {"model": key, "domain_rank": DOMAIN_RANK[key], "saw_mimic3": SAW_MIMIC3[key],
                         "corpus": corpus, "task": name, "n": int(sel.sum()), "auc": auc}
                    )
                    print(f"  {key:<22} {corpus:<8} {name:<28} n={sel.sum():>6,}  AUC={auc:.4f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / f"probe_{a.deid}_{a.pooling}.csv", index=False)
    if res.empty:
        print("no cells met the minimum size; nothing to decompose")
        return

    con = pair_contrasts(res)
    if con.empty:
        print("\nno matched pair has both members encoded; the DiD cannot be formed.")
    else:
        report_pairs(con, windows)
        con.to_csv(out / f"paircontrasts_{a.deid}_{a.pooling}.csv", index=False)

    report_reference(res)

    # Secondary and descriptive only: the pooled 2-group comparison from the v5
    # pilot. Kept so the two designs can be reported side by side, and because
    # the within-group spread it exposes is the argument for matched pairs.
    print("\n" + "-" * 78)
    print("SECONDARY: pooled design (descriptive -- model identity is not controlled)")
    print("-" * 78)
    if res["model"].nunique() > 1 and res["corpus"].nunique() > 1:
        m = smf.ols("auc ~ C(model) * C(corpus) + C(task)", data=res).fit()
        aov = sm.stats.anova_lm(m, typ=2)
        aov["eta_sq"] = aov["sum_sq"] / aov["sum_sq"].sum()
        print(aov[["sum_sq", "df", "eta_sq"]].to_string())

    piv = res.pivot_table(index=["model", "saw_mimic3"], columns="corpus", values="auc")
    if {"mimic3", "mimic4"}.issubset(piv.columns):
        piv["drop"] = piv["mimic3"] - piv["mimic4"]
        print("\nMean AUC by model and corpus, and the drop:")
        print(piv.round(4).to_string())
        seen = piv[piv.index.get_level_values("saw_mimic3")]["drop"]
        naive = piv[~piv.index.get_level_values("saw_mimic3")]["drop"]
        if len(seen) > 1 and len(naive) > 1:
            print(f"\n  mean drop, saw MIMIC-III : {seen.mean():+.4f}  "
                  f"(spread {seen.max() - seen.min():.4f} over {len(seen)} models)")
            print(f"  mean drop, naive         : {naive.mean():+.4f}  "
                  f"(spread {naive.max() - naive.min():.4f} over {len(naive)} models)")
            print(f"  differential             : {seen.mean() - naive.mean():+.4f}")
            spread = max(seen.max() - seen.min(), naive.max() - naive.min())
            diff = abs(seen.mean() - naive.mean())
            if diff > 0 and spread > diff:
                print(f"\n  WARNING: the largest within-group spread ({spread:.4f}) exceeds the\n"
                      f"  between-group differential ({diff:.4f}) by {spread / diff:.1f}x. Model identity\n"
                      "  varies more than the exposure does, so this pooled contrast is not\n"
                      "  interpretable. Use the matched-pair DiD above.")

    print(f"\nwrote {out / f'probe_{a.deid}_{a.pooling}.csv'}")
    if not con.empty:
        print(f"wrote {out / f'paircontrasts_{a.deid}_{a.pooling}.csv'}")


# -------------------------------------------------------------- stage: compare


def stage_compare(a) -> None:
    """Raw against normalized, side by side, from the two paircontrasts files.

    This is the de-identification mechanism test: if the DiD collapses when the
    placeholder forms are mapped to a common token, the corpus-specific
    advantage was surface-form recognition. Read it with the asymmetry in mind
    -- MIMIC-III placeholders carry content ([**Hospital1 18**]) and MIMIC-IV's
    underscore runs do not, so normalizing deletes information from one corpus
    and not the other. It bounds the surface-form contribution from above.
    """
    out = Path(a.outdir).expanduser()
    frames = {}
    for deid in ("raw", "normalized"):
        f = out / f"paircontrasts_{deid}_{a.pooling}.csv"
        if f.exists():
            df = pd.read_csv(f)
            # Files written before recipe grouping existed carry no recipe
            # column. Backfill from the pair label rather than refusing to read
            # a pass that is otherwise perfectly good.
            if "recipe" not in df.columns:
                df["recipe"] = df["pair"].map(PAIR_RECIPE).fillna("unknown")
            frames[deid] = df
        else:
            print(f"  missing {f.name}; run --stage probe --deid {deid}")
    if len(frames) < 2:
        raise SystemExit("need both passes; nothing to compare")

    # An outer join across passes is honest but silently pairs a 5-pair run
    # against a 3-pair one. Say so rather than letting NaNs explain it.
    sets = {d: set(df["pair"].unique()) for d, df in frames.items()}
    if sets["raw"] != sets["normalized"]:
        only_r = sets["raw"] - sets["normalized"]
        only_n = sets["normalized"] - sets["raw"]
        print("  WARNING: the two passes do not cover the same pairs.")
        if only_r:
            print(f"    raw only:        {sorted(only_r)}")
        if only_n:
            print(f"    normalized only: {sorted(only_n)}")
        print("    Rows below are blank where a pair is missing from a pass. Encode")
        print("    the missing models for that --deid and re-run its probe.\n")

    merged = None
    for deid, df in frames.items():
        g = (df.groupby(["recipe", "pair"])
               .agg(**{f"adv3_{deid}": ("adv_mimic3", "mean"),
                       f"adv4_{deid}": ("adv_mimic4", "mean"),
                       f"did_{deid}": ("did", "mean"),
                       f"did_sd_{deid}": ("did", "std")}))
        merged = g if merged is None else merged.join(g, how="outer")

    print("=" * 78)
    print("DE-IDENTIFICATION MECHANISM TEST: raw vs normalized placeholders")
    print("=" * 78)
    cols = [c for c in ["adv3_raw", "adv3_normalized", "did_raw", "did_normalized",
                        "did_sd_raw", "did_sd_normalized"] if c in merged.columns]
    print("\n" + merged[cols].round(4).to_string())

    if {"did_raw", "did_normalized"}.issubset(merged.columns):
        merged["did_shift"] = merged["did_normalized"] - merged["did_raw"]
        print("\nChange in DiD on normalizing (negative = the format cue was "
              "carrying the effect):")
        print(merged[["did_raw", "did_normalized", "did_shift"]].round(4).to_string())
        print(f"\n  mean shift across pairs: {merged['did_shift'].mean():+.4f}")
        print("  A shift near zero rules the placeholder surface form out as the")
        print("  mechanism. A large negative shift implicates it -- subject to the")
        print("  asymmetry that normalizing also deletes MIMIC-III placeholder content.")

    if {"did_sd_raw", "did_sd_normalized"}.issubset(merged.columns):
        r, n = merged["did_sd_raw"].mean(), merged["did_sd_normalized"].mean()
        if n and n > 0:
            print(f"\n  mean across-task SD of the DiD: raw {r:.4f}, normalized {n:.4f} "
                  f"({r / n:.1f}x)")
            print("  Normalizing reduces variance if the format cue was adding noise,")
            print("  which is the case for treating normalized as the primary analysis.")

    merged.to_csv(out / f"deid_comparison_{a.pooling}.csv")
    print(f"\nwrote {out / f'deid_comparison_{a.pooling}.csv'}")


# ---------------------------------------------------------------------- main


def main() -> int:
    p = argparse.ArgumentParser(description="Paper 21a domain ladder, five matched pairs")
    p.add_argument("--stage", choices=["cohort", "encode", "probe", "compare"], default="cohort")
    p.add_argument("--mimic3", default="~/physionet.org/files/mimiciii/1.4")
    p.add_argument("--mimic3-notes", default=None, help="defaults to --mimic3")
    p.add_argument("--mimic4", default="~/physionet.org/files/mimiciv/3.1")
    p.add_argument("--mimic4-notes", default="~/physionet.org/files/mimic-iv-note/2.2/note")
    p.add_argument("--comorbidity-csv", default=None,
                   help="your validated Charlson table: hadm_id + one binary column per flag")
    p.add_argument("--outdir", default="~/projects/paper21a/out")
    p.add_argument("--deid", choices=["raw", "normalized"], default="normalized",
                   help="normalized is the primary analysis; raw is the sensitivity check")
    p.add_argument("--chunking", choices=["mean", "first"], default="mean")
    p.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    p.add_argument("--layer", type=int, default=-1, help="hidden-state index; -1 is the final layer")
    p.add_argument("--models", default=None,
                   help="comma-separated subset of " + ",".join(MODELS) + "; default all")
    p.add_argument("--tasks", default=None,
                   help="comma-separated substrings of task columns to probe, e.g. "
                        "'careunit'. Mortality is saturated (AUC>0.97) because discharge "
                        "summaries state the outcome, so it leaves no headroom for a "
                        "domain effect; default is all tasks")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--min-cell", type=int, default=200, help="minimum documents per (task, corpus) cell")
    p.add_argument("--min-pos", type=int, default=50, help="minimum per class within a cell")
    p.add_argument("--alpha", type=float, default=1e-3,
                   help="ridge penalty for the GLM probe, identical across all models; "
                        "AUC is flat over 1e-5..1e-1 at these dimensions")
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--permute", action="store_true",
                   help="negative control: shuffle labels within each cell; AUC should fall to ~0.50")
    p.add_argument("--all-admissions", action="store_true",
                   help="do NOT restrict MIMIC-IV to ICU admissions; populations then differ")
    p.add_argument("--max-per-corpus", type=int, default=15000,
                   help="cap documents per corpus; 0 or omit --max-per-corpus for all")
    p.add_argument("--length-match", action="store_true",
                   help="spend the per-corpus cap on a length-balanced sample rather than a random one")
    p.add_argument("--cap-len", type=int, default=None,
                   help="force a common maximum sequence length across architectures, "
                        "e.g. 512, so advantage magnitudes are comparable across pairs; "
                        "default is each checkpoint's own maximum")
    p.add_argument("--batch-windows", type=int, default=64,
                   help="upper bound on token windows per forward pass")
    p.add_argument("--batch-tokens", type=int, default=32768,
                   help="token budget per forward pass; the long-context models take "
                        "proportionally fewer windows so memory stays flat")
    p.add_argument("--no-pad-fixed", action="store_true",
                   help="pad each batch to its own maximum instead of a constant width. "
                        "Variable widths fragment the MPS caching allocator badly on "
                        "BigBird, which pads internally to multiples of 64: measured "
                        "0.9 docs/s falling to 0.2 over one run. Only use this to "
                        "reproduce that behaviour")
    p.add_argument("--calibrate-docs", type=int, default=200,
                   help="documents to time before projecting the run")
    p.add_argument("--estimate-only", action="store_true",
                   help="print the projected run time and stop")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    if a.stage == "cohort":
        stage_cohort(a)
    elif a.stage == "encode":
        stage_encode(a)
    elif a.stage == "compare":
        stage_compare(a)
    else:
        stage_probe(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
