#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Paper 21: builds results/expand_eval_v3_merged.json, the evaluation-pipeline results
the manuscript reports.

Purpose: take every condition from expand_eval_v3_random.json (ties ordered by a fixed
random order of documents, independent of the target) and, for the dense encoders in
the enlarged pools only, the values from expand_eval_v2.json, because v3 could not
recompute them (their scores were stored at half precision).
Input:  <results>/expand_eval_v2.json, <results>/expand_eval_v3_random.json
Output: <results>/expand_eval_v3_merged.json
Usage:  uv run paper21c_merge_eval_v1.py --results ../results
"""
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
p.add_argument("--results", type=Path, required=True)
a = p.parse_args()
v2 = json.load(open(a.results / "expand_eval_v2.json"))
v3 = json.load(open(a.results / "expand_eval_v3_random.json"))
m = dict(v3)
m["large"] = dict(v3["large"])
for f in ("mpnet", "e5"):
    if f in v3["large"] or f not in v2["large"]:
        raise SystemExit(f"unexpected: dense large-pool entry for {f}")
    m["large"][f] = v2["large"][f]
m["provenance"] = {"base": "expand_eval_v3_random.json (tie rule random)",
                   "large_dense_from": "expand_eval_v2.json (dense large-pool scores stored at half precision; not recomputed)"}
json.dump(m, open(a.results / "expand_eval_v3_merged.json", "w"))
print("wrote", a.results / "expand_eval_v3_merged.json")
