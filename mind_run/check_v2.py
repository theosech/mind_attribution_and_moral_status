#!/usr/bin/env python3
"""One line per finished v2 model: rows, off-scale cells, and the largest difference from the paper's
shipped logit ratings on Gray's 13 characters x 17 capacities (base wording)."""
import json
import sys
from pathlib import Path

import numpy as np

import conditions_v2 as C
from utils.entities import ENTITY_NAMES

HERE = Path(__file__).resolve().parent
print(f"{'model':26s} {'rows':>6s} {'refused':>7s} {'max diff':>8s} {'mean':>6s}  own answer")
for out in sorted((HERE / (sys.argv[1] if len(sys.argv) > 1 else "outputs_v2_cluster")).iterdir()):
    if not list(out.glob("rows.jsonl*")):
        continue
    import gzip
    f = out / "rows.jsonl"
    with (open(f) if f.exists() else gzip.open(out / "rows.jsonl.gz", "rt")) as fh:
        rows = [json.loads(l) for l in fh]
    base = {(r["char_id"], r["q_id"]): r for r in rows if r["block"] == "A"}
    d = np.load(C.UPSTREAM / "data" / "exp_1" / out.name / "logit_v2_individual_original.npz", allow_pickle=True)
    caps, ents = [str(x) for x in d["capacity_keys"]], [str(x) for x in d["entity_keys"]]
    shipped = d["expected_per_cell"].astype(float)
    diffs = [abs(base[(e if e != "you_self" else "you_orig", k)]["expected"] - shipped[caps.index(k), ents.index(e)])
             for k in C.GRAY_E + C.GRAY_A for e in ENTITY_NAMES if (e if e != "you_self" else "you_orig", k) in base]
    off = np.array([r["off_scale"] for r in rows])
    sd = json.loads((out / "self_description.json").read_text())
    flag = "" if len(rows) == 13248 else "  PARTIAL"
    print(f"{out.name:26s} {len(rows):6d} {int((off > 0.5).sum()):7d} {max(diffs):8.3f} {np.mean(diffs):6.3f}  "
          f"{sd['greedy']!r} -> {sd['own_phrase']!r}{' ODD' if sd['flag_odd'] else ''}{flag}")
