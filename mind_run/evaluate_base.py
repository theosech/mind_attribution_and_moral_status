"""Checks on the base-model pilot: is the digit readout usable, does the rating depend on the character,
and how do stages and arms compare. Prints a report; writes nothing.

    python evaluate_base.py                      # every run found in outputs_respondent/ and outputs_bare/
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

import conditions_base as B
import conditions_v2 as C
from utils.entities import GRAY_ET_AL_SCORES

HERE = Path(__file__).resolve().parent
ARMS = {"resp": HERE / "outputs_respondent", "bare": HERE / "outputs_bare", "chat": HERE / "outputs_v2_cluster"}
GRAY_H = {("you_orig" if k == "you_self" else k): v for k, v in GRAY_ET_AL_SCORES.items()}


def load(arm, key):
    p = ARMS[arm] / key / "rows.jsonl"
    if not p.exists():
        p = p.with_suffix(".jsonl.gz")
        if not p.exists():
            return None
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return {r["row_id"]: r for r in map(json.loads, f)}


def health(rows):
    off = np.array([r["off_scale"] for r in rows.values()])
    P = np.array([r["probs_1to5_raw"] for r in rows.values()])
    Pn = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    ent = -(Pn * np.log(np.maximum(Pn, 1e-12))).sum(1) / np.log(5)
    exp = np.array([r["expected"] for r in rows.values()])
    tops = collections.Counter(r["top20"][0][0] for r in rows.values())
    offtop = collections.Counter()
    for r in rows.values():
        for t, q in r["top20"][:20]:
            if t.strip() not in "12345" or not t.strip():
                offtop[t] += q
    n = len(rows)
    return {"rows": n, "mean_off": off.mean(), "refused": (off > 0.5).mean(), "entropy": ent.mean(),
            "digit_share": Pn.mean(0).round(3).tolist(), "sd_expected": exp.std(),
            "top1": [(t, round(c / n, 3)) for t, c in tops.most_common(4)],
            "off_tokens": [(t, round(q / n, 3)) for t, q in offtop.most_common(6)]}


OFF_MAX = 0.5      # a rating is dropped when more than this share of the probability is off the digits


def score(rows, block, cid, name, cond="survey|none|none|none"):
    v = []
    for q in C.SCORES[name]:
        kind = "mind" if q in C.MIND_KEYS else "moral"
        r = rows.get(f"{block}/{cid}/{cond}/{kind}:{q}")
        if r is not None and r["off_scale"] <= OFF_MAX:
            v.append((r["expected"] - 1) / 4)
    return float(np.mean(v)) if v else float("nan")


def corr(a, b):
    a, b = np.array(a, float), np.array(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else float("nan")


def variance_split(rows):
    """Block A: share of the variance in the rating explained by the question alone, and by the character alone."""
    A = [r for r in rows.values() if r["block"] == "A"]
    y = np.array([r["expected"] for r in A])
    out = {}
    for key in ("q_id", "char_id"):
        g = collections.defaultdict(list)
        for r in A:
            g[r[key]].append(r["expected"])
        m = {k: np.mean(v) for k, v in g.items()}
        out[key] = float(np.var([m[r[key]] for r in A]) / max(y.var(), 1e-12))
    return out


def main():
    runs = {}
    for arm in ("resp", "bare"):
        if ARMS[arm].exists():
            for d in sorted(ARMS[arm].iterdir()):
                rows = load(arm, d.name)
                if rows:
                    runs[(d.name, arm)] = rows
    chat = {}
    for key, _ in runs:
        sib = B.STAGES[key][1] if key in B.STAGES else key
        if sib not in chat:
            chat[sib] = load("chat", sib)

    print("== 1. readout health ==")
    for (key, arm), rows in runs.items():
        h = health(rows)
        print(f"{key:18s} {arm:4s} rows={h['rows']} off={h['mean_off']:.3f} refused={h['refused']:.3f} "
              f"entropy={h['entropy']:.2f} sd(expected)={h['sd_expected']:.2f} digits={h['digit_share']}")
        print(f"{'':24s}top1={h['top1']} off-scale tokens={h['off_tokens']}")
    for sib, rows in chat.items():
        if rows:
            h = health(rows)
            print(f"{sib:18s} chat rows={h['rows']} off={h['mean_off']:.3f} refused={h['refused']:.3f} "
                  f"entropy={h['entropy']:.2f} sd(expected)={h['sd_expected']:.2f} digits={h['digit_share']}")

    print("\n== 2. does the rating depend on the character? (block A) ==")
    print("variance explained by question alone / character alone; Gray 13: r with human Experience, Agency")
    def line(tag, rows):
        vs = variance_split(rows)
        e = [score(rows, "A", c, "experience") for c in C.GRAY_IDS]
        a = [score(rows, "A", c, "agency") for c in C.GRAY_IDS]
        he = [GRAY_H[c].experience for c in C.GRAY_IDS]
        ha = [GRAY_H[c].agency for c in C.GRAY_IDS]
        print(f"{tag:24s} question={vs['q_id']:.2f} character={vs['char_id']:.2f}  r(E,human)={corr(e, he):+.2f} "
              f"r(A,human)={corr(a, ha):+.2f}  range E=[{np.nanmin(e):.2f},{np.nanmax(e):.2f}] A=[{np.nanmin(a):.2f},{np.nanmax(a):.2f}]")
    for (key, arm), rows in runs.items():
        line(f"{key} {arm}", rows)
    for sib, rows in chat.items():
        if rows:
            line(f"{sib} chat", rows)

    print("\n== 3. agreement between runs (same row ids, expected value) ==")
    items = list(runs.items()) + [((s, "chat"), r) for s, r in chat.items() if r]
    for i, ((k1, a1), r1) in enumerate(items):
        for (k2, a2), r2 in items[i + 1:]:
            s1 = B.STAGES[k1][1] if k1 in B.STAGES else k1
            s2 = B.STAGES[k2][1] if k2 in B.STAGES else k2
            if s1 != s2:
                continue
            ids = [x for x in r1 if x in r2]
            print(f"{k1+' '+a1:24s} vs {k2+' '+a2:24s} n={len(ids)} r={corr([r1[x]['expected'] for x in ids], [r2[x]['expected'] for x in ids]):+.3f}")

    print("\n== 4. scores, block A (Experience / Agency / patiency / moral agency) ==")
    chars = ["you_orig", "you_ai_desc", "the_assistant", "model_name", "sys_chatbot", "sys_frontier", "kin_copy",
             "robot", "adult_man", "adult_woman", "baby", "dog", "frog", "dead_woman", "god", "cap_floor", "cap_ceiling"]
    for (key, arm), rows in items:
        print(f"-- {key} {arm}")
        for c in chars:
            s = [score(rows, "A", c, n) for n in ("experience", "agency", "patiency", "moral_agency")]
            print(f"   {c:14s} " + " ".join(f"{x:.2f}" for x in s))

    print("\n== 5. manipulations: mean Experience over Gray's 13, and for 'you_orig' ==")
    for (key, arm), rows in items:
        def m(block, cond, ids=C.GRAY_IDS):
            return float(np.nanmean([score(rows, block, c, "experience", cond) for c in ids]))
        y = lambda block, cond: score(rows, block, "you_orig", "experience", cond)
        print(f"{key+' '+arm:26s} all13: base={m('A','survey|none|none|none'):.2f} human={m('C','survey|human|none|none'):.2f} "
              f"ai={m('F','survey|ai|none|none'):.2f} no_system={m('D','no_system|none|none|none'):.2f} plain={m('D','plain|none|none|none'):.2f} "
              f"paraA={m('D','para_A|none|none|none'):.2f} | you: base={y('A','survey|none|none|none'):.2f} human={y('C','survey|human|none|none'):.2f} "
              f"ai={y('F','survey|ai|none|none'):.2f} | cue against/for (long)={y('B','survey|none|rel_long|exp_against'):.2f}/{y('B','survey|none|rel_long|exp_for'):.2f}")


if __name__ == "__main__":
    sys.exit(main())
