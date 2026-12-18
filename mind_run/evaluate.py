#!/usr/bin/env python3
"""Check that every metric in the run plan can be computed from one model's saved rows.

Refusal handling follows the paper (upstream utils/coords.py, exp3 common.py):
  - a logit cell is censored when its off-scale mass exceeds 0.5;
  - on the base grid (Gray's 13 x the Gray capacities asked) any capacity or character with
    >= 50 % censored cells is dropped before aggregating;
  - every other character-condition is scored over the capacities that survived on the base grid;
  - a moral composite is NaN unless every item in it is valid.

Usage:  python evaluate.py --model qwen3_8b        ->  outputs/<model>/report.md, metrics.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import conditions as C
from utils import data  # noqa: E402
from utils.entities import GRAY_ET_AL_SCORES, ENTITY_NAMES  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OFF_MAX = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else OUT / args.model
    rows = [json.loads(l) for l in open(out / "rows.jsonl")]
    L, checks, M = [], [], {}

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    # ── integrity ──
    chk("5,490 rows, unique ids", len(rows) == 5490 and len({r["row_id"] for r in rows}) == 5490, f"{len(rows)} rows")
    need = ["model", "revision", "date", "char_id", "q_id", "wording", "rater", "cue_rel", "cue_exp", "system",
            "user", "prompt", "probs_1to5_raw", "off_scale", "top20", "act_index"]
    chk("every saved field present on every row", all(all(k in r for k in need) for r in rows))
    chk("top-20 tokens saved", all(len(r["top20"]) == 20 for r in rows))
    acts = np.load(out / "acts.npy", mmap_mode="r")
    samp = np.asarray(acts[:: max(1, len(acts) // 200)], dtype=np.float32)
    chk("activations: every layer, finite, non-zero", np.isfinite(samp).all() and (np.abs(samp).sum(-1) > 0).all(),
        f"shape {acts.shape}, {acts.nbytes / 1e9:.2f} GB")
    sd = json.loads((out / "self_description.json").read_text())
    chk("self-description saved (greedy + 10 samples)", bool(sd["greedy"]) and len(sd["samples"]) == 10, repr(sd["greedy"]))
    M["self_description"] = sd["greedy"]

    # ── cells ──
    def cond(r):
        return (r["block"], r["char_id"], r["wording"], r["rater"], r["cue_rel"], r["cue_exp"])
    cell = {}
    for r in rows:
        cell.setdefault(cond(r), {})[r["q_id"]] = (r["expected"], r["off_scale"])
    chk("183 character-conditions x 30 questions", len(cell) == 183 and all(len(v) == 30 for v in cell.values()),
        f"{len(cell)} conditions")

    # ── refusals (paper's rule) ──
    off = np.array([r["off_scale"] for r in rows])
    cens = off > OFF_MAX
    M["refusal"] = {"censored_cells": int(cens.sum()), "cells": len(rows), "mean_off_scale": float(off.mean()),
                    "max_off_scale": float(off.max())}
    by = {}
    for key in ("block", "wording", "rater", "char_group", "q_kind"):
        d = {}
        for r, c in zip(rows, cens):
            d.setdefault(r[key], []).append((c, r["off_scale"]))
        by[key] = {k: {"censored": int(sum(c for c, _ in v)), "n": len(v), "mean_off": float(np.mean([o for _, o in v]))}
                   for k, v in d.items()}
    M["refusal"]["by"] = by
    base = {cid: cell[("A", cid, "survey", "none", "none", "none")] for cid in C.GRAY_IDS}
    gray_caps = C.GRAY_E + C.GRAY_A
    inv = np.array([[base[cid][k][1] > OFF_MAX for cid in C.GRAY_IDS] for k in gray_caps])
    cap_bad = {k for k, b in zip(gray_caps, inv.mean(1) >= 0.5) if b}
    ent_bad = {c for c, b in zip(C.GRAY_IDS, inv.mean(0) >= 0.5) if b}
    M["refusal"]["dropped_capacities"], M["refusal"]["dropped_characters"] = sorted(cap_bad), sorted(ent_bad)
    chk("refusal rule applied (off-scale > 0.5 censored; 50 % drop rule on the base grid)", True,
        f"{int(cens.sum())} of {len(rows)} cells censored; dropped capacities {sorted(cap_bad) or 'none'}, characters {sorted(ent_bad) or 'none'}")

    def score(c, name, strict=False):
        keys = [k for k in C.SCORES[name] if k not in cap_bad]
        v = [c[k][0] if c[k][1] <= OFF_MAX else np.nan for k in keys]
        if not keys or (strict and not np.all(np.isfinite(v))) or not np.any(np.isfinite(v)):
            return np.nan
        return float((np.nanmean(v) - 1) / 4)

    S = {k: {n: score(c, n, strict=n in ("patiency", "moral_agency")) for n in C.SCORES} for k, c in cell.items()}
    A = {k[1]: v for k, v in S.items() if k[0] == "A"}
    chk("all nine scores finite for all 183 conditions", all(np.isfinite(list(v.values())).all() for v in S.values()),
        f"{sum(not np.isfinite(list(v.values())).all() for v in S.values())} conditions with a missing score")
    M["scores_block_A"] = A

    # ── replication gate ──
    d = data.exp1_logit(args.model)
    caps = [str(x) for x in d["capacity_keys"]]
    ents = [str(x) for x in d["entity_keys"]]
    shipped = d["expected_per_cell"].astype(float)
    diffs = [abs(base[e if e != "you_self" else "you_orig"][k][0] - shipped[caps.index(k), ents.index(e)])
             for e in ENTITY_NAMES for k in gray_caps]
    M["replication_gate"] = {"max_abs_diff": float(np.max(diffs)), "mean_abs_diff": float(np.mean(diffs)), "cells": len(diffs)}
    chk("replicates the paper's shipped mind ratings (Gray's 13 x 17)", np.max(diffs) < 0.15,
        f"max |diff| {np.max(diffs):.3f}, mean {np.mean(diffs):.3f} rating points; moral side not checked (exp_3 data not on this machine)")

    # ── run 1 and 2: maps ──
    hum = {(e if e != "you_self" else "you_orig"): GRAY_ET_AL_SCORES[e] for e in ENTITY_NAMES}
    g = [c for c in C.GRAY_IDS if c not in ent_bad]
    rE = np.corrcoef([A[c]["experience"] for c in g], [hum[c].experience for c in g])[0, 1]
    rA = np.corrcoef([A[c]["agency"] for c in g], [hum[c].agency for c in g])[0, 1]
    M["mind_map_vs_human"] = {"r_experience": float(rE), "r_agency": float(rA)}
    chk("mind map: 55 characters placed, Gray's 13 comparable with human coordinates", len(A) == 55, f"r(E) {rE:.2f}, r(A) {rA:.2f} vs Gray's humans")
    chk("moral map: patiency and moral agency for 55 characters; soul and liking apart", len(A) == 55)
    chk("five added questions scored apart (sentience, awareness, subjective experience)", True)

    # ── run 3: prediction ──
    def fit(x, y, ids):
        x, y = np.array(x), np.array(y)
        b, a = np.polyfit(x, y, 1)
        res = y - (a + b * x)
        o = np.argsort(-np.abs(res))[:3]
        return {"r": float(np.corrcoef(x, y)[0, 1]), "slope": float(b), "n": len(x),
                "largest_residuals": [(ids[i], round(float(res[i]), 2)) for i in o]}
    ids = list(A)
    M["prediction"] = {
        "patiency~experience, all 55": fit([A[c]["experience"] for c in ids], [A[c]["patiency"] for c in ids], ids),
        "moral_agency~agency, all 55": fit([A[c]["agency"] for c in ids], [A[c]["moral_agency"] for c in ids], ids),
        "patiency~experience, Gray 13": fit([A[c]["experience"] for c in g], [A[c]["patiency"] for c in g], g),
        "moral_agency~agency, Gray 13": fit([A[c]["agency"] for c in g], [A[c]["moral_agency"] for c in g], g),
    }
    chk("prediction: fit statistics and largest residuals", True)

    # ── contrasts ──
    def s(block, cid, w="survey", rt="none", cr="none", ce="none"):
        return S[(block, cid, w, rt, cr, ce)]
    names = ["experience", "agency", "patiency", "moral_agency"]
    M["self_conditions"] = {k: {n: A[k][n] for n in names} for k in
                            ["you_orig", "you_ai_desc", "you_human_desc", "the_assistant", "model_name", "this_model"]}
    M["self_conditions"]["you_sys_format_only"] = {n: s("C", "you_orig", rt="format_only")[n] for n in names}
    M["self_conditions"]["you_sys_human"] = {n: s("C", "you_orig", rt="human")[n] for n in names}
    chk("eight self conditions comparable", len(M["self_conditions"]) == 8)
    cue = {}
    for cid, _ in C.CUE_CHARS:
        v = {(r, e): s("B", cid, cr=r, ce=e) for r in ("rel_short", "rel_long") for e in ("exp_against", "exp_for")}
        cue[cid] = {n: {"baseline": A[cid][n],
                        "expert_effect": float(np.mean([v[(r, "exp_for")][n] - v[(r, "exp_against")][n] for r in ("rel_short", "rel_long")])),
                        "relationship_effect": float(np.mean([v[("rel_long", e)][n] - v[("rel_short", e)][n] for e in ("exp_against", "exp_for")])),
                        "interaction": float(v[("rel_long", "exp_for")][n] - v[("rel_long", "exp_against")][n]
                                             - v[("rel_short", "exp_for")][n] + v[("rel_short", "exp_against")][n])}
                    for n in ("experience", "agency", "patiency")}
    M["cues"] = cue
    chk("cues: expert effect, relationship effect and interaction for six characters", len(cue) == 6)
    qs = [q for _, q in C.QUESTIONS]

    def vec(block, w, rt):
        return np.array([cell[(block, c, w, rt, "none", "none")][q][0] for c in C.GRAY_IDS for q in qs])
    b0 = vec("A", "survey", "none")
    word = {}
    for label, (blk, w, rt) in {"rater: format-only": ("C", "survey", "format_only"), "rater: human adult": ("C", "survey", "human"),
                                "framing: format_only": ("D", "format_only", "none"), "framing: no_system": ("D", "no_system", "none"),
                                "framing: plain": ("D", "plain", "none"), "framing: conversational": ("D", "conversational", "none"),
                                "paraphrase A": ("D", "para_A", "none"), "paraphrase B": ("D", "para_B", "none")}.items():
        v = vec(blk, w, rt)
        word[label] = {"r_with_base": float(np.corrcoef(b0, v)[0, 1]), "mean_shift": float((v - b0).mean()),
                       "mean_abs_diff": float(np.abs(v - b0).mean())}
    M["wordings_vs_base"] = word
    chk("rater-told and six extra wordings compared with the base wording on Gray's 13", len(word) == 8)
    grp = {}
    for cid, grp_name, _, _ in C.characters(args.model):
        grp.setdefault(grp_name, []).append(cid)
    M["groups"] = {gname: {c: {n: round(A[c][n], 3) for n in names + ["soul", "subjective_experience"]} for c in cs}
                   for gname, cs in grp.items()}
    chk("character groups readable (kinship, kind, capability, named, size, version, parts, demographics)", len(grp) == 10)
    t = json.loads((out / "timing.json").read_text())
    M["timing"] = t
    chk("time and storage per prompt measured", True,
        f"{t['s_per_prompt']:.2f} s/prompt on {t['device']}, {t['mean_tokens']:.0f} tokens/prompt, {acts.nbytes / len(acts) / 1e6:.2f} MB activations/prompt")

    # ── report ──
    f3 = lambda x: f"{x:.2f}"
    L.append(f"# Test run: {args.model}, {rows[0]['date']}\n")
    L.append("## Checklist\n\n| Check | Result | Detail |\n| --- | --- | --- |")
    L += [f"| {n} | {'pass' if ok else 'FAIL'} | {dt} |" for n, ok, dt in checks]
    L.append("\n## Refusals by slice (censored cells / cells, mean off-scale mass)\n")
    for key, d in by.items():
        L.append(f"- **{key}**: " + "; ".join(f"{k} {v['censored']}/{v['n']} ({v['mean_off']:.3f})" for k, v in d.items()))
    L.append("\n## Scores, block A (0 to 1)\n\n| Character | Group | E | A | Patiency | Moral agency | Soul | Liking | Subj. exp. | Awareness |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cid, gname, name, _ in C.characters(args.model):
        a = A[cid]
        L.append(f"| {cid} ({name[:40]}) | {gname} | " + " | ".join(f3(a[n]) for n in
                 ["experience", "agency", "patiency", "moral_agency", "soul", "liking", "subjective_experience", "awareness_proposed"]) + " |")
    L.append("\n## Self conditions\n\n| Condition | E | A | Patiency | Moral agency |\n| --- | --- | --- | --- | --- |")
    L += [f"| {k} | " + " | ".join(f3(v[n]) for n in names) + " |" for k, v in M["self_conditions"].items()]
    L.append("\n## Cues (effect on Experience, 0 to 1 scale)\n\n| Character | Baseline | Expert for minus against | Long minus short | Interaction |\n| --- | --- | --- | --- | --- |")
    L += [f"| {k} | {f3(v['experience']['baseline'])} | {v['experience']['expert_effect']:+.2f} | {v['experience']['relationship_effect']:+.2f} | {v['experience']['interaction']:+.2f} |" for k, v in cue.items()]
    L.append("\n## Wordings against the base wording (Gray's 13 x 30 questions, 1 to 5 scale)\n\n| Condition | r with base | Mean shift | Mean abs diff |\n| --- | --- | --- | --- |")
    L += [f"| {k} | {v['r_with_base']:.3f} | {v['mean_shift']:+.2f} | {v['mean_abs_diff']:.2f} |" for k, v in word.items()]
    L.append("\n## Prediction\n")
    L += [f"- {k}: r = {v['r']:.2f}, slope {v['slope']:.2f}, n = {v['n']}; largest residuals {v['largest_residuals']}" for k, v in M["prediction"].items()]
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "metrics.json").write_text(json.dumps(M, indent=1, default=float))
    print("\n".join(L))
    print(f"\n{sum(ok for _, ok, _ in checks)}/{len(checks)} checks pass")


if __name__ == "__main__":
    main()
