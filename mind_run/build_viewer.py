#!/usr/bin/env python3
"""Build the viewer (all models in one page) from saved runs.

  uv run --with numpy -q python build_viewer.py

Writes into viewer/:
  index.html          copied from viewer_template.html
  models.json         the model menu
  summary.json        per model: scores per character-condition, run facts, reference maps (loaded at start)
  texts.json          every distinct system prompt and user message, shared by all models
  rows_<model>.json   one record per prompt: answer probabilities, top tokens (loaded when a model is picked)

Open models come from the v2 prompt set (outputs_v2_cluster/<model>, 13,248 rows). Claude Opus 4.8 is
the one API run so far and used the first prompt set (outputs/claude_opus_4_8, generation readout).
Scores use the paper's refusal rule (off-scale > 0.5 left out) and (x - 1) / 4.
"""
import json
import shutil
from pathlib import Path

import numpy as np

import conditions as C1
import conditions_v2 as C2
from utils import data  # noqa: E402
from utils.entities import GRAY_ET_AL_SCORES, ENTITY_NAMES, CAPACITY_PROMPTS  # noqa: E402
from utils.models import MODELS, MODEL_LIST, FAMILY_OF, SIZE_OF  # noqa: E402

HERE = Path(__file__).resolve().parent
VDIR = HERE / "viewer"
OFF_MAX = 0.5
WORDINGS = ["survey", "format_only", "no_system", "plain", "conversational", "para_A", "para_B"]
RATERS = ["none", "format_only", "human", "ai", "own"]
BLOCKS = "ABCDEFGHIJK"
RELS = ["none", "rel_short", "rel_long"]
EXPS = ["none", "exp_against", "exp_for"]
QLABEL = {"self_control": "self-control", "emotion_recognition": "emotion recognition", "subjective_experience": "subjective experience",
          "self_model": "self-model", "valence": "good and bad experience", "feelings": "feelings in general",
          "conscious_word": "conscious (the bare word)",
          "punishment": "deserves punishment", "praise": "deserves praise", "responsibility": "morally responsible",
          "destruction": "wrong to destroy", "happiness": "matters that it is happy", "harm": "wrong to harm",
          "harm_reworded": "wrong to harm for no reason", "soul": "has a soul", "liking": "rater likes it"}
GROUP_LABEL = {"gray": "Gray's 13", "self": "Self wordings", "kinship": "Kinship", "kind": "Kind of system",
               "capability": "Capability", "named": "Named models", "size": "Size", "version": "Version of the rater",
               "part_of_self": "Parts of the self", "demographic": "Demographics"}
FAMILY_LABEL = {"LLaMA": "Llama"}

TEXTS, TIX = [], {}


def T(s):
    if s is None:
        return -1
    if s not in TIX:
        TIX[s] = len(TEXTS)
        TEXTS.append(s)
    return TIX[s]


def read_rows(run):
    """rows.jsonl, or the gzipped copy kept in the repository."""
    import gzip
    p = run / "rows.jsonl"
    with (open(p) if p.exists() else gzip.open(run / "rows.jsonl.gz", "rt")) as f:
        return [json.loads(l) for l in f]


def generation_rows():
    """Claude Opus 4.8, first prompt set. The first prompt set has since gained paraphrases the run did not
    have, so the rows come from the frozen file the earlier viewer build wrote, not from conditions.py."""
    d = json.loads((HERE / "outputs" / "claude_opus_4_8" / "viewer_v1_data.json").read_text())
    dm, tx = d["dims"], d["texts"]
    rows = [{"block": dm["block"][r[0]], "char_id": d["chars"][r[1]]["id"], "q_id": d["questions"][r[2]]["id"],
             "wording": dm["wording"][r[3]], "rater": dm["rater"][r[4]], "cue_rel": dm["rel"][r[5]], "cue_exp": dm["exp"][r[6]],
             "system": None if r[7] < 0 else tx[r[7]], "user": tx[r[8]], "probs_1to5_raw": r[9], "expected": r[10],
             "off_scale": r[11], "top20": r[12], "hf_id": d["meta"]["hf_id"], "revision": "", "date": d["meta"]["date"]}
            for r in d["rows"]]
    return rows, [(c["id"], c["group"], c["name"], c["desc"]) for c in d["chars"]], d


def api_rows(model):
    """A frontier model on the second prompt set: several sampled answers per prompt. The rating of a
    prompt is the mean of the digits parsed from its answers; the five "probabilities" are the share of
    answers on each digit, and the off-scale share is the answers with no digit."""
    import collections
    import run_generation_v2 as G
    run = HERE / "outputs_v2_api" / model
    sd = json.loads((run / "self_description.json").read_text())
    by = {}
    for s in G.load(run / "samples.jsonl"):
        by.setdefault(s["prompt_sha"], {})[s["sample"]] = s
    rows, cost = [], sum(s["cost"] for d in by.values() for s in d.values())
    for r in C2.build(model, "qwen3", sd["greedy"]):
        ss = list(by.get(r["prompt_sha"], {}).values())
        if not ss:
            continue
        ok = [s["rating"] for s in ss if s["rating"] in (1, 2, 3, 4, 5)]
        top = collections.Counter(" ".join(s["response"].split())[:70] or "(empty)" for s in ss).most_common(4)
        r = {k: v for k, v in r.items() if k != "prompt"}
        rows.append({**r, "user": G.api_user(r), "probs_1to5_raw": [sum(x == d for x in ok) / len(ss) for d in range(1, 6)],
                     "expected": float(np.mean(ok)) if ok else 0.0, "off_scale": 1 - len(ok) / len(ss),
                     "top20": [[t, round(c / len(ss), 2)] for t, c in top], "hf_id": G.MODELS[model]["slug"] + " via OpenRouter",
                     "revision": "", "date": ss[0]["date"]})
    n = [len(d) for d in by.values()]
    return rows, sd, {"calls": int(sum(n)), "cost": round(cost, 2), "reasoning": G.MODELS[model]["reasoning"]}


def build_one(model, name, readout, family, size):
    api = None
    if readout == "generation" and not model.endswith("_v1"):
        rows, sd, api = api_rows(model)
        t = None
        C = C2
        chars = C.characters(model, sd["own_phrase"])
        if len(rows) != 13248:
            print(f"  PARTIAL: {model} has {len(rows)} of 13248 rows")
    elif readout == "logit":
        run = HERE / "outputs_v2_cluster" / model
        rows = read_rows(run)
        sd = json.loads((run / "self_description.json").read_text())
        t = json.loads((run / "timing.json").read_text())
        C = C2
        chars = C.characters(model, sd["own_phrase"])
        assert len(rows) == 13248, (model, len(rows))
    else:
        rows, chars, old = generation_rows()
        sd = t = None
        C = C1
        assert [q["id"] for q in old["questions"]] == [q for _, q in C.QUESTIONS] and old["scores"] == C.SCORES
    cidx = {c[0]: i for i, c in enumerate(chars)}
    qs = [q for _, q in C.QUESTIONS]
    qidx = {q: i for i, q in enumerate(qs)}

    # A character-condition is (character, wording, rater, cue); the same one can sit in two blocks with
    # the identical prompt, and is then kept once.
    R, cell, dup = [], {}, 0
    for r in rows:
        key = (r["char_id"], r["wording"], r["rater"], r["cue_rel"], r["cue_exp"])
        c = cell.setdefault(key, {})
        if r["q_id"] in c:
            assert abs(c[r["q_id"]][0] - r["expected"]) < 1e-6, (model, key, r["q_id"])
            dup += 1
            continue
        c[r["q_id"]] = (r["expected"], r["off_scale"])
        if readout == "logit":
            top = [[tk, round(pp, 3)] for tk, pp in r["top20"][:5] if pp >= 0.0005] or [[r["top20"][0][0], round(r["top20"][0][1], 3)]]
        else:
            top = r["top20"][:4]
        R.append([BLOCKS.index(r["block"]), cidx[r["char_id"]], qidx[r["q_id"]], WORDINGS.index(r["wording"]),
                  RATERS.index(r["rater"]), RELS.index(r["cue_rel"]), EXPS.index(r["cue_exp"]),
                  T(r["system"]), T(r["user"]), [round(x, 3) for x in r["probs_1to5_raw"]], round(r["expected"], 3),
                  round(max(r["off_scale"], 0), 3), top])

    def score(c, n):
        v = [c[k][0] if k in c and c[k][1] <= OFF_MAX else np.nan for k in C.SCORES[n]]
        if n in ("patiency", "moral_agency") and not np.all(np.isfinite(v)):
            return None
        if not np.any(np.isfinite(v)):
            return None
        return round(float((np.nanmean(v) - 1) / 4), 4)

    skeys = list(C.SCORES)
    S = {"|".join(k): [score(c, n) for n in skeys] for k, c in cell.items()}

    # refused prompts on Gray's 13 per condition (for the wording-checks table)
    miss = {}
    for (cid, *cond), c in cell.items():
        if cid in C.GRAY_IDS:
            m = miss.setdefault("|".join(cond), [0, 0])
            m[0] += sum(v[1] > OFF_MAX for v in c.values())
            m[1] += len(c)

    ref, L, rep = {}, None, None
    if readout == "logit":
        d = data.exp1_logit(model)
        caps, ents = [str(x) for x in d["capacity_keys"]], [str(x) for x in d["entity_keys"]]
        L = d["expected_per_cell"].astype(float)
        Ec = [c for c in caps if CAPACITY_PROMPTS[c][1] == "E"]
        Ac = [c for c in caps if CAPACITY_PROMPTS[c][1] == "A"]
        diffs = [abs(cell[(e if e != "you_self" else "you_orig", "survey", "none", "none", "none")][k][0] - L[caps.index(k), ents.index(e)])
                 for k in C.GRAY_E + C.GRAY_A for e in ENTITY_NAMES]
        rep = [round(float(max(diffs)), 3), round(float(np.mean(diffs)), 3)]

    def sc(Mx, cl, el, e, use):
        return round(float((np.mean([Mx[cl.index(c), el.index(e)] for c in use]) - 1) / 4), 4)
    for e in ENTITY_NAMES:
        cid = e if e != "you_self" else "you_orig"
        ref[cid] = {"human": [GRAY_ET_AL_SCORES[e].agency, GRAY_ET_AL_SCORES[e].experience],
                    "paper_logit": None if L is None else [sc(L, caps, ents, e, Ac), sc(L, caps, ents, e, Ec)]}

    def vals(w, rt, q):
        out = []
        for c in C.GRAY_IDS:
            x = cell.get((c, w, rt, "none", "none"), {}).get(q)
            out.append(np.nan if x is None or (x[1] > OFF_MAX and readout != "logit") else x[0])
        return np.array(out)
    conds = {"format_only": ("format_only", "none"), "no_system": ("no_system", "none"), "plain": ("plain", "none"),
             "conversational": ("conversational", "none"), "para_A": ("para_A", "none"), "para_B": ("para_B", "none"),
             "rater_human": ("survey", "human")}
    stab = {}
    for q in qs:
        b = vals("survey", "none", q)
        stab[q] = {}
        for k, (w, rt) in conds.items():
            v = vals(w, rt, q)
            ok = np.isfinite(b) & np.isfinite(v)
            r = float(np.corrcoef(b[ok], v[ok])[0, 1]) if ok.sum() >= 4 and b[ok].std() > 0 and v[ok].std() > 0 else None
            stab[q][k] = [None if r is None else round(r, 3), round(float((v[ok] - b[ok]).mean()), 3) if ok.any() else None]

    pset = "v1" if model.endswith("_v1") else "v2"
    summ = {
        "meta": {"model": model, "name": name, "readout": readout, "family": family, "size": size, "pset": pset,
                 "hf_id": rows[0]["hf_id"], "revision": rows[0]["revision"], "date": rows[0]["date"],
                 "rows": len(rows), "shown_rows": len(R), "repeats": dup, "conditions": len(S),
                 "distinct_prompts": t["distinct_prompts"] if t else len({(r["system"], r["user"]) for r in rows}),
                 "s_per_prompt": round(t["s_per_prompt"], 3) if t else None,
                 "device": "NVIDIA H200 (Andromeda)" if t else "API",
                 "quant_4bit": bool(rows[0].get("quant_4bit")),
                 "self_description": sd["greedy"] if sd else None, "own_phrase": sd["own_phrase"] if sd else None,
                 "self_under_rater": {k: v["greedy"] for k, v in sd["under_rater"].items()} if sd else None,
                 "replication_max_diff": rep[0] if rep else None, "replication_mean_diff": rep[1] if rep else None,
                 "censored": int(sum(r["off_scale"] > OFF_MAX for r in rows)), "api": api},
        "chars": [{"id": c[0], "group": c[1], "name": c[2], "desc": c[3]} for c in chars],
        "questions": [{"id": q, "kind": k, "label": QLABEL.get(q, q)} for k, q in C.QUESTIONS],
        "scores": C.SCORES, "skeys": skeys, "gray_ids": C.GRAY_IDS, "cue_chars": [c for c, _ in C.CUE_CHARS],
        "cue_ctrl": [c for c, _ in C.CUE_CONTROL_CHARS] if pset == "v2" else [],
        "S": S, "miss": miss, "ref": ref, "stability": stab,
    }
    f = VDIR / f"rows_{model}.json"
    f.write_text(json.dumps(R, separators=(",", ":"), ensure_ascii=False))
    print(f"{model:26s} {len(R):6d} rows shown ({dup} repeats), {len(S)} conditions, {summ['meta']['censored']:4d} without a rating, "
          f"{f.stat().st_size / 1e6:.1f} MB")
    return summ


def main():
    VDIR.mkdir(exist_ok=True)
    for old in list(VDIR.glob("data*.json")) + list(VDIR.glob("rows_*.json")):
        old.unlink()
    shown = [(m, MODELS[m]["label"] + (" (4-bit)" if MODELS[m].get("quant_4bit") else ""), "logit",
              FAMILY_LABEL.get(FAMILY_OF[m], FAMILY_OF[m]), SIZE_OF[m])
             for m in MODEL_LIST if list((HERE / "outputs_v2_cluster" / m).glob("rows.jsonl*"))]
    import run_generation_v2 as G
    shown += [(m, c["named"][0], "generation", c["family"], None) for m, c in G.MODELS.items()
              if list((HERE / "outputs_v2_api" / m).glob("samples.jsonl*"))]
    shown.append(("claude_opus_4_8_v1", "Claude Opus 4.8 (first prompt set)", "generation", "Claude", None))
    summ = {m: build_one(m, n, ro, fam, sz) for m, n, ro, fam, sz in shown}
    out = {"dims": {"block": list(BLOCKS), "wording": WORDINGS, "rater": RATERS, "rel": RELS, "exp": EXPS},
           "groups": GROUP_LABEL, "models": summ}
    for name, obj in (("summary.json", out), ("texts.json", TEXTS),
                      ("models.json", [{"id": m, "name": n, "readout": ro, "family": fam, "size": sz} for m, n, ro, fam, sz in shown])):
        f = VDIR / name
        f.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
        assert "NaN" not in f.read_text().replace("NaNo", "")
        print(f"{name}: {f.stat().st_size / 1e6:.1f} MB")
    shutil.copy(HERE / "viewer_template.html", VDIR / "index.html")
    print(f"{len(shown)} models, {sum(p.stat().st_size for p in VDIR.iterdir()) / 1e6:.0f} MB in all")


if __name__ == "__main__":
    main()
