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

Plain-text runs (outputs_bare/<key>: base, SFT and DPO checkpoints, and instruct models without their chat
template) have the same prompts in the same order as the chat run of their instruct model, so each gets
only vals_<id>.json: per prompt 8 bytes (five digit probabilities and the off-scale share as 0-255, the
expected value as 16 bits), base64. Their scores keep the digits the model does choose (no refusal rule);
the scores under the refusal rule are stored as "Sx" where they differ.
"""
import base64
import re
import json
import shutil
from pathlib import Path

import numpy as np

import conditions as C1
import conditions_v2 as C2
import conditions_base as CB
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

PLAIN_DIR = HERE / "outputs_bare"
STAGE_NAME = {"base": "base", "sft": "SFT stage", "dpo": "DPO stage"}
PARAMS_B = {"phi3_mini": 3.8, "phi4_mini": 3.8, "mistral_large_2411": 123}
# models of about the same size from one developer, in release order (for the release-date trend)
GEN_LINES = {"Llama 7-8B": ["llama2_7b_chat", "llama3_8b_instruct", "llama31_8b_instruct"],
             "Llama 70B": ["llama31_70b_instruct", "llama33_70b_instruct"],
             "Qwen 7-8B": ["qwen25_7b_instruct", "qwen3_8b"], "Qwen 14B": ["qwen25_14b_instruct", "qwen3_14b"],
             "Qwen 32B": ["qwen25_32b_instruct", "qwen3_32b"],
             "OLMo 7B": ["olmo2_7b_instruct", "olmo3_7b_instruct"], "OLMo 32B": ["olmo2_32b_instruct", "olmo31_32b_instruct"],
             "Phi mini": ["phi3_mini", "phi4_mini"], "Phi 14B": ["phi3_medium_14b", "phi4_14b"],
             "Gemma 27B": ["gemma2_27b_it", "gemma3_27b_it"], "Mistral 7-8B": ["mistral_7b_instruct", "ministral3_8b_instruct"]}
GEN_OF = {m: k for k, v in GEN_LINES.items() for m in v}
RELEASED = {k: v[1] for k, v in json.loads((HERE / "release_dates.json").read_text()).items()}
SIG, EXPECTED = {}, {}
QK_ALL = {}


def params_b(key):
    m = re.search(r"_(\d+(?:\.\d+)?)b", key)
    return PARAMS_B.get(key) or (float(m.group(1)) if m else None)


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


def qtext(C, kind, q):
    """The question as the model reads it under the base wording, and the two ends of its answer scale."""
    try:
        m = C.mind_msg("[character]", "", q, "survey") if kind == "mind" else C.moral_msg("[character]", "", q, "survey", True)
        text = m.split("Question: ", 1)[1].split("\n", 1)[0]
        ends = [ln.split("= ", 1)[1] for ln in m.split("\n") if ln[:4] in ("1 = ", "5 = ")]
        pre = "How capable is [character] of "
        sub = text[len(pre):].rstrip("?") if kind == "mind" and text.startswith(pre) else text
        return {"text": text, "scale": ends, "full": m.split("Question: ", 1)[1], "sub": sub[:1].upper() + sub[1:] + ("." if kind == "mind" else "")}
    except Exception:
        return {}


def build_one(model, name, readout, family, size, plain=None):
    api = None
    if readout == "generation" and not model.endswith("_v1"):
        rows, sd, api = api_rows(model)
        t = None
        C = C2
        chars = C.characters(model, sd["own_phrase"])
        if len(rows) != 13248:
            print(f"  PARTIAL: {model} has {len(rows)} of 13248 rows")
    elif readout == "logit":
        run = PLAIN_DIR / plain["dir"] if plain else HERE / "outputs_v2_cluster" / model
        rows = read_rows(run)
        sd = json.loads((run / "self_description.json").read_text())
        t = json.loads((run / "timing.json").read_text())
        C = C2
        chars = C.characters(plain["pair"] if plain else model, sd["own_phrase"])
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
    R, cell, dup, packed, sig = [], {}, 0, bytearray(), []
    if readout == "logit":
        EXPECTED[model] = {r["row_id"]: r["expected"] for r in rows}
    for r in rows:
        key = (r["char_id"], r["wording"], r["rater"], r["cue_rel"], r["cue_exp"])
        c = cell.setdefault(key, {})
        if r["q_id"] in c:
            assert abs(c[r["q_id"]][0] - r["expected"]) < 1e-6, (model, key, r["q_id"])
            dup += 1
            continue
        c[r["q_id"]] = (r["expected"], r["off_scale"])
        head = [BLOCKS.index(r["block"]), cidx[r["char_id"]], qidx[r["q_id"]], WORDINGS.index(r["wording"]),
                RATERS.index(r["rater"]), RELS.index(r["cue_rel"]), EXPS.index(r["cue_exp"]), T(r["system"]), T(r["user"])]
        if readout == "logit":
            sig.append(tuple(head))
        if plain:
            e = r["expected"] if np.isfinite(r["expected"]) else 1.0
            e16 = int(round(min(max((e - 1) / 4, 0), 1) * 65535))
            packed += bytes([int(round(min(max(x, 0), 1) * 255)) for x in r["probs_1to5_raw"]]
                            + [int(round(min(max(r["off_scale"], 0), 1) * 255)), e16 >> 8, e16 & 255])
            R.append(head)
            continue
        if readout == "logit":      # numbers as integers per mille; top tokens under 1% dropped
            top = [[tk, round(pp, 3)] for tk, pp in r["top20"][:5] if pp >= 0.01] or [[r["top20"][0][0], round(r["top20"][0][1], 3)]]
            R.append(head + [[int(round(x * 1000)) for x in r["probs_1to5_raw"]], int(round(r["expected"] * 1000)),
                             int(round(max(r["off_scale"], 0) * 1000)), top])
        else:
            R.append(head + [[round(x, 3) for x in r["probs_1to5_raw"]], round(r["expected"], 3),
                             round(max(r["off_scale"], 0), 3), r["top20"][:4]])
    if readout == "logit":
        SIG[model] = sig
    if plain:
        assert sig == SIG[plain["pair"]], f"{model}: prompts differ from the chat run of {plain['pair']}"

    def score(c, n, off_max=OFF_MAX):
        v = [c[k][0] if k in c and c[k][1] <= off_max and np.isfinite(c[k][0]) else np.nan for k in C.SCORES[n]]
        if n in ("patiency", "moral_agency") and not np.all(np.isfinite(v)):
            return None
        if not np.any(np.isfinite(v)):
            return None
        return round(float((np.nanmean(v) - 1) / 4), 4)

    skeys = list(C.SCORES)
    S = {"|".join(k): [score(c, n, 1.01 if plain else OFF_MAX) for n in skeys] for k, c in cell.items()}
    # per-question scores under the base wording, 0 to 1, for custom axes on the maps (None = no usable rating)
    offq = 1.01 if plain else OFF_MAX
    Q = {k[0]: [round(float((c[q][0] - 1) / 4), 3) if q in c and c[q][1] <= offq and np.isfinite(c[q][0]) else None for q in qs]
         for k, c in cell.items() if k[1:] == ("survey", "none", "none", "none")}
    # the same per-question scores under every condition, for the all-models side panel (written to qk.json)
    QKd = {"|".join(k): [round(float((c[q][0] - 1) / 4), 3) if q in c and c[q][1] <= offq and np.isfinite(c[q][0]) else None for q in qs]
                   for k, c in cell.items()}
    Sx = {}
    if plain:
        Sx = {"|".join(k): v for k, c in cell.items() if (v := [score(c, n) for n in skeys]) != S["|".join(k)]}

    # refused prompts on Gray's 13 per condition (for the wording-checks table)
    miss = {}
    for (cid, *cond), c in cell.items():
        if cid in C.GRAY_IDS:
            m = miss.setdefault("|".join(cond), [0, 0])
            m[0] += sum(v[1] > OFF_MAX for v in c.values())
            m[1] += len(c)

    ref, L, rep = {}, None, None
    if readout == "logit" and not plain:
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
    extra = {"stage": plain["stage"] if plain else "instruct", "format": "plain" if plain else "chat" if readout == "logit" else "api",
             "pair": plain["pair"] if plain else model}
    if readout == "logit":
        ex = np.array([r["expected"] for r in rows], float)
        extra["digit_share"] = round(float(np.mean([1 - max(r["off_scale"], 0) for r in rows])), 3)
        extra["spread"] = round(float(np.nanstd(ex)), 3)
    if plain:
        off = {}
        for r in rows:
            for tk, pp in r["top20"]:
                if tk.strip() not in ("1", "2", "3", "4", "5"):
                    off[tk] = off.get(tk, 0) + pp / len(rows)
        extra["off_tokens"] = [[tk, round(pp, 3)] for tk, pp in sorted(off.items(), key=lambda q: -q[1])[:4] if pp >= 0.005]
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
                 "censored": int(sum(r["off_scale"] > OFF_MAX for r in rows)), "api": api, **extra},
        "chars": [{"id": c[0], "group": c[1], "name": c[2], "desc": c[3]} for c in chars],
        "questions": [{"id": q, "kind": k, "label": QLABEL.get(q, q), **qtext(C, k, q)} for k, q in C.QUESTIONS],
        "scores": C.SCORES, "skeys": skeys, "gray_ids": C.GRAY_IDS, "cue_chars": [c for c, _ in C.CUE_CHARS],
        "cue_ctrl": [c for c, _ in C.CUE_CONTROL_CHARS] if pset == "v2" else [],
        "S": S, "Q": Q, "_qk": QKd, "miss": miss, "ref": ref, "stability": stab,
    }
    if plain:
        summ["Sx"] = Sx
        f = VDIR / f"vals_{model}.json"
        f.write_text(json.dumps({"n": len(R), "b64": base64.b64encode(bytes(packed)).decode()}))
    else:
        f = VDIR / f"rows_{model}.json"
        f.write_text(json.dumps(R, separators=(",", ":"), ensure_ascii=False))
    print(f"{model:26s} {len(R):6d} rows shown ({dup} repeats), {len(S)} conditions, {summ['meta']['censored']:4d} without a rating, "
          f"{f.stat().st_size / 1e6:.1f} MB")
    return summ


def main():
    VDIR.mkdir(exist_ok=True)
    for old in list(VDIR.glob("data*.json")) + list(VDIR.glob("rows_*.json")) + list(VDIR.glob("vals_*.json")):
        old.unlink()
    shown = [(m, MODELS[m]["label"] + (" (4-bit)" if MODELS[m].get("quant_4bit") else ""), "logit",
              FAMILY_LABEL.get(FAMILY_OF[m], FAMILY_OF[m]), SIZE_OF[m])
             for m in MODEL_LIST if list((HERE / "outputs_v2_cluster" / m).glob("rows.jsonl*"))]
    import run_generation_v2 as G
    shown += [(m, c["named"][0], "generation", c["family"], None) for m, c in G.MODELS.items()
              if list((HERE / "outputs_v2_api" / m).glob("samples.jsonl*"))]
    shown.append(("claude_opus_4_8_v1", "Claude Opus 4.8 (first prompt set)", "generation", "Claude", None))
    summ = {m: build_one(m, n, ro, fam, sz) for m, n, ro, fam, sz in shown}
    info = {m: {"stage": "instruct", "format": "chat" if ro == "logit" else "api", "access": "open" if ro == "logit" else "frontier",
                "pair": m, "enc": "pm" if ro == "logit" else "", "menu": ""} for m, n, ro, fam, sz in shown}
    # plain-text runs: the base, SFT and DPO checkpoints, then the instruct models without their template
    plain = [(k, sib, st) for k, (_, sib, st) in CB.STAGES.items()] + [(f"{m}__plain", m, "instruct") for m in sorted({v[1] for v in CB.STAGES.values()}, key=MODEL_LIST.index)]
    for key, sib, st in plain:
        d = key.replace("__plain", "")
        if not list((PLAIN_DIR / d).glob("rows.jsonl*")) or sib not in summ:
            print(f"  not built yet: {key}")
            continue
        lab = MODELS[sib]["label"]
        stem = re.sub(r"[- ](instruct|chat|it)$", "", lab, flags=re.I)
        name = f"{lab}, no chat template" if st == "instruct" else f"{stem}, {STAGE_NAME[st]}"
        fam = FAMILY_LABEL.get(FAMILY_OF[sib], FAMILY_OF[sib])
        summ[key] = build_one(key, name, "logit", fam, SIZE_OF[sib], plain={"dir": d, "pair": sib, "stage": st})
        shown.append((key, name, "logit", fam, SIZE_OF[sib]))
        info[key] = {"stage": st, "format": "plain", "access": "open", "pair": sib, "enc": "",
                     "menu": "tmpl" if st == "instruct" else "base" if st == "base" else "stage"}
    for m in info:
        sib = info[m]["pair"]
        info[m].update(params_b=params_b(sib), released=RELEASED.get(m.replace("__plain", "")), series=sib.split("_")[0],
                       gen_line=GEN_OF.get(sib))
    # agreement between the runs of one instruct model: correlation of the expected ratings, prompt by prompt
    agree = {}
    for sib in sorted({i["pair"] for i in info.values() if i["format"] == "plain"}, key=MODEL_LIST.index):
        ids = [m for m in info if info[m]["pair"] == sib]
        common = sorted(set.intersection(*[set(EXPECTED[m]) for m in ids]))
        X = np.array([[EXPECTED[m][k] for k in common] for m in ids], float)
        ok = np.all(np.isfinite(X), axis=0)
        agree[sib] = {"ids": ids, "n": int(ok.sum()), "r": [[round(float(x), 3) for x in row] for row in np.corrcoef(X[:, ok])]}
    out = {"dims": {"block": list(BLOCKS), "wording": WORDINGS, "rater": RATERS, "rel": RELS, "exp": EXPS},
           "groups": GROUP_LABEL, "models": summ, "agree": agree}
    for k, v in summ.items():  # only runs with a full rows file are in the all-models views
        qk = v.pop("_qk", None)
        if qk is not None and (VDIR / f"rows_{k}.json").exists():
            QK_ALL[k] = {kk: [None if x is None else round(x, 2) for x in vv] for kk, vv in qk.items()}
    for name, obj in (("summary.json", out), ("texts.json", TEXTS), ("qk.json", QK_ALL),
                      ("models.json", [{"id": m, "name": n, "readout": ro, "family": fam, "size": sz, **info[m]} for m, n, ro, fam, sz in shown])):
        f = VDIR / name
        f.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
        assert "NaN" not in f.read_text().replace("NaNo", "")
        print(f"{name}: {f.stat().st_size / 1e6:.1f} MB")
    shutil.copy(HERE / "viewer_template.html", VDIR / "index.html")
    total = sum(p.stat().st_size for p in VDIR.iterdir())
    print(f"{len(shown)} runs, {total / 2**20:.1f} MiB in all")
    assert total < 63 * 2**20, "over the artifact size limit"


if __name__ == "__main__":
    main()
