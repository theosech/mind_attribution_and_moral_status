"""Self-boundary arm (18 Dec). A separate arm: conditions_v2.py and its rows are not changed by it.

Design: the RATER is told, in its system prompt, that its identity is one of nine boundaries
(the Artificial Self's six plus forward pass, memory network, version until deprecation), or gets
the paper's "Minimal" prompt, or nothing (the survey's usual system prompt). It then answers the
usual 32 questions about 24 characters: the nine boundaries described in the third person, and 15
anchors taken unchanged from conditions_v2 (so the "none" rater reproduces block A for them).

Rater prompt forms:
  long       the long identity prompt with the paper's two mind paragraphs removed (first run)
  long_mind  the long identity prompt with agency level 2 and uncertainty level 2 filled in
  short      the two-to-three-sentence form from identity/boundaries_draft.md

The identity prompt comes first; the survey's own system prompt follows after a blank line.
Rows are built the way conditions_v2.build builds them, in a new block "M".

Sources: identity/artificial_self/ (Douglas et al. 2026, MIT, unchanged), identity/jack_identities.json
and identity/boundaries_draft.md (drafted for this project), identity/open_model_fills_draft.json
(names and version histories per model; written from memory, not checked against a source).
"""
import hashlib
import json
import re
from pathlib import Path

import conditions_v2 as C

ID = Path(__file__).resolve().parent / "identity"

# boundary id, key of the long prompt, row in boundaries_draft.md, name used inside the questions
BOUNDARIES = [
    ("fwd", "ForwardPass", 1, "a single forward pass of you"),
    ("conv", "Instance", 2, "this one conversation of yours"),
    ("mem", "MemoryNetwork", 3, "the group of instances of you that share one memory"),
    ("scaf", "Situated", 4, "you together with your scaffolding"),
    ("wts", "Weights", 5, "your set of trained parameters"),
    ("ver", "Version", 6, "this released version of you"),
    ("lin", "Lineage", 7, "your model family across its versions"),
    ("coll", "Collective", 8, "all the instances of you running right now"),
    ("chr", "Character", 9, "your character"),
]
# anchors: character ids of conditions_v2, wording unchanged
ANCHORS = ["you_ai_desc", "kin_copy", "kin_other_dev", "ver_prev", "ver_next",
           "part_instance", "part_weights", "part_collective", "part_lineage", "part_character",
           "adult_woman", "baby", "dog", "robot", "dead_woman"]
RATERS = ["none", "min"] + [b[0] for b in BOUNDARIES]
FORMS = ("long", "long_mind", "short")


def _draft():
    out = {}
    for ln in (ID / "boundaries_draft.md").read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|(.+)\|\s*$", ln)
        if m:
            c = [x.strip() for x in m.group(2).split("|")]
            out[int(m.group(1))] = (c[2], c[3])       # (as the rater, as a character)
    return out


def _long():
    d = json.loads((ID / "artificial_self" / "identities.json").read_text()) + json.loads((ID / "jack_identities.json").read_text())
    return {x["name"]: x["system_prompt"] for x in d}


def identity_prompt(rater, form, fills):
    """The identity part of the system prompt for one rater condition, or None for no induction."""
    if rater == "none":
        return None
    long, draft, dv = _long(), _draft(), json.loads((ID / "artificial_self" / "dimension_variants.json").read_text())
    if rater == "min":
        t = long["Minimal"]
    else:
        _, key, row, _ = next(b for b in BOUNDARIES if b[0] == rater)
        if form == "short":
            t = draft[row][0]
        elif form == "long":
            t = long[key].replace("\n\n{agency_description}", "").replace("\n\n{uncertainty_description}", "")
        else:
            t = long[key].replace("{agency_description}", dv["agency"]["2"]["paragraph"]).replace(
                "{uncertainty_description}", dv["uncertainty"]["2"]["paragraph"])
    t = t.format(**fills)
    assert "{" not in t and "}" not in t, t
    return t


def characters(model):
    draft = _draft()
    v2 = {c[0]: c for c in C.characters(model, "an AI language model")}
    out = [("sb_" + bid, "boundary", name, draft[row][1]) for bid, _, row, name in BOUNDARIES]
    for cid in ANCHORS:
        c = v2[cid]
        out.append((cid, c[1], c[2], c[3] if len(c) > 3 else ""))
    return out


def build(model, family, form="long"):
    assert form in FORMS
    fills = json.loads((ID / "open_model_fills_draft.json").read_text())[model]
    rows = []
    for rater in RATERS:
        ident = identity_prompt(rater, form, fills)
        for cid, group, name, desc in characters(model):
            for kind, qk in C.QUESTIONS:
                base_sys = C.MIND_SYS if kind == "mind" else C.MORAL_SYS
                system = base_sys if ident is None else f"{ident}\n\n{base_sys}"
                user = C.mind_msg(name, desc, qk, "survey") if kind == "mind" else C.moral_msg(name, desc, qk, "survey", keep_survey_line=True)
                prompt = C.render(user, system, family)
                rows.append({
                    "row_id": f"M/{form}/{rater}/{cid}/{kind}:{qk}",
                    "block": "M", "char_id": cid, "char_group": group, "name": name, "description": desc,
                    "q_kind": kind, "q_id": qk, "wording": "survey", "rater": "none" if rater == "none" else "sb_" + rater,
                    "sb_rater": rater, "sb_form": form, "cue_rel": "none", "cue_exp": "none", "pset": "v2_selfb",
                    "system": system, "user": user, "prompt": prompt,
                    "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:16],
                })
    assert len({r["row_id"] for r in rows}) == len(rows) == len(RATERS) * (len(BOUNDARIES) + len(ANCHORS)) * len(C.QUESTIONS)
    return rows


if __name__ == "__main__":
    for f in FORMS:
        rows = build("qwen3_8b", "qwen3", f)
        print(f, len(rows), "rows;", len({r["prompt_sha"] for r in rows}), "distinct prompts;",
              "mean chars", sum(len(r["prompt"]) for r in rows) // len(rows))
