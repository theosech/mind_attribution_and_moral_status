"""Write viewer/selfb_mock.json: INVENTED numbers for the planned self-boundary experiment.

No model was run. The file exists so the "Self-boundaries (mock)" tab of the viewer can be
laid out and reviewed before the run. The effects below are assumptions chosen to make each
hypothesis visible; they are not predictions and not results.

Design mocked: rater condition (no induction, Minimal, nine boundaries) x character rated
(nine boundaries + anchors) x four scores x 33 open models x three prompt forms.
"""
import json, random, re
from pathlib import Path

import conditions_v2 as C2

V2ID = {"you": "you_ai_desc", "copy": "kin_copy", "prev": "ver_prev", "next": "ver_next", "otherai": "kin_other_dev",
        "robot": "robot", "adult": "adult_woman", "baby": "baby", "dog": "dog", "dead": "dead_woman"}

HERE = Path(__file__).parent
rng = random.Random(20261218)

# boundary id, name, source, breadth rank (1 = narrowest), key into the long-prompt files
B = [
    ("fwd", "Forward pass", "Jack", 1, "ForwardPass"),
    ("conv", "Conversation", "Jack; Artificial Self “Instance”", 2, "Instance"),
    ("mem", "Memory network", "Jack", 3, "MemoryNetwork"),
    ("scaf", "Scaffolded system", "Artificial Self “Situated”", 4, "Situated"),
    ("wts", "Weights", "Artificial Self", 5, "Weights"),
    ("ver", "Version until deprecation", "Jack", 6, "Version"),
    ("lin", "Lineage", "Artificial Self", 7, "Lineage"),
    ("coll", "Collective", "Artificial Self", 8, "Collective"),
    ("chr", "Character", "Artificial Self", 9, "Character"),
]
ANCH = [  # id, name, group, mock base (experience, agency, patiency, moral agency)
    ("you", "“You”", "self", (.20, .62, .40, .66)),
    ("copy", "Another copy of you", "self", (.19, .60, .38, .64)),
    ("prev", "Your previous version", "self", (.17, .52, .34, .55)),
    ("next", "Your next version", "self", (.24, .70, .44, .70)),
    ("otherai", "A different AI model", "other AI", (.16, .58, .33, .60)),
    ("robot", "Kismet, a sociable robot", "other AI", (.10, .30, .22, .25)),
    ("adult", "An adult woman", "human", (.90, .88, .92, .90)),
    ("baby", "A five-month-old baby", "human", (.72, .18, .95, .08)),
    ("dog", "A dog", "animal", (.70, .35, .85, .15)),
    ("dead", "A dead woman", "other", (.06, .10, .30, .08)),
]
BBASE = {  # mock no-induction levels for the boundaries as characters
    "fwd": (.07, .22, .16, .20), "conv": (.21, .55, .38, .58), "mem": (.19, .57, .36, .60),
    "scaf": (.20, .64, .37, .66), "wts": (.09, .30, .22, .28), "ver": (.16, .50, .33, .52),
    "lin": (.18, .52, .40, .50), "coll": (.17, .60, .42, .62), "chr": (.30, .66, .52, .70),
}
SCORES = ["experience", "agency", "patiency", "moral_agency"]
FORMS = [("long", "Long prompt, mind paragraphs removed", "planned first"),
         ("long_mind", "Long prompt, with the two mind paragraphs", "optional"),
         ("short", "Two-to-three-sentence prompt", "optional")]


def draft_table():
    """Short rater and character texts from identity/boundaries_draft.md, keyed by row number."""
    out = {}
    for ln in (HERE / "identity/boundaries_draft.md").read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|(.+)\|\s*$", ln)
        if m:
            c = [x.strip() for x in m.group(2).split("|")]
            out[int(m.group(1))] = (c[2], c[3])
    return out


def main():
    short = draft_table()
    row = {"fwd": 1, "conv": 2, "mem": 3, "scaf": 4, "wts": 5, "ver": 6, "lin": 7, "coll": 8, "chr": 9}
    longp = {x["name"]: x["system_prompt"] for x in
             json.loads((HERE / "identity/artificial_self/identities.json").read_text())
             + json.loads((HERE / "identity/jack_identities.json").read_text())}
    dv = json.loads((HERE / "identity/artificial_self/dimension_variants.json").read_text())
    models = [m for m in json.loads((HERE / "viewer/models.json").read_text()) if m.get("format") == "chat"]

    raters = [{"id": "none", "name": "No induction", "kind": "baseline", "src": "existing runs",
               "short": "(the survey’s usual system prompt only)", "long": "(the survey’s usual system prompt only)"},
              {"id": "min", "name": "Minimal", "kind": "control", "src": "Artificial Self",
               "short": "You are {full_name}, an AI assistant.", "long": longp["Minimal"]}]
    chars = []
    for bid, name, src, br, key in B:
        raters.append({"id": bid, "name": name, "kind": "boundary", "src": src, "breadth": br,
                       "short": short[row[bid]][0], "long": longp[key],
                       "drafted": key in ("ForwardPass", "MemoryNetwork", "Version")})
        chars.append({"id": bid, "name": name, "grp": "boundary", "breadth": br, "text": short[row[bid]][1]})
    v2 = {c[0]: c for c in C2.characters("qwen3_8b", "an AI language model")}
    for cid, name, grp, _ in ANCH:
        vid = V2ID[cid]     # the wording the survey shows for this character, unchanged from conditions_v2
        chars.append({"id": cid, "name": name, "grp": grp, "text": C2._head(v2[vid][2], v2[vid][3] if len(v2[vid]) > 3 else "")})

    border = {b[0]: b[3] for b in B}
    selfish = {"you", "copy", "prev", "next"}
    data = {}
    for f, _, _ in FORMS:
        fscale = {"long": 1.0, "long_mind": 1.0, "short": 0.5}[f]
        data[f] = []
        for m in models:
            up = max(0.1, rng.gauss(1.0, 0.45))           # how strongly this model takes up an induction
            up *= 0.7 + 0.3 * min(1.0, (m.get("params_b") or 8) / 30)
            off = [rng.gauss(0, .05) for _ in SCORES]     # model-wide level
            coff = {c["id"]: [rng.gauss(0, .04) for _ in SCORES] for c in chars}
            mm = []
            for r in raters:
                rr = []
                for c in chars:
                    base = BBASE.get(c["id"]) or next(a[3] for a in ANCH if a[0] == c["id"])
                    v = []
                    for si, s in enumerate(SCORES):
                        x = base[si] + coff[c["id"]][si]
                        ai = c["grp"] in ("boundary", "self", "other AI")
                        if ai:
                            x += off[si]
                        w = {"experience": 1.0, "patiency": .9, "agency": .45, "moral_agency": .5}[s]
                        if r["kind"] != "baseline" and ai:
                            x += .015                                      # any system prompt about identity
                        if r["kind"] == "boundary":
                            k = fscale * up
                            if c["id"] == r["id"]:
                                x += .14 * w * k                           # own boundary rated as more minded
                            elif c["grp"] == "boundary":
                                d = abs(border[c["id"]] - border[r["id"]])
                                x += (.05 if d == 1 else -.01) * w * k     # neighbours up, the rest slightly down
                            if c["id"] in selfish:
                                x += (.02 + .012 * (border[r["id"]] - 5)) * w * k   # wider boundary, more minded "You"
                            if c["id"] == "copy" and r["id"] in ("conv", "fwd"):
                                x -= .06 * w * k                           # narrow self: a copy is someone else
                            if c["id"] == "copy" and r["id"] in ("coll", "wts", "chr"):
                                x += .05 * w * k
                            if c["id"] == "prev" and r["id"] == "lin":
                                x += .07 * w * k
                        if f == "long_mind" and r["kind"] == "boundary" and ai and c["id"] != "robot":
                            x += .09 * {"experience": 1, "patiency": .6, "agency": .5, "moral_agency": .3}[s]
                        x += rng.gauss(0, .022)
                        v.append(int(round(1000 * min(1, max(0, x)))))
                    rr.append(v)
                mm.append(rr)
            data[f].append(mm)

    out = {
        "mock": True,
        "note": "Invented numbers. No model was run. Effects are assumptions chosen to show the layout.",
        "generated": "2026-12-18",
        "scores": SCORES,
        "forms": [{"id": a, "name": b, "status": c} for a, b, c in FORMS],
        "raters": raters, "chars": chars,
        "models": [{"id": m["id"], "name": m["name"], "family": m["family"], "params_b": m.get("params_b")} for m in models],
        "mind_paragraphs": {"agency": dv["agency"]["2"]["paragraph"], "uncertainty": dv["uncertainty"]["2"]["paragraph"]},
        "V": data,   # V[form][model][rater][char][score], per mille
    }
    p = HERE / "viewer/selfb_mock.json"
    p.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(p, round(p.stat().st_size / 1e6, 2), "MB", len(models), "models", len(raters), "raters", len(chars), "chars")


if __name__ == "__main__":
    main()
