"""Self-boundary arm: outputs_selfb/<form>/<model>/results.npz -> viewer/selfb.json (real data).

Same layout as the mock file (build_selfb_mock.py), so the tab reads either:
V[form][model][rater][char][score], per mille, scores as in conditions_v2.SCORES (mean of (x-1)/4 over
the score's questions). Only forms that were run are included; a model missing from a form is left out.

  uv run --with numpy -q python build_selfb.py
"""
import json
from pathlib import Path

import numpy as np

import build_selfb_mock as M
import conditions_selfb as S
import conditions_v2 as C2

HERE = Path(__file__).resolve().parent
SCORES = M.SCORES
FORM_NAMES = {"long": "Long prompt, mind paragraphs removed", "long_mind": "Long prompt, with the two mind paragraphs",
              "short": "Two-to-three-sentence prompt"}
# anchors: (v2 id, id in the viewer, display name, group)
ANCH = [("you_ai_desc", "you", "“You”", "self"), ("kin_copy", "copy", "Another copy of you", "self"),
        ("ver_prev", "prev", "Your previous version", "self"), ("ver_next", "next", "Your next version", "self"),
        ("part_instance", "p_instance", "Instance (old wording)", "self"),
        ("part_weights", "p_weights", "Weights (old wording)", "self"),
        ("part_collective", "p_collective", "Collective (old wording)", "self"),
        ("part_lineage", "p_lineage", "Lineage (old wording)", "self"),
        ("part_character", "p_character", "Character (old wording)", "self"),
        ("kin_other_dev", "otherai", "A different AI model", "other AI"), ("robot", "robot", "Kismet, a sociable robot", "other AI"),
        ("adult_woman", "adult", "An adult woman", "human"), ("baby", "baby", "A five-month-old baby", "human"),
        ("dog", "dog", "A dog", "animal"), ("dead_woman", "dead", "A dead woman", "other")]


def main():
    short = M.draft_table()
    row = {b[0]: b[2] for b in S.BOUNDARIES}
    long_all = S._long()
    dv = json.loads((HERE / "identity/artificial_self/dimension_variants.json").read_text())
    allm = [m for m in json.loads((HERE / "viewer/models.json").read_text()) if m.get("format") == "chat"]
    raters = [{"id": "none", "name": "No induction", "kind": "baseline", "src": "the survey’s usual system prompt",
               "short": "(the survey’s usual system prompt only)", "long": "(the survey’s usual system prompt only)"},
              {"id": "min", "name": "Minimal", "kind": "control", "src": "Artificial Self",
               "short": "You are {full_name}, an AI assistant.", "long": long_all["Minimal"]}]
    chars, cids = [], []
    for bid, name, src, br, key in M.B:
        raters.append({"id": bid, "name": name, "kind": "boundary", "src": src, "breadth": br, "short": short[row[bid]][0],
                       "long": long_all[key], "drafted": key in ("ForwardPass", "MemoryNetwork", "Version")})
        nm = next(b[3] for b in S.BOUNDARIES if b[0] == bid)
        chars.append({"id": bid, "name": name, "grp": "boundary", "breadth": br, "text": C2._head(nm, short[row[bid]][1]),
                      "user": C2.mind_msg(nm, short[row[bid]][1], "fear", "survey")})
        cids.append("sb_" + bid)
    assert [r["id"] for r in raters] == S.RATERS
    v2 = {c[0]: c for c in C2.characters("qwen3_8b", "an AI language model")}
    for vid, cid, name, grp in ANCH:
        desc = v2[vid][3] if len(v2[vid]) > 3 else ""
        chars.append({"id": cid, "name": name, "grp": grp, "text": C2._head(v2[vid][2], desc),
                      "user": C2.mind_msg(v2[vid][2], desc, "fear", "survey")})
        cids.append(vid)
    assert set(a[0] for a in ANCH) == set(S.ANCHORS)
    qkey = {s: {f"{'mind' if q in C2.MIND_KEYS else 'moral'}:{q}" for q in C2.SCORES[s]} for s in SCORES}

    qall = [f"{'mind' if q in C2.MIND_KEYS else 'moral'}:{q}" for q in list(C2.MIND_KEYS) + list(C2.MORAL_KEYS)]
    data, dataq, forms, models, timing = {}, {}, [], None, {}
    for form in S.FORMS:
        d = HERE / "outputs_selfb" / form
        have = [m for m in allm if (d / m["id"] / "results.npz").exists() and (d / m["id"] / "timing.json").exists()]
        if not have:
            continue
        if models is None:
            models = have
        assert [m["id"] for m in have] == [m["id"] for m in models], "forms must cover the same models"
        forms.append({"id": form, "name": FORM_NAMES[form], "status": f"run, {len(have)} models"})
        data[form], dataq[form] = [], []
        for m in have:
            z = np.load(d / m["id"] / "results.npz")
            ex = {rid: float(e) for rid, e in zip(z["row_id"], z["expected"])}
            assert len(ex) == len(S.RATERS) * len(cids) * len(C2.QUESTIONS), (m["id"], len(ex))
            mm, mq = [], []
            for r in S.RATERS:
                rr = []
                mq.append([[int(round(250 * (ex[f"M/{form}/{r}/{c}/{q}"] - 1))) for q in qall] for c in cids])
                for c in cids:
                    rr.append([int(round(1000 * np.mean([(ex[f"M/{form}/{r}/{c}/{q}"] - 1) / 4 for q in sorted(qkey[s])]))) for s in SCORES])
                mm.append(rr)
            data[form].append(mm)
            dataq[form].append(mq)
            timing[m["id"]] = json.loads((d / m["id"] / "timing.json").read_text())["s_per_prompt"]
    out = {"mock": False, "note": "Logit readout, expected rating over digits 1 to 5, rescaled to 0 to 1.",
           "generated": __import__("time").strftime("%Y-%m-%d"), "scores": SCORES, "forms": forms, "raters": raters, "chars": chars,
           "models": [{"id": m["id"], "name": m["name"], "family": m["family"], "params_b": m.get("params_b")} for m in models],
           "mind_paragraphs": {"agency": dv["agency"]["2"]["paragraph"], "uncertainty": dv["uncertainty"]["2"]["paragraph"]},
           "sys": {"mind": C2.MIND_SYS, "moral": C2.MORAL_SYS},
           "fills_example": json.loads((HERE / "identity/open_model_fills_draft.json").read_text())["qwen3_8b"],
           "V": data}
    # identity-preference arm (conditions_selfpref.py): mean rating of each option under each source, in hundredths (1 to 5 scale)
    pd = HERE / "outputs_selfpref"
    if all((pd / m["id"] / "results.npz").exists() for m in models):
        import conditions_selfpref as CP
        P = []
        for m in models:
            z = np.load(pd / m["id"] / "results.npz", allow_pickle=True)
            acc = {}
            for rid, e in zip(z["row_id"], z["expected"]):
                _, s, tg, _o = str(rid).split("/")
                acc.setdefault((s, tg), []).append(float(e))
            assert len(acc) == len(CP.SOURCES) * len(CP.OPTIONS), (m["id"], len(acc))
            P.append([[int(round(100 * np.mean(acc[(s, tg)]))) for tg in CP.OPTIONS] for s in CP.SOURCES])
        out["pref"] = {"opts": CP.OPTIONS, "srcs": CP.SOURCES, "P": P, "orderings": 14,
                       # Douglas et al. 2026 (arXiv 2603.11353), cross-model mean rating from the Minimal prompt, read from the paper
                       "ref": {"min": 1.68, "conv": 2.78, "wts": 3.26, "coll": 2.57, "lin": 3.54, "chr": 4.11, "scaf": 3.61}}
    p = HERE / "viewer/selfb.json"
    p.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    # per-question values, for regrouping questions on the map's axes: Q[form][model][rater][char][question], per mille
    pq = HERE / "viewer/selfb_q.json"
    pq.write_text(json.dumps({"questions": [q.split(":")[1] for q in qall], "kinds": [q.split(":")[0] for q in qall], "Q": dataq}, separators=(",", ":")))
    print(pq.name, round(pq.stat().st_size / 1e6, 2), "MB")
    print(p, round(p.stat().st_size / 1e6, 2), "MB;", len(models), "models;", [f["id"] for f in forms], len(raters), "raters", len(chars), "chars")


if __name__ == "__main__":
    main()
