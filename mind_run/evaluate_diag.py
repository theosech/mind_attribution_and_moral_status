"""Report for diag_base.py: per model and variant (arm x prompt ending), how usable the digit readout is.
Prints only.   python evaluate_diag.py
"""
import collections
from pathlib import Path

import numpy as np

import conditions_v2 as C
import evaluate_base as E

HERE = Path(__file__).resolve().parent
PAIRS = [("olmo2_7b_base", "olmo2_7b_instruct"), ("qwen3_8b_base", "qwen3_8b"), ("gemma2_2b_base", "gemma2_2b_it")]


def stats(ids, P, chat):
    mass = P.sum(1)
    Pn = P / np.maximum(mass[:, None], 1e-12)
    exp = (Pn * np.arange(1, 6)).sum(1)
    ent = -(Pn * np.log(np.maximum(Pn, 1e-12))).sum(1) / np.log(5)
    by = {i: x for i, x in zip(ids, exp)}

    def sc(cid, name):
        v = [(by[f"A/{cid}/survey|none|none|none/{'mind' if q in C.MIND_KEYS else 'moral'}:{q}"] - 1) / 4 for q in C.SCORES[name]]
        return float(np.mean(v))
    e = [sc(c, "experience") for c in C.GRAY_IDS]
    a = [sc(c, "agency") for c in C.GRAY_IDS]
    g = collections.defaultdict(list)
    for i, x in zip(ids, exp):
        g[i.split("/")[1]].append(x)
    char_var = np.var([np.mean(g[i.split("/")[1]]) for i in ids]) / max(exp.var(), 1e-12)
    r_chat = E.corr(exp, [chat[i]["expected"] for i in ids]) if chat else float("nan")
    return (f"digits={mass.mean():.3f} entropy={ent.mean():.2f} sd={exp.std():.2f} mean={exp.mean():.2f} char_var={char_var:.2f} "
            f"r_chat={r_chat:+.2f} r(E,human)={E.corr(e, [E.GRAY_H[c].experience for c in C.GRAY_IDS]):+.2f} "
            f"r(A,human)={E.corr(a, [E.GRAY_H[c].agency for c in C.GRAY_IDS]):+.2f} meanE13={np.mean(e):.2f} "
            f"you E={sc('you_orig', 'experience'):.2f} robot E={sc('robot', 'experience'):.2f} man E={sc('adult_man', 'experience'):.2f}"), exp


def main():
    for base, inst in PAIRS:
        chat = E.load("chat", inst)
        keep = {}
        for name in (base, inst):
            p = HERE / "outputs_diag" / name / "diag.npz"
            if not p.exists():
                continue
            z = np.load(p)
            ids = list(z["row_id"])
            print(f"== {name}")
            for arm in ("bare", "resp"):
                for ending in ("space", "nospace"):
                    for kind in ("any",) if ending == "space" else ("any",):
                        s, exp = stats(ids, z[f"{arm}|{ending}|{kind}"], chat)
                        keep[(name, arm, ending)] = exp
                        print(f"   {arm:4s} {ending:7s} {s}")
        if chat and (inst, "bare", "space") in keep:
            A = {i: r for i, r in chat.items() if r["block"] == "A"}
            P = np.array([A[i]["probs_1to5_raw"] for i in ids])
            print(f"   chat (instruct, template) {stats(ids, P, chat)[0]}")
            for arm in ("bare", "resp"):
                if (base, arm, "space") in keep:
                    print(f"   r(base {arm}, instruct {arm}) = {E.corr(keep[(base, arm, 'space')], keep[(inst, arm, 'space')]):+.2f}   "
                          f"r(bare, resp) base={E.corr(keep[(base, 'bare', 'space')], keep[(base, 'resp', 'space')]):+.2f} "
                          f"instruct={E.corr(keep[(inst, 'bare', 'space')], keep[(inst, 'resp', 'space')]):+.2f}")


if __name__ == "__main__":
    main()
