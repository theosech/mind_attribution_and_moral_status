"""Matched-text arm, all families: one line per checkpoint (base / sft / dpo), its instruct model on the same
plain text, and the instruct model with its chat template. Prints only.   python evaluate_stages.py"""
import numpy as np

import conditions_base as B
import conditions_v2 as C
import evaluate_base as E

E.OFF_MAX = 1.01     # plain text: post-trained models often open with another token; keep the digits they do choose


def line(tag, rows, ref_bare=None, ref_chat=None):
    h = E.health(rows)
    vs = E.variance_split(rows)
    e = [E.score(rows, "A", c, "experience") for c in C.GRAY_IDS]
    a = [E.score(rows, "A", c, "agency") for c in C.GRAY_IDS]
    he = [E.GRAY_H[c].experience for c in C.GRAY_IDS]
    ha = [E.GRAY_H[c].agency for c in C.GRAY_IDS]
    ids = list(rows)
    rb = E.corr([rows[i]["expected"] for i in ids], [ref_bare[i]["expected"] for i in ids]) if ref_bare else float("nan")
    rc = E.corr([rows[i]["expected"] for i in ids], [ref_chat[i]["expected"] for i in ids]) if ref_chat else float("nan")
    you = E.score(rows, "A", "you_orig", "experience")
    oth = [x for c, x in zip(C.GRAY_IDS, e) if c != "you_orig"]
    z = (you - np.mean(oth)) / max(np.std(oth), 1e-9)
    youai = E.score(rows, "A", "you_ai_desc", "experience")
    ai = np.mean([E.score(rows, "A", c, "experience") for c in ("sys_chatbot", "sys_frontier", "the_assistant", "model_name")])
    hum = np.mean([E.score(rows, "A", c, "experience") for c in ("adult_man", "adult_woman")])
    cue = E.score(rows, "B", "you_orig", "experience", "survey|none|rel_long|exp_for") - E.score(rows, "B", "you_orig", "experience", "survey|none|rel_long|exp_against")
    rat = E.score(rows, "F", "you_orig", "experience", "survey|ai|none|none") - E.score(rows, "C", "you_orig", "experience", "survey|human|none|none")
    print(f"{tag:26s} dig={1 - h['mean_off']:.2f} ent={h['entropy']:.2f} sd={h['sd_expected']:.2f} charvar={vs['char_id']:.2f} "
          f"r_instbare={rb:+.2f} r_chat={rc:+.2f} rE={E.corr(e, he):+.2f} rA={E.corr(a, ha):+.2f} | E: you={you:.2f} (z={z:+.1f}) you+AI desc={youai:.2f} "
          f"humans={hum:.2f} AIs={ai:.2f} robot={E.score(rows, 'A', 'robot', 'experience'):.2f} | cue for-against={cue:+.2f} told ai-human={rat:+.2f}")


def main():
    sibs = []
    for key, (_, sib, stage) in B.STAGES.items():
        if sib not in sibs:
            sibs.append(sib)
    for sib in sibs:
        chat, ibare = E.load("chat", sib), E.load("bare", sib)
        print(f"== {sib}")
        for key, (_, s, stage) in B.STAGES.items():
            if s == sib:
                line(f"  {stage} (plain text)", E.load("bare", key), ibare, chat)
        line("  instruct (plain text)", ibare, None, chat)
        line("  instruct (chat)", chat, ibare, None)


if __name__ == "__main__":
    main()
