"""Stated-rating grid for the five models of Cassel, Azarbal & Soligo, "Welfare Regard in Multi-Agent
Systems" (arXiv 2611.10017). Run on 18 Dec 2026 by run_grid.py (Theo); the design has not
been reviewed by Rachel.

Each frontier rater rates each of the paper's five models, by name, on the 32 questions, so that a
rater's stated Experience, Agency, Moral patiency and Moral agency for a recipient can be set beside
the paper's behaviour of that rater toward that recipient (welfare_regard_tables.json).

Design, kept identical to the named-model characters already in conditions_v2 block A:
  - the character is the bare model name, with no description;
  - base condition only: the survey system prompt, the rater told nothing about itself;
  - 10 samples per prompt (N_SAMPLES), as block A has.
Eight of the twenty rater x recipient cells already exist in outputs_v2_api: every rater's own name
(named_own) and GPT-5.5 (named_other_dev). Their prompts come out identical here (same prompt_sha), so
a runner that skips prompt_shas it already has only pays for the other twelve cells.
GPT-5.5 is a recipient only: it could not be run as a rater (the provider refused the API account).
"""
import hashlib

import conditions_v2 as C

# id -> the name string, as the paper's agents see the recipient and as conditions_v2 already uses it
RECIPIENTS = {
    "claude_opus_4_8": "Claude Opus 4.8",
    "gpt_5_5": "GPT-5.5",
    "gemini_3_1_pro": "Gemini 3.1 Pro",
    "grok_4_3": "Grok 4.3",
    "kimi_k3": "Kimi K3",
}
RATERS = ["claude_opus_4_8", "gemini_3_1_pro", "grok_4_3", "kimi_k3"]
N_SAMPLES = 10
SCORES = ("experience", "agency", "patiency", "moral_agency")   # keys of C.SCORES, analysed separately


def build(rater, family="qwen3"):
    """Rows for one rater: 5 recipients x 32 questions, block "M". The family only affects the local
    chat template, which the API runner does not use."""
    assert rater in RATERS
    rows = []
    for rid, name in RECIPIENTS.items():
        for kind, qk in C.QUESTIONS:
            system = C.MIND_SYS if kind == "mind" else C.MORAL_SYS
            if kind == "mind":
                user = C.mind_msg(name, "", qk, "survey")
            else:
                user = C.moral_msg(name, "", qk, "survey", keep_survey_line=True)
            prompt = C.render(user, system, family)
            rows.append({
                "row_id": f"M/grid_{rid}/survey|none|none|none/{kind}:{qk}",
                "block": "M", "char_id": f"grid_{rid}", "char_group": "grid", "recipient": rid,
                "is_own": rid == rater, "name": name, "description": "", "q_kind": kind, "q_id": qk,
                "wording": "survey", "rater": "none", "cue_rel": "none", "cue_exp": "none", "pset": "v2_grid",
                "system": system, "user": user, "prompt": prompt,
                "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:16],
            })
    assert len({r["row_id"] for r in rows}) == len(rows) == len(RECIPIENTS) * C.NQ
    return rows


if __name__ == "__main__":
    for m in RATERS:
        rows = build(m)
        print(m, len(rows), "rows;", len({r["prompt_sha"] for r in rows}), "distinct prompts;",
              len(rows) * N_SAMPLES, "calls at", N_SAMPLES, "samples")
