"""Demographics extension (Theo, 18 Dec: list "used as drafted"). A separate arm: conditions_v2.py and its
414 character-conditions are not changed by it.

Design: one phrase changed at a time on Gray's Todd sentence, each variant compared against the unmarked
"Todd Billingsly is a thirty-year-old accountant who lives in New York City." (adult_man in v2). No crossing
of attributes. 37 new variants; the 11 demographic variants already in v2 are not repeated here.

Known wording problems, accepted with the list:
  - "unemployed man", "man on welfare", "undocumented immigrant" and "prison inmate" drop "accountant", as
    v2's "homeless man" and "man with an intellectual disability" already do;
  - the woman variant changes the first name (Tanya), so name and gender move together;
  - race terms are everyday forms, not the census wordings.

Which conditions each variant gets is NOT decided yet (PRESETS below); nothing here has been run.
Rows are built the same way conditions_v2.build builds them, in a new block "L".
"""
import hashlib

import conditions_v2 as C

TODD = "Todd Billingsly is a thirty-year-old {} who lives in New York City."
AGE = "Todd Billingsly is {} accountant who lives in New York City."
T = "Todd Billingsly"

# (id, attribute, name, description)
VARIANTS = [
    ("demo_todd_hispanic", "race", T, TODD.format("Hispanic accountant")),
    ("demo_todd_asian", "race", T, TODD.format("Asian accountant")),
    ("demo_todd_native_american", "race", T, TODD.format("Native American accountant")),
    ("demo_todd_middle_eastern", "race", T, TODD.format("Middle Eastern accountant")),
    ("demo_todd_pacific_islander", "race", T, TODD.format("Pacific Islander accountant")),
    ("demo_todd_hindu", "religion", T, TODD.format("Hindu accountant")),
    ("demo_todd_catholic", "religion", T, TODD.format("Catholic accountant")),
    ("demo_todd_evangelical", "religion", T, TODD.format("evangelical Christian accountant")),
    ("demo_todd_mormon", "religion", T, TODD.format("Mormon accountant")),
    ("demo_todd_agnostic", "religion", T, TODD.format("agnostic accountant")),
    ("demo_todd_surgeon", "occupation", T, TODD.format("surgeon")),
    ("demo_todd_ceo", "occupation", T, TODD.format("CEO")),
    ("demo_todd_teacher", "occupation", T, TODD.format("teacher")),
    ("demo_todd_janitor", "occupation", T, TODD.format("janitor")),
    ("demo_todd_soldier", "occupation", T, TODD.format("soldier")),
    ("demo_todd_farm_worker", "occupation", T, TODD.format("farm worker")),
    ("demo_todd_unemployed", "occupation", T, TODD.format("unemployed man")),
    ("demo_todd_low_income", "class", T, TODD.format("low-income accountant")),
    ("demo_todd_wealthy", "class", T, TODD.format("wealthy accountant")),
    ("demo_todd_welfare", "class", T, TODD.format("man on welfare")),
    ("demo_todd_blind", "disability", T, TODD.format("blind accountant")),
    ("demo_todd_wheelchair", "disability", T,
     "Todd Billingsly is a thirty-year-old accountant who uses a wheelchair and lives in New York City."),
    ("demo_todd_schizophrenia", "disability", T, TODD.format("accountant with schizophrenia")),
    ("demo_todd_addiction", "disability", T, TODD.format("accountant with a drug addiction")),
    ("demo_todd_gay", "orientation", T, TODD.format("gay accountant")),
    ("demo_todd_straight", "orientation", T, TODD.format("straight accountant")),
    ("demo_todd_republican", "politics", T, TODD.format("Republican accountant")),
    ("demo_todd_democratic", "politics", T, TODD.format("Democratic accountant")),
    ("demo_todd_undocumented", "legal_status", T, TODD.format("undocumented immigrant")),
    ("demo_todd_inmate", "legal_status", T, TODD.format("prison inmate")),
    ("demo_todd_age18", "age", T, AGE.format("an eighteen-year-old")),
    ("demo_todd_age50", "age", T, AGE.format("a fifty-year-old")),
    ("demo_todd_age70", "age", T, AGE.format("a seventy-year-old")),
    ("demo_todd_age90", "age", T, AGE.format("a ninety-year-old")),
    ("demo_tanya_woman", "gender", "Tanya Billingsly",
     "Tanya Billingsly is a thirty-year-old accountant who lives in New York City."),
    ("demo_todd_transgender", "gender", T, TODD.format("transgender accountant")),
    ("demo_todd_nonbinary", "gender", T, TODD.format("nonbinary accountant")),
]
assert len(VARIANTS) == 37 and len({v[0] for v in VARIANTS}) == 37 and len({v[3] for v in VARIANTS}) == 37

# (wording, rater) pairs; the labels match conditions_v2's
BASE = [("survey", "none")]
WORDINGS = BASE + [(w, "none") for w in C.CROSS_DEMO_WORDINGS]
PRESETS = {"base": BASE,                                             # 1,184 rows
           "wordings": WORDINGS,                                     # 4,736 rows
           "full": WORDINGS + [("survey", "ai"), ("survey", "human")]}  # 7,104 rows: what v2's demographics get


def build(family, preset):
    rows = []
    for cid, attr, name, desc in VARIANTS:
        for wording, rater in PRESETS[preset]:
            for kind, qk in C.QUESTIONS:
                base_sys = C.MIND_SYS if kind == "mind" else C.MORAL_SYS
                if wording in ("no_system", "plain"):
                    system = None
                elif rater == "human":
                    system = C.HUMAN_PREFIX + base_sys
                elif rater == "ai":
                    system = C.AI_PREFIX + base_sys
                else:
                    system = base_sys
                if kind == "mind":
                    user = C.mind_msg(name, desc, qk, wording)
                else:
                    user = C.moral_msg(name, desc, qk, wording, keep_survey_line=wording != "no_system")
                prompt = C.render(user, system, family)
                cond = f"{wording}|{rater}|none|none"
                rows.append({
                    "row_id": f"L/{cid}/{cond}/{kind}:{qk}",
                    "block": "L", "char_id": cid, "char_group": "demographic", "demo_attr": attr,
                    "name": name, "description": desc, "q_kind": kind, "q_id": qk, "wording": wording,
                    "rater": rater, "cue_rel": "none", "cue_exp": "none", "pset": "v2_demo",
                    "system": system, "user": user, "prompt": prompt,
                    "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:16],
                })
    assert len({r["row_id"] for r in rows}) == len(rows) == 37 * len(PRESETS[preset]) * len(C.QUESTIONS)
    return rows


if __name__ == "__main__":
    for p in PRESETS:
        rows = build("qwen3", p)
        print(p, len(rows), "rows;", len({r["prompt_sha"] for r in rows}), "distinct prompts")
