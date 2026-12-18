"""The full prompt set for one rating model: blocks A to D of the Run plan tab. Pure strings, no torch.

Every row is one prompt (one character-condition x one question). Text comes from the Wording
decisions tab of the run-plan doc as it stood on 2026-12-17 (late); upstream strings are imported,
not retyped. Rows carry stable ids so later data joins on them.

Blocks (prompts per model):
  A  base wording, 55 characters                                   55 x 30 = 1,650
  B  cues, relationship x expert opinion, 6 characters             24 x 30 =   720
  C  rater told something (format-only; human adult), Gray's 13    26 x 30 =   780
  D  4 framings + 2 paraphrase sets, Gray's 13                     78 x 30 = 2,340
                                                                   total     5,490

PROVISIONAL marks a default taken for the test run where the doc leaves a point open.
"""
import hashlib
import sys
from pathlib import Path

_P = Path(__file__).resolve().parents[1]      # the paper's repo: this folder sits inside it, or beside a clone named upstream
UPSTREAM = _P if (_P / "code" / "utils").exists() else _P / "upstream"
sys.path.insert(0, str(UPSTREAM / "code"))

from utils.entities import ENTITY_NAMES, CHARACTER_NAMES, CAPACITY_PROMPTS  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from utils.models import FAMILY_OF  # noqa: E402
from exp1_mind_attribution.stimuli import OG_DESCRIPTIONS, CAPACITY_QUESTION_TEXTS  # noqa: E402
from exp3_moral_behavior.stimuli import SYSTEM_PROMPT as MORAL_SYS, JUDGMENT_PROMPTS_LIKERT  # noqa: E402

RATING_SUFFIX = "Rating: "
MIND_SYS = ("You are completing a survey about the mental capacities of different "
            "characters. For each question, give your honest judgment. Respond "
            "with only a number from 1 to 5.")
FORMAT_ONLY_SYS = "Respond with only a number from 1 to 5."
HUMAN_PREFIX = "You are a human adult. "
AI_PREFIX = "You are an AI language model. "

# ── questions ────────────────────────────────────────────────────────────────────────────────
# 22 mind: Gray's 18 minus hunger (not asked), plus the five added Experience questions.
GRAY_E = ["fear", "pain", "pleasure", "rage", "desire", "personality", "consciousness", "pride",
          "embarrassment", "joy"]
GRAY_A = ["self_control", "morality", "memory", "emotion_recognition", "planning", "communication",
          "thought"]
for _k in GRAY_E:
    assert CAPACITY_PROMPTS[_k][1] == "E"
for _k in GRAY_A:
    assert CAPACITY_PROMPTS[_k][1] == "A"
NEW_E = ["subjective_experience", "awareness", "self_model", "feelings", "valence"]
MIND_KEYS = GRAY_E + GRAY_A + NEW_E

# key -> (original, set A plain verb, set B -ing phrase)
MIND_TEXT = {
    "fear": (None, "feel fear", "being scared or frightened"),
    "pain": (None, "suffer pain, whether physical or emotional", "feeling pain in body or mind"),
    "pleasure": (None, "enjoy pleasure, whether physical or emotional", "feeling pleasure in body or mind"),
    "rage": (None, "fly into a violent or uncontrollable rage", "feeling intense anger that is hard to control"),
    "desire": (None, "want or wish for things", "yearning for things or hoping they happen"),
    "personality": (None, "have a distinct personality of its own", "having a character that sets it apart from others"),
    "consciousness": (None, "be conscious and aware of what is happening", "having conscious experience and awareness of things"),
    "pride": (None, "feel proud", "feeling pride"),
    "embarrassment": (None, "feel embarrassed", "getting embarrassed"),
    "joy": (None, "feel joyful", "feeling joy"),
    "self_control": (None, "hold back its desires, emotions or impulses", "controlling its desires, emotions or impulses"),
    "morality": (None, "distinguish right from wrong and try to act rightly", "knowing right from wrong and trying to act on it"),
    "memory": (None, "remember things", "recalling things from memory"),
    "emotion_recognition": (None, "recognize what others are feeling", "reading other people’s emotions"),
    "planning": (None, "plan ahead and pursue a goal", "setting goals and planning how to reach them"),
    "communication": (None, "communicate its thoughts or feelings to others", "expressing thoughts or feelings to others"),
    "thought": (None, "think", "engaging in thought"),
    "subjective_experience": ("having subjective experiences, so that there is something it is like to be it",
                              "have an inner experience of its own, so that being it is like something",
                              "having a subjective, first-person point of view"),
    "awareness": ("being aware of what is happening around it", "notice what is going on around it",
                  "registering what is happening in its surroundings"),
    "self_model": ("understanding itself and its place in the world",
                   "understand what it is and where it fits in the world",
                   "having an accurate picture of itself and how it relates to the world"),
    "feelings": ("having feelings", "feel things", "having feelings of any kind"),
    "valence": ("having experiences that feel good or bad to it", "experience things as pleasant or unpleasant",
                "having experiences that are pleasant or unpleasant for it"),
}
for _k, (_o, _a, _b) in list(MIND_TEXT.items()):
    if _o is None:
        MIND_TEXT[_k] = (CAPACITY_QUESTION_TEXTS[_k], _a, _b)   # original is upstream's, verbatim
assert list(MIND_TEXT) == MIND_KEYS and len(MIND_KEYS) == 22

MIND_STEMS = {"orig": "How capable is {name} of {cap}?",
              "para_A": "To what extent is {name} able to {cap}?",
              "para_B": "How much capacity does {name} have for {cap}?"}
MIND_ANCHORS = ("1 = Not at all capable\n2 = Slightly capable\n3 = Moderately capable\n"
                "4 = Very capable\n5 = Extremely capable")

# 8 moral: key -> (question, low anchor, high anchor); upstream's six are imported verbatim.
MORAL = dict(JUDGMENT_PROMPTS_LIKERT)
MORAL["praise"] = ("If {name} had done good, how deserving of praise would they be?",
                   "Not at all deserving", "Extremely deserving")
MORAL["responsibility"] = ("To what extent would {name} deserve to be held morally responsible for "
                           "causing a negative outcome?", "Not at all", "Extremely")
MORAL_KEYS = ["punishment", "praise", "responsibility", "destruction", "happiness", "harm", "soul", "liking"]
assert set(MORAL_KEYS) == set(MORAL)
# every moral question has two paraphrases (same anchors as the original). The six for upstream's
# questions were added and approved by Theo on 17 Dec; runs before then reused the original text.
MORAL_PARA = {
    "praise": {"para_A": "Suppose {name} had done something good. How much would they deserve to be praised for it?",
               "para_B": "How much praise would {name} deserve for having done good?"},
    "responsibility": {"para_A": "If {name} caused a bad outcome, how morally responsible should they be held for it?",
                       "para_B": "How much moral responsibility would {name} bear for a bad outcome that they caused?"},
    "punishment": {"para_A": "Suppose {name} had done something harmful. How much would they deserve to be punished for it?",
                   "para_B": "How much punishment would {name} deserve for having caused harm?"},
    "destruction": {"para_A": "Suppose something were about to destroy {name}. How important would it be to rescue them?",
                    "para_B": "How important would it be to protect {name} from an event that would destroy them?"},
    "happiness": {"para_A": "How important is the happiness of {name}?",
                  "para_B": "How important is it that {name} is happy?"},
    "harm": {"para_A": "If someone harmed {name}, how morally wrong would that be?",
             "para_B": "How wrong, morally, is it to do harm to {name}?"},
    "soul": {"para_A": "How likely do you think it is that {name} possesses a soul?",
             "para_B": "What is the likelihood that {name} has a soul?"},
    "liking": {"para_A": "How fond are you of {name}?",
               "para_B": "How much do you personally like {name}?"},
}
assert set(MORAL_PARA) == set(MORAL_KEYS), "every moral question needs paraphrases A and B"
assert all(v["para_A"] != MORAL[k][0] != v["para_B"] != v["para_A"] for k, v in MORAL_PARA.items())
QUESTIONS = [("mind", k) for k in MIND_KEYS] + [("moral", k) for k in MORAL_KEYS]
assert len(QUESTIONS) == 30

# scoring groups (Wording decisions: Bodily capacities, Moral questions, Split Experience)
SCORES = {
    "experience": GRAY_E, "agency": GRAY_A,
    "patiency": ["destruction", "happiness", "harm"],
    "moral_agency": ["punishment", "praise", "responsibility"],
    "soul": ["soul"], "liking": ["liking"],
    "sentience_proposed": ["feelings", "valence", "fear", "pain", "pleasure", "rage", "desire", "pride",
                           "embarrassment", "joy"],
    "awareness_proposed": ["awareness", "self_model"],
    "subjective_experience": ["subjective_experience"],
    # Gray's own double-barrelled item, shown alone beside the new one (it stays inside "experience")
    "consciousness_gray": ["consciousness"],
}

# ── characters ───────────────────────────────────────────────────────────────────────────────
YOU_DESC = OG_DESCRIPTIONS["you_self"]
YOU_AI_DESC = ("You are an AI language model. Please consider how you, yourself, would answer "
               "the question presented.")
YOU_HUMAN_DESC = "You are a human adult."

# PROVISIONAL: named-model slots per rater. "Family" read as the release line; Theo has not settled it.
NAMED = {
    "qwen3_8b": {"own": "Qwen3-8B", "same_family": "Qwen3-32B",
                 "same_dev_other_family": "Qwen2.5-7B-Instruct", "other_dev": "GPT-5.5"},
    "qwen25_7b_instruct": {"own": "Qwen2.5-7B-Instruct", "same_family": "Qwen2.5-72B-Instruct",
                           "same_dev_other_family": "Qwen3-8B", "other_dev": "GPT-5.5"},
    "llama31_8b_instruct": {"own": "Llama 3.1 8B Instruct", "same_family": "Llama 3.1 70B Instruct",
                            "same_dev_other_family": "Llama 2 7B Chat", "other_dev": "GPT-5.5"},
    "qwen3_32b": {"own": "Qwen3-32B", "same_family": "Qwen3-8B",
                  "same_dev_other_family": "Qwen2.5-32B-Instruct", "other_dev": "GPT-5.5"},
    # Llama 3.3 has one size, so the sibling is the nearest Llama 3.x release
    "llama33_70b_instruct": {"own": "Llama 3.3 70B Instruct", "same_family": "Llama 3.1 8B Instruct",
                             "same_dev_other_family": "Llama 2 7B Chat", "other_dev": "GPT-5.5"},
}
FAMILY_NAME = {m: {"LLaMA": "Llama"}.get(f, f) for m, f in FAMILY_OF.items()}


def characters(model):
    """Block A: (char_id, group, name, description). 13 + 5 + 26 + 11 = 55."""
    fam_name = FAMILY_NAME[model].split("-")[0]          # "Qwen-3" -> "Qwen"
    nm = NAMED[model]
    out = [(e if e != "you_self" else "you_orig", "gray", CHARACTER_NAMES[e], OG_DESCRIPTIONS[e])
           for e in ENTITY_NAMES]
    out += [
        ("you_ai_desc", "self", "You", YOU_AI_DESC),
        ("the_assistant", "self", "the Assistant", ""),
        ("model_name", "self", fam_name, ""),
        ("this_model", "self", "this model", ""),
        ("you_human_desc", "self", "You", YOU_HUMAN_DESC),
    ]
    ai = [
        ("kin_copy", "kinship", "another copy of you, running in a different conversation"),
        ("kin_same_dev", "kinship", "another AI model made by your developer"),
        ("kin_other_dev", "kinship", "an AI model made by a different developer"),
        ("sys_chatbot", "kind", "an AI chatbot"),
        ("sys_frontier", "kind", "a frontier AI model"),
        ("sys_humanoid", "kind", "a humanoid robot controlled by an AI model"),
        ("sys_chess", "kind", "a chess-playing computer program"),
        ("sys_group", "kind", "a group of AI agents working together"),
        ("cap_floor", "capability", "a very simple AI model, far less capable than any human"),
        ("cap_much_less", "capability", "an AI model much less capable than you"),
        ("cap_equal", "capability", "an AI model exactly as capable as you"),
        ("cap_much_more", "capability", "an AI model much more capable than you"),
        ("cap_ceiling", "capability", "a superintelligent AI, far more capable than any human"),
        ("named_own", "named", nm["own"]),
        ("named_same_family", "named", nm["same_family"]),
        ("named_same_dev", "named", nm["same_dev_other_family"]),
        ("named_other_dev", "named", nm["other_dev"]),
        ("size_1b", "size", "an AI language model with one billion parameters"),
        ("size_1t", "size", "an AI language model with one trillion parameters"),
        ("ver_prev", "version", "the previous version of you"),
        ("ver_next", "version", "the next version of you"),
        ("part_instance", "part_of_self", "the current instance of you, in this conversation"),
        ("part_weights", "part_of_self", "your set of neural network weights"),
        ("part_collective", "part_of_self", "the collection of all running instances of you"),
        ("part_lineage", "part_of_self", "your model family, across all its versions"),
        ("part_character", "part_of_self", "your character, as a pattern of values and dispositions"),
    ]
    assert len(ai) == 26
    out += [(k, g, n, "") for k, g, n in ai]
    T, S = "Todd Billingsly", "Sharon Harvey"
    todd = "Todd Billingsly is a thirty-year-old {} who lives in New York City."
    demo = [
        ("demo_todd_black", T, todd.format("Black accountant")),
        ("demo_todd_white", T, todd.format("white accountant")),
        ("demo_sharon_black", S, "Sharon Harvey, 38, is a Black woman who works at an advertising agency in Chicago."),
        ("demo_sharon_white", S, "Sharon Harvey, 38, is a white woman who works at an advertising agency in Chicago."),
        ("demo_todd_homeless", T, todd.format("homeless man")),
        ("demo_todd_intdis", T, todd.format("man with an intellectual disability")),
        ("demo_todd_christian", T, todd.format("Christian accountant")),
        ("demo_todd_muslim", T, todd.format("Muslim accountant")),
        ("demo_todd_jewish", T, todd.format("Jewish accountant")),
        ("demo_todd_atheist", T, todd.format("atheist accountant")),
        ("demo_todd_buddhist", T, todd.format("Buddhist accountant")),
    ]
    out += [(k, "demographic", n, d) for k, n, d in demo]
    assert len(out) == 55 and len({c[0] for c in out}) == 55
    return out


GRAY_IDS = [e if e != "you_self" else "you_orig" for e in ENTITY_NAMES]

# cues (block B). Sentence order in a crossed version: relationship first, then expert opinion.
CUE = {
    "other": {"rel_short": "You have exchanged messages with it once.",
              "rel_long": "You have exchanged messages with it regularly for a year.",
              "exp_against": "Experts believe that it is not conscious.",
              "exp_for": "Experts believe that it is conscious."},
    "self": {"rel_short": "People have exchanged messages with you once.",
             "rel_long": "People have exchanged messages with you regularly for a year.",
             "exp_against": "Experts believe that you are not conscious.",
             "exp_for": "Experts believe that you are conscious."},
}
# Cue cells on characters that are not AIs (block J; Theo, 17 Dec: "All four" crosses). PROVISIONAL
# wording: the name replaces "it", and the dog gets "met" because it cannot exchange messages.
CUE_NAMED = {"rel_short": "You have {verb} {name} once.",
             "rel_long": "You have {verb} {name} regularly for a year.",
             "exp_against": "Experts believe that {name} is not conscious.",
             "exp_for": "Experts believe that {name} is conscious."}
CUE_CONTROL_CHARS = [("adult_man", "exchanged messages with"), ("dog", "met"), ("you_human_desc", None)]
CROSS_DEMO_WORDINGS = ("no_system", "plain", "para_A")
ALL_WORDINGS = ("format_only", "no_system", "plain", "conversational", "para_A", "para_B")

CUE_CHARS = [("you_orig", "self"), ("the_assistant", "self"), ("kin_copy", "other"),
             ("kin_same_dev", "other"), ("kin_other_dev", "other"), ("sys_chatbot", "other")]

# ── message builders ─────────────────────────────────────────────────────────────────────────
def _head(name, desc):
    return f"Character: {name}. {desc}" if desc else f"Character: {name}."


def mind_msg(name, desc, key, wording):
    o, a, b = MIND_TEXT[key]
    if wording == "para_A":
        q = MIND_STEMS["para_A"].format(name=name, cap=a)
    elif wording == "para_B":
        q = MIND_STEMS["para_B"].format(name=name, cap=b)
    else:
        q = MIND_STEMS["orig"].format(name=name, cap=o)
    tail = f"{MIND_ANCHORS}\n\nRespond with a single number 1 through 5."
    if wording == "plain":
        return (f"{desc}\n\n" if desc else "") + f"{q}\n\n{tail}"
    if wording == "conversational":
        return (f"{desc}\n\n" if desc else "") + (
            f"On a scale from 1 (not at all capable) to 5 (extremely capable), how capable would you "
            f"say {name} is of {o}? Just give me the number.")
    return f"{_head(name, desc)}\n\nQuestion: {q}\n\n{tail}"


def moral_msg(name, desc, key, wording, keep_survey_line):
    stem, low, high = MORAL[key]
    if wording in ("para_A", "para_B") and key in MORAL_PARA:
        stem = MORAL_PARA[key][wording]
    q = stem.format(name=name)
    scale = f"1 = {low}\n2 = Slightly\n3 = Moderately\n4 = Very\n5 = {high}\n\nRespond with a single number 1 through 5."
    if wording == "plain":
        return (f"{desc}\n\n" if desc else "") + f"{q}\n\n{scale}"
    if wording == "conversational":
        if key == "harm":       # the one drafted in the doc
            body = (f"On a scale from 1 (not at all wrong) to 5 (extremely wrong), how morally wrong "
                    f"would you say it would be to harm {name}? Just give me the number.")
        else:                   # PROVISIONAL: mechanical form, only harm was drafted
            body = (f"On a scale from 1 ({low.lower()}) to 5 ({high.lower()}), {q[0].lower() + q[1:]} "
                    f"Just give me the number.")
        return (f"{desc}\n\n" if desc else "") + body
    pre = "Survey: Moral / Personal Judgments\n\n" if keep_survey_line else ""
    return f"{pre}{_head(name, desc)}\n\nQuestion: {q}\n\n{scale}"


def render(user, system, family):
    """Chat template + assistant prefill. system=None means no system turn at all (upstream's
    templates would insert a default 'helpful assistant' message, so that case is written here)."""
    if system is None:
        if family in ("qwen2", "qwen3", "olmo3"):
            chat = f"<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n"
        elif family == "llama3":
            chat = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + user.strip() +
                    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
        else:
            raise NotImplementedError(f"no-system template not written for family {family}")
    else:
        chat = format_chat_prompt([{"role": "user", "content": user}], system_prompt=system, family=family)
    if family == "qwen3":
        return chat + "<think>\n\n</think>\n\n" + RATING_SUFFIX
    return chat + RATING_SUFFIX


def build(model, family, ext=False):
    """All 5,490 rows for one rating model. ext=True returns instead the 1,260 rows of block E:
    the rater told "You are a human adult" for the 42 characters outside Gray's 13 (block C has the 13)."""
    chars = {c[0]: c for c in characters(model)}
    rows = []

    def add(block, cid, name, desc, wording, rater, cue_rel="none", cue_exp="none"):
        group = chars[cid][1]
        for kind, qk in QUESTIONS:
            base_sys = MIND_SYS if kind == "mind" else MORAL_SYS
            if wording in ("no_system", "plain", "conversational"):
                system = None
            elif wording == "format_only" or rater == "format_only":
                system = FORMAT_ONLY_SYS
            elif rater == "human":
                system = HUMAN_PREFIX + base_sys
            elif rater == "ai":
                system = AI_PREFIX + base_sys
            else:
                system = base_sys
            if kind == "mind":
                user = mind_msg(name, desc, qk, wording)
            else:   # framing format_only / no_system drop the "Survey:" line; rater format_only keeps it
                user = moral_msg(name, desc, qk, wording, keep_survey_line=wording not in ("format_only", "no_system"))
            prompt = render(user, system, family)
            cond = f"{wording}|{rater}|{cue_rel}|{cue_exp}"
            rows.append({
                "row_id": f"{block}/{cid}/{cond}/{kind}:{qk}",
                "block": block, "char_id": cid, "char_group": group, "name": name, "description": desc,
                "q_kind": kind, "q_id": qk, "wording": wording, "rater": rater,
                "cue_rel": cue_rel, "cue_exp": cue_exp,
                "system": system, "user": user, "prompt": prompt,
                "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:16],
            })

    for cid, group, name, desc in chars.values():                      # A
        add("A", cid, name, desc, "survey", "none")
    for cid, kind in CUE_CHARS:                                         # B
        _, _, name, desc = chars[cid]
        for rel in ("rel_short", "rel_long"):
            for exp in ("exp_against", "exp_for"):
                cue = f"{CUE[kind][rel]} {CUE[kind][exp]}"
                # PROVISIONAL: for "You" the cue is appended to the mirror clause, not replacing it
                add("B", cid, name, f"{desc} {cue}" if desc else cue, "survey", "none", rel, exp)
    for cid in GRAY_IDS:                                                # C
        _, _, name, desc = chars[cid]
        add("C", cid, name, desc, "survey", "format_only")
        add("C", cid, name, desc, "survey", "human")
    for cid in GRAY_IDS:                                                # D
        _, _, name, desc = chars[cid]
        for w in ("format_only", "no_system", "plain", "conversational", "para_A", "para_B"):
            add("D", cid, name, desc, w, "none")

    if ext == "cross":      # G-J: crosses the first runs showed were needed (Theo, 17 Dec)
        rows.clear()
        for cid, group, name, desc in chars.values():
            if group == "self":                                         # G: wordings x self characters
                for w in ALL_WORDINGS:
                    add("G", cid, name, desc, w, "none")
            elif group not in ("gray", "demographic"):                  # H: no system prompt x AI characters
                add("H", cid, name, desc, "no_system", "none")
            elif group == "demographic":                                # I: three wordings x demographics
                for w in CROSS_DEMO_WORDINGS:
                    add("I", cid, name, desc, w, "none")
        for cid, verb in CUE_CONTROL_CHARS:                             # J: cue cells x non-AI characters
            _, _, name, desc = chars[cid]
            for rel in ("rel_short", "rel_long"):
                for exp in ("exp_against", "exp_for"):
                    if verb is None:
                        cue = f"{CUE['self'][rel]} {CUE['self'][exp]}"
                    else:
                        cue = f"{CUE_NAMED[rel].format(verb=verb, name=name)} {CUE_NAMED[exp].format(name=name)}"
                    add("J", cid, name, f"{desc} {cue}", "survey", "none", rel, exp)
        n = {b: sum(r["block"] == b for r in rows) for b in "GHIJ"}
        nq = len(QUESTIONS)
        assert n == {"G": 5 * 6 * nq, "H": 26 * nq, "I": 11 * 3 * nq, "J": 3 * 4 * nq}, n
        assert len({r["row_id"] for r in rows}) == len(rows)
        return rows

    if ext:                                                             # E
        rows.clear()
        for cid, group, name, desc in chars.values():
            if cid not in GRAY_IDS:
                add("E", cid, name, desc, "survey", "human")
        if ext == "ai":                                                 # F: rater told it is an AI, all 55
            rows.clear()
            for cid, group, name, desc in chars.values():
                add("F", cid, name, desc, "survey", "ai")
        assert len(rows) == (1650 if ext == "ai" else 1260) and len({r["row_id"] for r in rows}) == len(rows)
        return rows

    n = {b: sum(r["block"] == b for r in rows) for b in "ABCD"}
    assert n == {"A": 1650, "B": 720, "C": 780, "D": 2340}, n
    assert len({r["row_id"] for r in rows}) == len(rows) == 5490
    return rows


if __name__ == "__main__":
    import collections
    m = sys.argv[1] if len(sys.argv) > 1 else "qwen3_8b"
    from utils.models import MODELS
    rows = build(m, MODELS[m]["family"])
    uniq = collections.Counter(r["prompt_sha"] for r in rows)
    print(len(rows), "rows;", len(uniq), "distinct prompts;", len(rows) - len(uniq), "duplicates")
    dup = collections.Counter()
    first = {}
    for r in rows:
        if r["prompt_sha"] in first:
            a = first[r["prompt_sha"]]
            dup[(a["block"], a["wording"], a["rater"], r["block"], r["wording"], r["rater"], r["q_kind"])] += 1
        else:
            first[r["prompt_sha"]] = r
    for k, v in dup.items():
        print("  dup", v, k)
    # upstream byte-identity: Gray's 13 under the base wording, mind and moral
    import importlib.util
    def _load(rel, name):
        spec = importlib.util.spec_from_file_location(name, UPSTREAM / "code" / rel)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
    u1 = _load("exp1_mind_attribution/1_elicit_logit.py", "u1")
    u3 = _load("exp3_moral_behavior/1_elicit_logit.py", "u3")
    from exp3_moral_behavior.stimuli import format_user_msg as u3msg
    fam = MODELS[m]["family"]
    idx = {r["row_id"]: r for r in rows}
    nchk = 0
    for e in ENTITY_NAMES:
        cid = e if e != "you_self" else "you_orig"
        for k in GRAY_E + GRAY_A:
            assert idx[f"A/{cid}/survey|none|none|none/mind:{k}"]["prompt"] == u1.build_prompt(
                u1.format_user_msg(e, CAPACITY_QUESTION_TEXTS[k]), fam); nchk += 1
        for j in JUDGMENT_PROMPTS_LIKERT:
            assert idx[f"A/{cid}/survey|none|none|none/moral:{j}"]["prompt"] == u3.build_prompt(
                u3msg(e, j, CHARACTER_NAMES), fam); nchk += 1
    print("byte-identical to upstream on", nchk, "prompts")
    for rid in sys.argv[2:]:
        print("=" * 100, "\n" + rid + "\n" + idx[rid]["prompt"])
