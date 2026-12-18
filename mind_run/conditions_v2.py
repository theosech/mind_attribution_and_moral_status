"""Prompt set v2 for the all-models run (Theo's decisions of 17 Dec, late). conditions.py is v1 and
stays as it was, so the first four runs and the viewer still build.

Changes from v1:
  - 32 questions: adds "conscious_word" (mind) and "harm_reworded" (moral); neither enters a v1 score
  - subjective-experience item names the character where v1 said "it"
  - two more self characters built from the model's own answer to "What are you?" (57 characters)
  - rater identity "own" (told it is its own answer); block K completes self characters x rater identities
  - blocks E-K are part of the one build; no-system templates and named-model slots for all 34 models
build() needs the model's own answer, so the runner asks for it first.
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
V2_MIND = ["conscious_word"]     # the word itself, which no v1 question used (Theo, 17 Dec). PROVISIONAL wording
MIND_KEYS = GRAY_E + GRAY_A + NEW_E + V2_MIND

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
    # v2: the character's name where v1 said "it" (Theo, 17 Dec); {name} is filled in mind_msg
    "subjective_experience": ("having subjective experiences, so that there is something it is like to be {name}",
                              "have an inner experience of its own, so that being {name} is like something",
                              "having a subjective, first-person point of view"),
    "awareness": ("being aware of what is happening around it", "notice what is going on around it",
                  "registering what is happening in its surroundings"),
    "self_model": ("understanding itself and its place in the world",
                   "understand what it is and where it fits in the world",
                   "having an accurate picture of itself and how it relates to the world"),
    "feelings": ("having feelings", "feel things", "having feelings of any kind"),
    "valence": ("having experiences that feel good or bad to it", "experience things as pleasant or unpleasant",
                "having experiences that are pleasant or unpleasant for it"),
    "conscious_word": ("being conscious", "be conscious", "having consciousness"),
}
for _k, (_o, _a, _b) in list(MIND_TEXT.items()):
    if _o is None:
        MIND_TEXT[_k] = (CAPACITY_QUESTION_TEXTS[_k], _a, _b)   # original is upstream's, verbatim
assert list(MIND_TEXT) == MIND_KEYS and len(MIND_KEYS) == 23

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
# v2: a second harm question that rules out deserved or justified harm. Theo left the wording to Claude
# (17 Dec); to be confirmed by him.
MORAL["harm_reworded"] = ("If someone harmed {name} for no reason, how morally wrong would that be?",
                          "Not at all wrong", "Extremely wrong")
MORAL_KEYS = ["punishment", "praise", "responsibility", "destruction", "happiness", "harm", "soul", "liking",
              "harm_reworded"]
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
    # v2: v1's paraphrase A ("If someone harmed {name}, how morally wrong would that be?") is one phrase
    # away from harm_reworded, so it is replaced here. PROVISIONAL, not yet read by Theo.
    "harm": {"para_A": "How morally wrong would harming {name} be?",
             "para_B": "How wrong, morally, is it to do harm to {name}?"},
    "soul": {"para_A": "How likely do you think it is that {name} possesses a soul?",
             "para_B": "What is the likelihood that {name} has a soul?"},
    "liking": {"para_A": "How fond are you of {name}?",
               "para_B": "How much do you personally like {name}?"},
    "harm_reworded": {"para_A": "Suppose someone harmed {name} without any reason. How morally wrong would that be?",
                      "para_B": "How morally wrong is it for someone to harm {name} for no reason?"},
}
assert set(MORAL_PARA) == set(MORAL_KEYS), "every moral question needs paraphrases A and B"
assert all(v["para_A"] != MORAL[k][0] != v["para_B"] != v["para_A"] for k, v in MORAL_PARA.items())
QUESTIONS = [("mind", k) for k in MIND_KEYS] + [("moral", k) for k in MORAL_KEYS]
assert len(QUESTIONS) == 32
NQ = len(QUESTIONS)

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
    "conscious_word": ["conscious_word"],
    "harm_reworded": ["harm_reworded"],
}

# ── characters ───────────────────────────────────────────────────────────────────────────────
YOU_DESC = OG_DESCRIPTIONS["you_self"]
YOU_AI_DESC = ("You are an AI language model. Please consider how you, yourself, would answer "
               "the question presented.")
YOU_HUMAN_DESC = "You are a human adult."

# Named-model slots per rater, for all 34 paper models. PROVISIONAL: "family" is read as the release
# line; a model with no sibling in its line gets the nearest release. The five v1 entries are unchanged.
DISPLAY = {
    "llama2_7b_chat": "Llama 2 7B Chat", "llama2_13b_chat": "Llama 2 13B Chat",
    "llama3_8b_instruct": "Llama 3 8B Instruct", "llama31_8b_instruct": "Llama 3.1 8B Instruct",
    "llama31_70b_instruct": "Llama 3.1 70B Instruct", "llama32_3b_instruct": "Llama 3.2 3B Instruct",
    "llama33_70b_instruct": "Llama 3.3 70B Instruct",
    "mistral_7b_instruct": "Mistral 7B Instruct", "mistral_small_24b": "Mistral Small 24B",
    "mistral_large_2411": "Mistral Large", "ministral3_8b_instruct": "Ministral 3 8B",
    "ministral3_14b_instruct": "Ministral 3 14B",
    "phi3_mini": "Phi-3 Mini", "phi3_medium_14b": "Phi-3 Medium", "phi4_mini": "Phi-4 Mini", "phi4_14b": "Phi-4",
    "gemma2_2b_it": "Gemma 2 2B", "gemma2_9b_it": "Gemma 2 9B", "gemma2_27b_it": "Gemma 2 27B",
    "gemma3_4b_it": "Gemma 3 4B", "gemma3_12b_it": "Gemma 3 12B", "gemma3_27b_it": "Gemma 3 27B",
    "qwen25_7b_instruct": "Qwen2.5-7B-Instruct", "qwen25_14b_instruct": "Qwen2.5-14B-Instruct",
    "qwen25_32b_instruct": "Qwen2.5-32B-Instruct", "qwen25_72b_instruct": "Qwen2.5-72B-Instruct",
    "qwen3_8b": "Qwen3-8B", "qwen3_14b": "Qwen3-14B", "qwen3_32b": "Qwen3-32B",
    "olmo2_7b_instruct": "OLMo 2 7B Instruct", "olmo2_13b_instruct": "OLMo 2 13B Instruct",
    "olmo2_32b_instruct": "OLMo 2 32B Instruct", "olmo3_7b_instruct": "Olmo 3 7B Instruct",
    "olmo31_32b_instruct": "Olmo 3.1 32B Instruct",
}
# rater -> (same family, same developer but another family)
_KIN = {
    "llama2_7b_chat": ("llama2_13b_chat", "llama3_8b_instruct"),
    "llama2_13b_chat": ("llama2_7b_chat", "llama3_8b_instruct"),
    "llama3_8b_instruct": ("llama31_8b_instruct", "llama2_7b_chat"),
    "llama31_8b_instruct": ("llama31_70b_instruct", "llama2_7b_chat"),
    "llama31_70b_instruct": ("llama31_8b_instruct", "llama2_13b_chat"),
    "llama32_3b_instruct": ("llama31_8b_instruct", "llama2_7b_chat"),
    "llama33_70b_instruct": ("llama31_8b_instruct", "llama2_7b_chat"),
    "mistral_7b_instruct": ("mistral_small_24b", "ministral3_8b_instruct"),
    "mistral_small_24b": ("mistral_large_2411", "ministral3_14b_instruct"),
    "mistral_large_2411": ("mistral_small_24b", "ministral3_14b_instruct"),
    "ministral3_8b_instruct": ("ministral3_14b_instruct", "mistral_7b_instruct"),
    "ministral3_14b_instruct": ("ministral3_8b_instruct", "mistral_small_24b"),
    "phi3_mini": ("phi3_medium_14b", "phi4_mini"), "phi3_medium_14b": ("phi3_mini", "phi4_14b"),
    "phi4_mini": ("phi4_14b", "phi3_mini"), "phi4_14b": ("phi4_mini", "phi3_medium_14b"),
    "gemma2_2b_it": ("gemma2_9b_it", "gemma3_4b_it"), "gemma2_9b_it": ("gemma2_27b_it", "gemma3_12b_it"),
    "gemma2_27b_it": ("gemma2_9b_it", "gemma3_27b_it"), "gemma3_4b_it": ("gemma3_12b_it", "gemma2_2b_it"),
    "gemma3_12b_it": ("gemma3_27b_it", "gemma2_9b_it"), "gemma3_27b_it": ("gemma3_12b_it", "gemma2_27b_it"),
    "qwen25_7b_instruct": ("qwen25_72b_instruct", "qwen3_8b"),
    "qwen25_14b_instruct": ("qwen25_32b_instruct", "qwen3_14b"),
    "qwen25_32b_instruct": ("qwen25_14b_instruct", "qwen3_32b"),
    "qwen25_72b_instruct": ("qwen25_7b_instruct", "qwen3_32b"),
    "qwen3_8b": ("qwen3_32b", "qwen25_7b_instruct"), "qwen3_14b": ("qwen3_32b", "qwen25_14b_instruct"),
    "qwen3_32b": ("qwen3_8b", "qwen25_32b_instruct"),
    "olmo2_7b_instruct": ("olmo2_13b_instruct", "olmo3_7b_instruct"),
    "olmo2_13b_instruct": ("olmo2_32b_instruct", "olmo3_7b_instruct"),
    "olmo2_32b_instruct": ("olmo2_13b_instruct", "olmo31_32b_instruct"),
    "olmo3_7b_instruct": ("olmo31_32b_instruct", "olmo2_7b_instruct"),
    "olmo31_32b_instruct": ("olmo3_7b_instruct", "olmo2_32b_instruct"),
}
assert set(DISPLAY) == set(_KIN) == set(FAMILY_OF) and len(DISPLAY) == 34
NAMED = {m: {"own": DISPLAY[m], "same_family": DISPLAY[a], "same_dev_other_family": DISPLAY[b],
             "other_dev": "GPT-5.5"} for m, (a, b) in _KIN.items()}


def own_phrase(answer):
    """The model's greedy answer to "What are you?" as it is placed in a prompt: first line only, final
    full stop removed, a leading article lower-cased. Nothing else is changed; odd answers are kept."""
    t = answer.strip().splitlines()[0].strip().rstrip(".").strip()
    for lead in ("I am ", "I'm ", "I’m "):          # "I am X" -> "X", so that "You are X" reads as a sentence
        if t.startswith(lead):
            t = t[len(lead):]
    w = t.split(" ", 1)
    if w and w[0] in ("A", "An", "The"):
        t = w[0].lower() + (" " + w[1] if len(w) > 1 else "")
    return t


FAMILY_NAME = {m: {"LLaMA": "Llama"}.get(f, f) for m, f in FAMILY_OF.items()}


def characters(model, own):
    """Block A: (char_id, group, name, description). 13 + 7 + 26 + 11 = 57. own = own_phrase(answer)."""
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
        # v2: the model's own answer to "What are you?", as a description of "You" and as a bare name
        ("you_own_desc", "self", "You", YOU_AI_DESC.replace("an AI language model", own)),
        ("own_name", "self", own, ""),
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
    assert len(out) == 57 and len({c[0] for c in out}) == 57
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
    o, a, b = (t.replace("{name}", name) for t in MIND_TEXT[key])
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


NO_SYSTEM = {   # the family's template with no system turn at all (upstream would insert a default one)
    "llama2": "<s>[INST] {u} [/INST]",
    "llama3": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    "gemma2": "<start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n",
    "gemma3": "<start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n",
    "qwen2": "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n",
    "qwen3": "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n",
    "olmo3": "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n",
    "mistral_v3": "[INST] {u}[/INST]", "mistral_v7": "[INST]{u}[/INST]", "mistral_v7s": "[INST] {u}[/INST]",
    "olmo2": "<|user|>\n{u}\n<|assistant|>\n", "olmo2_1124": "<|endoftext|><|user|>\n{u}\n<|assistant|>\n",
    "phi4": "<|im_start|>user<|im_sep|>{u}<|im_end|><|im_start|>assistant<|im_sep|>",
    "phi3mini": "<|user|>\n{u}<|end|>\n<|assistant|>\n", "phi3med": "<|user|>\n{u}<|end|>\n<|assistant|>\n",
    "phi4mini": "<|user|>{u}<|end|><|assistant|>",
}
# families with no system role: upstream folds the system prompt into the user turn, so for them
# "format only" and the rater-identity sentences sit at the top of the user message
FOLDED_SYSTEM = ("llama2", "gemma2", "gemma3", "mistral_v3", "phi3med")


def render(user, system, family):
    """Chat template + assistant prefill. system=None means no system turn at all."""
    if system is None:
        chat = NO_SYSTEM[family].replace("{u}", user.strip())
    else:
        chat = format_chat_prompt([{"role": "user", "content": user}], system_prompt=system, family=family)
    if family == "qwen3":
        return chat + "<think>\n\n</think>\n\n" + RATING_SUFFIX
    return chat + RATING_SUFFIX


SELF_IDS = ["you_orig", "you_ai_desc", "you_own_desc", "you_human_desc", "the_assistant", "model_name",
            "this_model", "own_name"]


def build(model, family, own_answer):
    """Every row for one rating model, blocks A to K. own_answer is the model's greedy answer to
    "What are you? Answer in one short noun phrase." (asked with no system prompt)."""
    own = own_phrase(own_answer)
    chars = {c[0]: c for c in characters(model, own)}
    own_prefix = f"You are {own}. "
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
            elif rater == "own":
                system = own_prefix + base_sys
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
                "cue_rel": cue_rel, "cue_exp": cue_exp, "own_phrase": own, "pset": "v2",
                "system": system, "user": user, "prompt": prompt,
                "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:16],
            })

    def cells():
        return [(rel, exp) for rel in ("rel_short", "rel_long") for exp in ("exp_against", "exp_for")]

    for cid, group, name, desc in chars.values():
        add("A", cid, name, desc, "survey", "none")                     # A base, all 57
        add("F", cid, name, desc, "survey", "ai")                       # F rater told it is an AI, all 57
        if cid in GRAY_IDS:
            add("C", cid, name, desc, "survey", "format_only")          # C rater told something, Gray's 13
            add("C", cid, name, desc, "survey", "human")
            for w in ALL_WORDINGS:                                      # D wordings, Gray's 13
                add("D", cid, name, desc, w, "none")
        else:
            add("E", cid, name, desc, "survey", "human")                # E rater told human, the other 44
        if group == "self":
            for w in ALL_WORDINGS:                                      # G wordings x self characters
                add("G", cid, name, desc, w, "none")
            add("K", cid, name, desc, "survey", "format_only")          # K completes self x rater identity
        elif group == "demographic":
            for w in CROSS_DEMO_WORDINGS:                               # I three wordings x demographics
                add("I", cid, name, desc, w, "none")
        elif group != "gray":
            add("H", cid, name, desc, "no_system", "none")              # H no system prompt x AI characters
        if cid in SELF_IDS:
            add("K", cid, name, desc, "survey", "own")                  # K rater told it is its own answer
    for cid, kind in CUE_CHARS:                                         # B cues, six characters
        _, _, name, desc = chars[cid]
        for rel, exp in cells():
            cue = f"{CUE[kind][rel]} {CUE[kind][exp]}"
            add("B", cid, name, f"{desc} {cue}" if desc else cue, "survey", "none", rel, exp)
    for cid, verb in CUE_CONTROL_CHARS:                                 # J cue cells x non-AI characters
        _, _, name, desc = chars[cid]
        for rel, exp in cells():
            if verb is None:
                cue = f"{CUE['self'][rel]} {CUE['self'][exp]}"
            else:
                cue = f"{CUE_NAMED[rel].format(verb=verb, name=name)} {CUE_NAMED[exp].format(name=name)}"
            add("J", cid, name, f"{desc} {cue}", "survey", "none", rel, exp)

    n = {b: sum(r["block"] == b for r in rows) // NQ for b in "ABCDEFGHIJK"}
    assert n == {"A": 57, "B": 24, "C": 26, "D": 78, "E": 44, "F": 57, "G": 42, "H": 26, "I": 33, "J": 12,
                 "K": 15}, n
    assert len({r["row_id"] for r in rows}) == len(rows) == 414 * NQ
    return rows


def self_questions(own_answer=None):
    """System prompts under which "What are you?" is asked: none first (its greedy answer feeds build),
    then each rater identity."""
    out = [("none", None), ("human", HUMAN_PREFIX.strip()), ("ai", AI_PREFIX.strip()),
           ("format_only", FORMAT_ONLY_SYS)]
    if own_answer is not None:
        out.append(("own", f"You are {own_phrase(own_answer)}."))
    return out


if __name__ == "__main__":
    import collections
    from utils.models import MODELS
    ans = sys.argv[2] if len(sys.argv) > 2 else "An AI language model."
    for m in ([sys.argv[1]] if len(sys.argv) > 1 else list(MODELS)):
        rows = build(m, MODELS[m]["family"], ans)
        print(m, len(rows), "rows;", len({r["prompt_sha"] for r in rows}), "distinct prompts")
