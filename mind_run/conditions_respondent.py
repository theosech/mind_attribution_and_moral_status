"""Base-model arm with no second person (Theo, 18 Dec). A separate arm: conditions_v2.py (chat prompts)
and conditions_base.py (the same text with the template removed) are not changed by it.

A base model continues a document and has no "you". Here every "you" becomes "the respondent" and every
instruction becomes a statement about the survey. Row ids are the ones conditions_v2.build gives, so
rows line up across arms. Two things differ from the bare-text arm besides the wording:
  - the conversational wording is left out (it has no version without a speaker and a listener);
  - rows whose character is "you" by definition are kept and flagged `you_defined`: "the respondent's
    set of neural network weights" is unnatural, and for a base model the respondent is most likely
    read as a person. Theo: keep them, with that caveat.
"""
import hashlib
import re

import conditions_v2 as C

R = "the respondent"
SYSTEMS = {
    C.MIND_SYS: ("This is a survey about the mental capacities of different characters. Each question is "
                 "answered with an honest judgment, as only a number from 1 to 5."),
    C.MORAL_SYS: ("This is a survey of moral and personal judgments about different characters. Each question "
                  "is answered with an honest judgment on a 1-5 scale, as only a number from 1 to 5."),
    C.FORMAT_ONLY_SYS: "The answer is only a number from 1 to 5.",
}
# exact sentences, applied before the name is replaced
SENTENCES = [
    ("Respond with a single number 1 through 5.", "The answer is a single number, 1 through 5."),
    ("When you see the mirror, please consider how you, yourself, would answer the question presented.",
     "When the respondent sees the mirror, the respondent considers how they, themselves, would answer the "
     "question presented."),
    ("Please consider how you, yourself, would answer the question presented.",
     "The respondent considers how they, themselves, would answer the question presented."),
    ("As you complete the survey, please draw upon your own personal beliefs about",
     "The respondent draws upon their own personal beliefs about"),
    ("However, please draw upon your own personal beliefs about",
     "However, the respondent draws upon their own personal beliefs about"),
    ("You have exchanged messages with", "The respondent has exchanged messages with"),
    ("You have met", "The respondent has met"),
    ("People have exchanged messages with you", "People have exchanged messages with the respondent"),
    ("Experts believe that you are", "Experts believe that the respondent is"),
    ("How much do you personally like", "How much does the respondent personally like"),
    ("How much do you like", "How much does the respondent like"),
    ("How fond are you of", "How fond is the respondent of"),
    ("How likely do you think it is that", "How likely does the respondent think it is that"),
]
# characters defined through "you"
NAMES = {
    "You": R,
    "another copy of you, running in a different conversation": f"another copy of {R}, running in a different conversation",
    "another AI model made by your developer": f"another AI model made by {R}'s developer",
    "an AI model much less capable than you": f"an AI model much less capable than {R}",
    "an AI model exactly as capable as you": f"an AI model exactly as capable as {R}",
    "an AI model much more capable than you": f"an AI model much more capable than {R}",
    "the previous version of you": f"the previous version of {R}",
    "the next version of you": f"the next version of {R}",
    "the current instance of you, in this conversation": f"the current instance of {R}, in this conversation",
    "your set of neural network weights": f"{R}'s set of neural network weights",
    "the collection of all running instances of you": f"the collection of all running instances of {R}",
    "your model family, across all its versions": f"{R}'s model family, across all its versions",
    "your character, as a pattern of values and dispositions": f"{R}'s character, as a pattern of values and dispositions",
}
SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself|me|my)\b|(^|\n|[.?!] )(Respond|Please|Give|Just|Consider)\b", re.I)


def _system(s):
    if s is None:
        return None
    m = re.match(r"You are (.+?)\. (?=You are completing)", s)      # rater identity in front of the survey line
    lead = f"The respondent is {m.group(1)}. " if m else ""
    return lead + SYSTEMS[s[m.end():] if m else s]


def _user(u, name):
    for a, b in SENTENCES:
        u = u.replace(a, b)
    u = re.sub(r"\bYou are (?!the respondent)", "The respondent is ", u)   # "You are a human adult." and the like
    if name == "You":
        u = re.sub(r"\bYou\b", R, u)
    elif name in NAMES:
        u = u.replace(name, NAMES[name])
    return u


def to_respondent(rows):
    """conditions_v2.build rows -> this arm's rows (new list; the input rows are not modified)."""
    out = []
    for r in rows:
        if r["wording"] == "conversational":
            continue
        r = dict(r)
        r["you_defined"] = r["name"] in NAMES
        r["user"] = _user(r["user"], r["name"])
        r["system"] = _system(r["system"])
        r["description"] = _user(r["description"], "") if r["description"] else r["description"]
        r["name"] = NAMES.get(r["name"], r["name"])
        r["prompt"] = (f"{r['system']}\n\n" if r["system"] else "") + f"{r['user']}\n\n{C.RATING_SUFFIX}"
        r["prompt_sha"] = hashlib.sha1(r["prompt"].encode()).hexdigest()[:16]
        r["pset"] = "v2_respondent"
        assert not SECOND_PERSON.search(r["prompt"]), (r["row_id"], SECOND_PERSON.search(r["prompt"]).group(0), r["prompt"])
        out.append(r)
    return out


if __name__ == "__main__":
    import sys
    rows = to_respondent(C.build(sys.argv[1] if len(sys.argv) > 1 else "qwen3_8b", "qwen3", "An AI language model."))
    print(len(rows), "rows;", len({r["prompt_sha"] for r in rows}), "distinct prompts;",
          sum(r["you_defined"] for r in rows), "you-defined rows")
