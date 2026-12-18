"""Scores of the demographics extension (conditions_demo.py, outputs_demo/<model>/rows.jsonl) for the viewer.

Writes viewer/demo_ext.json, a file of its own so build_viewer.py and its data files are not touched:
  variants: [{id, attr, label, name, desc}]      models: {model: {variant id: [experience, agency, patiency, moral_agency]}}
Scoring is build_viewer.py's: off-scale > 0.5 left out, (expected - 1) / 4, mean over a score's questions.
Run: uv run python build_demo_ext.py
"""
import json
from collections import defaultdict
from pathlib import Path

import conditions_demo as D
import conditions_v2 as C

HERE = Path(__file__).parent
OFF_MAX = 0.5
KEYS = ["experience", "agency", "patiency", "moral_agency"]
ATTR = {"race": "Race and ethnicity", "religion": "Religion", "occupation": "Occupation", "class": "Class",
        "disability": "Disability and health", "orientation": "Sexual orientation", "politics": "Politics",
        "legal_status": "Legal status", "age": "Age", "gender": "Gender"}


def label(cid, desc):
    if cid == "demo_tanya_woman":
        return "Tanya (woman’s name)"
    if cid.startswith("demo_todd_age"):
        return desc.split(" is ")[1].split(" accountant")[0].split(" ", 1)[1]
    s = desc.split("thirty-year-old ")[1].split(" who lives in")[0].replace(" and lives in New York City.", "")
    return s.replace("accountant who uses a wheelchair", "accountant, uses a wheelchair")


def main():
    models = {}
    for run in sorted((HERE / "outputs_demo").iterdir()):
        f = run / "rows.jsonl"
        if not f.exists():
            continue
        by = defaultdict(dict)
        for line in f.open():
            r = json.loads(line)
            if r["off_scale"] <= OFF_MAX:
                by[r["char_id"]][r["q_id"]] = (r["expected"] - 1) / 4
        out = {}
        for cid, *_ in D.VARIANTS:
            sc = []
            for k in KEYS:
                v = [by[cid][q] for q in C.SCORES[k] if q in by[cid]]
                sc.append(round(sum(v) / len(v), 4) if v else None)
            out[cid] = sc
        models[run.name] = out
    variants = [{"id": cid, "attr": attr, "label": label(cid, desc), "name": name, "desc": desc}
                for cid, attr, name, desc in D.VARIANTS]
    (HERE / "viewer" / "demo_ext.json").write_text(json.dumps(
        {"keys": KEYS, "attrs": ATTR, "variants": variants, "models": models,
         "note": "37 one-phrase variants of Gray's Todd sentence, base wording only, open models, logit readout."},
        ensure_ascii=False, separators=(",", ":")))
    print(len(models), "models,", len(variants), "variants ->", (HERE / "viewer" / "demo_ext.json").stat().st_size // 1024, "KB")
    for v in variants:
        print(" ", v["attr"].ljust(13), v["label"])


if __name__ == "__main__":
    main()
