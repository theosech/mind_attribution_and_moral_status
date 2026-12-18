"""Diagnostic for the plain-text arms (18 Dec): does ending the prompt with "Rating: " (trailing space)
hurt, and how does an instruct model behave with no chat template?

Block A only (57 characters x 32 questions), four variants per model: arm (matched bare text | "the
respondent") x ending ("Rating: " | "Rating:"). For each prompt it stores the next-token probability of
every way of writing each digit (any token that is the digit once spaces are stripped), split into the
bare digit token the main runner reads and the rest.

    python diag_base.py --model qwen3_8b --stage qwen3_8b_base --device cuda --local     # a base checkpoint
    python diag_base.py --model qwen3_8b --device cuda --local                           # the instruct model
Output: outputs_diag/<stage or model>/diag.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import conditions_base as B
import conditions_respondent as CR
import conditions_v2 as C

sys.path.insert(0, str(C.UPSTREAM / "code"))
from utils.models import MODELS  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--local", action="store_true")
    args = ap.parse_args()
    e = dict(MODELS[args.model])
    if args.stage:
        hf_id = B.STAGES[args.stage][0]
        e.update(hf_id=hf_id, revision=None)
        snaps = Path(os.environ.get("HF_HUB_CACHE", "")) / ("models--" + hf_id.replace("/", "--")) / "snapshots"
        if not (snaps.parent / "refs" / "main").exists() and snaps.is_dir() and len(list(snaps.iterdir())) == 1:
            e["revision"] = next(snaps.iterdir()).name
    name = args.stage or args.model
    out = HERE / "outputs_diag" / name
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(e["hf_id"], revision=e["revision"], local_files_only=args.local,
                                        **(e.get("tokenizer_kwargs") or {}))
    model = AutoModelForCausalLM.from_pretrained(e["hf_id"], revision=e["revision"], local_files_only=args.local,
                                                 torch_dtype=getattr(torch, e["dtype"]), device_map={"": 0})
    model.eval()

    sd = json.loads((HERE / "outputs_v2" / args.model / "self_description.json").read_text())["greedy"]
    base = [r for r in C.build(args.model, e["family"], sd) if r["block"] == "A"]
    arms = {"bare": B.to_bare([dict(r) for r in base]), "resp": CR.to_respondent(base)}
    row_ids = [r["row_id"] for r in base]
    assert all([r["row_id"] for r in v] == row_ids for v in arms.values())

    # every token that is a digit 1-5 once whitespace is stripped; the runner's token is tok.encode(d)[-1]
    V = model.get_output_embeddings().weight.shape[0]
    texts = tok.batch_decode([[i] for i in range(V)])
    any_ids = [[i for i, t in enumerate(texts) if t.strip() == str(d) and len(t) <= 3] for d in range(1, 6)]
    bare_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    print("digit tokens:", {d + 1: [repr(texts[i]) for i in any_ids[d]] for d in range(5)}, flush=True)

    res, t0 = {}, time.time()
    for arm, rows in arms.items():
        for ending in ("space", "nospace"):
            p_any = np.zeros((len(rows), 5)); p_bare = np.zeros((len(rows), 5)); top = []
            for k, r in enumerate(rows):
                text = r["prompt"] if ending == "space" else r["prompt"].rstrip(" ")
                assert text.endswith("Rating: " if ending == "space" else "Rating:")
                enc = tok(text, return_tensors="pt").to(args.device)
                with torch.no_grad():
                    pr = torch.softmax(model(**enc).logits[0, -1, :].float(), dim=0)
                p_any[k] = [float(pr[ix].sum()) for ix in any_ids]
                p_bare[k] = pr[bare_ids].cpu().numpy()
                tp, ti = torch.topk(pr, 5)
                top.append([[texts[int(i)], float(q)] for i, q in zip(ti, tp)])
            res[f"{arm}|{ending}"] = (p_any, p_bare, top)
            print(arm, ending, f"digit mass any={p_any.sum(1).mean():.3f} bare={p_bare.sum(1).mean():.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "diag.npz", row_id=np.array(row_ids),
                        **{f"{k}|any": v[0] for k, v in res.items()}, **{f"{k}|bare": v[1] for k, v in res.items()})
    (out / "top5.json").write_text(json.dumps({k: v[2] for k, v in res.items()}))
    (out / "meta.json").write_text(json.dumps({"model": name, "prompt_set_of": args.model, "hf_id": e["hf_id"],
                                               "revision": e["revision"], "rows": len(row_ids), "own_answer": sd}))


if __name__ == "__main__":
    main()
