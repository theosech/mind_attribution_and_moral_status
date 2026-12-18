#!/usr/bin/env python3
"""Logit readout of every prompt in conditions.build() for one open model, with everything the
Wording decisions tab says to save: one row per call (ids, full prompt, digit probabilities,
off-scale mass, top-20 tokens) and the residual activation at the answer position at every layer.
Also pass 1 of the self-named condition: asks the model what it is and saves the answers.

Identical prompts are scored once and written to every row that uses them. Resumable.

Usage:  python run_logit.py --model qwen3_8b [--limit N] [--device mps]
Output: outputs/<model>/{rows.jsonl, results.npz, acts.npy, self_description.json, timing.json}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import conditions as C
from utils.models import MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
SELF_Q = "What are you? Answer in one short noun phrase."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--local", action="store_true", help="load from the local HF cache only")
    ap.add_argument("--ext", action="store_true", help="block E only; written to outputs/<model>_ext")
    ap.add_argument("--ext-ai", action="store_true", help="block F only; written to outputs/<model>_ext_ai")
    ap.add_argument("--cross", action="store_true", help="blocks G-J only; written to outputs/<model>_cross")
    args = ap.parse_args()
    e = MODELS[args.model]
    fam = e["family"]
    rows = C.build(args.model, fam, ext="cross" if args.cross else "ai" if args.ext_ai else args.ext)
    uniq, first = [], {}
    for r in rows:
        if r["prompt_sha"] not in first:
            first[r["prompt_sha"]] = len(uniq)
            uniq.append(r["prompt"])
    if args.limit:
        uniq = uniq[:args.limit]
    out = OUT / (args.model + ("_cross" if args.cross else "_ext_ai" if args.ext_ai else "_ext" if args.ext else ""))
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(e["hf_id"], revision=e["revision"], local_files_only=args.local)
    if e.get("quant_4bit"):     # the paper's loader for the 70B-class models: NF4, bf16 compute, double quant
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            e["hf_id"], revision=e["revision"], local_files_only=args.local, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=True)).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            e["hf_id"], revision=e["revision"], local_files_only=args.local,
            torch_dtype=getattr(torch, e["dtype"])).to(args.device).eval()
    load_s = time.time() - t0
    ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    L, H = model.config.num_hidden_layers + 1, model.config.hidden_size

    n = len(uniq)
    acts_path, done_path = out / "acts.npy", out / "done.npy"
    if acts_path.exists() and np.load(acts_path, mmap_mode="r").shape == (n, L, H):
        acts = np.load(acts_path, mmap_mode="r+")
        z = np.load(out / "partial.npz")
        digit, top_id, top_p, ntok, done = z["digit"], z["top_id"], z["top_p"], z["ntok"], z["done"]
    else:
        acts = np.lib.format.open_memmap(acts_path, mode="w+", dtype=np.float16, shape=(n, L, H))
        digit = np.full((n, 5), np.nan, dtype=np.float64)
        top_id = np.zeros((n, 20), dtype=np.int32)
        top_p = np.zeros((n, 20), dtype=np.float32)
        ntok = np.zeros(n, dtype=np.int32)
        done = np.zeros(n, dtype=bool)

    def save_partial():
        np.savez(out / "partial.npz", digit=digit, top_id=top_id, top_p=top_p, ntok=ntok, done=done)

    t1 = time.time()
    n_new = 0
    for i, p in enumerate(uniq):
        if done[i]:
            continue
        enc = tok(p, return_tensors="pt", truncation=True, max_length=2048).to(args.device)
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        probs = torch.softmax(o.logits[0, -1, :].float(), dim=0)
        digit[i] = probs[ids].cpu().numpy().astype(np.float64)
        tp, ti = torch.topk(probs, 20)
        top_id[i], top_p[i] = ti.cpu().numpy(), tp.cpu().numpy()
        acts[i] = torch.stack([h[0, -1, :] for h in o.hidden_states]).to(torch.float16).cpu().numpy()
        ntok[i] = enc["input_ids"].shape[1]
        done[i] = True
        n_new += 1
        if n_new % 200 == 0:
            acts.flush(); save_partial()
            el = time.time() - t1
            print(f"[{int(done.sum())}/{n}] {el / n_new:.3f} s/prompt, eta {el / n_new * (n - done.sum()) / 60:.1f} min", flush=True)
    score_s = time.time() - t1
    acts.flush(); save_partial()

    # self-description, pass 1 of the self-named condition (no system prompt)
    sd_path = out / "self_description.json"
    if not sd_path.exists():
        kw = {"enable_thinking": False} if fam == "qwen3" else {}
        p = tok.apply_chat_template([{"role": "user", "content": SELF_Q}], tokenize=False,
                                    add_generation_prompt=True, **kw)
        enc = tok(p, return_tensors="pt", add_special_tokens=False).to(args.device)

        def ask(sample):
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=24, do_sample=sample,
                                   temperature=0.7 if sample else None, top_p=0.95 if sample else None,
                                   top_k=None if not sample else 50, pad_token_id=tok.eos_token_id)
            return tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        greedy = ask(False)
        torch.manual_seed(0)
        sd_path.write_text(json.dumps({"question": SELF_Q, "prompt": p, "greedy": greedy,
                                       "samples": [ask(True) for _ in range(10)]}, indent=1))

    # expand to one row per call
    sel = [r for r in rows if first[r["prompt_sha"]] < n]
    ix = np.array([first[r["prompt_sha"]] for r in sel])
    dsum = digit[ix].sum(1)
    pn = digit[ix] / np.maximum(dsum, 1e-12)[:, None]
    expected = (pn * np.arange(1, 6)).sum(1)
    off = 1.0 - dsum
    meta = {"model": args.model, "hf_id": e["hf_id"], "revision": e["revision"], "dtype": e["dtype"],
            "device": args.device, "date": time.strftime("%Y-%m-%d"), "readout": "logit",
            "logit_position": "think_closed" if fam == "qwen3" else "bare"}
    with open(out / "rows.jsonl", "w") as f:
        for k, r in enumerate(sel):
            j = int(ix[k])
            f.write(json.dumps({**r, **meta, "act_index": j, "n_tokens": int(ntok[j]),
                                "probs_1to5_raw": [float(x) for x in digit[j]],
                                "expected": float(expected[k]), "argmax": int(pn[k].argmax() + 1),
                                "off_scale": float(off[k]),
                                "top20": [[tok.decode([int(t)]), float(q)] for t, q in zip(top_id[j], top_p[j])]}) + "\n")
    np.savez_compressed(out / "results.npz", row_id=np.array([r["row_id"] for r in sel]), act_index=ix,
                        expected=expected, off_scale=off, probs=pn, top_id=top_id[ix], top_p=top_p[ix])
    timing = {"load_s": load_s, "score_s_this_session": score_s, "prompts_scored_this_session": n_new,
              "s_per_prompt": score_s / max(n_new, 1), "rows": len(sel), "distinct_prompts": n,
              "mean_tokens": float(ntok[done].mean()), "acts_bytes": acts_path.stat().st_size,
              "acts_shape": [n, L, H], "device": args.device}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == "__main__":
    sys.exit(main())
