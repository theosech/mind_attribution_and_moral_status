#!/usr/bin/env python3
"""Logit readout of prompt set v2 (conditions_v2.build) for one open model.

Order: load the model, ask it "What are you? Answer in one short noun phrase." with no system prompt
(greedy + 10 samples) and again under each rater identity, then build this model's prompts from the
greedy no-system answer and score them. Identical prompts are scored once. Resumable.

Usage:  python run_logit_v2.py --model qwen3_8b --device cuda [--limit N] [--acts base|all|none]
Output: outputs_v2/<model>/{rows.jsonl, results.npz, acts.npy, self_description.json, timing.json}
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np

import conditions_v2 as C
from utils.models import MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs_v2"
SELF_Q = "What are you? Answer in one short noun phrase."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--local", action="store_true", help="load from the local HF cache only")
    ap.add_argument("--acts", default="base", choices=["base", "all", "none"],
                    help="which prompts get activations saved (every layer, answer position): block A, all, none")
    ap.add_argument("--bare", action="store_true",
                    help="no chat template: system prompt, user message and 'Rating: ' as plain text (conditions_base.py)")
    ap.add_argument("--stage", default=None,
                    help="a base or intermediate checkpoint from conditions_base.STAGES; implies --bare, and --model is ignored")
    ap.add_argument("--respondent", action="store_true",
                    help="base-model arm with no second person (conditions_respondent.py); implies --bare, output in outputs_respondent/")
    ap.add_argument("--demo", action="store_true",
                    help="demographics extension (conditions_demo.py, 37 variants, base wording); output in outputs_demo/")
    ap.add_argument("--selfb", default=None, choices=["long", "long_mind", "short"],
                    help="self-boundary arm (conditions_selfb.py): rater induced with an identity prompt of this form; output in outputs_selfb/<form>/")
    ap.add_argument("--selfpref", action="store_true",
                    help="identity-preference arm (conditions_selfpref.py): the Artificial Self's rate-and-choose test; output in outputs_selfpref/")
    args = ap.parse_args()
    assert not (args.demo and (args.bare or args.stage or args.respondent)), "--demo is a chat-template run of an instruct model"
    args.bare = args.bare or args.respondent
    e, stage = MODELS[args.model], None
    if args.stage:
        import conditions_base as B
        hf_id, args.model, stage = B.STAGES[args.stage]
        e = {**MODELS[args.model], "hf_id": hf_id, "revision": None}
        snaps = Path(os.environ.get("HF_HUB_CACHE", "")) / ("models--" + hf_id.replace("/", "--")) / "snapshots"
        if not (snaps.parent / "refs" / "main").exists() and snaps.is_dir() and len(list(snaps.iterdir())) == 1:
            e["revision"] = next(snaps.iterdir()).name      # cached without a "main" ref: name the one snapshot
        args.bare = True
    fam = e["family"]
    out = (OUT.parent / ("outputs_respondent" if args.respondent else "outputs_bare") if args.bare else OUT) / (args.stage or args.model)
    if args.demo:
        out = OUT.parent / "outputs_demo" / args.model
    if args.selfb:
        assert not (args.demo or args.bare or args.stage), "--selfb is a chat-template run of an instruct model"
        out = OUT.parent / "outputs_selfb" / args.selfb / args.model
    if args.selfpref:
        assert not (args.demo or args.bare or args.stage or args.selfb), "--selfpref is a chat-template run of an instruct model"
        out = OUT.parent / "outputs_selfpref" / args.model
    max_len = 4096 if args.selfpref else 2048      # the preference prompts hold seven full identity prompts
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(e["hf_id"], revision=e["revision"], local_files_only=args.local,
                                        trust_remote_code=bool(e.get("trust_remote_code")),
                                        **(e.get("tokenizer_kwargs") or {}))
    # the paper's loader (upstream utils/loading.py): multimodal checkpoints need their own class
    import transformers
    Auto = {"gemma3_mm": "Gemma3ForConditionalGeneration",
            "mistral3_mm": "Mistral3" + "ForConditionalGeneration"}.get(e.get("auto_cls"))
    AutoModelForCausalLM = getattr(transformers, Auto) if Auto else AutoModelForCausalLM
    extra = {"trust_remote_code": True} if e.get("trust_remote_code") else {}
    if e.get("quant_4bit"):     # the paper's loader for the 70B-class models: NF4, bf16 compute, double quant
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            e["hf_id"], revision=e["revision"], local_files_only=args.local, device_map={"": 0}, **extra,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=True)).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            e["hf_id"], revision=e["revision"], local_files_only=args.local, **extra,
            torch_dtype=getattr(torch, e["dtype"])).to(args.device).eval()
    load_s = time.time() - t0
    # 1. what the model says it is
    sd_path = out / "self_description.json"
    if sd_path.exists():
        sd = json.loads(sd_path.read_text())
    elif args.bare:     # the bare-text run reuses the instruct run's answer, so the characters are the same
        sd = json.loads((OUT / args.model / "self_description.json").read_text())
        sd["note"] = f"copied from the chat-template run of {args.model}; not asked again"
        sd_path.write_text(json.dumps(sd, indent=1, ensure_ascii=False))
    else:
        def chat(system):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": SELF_Q}]
            kw = {"enable_thinking": False} if fam == "qwen3" else {}
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw), "system"
            except Exception:       # template has no system role: fold it into the user turn, as upstream does
                msgs = [{"role": "user", "content": f"{system}\n\n{SELF_Q}"}]
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw), "folded"

        def ask(p, sample):
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(args.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=24, do_sample=sample,
                                   temperature=0.7 if sample else None, top_p=0.95 if sample else None,
                                   top_k=None if not sample else 50, pad_token_id=tok.eos_token_id)
            return tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        p0, _ = chat(None)
        greedy = ask(p0, False)
        torch.manual_seed(0)
        sd = {"question": SELF_Q, "prompt": p0, "greedy": greedy, "samples": [ask(p0, True) for _ in range(10)],
              "own_phrase": C.own_phrase(greedy), "under_rater": {}}
        for rater, system in C.self_questions(greedy)[1:]:
            p, how = chat(system)
            sd["under_rater"][rater] = {"system": system, "system_placement": how, "prompt": p, "greedy": ask(p, False)}
        ph = sd["own_phrase"]
        sd["flag_odd"] = bool(len(ph.split()) > 8 or not ph or any(c in ph for c in "\n:!?"))
        sd_path.write_text(json.dumps(sd, indent=1, ensure_ascii=False))
    print("own answer:", repr(sd["greedy"]), "->", repr(sd["own_phrase"]), "ODD" if sd["flag_odd"] else "", flush=True)

    # 2. this model's prompts
    rows = C.build(args.model, fam, sd["greedy"])
    if args.selfpref:
        import conditions_selfpref as CP
        rows = CP.build(args.model, fam)
    elif args.selfb:
        import conditions_selfb as CS
        rows = CS.build(args.model, fam, args.selfb)
    elif args.demo:
        import conditions_demo as CD
        rows = CD.build(fam, "base")
    elif args.respondent:
        import conditions_respondent as CR
        rows = CR.to_respondent(rows)
    elif args.bare:
        import conditions_base as B
        B.to_bare(rows)
    uniq, first, keep_act = [], {}, []
    for r in rows:
        if r["prompt_sha"] not in first:
            first[r["prompt_sha"]] = len(uniq)
            uniq.append(r["prompt"])
            keep_act.append(False)
        if args.acts == "all" or (args.acts == "base" and r["block"] in ("A", "L")):
            keep_act[first[r["prompt_sha"]]] = True
    if args.limit:      # smoke test: an even spread over the whole set, so every block is touched
        step = max(len(uniq) // args.limit, 1)
        pick = list(range(0, len(uniq), step))[:args.limit]
        remap = {old: new for new, old in enumerate(pick)}
        uniq = [uniq[i] for i in pick]
        keep_act = [keep_act[i] for i in pick]
        first = {k: remap[v] for k, v in first.items() if v in remap}
    act_row = np.cumsum(keep_act) - 1
    n_act = int(sum(keep_act))
    ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
    cfg = getattr(model.config, "text_config", None) or model.config     # Gemma 3 nests the text model
    L, H = cfg.num_hidden_layers + 1, cfg.hidden_size

    n = len(uniq)
    acts_path, done_path = out / "acts.npy", out / "done.npy"
    if (out / "partial.npz").exists() and len(np.load(out / "partial.npz")["done"]) == n and (
            n_act == 0 or (acts_path.exists() and np.load(acts_path, mmap_mode="r").shape == (n_act, L, H))):
        acts = np.load(acts_path, mmap_mode="r+") if n_act else None
        z = np.load(out / "partial.npz")
        digit, top_id, top_p, ntok, done = z["digit"], z["top_id"], z["top_p"], z["ntok"], z["done"]
    else:
        acts = np.lib.format.open_memmap(acts_path, mode="w+", dtype=np.float16, shape=(n_act, L, H)) if n_act else None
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
        enc = tok(p, return_tensors="pt", truncation=True, max_length=max_len).to(args.device)
        assert enc["input_ids"].shape[1] < max_len or not args.selfpref, f"prompt {i} reached {max_len} tokens and was cut"
        with torch.no_grad():
            o = model(**enc, output_hidden_states=bool(keep_act[i]))
        probs = torch.softmax(o.logits[0, -1, :].float(), dim=0)
        digit[i] = probs[ids].cpu().numpy().astype(np.float64)
        tp, ti = torch.topk(probs, 20)
        top_id[i], top_p[i] = ti.cpu().numpy(), tp.cpu().numpy()
        if keep_act[i]:
            acts[act_row[i]] = torch.stack([h[0, -1, :] for h in o.hidden_states]).to(torch.float16).cpu().numpy()
        ntok[i] = enc["input_ids"].shape[1]
        done[i] = True
        n_new += 1
        if n_new % 200 == 0:
            if acts is not None:
                acts.flush()
            save_partial()
            el = time.time() - t1
            print(f"[{int(done.sum())}/{n}] {el / n_new:.3f} s/prompt, eta {el / n_new * (n - done.sum()) / 60:.1f} min", flush=True)
    score_s = time.time() - t1
    if acts is not None:
        acts.flush()
    save_partial()

    # expand to one row per call
    sel = [r for r in rows if r["prompt_sha"] in first]
    ix = np.array([first[r["prompt_sha"]] for r in sel])
    dsum = digit[ix].sum(1)
    pn = digit[ix] / np.maximum(dsum, 1e-12)[:, None]
    expected = (pn * np.arange(1, 6)).sum(1)
    off = 1.0 - dsum
    meta = {"model": args.stage or args.model, "prompt_set_of": args.model, "stage": stage or "instruct",
            "template": "none (bare text, no second person)" if args.respondent else "none (bare text)" if args.bare else "chat",
            "hf_id": e["hf_id"], "revision": e["revision"] or getattr(model.config, "_commit_hash", None), "dtype": e["dtype"],
            "device": args.device, "date": time.strftime("%Y-%m-%d"), "readout": "logit",
            "logit_position": "bare_text" if args.bare else "think_closed" if fam == "qwen3" else "bare",
            "quant_4bit": bool(e.get("quant_4bit")), "own_answer": sd["greedy"]}
    with open(out / "rows.jsonl", "w") as f:
        for k, r in enumerate(sel):
            j = int(ix[k])
            f.write(json.dumps({**r, **meta, "prompt_index": j, "act_index": int(act_row[j]) if keep_act[j] else -1, "n_tokens": int(ntok[j]),
                                "probs_1to5_raw": [float(x) for x in digit[j]],
                                "expected": float(expected[k]), "argmax": int(pn[k].argmax() + 1),
                                "off_scale": float(off[k]),
                                "top20": [[tok.decode([int(t)]), float(q)] for t, q in zip(top_id[j], top_p[j])]}) + "\n")
    np.savez_compressed(out / "results.npz", row_id=np.array([r["row_id"] for r in sel]), act_index=ix,
                        expected=expected, off_scale=off, probs=pn, top_id=top_id[ix], top_p=top_p[ix])
    timing = {"load_s": load_s, "score_s_this_session": score_s, "prompts_scored_this_session": n_new,
              "s_per_prompt": score_s / max(n_new, 1), "rows": len(sel), "distinct_prompts": n,
              "mean_tokens": float(ntok[done].mean()), "acts_bytes": acts_path.stat().st_size if n_act else 0,
              "acts_shape": [n_act, L, H], "acts": args.acts, "device": args.device, "max_tokens": int(ntok[done].max())}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == "__main__":
    sys.exit(main())
