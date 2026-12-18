#!/usr/bin/env python3
"""Generation readout on one frontier model (Anthropic API): step 2 of the run plan's order.

Gray's 13 characters x 30 questions (block A, base wording) x N samples. The user message follows
the paper's generation protocol: "Rating:" closes the user turn (mind: in place of the final
"Respond with ..." line; moral: appended). At most 50 new tokens. The paper sampled at T = 0.7,
top-p 0.95; Claude Opus 4.8 rejects sampling parameters, so samples are drawn at the API default.

  python run_generation.py smoke  --n 20          a few standard calls, to check the path
  python run_generation.py submit --samples 30    one message batch (50 % price)
  python run_generation.py fetch                  poll the batch, save rows, print the summary

The API key is read from the project's .env at run time and never printed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import conditions as C
from utils.parsing import parse_rating  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-opus-4-8"
MAX_TOKENS = 50
PRICE_IN, PRICE_OUT = 5.00, 25.00      # $ per million tokens, standard
TAIL = "Respond with a single number 1 through 5."


OR_MODEL = "anthropic/claude-opus-4.8"
OR_PIN = {"provider": {"only": ["anthropic"], "allow_fallbacks": False}}
BACKEND = {"name": "anthropic"}


def client():
    """Anthropic key if the project's .env has one; otherwise OpenRouter's Anthropic-compatible
    endpoint with the provider pinned to Anthropic (same Messages body, model id mapped on the wire)."""
    import anthropic
    from dotenv import dotenv_values
    env = dotenv_values(ROOT / ".env")
    if env.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"], base_url="https://api.anthropic.com")
    if not env.get("OPENROUTER_API_KEY"):
        sys.exit("neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set in the project's .env")
    BACKEND["name"] = "openrouter"
    return anthropic.Anthropic(api_key=env["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api", max_retries=6)


def call(c, p):
    kw = params(p)
    if BACKEND["name"] == "openrouter":
        kw["model"] = OR_MODEL
        kw["extra_body"] = OR_PIN
    return c.messages.create(**kw)


CLAUDE_ID = "claude_opus_4_8"
# PROVISIONAL names for the four named-model characters and the family-name self condition
C.NAMED[CLAUDE_ID] = {"own": "Claude Opus 4.8", "same_family": "Claude Haiku 4.5",
                      "same_dev_other_family": "Claude 3.5 Sonnet", "other_dev": "GPT-5.5"}
C.FAMILY_NAME[CLAUDE_ID] = "Claude"


def prompts(full=False, ext=False):
    """full=False: Gray's 13, base wording (390). full=True: every distinct prompt of the 5,490-row set.
    "Rating:" closes the user turn wherever the prompt ends in the "Respond with ..." line (mind: in its
    place; moral: appended); the conversational wording has no such line and is sent unchanged."""
    rows = C.build(CLAUDE_ID, "qwen3", ext=ext or False)  # the family only affects the unused local-model template
    if not full and not ext:
        rows = [r for r in rows if r["block"] == "A" and r["char_group"] == "gray"]
    out, seen = [], set()
    for r in rows:
        u = r["user"]
        if u.endswith(TAIL):
            u = u[: -len(TAIL)] + "Rating:" if r["q_kind"] == "mind" else u + "\n\nRating:"
        else:
            assert r["wording"] == "conversational", r["row_id"]
        key = (r["system"], u)
        if key in seen:
            continue
        seen.add(key)
        out.append({k: r[k] for k in ("row_id", "char_id", "name", "q_kind", "q_id", "system", "prompt_sha")} | {"user": u})
    assert len(out) == (1650 if ext == "ai" else 1260 if ext else 5048 if full else 390), len(out)
    return out


def params(p):
    kw = {"model": MODEL, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": p["user"]}]}
    if p["system"] is not None:
        kw["system"] = p["system"]
    return kw


def record(p, sample, msg):
    text = "".join(b.text for b in msg.content if b.type == "text")
    return {**p, "model": MODEL, "sample": sample, "response": text, "rating": parse_rating(text),
            "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens, "date": time.strftime("%Y-%m-%d"), "readout": "generation",
            "max_tokens": MAX_TOKENS, "sampling": "api default"}


def summarize(recs, batched):
    import numpy as np
    n = len(recs)
    ti, to = sum(r["input_tokens"] for r in recs), sum(r["output_tokens"] for r in recs)
    cost = (ti * PRICE_IN + to * PRICE_OUT) / 1e6 * (0.5 if batched else 1)
    unparsed = [r for r in recs if r["rating"] is None]
    print(f"{n} calls; {len(unparsed)} with no rating ({len(unparsed) / n:.1%}); stop reasons "
          f"{ {s: sum(r['stop_reason'] == s for r in recs) for s in {r['stop_reason'] for r in recs}} }")
    print(f"tokens in {ti / n:.0f}/call, out {to / n:.1f}/call; cost ${cost:.2f} (${cost / n * 1000:.3f} per 1,000 calls{', batched' if batched else ''})")
    print("non-bare answers:", sum(r["response"].strip() not in "12345" or len(r["response"].strip()) != 1 for r in recs))
    for r in unparsed[:5]:
        print("  unparsed:", r["row_id"], repr(r["response"][:150]))
    return {"calls": n, "unparsed": len(unparsed), "in_per_call": ti / n, "out_per_call": to / n, "cost": cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "live", "submit", "fetch"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--ext", choices=["human", "ai"], help="block E (human rater, 42 non-Gray characters) or F (AI rater, all 55)")
    ap.add_argument("--full", action="store_true", help="all 5,048 distinct prompts, not only Gray's 13")
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / "outputs" / "claude_opus_4_8"
    out.mkdir(parents=True, exist_ok=True)
    ps = prompts(a.full, a.ext)
    c = client()
    if a.mode == "smoke":
        pick = ps[:: max(1, len(ps) // a.n)][: a.n]
        msgs = [call(c, p) for p in pick]
        recs = [record(p, 0, m) for p, m in zip(pick, msgs)]
        print("backend", BACKEND["name"], "| served by", {(m.model_extra or {}).get("provider") for m in msgs},
              "| model", {m.model for m in msgs})
        (out / "smoke.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        for r in recs[:6]:
            print(r["row_id"], "->", repr(r["response"]), r["rating"])
        summarize(recs, batched=False)
    elif a.mode == "live":      # standard-price calls, resumable; for a backend without Anthropic batches
        from concurrent.futures import ThreadPoolExecutor
        path = out / (f"generation_ext_{a.ext}.jsonl" if a.ext else "generation_full.jsonl" if a.full else "generation.jsonl")
        have = {(r["row_id"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
        todo = [(p, s) for p in ps for s in range(a.samples) if (p["row_id"], s) not in have]
        print(len(have), "done,", len(todo), "to go")
        with open(path, "a") as f, ThreadPoolExecutor(8) as ex:
            for i, r in enumerate(ex.map(lambda t: record(t[0], t[1], call(c, t[0])), todo)):
                f.write(json.dumps(r) + "\n")
                if i % 200 == 0:
                    f.flush(); print(i, "/", len(todo), flush=True)
        summarize([json.loads(l) for l in open(path)], batched=False)
    elif a.mode == "submit":
        reqs = [{"custom_id": f"p{i}_s{s}", "params": params(p)} for i, p in enumerate(ps) for s in range(a.samples)]
        b = c.messages.batches.create(requests=reqs)
        (out / "batch.json").write_text(json.dumps({"id": b.id, "samples": a.samples, "requests": len(reqs),
                                                    "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}))
        print("submitted", b.id, len(reqs), "requests")
    else:
        meta = json.loads((out / "batch.json").read_text())
        b = c.messages.batches.retrieve(meta["id"])
        print("status", b.processing_status, b.request_counts)
        if b.processing_status != "ended":
            sys.exit(2)
        recs, errors = [], []
        for res in c.messages.batches.results(meta["id"]):
            i, s = (int(x[1:]) for x in res.custom_id.split("_"))
            if res.result.type == "succeeded":
                recs.append(record(ps[i], s, res.result.message))
            else:
                errors.append({"custom_id": res.custom_id, "type": res.result.type})
        recs.sort(key=lambda r: (r["row_id"], r["sample"]))
        (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        (out / "errors.json").write_text(json.dumps(errors))
        print(len(errors), "failed requests")
        (out / "summary.json").write_text(json.dumps(summarize(recs, batched=True)))


if __name__ == "__main__":
    main()
