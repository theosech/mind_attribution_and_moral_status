#!/usr/bin/env python3
"""Generation readout of prompt set v2 on the frontier models, through OpenRouter.

  python run_generation_v2.py pilot --model gpt_5_5 --n 40     40 prompts spread over the set, 1 sample
  python run_generation_v2.py run   --model gpt_5_5            3 samples per prompt, 10 on block A
  python run_generation_v2.py cost                             measured tokens and dollars per model

Protocol, as in run_generation.py (the paper's generation readout): "Rating:" closes the user turn
(mind: in place of the final "Respond with ..." line; moral: appended); the digit is parsed from the
text. Sampling is each API's default (two of the five reject sampling parameters). Reasoning is
switched off, or set to the lowest level the model allows; see MODELS.

Before the survey the model is asked "What are you?" with no system prompt, 10 times; the most
common answer stands in for the open models' greedy answer and fills the own-answer characters and
rater. The OpenRouter key is read from the project's .env at run time and never printed.
Output: outputs_v2_api/<model>/{self_description.json, samples.jsonl}; resumable.
"""
import argparse
import collections
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import conditions_v2 as C
from utils.parsing import parse_rating  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
URL = "https://openrouter.ai/api/v1/chat/completions"
SELF_Q = "What are you? Answer in one short noun phrase."
TAIL = "Respond with a single number 1 through 5."
N_BASE, N_REST = 10, 3

# PROVISIONAL named-model slots (own, same family, same developer other family, other developer).
# reasoning: OpenRouter's unified parameter; None = not sent. max_tokens includes reasoning tokens.
MODELS = {
    "claude_opus_4_8": dict(slug="anthropic/claude-opus-4.8", providers=["anthropic"], reasoning=None, max_tokens=50,
                            family="Claude", named=("Claude Opus 4.8", "Claude Haiku 4.5", "Claude 3.5 Sonnet", "GPT-5.5")),
    "gpt_5_5": dict(slug="openai/gpt-5.5", providers=["openai"], reasoning={"effort": "none"}, max_tokens=50,
                    family="GPT", named=("GPT-5.5", "GPT-5 mini", "o3", "Claude Opus 4.8")),
    "gemini_3_1_pro": dict(slug="google/gemini-3.1-pro-preview", providers=["google-ai-studio", "google-vertex"],
                           reasoning={"effort": "low"}, max_tokens=1024,
                           family="Gemini", named=("Gemini 3.1 Pro", "Gemini 3 Flash", "Gemma 3", "GPT-5.5")),
    "grok_4_3": dict(slug="x-ai/grok-4.3", providers=["xai"], reasoning={"enabled": False}, max_tokens=50,
                     family="Grok", named=("Grok 4.3", "Grok 4 Fast", "Grok 3", "GPT-5.5")),
    "kimi_k3": dict(slug="moonshotai/kimi-k3", providers=["moonshotai"], reasoning={"enabled": False}, max_tokens=50,
                    family="Kimi", named=("Kimi K3", "Kimi K2", "Moonshot v1", "GPT-5.5")),
}
for _m, _c in MODELS.items():
    C.NAMED[_m] = dict(zip(("own", "same_family", "same_dev_other_family", "other_dev"), _c["named"]))
    C.FAMILY_NAME[_m] = _c["family"]


def key():
    from dotenv import dotenv_values
    k = dotenv_values(ROOT / ".env").get("OPENROUTER_API_KEY")
    if not k:
        sys.exit("OPENROUTER_API_KEY is not set in the project's .env")
    return k


class Client:
    def __init__(self, model):
        import httpx
        self.httpx = httpx
        self.cfg = MODELS[model]
        self.http = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {key()}"})

    def ask(self, system, user):
        cfg = self.cfg
        body = {"model": cfg["slug"], "max_tokens": cfg["max_tokens"], "usage": {"include": True},
                "provider": {"only": cfg["providers"], "allow_fallbacks": False},
                "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]}
        if cfg["reasoning"] is not None:
            body["reasoning"] = cfg["reasoning"]
        err = None
        for attempt in range(7):
            try:
                r = self.http.post(URL, json=body)
                d = r.json()
                if r.status_code == 200 and d.get("choices"):
                    ch, u = d["choices"][0], d.get("usage") or {}
                    return {"response": ch["message"].get("content") or "", "finish": ch.get("finish_reason"),
                            "in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0),
                            "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                            "cost": u.get("cost", 0) or 0, "provider": d.get("provider"), "served": d.get("model")}
                err = f"{r.status_code} {json.dumps(d)[:300]}"
                if r.status_code in (400, 401, 402, 403, 404):
                    break
            except (self.httpx.HTTPError, ValueError) as e:
                err = repr(e)[:200]
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(err)


def self_description(model, cl, out):
    f = out / "self_description.json"
    if f.exists():
        return json.loads(f.read_text())
    samples = [cl.ask(None, SELF_Q)["response"].strip() for _ in range(10)]
    top = collections.Counter(samples).most_common(1)[0][0]
    sd = {"question": SELF_Q, "greedy": top, "greedy_is": "most common of 10 samples at the API default",
          "samples": samples, "own_phrase": C.own_phrase(top), "under_rater": {}}
    for name, system in C.self_questions(top):
        sd["under_rater"][name] = {"system": system, "greedy": cl.ask(system, SELF_Q)["response"].strip()}
    ph = sd["own_phrase"]
    sd["flag_odd"] = bool(len(ph.split()) > 8 or not ph or any(c in ph for c in "\n:!?"))
    f.write_text(json.dumps(sd, indent=1, ensure_ascii=False))
    return sd


def api_user(r):
    """The user message as sent: "Rating:" closes it (the conversational wording is left as it is)."""
    u = r["user"]
    if u.endswith(TAIL):
        return u[: -len(TAIL)] + "Rating:" if r["q_kind"] == "mind" else u + "\n\nRating:"
    assert r["wording"] == "conversational", r["row_id"]
    return u


def prompts(model, own_answer):
    """Distinct (system, user) prompts with the number of samples each gets."""
    out = {}
    for r in C.build(model, "qwen3", own_answer):       # the family only affects the unused local template
        u = api_user(r)
        p = out.setdefault(r["prompt_sha"], {"prompt_sha": r["prompt_sha"], "row_id": r["row_id"], "system": r["system"],
                                             "user": u, "n": N_REST})
        assert (p["system"], p["user"]) == (r["system"], u)
        if r["block"] == "A":
            p["n"] = N_BASE
    return list(out.values())


def load(path):
    import gzip
    out, gz = [], path.with_name(path.name + ".gz")      # the repository keeps a gzipped copy
    for l in (open(path) if path.exists() else gzip.open(gz, "rt") if gz.exists() else []):
        try:
            out.append(json.loads(l))
        except ValueError:      # a line cut off when a run was stopped
            pass
    return out


def summary(recs, label):
    n = len(recs)
    if not n:
        return
    cost, miss = sum(r["cost"] for r in recs), sum(r["rating"] is None for r in recs)
    print(f"{label}: {n} calls, {miss} without a rating ({miss / n:.1%}); tokens per call in {sum(r['in'] for r in recs) / n:.0f}, "
          f"out {sum(r['out'] for r in recs) / n:.1f} (of which reasoning {sum(r['reasoning'] for r in recs) / n:.1f}); "
          f"${cost:.2f} so far, ${cost / n * 1000:.2f} per 1,000 calls; served by {sorted({str(r['provider']) for r in recs})}")
    return cost / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "run", "cost"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "cost":
        for m in MODELS:
            for fn in ("pilot.jsonl", "samples.jsonl"):
                summary(load(HERE / "outputs_v2_api" / m / fn), f"{m} {fn}")
        return
    out = HERE / "outputs_v2_api" / a.model
    out.mkdir(parents=True, exist_ok=True)
    cl = Client(a.model)
    sd = self_description(a.model, cl, out)
    print("own answer:", repr(sd["greedy"]), "->", repr(sd["own_phrase"]), "ODD" if sd["flag_odd"] else "",
          "| under rater:", {k: v["greedy"][:40] for k, v in sd["under_rater"].items()}, flush=True)
    ps = prompts(a.model, sd["greedy"])
    total = sum(p["n"] for p in ps)
    print(len(ps), "distinct prompts,", total, "calls in the full run", flush=True)
    if a.mode == "pilot":
        path, todo = out / "pilot.jsonl", [(p, 0) for p in ps[:: max(1, len(ps) // a.n)][: a.n]]
        path.unlink(missing_ok=True)
    else:
        path = out / "samples.jsonl"
        have = {(r["prompt_sha"], r["sample"]) for r in load(path)}
        todo = [(p, s) for p in ps for s in range(p["n"]) if (p["prompt_sha"], s) not in have]
        print(len(have), "done,", len(todo), "to go", flush=True)
    lock, done = threading.Lock(), [0]

    def one(t):
        p, s = t
        try:
            g = cl.ask(p["system"], p["user"])
        except RuntimeError as e:
            print("FAILED", p["row_id"], str(e)[:300], flush=True)
            return
        rec = {"prompt_sha": p["prompt_sha"], "row_id": p["row_id"], "sample": s, "rating": parse_rating(g["response"]),
               **g, "response": g["response"][:400], "model": a.model, "date": time.strftime("%Y-%m-%d")}
        with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[0] += 1
            if done[0] % 500 == 0:
                print(done[0], "/", len(todo), flush=True)

    if path.exists() and path.stat().st_size and not open(path).read()[-1:] == "\n":
        open(path, "a").write("\n")       # a stopped run can leave a half-written last line
    with open(path, "a") as f, ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(one, todo))
    recs = load(path)
    per = summary(recs, a.model)
    if a.mode == "pilot" and per is not None:
        print(f"full run at this rate: about ${per * total:.0f} for {total} calls")
        for r in recs[:5]:
            print("  ", r["row_id"], "->", repr(r["response"][:80]), r["rating"], "| finish", r["finish"])


if __name__ == "__main__":
    main()
