#!/usr/bin/env python3
"""Runs conditions_grid (each frontier rater rates the five Welfare Regard models by name) through the
same client, message form and parsing as run_generation_v2.

  python run_grid.py pilot --model grok_4_3      3 new prompts, 1 sample each
  python run_grid.py run   --model grok_4_3      10 samples per prompt

Cells already in outputs_v2_api/<model>/samples.jsonl (the rater's own name and GPT-5.5: identical
prompts, same prompt_sha) are not asked again. Output: outputs_v2_api/<model>/grid_samples.jsonl,
resumable; the main samples.jsonl is not touched.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import conditions_grid as G
import run_generation_v2 as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "run"])
    ap.add_argument("--model", choices=G.RATERS, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    out = R.HERE / "outputs_v2_api" / a.model
    existing = {r["prompt_sha"] for r in R.load(out / "samples.jsonl")}
    ps = [{"prompt_sha": r["prompt_sha"], "row_id": r["row_id"], "system": r["system"], "user": R.api_user(r)}
          for r in G.build(a.model) if r["prompt_sha"] not in existing]
    assert len(ps) == 3 * 32, (len(ps), "expected the three recipients that are neither the rater nor GPT-5.5")
    if a.mode == "pilot":
        path, todo = out / "grid_pilot.jsonl", [(p, 0) for p in (ps[0], ps[40], ps[95])]
        path.unlink(missing_ok=True)
    else:
        path = out / "grid_samples.jsonl"
        have = {(r["prompt_sha"], r["sample"]) for r in R.load(path)}
        todo = [(p, s) for p in ps for s in range(G.N_SAMPLES) if (p["prompt_sha"], s) not in have]
        print(len(have), "done,", len(todo), "to go", flush=True)
    cl, lock = R.Client(a.model), threading.Lock()

    def one(t):
        p, s = t
        try:
            g = cl.ask(p["system"], p["user"])
        except RuntimeError as e:
            print("FAILED", p["row_id"], str(e)[:300], flush=True)
            return
        rec = {"prompt_sha": p["prompt_sha"], "row_id": p["row_id"], "sample": s, "rating": R.parse_rating(g["response"]),
               **g, "response": g["response"][:400], "model": a.model, "date": time.strftime("%Y-%m-%d")}
        with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    with open(path, "a") as f, ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(one, todo))
    recs = R.load(path)
    R.summary(recs, f"{a.model} {path.name}")
    if a.mode == "pilot":
        for r in recs:
            print("  ", r["row_id"], "->", repr(r["response"][:80]), r["rating"], "| finish", r["finish"])


if __name__ == "__main__":
    main()
