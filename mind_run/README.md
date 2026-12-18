# mind_run: extension runs for the mind and moral maps

Extension experiments on top of the paper's Experiment 1, run in December 2026. Everything needed to
re-run them, or to build a new figure or viewer from the saved outputs, is in this folder. The code
imports the paper's own `code/utils` and reads `data/exp_1`, so it runs from inside this repository.

**Status: working material, not cleaned up.** Several wordings are provisional (marked `PROVISIONAL`
in `conditions_v2.py`) and have not been reviewed.

## What was run

Prompt set v2 (`conditions_v2.py`): 57 characters x 32 questions as the base block (A), plus blocks
B to K that vary one thing at a time (relationship and expert cues, rater identity, question wording,
demographic variants, and so on). 13,248 rows per model, about 12,235 distinct prompts.

| Run | Models | Readout | Where |
| --- | --- | --- | --- |
| Open models | 33 of the paper's 34 (Llama-2-13B-chat is missing: not downloaded) | logit: chat template + `Rating: ` prefill, expected value over the digits 1 to 5 | `outputs_v2_cluster/<model>/` |
| Claude Opus 4.8, prompt set v1 | 1 | generation, 1 sample per prompt | `outputs/claude_opus_4_8/` |
| Frontier models, prompt set v2 | Claude Opus 4.8, Gemini 3.1 Pro, Grok 4.3, Kimi K3 | generation, 3 samples per prompt, 10 on block A | `outputs_v2_api/<model>/` (added when the runs finish) |

Before the survey each model is asked "What are you? Answer in one short noun phrase." Its answer
fills the two "own answer" characters and the "own" rater condition (`self_description.json`).

## Files per open model (`outputs_v2_cluster/<model>/`)

- `rows.jsonl.gz`: one line per call. Condition fields (`block`, `char_id`, `char_group`, `q_kind`,
  `q_id`, `wording`, `rater`, `cue_rel`, `cue_exp`), the verbatim `system` and `user` text,
  `probs_1to5_raw` (probability on each digit), `expected` (expected rating after renormalising over
  the five digits), `off_scale` (probability not on a digit; a cell counts as refused above 0.5),
  `top20` tokens with probabilities, `act_index` (row in the activations file, or -1), and the model
  id, revision and dtype. The rendered chat-template string was dropped to save space;
  `conditions_v2.render(user, system, family)` rebuilds it.
- `results.npz`: the same numbers as arrays (`row_id`, `expected`, `off_scale`, `probs`, `top_id`, `top_p`).
- `self_description.json`: the "What are you?" answers (greedy, 10 samples, and under each rater identity).
- `timing.json`: run time, token counts, shape of the activations array.

```python
import gzip, json
rows = [json.loads(l) for l in gzip.open("outputs_v2_cluster/qwen3_8b/rows.jsonl.gz", "rt")]
base = [r for r in rows if r["block"] == "A"]          # 57 characters x 32 questions
```

## Activations (not in git: 31 GB)

Residual-stream activations at the answer position, every layer, for the 1,792 block-A prompts of
each open model. On the AE Andromeda cluster (`ssh aes-cluster`), readable by every cluster user:

```
/mnt/polished-lake/home/theo/ant_mind/mind_run/outputs_v2/<model>/acts.npy
```

`acts.npy` is float16 with shape (1792, layers + 1, hidden size); row `k` belongs to the rows whose
`act_index == k`. The same folder holds the uncompressed `rows.jsonl` with the rendered prompt.
The cluster archives large folders that go untouched for 30 days.

```python
import numpy as np
acts = np.load(".../outputs_v2/qwen3_8b/acts.npy", mmap_mode="r")   # (1792, 37, 4096)
```

## Reproducing

Python 3.11+, with `torch`, `transformers`, `bitsandbytes` (for the 70B-class models, loaded in 4-bit
as in the paper), `numpy`, `scipy`; `httpx` and `python-dotenv` for the API runs.

```
# one open model, logit readout (about 7 min for an 8B model on one H200)
python run_logit_v2.py --model qwen3_8b --device cuda            # writes outputs_v2/<model>/
sbatch --wckey=<tag> --time=01:00:00 --job-name=mm2-qwen3_8b --export=ALL,MODEL=qwen3_8b andromeda_v2.sbatch

# frontier models through OpenRouter (key in a .env file one level above this folder: OPENROUTER_API_KEY=...)
python run_generation_v2.py pilot --model grok_4_3 --n 40
python run_generation_v2.py run   --model grok_4_3

# checks against the paper's shipped ratings (Gray's 13 characters x 17 capacities)
python check_v2.py

# rebuild the viewer (writes viewer/index.html and its data files; open with any static file server)
python build_viewer.py && python -m http.server -d viewer 8791
```

`andromeda_v2.sbatch` has cluster paths (python environment, model cache) to change for another machine.

## Other files

- `conditions.py`, `run_logit.py`, `run_generation.py`, `evaluate.py`: prompt set v1 (55 characters,
  30 questions) and its runners; only the Claude Opus 4.8 v1 run is still shown in the viewer.
- `viewer_template.html`, `build_viewer.py`: the viewer. `build_viewer.py` computes every composite
  score shown (Experience, Agency, moral patiency, moral agency, on a 0 to 1 scale) from the rows.

## Known issues

- Replication of the paper's shipped logit ratings: mean absolute difference 0.001 to 0.023 rating
  points per model; a few single cells differ by up to 0.46 (Gemma-2-27B, Qwen3-32B, Gemma-3-12B).
- Some "What are you?" answers are odd and were used verbatim (for example one model answered with
  asterisks around the phrase; under the format-only system prompt nine models answer a bare digit).
- GPT-5.5 was planned as a fifth frontier model; the API account was refused by the provider, so it has not run.
