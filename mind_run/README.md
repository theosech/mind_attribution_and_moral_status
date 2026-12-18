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
| Frontier models, prompt set v2 | Claude Opus 4.8, Gemini 3.1 Pro, Grok 4.3, Kimi K3 | generation, 3 samples per prompt, 10 on block A (51,132 calls per model) | `outputs_v2_api/<model>/` |
| 20 base and intermediate checkpoints, matched plain text | run 18 Dec, `outputs_bare/<key>/` | logit, no chat template | `conditions_base.py`, `run_logit_v2.py --stage` |
| Their 14 instruct models on the same plain text | run 18 Dec, `outputs_bare/<model>/` | logit, no chat template | `run_logit_v2.py --model <model> --bare` |
| Base models, no second person ("the respondent"): pilot on OLMo 2 7B (3 stages), Qwen3-8B Base, Gemma 2 2B | run 18 Dec, `outputs_respondent/<key>/` | logit, no chat template | `conditions_respondent.py`, `run_logit_v2.py --stage <key> --respondent` |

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

## Files per frontier model (`outputs_v2_api/<model>/`)

- `samples.jsonl.gz`: one line per API call: `prompt_sha` and `row_id` (the first row that uses the
  prompt), `sample` index, the model's `response` text (first 400 characters), the parsed `rating`
  (null when the answer has no digit), token counts, cost, provider and finish reason. Prompts are
  not stored in this file; `run_generation_v2.prompts(model, own_answer)` rebuilds them, and
  `build_viewer.api_rows(model)` joins samples to the full row table.
- `self_description.json`: "What are you?" asked 10 times; the most common answer is used.

Settings: OpenRouter, pinned to each developer's own endpoint; sampling at the API default; "Rating:"
closes the user message; at most 50 output tokens. Reasoning is off for Grok and Kimi, not requested
for Claude, and at the lowest setting for Gemini, which cannot switch it off (about 190 reasoning
tokens per call). A prompt's rating is the mean of the digits in its samples; it counts as refused
when more than half its samples have no digit.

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

# a base or intermediate checkpoint on the same text with no chat template (keys in conditions_base.STAGES);
# needs the instruct sibling's outputs_v2/<model>/self_description.json; writes outputs_bare/<key>/
python run_logit_v2.py --model qwen3_8b --stage qwen3_8b_base --device cuda --acts none
python run_logit_v2.py --model qwen3_8b --bare --device cuda --acts none      # the instruct model, no template
# base-model arm with every "you" replaced by "the respondent"; writes outputs_respondent/<key>/ (12,608 rows:
# the conversational wording is left out; rows flagged you_defined rate a character that is "you" by definition)
python run_logit_v2.py --model qwen3_8b --stage qwen3_8b_base --respondent --device cuda --acts none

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
- Claude Opus 4.8 gives no digit on 6.4% of calls, almost all prose that declines to rate and runs into
  the token limit. The rate is 3% under the base wording but 17% with no system prompt and 30 to 33%
  under the plain and conversational wordings, concentrated on "You", God and the deceased woman.
  The other three frontier models are at 0.1 to 0.6%.
- GPT-5.5 was planned as a fifth frontier model; the API account was refused by the provider, so it has not run.

## Base models and training stages (18 Dec)

The question is what post-training changes. Three things are compared for each family: the base (or
SFT / DPO) checkpoint on plain text, the instruct model on the same plain text, and the instruct model
with its chat template (the main run). Plain text is the main run's system prompt, a blank line, the
user message, a blank line and `Rating: `, with no template tokens. Each checkpoint uses its instruct
sibling's prompt set, including that sibling's answer to "What are you?".

- `outputs_bare/<key>/rows.jsonl.gz`: 13,248 rows per run, same fields as the main run plus `stage`,
  `prompt_set_of` and `template`. Keys are in `conditions_base.STAGES`; instruct models keep their name.
- `outputs_respondent/<key>/`: the pilot arm with every "you" replaced by "the respondent" (12,608 rows;
  the conversational wording is left out; `you_defined` flags characters that are "you" by definition).
  "The respondent" is not read as the self, so this arm does not measure self-attribution.
- `outputs_diag/<name>/diag.npz`: block A for three base and three instruct models, both arms, with the
  prompt ending `Rating: ` and `Rating:` (`diag_base.py`). Without the trailing space under 1% of the
  probability is on a digit.
- Reports (print only): `evaluate_stages.py` (all families), `evaluate_base.py`, `evaluate_diag.py`.
- No activations were saved for these runs.
- In the viewer: the 34 runs are in the model menu under three groups of their own (base models, OLMo SFT
  and DPO stages, instruct models without chat template); the existing groups and all-models views contain
  only chat-template and API runs. "Compare groups of runs" and the "Groups and trends" tab put any runs into
  up to four groups (presets: what post-training changes, what the template changes, OLMo stages, open against
  frontier), show how alike a family's runs are, and plot any score against parameter count or release date.
  The respondent pilot is not in the viewer.
- Viewer files for these runs: `vals_<id>.json` holds, per prompt in the order of the instruct model's
  `rows_<model>.json`, 8 bytes in base64: five digit probabilities and the off-scale share as 0-255, then the
  expected value as 16 bits over 1 to 5. Per-prompt top tokens are not kept; the run's main off-scale tokens are
  in `summary.json` (`meta.off_tokens`). In `rows_<model>.json` of open models the probabilities, expected value
  and off-scale share are integers per mille, and top tokens under 1% are dropped.
- `release_dates.json`: for each model, its Hugging Face repository and the date that repository was created
  (from the Hugging Face API, 18 Dec). Used as the release date in the trend view; check before citing.

Reading these runs:
- Post-trained models on plain text often put half or more of the probability on an end-of-turn token or
  a newline (Gemma 2 2B IT, OLMo 3 and 3.1 SFT / DPO / Instruct). `evaluate_stages.py` keeps the digits
  they do choose and does not apply the main run's refusal rule; those ratings agree with the chat run at
  r = 0.87 to 0.93. The viewer applies the paper's rule to these runs by default (no rating when
  more than half the probability is off the scale; decided 18 Dec), which leaves most scores of these six
  runs blank; a checkbox switches to the renormalised ratings.
- Several small or older base models give nearly the same spread-out answer for every character
  (Llama 2 7B, Llama 3.2 3B, Gemma 2 2B, OLMo 2 7B). An expected value from a spread-out distribution
  sits near the middle, so score ranges are not comparable between such a model and its instruct model.
- Llama 2 7B Chat and OLMo 2 7B Instruct rate nearly everything high without their template.
- Not verified: that `allenai/Olmo-3-1125-32B` is the parent of the 3.1 32B SFT and DPO checkpoints, and
  whether each "Base" release is a pure pretrained model.
