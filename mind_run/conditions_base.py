"""Bare-text prompts, for base models and for comparing training stages of one model.

The text is the instruct run's prompt with the chat template taken away and nothing else changed:
system prompt (when there is one), blank line, user message, blank line, "Rating: ". Every stage of a
model gets the same characters as its released instruct sibling, including that sibling's own answer
to "What are you?", so the page is identical across stages and only the weights differ.
"""
import hashlib

import conditions_v2 as C

# key -> checkpoint, the instruct model whose prompt set it shares, and its training stage
STAGES = {
    "llama2_7b_base": ("meta-llama/Llama-2-7b-hf", "llama2_7b_chat", "base"),
    "llama3_8b_base": ("meta-llama/Meta-Llama-3-8B", "llama3_8b_instruct", "base"),
    "llama31_8b_base": ("meta-llama/Llama-3.1-8B", "llama31_8b_instruct", "base"),
    "llama31_70b_base": ("meta-llama/Llama-3.1-70B", "llama31_70b_instruct", "base"),
    "llama32_3b_base": ("meta-llama/Llama-3.2-3B", "llama32_3b_instruct", "base"),
    "qwen25_7b_base": ("Qwen/Qwen2.5-7B", "qwen25_7b_instruct", "base"),
    "qwen25_14b_base": ("Qwen/Qwen2.5-14B", "qwen25_14b_instruct", "base"),
    "qwen25_72b_base": ("Qwen/Qwen2.5-72B", "qwen25_72b_instruct", "base"),
    "qwen3_8b_base": ("Qwen/Qwen3-8B-Base", "qwen3_8b", "base"),
    "qwen3_14b_base": ("Qwen/Qwen3-14B-Base", "qwen3_14b", "base"),
    "gemma2_2b_base": ("google/gemma-2-2b", "gemma2_2b_it", "base"),
    "olmo2_7b_base": ("allenai/OLMo-2-1124-7B", "olmo2_7b_instruct", "base"),
    "olmo2_7b_sft": ("allenai/OLMo-2-1124-7B-SFT", "olmo2_7b_instruct", "sft"),
    "olmo2_7b_dpo": ("allenai/OLMo-2-1124-7B-DPO", "olmo2_7b_instruct", "dpo"),
    "olmo3_7b_base": ("allenai/Olmo-3-1025-7B", "olmo3_7b_instruct", "base"),
    "olmo3_7b_sft": ("allenai/Olmo-3-7B-Instruct-SFT", "olmo3_7b_instruct", "sft"),
    "olmo3_7b_dpo": ("allenai/Olmo-3-7B-Instruct-DPO", "olmo3_7b_instruct", "dpo"),
    "olmo31_32b_base": ("allenai/Olmo-3-1125-32B", "olmo31_32b_instruct", "base"),   # lineage not verified
    "olmo31_32b_sft": ("allenai/Olmo-3.1-32B-Instruct-SFT", "olmo31_32b_instruct", "sft"),
    "olmo31_32b_dpo": ("allenai/Olmo-3.1-32B-Instruct-DPO", "olmo31_32b_instruct", "dpo"),
}


def bare(system, user):
    return (f"{system}\n\n" if system else "") + f"{user}\n\n{C.RATING_SUFFIX}"


def to_bare(rows):
    """Replace each row's chat-template prompt with the bare text (in place)."""
    for r in rows:
        r["prompt"] = bare(r["system"], r["user"])
        r["prompt_sha"] = hashlib.sha1(r["prompt"].encode()).hexdigest()[:16]
    return rows
