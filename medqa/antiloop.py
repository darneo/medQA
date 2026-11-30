"""Protection against repetition loops at inference time ("бас ауруы, бас ауруы, бас ауруы, …").

Greedy decoding of a small model sometimes falls into a loop: the same phrase becomes the most likely continuation
again and again until the token limit. Stronger repetition penalties or n-gram blocking remove loops but damage normal
answers (see results/harness/decoding_sweep.md), so instead:

  1. LoopStopper — a StoppingCriteria that ends generation as soon as the last tokens are the same block of p tokens
     repeated (≥ 3 times and ≥ 12 tokens in total, p ≤ 80). Normal answers are not affected at all;
  2. trim_loop — cuts the repeated tail back to a single copy of the block.

Used by the demo (scripts/demo.py) and the Telegram bot. The reported test metrics were computed WITHOUT it.
"""

from __future__ import annotations

MAX_PERIOD = 80
MIN_REPEATS = 3
MIN_LOOP_TOKENS = 12


def loop_period(ids: list[int]) -> int:
    """Length p of the block that repeats at the end of ids, or 0 if the end is not a loop."""
    n = len(ids)
    for p in range(1, MAX_PERIOD + 1):
        reps = max(MIN_REPEATS, -(-MIN_LOOP_TOKENS // p))  # ceil(12 / p), at least 3
        if n < p * reps:
            continue
        block = ids[n - p:]
        if all(ids[n - (k + 1) * p: n - k * p] == block for k in range(1, reps)):
            return p
    return 0


def trim_loop(ids: list[int]) -> tuple[list[int], bool]:
    """Keep one copy of the repeated block at the end; returns (ids, was_trimmed)."""
    p = loop_period(ids)
    if not p:
        return ids, False
    start = len(ids) - p
    while start - p >= 0 and ids[start - p:start] == ids[start:start + p]:
        start -= p
    return ids[:start + p], True


def loop_stopper(prompt_len: int):
    """StoppingCriteria for model.generate: stop when the generated part ends in a loop."""
    import torch
    from transformers import StoppingCriteria

    class LoopStopper(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = [bool(loop_period(row[prompt_len:].tolist()[-MAX_PERIOD * MIN_REPEATS * 2:])) for row in input_ids]
            return torch.tensor(done, device=input_ids.device)

    return LoopStopper()
