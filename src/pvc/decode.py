"""Blockwise low-confidence decoding (LLaDA's own schedule) with replayable per-seed noise.

Sampling is Gumbel-max: argmax(logits / T + g). The noise g depends only on (stream, seed, step), never on
the arm, so two arms run with the same seed differ only through what the model sees.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import torch


class Model(Protocol):
    mask_id: int
    eos_ids: tuple[int, ...]
    vocab_size: int
    device: torch.device

    def logits(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor: ...
    def encode_prompt(self, prompt: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big") >> 1


def gumbel(model: Model, width: int, *key: object) -> torch.Tensor:
    """[width, V] Gumbel noise, a pure function of `key`."""
    gen = torch.Generator(device=model.device).manual_seed(stable_seed(*key))
    u = torch.rand((width, model.vocab_size), generator=gen, device=model.device, dtype=torch.float32)
    return -torch.log(-torch.log(u.clamp(1e-20, 1 - 1e-7)))


def noise_rows(model: Model, width: int, keys: Sequence[tuple | None], *step: object) -> torch.Tensor:
    """[len(keys), width, V] noise. Rows with the same key share it, and a row with key None is greedy."""
    made: dict[tuple | None, torch.Tensor] = {}
    for key in keys:
        if key not in made:
            made[key] = (torch.zeros((width, model.vocab_size), device=model.device) if key is None
                         else gumbel(model, width, *key, *step))
    return torch.stack([made[key] for key in keys])


def block_logits(model: Model, x: torch.Tensor, start: int, end: int, max_rows: int = 64) -> torch.Tensor:
    """Logits for one block with the mask token ruled out."""
    out = torch.cat([model.logits(part, start, end) for part in x.split(max_rows)])
    out[..., model.mask_id] = -torch.inf
    return out


def pick(logits: torch.Tensor, temperature: float, noise: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens, confidence). Confidence is the T=1 probability of the token, as in LLaDA's generate."""
    tokens = logits.argmax(-1) if noise is None else (logits / temperature + noise).argmax(-1)
    logp = logits.gather(-1, tokens[..., None])[..., 0] - logits.logsumexp(-1)
    return tokens, logp.exp()


def steps_for(n_masked: int, tokens_per_step: int) -> int:
    return -(-n_masked // tokens_per_step)


def commit_top(x: torch.Tensor, start: int, tokens: torch.Tensor, conf: torch.Tensor, counts: torch.Tensor,
               mask_id: int) -> torch.Tensor:
    """Commit the `counts[b]` most confident masked positions of the block in each row."""
    end = start + tokens.shape[1]
    masked = x[:, start:end] == mask_id
    rank = torch.where(masked, conf, -torch.inf).argsort(dim=-1, descending=True, stable=True).argsort(-1)
    commit = masked & (rank < counts[:, None])
    out = x.clone()
    out[:, start:end] = torch.where(commit, tokens, x[:, start:end])
    return out


@dataclass(frozen=True)
class Step:
    """The state just before one decoding step."""

    block: int
    step: int
    x: torch.Tensor  # [L]


def finish(
    model: Model,
    x: torch.Tensor,
    *,
    prompt_len: int,
    block: int,
    steps: int,
    block_length: int,
    tokens_per_step: int,
    temperature: float = 1.0,
    noise_keys: Sequence[tuple | None] | None = None,
    max_rows: int = 64,
    on_step: Callable[[Step], None] | None = None,
) -> list[list[int]]:
    """Decode every row to the end and return its generated ids, cut before the first EOS.

    `steps` is the number of passes left in the current block and is the same for all rows, whatever their mask
    counts. That is what keeps compute matched between arms. Rows that contain EOS stop at the end of a block.
    `noise_keys[b]` names row b's noise stream. Without a key, a row is decoded greedily.
    """
    x = x.clone()
    n_blocks = (x.shape[1] - prompt_len) // block_length
    out: list[list[int] | None] = [None] * x.shape[0]
    alive = list(range(x.shape[0]))
    eos = torch.tensor(model.eos_ids, device=x.device)
    for b in range(block, n_blocks):
        start, end = prompt_len + b * block_length, prompt_len + (b + 1) * block_length
        n_steps = steps if b == block else steps_for(block_length, tokens_per_step)
        for s in range(n_steps):
            if on_step is not None:
                on_step(Step(b, s, x[0].clone()))
            left = (x[:, start:end] == model.mask_id).sum(-1)
            counts = -(-left // (n_steps - s))  # spread the remaining masks over the remaining passes
            parts = []
            for rows in torch.arange(len(alive), device=x.device).split(max_rows):
                noise = None
                if noise_keys is not None:
                    noise = noise_rows(model, block_length, [noise_keys[alive[r]] for r in rows.tolist()], b, s)
                tokens, conf = pick(block_logits(model, x[rows], start, end, max_rows), temperature, noise)
                parts.append(commit_top(x[rows], start, tokens, conf, counts[rows], model.mask_id))
            x = torch.cat(parts)
        done = torch.isin(x[:, prompt_len:end], eos).any(-1)
        if b == n_blocks - 1:
            done[:] = True
        for r in done.nonzero()[:, 0].tolist():
            out[alive[r]] = cut_at_eos(x[r, prompt_len:end].tolist(), model.eos_ids)
        alive = [a for a, d in zip(alive, done.tolist()) if not d]
        x = x[~done]
        if not alive:
            break
    return out  # type: ignore[return-value]


def cut_at_eos(ids: list[int], eos_ids: Sequence[int]) -> list[int]:
    for i, t in enumerate(ids):
        if t in eos_ids:
            return ids[:i]
    return ids
