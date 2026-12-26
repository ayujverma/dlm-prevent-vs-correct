"""A toy world small enough to know the right answer by hand.

One block of 16 tokens, then a block of EOS. Position 8 is the target i and its neighbours are 6, 7, 9 and 10.
The answer is right when i = GOOD and at least 3 neighbours are GOOD. The first prompt token picks the world:

  MISLEADING  the model's early guess for i is BAD, and neighbours that see it copy it: holding back should win
  HELPFUL     the early guess is GOOD, and neighbours do poorly without it: committing should win
  DEAF        neighbours ignore i: the arms must be identical
"""

import math
import os
from pathlib import Path

import pytest
import torch

from pvc.tasks import Problem, Task

GOOD, BAD, FILL, EOS, MASK, V = 1, 2, 3, 4, 5, 8
MISLEADING, HELPFUL, DEAF = 6, 7, 0
TARGET, NEIGHBOURS = 8, [6, 7, 9, 10]
W = 16
T = 0.5  # the sampling temperature; logits are T * log p, so sampling at T draws from p exactly


def p_neighbour(world, i_value):
    alone = {MISLEADING: 0.8, HELPFUL: 0.4, DEAF: 0.6}[world]
    return alone if i_value == MASK or world == DEAF else (0.95 if i_value == GOOD else 0.05)


def p_target(world, n_good, n_seen):
    if n_seen == 0:
        return {MISLEADING: 0.3, HELPFUL: 0.8, DEAF: 0.7}[world]
    return 0.05 + 0.9 * n_good / n_seen


class ToyWorld:
    mask_id, eos_ids, vocab_size, device = MASK, (EOS,), V, torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def encode_prompt(self, prompt):
        return [int(prompt)]

    def decode(self, ids):
        right = len(ids) == W and ids[TARGET] == GOOD and sum(ids[j] == GOOD for j in NEIGHBOURS) >= 3
        return "right" if right else "wrong"

    def logits(self, x, start, end):
        self.calls += 1
        out = torch.full((len(x), end - start, V), -20.0)
        if start > 1:
            out[..., EOS] = 10.0
            return out
        out[..., FILL] = 10.0
        for r, row in enumerate(x.tolist()):
            world, gen = row[0], row[1:]
            seen = [gen[j] for j in NEIGHBOURS if gen[j] != MASK]
            probs = {j: p_neighbour(world, gen[TARGET]) for j in NEIGHBOURS}
            probs[TARGET] = p_target(world, seen.count(GOOD), len(seen))
            for j, p in probs.items():
                out[r, j] = -20.0
                out[r, j, GOOD], out[r, j, BAD] = T * math.log(p), T * math.log(1 - p)
        return out


class ToyTask(Task):
    """Problems alternate between the two worlds, so each arm should win half of them."""

    name = "gsm8k"

    def __init__(self, n=5):
        self.problems = [Problem(f"toy/{i}", i, str([MISLEADING, HELPFUL][i % 2]), None) for i in range(n)]

    def extract(self, text, problem):
        return text

    def grade(self, answers, problem):
        return [a == "right" for a in answers]

    def solution(self, problem):
        return "right"

    def corrupted(self, problem):
        return "wrong"


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr("pvc.branch.choose_targets", lambda *a: [TARGET])
    return ToyWorld()


@pytest.fixture(scope="session")
def official():
    """The official repositories, where the machine has them (on TACC, after setup.sh)."""
    path = os.environ.get("PVC_OFFICIAL")
    if not path:
        pytest.skip("PVC_OFFICIAL is not set")
    return Path(path)


class RandomNet(torch.nn.Module):
    """Untrained one-layer bidirectional transformer, for checks that need a generic model."""

    mask_id, eos_ids, vocab_size, device = 30, (31,), 32, torch.device("cpu")

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.pos = torch.nn.Embedding(32, 32), torch.nn.Embedding(128, 32)
        self.att, self.head = torch.nn.MultiheadAttention(32, 4, batch_first=True), torch.nn.Linear(32, 32)
        self.head.bias.data[31] = -10.0  # keep EOS out, so every block has content

    @torch.no_grad()
    def logits(self, x, start, end):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        h = h + self.att(h, h, h, need_weights=False)[0]
        return 3 * self.head(h)[:, start:end]

    def all_logits(self, x):
        return self.logits(x, 0, x.shape[1])

    def encode_prompt(self, prompt):
        return [int(t) for t in prompt.split()]

    def decode(self, ids):
        return "right" if sum(ids) % 2 else "wrong"


@pytest.fixture
def random_net():
    return RandomNet()
