"""Every number the protocol fixes. Changing one after data exists is a protocol amendment (see PROTOCOL.md)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

# The commit arm the headline test compares with holding back: "redo" (commit, then predict it again) or
# "keep" (the early guess is final). Both are always run and reported.
HEADLINE = "redo"

# How many problems of each set the experiment may use. The rest are reserved for the smoke test and the pilot.
MEASURE_PROBLEMS = {"gsm8k": 600, "mbpp": 248, "sudoku": 600}
SMOKE_PROBLEMS = 20
PILOT_PROBLEMS = 100
TIMING_PROBLEMS = 3


@dataclass(frozen=True)
class RunConfig:
    # Decoding
    gen_length: int = 256
    block_length: int = 32
    tokens_per_step: int = 4
    temperature: float = 0.5
    # Sampling of states and tokens
    states_per_problem: int = 2  # at most one per block
    max_snapshot_step: int = 3  # snapshots are taken before step 0..3 of a block
    targets_per_state: int = 3
    n_neighbours: int = 4
    uncertain_below: float = 0.9  # a token is uncertain if its top guess has less probability than this
    # Seeds. The two halves are disjoint; reference rollouts use their own stream.
    n_reference: int = 16
    n_select: int = 16
    n_heldout: int = 16
    # A state is branched only if its reference success rate is in [screen_lo, screen_hi].
    screen_lo: float = 0.1
    screen_hi: float = 0.9
    master_seed: int = 20261222

    def __post_init__(self) -> None:
        if self.gen_length % self.block_length:
            raise ValueError("gen_length must be a multiple of block_length")
        if self.temperature <= 0:
            raise ValueError("branch continuations need temperature > 0, or every seed is the same run")
        if self.min_masked > self.block_length:
            raise ValueError("block too short for the requested easy set, neighbours and targets")

    @property
    def min_masked(self) -> int:
        """Masked content positions a state needs: easy set, neighbours and all targets."""
        return self.tokens_per_step + self.n_neighbours + self.targets_per_state

    @property
    def n_seeds(self) -> int:
        return self.n_select + self.n_heldout

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


# MBPP has few problems, so it takes more states from each. A Sudoku grid is 19 tokens and fits in one block.
PROTOCOL = {"gsm8k": RunConfig(), "mbpp": RunConfig(states_per_problem=4),
            "sudoku": RunConfig(gen_length=32, states_per_problem=1)}


def config_for(task: str, mode: str) -> RunConfig:
    cfg = PROTOCOL[task]
    if mode == "smoke":  # few seeds and no screening, so that every arm runs on every problem
        return replace(cfg, states_per_problem=1, targets_per_state=2, n_reference=4, n_select=2, n_heldout=2,
                       screen_lo=0.0, screen_hi=1.0)
    if mode == "timing":  # the protocol's seeds without screening
        return replace(cfg, states_per_problem=1, screen_lo=0.0, screen_hi=1.0)
    return cfg


@dataclass(frozen=True)
class Thresholds:
    # Pilot: a set is kept if its measurement problems should give at least this many branched tokens
    min_predicted_tokens: int = 400
    # Step 1
    min_tokens: int = 300
    min_differ_share: float = 0.05  # share of seed pairs where exactly one arm ends right
    decided_margin: float = 0.125  # success-rate gap on the first half of the seeds that names a winner
    # Step 2
    min_auroc_gain: float = 0.03
