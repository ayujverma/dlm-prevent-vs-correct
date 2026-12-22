"""Every number the protocol fixes. Changing one after data exists is a protocol amendment (see PROTOCOL.md)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RunConfig:
    # Decoding
    gen_length: int = 256
    block_length: int = 32
    tokens_per_step: int = 4
    temperature: float = 0.5
    # Sampling of states and tokens
    states_per_problem: int = 2
    max_snapshot_step: int = 3  # snapshots are taken before step 0..3 of a block
    targets_per_state: int = 3
    n_neighbours: int = 4
    # Seeds. The two halves are disjoint; reference rollouts use their own stream.
    n_reference: int = 16
    n_select: int = 16
    n_heldout: int = 16
    n_keep: int = 8  # selection seeds that also run the commit-and-keep arm
    # A state is branched only if its reference success rate is in [screen_lo, screen_hi].
    screen_lo: float = 0.1
    screen_hi: float = 0.9
    master_seed: int = 20261222

    def __post_init__(self) -> None:
        if self.gen_length % self.block_length:
            raise ValueError("gen_length must be a multiple of block_length")
        if self.temperature <= 0:
            raise ValueError("branch continuations need temperature > 0, or every seed is the same run")
        if self.n_keep > self.n_select:
            raise ValueError("n_keep cannot exceed n_select")
        if self.min_masked > self.block_length:
            raise ValueError("block too short for the requested easy set, neighbours and targets")

    @property
    def min_masked(self) -> int:
        """Masked content positions a state needs: easy set, neighbours and all targets."""
        return self.tokens_per_step + self.n_neighbours + self.targets_per_state

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Thresholds:
    min_tokens: int = 300
    # Step 1
    decided_margin: float = 0.125  # |hold - commit| success-rate gap that counts as a winner
    min_decided_share: float = 0.10
    min_minority_share: float = 0.20  # of decided tokens, for the arm that wins less often
    signflip_alpha: float = 0.01
    # Step 2
    min_replicated_gap: float = 0.05
    # Step 3
    min_decided_tokens: int = 100
    min_auroc: float = 0.60
    min_auroc_gain: float = 0.03


SMOKE = RunConfig(n_reference=4, n_select=2, n_heldout=2, n_keep=2, screen_lo=0.0, screen_hi=1.0)
MEASURE_PROBLEMS = 600  # the rest of the shuffled GSM8K test set is reserved
