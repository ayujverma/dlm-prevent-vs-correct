# Protocol: hold a token back, or commit it and redo it?

Fixed on 22 December 2026, before any LLaDA output was generated for this study. All numbers live in
`src/pvc/config.py`. Any later change goes under Amendments with its date and reason.

**Question.** From the same decoding state and with the same number of passes, does the better treatment differ
by token, does that difference replicate, and can it be predicted?

## Setup

- **Model and task:** LLaDA-8B-Instruct on GSM8K, 256 generated tokens, blocks of 32, 4 tokens committed per
  pass by confidence (LLaDA's own schedule). Continuations sample at temperature 0.5.
- **Problems:** 600 test problems from a fixed shuffle. The other 719 are reserved for smoke tests and for
  testing any rule built later.
- **States:** up to 2 per problem, from different blocks of the greedy run, before step 0–3 of the block.
- **Screening:** 16 ordinary rollouts per state. Only states where 10–90% end correct are branched, because
  elsewhere no token can change the answer. These rollouts are never used to score an arm.
- **Tokens:** up to 3 per state, one from each third of the confidence range, outside the 4 easiest tokens.
  The neighbours N of token i are its 4 nearest masked positions.

## Arms

| Pass | Hold back | Commit, then redo | Commit and keep (descriptive) |
| --- | --- | --- | --- |
| 1 | Commit the 4 easiest | Same, plus i at the model's best guess | Same as commit |
| 2 | Fill N, which can't see i | Fill N, which can see i | Same as commit |
| 3 | Predict i from N | Remask i, predict it from N | Keep i, commit one other token |
| 4+ | Decode to the end | Same number of passes | Same number of passes |

Arms share their random noise within a seed, so they differ only in whether N saw the early value of i. Each
token gets 32 seeds: 16 to select, 16 held out. The outcome is whether the final answer is correct.

## Tests, in order, stopping at the first that fails

The effect of a token is its hold success rate minus its commit success rate. A token is *decided* if this is at
least 0.125 either way. Bounds are one-sided 95% from a bootstrap over problems. Fewer than 300 branched tokens
is inconclusive.

1. **Does the winner vary?** (selection seeds) At least 10% of tokens are decided, the less frequent winner has
   at least 20% of those, and the effects spread more than chance (sign-flip test, p < 0.01).
   *If it fails:* use one treatment everywhere. Short finding, no method.
2. **Does it replicate?** (held-out seeds) Tokens where hold won the selection seeds still favour hold by at
   least 0.05, tokens where commit won still favour commit by at least 0.05, and both bounds are above 0.
   *If it fails:* the variation was noise, or too small to use.
3. **Can it be predicted?** (all seeds, 10-fold by problem, at least 100 decided tokens and 25 per side)
   Signed influence plus resolvability reaches AUROC 0.60 and beats each baseline by at least 0.03 with a bound
   above 0. Every model also gets the token's confidence, margin and entropy.

| Model in step 3 | Signals added to confidence |
| --- | --- |
| Confidence | None |
| PIG | Entropy change i causes in N, and N causes in i |
| Measured Coupling | Log-margin change i causes in N, and N causes in i |
| Ours | Signed influence, and resolvability (entropy N removes from i) |

**Signed influence** is how much seeing i shifts the neighbours toward tokens that appear in rollouts that end
right, and away from those in rollouts that end wrong. It is computed two ways, and they support different claims:

- **Gold:** "right" means the known answer. The baselines never see the answer, so a win here only shows that
  the mechanism explains the winner.
- **Label-free:** "right" means the rollouts' majority answer. **Only this version can support "we predict the
  winner".** It still costs 16 rollouts per state, so a cheap version would be the next step.

## Sample size

`scripts/power.py` simulates 100 runs per row with half of the tokens' seeds diverging. Share that pass:

| Spread of true effects (SD) | Tokens | Step 1 | Step 2 | Step 3 (signal correlation 0.5) |
| --- | ---: | ---: | ---: | ---: |
| 0 (no effect) | 600 | 0.00 | 0.00 | 0.00 |
| 0 (one arm always better by 0.10) | 600 | 0.00 | 0.00 | 0.00 |
| 0.05 | 600 | 0.71 | 0.00 | 0.00 |
| 0.10 | 300 | 1.00 | 0.84 | 0.83 |
| 0.10 | 600 | 1.00 | 0.97 | 0.97 |

So the study can find effects that typically move success by 10 points. Effects around 5 points will stop at
step 2 by design. Step 3 is optimistic here because the simulated baselines carry no information.

## Known limits

- **PIG and Measured Coupling are re-implemented from their papers' definitions.** PIG's entropy changes are
  measured exactly, which is what its trained adapter estimates; the released adapter isn't run. Measured
  Coupling is reduced to its summed margin changes, without its iterative commit rule.
- **PIG's second signal is identical to our resolvability**, so ours against PIG tests one thing: whether the
  sign should mean right or wrong instead of more or less certain.
- **Screening limits the claim** to states where the answer is still open.
- **Nearest neighbours maximise the chance of an effect.** LLaDA would fill its most confident tokens instead.
- **Matched compute covers the three passes and the rest of the block.** Later blocks use the same schedule,
  but a run ends at the block where it emits EOS.

## Amendments

None.
