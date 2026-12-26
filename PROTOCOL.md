# Protocol: hold a token back, or commit it?

Fixed on 22 December 2026 and amended on 25 December ([what changed](#amendments)), both before any LLaDA output
was generated for this study. All numbers live in `src/pvc/config.py`. Any later change goes under Amendments with
its date and reason.

**Question.** At an uncertain token, does holding it back or committing it early lead to a correct final answer,
and does *blind influence* predict which one wins?

- **Blind influence:** put the model's top guess at the token, run one pass, and measure how far the predictions of
  its 4 nearest masked neighbours move (KL divergence, summed). It uses only the model.
- **Reliability:** the probability the model gives that guess.
- **Oracle influence:** does that same look move the neighbours toward tokens that appear in rollouts that end
  right? This reads the gold answer, which also decides the winner, so it is only reported as a ceiling.

The idea under test: influence says how much is at stake, reliability says whether the guess helps or misleads, so
their product should say who wins.

## Setup

LLaDA-8B-Instruct with no worked examples in the prompt (Sudoku shows three solved puzzles), 256 generated tokens (32
for Sudoku), blocks of 32, 4 tokens per pass by confidence (LLaDA's own schedule). Rollouts sample at temperature 0.5.

| Set | Role | Problems in the main run | States per problem | Right means |
| --- | --- | --- | ---: | --- |
| GSM8K | Decides the study | 600 of the 1,319 test problems | up to 2 | The number is right |
| MBPP | Second benchmark | 248 of 368 MBPP+ tasks | up to 4 | The function passes the MBPP and EvalPlus tests |
| 4×4 Sudoku | Diagnostic: the rules say which tokens must agree | 600 of 720 generated puzzles, each with one solution | 1 | The grid is valid and keeps the clues |

- **Grading** agrees with EvalPlus's own evaluator on 219 of 220 published LLaDA-8B programs, and with the published
  verdicts on 1,283 of 1,319 published LLaDA-8B answers to GSM8K.
- **Splits** come from a fixed shuffle. 20 other problems per set are for the smoke test and 100 others for the pilot.
- **States** are taken from the greedy run, before step 0–3 of a block, each from a different block.
- **Screening:** 16 ordinary rollouts per state. Only *open* states, where 10–90% end right, are branched, because
  elsewhere one token can hardly change the answer. These rollouts never score an arm.
- **Uncertain tokens:** the model's top guess has probability below 0.9, and the token is not one of the 4 that the
  decoder commits first. Up to 3 per state, one from each third of the confidence range.

## Arms

| Pass | Hold back | Commit, then redo (headline) | Commit and keep |
| --- | --- | --- | --- |
| 1 | Commit the 4 easiest tokens | Same, plus token i at the top guess | Same as commit, then redo |
| 2 | Fill the neighbours, which can't see i | Fill the neighbours, which see i | Same as commit, then redo |
| 3 | Predict i from its neighbours | Remask i, predict it from its neighbours | Keep i, commit one other token |
| 4+ | Decode to the end | Same number of passes | Same number of passes |

Hold and redo share their random noise, so they differ in one thing: whether the neighbours saw the early guess.
Each token gets 32 seeds per arm (two halves of 16) and one greedy run per arm. The outcome is whether the final
answer is right.

## Pilot: which sets are worth running?

100 reserve problems per set, 16 rollouts per state, no arms. A set is kept if the main run can be expected to
branch at least 400 tokens. If GSM8K is not kept, the study stops.

## Step 1: does the choice matter?

Both must hold, on at least 300 tokens:

1. **Often enough:** hold and commit end differently (one right, one wrong) in at least 5% of same-seed pairs.
2. **Not chance, and not one rule for all:** name a winner for each token on the first 16 seeds (a gap of at least
   0.125 in success rate). On the other 16 seeds, tokens named for hold must still favour hold, and tokens named for
   commit must still favour commit, each with a 95% bound above 0.

*If it fails, stop.* Either the choice rarely matters, or one fixed rule is enough.

## Step 2: does blind influence predict the winner?

A logistic model predicts who wins a pair that ended differently, tested on problems it was not fitted on (10 folds).
AUROC is the chance that it ranks a pair won by hold above a pair won by commit.

| Model | Signals |
| --- | --- |
| Entropy alone | Entropy |
| All uncertainty signals | Entropy, top-2 margin, reliability; entropy and confidence one pass earlier; position; distance to the nearest filled token |
| **Blind influence** | All uncertainty signals, plus influence and influence × reliability |
| PIG, Measured Coupling | All uncertainty signals, plus that method's own |
| Ceiling | The blind influence model, plus oracle influence |

**Go** if blind influence beats both entropy alone and all uncertainty signals by at least 0.03 AUROC, with a 95%
bound above 0. *Otherwise stop:* influence adds nothing.

The headline is hold vs commit-then-redo on GSM8K. Commit-and-keep, MBPP and Sudoku get the same tests and are
reported next to it, but do not decide. Bounds are one-sided, from a bootstrap over problems.

## Baselines: their authors' code

`pvc/baselines.py` runs the released code at fixed commits (see `scripts/tacc/setup.sh`) on the same saved states.

- **PIG** ([pig-dlm-release](https://github.com/quentin-fruytier/pig-dlm-release)): the released adapter and
  calibration tables give its commit price, its gain from waiting, and its influence in both directions.
- **Measured Coupling** ([measured-coupling](https://github.com/taloved1/measured-coupling)): its commit score
  (threshold 0.9, 2 rounds, as for GSM8K in the paper) and its measured coupling in both directions. This is the
  direct version, which measures every candidate and not only the 12 most confident.

## How often would this say "go"?

`scripts/power.py` runs both steps on simulated data with a known truth, 200 times per number.

| Simulated world | Spread of true effects (SD) | 300 tokens | 600 | 1,200 |
| --- | ---: | ---: | ---: | ---: |
| Differences are chance | 0.01 | 0.00 | 0.00 | 0.00 |
| Holding back is always better | 0.08 | 0.00 | 0.00 | 0.00 |
| Influence shows the stakes, not the winner | 0.17 | 0.00 | 0.01 | 0.00 |
| Reliability alone decides | 0.11 | 0.00 | 0.00 | 0.00 |
| Influence × reliability decides | 0.11 | 1.00 | 1.00 | 1.00 |
| Same, with confidence half as informative | 0.11 | 1.00 | 1.00 | 1.00 |
| Same, smaller effects | 0.07 | 0.75 | 0.95 | 1.00 |
| Same, smallest effects | 0.04 | 0.12 | 0.23 | 0.41 |

So a "go" is rarely false, and a "stop" can miss effects of about 4 points.

## Known limits

- **Screening limits the claim** to states where the answer is still open.
- **Nearest neighbours** make an effect as likely as possible. LLaDA would fill its most confident tokens instead.
- **The ceiling is rough:** it knows good and bad tokens from 16 rollouts only.
- **PIG on Sudoku:** its adapter was fitted on 256-token outputs, and Sudoku uses 32.
- **Matched compute** covers the three passes and the rest of the block. Later blocks use the same schedule, but a
  run ends at the block where it stops writing.

## Amendments

**25 December 2026, before any data.** The first version is commit `9ae3b0e`.

- **Blind influence is the headline predictor**, and influence that reads the gold answer is only a ceiling. The gold
  answer also decides the winner, so a predictor that reads it partly predicts by peeking.
- **Step 1 is now 5% differing pairs plus a winner that repeats in both directions.** The old rule (10% of tokens
  decided, a held-out gap of 0.05) stopped on real effects of about 5 points in simulation.
- **Step 2 is now the blind influence model against entropy alone and against all uncertainty signals.**
- **PIG and Measured Coupling run from their official repositories**, not from re-implementations.
- **MBPP and Sudoku were added**, with a pilot that decides which sets are worth running.
- **Only uncertain tokens are branched** (top guess below 0.9), and commit-and-keep runs on every seed.
