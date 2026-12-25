# Does the assignment of spare calls help after matching both clocks?

Added on 23 December 2026 after the first three [spare-time pilots](spare-design.md) and their fixed controls. All eight controllers enter this follow-up, with no selection by performance. Each uses the same development parent. Read the [exchange measurements](spare-exchange.md) alongside the [original comparisons](spare.md).

## What the original controls leave open

The network issues a command immediately on every real reading. Before the next reading it can make zero, one or two private updates to its memory. It cannot change the current command. There are 500 readings in twenty seconds.

The within-life shuffle preserves the exact number of packets with each depth in a life but can change the amount of work early in the visit. The same-age shuffle preserves depth frequencies across lives at each instant but can give an individual life more or less work over the full visit. A controller might beat one of these controls because it spends more work at the start or because certain lives need more calls overall.

We preserve **both** distributions at once. The intervention changes which life gets which depth at a given moment. Its purpose is to test whether assigning depth to particular moments within particular lives helps beyond these two patterns.

## What gets exchanged

Start from the measured 500 by 16 table of private depths for each controller, body and motor delay. Each row is a packet time and each column is a start in 361000–361015. Separate comparisons use zero and 40 ms motor lag, the same price of 0.25, the same physical starts and the same motor noise. Keep the original depth limit of two. Use only a count to replay each decision. New observations and actions can diverge through the changed memory.

First, force the original depths. The visit must reproduce every original measurement exactly, including rewards, failures, motor power and total calls. Then generate three independent randomizations from the original schedule. Each uses 64 rounds.

1. Pair lives at random in each round. For each pair independently, draw one of the three unordered depth pairs (0, 1), (0, 2) or (1, 2) with equal probability.
2. Locate rows where those two lives have the selected depths in either order. Randomly permute the first life's selected values within these rows. Assign the other depth in each row to the second life. All other entries stay fixed.
3. Check that the **histogram of all three depths** is unchanged in every row and every column after the 64 rounds. The counts at any given packet across lives, the count total in any given life and its frequency of each depth are therefore identical to the original.

The random stream uses the seed sequence `[120905, body index, motor delay in ms, randomization index]` with zero-based indices. Controllers share the stream for a given body, lag and randomization. Report the exact number and fraction of entries whose **final** depth differs from the original. Constrained schedules can leave some rows or columns entirely unchanged. Sixty-four rounds do not guarantee uniform sampling over all feasible schedules.

## Reading the result

Each difference is the learned schedule's reward minus the average exchanged reward for the same weights and start. Keep one result per visit by averaging the three randomizations first. Report the seven main and four additional bodies separately with equal weight per body, lag and start. Include gains by lag, late in the visit, by body and on each randomization. Wins count starts with positive mean gain after averaging bodies and delays within the group. Cost differences cancel because the assigned number of paid calls in every life is identical.

The randomizations use a completed trace. They are diagnostic controls that would require future information to deploy. A positive gain is compatible with useful state-dependent requests. It can also reflect sensitivity to the order or clustering of calls. This test cannot isolate internal planning, establish the value of an individual call or provide independent evidence across training seeds.

## Reproduction

Use the [Round 12 environment](reproduce.md). Keep the original [pilot measurements](spare-design.md) and weights. The following commands measure and then independently replay every exchange.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -u -m lab.continual.loop.spare_exchange --evaluate --resume --jobs 6
.venv/bin/python -u -m lab.continual.loop.spare_exchange --replay --jobs 6
```

Use `--cases metered` for one pilot. The archive under `spare/exchange/` retains all three count tables and measured outcomes per body and delay. Validation checks model and source hashes, reconstructs the assignments from the random streams and verifies the counts against the reported calls. Replay checks every depth and every measurement exactly.
