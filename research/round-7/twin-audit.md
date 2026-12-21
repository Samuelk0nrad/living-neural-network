# Do different rewards lead to better commands on identical movements?

This [diagnostic](twin-audit-protocol.md) has no role in model selection.
All 90 Small files saw the same 128 generated starts at both motor delays
after 32 random commands. Opposite mirrors the hidden target. Source
changes which readings earn reward. The last two tables use identical paths.

**Lower regret is better.** Matched uses the right past rewards for each
objective. Exchanged uses the other's history. Both average the two losses
against the best measured command on each menu over 160 ms. Benefit is
exchanged minus matched regret. An increase can come from doing worse
when given the wrong feedback. Check matched regret and both components.

For each test, the overview uses the corresponding type of training labels.
It averages matched regret over all three predictors. Counts compare the
six-fit mean for each predictor against its own controls.

| Test | Base regret | Labels regret | Contrast regret | Labels beat base | Contrast beat both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opposite on all layouts | 0.00996 | 0.00984 | 0.00986 | 2/3 | 1/3 |
| Opposite on four and six sensors | 0.01368 | 0.01364 | 0.01349 | 2/3 | 2/3 |
| Source on four and six sensors | 0.05802 | 0.04398 | 0.04384 | 3/3 | 2/3 |

Changed counts choices that differed with feedback. Measured substitutes
the true simulator endpoints after each choice has been recorded. These
endpoints isolate the reward estimate under unachievable perfect forecasts.
They provide no guarantee of long-run control.

Changes compare matched regret with the same predictor under unchanged
training and, for Contrast, with ordinary training on the same pair of
labels. Counts show how many of six paired fits reduced regret. The
common panel limits inference about new worlds.

## Which goal improved?

This follow-up separates the two goals behind the Source average above.
The original goal rewards position. The alternate goal rewards a different
pair of readings. A mistake can cost more on the alternate goal. The mean
gap between the best and worst commands was 0.06721 for the original
goal and 0.23759 for the alternate goal.

| Motion used for scoring | Goal | Base | Labels | Contrast | Labels beat base | Contrast beat base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Predicted | Original | 0.01407 | 0.01668 | 0.01686 | 0/18 | 0/18 |
| Predicted | Alternate | 0.10197 | 0.07127 | 0.07083 | 18/18 | 18/18 |
| Measured | Original | 0.00712 | 0.01217 | 0.01211 | 0/18 | 0/18 |
| Measured | Alternate | 0.09217 | 0.04629 | 0.04572 | 18/18 | 18/18 |

Each count compares three predictors at six shared training seeds on the
same paths. These pairs reuse the same worlds. The measured rows give the
scoring step perfect future readings to isolate the reward estimate.
The [full visits](twins.md) use predictions throughout.

## Opposite on all layouts

On 256 paths the two objectives have disjoint sets of best commands on 37.9% of menus. Uniform random choice loses 0.03512.

| Predictor and training | Matched | Exchanged | Benefit | Changed | Original / alternate | Measured matched / exchanged | Δ vs base | Δ vs Labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original · Base | 0.01058 | 0.01482 | +0.00423 | 24.0% | 0.00996 / 0.01121 | 0.00511 / 0.01108 | — | — |
| Attention · Base | 0.00940 | 0.01394 | +0.00454 | 23.4% | 0.00897 / 0.00983 | 0.00507 / 0.01119 | — | — |
| Signed · Base | 0.00991 | 0.01419 | +0.00427 | 22.5% | 0.00952 / 0.01031 | 0.00511 / 0.01123 | — | — |
| Original · Opposite Labels | 0.01060 | 0.01499 | +0.00439 | 24.4% | 0.00996 / 0.01125 | 0.00513 / 0.01104 | +0.00002 (3/6) | — |
| Attention · Opposite Labels | 0.00925 | 0.01380 | +0.00455 | 23.6% | 0.00870 / 0.00980 | 0.00510 / 0.01113 | -0.00015 (5/6) | — |
| Signed · Opposite Labels | 0.00967 | 0.01403 | +0.00437 | 22.1% | 0.00933 / 0.01001 | 0.00512 / 0.01109 | -0.00025 (5/6) | — |
| Original · Opposite Contrast | 0.01073 | 0.01512 | +0.00439 | 23.9% | 0.01005 / 0.01141 | 0.00526 / 0.01121 | +0.00015 (2/6) | +0.00013 (1/6) |
| Attention · Opposite Contrast | 0.00927 | 0.01375 | +0.00448 | 24.0% | 0.00873 / 0.00980 | 0.00525 / 0.01120 | -0.00013 (3/6) | +0.00002 (3/6) |
| Signed · Opposite Contrast | 0.00957 | 0.01418 | +0.00461 | 22.4% | 0.00911 / 0.01004 | 0.00526 / 0.01123 | -0.00034 (6/6) | -0.00009 (4/6) |
| Original · Source Labels | 0.01179 | 0.01589 | +0.00410 | 26.2% | 0.01055 / 0.01302 | 0.00767 / 0.01274 | +0.00120 (0/6) | — |
| Attention · Source Labels | 0.01120 | 0.01559 | +0.00439 | 26.2% | 0.01032 / 0.01207 | 0.00735 / 0.01271 | +0.00180 (0/6) | — |
| Signed · Source Labels | 0.01120 | 0.01551 | +0.00431 | 24.5% | 0.01032 / 0.01207 | 0.00753 / 0.01269 | +0.00128 (0/6) | — |
| Original · Source Contrast | 0.01177 | 0.01595 | +0.00418 | 26.5% | 0.01071 / 0.01283 | 0.00772 / 0.01283 | +0.00119 (1/6) | -0.00001 (4/6) |
| Attention · Source Contrast | 0.01112 | 0.01547 | +0.00435 | 26.0% | 0.01023 / 0.01201 | 0.00730 / 0.01269 | +0.00172 (0/6) | -0.00008 (4/6) |
| Signed · Source Contrast | 0.01127 | 0.01541 | +0.00414 | 24.9% | 0.01050 / 0.01203 | 0.00752 / 0.01267 | +0.00135 (0/6) | +0.00007 (2/6) |

## Opposite on four and six sensors

On 128 paths the two objectives have disjoint sets of best commands on 46.9% of menus. Uniform random choice loses 0.03436.

| Predictor and training | Matched | Exchanged | Benefit | Changed | Original / alternate | Measured matched / exchanged | Δ vs base | Δ vs Labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original · Base | 0.01447 | 0.01767 | +0.00320 | 29.2% | 0.01485 / 0.01409 | 0.00760 / 0.01463 | — | — |
| Attention · Base | 0.01300 | 0.01683 | +0.00382 | 28.1% | 0.01321 / 0.01280 | 0.00760 / 0.01467 | — | — |
| Signed · Base | 0.01358 | 0.01744 | +0.00387 | 28.8% | 0.01416 / 0.01299 | 0.00755 / 0.01483 | — | — |
| Original · Opposite Labels | 0.01466 | 0.01791 | +0.00324 | 30.1% | 0.01503 / 0.01429 | 0.00763 / 0.01456 | +0.00019 (1/6) | — |
| Attention · Opposite Labels | 0.01281 | 0.01672 | +0.00391 | 27.9% | 0.01291 / 0.01271 | 0.00760 / 0.01466 | -0.00019 (5/6) | — |
| Signed · Opposite Labels | 0.01343 | 0.01724 | +0.00380 | 28.3% | 0.01383 / 0.01304 | 0.00755 / 0.01460 | -0.00014 (4/6) | — |
| Original · Opposite Contrast | 0.01463 | 0.01787 | +0.00324 | 29.0% | 0.01488 / 0.01439 | 0.00774 / 0.01471 | +0.00016 (2/6) | -0.00003 (2/6) |
| Attention · Opposite Contrast | 0.01274 | 0.01653 | +0.00379 | 28.3% | 0.01270 / 0.01278 | 0.00777 / 0.01472 | -0.00026 (3/6) | -0.00007 (2/6) |
| Signed · Opposite Contrast | 0.01311 | 0.01728 | +0.00417 | 28.5% | 0.01334 / 0.01289 | 0.00765 / 0.01460 | -0.00046 (6/6) | -0.00032 (5/6) |
| Original · Source Labels | 0.01781 | 0.02028 | +0.00248 | 34.9% | 0.01699 / 0.01862 | 0.01303 / 0.01844 | +0.00333 (0/6) | — |
| Attention · Source Labels | 0.01699 | 0.01976 | +0.00277 | 34.4% | 0.01656 / 0.01742 | 0.01246 / 0.01811 | +0.00398 (0/6) | — |
| Signed · Source Labels | 0.01685 | 0.02007 | +0.00322 | 32.6% | 0.01650 / 0.01720 | 0.01273 / 0.01819 | +0.00327 (0/6) | — |
| Original · Source Contrast | 0.01777 | 0.02034 | +0.00257 | 35.8% | 0.01736 / 0.01818 | 0.01312 / 0.01861 | +0.00330 (0/6) | -0.00003 (3/6) |
| Attention · Source Contrast | 0.01689 | 0.01972 | +0.00282 | 34.4% | 0.01646 / 0.01733 | 0.01239 / 0.01795 | +0.00389 (0/6) | -0.00009 (4/6) |
| Signed · Source Contrast | 0.01687 | 0.01989 | +0.00302 | 33.6% | 0.01674 / 0.01700 | 0.01266 / 0.01814 | +0.00329 (0/6) | +0.00002 (3/6) |

## Source on four and six sensors

On 128 paths the two objectives have disjoint sets of best commands on 79.7% of menus. Uniform random choice loses 0.07594.

| Predictor and training | Matched | Exchanged | Benefit | Changed | Original / alternate | Measured matched / exchanged | Δ vs base | Δ vs Labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original · Base | 0.05882 | 0.07384 | +0.01502 | 53.1% | 0.01485 / 0.10280 | 0.04890 / 0.06932 | — | — |
| Attention · Base | 0.05848 | 0.07387 | +0.01539 | 50.9% | 0.01321 / 0.10376 | 0.04959 / 0.06883 | — | — |
| Signed · Base | 0.05676 | 0.07258 | +0.01582 | 53.1% | 0.01416 / 0.09936 | 0.05044 / 0.06855 | — | — |
| Original · Opposite Labels | 0.05982 | 0.07424 | +0.01442 | 53.0% | 0.01503 / 0.10461 | 0.04905 / 0.06910 | +0.00100 (3/6) | — |
| Attention · Opposite Labels | 0.05927 | 0.07350 | +0.01423 | 51.2% | 0.01291 / 0.10563 | 0.05092 / 0.06886 | +0.00079 (1/6) | — |
| Signed · Opposite Labels | 0.05721 | 0.07228 | +0.01508 | 52.1% | 0.01383 / 0.10058 | 0.05095 / 0.06907 | +0.00045 (4/6) | — |
| Original · Opposite Contrast | 0.05991 | 0.07366 | +0.01375 | 52.0% | 0.01488 / 0.10495 | 0.04892 / 0.06866 | +0.00109 (2/6) | +0.00009 (3/6) |
| Attention · Opposite Contrast | 0.05902 | 0.07387 | +0.01485 | 51.7% | 0.01270 / 0.10534 | 0.05002 / 0.06885 | +0.00054 (2/6) | -0.00025 (3/6) |
| Signed · Opposite Contrast | 0.05632 | 0.07179 | +0.01546 | 52.0% | 0.01334 / 0.09931 | 0.05013 / 0.06878 | -0.00043 (5/6) | -0.00088 (5/6) |
| Original · Source Labels | 0.04699 | 0.07538 | +0.02840 | 45.2% | 0.01699 / 0.07698 | 0.02934 / 0.07102 | -0.01184 (6/6) | — |
| Attention · Source Labels | 0.04263 | 0.07228 | +0.02965 | 43.9% | 0.01656 / 0.06870 | 0.02878 / 0.07011 | -0.01585 (6/6) | — |
| Signed · Source Labels | 0.04231 | 0.07389 | +0.03158 | 42.2% | 0.01650 / 0.06813 | 0.02957 / 0.06953 | -0.01445 (6/6) | — |
| Original · Source Contrast | 0.04651 | 0.07538 | +0.02887 | 46.2% | 0.01736 / 0.07567 | 0.02914 / 0.07122 | -0.01231 (6/6) | -0.00047 (5/6) |
| Attention · Source Contrast | 0.04275 | 0.07219 | +0.02944 | 43.6% | 0.01646 / 0.06904 | 0.02893 / 0.07023 | -0.01573 (6/6) | +0.00012 (1/6) |
| Signed · Source Contrast | 0.04226 | 0.07424 | +0.03198 | 41.8% | 0.01674 / 0.06777 | 0.02869 / 0.06964 | -0.01450 (6/6) | -0.00005 (2/6) |

[Measured values and choices](./data/twin-audit.json) ·
[Training study](learning-protocol.md) ·
[Reproduce](twin-audit-protocol.md#reproduce-from-frozen-files)
