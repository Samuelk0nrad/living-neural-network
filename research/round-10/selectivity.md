# Does the ranker selectively keep useful feedback?

**The evidence is mixed.** On the seven main bodies, Rank preserved most of the benefit of useful corrections and removed a small share of the harm. Its timing of reversions to Prior gave no clear advantage over a matched random control in either group. A separate source of improvement was choosing a third command. Those choices accounted for 80% of Rank's net gain on the first fits and 53% on the repeat fits.

This exploratory replay uses the [common decisions](protocol.md) collected while Original drove. “Live” is Original with its ordinary feedback correction. “Prior” ranks the same commands before the correction. “Rank” means `relative-regret` on fits 1000–1011 and `rank` on 1020–1031. All methods choose before the analysis looks up the simulator payoffs. Benefit and harm are **hindsight** labels based on the true mean reward from holding each command for 160 ms.

## What changed against Live?

Classify each decision by whether Live's command beat, lost to or tied Prior's command. Each entry under useful, harmful or tied is the method's reward change from Live in that category, divided by **all** decisions in the body group. The three columns add to the total up to rounding. The last two columns split the same total by action instead. Reverting to Prior is the only way an endpoint choice changes Live's reward. A third command is any other winner, including when both endpoints agree.

Reward changes throughout are **thousandths per decision**. Positive values favor the method. Brackets give paired 95% bootstrap intervals over 12 fits. First and repeat use 20,000 draws with seeds 10109 and 10209 respectively. Each fit gets equal weight. No group, tie, crash or third command was discarded from these totals.

| Bodies | Fits | Method | Useful | Harmful | Tied | Total gain | Revert | Third |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Main | First | Rank | −0.291 | 0.732 | −0.008 | 0.433 [0.264, 0.616] | 0.085 | 0.348 |
| Main | First | Shuffled Rank | −0.302 | 0.838 | −0.006 | 0.530 [0.371, 0.694] | 0.158 | 0.371 |
| Main | Repeat | Rank | −0.245 | 0.825 | 0.007 | 0.588 [0.248, 0.930] | 0.278 | 0.310 |
| Main | Repeat | Shuffled Rank | −0.378 | 0.942 | 0.006 | 0.570 [0.335, 0.803] | 0.227 | 0.343 |
| Main | Repeat | Menu only | −0.322 | 0.792 | −0.016 | 0.454 [0.167, 0.747] | 0.141 | 0.314 |
| Transfer | First | Rank | −0.120 | 0.212 | 0.000 | 0.092 [0.026, 0.158] | 0.064 | 0.028 |
| Transfer | First | Shuffled Rank | −0.128 | 0.191 | 0.000 | 0.062 [0.010, 0.114] | 0.032 | 0.030 |
| Transfer | Repeat | Rank | −0.109 | 0.289 | −0.001 | 0.179 [0.103, 0.267] | 0.098 | 0.080 |
| Transfer | Repeat | Shuffled Rank | −0.105 | 0.284 | −0.001 | 0.178 [0.076, 0.298] | 0.068 | 0.111 |
| Transfer | Repeat | Menu only | −0.077 | 0.182 | −0.001 | 0.105 [0.034, 0.181] | 0.008 | 0.097 |

Each main group has 10,752 decisions. Useful, harmful and tied counts were 1,473 / 1,428 / 7,851 and 1,507 / 1,402 / 7,843. The two endpoints chose the same command in 7,405 and 7,369 of those ties. Rank chose a third action 532 and 583 times. The four transfer bodies contribute 6,144 decisions per group, with counts 1,000 / 1,316 / 3,828 and 1,039 / 1,306 / 3,799. Rank chose third actions 132 and 166 times there.

## What if we returned to Prior at random?

Hold each third-action location and payoff fixed. Where Prior and Live disagree and the method chooses one of them, measure the share of **useful reward** kept by choosing Live and the share of **harmful reward** avoided by choosing Prior. Weight by the absolute difference in measured rewards. Distinct actions tied on reward have zero weight but still contribute to the reversion rate. Report the mean of the twelve within-fit percentages. The eligible decisions change across methods.

The blanket control returns to Prior with the same overall frequency in each fit. At rate p it keeps 1 − p of useful reward and avoids p of harm in expectation. The matched control also preserves the reversion frequency within each body, delay and checkpoint across the eight starts. It gives the exact expected payoff under reassignment among eligible decisions. The last column subtracts that control from the observed reward, again per **all** decisions.

| Bodies | Fits | Rank kept | Rank avoided | Blanket kept | Blanket avoided | Rank gain vs matched random |
|---|---|---:|---:|---:|---:|---:|
| Main | First | 96.17% | 4.40% | 90.23% | 9.77% | −0.010 [−0.102, 0.089] |
| Main | Repeat | 98.82% | 5.78% | 90.89% | 9.11% | 0.051 [−0.037, 0.135] |
| Transfer | First | 83.05% | 9.37% | 95.58% | 4.42% | 0.035 [0.001, 0.072] |
| Transfer | Repeat | 78.52% | 11.29% | 94.26% | 5.74% | 0.007 [−0.028, 0.038] |

On the main bodies Rank sacrificed less useful reward than blanket attenuation would. It also avoided less harm. The share of harm avoided exceeded the share of useful reward lost by 0.57 percentage points [−2.73, 3.66] on the first fits and 4.60 [2.38, 7.12] on the repeats. These percentages have different denominators. They can favor Rank even when the matched reward advantage is uncertain.

On transfer Rank sacrificed more useful reward and avoided more harm. Total harm at stake on eligible transfer decisions was 3.37 and 3.94 times the useful reward, so reducing a small fraction of that harm can still pay. The small first-group advantage over matched random reassignment on transfer did not repeat clearly.

## Did the extra history help?

Shuffling cycles the extra sixteen records across all eight starts within fit, body, delay and checkpoint. Keep the current menu and its existing reward correction intact. Average over all eight assignments including identity. Menu only was trained afresh with those extra records blanked. Its current forecasts still contain the ordinary correction.

Rank's gain over shuffled Rank was −0.097 [−0.323, 0.084] and 0.018 [−0.143, 0.181] on main bodies, and 0.030 [−0.021, 0.076] and 0.000 [−0.041, 0.039] on transfer. Its repeat advantage over Menu only was 0.133 [−0.272, 0.528] on main and 0.074 [−0.010, 0.152] on transfer. These comparisons leave the role of the extra history uncertain here. The [matched cable experiment](twins.md) asks a different question by forcing identical commands and changing just the reward evidence across twins.

## Reproduce

Run `OPENBLAS_NUM_THREADS=1 python -m lab.continual.trust.selectivity --check` offline from the repository root. The [analysis](../../lab/continual/trust/selectivity.py) reloads the published decisions and weights, recomputes the [per-fit records](data/selectivity.json.gz) and checks published decision summaries when present. The archive includes the first group's switch-value and sequence-value controls. It uses raw reward units. Run `python -m unittest lab.tests.test_trust_selectivity` for the [six tests](../../lab/tests/test_trust_selectivity.py), including exhaustive random reassignment on a small example.
