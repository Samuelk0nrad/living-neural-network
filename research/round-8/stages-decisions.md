# Does post-training preserve movement prediction?

**10,752 shared decisions per observer.** The original model drove
the same visits as in the [fresh decision study](fresh-decisions.md).
Both shared controllers reproduced their measurements exactly.
All networks saw the same actions and real history at each probe.

Movement and reward errors measure differences relative to zero
drive. Errors are root mean squared. Regret is the reward lost
by the chosen command against the best in the set over 160 ms.
Lower values are better. The model before goal training only learned
movement. Its initial reward weights have seen no goal labels.
Reuse physics, Reuse joint and Fresh start use the [new goal pool](reuse.md).

| Observer | Movement error | Reward gap error | Regret | Best | No failure regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original training | 0.081109 | 0.071299 | 0.024961 | 38.99% | 0.023044 |
| Joint | 0.082114 | 0.070312 | 0.025487 | 38.82% | 0.023338 |
| Before goal training | 0.083937 | 0.071009 | 0.046274 | 33.52% | 0.045217 |
| Physics first | 0.082101 | 0.068657 | 0.027119 | 37.48% | 0.025264 |
| Restart | 0.082111 | 0.070392 | 0.025476 | 38.79% | 0.023308 |
| Cold | 0.084661 | 0.068427 | 0.026761 | 37.08% | 0.024996 |
| Physics then zero | 0.082013 | 0.070730 | 0.026750 | 37.67% | 0.024869 |
| Reuse physics | 0.082020 | 0.068098 | 0.027683 | 37.92% | 0.025500 |
| Reuse joint | 0.082057 | 0.072752 | 0.026053 | 38.65% | 0.023844 |
| Fresh start | 0.084415 | 0.068267 | 0.027159 | 37.66% | 0.025308 |

## Change after physics first

Each row subtracts the indicated checkpoint from Physics first after
both stages. Negative is better. Intervals use 20,000 paired resamples
of the twelve training seeds, without adjusting for multiple tests.
No failure regret excludes sets with any crash or fall.

| Reference | Movement error | Lower fits | Regret | 95% interval | Lower fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before goal training | -0.001836 | 12 | -0.019155 | [-0.021018, -0.017549] | 12 |
| Restart | -0.000009 | 6 | +0.001643 | [+0.000931, +0.002424] | 0 |
| Joint | -0.000013 | 6 | +0.001632 | [+0.000909, +0.002414] | 1 |
| Cold | -0.002560 | 12 | +0.000358 | [-0.000191, +0.000943] | 4 |
| Physics then zero | +0.000088 | 0 | +0.000369 | [+0.000018, +0.000708] | 3 |
| Original training | +0.000992 | 1 | +0.002158 | [+0.001533, +0.002770] | 0 |

[Whole visits](stages.md) · [Measurements](data/stages-decisions.json) · [Design](stages-protocol.md)
