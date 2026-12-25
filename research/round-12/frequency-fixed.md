# Does more practice with hidden goal changes repair the live reversal loss?

[Study and criteria](frequency-fixed-design.md) · [Independent fits](frequency.md) · [Previous fixed files](duration-fixed.md)

**Long Changing passed the fixed-file test.** It was the only nominated file. Each row represents one trained controller tested on the same 96 new starts. The twelve groups measure variation across starts. A separate experiment checks variation across trained networks.

After reversal, Long Changing scored 0.6284 and Rank scored 0.4918. The difference was +0.1366 with a 95% interval from +0.1082 to +0.1643. Long Changing lost 0 of the twelve groups. This did not trigger the reversal veto.

| Controller | Viewer key | Seed | Mean | 0 ms | 40 ms | Additional bodies | Goal reversed | Cleared both references |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | `candidate` | 460 | -0.0906 | -0.0193 | -0.1619 | -0.3649 | 0.2706 | reference |
| Rank | `r10-rank` | 1020 | 0.0442 | 0.0810 | 0.0075 | -0.3798 | 0.4918 | reference |
| Changing | `r12-changing` | 201260 | 0.2466 | 0.2691 | 0.2242 | -0.0364 | 0.6237 | no |
| Long Mixed | `r12-long-mixed` | 1240 | 0.2996 | 0.3142 | 0.2850 | 0.1130 | 0.4776 | yes |
| Long Changing | `r12-long-changing` | 1240 | 0.2854 | 0.3051 | 0.2657 | 0.0981 | 0.6284 | yes |

Mean combines seven primary bodies at both motor delays. Four additional bodies contribute to the transfer score and protected tests. Goal reversed averages the final ten seconds of the hidden-goal test.

## What changed relative to the earlier files?

These descriptive contrasts do not affect qualification. Long Changing and Long Mixed continued from the same parent with the same training budget. Changing came from a different training seed. The intervals resample paired groups of starts.

| Long Changing minus | Ordinary [95% interval] | Improved groups | Reversal [95% interval] | Improved groups |
| --- | ---: | ---: | ---: | ---: |
| Changing | 0.03876 [0.02798, 0.04975] | 12/12 | 0.00476 [-0.02427, 0.02680] | 9/12 |
| Long Mixed | -0.01419 [-0.02291, -0.00517] | 3/12 | 0.15082 [0.12371, 0.18023] | 12/12 |

## Qualification against both references

The primary test adjusts for the six comparisons together. Each also needs consistent gains at both delays, no additional ordinary failures on any counted body and no consistent losses among the 21 protected outcomes.

| Difference | Mean [95% interval] | Improved groups | Adjusted p | Primary | 0 ms | 40 ms | Protected losses | More failures | Guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Changing − Fit 460 | 0.33724 [0.32135, 0.35078] | 12/12 | 0.001465 | yes | yes | yes | Wheel | — | no |
| Changing − Rank | 0.20240 [0.19217, 0.21251] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long Mixed − Fit 460 | 0.39018 [0.37372, 0.40579] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long Mixed − Rank | 0.25535 [0.24452, 0.26580] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long Changing − Fit 460 | 0.37599 [0.35762, 0.39400] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long Changing − Rank | 0.24116 [0.22675, 0.25312] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |

## Counts of failures

Each entry gives ordinary failures followed by failures with a 40 ms motor delay.

| Controller | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Fit 460 | 1197 / 1171 | 1009 / 1135 | 954 / 988 |
| Rank | 1189 / 1194 | 1006 / 1060 | 972 / 1008 |
| Changing | 1057 / 1111 | 360 / 468 | 800 / 880 |
| Long Mixed | 1064 / 1090 | 325 / 389 | 850 / 896 |
| Long Changing | 1029 / 1078 | 318 / 429 | 843 / 868 |

## Protected outcomes

Each contrast shows the mean change and the number of groups with a lower score. The lag lasting the entire visit appears as Long lag.

### Changing

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7715 | 0.38528 | 0/12 | 0.10786 | 0/12 |
| Arm | 0.4225 | 0.37023 | 0/12 | 0.25681 | 0/12 |
| Raw drone | -0.8354 | 0.03376 | 0/12 | 0.03653 | 0/12 |
| Cartpole | 0.5740 | 0.65332 | 0/12 | 0.65801 | 0/12 |
| Tracker | 0.8630 | 0.22001 | 0/12 | 0.18825 | 0/12 |
| Quad | -0.4360 | 0.07669 | 0/12 | 0.08134 | 0/12 |
| Rover | 0.5238 | 0.27945 | 0/12 | -0.01194 | 6/12 |
| Tray | 0.5024 | 1.28270 | 0/12 | 1.24813 | 0/12 |
| Crane | -0.6134 | 0.21847 | 1/12 | 0.22945 | 1/12 |
| Ring | 0.9269 | 0.50522 | 0/12 | 0.29357 | 0/12 |
| Feedback | 1.4546 | 0.72445 | 0/12 | 0.43475 | 0/12 |
| Reversal | 0.6237 | 0.35301 | 0/12 | 0.13183 | 0/12 |
| Moving | 0.7801 | 0.38992 | 0/12 | 0.35784 | 0/12 |
| Moving benefit | 0.5019 | 0.36624 | 0/12 | 0.34761 | 0/12 |
| Early | 0.4878 | 0.29274 | 0/12 | 0.19317 | 1/12 |
| Late | 0.6449 | 0.22266 | 0/12 | 0.13461 | 0/12 |
| Long lag | 0.1764 | 0.42064 | 0/12 | 0.25984 | 0/12 |
| Change | 0.2509 | 0.41420 | 0/12 | 0.25497 | 0/12 |
| Tanks | 0.8120 | 0.15838 | 0/12 | 0.13074 | 0/12 |
| Tanks after | 0.7794 | 0.19981 | 0/12 | 0.20563 | 0/12 |
| Wheel | -0.5766 | -0.06247 | 10/12 | -0.01489 | 7/12 |

### Long Mixed

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8333 | 0.44707 | 0/12 | 0.16966 | 0/12 |
| Arm | 0.4450 | 0.39270 | 0/12 | 0.27927 | 0/12 |
| Raw drone | -0.8381 | 0.03101 | 0/12 | 0.03378 | 0/12 |
| Cartpole | 0.6178 | 0.69704 | 0/12 | 0.70173 | 0/12 |
| Tracker | 0.8873 | 0.24432 | 0/12 | 0.21256 | 0/12 |
| Quad | -0.4538 | 0.05884 | 0/12 | 0.06349 | 0/12 |
| Rover | 0.7079 | 0.46352 | 0/12 | 0.17213 | 0/12 |
| Tray | 0.7696 | 1.54992 | 0/12 | 1.51535 | 0/12 |
| Crane | -0.5720 | 0.25995 | 0/12 | 0.27093 | 0/12 |
| Ring | 0.8919 | 0.47027 | 0/12 | 0.25862 | 0/12 |
| Feedback | 1.3405 | 0.61035 | 0/12 | 0.32066 | 0/12 |
| Reversal | 0.4776 | 0.20695 | 0/12 | -0.01422 | 8/12 |
| Moving | 0.6399 | 0.24976 | 0/12 | 0.21768 | 0/12 |
| Moving benefit | 0.3701 | 0.23446 | 0/12 | 0.21583 | 0/12 |
| Early | 0.6832 | 0.48820 | 0/12 | 0.38863 | 0/12 |
| Late | 0.7551 | 0.33283 | 0/12 | 0.24478 | 0/12 |
| Long lag | 0.2432 | 0.48744 | 0/12 | 0.32663 | 0/12 |
| Change | 0.2903 | 0.45368 | 0/12 | 0.29444 | 0/12 |
| Tanks | 0.8443 | 0.19062 | 0/12 | 0.16298 | 0/12 |
| Tanks after | 0.8026 | 0.22301 | 0/12 | 0.22883 | 0/12 |
| Wheel | -0.4094 | 0.10472 | 4/12 | 0.15230 | 2/12 |

### Long Changing

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8304 | 0.44415 | 0/12 | 0.16673 | 0/12 |
| Arm | 0.4646 | 0.41227 | 0/12 | 0.29885 | 0/12 |
| Raw drone | -0.8365 | 0.03262 | 0/12 | 0.03539 | 0/12 |
| Cartpole | 0.6261 | 0.70543 | 0/12 | 0.71011 | 0/12 |
| Tracker | 0.8743 | 0.23132 | 0/12 | 0.19956 | 0/12 |
| Quad | -0.4551 | 0.05755 | 1/12 | 0.06220 | 0/12 |
| Rover | 0.6318 | 0.38747 | 0/12 | 0.09608 | 3/12 |
| Tray | 0.7411 | 1.52139 | 0/12 | 1.48683 | 0/12 |
| Crane | -0.4835 | 0.34845 | 0/12 | 0.35943 | 0/12 |
| Ring | 0.9312 | 0.50953 | 0/12 | 0.29789 | 0/12 |
| Feedback | 1.3950 | 0.66488 | 0/12 | 0.37519 | 0/12 |
| Reversal | 0.6284 | 0.35777 | 0/12 | 0.13659 | 0/12 |
| Moving | 0.8041 | 0.41394 | 0/12 | 0.38186 | 0/12 |
| Moving benefit | 0.5406 | 0.40495 | 0/12 | 0.38633 | 0/12 |
| Early | 0.6368 | 0.44172 | 0/12 | 0.34215 | 0/12 |
| Late | 0.7324 | 0.31017 | 0/12 | 0.22212 | 0/12 |
| Long lag | 0.2083 | 0.45257 | 0/12 | 0.29177 | 0/12 |
| Change | 0.2735 | 0.43680 | 0/12 | 0.27757 | 0/12 |
| Tanks | 0.8005 | 0.14686 | 0/12 | 0.11922 | 0/12 |
| Tanks after | 0.7459 | 0.16635 | 0/12 | 0.17217 | 0/12 |
| Wheel | -0.5537 | -0.03953 | 7/12 | 0.00805 | 6/12 |
