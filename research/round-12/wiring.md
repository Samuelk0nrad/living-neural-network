# Was the motor mapping remembered?

[Overview](README.md) · [Paired wiring design](wiring-design.md) · [Independent repeats](consequences.md)

Pilot W and four continuations, 16 new starts beginning at 336000, seven primary bodies, two motor delays. Each pair visits exactly the same physical states. Only the sign of earlier motor commands differs. Both last commands are zero. Exchange only the hidden state when the controller first acts freely.

Positive memory gain means the correct history improved the first decision. Score the next 160 ms with subsequent control active or coasting at zero motor output. Means over a single training parent cannot establish a learning effect.

| Pilot | Lag | Initial | Silent | After pulses | Coast gain | Memory distance | Motor distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.000000 | 0.000000 | 0.043964 | 0.044239 | 0.35558 | 1.35218 |
| W3072 | 40 | 0.000000 | 0.000000 | 0.026209 | 0.032307 | 0.36424 | 1.34577 |
| BO3072 | 0 | 0.000000 | 0.000000 | 0.049042 | 0.046324 | 0.35555 | 1.49132 |
| BO3072 | 40 | 0.000000 | 0.000000 | 0.026694 | 0.031307 | 0.36153 | 1.40659 |
| BX3072 | 0 | 0.000000 | 0.000000 | 0.045533 | 0.045904 | 0.35707 | 1.49779 |
| BX3072 | 40 | 0.000000 | 0.000000 | 0.025320 | 0.030410 | 0.35910 | 1.39409 |
| BY3072 | 0 | 0.000000 | 0.000000 | 0.046383 | 0.046025 | 0.36519 | 1.49738 |
| BY3072 | 40 | 0.000000 | 0.000000 | 0.025770 | 0.030934 | 0.36757 | 1.43953 |
| BZ3072 | 0 | 0.000000 | 0.000000 | 0.048287 | 0.047275 | 0.35960 | 1.49307 |
| BZ3072 | 40 | 0.000000 | 0.000000 | 0.027280 | 0.031645 | 0.36228 | 1.42008 |

## What did the model know?

For two new opposite pulses compare the forecast order with the order of the measured returns. Proximity asks whether the better pulse is closer to the model’s actual command. Score both against the same rewards. Equal counts every unequal pair equally. The other order and proximity columns weight larger realized differences more heavily. Without experience there is no way to tell the two wirings apart on the coasting task. A blank indicates that all physical outcomes tied.

| Pilot | Lag | Test | Initial order | Silent order | After pulses | Equal | Proximity | Both signs right | Leave out one body |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | first | 0.5000 | 0.5000 | 0.2033 | 0.3929 | 0.9279 | 0.1939 | 0.1816 to 0.2345 |
| W3072 | 0 | coast | 0.5000 | 0.5000 | 0.2580 | 0.3827 | 0.8753 | 0.1837 | 0.2108 to 0.2849 |
| W3072 | 0 | closed | 0.5353 | 0.5597 | 0.2761 | 0.4235 | 0.9490 | 0.2065 | 0.2273 to 0.3191 |
| W3072 | 40 | first | — | — | — | — | — | — | — |
| W3072 | 40 | coast | 0.5000 | 0.5000 | 0.5236 | 0.4278 | 0.8622 | 0.1649 | 0.4570 to 0.5456 |
| W3072 | 40 | closed | 0.5091 | 0.4988 | 0.5425 | 0.4278 | 0.8471 | 0.1579 | 0.4426 to 0.5929 |
| BO3072 | 0 | first | 0.5000 | 0.5000 | 0.6513 | 0.5459 | 0.9457 | 0.3061 | 0.5938 to 0.7243 |
| BO3072 | 0 | coast | 0.5000 | 0.5000 | 0.5173 | 0.5255 | 0.8899 | 0.2857 | 0.4663 to 0.6582 |
| BO3072 | 0 | closed | 0.5585 | 0.3765 | 0.4440 | 0.5459 | 0.9663 | 0.3021 | 0.3842 to 0.7033 |
| BO3072 | 40 | first | — | — | — | — | — | — | — |
| BO3072 | 40 | coast | 0.5000 | 0.5000 | 0.4690 | 0.5258 | 0.8731 | 0.2784 | 0.4122 to 0.5307 |
| BO3072 | 40 | closed | 0.5024 | 0.4233 | 0.5673 | 0.5361 | 0.7898 | 0.2947 | 0.5089 to 0.6238 |
| BX3072 | 0 | first | 0.5000 | 0.5000 | 0.9265 | 0.6837 | 0.9395 | 0.5204 | 0.8883 to 0.9400 |
| BX3072 | 0 | coast | 0.5000 | 0.5000 | 0.8761 | 0.6939 | 0.8810 | 0.5306 | 0.7986 to 0.9534 |
| BX3072 | 0 | closed | 0.5606 | 0.4522 | 0.9220 | 0.7092 | 0.9591 | 0.5464 | 0.9029 to 0.9322 |
| BX3072 | 40 | first | — | — | — | — | — | — | — |
| BX3072 | 40 | coast | 0.5000 | 0.5000 | 0.7999 | 0.6392 | 0.8012 | 0.4536 | 0.6037 to 0.9175 |
| BX3072 | 40 | closed | 0.5034 | 0.4997 | 0.7955 | 0.6598 | 0.7883 | 0.4842 | 0.6818 to 0.8799 |
| BY3072 | 0 | first | 0.5000 | 0.5000 | 0.9039 | 0.6480 | 0.9491 | 0.4592 | 0.8898 to 0.9113 |
| BY3072 | 0 | coast | 0.5000 | 0.5000 | 0.8652 | 0.6480 | 0.8904 | 0.4592 | 0.7808 to 0.9401 |
| BY3072 | 0 | closed | 0.5107 | 0.5184 | 0.9171 | 0.6582 | 0.9633 | 0.4787 | 0.8952 to 0.9222 |
| BY3072 | 40 | first | — | — | — | — | — | — | — |
| BY3072 | 40 | coast | 0.5000 | 0.5000 | 0.7903 | 0.6443 | 0.8025 | 0.4845 | 0.5846 to 0.9051 |
| BY3072 | 40 | closed | 0.4973 | 0.4972 | 0.7677 | 0.6753 | 0.7702 | 0.5161 | 0.6648 to 0.8511 |
| BZ3072 | 0 | first | 0.5000 | 0.5000 | 0.9178 | 0.6531 | 0.9486 | 0.5102 | 0.8748 to 0.9510 |
| BZ3072 | 0 | coast | 0.5000 | 0.5000 | 0.8689 | 0.6633 | 0.8913 | 0.5204 | 0.7868 to 0.9448 |
| BZ3072 | 0 | closed | 0.5596 | 0.4685 | 0.9206 | 0.6735 | 0.9671 | 0.5312 | 0.8944 to 0.9342 |
| BZ3072 | 40 | first | — | — | — | — | — | — | — |
| BZ3072 | 40 | coast | 0.5000 | 0.5000 | 0.7879 | 0.6237 | 0.8730 | 0.4639 | 0.5799 to 0.9024 |
| BZ3072 | 40 | closed | 0.5006 | 0.5035 | 0.7660 | 0.6392 | 0.7942 | 0.4787 | 0.6606 to 0.8458 |

First measures the initial 40 ms. Coast keeps subsequent motors at zero. Closed restores the actual policy with real readings. Both signs right counts strict correct directions on both wirings at probes where the true preference reverses. The last column recomputes forecast order after dropping one complete body at a time.
