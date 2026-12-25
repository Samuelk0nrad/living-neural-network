# Learning from unfamiliar reward messages

[Design and limits](feedback-design.md) · [Larger bodies](unseen.md) · [Intervention scores](external.md)

We changed the training message without changing the optimization score. All four treatments used the same twelve starting networks as the [hidden goal study](utility-design.md). Mixed is the original baseline. The other three change only the range or availability of reward feedback. None changes the controller at evaluation.

## Transfer to the six held-out tasks

The following means average the four larger-body domains equally. The comparisons use identical starts, native rewards, motor lags and treatment seeds. Intervals describe paired differences over training blocks. Earlier scores had already informed the design of the interventions. We reserved these larger tasks until the design was fixed.

| Training | Score | Over Mixed [95% interval] | Improved blocks | Over idle | Over random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0.065399 | — | — | 0.020034 | 0.017639 |
| Affine | 0.067488 | 0.002090 [0.000283, 0.003912] | 10 / 12 | 0.022123 | 0.019728 |
| Sparse | 0.067287 | 0.001888 [-0.000022, 0.003597] | 8 / 12 | 0.021922 | 0.019527 |
| Varied | 0.065103 | -0.000296 [-0.002805, 0.002341] | 5 / 12 | 0.019738 | 0.017343 |

## Retaining project skills

| Training | Main seven | Other four | 0 ms | 40 ms | Failures on main seven | Before reversal | First two seconds | After reversal | Stale feedback | Feedback benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0.261959 | 0.022481 | 0.285543 | 0.238375 | 4726 | 0.541070 | -0.102229 | 0.488949 | -0.511909 | 1.000858 |
| Affine | 0.261467 | 0.022599 | 0.285460 | 0.237474 | 4714 | 0.503592 | -0.168106 | 0.431959 | -0.516685 | 0.948644 |
| Sparse | 0.252766 | 0.010566 | 0.278232 | 0.227300 | 4705 | 0.452748 | -0.114633 | 0.386804 | -0.491526 | 0.878330 |
| Varied | 0.254273 | -0.023195 | 0.271208 | 0.237338 | 4676 | 0.421142 | -0.197963 | 0.319512 | -0.490641 | 0.810153 |

| Training minus Mixed | Main seven | Other four | After reversal | Feedback benefit |
| --- | ---: | ---: | ---: | ---: |
| Affine | -0.000493 [-0.014925, 0.013480] | 0.000118 [-0.031569, 0.032231] | -0.056990 [-0.079673, -0.038634] | -0.052214 [-0.073280, -0.030592] |
| Sparse | -0.009193 [-0.022838, 0.003454] | -0.011915 [-0.054818, 0.029983] | -0.102145 [-0.127179, -0.079572] | -0.122528 [-0.148940, -0.098408] |
| Varied | -0.007686 [-0.014338, -0.001849] | -0.045676 [-0.085708, -0.009040] | -0.169437 [-0.212600, -0.128184] | -0.190705 [-0.235557, -0.147983] |

| Training | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0.748175 | 0.360680 | -0.819764 | 0.525838 | 0.861490 | -0.467234 | 0.624530 | 0.476870 | -0.681884 | 0.808108 | -0.513170 |
| Affine | 0.759792 | 0.349937 | -0.813257 | 0.518323 | 0.863127 | -0.476610 | 0.628956 | 0.484349 | -0.700084 | 0.819777 | -0.513644 |
| Sparse | 0.735970 | 0.353245 | -0.815493 | 0.508497 | 0.862078 | -0.471269 | 0.596333 | 0.429981 | -0.714575 | 0.817127 | -0.490269 |
| Varied | 0.734168 | 0.363755 | -0.822085 | 0.527332 | 0.862058 | -0.473805 | 0.588487 | 0.349627 | -0.740440 | 0.817886 | -0.519854 |

## Four reward messages on the original external suite

These diagnostic draws differ from the original transfer comparison. We keep the original score and change only what reaches the actor. Positive and muted feedback have identical histories up to the first positive reward. A first hit is any positive reward, including very small ones. The hit fraction gives each task equal weight here. The other columns give each domain equal weight.

| Training | Any reward | Positive | Centered | Signed | Muted | Positive minus muted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 48.14% | 0.083687 | 0.071331 | 0.084301 | 0.040306 | 0.043382 [0.030654, 0.057487] |
| Affine | 49.63% | 0.076776 | 0.072606 | 0.080135 | 0.039577 | 0.037199 [0.024604, 0.051947] |
| Sparse | 48.81% | 0.079396 | 0.069969 | 0.076550 | 0.041988 | 0.037408 [0.027233, 0.047746] |
| Varied | 49.70% | 0.079239 | 0.069108 | 0.083736 | 0.046086 | 0.033153 [0.024841, 0.041476] |

The training objective still provided a dense gradient. This measures deployment under different feedback conditions. Learning when there is no dense objective even during training remains open.
