# Private computation with the same spending by age and life

[Exchange design](spare-exchange-design.md) · [Other timing controls](spare.md)

Each controller receives the same real readings on the same clock until its actions diverge. Replaying its original counts reproduced its measured outcomes exactly. We then exchanged which life got each number of private calls, preserving the frequency of zero, one and two calls both within each life and at each packet across lives.

Gain is requested minus exchanged reward. The three exchanges are averaged within a visit. Wins count starts with positive mean gain across bodies and delays. Changed counts individual life and packet assignments across the three exchanges. All eight pilots used one parent.

## Seven main bodies

| Training | Requested | Exchanged | Gain | 0 ms gain | 40 ms gain | Last 10 s gain | Wins | Calls per packet | Changed | Fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Available | 0.28643 | 0.27009 | 0.01634 | 0.03836 | -0.00567 | 0.01238 | 12/16 | 1.3187 | 172807/336000 | 0.51431 |
| Metered | 0.29651 | 0.27849 | 0.01803 | 0.01919 | 0.01687 | 0.01822 | 10/16 | 0.6244 | 181331/336000 | 0.53968 |
| Interrupted | 0.27133 | 0.28680 | -0.01548 | -0.00880 | -0.02216 | -0.01202 | 5/16 | 0.4252 | 149167/336000 | 0.44395 |
| Limited | 0.27500 | 0.27511 | -0.00012 | 0.01126 | -0.01149 | -0.00356 | 7/16 | 0.2391 | 102324/336000 | 0.30454 |
| Marked | 0.28208 | 0.26926 | 0.01281 | 0.01839 | 0.00724 | 0.01314 | 11/16 | 0.5488 | 169328/336000 | 0.50395 |
| Marked limited | 0.29280 | 0.29838 | -0.00558 | -0.00293 | -0.00823 | -0.00761 | 9/16 | 0.1928 | 88053/336000 | 0.26206 |
| Damped | 0.29722 | 0.29547 | 0.00175 | 0.00699 | -0.00350 | -0.00032 | 9/16 | 0.2859 | 115742/336000 | 0.34447 |
| Damped limited | 0.28434 | 0.29077 | -0.00643 | -0.00276 | -0.01011 | -0.00849 | 6/16 | 0.1749 | 82342/336000 | 0.24507 |

| Training | Exchange 1 gain | Exchange 2 gain | Exchange 3 gain | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Available | 0.02753 | 0.00284 | 0.01865 | -0.02274 | 0.09916 | 0.00606 | -0.00085 | 0.00307 | 0.00927 | 0.02042 |
| Metered | -0.00513 | 0.02299 | 0.03623 | 0.02232 | 0.00019 | 0.00847 | 0.07511 | 0.00138 | -0.00128 | 0.02000 |
| Interrupted | -0.01308 | -0.01765 | -0.01571 | -0.02495 | -0.08041 | 0.00417 | 0.00534 | 0.00278 | 0.00239 | -0.01766 |
| Limited | 0.01186 | -0.00311 | -0.00911 | 0.00320 | -0.01759 | 0.00016 | -0.00475 | -0.00143 | -0.00707 | 0.02665 |
| Marked | 0.01661 | 0.01610 | 0.00573 | 0.02515 | 0.00950 | 0.00417 | 0.02827 | 0.00487 | 0.00508 | 0.01265 |
| Marked limited | 0.00304 | -0.00684 | -0.01294 | 0.00622 | -0.00425 | -0.00280 | -0.04456 | -0.00927 | 0.00070 | 0.01491 |
| Damped | 0.00168 | 0.00792 | -0.00436 | -0.01690 | 0.02669 | -0.00031 | -0.01547 | 0.00135 | -0.00588 | 0.02274 |
| Damped limited | -0.00174 | -0.00438 | -0.01319 | 0.03155 | -0.04461 | -0.00326 | -0.01470 | -0.00196 | 0.00081 | -0.01287 |

## Four additional bodies

| Training | Requested | Exchanged | Gain | 0 ms gain | 40 ms gain | Last 10 s gain | Wins | Calls per packet | Changed | Fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Available | 0.05393 | 0.06250 | -0.00858 | 0.01695 | -0.03411 | 0.00331 | 8/16 | 1.3408 | 99628/192000 | 0.51890 |
| Metered | 0.03403 | 0.03816 | -0.00413 | -0.02351 | 0.01526 | -0.01527 | 8/16 | 0.6533 | 104270/192000 | 0.54307 |
| Interrupted | 0.00803 | 0.00726 | 0.00076 | -0.00345 | 0.00498 | 0.00118 | 10/16 | 0.4045 | 82461/192000 | 0.42948 |
| Limited | 0.00834 | 0.05543 | -0.04709 | -0.05186 | -0.04233 | -0.06223 | 3/16 | 0.2368 | 58187/192000 | 0.30306 |
| Marked | 0.05194 | 0.03890 | 0.01304 | 0.02636 | -0.00028 | 0.01336 | 10/16 | 0.5911 | 98249/192000 | 0.51171 |
| Marked limited | 0.04104 | 0.05450 | -0.01346 | 0.00951 | -0.03643 | -0.01885 | 8/16 | 0.2037 | 51653/192000 | 0.26903 |
| Damped | 0.05544 | 0.04636 | 0.00908 | 0.01769 | 0.00048 | 0.01859 | 10/16 | 0.3118 | 68576/192000 | 0.35717 |
| Damped limited | 0.03612 | 0.02013 | 0.01599 | 0.01345 | 0.01854 | 0.01115 | 9/16 | 0.1902 | 48985/192000 | 0.25513 |

| Training | Exchange 1 gain | Exchange 2 gain | Exchange 3 gain | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Available | 0.00089 | 0.01364 | -0.04026 | 0.02013 | -0.00899 | 0.00080 | -0.04625 |
| Metered | 0.02165 | -0.02246 | -0.01157 | 0.03241 | -0.01393 | -0.00034 | -0.03466 |
| Interrupted | 0.00027 | 0.00530 | -0.00328 | -0.01999 | -0.00206 | -0.00233 | 0.02744 |
| Limited | -0.03699 | -0.06133 | -0.04296 | -0.07506 | -0.04980 | -0.00515 | -0.05836 |
| Marked | 0.01426 | 0.01725 | 0.00761 | -0.01254 | 0.03906 | -0.00043 | 0.02607 |
| Marked limited | -0.00617 | -0.03462 | 0.00042 | -0.03429 | 0.02367 | -0.00073 | -0.04249 |
| Damped | 0.02833 | 0.00117 | -0.00225 | -0.01332 | 0.04668 | -0.00379 | 0.00676 |
| Damped limited | 0.01773 | 0.01683 | 0.01343 | 0.00380 | 0.00175 | 0.00118 | 0.05725 |

The exchange changes temporal order and removes some state dependence. A gain can reflect either effect. These controls reuse complete visits and cannot be deployed online. One parent, sixteen starts and three randomizations cannot establish that the schedule generalizes to new training runs or that it implements planning.
