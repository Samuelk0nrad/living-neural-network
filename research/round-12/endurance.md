# Do the viewer controllers keep control for eight rounds?

[Study and criteria](endurance-design.md) · [Failure counts](stability.md) · [Viewer](live.md) · [Reproduction](reproduce.md)

These are 9,408 uninterrupted 160-second visits using the seven installed files in this comparison. Each visits seven bodies with 96 starts and two motor delays. Each round is 20 seconds. At the boundary the viewer clears the score display and keeps the physical state, controller history and pending commands. A simulator fall or crash can still restart the body.

## Reward over the last 80 seconds

The primary comparison covers seconds 80–160. Each body and delay has equal weight. Fit 460 and Rank act every 80 ms. The direct controllers act every 40 ms. A change between those families includes the difference in control frequency.

| Viewer file | First 20 s | 80–160 s | Late at 0 ms | Late at 40 ms | Whole 160 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | -0.0734 | 0.0018 | 0.0661 | -0.0624 | -0.0098 |
| Rank | 0.0625 | 0.0852 | 0.1013 | 0.0691 | 0.0820 |
| Joint | 0.2362 | 0.2512 | 0.2569 | 0.2454 | 0.2497 |
| Mixed | 0.2752 | 0.2757 | 0.2907 | 0.2607 | 0.2781 |
| Long | 0.2949 | 0.2926 | 0.2773 | 0.3079 | 0.2960 |
| Long Mixed | 0.3022 | 0.3005 | 0.3036 | 0.2974 | 0.2969 |
| Long Changing | 0.2747 | 0.2732 | 0.2910 | 0.2554 | 0.2733 |

| Long Changing minus | Late reward change [95% interval] | Blocks up | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Rank | 0.1881 [0.1807, 0.1958] | 12/12 | 0.00073 | yes |
| Fit 460 | 0.2714 [0.2594, 0.2833] | 12/12 | 0.00073 | yes |
| Long Mixed | -0.0273 [-0.0355, -0.0189] | 1/12 | 0.99976 | no |

Intervals resample twelve groups of eight starts for the same files. Three one-sided paired tests share a Holm correction. These comparisons describe performance on new starts. They do not measure variation from retraining or replace the original qualification tests.

## Each round in time order

| Viewer file | 0–20 s | 20–40 s | 40–60 s | 60–80 s | 80–100 s | 100–120 s | 120–140 s | 140–160 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | -0.0734 | -0.0032 | -0.0087 | -0.0002 | 0.0019 | 0.0023 | 0.0010 | 0.0021 |
| Rank | 0.0625 | 0.0893 | 0.0779 | 0.0860 | 0.0826 | 0.0809 | 0.0863 | 0.0909 |
| Joint | 0.2362 | 0.2572 | 0.2498 | 0.2501 | 0.2444 | 0.2425 | 0.2577 | 0.2600 |
| Mixed | 0.2752 | 0.2872 | 0.2789 | 0.2808 | 0.2774 | 0.2732 | 0.2710 | 0.2813 |
| Long | 0.2949 | 0.3033 | 0.2981 | 0.3012 | 0.2972 | 0.2914 | 0.2960 | 0.2858 |
| Long Mixed | 0.3022 | 0.2929 | 0.2862 | 0.2922 | 0.2994 | 0.3005 | 0.3021 | 0.3001 |
| Long Changing | 0.2747 | 0.2798 | 0.2652 | 0.2736 | 0.2728 | 0.2755 | 0.2733 | 0.2712 |

## Whole-visit reward by body

| Viewer file | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | 0.2956 | -0.0029 | -0.8661 | -0.2724 | 0.5749 | -0.5540 | 0.7567 |
| Rank | 0.7166 | 0.0630 | -0.8673 | -0.2198 | 0.6515 | -0.5673 | 0.7975 |
| Joint | 0.8591 | 0.2029 | -0.8161 | 0.3422 | 0.8280 | -0.4891 | 0.8212 |
| Mixed | 0.9019 | 0.2976 | -0.8446 | 0.4534 | 0.8532 | -0.4984 | 0.7839 |
| Long | 0.8829 | 0.3451 | -0.8378 | 0.4207 | 0.8990 | -0.5376 | 0.8996 |
| Long Mixed | 0.8836 | 0.3720 | -0.8405 | 0.4287 | 0.8899 | -0.5160 | 0.8611 |
| Long Changing | 0.8422 | 0.4095 | -0.8358 | 0.4050 | 0.8372 | -0.5200 | 0.7748 |

## First failure and subsequent events

Only these three bodies count failures. Each row covers 192 visits. First event gives the mean time through the 80 ms frame containing the first crash or fall, capped at 160 seconds for visits with no event. A final-frame event counts as a failure. The final column counts failures after the first within each visit. These are descriptive readings of the same visits.

### Raw drone

| Viewer file | First event (s) | Clear at 20 s | Clear at 80 s | Clear at 160 s | All events | Later events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | 0.82 | 0.0% | 0.0% | 0.0% | 18818 | 18626 |
| Rank | 0.76 | 0.0% | 0.0% | 0.0% | 18960 | 18768 |
| Joint | 0.89 | 0.0% | 0.0% | 0.0% | 15048 | 14856 |
| Mixed | 0.83 | 0.0% | 0.0% | 0.0% | 17743 | 17551 |
| Long | 0.73 | 0.0% | 0.0% | 0.0% | 16485 | 16293 |
| Long Mixed | 0.76 | 0.0% | 0.0% | 0.0% | 17051 | 16859 |
| Long Changing | 0.70 | 0.0% | 0.0% | 0.0% | 16526 | 16334 |

### Cartpole

| Viewer file | First event (s) | Clear at 20 s | Clear at 80 s | Clear at 160 s | All events | Later events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | 2.56 | 0.0% | 0.0% | 0.0% | 18673 | 18481 |
| Rank | 2.99 | 0.0% | 0.0% | 0.0% | 17860 | 17668 |
| Joint | 6.50 | 0.5% | 0.0% | 0.0% | 9185 | 8993 |
| Mixed | 10.87 | 10.4% | 0.0% | 0.0% | 7378 | 7186 |
| Long | 8.52 | 3.1% | 0.0% | 0.0% | 7936 | 7744 |
| Long Mixed | 10.78 | 6.8% | 0.0% | 0.0% | 7808 | 7616 |
| Long Changing | 8.31 | 1.6% | 0.0% | 0.0% | 8142 | 7950 |

### Quad

| Viewer file | First event (s) | Clear at 20 s | Clear at 80 s | Clear at 160 s | All events | Later events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | 1.50 | 0.0% | 0.0% | 0.0% | 16159 | 15967 |
| Rank | 1.60 | 0.0% | 0.0% | 0.0% | 16515 | 16323 |
| Joint | 1.91 | 0.0% | 0.0% | 0.0% | 13891 | 13699 |
| Mixed | 1.92 | 0.0% | 0.0% | 0.0% | 14305 | 14113 |
| Long | 1.75 | 0.0% | 0.0% | 0.0% | 15373 | 15181 |
| Long Mixed | 1.84 | 0.0% | 0.0% | 0.0% | 14860 | 14668 |
| Long Changing | 1.84 | 0.0% | 0.0% | 0.0% | 14827 | 14635 |
