# Transfer to six held-out tasks with larger bodies

[Protocol and task selection](unseen-design.md) · [Earlier simulator comparison](external.md)

Every controller faces the same six tasks, eight seconds per visit, 96 paired starts per task and both motor delays. The primary score weights each of four domains equally. The score for each task is its native mean reward. These tests use simulated bodies. They do not measure performance on physical robots.

## Matched performance by controller

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No commands | 0.045365 | 0.060417 | 0.045365 | 0.045365 | 0.045914 | 0.044816 | 0.000000 |
| Random | 0.047760 | 0.061388 | 0.047709 | 0.047811 | 0.048764 | 0.046756 | 0.333746 |
| Direct | 0.066586 | 0.080588 | 0.067246 | 0.065926 | 0.063125 | 0.070046 | 0.553517 |
| Physics first | 0.059851 | 0.070931 | 0.058551 | 0.061150 | 0.059705 | 0.059997 | 0.560791 |
| Equal | 0.061640 | 0.072799 | 0.060726 | 0.062554 | 0.060874 | 0.062405 | 0.541578 |
| Visible | 0.064149 | 0.075197 | 0.064245 | 0.064054 | 0.063738 | 0.064561 | 0.566544 |
| Changing | 0.067374 | 0.079888 | 0.068869 | 0.065878 | 0.065152 | 0.069596 | 0.574116 |
| Mixed | 0.065399 | 0.076864 | 0.065921 | 0.064876 | 0.064290 | 0.066508 | 0.566239 |
| Affine | 0.067488 | 0.079464 | 0.068803 | 0.066174 | 0.064653 | 0.070324 | 0.566527 |
| Sparse | 0.067287 | 0.079005 | 0.068046 | 0.066528 | 0.064793 | 0.069781 | 0.553009 |
| Varied | 0.065103 | 0.076662 | 0.063522 | 0.066684 | 0.062671 | 0.067536 | 0.553072 |

| Method | Cheetah | Fish | Hopper | Manipulator |
| --- | ---: | ---: | ---: | ---: |
| No commands | 0.000138 | 0.179179 | 0.001860 | 0.000284 |
| Random | 0.013434 | 0.175295 | 0.001992 | 0.000320 |
| Direct | 0.048858 | 0.214951 | 0.002231 | 0.000303 |
| Physics first | 0.052733 | 0.184519 | 0.001665 | 0.000485 |
| Equal | 0.055877 | 0.188499 | 0.001736 | 0.000446 |
| Visible | 0.061604 | 0.192590 | 0.001994 | 0.000409 |
| Changing | 0.059332 | 0.207755 | 0.002078 | 0.000331 |
| Mixed | 0.061012 | 0.197638 | 0.001949 | 0.000997 |
| Affine | 0.062812 | 0.204750 | 0.002083 | 0.000309 |
| Sparse | 0.063900 | 0.202788 | 0.002092 | 0.000368 |
| Varied | 0.060536 | 0.197586 | 0.001972 | 0.000320 |

## Paired differences

Each interval resamples 12 complete paired blocks. The last column counts blocks with a positive difference. The contrasts are descriptive. No controller qualifies for deployment from these data.

| Comparison | Mean difference [95% interval] | Improved blocks |
| --- | ---: | ---: |
| Physics first − Direct | -0.006735 [-0.011660, -0.001854] | 5 / 12 |
| Equal − Direct | -0.004946 [-0.009872, -0.000083] | 4 / 12 |
| Changing − Visible | 0.003225 [0.000572, 0.006018] | 9 / 12 |
| Mixed − Visible | 0.001250 [-0.000840, 0.003482] | 8 / 12 |
| Affine − Mixed | 0.002090 [0.000283, 0.003912] | 10 / 12 |
| Sparse − Mixed | 0.001888 [-0.000022, 0.003597] | 8 / 12 |
| Varied − Mixed | -0.000296 [-0.002805, 0.002341] | 5 / 12 |
| No commands − Random | -0.002395 [-0.003833, -0.000957] | 3 / 12 |
| Random − No commands | 0.002395 [0.000957, 0.003833] | 9 / 12 |
| Direct − No commands | 0.021221 [0.017782, 0.024583] | 12 / 12 |
| Direct − Random | 0.018826 [0.015584, 0.022002] | 12 / 12 |
| Physics first − No commands | 0.014486 [0.011254, 0.017631] | 12 / 12 |
| Physics first − Random | 0.012091 [0.008638, 0.015176] | 11 / 12 |
| Equal − No commands | 0.016275 [0.013013, 0.019476] | 12 / 12 |
| Equal − Random | 0.013880 [0.010506, 0.016671] | 11 / 12 |
| Visible − No commands | 0.018784 [0.015413, 0.022560] | 12 / 12 |
| Visible − Random | 0.016389 [0.013352, 0.019702] | 12 / 12 |
| Changing − No commands | 0.022009 [0.017514, 0.026219] | 12 / 12 |
| Changing − Random | 0.019614 [0.015912, 0.022887] | 12 / 12 |
| Mixed − No commands | 0.020034 [0.016622, 0.023372] | 12 / 12 |
| Mixed − Random | 0.017639 [0.014444, 0.021099] | 12 / 12 |
| Affine − No commands | 0.022123 [0.018389, 0.025347] | 12 / 12 |
| Affine − Random | 0.019728 [0.016390, 0.022871] | 12 / 12 |
| Sparse − No commands | 0.021922 [0.018099, 0.025800] | 12 / 12 |
| Sparse − Random | 0.019527 [0.016109, 0.023231] | 12 / 12 |
| Varied − No commands | 0.019738 [0.015108, 0.024699] | 12 / 12 |
| Varied − Random | 0.017343 [0.013056, 0.022468] | 12 / 12 |

## Per-task rewards and first contact

Any reward is the fraction of visits with a positive 40 ms reward at least once. Tiny positive rewards count. The packet total sums the 200 interval averages in a visit. The native total sums all simulator steps in the same visit. Both columns show averages across visits. Native step counts vary between tasks, so compare totals within a task.

| Task | Method | Mean | Over idle | Any reward | Packet total | Over idle | Native total | Over idle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cheetah · Run | No commands | 0.000138 | 0.000000 | 100.00% | 0.02759 | 0.00000 | 0.11035 | 0.00000 |
| Cheetah · Run | Random | 0.013434 | 0.013296 | 100.00% | 2.68676 | 2.65917 | 10.74704 | 10.63669 |
| Cheetah · Run | Direct | 0.048858 | 0.048720 | 100.00% | 9.77157 | 9.74399 | 39.08629 | 38.97595 |
| Cheetah · Run | Physics first | 0.052733 | 0.052596 | 100.00% | 10.54669 | 10.51910 | 42.18676 | 42.07642 |
| Cheetah · Run | Equal | 0.055877 | 0.055739 | 100.00% | 11.17546 | 11.14788 | 44.70185 | 44.59150 |
| Cheetah · Run | Visible | 0.061604 | 0.061466 | 100.00% | 12.32083 | 12.29324 | 49.28330 | 49.17295 |
| Cheetah · Run | Changing | 0.059332 | 0.059194 | 100.00% | 11.86631 | 11.83872 | 47.46524 | 47.35489 |
| Cheetah · Run | Mixed | 0.061012 | 0.060874 | 100.00% | 12.20247 | 12.17488 | 48.80987 | 48.69952 |
| Cheetah · Run | Affine | 0.062812 | 0.062674 | 100.00% | 12.56240 | 12.53481 | 50.24960 | 50.13926 |
| Cheetah · Run | Sparse | 0.063900 | 0.063762 | 100.00% | 12.78001 | 12.75243 | 51.12006 | 51.00971 |
| Cheetah · Run | Varied | 0.060536 | 0.060398 | 100.00% | 12.10715 | 12.07956 | 48.42859 | 48.31825 |
| Fish · Upright | No commands | 0.284914 | 0.000000 | 100.00% | 56.98283 | 0.00000 | 56.98283 | 0.00000 |
| Fish · Upright | Random | 0.278427 | -0.006487 | 100.00% | 55.68535 | -1.29748 | 55.68535 | -1.29748 |
| Fish · Upright | Direct | 0.351061 | 0.066147 | 100.00% | 70.21228 | 13.22944 | 70.21228 | 13.22944 |
| Fish · Upright | Physics first | 0.295415 | 0.010501 | 100.00% | 59.08296 | 2.10013 | 59.08296 | 2.10013 |
| Fish · Upright | Equal | 0.301309 | 0.016394 | 100.00% | 60.26171 | 3.27888 | 60.26171 | 3.27888 |
| Fish · Upright | Visible | 0.303264 | 0.018350 | 100.00% | 60.65274 | 3.66990 | 60.65274 | 3.66990 |
| Fish · Upright | Changing | 0.336542 | 0.051628 | 100.00% | 67.30848 | 10.32565 | 67.30848 | 10.32565 |
| Fish · Upright | Mixed | 0.316402 | 0.031488 | 100.00% | 63.28034 | 6.29751 | 63.28034 | 6.29751 |
| Fish · Upright | Affine | 0.328332 | 0.043418 | 100.00% | 65.66639 | 8.68356 | 65.66639 | 8.68356 |
| Fish · Upright | Sparse | 0.324178 | 0.039264 | 100.00% | 64.83564 | 7.85281 | 64.83564 | 7.85281 |
| Fish · Upright | Varied | 0.312875 | 0.027961 | 100.00% | 62.57501 | 5.59218 | 62.57501 | 5.59218 |
| Fish · Swim | No commands | 0.073443 | 0.000000 | 100.00% | 14.68859 | 0.00000 | 14.68859 | 0.00000 |
| Fish · Swim | Random | 0.072164 | -0.001279 | 100.00% | 14.43271 | -0.25588 | 14.43271 | -0.25588 |
| Fish · Swim | Direct | 0.078840 | 0.005397 | 100.00% | 15.76806 | 1.07947 | 15.76806 | 1.07947 |
| Fish · Swim | Physics first | 0.073623 | 0.000180 | 100.00% | 14.72454 | 0.03595 | 14.72454 | 0.03595 |
| Fish · Swim | Equal | 0.075689 | 0.002246 | 100.00% | 15.13788 | 0.44929 | 15.13788 | 0.44929 |
| Fish · Swim | Visible | 0.081916 | 0.008473 | 100.00% | 16.38317 | 1.69458 | 16.38317 | 1.69458 |
| Fish · Swim | Changing | 0.078968 | 0.005525 | 100.00% | 15.79366 | 1.10507 | 15.79366 | 1.10507 |
| Fish · Swim | Mixed | 0.078873 | 0.005430 | 100.00% | 15.77468 | 1.08609 | 15.77468 | 1.08609 |
| Fish · Swim | Affine | 0.081167 | 0.007724 | 100.00% | 16.23349 | 1.54490 | 16.23349 | 1.54490 |
| Fish · Swim | Sparse | 0.081398 | 0.007955 | 100.00% | 16.27963 | 1.59104 | 16.27963 | 1.59104 |
| Fish · Swim | Varied | 0.082296 | 0.008853 | 100.00% | 16.45926 | 1.77067 | 16.45926 | 1.77067 |
| Hopper · Stand | No commands | 0.003568 | 0.000000 | 9.38% | 0.71354 | 0.00000 | 1.42708 | 0.00000 |
| Hopper · Stand | Random | 0.003805 | 0.000238 | 14.58% | 0.76107 | 0.04753 | 1.52214 | 0.09506 |
| Hopper · Stand | Direct | 0.004130 | 0.000562 | 14.06% | 0.82596 | 0.11242 | 1.65192 | 0.22484 |
| Hopper · Stand | Physics first | 0.003213 | -0.000354 | 14.58% | 0.64269 | -0.07085 | 1.28539 | -0.14170 |
| Hopper · Stand | Equal | 0.003226 | -0.000342 | 14.58% | 0.64511 | -0.06843 | 1.29023 | -0.13686 |
| Hopper · Stand | Visible | 0.003859 | 0.000291 | 17.19% | 0.77174 | 0.05820 | 1.54348 | 0.11640 |
| Hopper · Stand | Changing | 0.003790 | 0.000223 | 17.71% | 0.75807 | 0.04453 | 1.51614 | 0.08906 |
| Hopper · Stand | Mixed | 0.003777 | 0.000209 | 17.19% | 0.75532 | 0.04177 | 1.51063 | 0.08355 |
| Hopper · Stand | Affine | 0.003914 | 0.000346 | 17.71% | 0.78274 | 0.06920 | 1.56549 | 0.13841 |
| Hopper · Stand | Sparse | 0.004062 | 0.000494 | 16.67% | 0.81240 | 0.09885 | 1.62479 | 0.19771 |
| Hopper · Stand | Varied | 0.003798 | 0.000230 | 17.71% | 0.75955 | 0.04601 | 1.51911 | 0.09202 |
| Hopper · Hop | No commands | 0.000153 | 0.000000 | 5.21% | 0.03060 | 0.00000 | 0.06121 | 0.00000 |
| Hopper · Hop | Random | 0.000178 | 0.000025 | 10.42% | 0.03558 | 0.00498 | 0.07116 | 0.00995 |
| Hopper · Hop | Direct | 0.000333 | 0.000180 | 11.46% | 0.06660 | 0.03600 | 0.13321 | 0.07200 |
| Hopper · Hop | Physics first | 0.000117 | -0.000036 | 10.42% | 0.02348 | -0.00712 | 0.04696 | -0.01425 |
| Hopper · Hop | Equal | 0.000247 | 0.000094 | 10.42% | 0.04945 | 0.01885 | 0.09891 | 0.03770 |
| Hopper · Hop | Visible | 0.000129 | -0.000024 | 14.06% | 0.02572 | -0.00489 | 0.05144 | -0.00977 |
| Hopper · Hop | Changing | 0.000365 | 0.000212 | 13.54% | 0.07305 | 0.04245 | 0.14610 | 0.08490 |
| Hopper · Hop | Mixed | 0.000121 | -0.000032 | 12.50% | 0.02416 | -0.00644 | 0.04832 | -0.01288 |
| Hopper · Hop | Affine | 0.000252 | 0.000099 | 14.06% | 0.05048 | 0.01988 | 0.10096 | 0.03975 |
| Hopper · Hop | Sparse | 0.000122 | -0.000031 | 13.54% | 0.02443 | -0.00617 | 0.04886 | -0.01235 |
| Hopper · Hop | Varied | 0.000146 | -0.000007 | 13.54% | 0.02925 | -0.00135 | 0.05850 | -0.00270 |
| Manipulator · Bring ball | No commands | 0.000284 | 0.000000 | 90.62% | 0.05671 | 0.00000 | 0.22684 | 0.00000 |
| Manipulator · Bring ball | Random | 0.000320 | 0.000037 | 98.96% | 0.06402 | 0.00731 | 0.25606 | 0.02922 |
| Manipulator · Bring ball | Direct | 0.000303 | 0.000020 | 98.96% | 0.06066 | 0.00395 | 0.24262 | 0.01578 |
| Manipulator · Bring ball | Physics first | 0.000485 | 0.000202 | 98.96% | 0.09702 | 0.04030 | 0.38806 | 0.16122 |
| Manipulator · Bring ball | Equal | 0.000446 | 0.000163 | 98.44% | 0.08927 | 0.03256 | 0.35707 | 0.13022 |
| Manipulator · Bring ball | Visible | 0.000409 | 0.000125 | 98.44% | 0.08177 | 0.02506 | 0.32710 | 0.10026 |
| Manipulator · Bring ball | Changing | 0.000331 | 0.000047 | 98.96% | 0.06612 | 0.00941 | 0.26447 | 0.03763 |
| Manipulator · Bring ball | Mixed | 0.000997 | 0.000713 | 98.44% | 0.19934 | 0.14263 | 0.79735 | 0.57051 |
| Manipulator · Bring ball | Affine | 0.000309 | 0.000026 | 99.48% | 0.06184 | 0.00513 | 0.24735 | 0.02051 |
| Manipulator · Bring ball | Sparse | 0.000368 | 0.000085 | 98.96% | 0.07363 | 0.01692 | 0.29453 | 0.06769 |
| Manipulator · Bring ball | Varied | 0.000320 | 0.000036 | 98.96% | 0.06392 | 0.00721 | 0.25569 | 0.02885 |
