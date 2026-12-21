# Does learning how to combine sensor readings improve control?

**Keep the existing recommendation.** No setting passed all three comparisons.
The [rule](density-protocol.md) was fixed at `6989e0d` before training.
These six training seeds (340–345) and 24 starts (44000–44023) have
informed many earlier decisions. This screen cannot establish transfer
to a new mechanism or select a checkpoint for the viewer.

At each seed all settings used the same 32,768 simulated visits. Each
of the 126 new fits used 8,192 updates with batches of 256 command
pairs. The 18 standard square-root controls match the
[earlier GPU study](scale.md) in recorded weight hashes,
data hashes, training traces, timing and visits. All GPU models use
Adaptive 8/16. The two [CPU controls](memory.md) use the original fits.

Training layouts have 1, 2, 4 and 6 sensors or 1, 2, 12 and 36.
The extra readings mix existing measurements in a different way for
each episode, fixed across the full path and both simulated branches.
They provide no new evidence about the world. The evaluation bodies
retain their own sensors, goals and motors throughout.

Higher reward is better. Means weight seven bodies equally, with four
starts per body, fit and timing. Each visit uses 250 decisions and
5,000 proposals over 20 seconds. Fits count wins out of six at ordinary
timing and with 40 ms delay. Failure triples give planar crashes, cart
falls and quad crashes. A positive change in failures is worse.

## Which part of the change helped?

These diagnostics hold the movement architecture fixed while training
the entire model again for each setting. Each pass requires
higher means and at least four paired wins at both timings, plus a
positive minimum gain over both timings after omitting any one body.
The same paired visits contribute to several comparisons. A diagnostic
pass alone cannot nominate a setting.

### Changing the power

**5 of 18** matched comparisons passed. Subtract square root on the same sensor set.
Each summary row averages the three movement models. Passes count
the individual models that cleared the timing, pair and omission checks.

| Change | Ordinary | 40 ms | Passes |
| --- | ---: | ---: | ---: |
| Standard, mean | -0.01278 | -0.01106 | 0/3 |
| Standard, one power | -0.00853 | -0.00695 | 0/3 |
| Standard, 24 powers | -0.01549 | -0.00765 | 0/3 |
| Expanded, mean | +0.01340 | +0.03147 | 2/3 |
| Expanded, one power | +0.00384 | +0.02158 | 1/3 |
| Expanded, 24 powers | +0.01443 | +0.02658 | 2/3 |

<details>
<summary>Every matched model, including failures</summary>

| Setting | Control | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Pass |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Standard, mean, original | Standard, square root, original | -0.00601 | -0.01274 | 3 / 2 | +4 / -16 / -4 | +0 / -6 / -1 | -0.01602 | Cart and pole | No |
| Standard, mean, attention | Standard, square root, attention | -0.01231 | +0.00702 | 1 / 4 | -1 / -15 / +0 | -1 / +0 / -3 | -0.00797 | Cart and pole | No |
| Standard, mean, signed | Standard, square root, signed | -0.02003 | -0.02745 | 1 / 0 | +6 / +12 / -1 | -1 / +10 / -3 | -0.02760 | Tracker | No |
| Standard, one power, original | Standard, square root, original | -0.00804 | -0.00178 | 2 / 3 | +0 / +7 / +0 | +0 / -7 / -3 | -0.00767 | Quadcopter | No |
| Standard, one power, attention | Standard, square root, attention | -0.00349 | +0.00286 | 4 / 4 | +3 / -1 / +0 | -4 / +1 / -2 | -0.00219 | Rover | No |
| Standard, one power, signed | Standard, square root, signed | -0.01405 | -0.02193 | 2 / 0 | +9 / +6 / +2 | +7 / +9 / +1 | -0.02116 | Quadcopter | No |
| Standard, 24 powers, original | Standard, square root, original | -0.00778 | -0.00027 | 2 / 4 | +2 / +2 / +7 | -7 / -10 / +2 | -0.00615 | Reaching arm | No |
| Standard, 24 powers, attention | Standard, square root, attention | -0.01150 | +0.00012 | 2 / 1 | +1 / +15 / +2 | -7 / +3 / +2 | -0.00790 | Rover | No |
| Standard, 24 powers, signed | Standard, square root, signed | -0.02721 | -0.02278 | 1 / 0 | +3 / +13 / +0 | +10 / +4 / -2 | -0.02990 | Tracker | No |
| Expanded, mean, original | Expanded, square root, original | +0.02197 | +0.02643 | 5 / 5 | +6 / +24 / -10 | -2 / +18 / -6 | +0.00286 | Rover | Yes |
| Expanded, mean, attention | Expanded, square root, attention | +0.02058 | +0.02966 | 4 / 5 | -3 / +19 / -7 | -3 / +23 / -1 | +0.01386 | Rover | Yes |
| Expanded, mean, signed | Expanded, square root, signed | -0.00236 | +0.03832 | 4 / 4 | -2 / +37 / -2 | -4 / +14 / +9 | +0.00196 | Rover | No |
| Expanded, one power, original | Expanded, square root, original | -0.00107 | +0.03633 | 3 / 5 | +10 / +38 / -11 | +0 / +17 / -2 | -0.00130 | Rover | No |
| Expanded, one power, attention | Expanded, square root, attention | +0.01332 | +0.01372 | 5 / 4 | -3 / +9 / -7 | +1 / +22 / -1 | +0.00520 | Telescoping arm | Yes |
| Expanded, one power, signed | Expanded, square root, signed | -0.00073 | +0.01468 | 2 / 4 | +1 / +47 / -6 | -4 / +32 / +5 | -0.00881 | Telescoping arm | No |
| Expanded, 24 powers, original | Expanded, square root, original | -0.00250 | +0.01540 | 4 / 4 | +1 / +27 / -5 | -4 / +5 / -6 | -0.00593 | Rover | No |
| Expanded, 24 powers, attention | Expanded, square root, attention | +0.03733 | +0.03274 | 5 / 5 | -6 / -22 / -3 | +2 / +14 / +2 | +0.02129 | Telescoping arm | Yes |
| Expanded, 24 powers, signed | Expanded, square root, signed | +0.00846 | +0.03161 | 4 / 5 | +1 / +40 / -3 | +0 / +13 / +6 | +0.00662 | Rover | Yes |

</details>

### Adding correlated sensors

**0 of 12** matched comparisons passed. Subtract the standard set under the same rule.
Each summary row averages the three movement models. Passes count
the individual models that cleared the timing, pair and omission checks.

| Change | Ordinary | 40 ms | Passes |
| --- | ---: | ---: | ---: |
| Expanded, square root | -0.03234 | -0.06651 | 0/3 |
| Expanded, mean | -0.00616 | -0.02398 | 0/3 |
| Expanded, one power | -0.01997 | -0.03798 | 0/3 |
| Expanded, 24 powers | -0.00242 | -0.03228 | 0/3 |

<details>
<summary>Every matched model, including failures</summary>

| Setting | Control | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Pass |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Expanded, square root, original | Standard, square root, original | -0.03692 | -0.05790 | 0 / 0 | -1 / -48 / +7 | +0 / -27 / +2 | -0.08008 | Cart and pole | No |
| Expanded, square root, attention | Standard, square root, attention | -0.03664 | -0.06605 | 0 / 1 | +6 / -22 / +7 | -1 / -24 / -2 | -0.07414 | Cart and pole | No |
| Expanded, square root, signed | Standard, square root, signed | -0.02346 | -0.07557 | 1 / 0 | +8 / -45 / +5 | +7 / -19 / -5 | -0.07804 | Cart and pole | No |
| Expanded, mean, original | Standard, mean, original | -0.00894 | -0.01873 | 1 / 4 | +1 / -8 / +1 | -2 / -3 / -3 | -0.02108 | Rover | No |
| Expanded, mean, attention | Standard, mean, attention | -0.00375 | -0.04342 | 3 / 1 | +4 / +12 / +0 | -3 / -1 / +0 | -0.03685 | Reaching arm | No |
| Expanded, mean, signed | Standard, mean, signed | -0.00579 | -0.00980 | 3 / 1 | +0 / -20 / +4 | +4 / -15 / +7 | -0.02287 | Cart and pole | No |
| Expanded, one power, original | Standard, one power, original | -0.02995 | -0.01979 | 1 / 1 | +9 / -17 / -4 | +0 / -3 / +3 | -0.03438 | Rover | No |
| Expanded, one power, attention | Standard, one power, attention | -0.01982 | -0.05519 | 1 / 0 | +0 / -12 / +0 | +4 / -3 / -1 | -0.04933 | Cart and pole | No |
| Expanded, one power, signed | Standard, one power, signed | -0.01014 | -0.03896 | 2 / 1 | +0 / -4 / -3 | -4 / +4 / -1 | -0.02990 | Cart and pole | No |
| Expanded, 24 powers, original | Standard, 24 powers, original | -0.03164 | -0.04223 | 2 / 0 | -2 / -23 / -5 | +3 / -12 / -6 | -0.05344 | Cart and pole | No |
| Expanded, 24 powers, attention | Standard, 24 powers, attention | +0.01218 | -0.03343 | 4 / 1 | -1 / -59 / +2 | +8 / -13 / -2 | -0.03556 | Cart and pole | No |
| Expanded, 24 powers, signed | Standard, 24 powers, signed | +0.01220 | -0.02118 | 4 / 1 | +6 / -18 / +2 | -3 / -10 / +3 | -0.01598 | Cart and pole | No |

</details>

## What did the models learn about sensor count?

The initial reward estimate sums each feature over S readings and
divides by S raised to power p. Square root fixes p at 0.5. Mean
fixes it at 1. Each learned power starts at 0.5. The temporary
reward fit keeps its existing normalization throughout.

The range covers all learned powers over six fits. Each fit column
shows its single power or the average of its 24 feature powers.
Features can have different roles across fits. A mean near 1 does
not guarantee [invariance to exact copies](channel-density.md).

| Setting | Range | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard, one power, original | 0.7995 to 0.8490 | 0.7995 | 0.8056 | 0.8077 | 0.8326 | 0.8157 | 0.8490 |
| Standard, one power, attention | 0.8109 to 0.8676 | 0.8109 | 0.8174 | 0.8332 | 0.8676 | 0.8155 | 0.8509 |
| Standard, one power, signed | 0.8228 to 0.8787 | 0.8228 | 0.8305 | 0.8410 | 0.8787 | 0.8422 | 0.8512 |
| Standard, 24 powers, original | 0.4148 to 1.8322 | 0.7786 | 0.7663 | 0.8539 | 0.7958 | 0.7456 | 0.7633 |
| Standard, 24 powers, attention | 0.4415 to 1.6996 | 0.7976 | 0.7879 | 0.8530 | 0.8247 | 0.7554 | 0.7715 |
| Standard, 24 powers, signed | 0.4300 to 1.6489 | 0.8408 | 0.7959 | 0.8299 | 0.8211 | 0.7714 | 0.7891 |
| Expanded, one power, original | 1.0384 to 1.0712 | 1.0580 | 1.0384 | 1.0712 | 1.0493 | 1.0456 | 1.0563 |
| Expanded, one power, attention | 1.0420 to 1.0708 | 1.0688 | 1.0420 | 1.0708 | 1.0508 | 1.0556 | 1.0619 |
| Expanded, one power, signed | 1.0536 to 1.0826 | 1.0826 | 1.0554 | 1.0785 | 1.0536 | 1.0742 | 1.0736 |
| Expanded, 24 powers, original | 0.3326 to 2.0416 | 0.9940 | 1.0012 | 0.9924 | 1.0962 | 0.9652 | 1.0037 |
| Expanded, 24 powers, attention | 0.2903 to 1.7578 | 0.9583 | 1.0237 | 1.0477 | 1.0781 | 0.9195 | 0.9967 |
| Expanded, 24 powers, signed | 0.3030 to 2.3052 | 0.9880 | 1.0993 | 1.0093 | 1.0978 | 0.9596 | 0.9972 |

<details>
<summary>GPU costs and training loss for all 24 settings</summary>

NVIDIA GeForce RTX 4080 SUPER, PyTorch 2.13.0+cu130 and CUDA 13.0.
Setup and training seconds are medians, memory is the maximum peak
allocation. Losses average the first and final 1,024 updates across fits.
Extra channels change the motion targets and their contribution to loss.
Training loss and power values have no vote in selection.

| Setting | Weights | Setup s | Train s | Peak MiB | First loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard, square root, original | 4,058 | 0.197 | 4.335 | 165.4 | 0.210680 | 0.150732 |
| Standard, square root, attention | 4,073 | 0.237 | 8.092 | 167.8 | 0.186518 | 0.135632 |
| Standard, square root, signed | 4,073 | 0.266 | 8.076 | 167.8 | 0.177265 | 0.132380 |
| Standard, mean, original | 4,058 | 0.457 | 4.415 | 164.9 | 0.210625 | 0.150707 |
| Standard, mean, attention | 4,073 | 0.589 | 8.224 | 167.3 | 0.186412 | 0.135576 |
| Standard, mean, signed | 4,073 | 0.592 | 8.185 | 167.3 | 0.177149 | 0.132327 |
| Standard, one power, original | 4,059 | 0.445 | 4.483 | 165.2 | 0.210670 | 0.150660 |
| Standard, one power, attention | 4,074 | 0.491 | 8.369 | 167.6 | 0.186503 | 0.135547 |
| Standard, one power, signed | 4,074 | 0.447 | 8.287 | 167.6 | 0.177240 | 0.132298 |
| Standard, 24 powers, original | 4,082 | 0.418 | 4.501 | 165.2 | 0.210531 | 0.150627 |
| Standard, 24 powers, attention | 4,097 | 0.537 | 8.302 | 167.6 | 0.186362 | 0.135503 |
| Standard, 24 powers, signed | 4,097 | 0.512 | 8.367 | 167.6 | 0.177110 | 0.132269 |
| Expanded, square root, original | 4,058 | 0.701 | 5.490 | 440.4 | 0.240421 | 0.184913 |
| Expanded, square root, attention | 4,073 | 0.735 | 9.899 | 452.0 | 0.211833 | 0.167822 |
| Expanded, square root, signed | 4,073 | 0.761 | 9.795 | 452.0 | 0.202051 | 0.164702 |
| Expanded, mean, original | 4,058 | 0.697 | 5.562 | 440.4 | 0.239482 | 0.184342 |
| Expanded, mean, attention | 4,073 | 0.887 | 9.948 | 452.0 | 0.210772 | 0.167121 |
| Expanded, mean, signed | 4,073 | 0.937 | 9.912 | 452.0 | 0.200942 | 0.164004 |
| Expanded, one power, original | 4,059 | 0.770 | 5.657 | 440.7 | 0.239743 | 0.184300 |
| Expanded, one power, attention | 4,074 | 0.823 | 10.149 | 452.3 | 0.211092 | 0.167083 |
| Expanded, one power, signed | 4,074 | 0.809 | 10.229 | 452.3 | 0.201303 | 0.163937 |
| Expanded, 24 powers, original | 4,082 | 0.762 | 5.692 | 440.7 | 0.239871 | 0.184265 |
| Expanded, 24 powers, attention | 4,097 | 0.717 | 10.091 | 452.3 | 0.211241 | 0.167116 |
| Expanded, 24 powers, signed | 4,097 | 0.781 | 10.192 | 452.3 | 0.201494 | 0.163966 |

</details>

## Which settings qualified?

Of 21 interventions, **0** raised both means against all three controls.
Of those, **0** also won at least four of six pairs at each timing.
**0** also kept a positive combined gain after omitting any one body.
All three requirements apply separately to each reference.

The minimum is the lowest mean gain across both timings and the six
remaining bodies. Losses flag ordinary bodies and goal checks where
the mean fell and at least five fits lost. Count those losses across
the three comparisons, then count increases in ordinary failure types.
Prefer lower counts in that order, then the largest worst timing gain
across the three comparisons, then the case key. Use unrounded values.

### Changes from the same GPU model with standard sensors and square root

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Standard, mean, original | -0.00601 | -0.01274 | 3 / 2 | +4 / -16 / -4 | +0 / -6 / -1 | -0.01602 | Cart and pole | Telescoping arm, Reaching arm, Tracker |
| Standard, mean, attention | -0.01231 | +0.00702 | 1 / 4 | -1 / -15 / +0 | -1 / +0 / -3 | -0.00797 | Cart and pole | Telescoping arm, Reaching arm, Tracker |
| Standard, mean, signed | -0.02003 | -0.02745 | 1 / 0 | +6 / +12 / -1 | -1 / +10 / -3 | -0.02760 | Tracker | Telescoping arm, Reaching arm, Cart and pole |
| Standard, one power, original | -0.00804 | -0.00178 | 2 / 3 | +0 / +7 / +0 | +0 / -7 / -3 | -0.00767 | Quadcopter | None |
| Standard, one power, attention | -0.00349 | +0.00286 | 4 / 4 | +3 / -1 / +0 | -4 / +1 / -2 | -0.00219 | Rover | Telescoping arm, Moving, Moving benefit |
| Standard, one power, signed | -0.01405 | -0.02193 | 2 / 0 | +9 / +6 / +2 | +7 / +9 / +1 | -0.02116 | Quadcopter | Telescoping arm, Reaching arm |
| Standard, 24 powers, original | -0.00778 | -0.00027 | 2 / 4 | +2 / +2 / +7 | -7 / -10 / +2 | -0.00615 | Reaching arm | None |
| Standard, 24 powers, attention | -0.01150 | +0.00012 | 2 / 1 | +1 / +15 / +2 | -7 / +3 / +2 | -0.00790 | Rover | Telescoping arm, Cart and pole |
| Standard, 24 powers, signed | -0.02721 | -0.02278 | 1 / 0 | +3 / +13 / +0 | +10 / +4 / -2 | -0.02990 | Tracker | Telescoping arm, Reaching arm |
| Expanded, square root, original | -0.03692 | -0.05790 | 0 / 0 | -1 / -48 / +7 | +0 / -27 / +2 | -0.08008 | Cart and pole | Telescoping arm, Tracker, Rover, Ring, Ring feedback benefit |
| Expanded, square root, attention | -0.03664 | -0.06605 | 0 / 1 | +6 / -22 / +7 | -1 / -24 / -2 | -0.07414 | Cart and pole | Telescoping arm, Tracker, Rover, Ring, Ring feedback benefit |
| Expanded, square root, signed | -0.02346 | -0.07557 | 1 / 0 | +8 / -45 / +5 | +7 / -19 / -5 | -0.07804 | Cart and pole | Telescoping arm, Tracker, Rover, Ring feedback benefit, Moving, Moving benefit |
| Expanded, mean, original | -0.01496 | -0.03147 | 2 / 2 | +5 / -24 / -3 | -2 / -9 / -4 | -0.03658 | Cart and pole | Telescoping arm, Tracker, Rover |
| Expanded, mean, attention | -0.01606 | -0.03640 | 2 / 1 | +3 / -3 / +0 | -4 / -1 / -3 | -0.03272 | Rover | Telescoping arm, Tracker |
| Expanded, mean, signed | -0.02582 | -0.03725 | 1 / 1 | +6 / -8 / +3 | +3 / -5 / +4 | -0.04256 | Cart and pole | Telescoping arm, Quadcopter |
| Expanded, one power, original | -0.03799 | -0.02157 | 0 / 2 | +9 / -10 / -4 | +0 / -10 / +0 | -0.03944 | Cart and pole | Telescoping arm, Tracker, Rover |
| Expanded, one power, attention | -0.02332 | -0.05233 | 0 / 1 | +3 / -13 / +0 | +0 / -2 / -3 | -0.05026 | Cart and pole | Telescoping arm, Tracker, Quadcopter |
| Expanded, one power, signed | -0.02419 | -0.06090 | 2 / 0 | +9 / +2 / -1 | +3 / +13 / +0 | -0.05059 | Quadcopter | Telescoping arm |
| Expanded, 24 powers, original | -0.03942 | -0.04251 | 2 / 1 | +0 / -21 / +2 | -4 / -22 / -4 | -0.05879 | Cart and pole | Telescoping arm, Reaching arm, Tracker, Moving |
| Expanded, 24 powers, attention | +0.00068 | -0.03332 | 4 / 2 | +0 / -44 / +4 | +1 / -10 / +0 | -0.03713 | Cart and pole | Telescoping arm, Tracker |
| Expanded, 24 powers, signed | -0.01500 | -0.04396 | 2 / 0 | +9 / -5 / +2 | +7 / -6 / +1 | -0.03765 | Cart and pole | Telescoping arm, Reaching arm, Planar drone, Moving |

<details>
<summary>Changes from CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Standard, mean, original | +0.03226 | +0.02640 | 5 / 4 | +4 / -9 / +3 | +5 / +17 / +0 | +0.01061 | Telescoping arm | None |
| Standard, mean, attention | +0.00590 | +0.09455 | 3 / 6 | +2 / +7 / +7 | +9 / +22 / +0 | -0.00203 | Telescoping arm | Quadcopter |
| Standard, mean, signed | +0.00454 | +0.08255 | 3 / 6 | +7 / +27 / +7 | +4 / +28 / -1 | -0.00944 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |
| Standard, one power, original | +0.03023 | +0.03735 | 6 / 5 | +0 / +14 / +7 | +5 / +16 / -2 | +0.00816 | Telescoping arm | Moving benefit |
| Standard, one power, attention | +0.01472 | +0.09040 | 3 / 6 | +6 / +21 / +7 | +6 / +23 / +1 | +0.00213 | Telescoping arm | Quadcopter |
| Standard, one power, signed | +0.01051 | +0.08807 | 3 / 6 | +10 / +21 / +10 | +12 / +27 / +3 | -0.00772 | Telescoping arm | Cart and pole |
| Standard, 24 powers, original | +0.03050 | +0.03886 | 5 / 5 | +2 / +9 / +14 | -2 / +13 / +3 | +0.01047 | Telescoping arm | Quadcopter |
| Standard, 24 powers, attention | +0.00671 | +0.08765 | 3 / 6 | +4 / +37 / +9 | +3 / +25 / +5 | -0.00718 | Telescoping arm | Cart and pole, Quadcopter |
| Standard, 24 powers, signed | -0.00264 | +0.08722 | 2 / 6 | +4 / +28 / +8 | +15 / +22 / +0 | -0.01381 | Telescoping arm | Cart and pole, Quadcopter |
| Expanded, square root, original | +0.00135 | -0.01877 | 4 / 2 | -1 / -41 / +14 | +5 / -4 / +3 | -0.02725 | Cart and pole | Tracker, Quadcopter, Rover |
| Expanded, square root, attention | -0.01843 | +0.02148 | 1 / 4 | +9 / +0 / +14 | +9 / -2 / +1 | -0.01808 | Telescoping arm | Tracker, Rover |
| Expanded, square root, signed | +0.00110 | +0.03443 | 3 / 3 | +9 / -30 / +13 | +12 / -1 / -3 | -0.00645 | Telescoping arm | Tracker, Quadcopter, Rover, Moving, Moving benefit |
| Expanded, mean, original | +0.02332 | +0.00767 | 3 / 4 | +5 / -17 / +4 | +3 / +14 / -3 | +0.00579 | Rover | Tracker, Moving benefit |
| Expanded, mean, attention | +0.00215 | +0.05114 | 4 / 5 | +6 / +19 / +7 | +6 / +21 / +0 | -0.00349 | Telescoping arm | None |
| Expanded, mean, signed | -0.00126 | +0.07275 | 3 / 5 | +7 / +7 / +11 | +8 / +13 / +6 | -0.00077 | Telescoping arm | Reaching arm, Quadcopter |
| Expanded, one power, original | +0.00028 | +0.01756 | 2 / 4 | +9 / -3 / +3 | +5 / +13 / +1 | +0.00163 | Rover | Reaching arm, Quadcopter |
| Expanded, one power, attention | -0.00511 | +0.03521 | 3 / 4 | +6 / +9 / +7 | +10 / +20 / +0 | -0.01288 | Telescoping arm | None |
| Expanded, one power, signed | +0.00037 | +0.04910 | 3 / 6 | +10 / +17 / +7 | +8 / +31 / +2 | -0.01526 | Telescoping arm | None |
| Expanded, 24 powers, original | -0.00115 | -0.00337 | 2 / 3 | +0 / -14 / +9 | +1 / +1 / -3 | -0.00596 | Cart and pole | Moving |
| Expanded, 24 powers, attention | +0.01890 | +0.05422 | 4 / 5 | +3 / -22 / +11 | +11 / +12 / +3 | +0.00321 | Telescoping arm | None |
| Expanded, 24 powers, signed | +0.00956 | +0.06604 | 4 / 5 | +10 / +10 / +10 | +12 / +12 / +3 | +0.00265 | Telescoping arm | Quadcopter |

</details>

<details>
<summary>Changes from CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Standard, mean, original | +0.02449 | +0.00941 | 4 / 3 | -2 / -11 / +0 | +4 / +20 / -4 | +0.00347 | Telescoping arm | Reaching arm |
| Standard, mean, attention | -0.00188 | +0.07757 | 3 / 6 | -4 / +5 / +4 | +8 / +25 / -4 | -0.00917 | Telescoping arm | Reaching arm, Cart and pole |
| Standard, mean, signed | -0.00324 | +0.06556 | 3 / 6 | +1 / +25 / +4 | +3 / +31 / -5 | -0.01657 | Telescoping arm | Reaching arm |
| Standard, one power, original | +0.02246 | +0.02037 | 6 / 5 | -6 / +12 / +4 | +4 / +19 / -6 | +0.00102 | Telescoping arm | None |
| Standard, one power, attention | +0.00694 | +0.07341 | 4 / 6 | +0 / +19 / +4 | +5 / +26 / -3 | -0.00500 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |
| Standard, one power, signed | +0.00274 | +0.07108 | 3 / 6 | +4 / +19 / +7 | +11 / +30 / -1 | -0.01486 | Telescoping arm | Reaching arm |
| Standard, 24 powers, original | +0.02272 | +0.02188 | 5 / 4 | -4 / +7 / +11 | -3 / +16 / -1 | +0.00333 | Telescoping arm | None |
| Standard, 24 powers, attention | -0.00107 | +0.07066 | 2 / 6 | -2 / +35 / +6 | +2 / +28 / +1 | -0.01432 | Telescoping arm | Cart and pole |
| Standard, 24 powers, signed | -0.01042 | +0.07023 | 3 / 6 | -2 / +26 / +5 | +14 / +25 / -4 | -0.02095 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |
| Expanded, square root, original | -0.00643 | -0.03575 | 1 / 0 | -7 / -43 / +11 | +4 / -1 / -1 | -0.04153 | Cart and pole | Telescoping arm, Reaching arm, Tracker, Rover |
| Expanded, square root, attention | -0.02621 | +0.00450 | 1 / 4 | +3 / -2 / +11 | +8 / +1 / -3 | -0.02522 | Telescoping arm | Telescoping arm, Rover |
| Expanded, square root, signed | -0.00668 | +0.01744 | 1 / 4 | +3 / -32 / +10 | +11 / +2 / -7 | -0.01359 | Telescoping arm | Tracker, Rover |
| Expanded, mean, original | +0.01554 | -0.00932 | 4 / 2 | -1 / -19 / +1 | +2 / +17 / -7 | -0.00668 | Rover | None |
| Expanded, mean, attention | -0.00563 | +0.03415 | 2 / 4 | +0 / +17 / +4 | +5 / +24 / -4 | -0.01063 | Telescoping arm | None |
| Expanded, mean, signed | -0.00904 | +0.05576 | 3 / 5 | +1 / +5 / +8 | +7 / +16 / +2 | -0.00790 | Telescoping arm | Reaching arm, Planar drone |
| Expanded, one power, original | -0.00750 | +0.00058 | 2 / 3 | +3 / -5 / +0 | +4 / +16 / -3 | -0.01084 | Rover | Reaching arm |
| Expanded, one power, attention | -0.01288 | +0.01822 | 3 / 3 | +0 / +7 / +4 | +9 / +23 / -4 | -0.02002 | Telescoping arm | Reaching arm, Tracker, Rover |
| Expanded, one power, signed | -0.00741 | +0.03212 | 2 / 5 | +4 / +15 / +4 | +7 / +34 / -2 | -0.02240 | Telescoping arm | None |
| Expanded, 24 powers, original | -0.00893 | -0.02036 | 3 / 1 | -6 / -16 / +6 | +0 / +4 / -7 | -0.02024 | Cart and pole | Reaching arm |
| Expanded, 24 powers, attention | +0.01112 | +0.03723 | 4 / 5 | -3 / -24 / +8 | +10 / +15 / -1 | -0.00393 | Telescoping arm | Reaching arm |
| Expanded, 24 powers, signed | +0.00178 | +0.04905 | 3 / 5 | +4 / +8 / +7 | +11 / +15 / -1 | -0.00449 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |

</details>

## How did the individual models perform?

Each row covers 24 starts per body and timing. A visit can have
several failures. GPU seconds give the median over six fits for
8,192 updates and copying results to the CPU, excluding setup,
data generation and evaluation. The GPU controls reuse the
earlier GPU fits and their recorded times.

| Model | Ordinary | 40 ms | Failures | Delayed failures | GPU seconds |
| --- | ---: | ---: | --- | --- | ---: |
| Fixed 8 | +0.05141 | -0.09107 | 294 / 235 / 240 | 291 / 261 / 251 | — |
| Adaptive 8/16 | +0.05919 | -0.07408 | 300 / 237 / 243 | 292 / 258 / 255 | — |
| Standard, square root, original | +0.08968 | -0.05193 | 294 / 242 / 247 | 296 / 284 / 252 | 4.335 |
| Standard, square root, attention | +0.06962 | -0.00353 | 297 / 257 / 247 | 301 / 283 / 254 | 8.092 |
| Standard, square root, signed | +0.07597 | +0.01893 | 295 / 250 / 248 | 296 / 279 / 253 | 8.076 |
| Standard, mean, original | +0.08367 | -0.06467 | 298 / 226 / 243 | 296 / 278 / 251 | 4.415 |
| Standard, mean, attention | +0.05731 | +0.00349 | 296 / 242 / 247 | 300 / 283 / 251 | 8.224 |
| Standard, mean, signed | +0.05594 | -0.00852 | 301 / 262 / 247 | 295 / 289 / 250 | 8.185 |
| Standard, one power, original | +0.08164 | -0.05371 | 294 / 249 / 247 | 296 / 277 / 249 | 4.483 |
| Standard, one power, attention | +0.06613 | -0.00067 | 300 / 256 / 247 | 297 / 284 / 252 | 8.369 |
| Standard, one power, signed | +0.06192 | -0.00300 | 304 / 256 / 250 | 303 / 288 / 254 | 8.287 |
| Standard, 24 powers, original | +0.08191 | -0.05221 | 296 / 244 / 254 | 289 / 274 / 254 | 4.501 |
| Standard, 24 powers, attention | +0.05812 | -0.00342 | 298 / 272 / 249 | 294 / 286 / 256 | 8.302 |
| Standard, 24 powers, signed | +0.04876 | -0.00385 | 298 / 263 / 248 | 306 / 283 / 251 | 8.367 |
| Expanded, square root, original | +0.05276 | -0.10983 | 293 / 194 / 254 | 296 / 257 / 254 | 5.490 |
| Expanded, square root, attention | +0.03298 | -0.06958 | 303 / 235 / 254 | 300 / 259 / 252 | 9.899 |
| Expanded, square root, signed | +0.05251 | -0.05664 | 303 / 205 / 253 | 303 / 260 / 248 | 9.795 |
| Expanded, mean, original | +0.07473 | -0.08340 | 299 / 218 / 244 | 294 / 275 / 248 | 5.562 |
| Expanded, mean, attention | +0.05356 | -0.03993 | 300 / 254 / 247 | 297 / 282 / 251 | 9.948 |
| Expanded, mean, signed | +0.05015 | -0.01832 | 301 / 242 / 251 | 299 / 274 / 257 | 9.912 |
| Expanded, one power, original | +0.05169 | -0.07351 | 303 / 232 / 243 | 296 / 274 / 252 | 5.657 |
| Expanded, one power, attention | +0.04630 | -0.05586 | 300 / 244 / 247 | 301 / 281 / 251 | 10.149 |
| Expanded, one power, signed | +0.05178 | -0.04196 | 304 / 252 / 247 | 299 / 292 / 253 | 10.229 |
| Expanded, 24 powers, original | +0.05026 | -0.09444 | 294 / 221 / 249 | 292 / 262 / 248 | 5.692 |
| Expanded, 24 powers, attention | +0.07030 | -0.03685 | 297 / 213 / 251 | 302 / 273 / 254 | 10.091 |
| Expanded, 24 powers, signed | +0.06097 | -0.02503 | 304 / 245 / 250 | 303 / 273 / 254 | 10.192 |

<details>
<summary>All six fits</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Standard, square root, original | +0.14769 / -0.03837 | +0.04043 / -0.09573 | +0.05163 / -0.06081 | +0.11811 / -0.02372 | +0.05333 / -0.07392 | +0.12692 / -0.01905 |
| Standard, square root, attention | +0.10916 / +0.05608 | +0.04243 / -0.06335 | +0.02376 / -0.03583 | +0.09095 / +0.01034 | +0.04012 / -0.00749 | +0.11129 / +0.01905 |
| Standard, square root, signed | +0.12465 / +0.03650 | +0.03547 / -0.00805 | +0.01286 / +0.00811 | +0.10568 / +0.04178 | +0.08012 / -0.01709 | +0.09704 / +0.05237 |
| Standard, mean, original | +0.10229 / -0.05825 | +0.04427 / -0.09121 | +0.08388 / -0.09328 | +0.13579 / -0.01685 | +0.02870 / -0.09584 | +0.10711 / -0.03260 |
| Standard, mean, attention | +0.10610 / +0.06400 | +0.03695 / -0.00775 | -0.00631 / -0.08486 | +0.09245 / +0.05679 | +0.02761 / -0.03558 | +0.08703 / +0.02833 |
| Standard, mean, signed | +0.09039 / +0.02984 | +0.03545 / -0.01632 | -0.02560 / -0.03763 | +0.08699 / +0.00096 | +0.03506 / -0.06047 | +0.11337 / +0.03251 |
| Standard, one power, original | +0.12478 / -0.03549 | +0.07107 / -0.08183 | +0.03855 / -0.09310 | +0.09526 / -0.03729 | +0.06180 / -0.08311 | +0.09838 / +0.00853 |
| Standard, one power, attention | +0.13876 / +0.01818 | +0.05077 / -0.03182 | -0.01784 / -0.06015 | +0.06149 / +0.04700 | +0.04915 / -0.00379 | +0.11443 / +0.02656 |
| Standard, one power, signed | +0.08168 / +0.02464 | +0.05107 / -0.02082 | -0.00373 / -0.01496 | +0.07540 / -0.00267 | +0.06553 / -0.03539 | +0.10158 / +0.03121 |
| Standard, 24 powers, original | +0.09311 / -0.01844 | +0.08079 / -0.06915 | +0.03403 / -0.12554 | +0.13500 / +0.00704 | +0.04226 / -0.09224 | +0.10624 / -0.01490 |
| Standard, 24 powers, attention | +0.07996 / +0.04081 | +0.04552 / +0.00057 | +0.00005 / -0.05117 | +0.07742 / +0.00163 | +0.05212 / -0.02390 | +0.09364 / +0.01155 |
| Standard, 24 powers, signed | +0.09036 / +0.02203 | +0.04731 / -0.02218 | -0.04770 / -0.03440 | +0.10464 / +0.03029 | +0.05879 / -0.04031 | +0.03919 / +0.02148 |
| Expanded, square root, original | +0.08050 / -0.09314 | +0.02056 / -0.10179 | +0.02256 / -0.10963 | +0.07885 / -0.13007 | +0.03087 / -0.13616 | +0.08322 / -0.08821 |
| Expanded, square root, attention | +0.08292 / -0.00841 | +0.02427 / -0.03914 | +0.00652 / -0.12437 | +0.03967 / -0.04255 | -0.01072 / -0.16791 | +0.05522 / -0.03513 |
| Expanded, square root, signed | +0.08555 / -0.04629 | +0.07370 / -0.03587 | -0.00181 / -0.16972 | +0.08203 / -0.01660 | +0.02791 / -0.10000 | +0.04768 / +0.02866 |
| Expanded, mean, original | +0.09670 / -0.04605 | +0.03897 / -0.08709 | +0.04417 / -0.17179 | +0.11816 / -0.09099 | +0.02161 / -0.09445 | +0.12876 / -0.01003 |
| Expanded, mean, attention | +0.07170 / -0.00639 | +0.01844 / -0.08714 | +0.03123 / -0.06573 | +0.07205 / +0.02596 | +0.04016 / -0.10713 | +0.08779 / +0.00085 |
| Expanded, mean, signed | +0.09238 / +0.02309 | +0.02008 / -0.02942 | +0.03894 / -0.04568 | +0.10371 / +0.04561 | -0.01544 / -0.11762 | +0.06124 / +0.01411 |
| Expanded, one power, original | +0.08585 / -0.03786 | +0.01274 / -0.04626 | -0.00013 / -0.12071 | +0.09366 / -0.08927 | +0.00851 / -0.12027 | +0.10951 / -0.02666 |
| Expanded, one power, attention | +0.09883 / -0.02417 | +0.03260 / -0.08754 | -0.06461 / -0.11361 | +0.09013 / +0.02610 | +0.03188 / -0.14825 | +0.08899 / +0.01231 |
| Expanded, one power, signed | +0.05902 / -0.03194 | +0.03719 / -0.05957 | +0.04015 / -0.06844 | +0.07934 / +0.00746 | +0.00186 / -0.09672 | +0.09312 / -0.00257 |
| Expanded, 24 powers, original | +0.09326 / -0.05026 | +0.04645 / -0.09340 | -0.03828 / -0.14638 | +0.05334 / -0.09764 | +0.06045 / -0.15091 | +0.08635 / -0.02805 |
| Expanded, 24 powers, attention | +0.12713 / +0.00209 | +0.05018 / -0.06263 | -0.00798 / -0.07539 | +0.08128 / +0.01564 | +0.05007 / -0.10878 | +0.12115 / +0.00798 |
| Expanded, 24 powers, signed | +0.10968 / +0.02185 | +0.05327 / -0.02379 | +0.05216 / -0.06785 | +0.08464 / +0.00232 | +0.00548 / -0.11628 | +0.06057 / +0.03359 |

</details>

<details>
<summary>Goal and feedback checks in the last ten seconds</summary>

Benefit subtracts the score under center feedback on that same task.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Standard, square root, original | +0.88188 | +0.57069 | +0.97970 | +0.42484 | +0.39537 | +0.13301 |
| Standard, square root, attention | +0.90857 | +0.58911 | +1.03456 | +0.47736 | +0.41454 | +0.14478 |
| Standard, square root, signed | +0.90087 | +0.59789 | +1.03479 | +0.44723 | +0.43126 | +0.14981 |
| Standard, mean, original | +0.89643 | +0.63004 | +1.05558 | +0.50752 | +0.41040 | +0.14362 |
| Standard, mean, attention | +0.90117 | +0.63225 | +1.06911 | +0.51741 | +0.41083 | +0.13158 |
| Standard, mean, signed | +0.90770 | +0.65231 | +1.09739 | +0.52178 | +0.43800 | +0.15995 |
| Standard, one power, original | +0.87718 | +0.59022 | +0.99600 | +0.47680 | +0.40492 | +0.13136 |
| Standard, one power, attention | +0.90254 | +0.61486 | +1.05004 | +0.49852 | +0.39587 | +0.12208 |
| Standard, one power, signed | +0.90612 | +0.64674 | +1.08825 | +0.51058 | +0.43990 | +0.16288 |
| Standard, 24 powers, original | +0.89127 | +0.58162 | +1.00200 | +0.47786 | +0.42614 | +0.15134 |
| Standard, 24 powers, attention | +0.90943 | +0.62469 | +1.06947 | +0.50405 | +0.41284 | +0.13893 |
| Standard, 24 powers, signed | +0.90480 | +0.62813 | +1.06761 | +0.50018 | +0.42678 | +0.15516 |
| Expanded, square root, original | +0.83397 | +0.50685 | +0.87966 | +0.44273 | +0.37329 | +0.14830 |
| Expanded, square root, attention | +0.85110 | +0.54214 | +0.93212 | +0.46301 | +0.39907 | +0.13680 |
| Expanded, square root, signed | +0.87087 | +0.57643 | +0.98048 | +0.45672 | +0.39237 | +0.11670 |
| Expanded, mean, original | +0.84059 | +0.60056 | +0.96821 | +0.48200 | +0.39047 | +0.13733 |
| Expanded, mean, attention | +0.86762 | +0.62561 | +1.02288 | +0.49880 | +0.41585 | +0.16095 |
| Expanded, mean, signed | +0.88322 | +0.64433 | +1.05862 | +0.52060 | +0.43777 | +0.16062 |
| Expanded, one power, original | +0.84268 | +0.61196 | +0.98690 | +0.48402 | +0.37735 | +0.11822 |
| Expanded, one power, attention | +0.86759 | +0.64623 | +1.04814 | +0.50763 | +0.41230 | +0.14522 |
| Expanded, one power, signed | +0.88232 | +0.63914 | +1.04954 | +0.51303 | +0.41534 | +0.16262 |
| Expanded, 24 powers, original | +0.85482 | +0.58611 | +0.96091 | +0.47626 | +0.36160 | +0.12221 |
| Expanded, 24 powers, attention | +0.87128 | +0.62207 | +1.03411 | +0.50657 | +0.40970 | +0.14065 |
| Expanded, 24 powers, signed | +0.89134 | +0.63932 | +1.06665 | +0.52423 | +0.40224 | +0.13750 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Standard, square root, original | +0.59378 | +0.21518 | -0.82859 | -0.02380 | +0.68491 | -0.53765 | +0.52396 |
| Standard, square root, attention | +0.64626 | +0.20175 | -0.83762 | -0.10087 | +0.67730 | -0.52594 | +0.42646 |
| Standard, square root, signed | +0.65499 | +0.19456 | -0.83448 | -0.07321 | +0.65362 | -0.53806 | +0.47437 |
| Standard, mean, original | +0.54843 | +0.15559 | -0.82596 | +0.02127 | +0.66178 | -0.51570 | +0.54029 |
| Standard, mean, attention | +0.60863 | +0.11041 | -0.82674 | -0.05239 | +0.64853 | -0.53643 | +0.44913 |
| Standard, mean, signed | +0.62309 | +0.07978 | -0.83426 | -0.11314 | +0.67352 | -0.53143 | +0.49406 |
| Standard, one power, original | +0.58781 | +0.20789 | -0.83099 | -0.05434 | +0.68073 | -0.52158 | +0.50198 |
| Standard, one power, attention | +0.62098 | +0.17829 | -0.82929 | -0.09349 | +0.67749 | -0.54057 | +0.44947 |
| Standard, one power, signed | +0.62706 | +0.14490 | -0.83457 | -0.10011 | +0.65160 | -0.52941 | +0.47399 |
| Standard, 24 powers, original | +0.59627 | +0.20495 | -0.82546 | -0.04744 | +0.68502 | -0.55159 | +0.51159 |
| Standard, 24 powers, attention | +0.62701 | +0.19641 | -0.83106 | -0.15691 | +0.66372 | -0.54462 | +0.45228 |
| Standard, 24 powers, signed | +0.61913 | +0.12891 | -0.83281 | -0.12973 | +0.67172 | -0.54827 | +0.43240 |
| Expanded, square root, original | +0.46552 | +0.18333 | -0.82587 | +0.15597 | +0.59674 | -0.53023 | +0.32386 |
| Expanded, square root, attention | +0.48924 | +0.18848 | -0.83582 | -0.01422 | +0.60498 | -0.51879 | +0.31698 |
| Expanded, square root, signed | +0.51795 | +0.14600 | -0.83250 | +0.10799 | +0.62576 | -0.54400 | +0.34635 |
| Expanded, mean, original | +0.50152 | +0.19394 | -0.83250 | +0.06133 | +0.63277 | -0.52789 | +0.49394 |
| Expanded, mean, attention | +0.55227 | +0.20357 | -0.83151 | -0.09014 | +0.63267 | -0.53708 | +0.44513 |
| Expanded, mean, signed | +0.57195 | +0.10073 | -0.83857 | -0.02570 | +0.64503 | -0.55419 | +0.45180 |
| Expanded, one power, original | +0.51006 | +0.12284 | -0.83162 | -0.00676 | +0.65289 | -0.53698 | +0.45140 |
| Expanded, one power, attention | +0.55928 | +0.16605 | -0.83419 | -0.03911 | +0.64001 | -0.53852 | +0.37061 |
| Expanded, one power, signed | +0.59345 | +0.17604 | -0.83261 | -0.07417 | +0.66626 | -0.52034 | +0.35384 |
| Expanded, 24 powers, original | +0.48806 | +0.13776 | -0.83026 | +0.03910 | +0.64652 | -0.53083 | +0.40148 |
| Expanded, 24 powers, attention | +0.59376 | +0.14797 | -0.83277 | +0.07911 | +0.65763 | -0.53522 | +0.38164 |
| Expanded, 24 powers, signed | +0.58117 | +0.15679 | -0.84094 | -0.05820 | +0.65101 | -0.54392 | +0.48086 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Standard, square root, original | +0.07050 | +0.13374 | -0.82812 | -0.20380 | +0.60421 | -0.53806 | +0.39800 |
| Standard, square root, attention | +0.39557 | +0.14359 | -0.82723 | -0.20386 | +0.63297 | -0.54363 | +0.37786 |
| Standard, square root, signed | +0.44913 | +0.18128 | -0.82756 | -0.18503 | +0.63712 | -0.53653 | +0.41413 |
| Standard, mean, original | +0.04249 | +0.12437 | -0.82372 | -0.18788 | +0.57680 | -0.54758 | +0.36283 |
| Standard, mean, attention | +0.42644 | +0.13808 | -0.83192 | -0.19370 | +0.61234 | -0.52045 | +0.39361 |
| Standard, mean, signed | +0.40733 | +0.15627 | -0.82917 | -0.24108 | +0.61611 | -0.54537 | +0.37629 |
| Standard, one power, original | +0.09497 | +0.13506 | -0.82829 | -0.17989 | +0.57906 | -0.53089 | +0.35398 |
| Standard, one power, attention | +0.39679 | +0.17632 | -0.83203 | -0.20439 | +0.61521 | -0.53329 | +0.37672 |
| Standard, one power, signed | +0.46326 | +0.15348 | -0.83525 | -0.22552 | +0.61366 | -0.54310 | +0.35247 |
| Standard, 24 powers, original | +0.07118 | +0.16135 | -0.82628 | -0.17225 | +0.58266 | -0.53160 | +0.34949 |
| Standard, 24 powers, attention | +0.42730 | +0.15834 | -0.83149 | -0.20875 | +0.61471 | -0.55113 | +0.36710 |
| Standard, 24 powers, signed | +0.44621 | +0.15542 | -0.82894 | -0.21844 | +0.62784 | -0.54156 | +0.33252 |
| Expanded, square root, original | -0.23138 | +0.10792 | -0.83226 | -0.08638 | +0.48510 | -0.54593 | +0.33408 |
| Expanded, square root, attention | +0.05669 | +0.10815 | -0.83274 | -0.11967 | +0.50785 | -0.53479 | +0.32741 |
| Expanded, square root, signed | +0.11574 | +0.12846 | -0.83673 | -0.12294 | +0.54320 | -0.54058 | +0.31638 |
| Expanded, mean, original | -0.12413 | +0.09532 | -0.82483 | -0.17491 | +0.52553 | -0.54927 | +0.46848 |
| Expanded, mean, attention | +0.17018 | +0.15702 | -0.83037 | -0.19039 | +0.57601 | -0.54656 | +0.38461 |
| Expanded, mean, signed | +0.24525 | +0.14125 | -0.83140 | -0.16330 | +0.57884 | -0.53795 | +0.43908 |
| Expanded, one power, original | -0.15346 | +0.13406 | -0.82700 | -0.16457 | +0.54308 | -0.51556 | +0.46891 |
| Expanded, one power, attention | +0.11360 | +0.13221 | -0.83206 | -0.19197 | +0.57066 | -0.52470 | +0.34123 |
| Expanded, one power, signed | +0.24359 | +0.11875 | -0.82895 | -0.23635 | +0.59124 | -0.54276 | +0.36074 |
| Expanded, 24 powers, original | -0.22814 | +0.12189 | -0.82275 | -0.13470 | +0.52339 | -0.53869 | +0.41792 |
| Expanded, 24 powers, attention | +0.18715 | +0.13062 | -0.83357 | -0.16676 | +0.58929 | -0.55456 | +0.38989 |
| Expanded, 24 powers, signed | +0.22382 | +0.17366 | -0.83715 | -0.16104 | +0.59540 | -0.55278 | +0.38289 |

</details>

[All powers, training traces, costs and visits](./data/density.json) ·
[Sensor generator](../../lab/continual/attention/density_data.py) ·
[Training](../../lab/continual/attention/density.py) ·
[Validation and selection](../../lab/continual/attention/density_choice.py)

Regenerate with `.venv/bin/python -m lab.continual.attention.density_choice`.
Use `--check` to compare with this saved report. Add `--verify lab/.cache/r7/density`
and `--controls lab/.cache/r7/scale` to check local files and regenerate
the inputs without training or running control visits.
