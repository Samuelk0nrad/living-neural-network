# Can the public 3D quad hold its launch point?

**Learned controllers held hover from 1 to 20 seconds in 0/2,816 visits.** The privileged expert held hover in 64/64. The 44 learned checkpoints stayed clear through five seconds in 1/2,816 visits and through 20 seconds in 0/2,816.

First-second reward averaged 0.917 for the learned controllers. Only 32 visits reached a one-second stable streak. The longest streak lasted 2.62 seconds. Neutral commands alone scored 0.972 in the first second.

Each controller used the same 32 starts (2330000–2330031) at both motor delays. Overlapping panels count once. These development screens reuse starts and training parents. The counts describe visits and cannot establish generalization.

The target stays at launch. Every 20 ms, stability requires 3D distance below 0.4 m, vertical error at most 0.2 m, speed at most 0.5 m/s and tilt at most 15°. The first contact ends hover credit. Streaks may start immediately. Hold requires every tick after the first second through the indicated horizon. Score divides qualifying ticks by all 950 ticks after the first second.

Each row covers 64 visits. Clear means no contact. First gives mean seconds to contact capped at 20. Reward includes crashes, downtime and relaunches. Zero sends neutral commands, which still produce lift. Trim uses known rotor wiring and physical parameters. Expert uses simulator state.

## [hover-a-26](hover-panel/hover-a-26.json.gz)

| Controller | Reward 1 s | Reward 20 s | First (s) | Clear 5 s | Clear 20 s | Streak ≥1 s | Streak ≥5 s | Hold to 5 s | Hold to 20 s | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 0.972 | 0.136 | 2.00 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| trim | 0.892 | 0.199 | 3.99 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| expert | 0.975 | 0.998 | 20.00 | 64 | 64 | 64 | 64 | 64 | 64 | 100.000% |
| longer-1240-physics | 0.951 | -0.247 | 1.91 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-thrust-a-finer | 0.955 | -0.302 | 1.71 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-thrust-a-keep_motion | 0.958 | -0.296 | 1.72 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-thrust-a-relative | 0.962 | -0.307 | 1.76 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-thrust-a-weak_motion | 0.960 | -0.306 | 1.76 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-rotor-a-finer | 0.969 | -0.327 | 2.08 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-rotor-a-keep_motion | 0.970 | -0.244 | 2.02 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-rotor-a-relative | 0.967 | -0.268 | 2.02 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-rotor-a-weak_motion | 0.970 | -0.159 | 2.05 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-ranges-a-finer | 0.961 | -0.326 | 1.64 | 0 | 0 | 2 | 0 | 0 | 0 | 0.013% |
| start-ranges-a-keep_motion | 0.963 | -0.321 | 1.67 | 0 | 0 | 2 | 0 | 0 | 0 | 0.005% |
| start-ranges-a-relative | 0.957 | -0.303 | 1.57 | 0 | 0 | 2 | 0 | 0 | 0 | 0.018% |
| start-ranges-a-weak_motion | 0.964 | -0.308 | 1.72 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-room-a-finer | 0.962 | -0.316 | 1.62 | 0 | 0 | 2 | 0 | 0 | 0 | 0.028% |
| start-room-a-keep_motion | 0.964 | -0.320 | 1.69 | 0 | 0 | 1 | 0 | 0 | 0 | 0.003% |
| start-room-a-relative | 0.963 | -0.297 | 1.43 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-room-a-weak_motion | 0.962 | -0.318 | 1.68 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-oscillators-a-finer | 0.966 | -0.299 | 1.74 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-oscillators-a-keep_motion | 0.967 | -0.294 | 1.77 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-oscillators-a-relative | 0.969 | -0.222 | 1.87 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| start-oscillators-a-weak_motion | 0.955 | -0.301 | 1.57 | 0 | 0 | 4 | 0 | 0 | 0 | 0.179% |

## [hover-capacity-26](hover-panel/hover-capacity-26.json.gz)

| Controller | Reward 1 s | Reward 20 s | First (s) | Clear 5 s | Clear 20 s | Streak ≥1 s | Streak ≥5 s | Hold to 5 s | Hold to 20 s | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| longer-1240-goals | 0.845 | -0.420 | 1.57 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1240-online | 0.946 | -0.378 | 2.24 | 0 | 0 | 1 | 0 | 0 | 0 | 0.056% |
| longer-1241-physics | 0.842 | -0.347 | 1.47 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1241-goals | 0.849 | -0.412 | 1.62 | 1 | 0 | 1 | 0 | 0 | 0 | 0.020% |
| longer-1241-online | 0.956 | -0.360 | 2.24 | 0 | 0 | 2 | 0 | 0 | 0 | 0.082% |
| longer-1242-physics | 0.794 | -0.330 | 1.37 | 0 | 0 | 2 | 0 | 0 | 0 | 0.204% |
| longer-1242-goals | 0.841 | -0.427 | 1.58 | 0 | 0 | 1 | 0 | 0 | 0 | 0.000% |
| longer-1242-online | 0.945 | -0.358 | 2.11 | 0 | 0 | 4 | 0 | 0 | 0 | 0.171% |
| longer-1243-physics | 0.827 | -0.344 | 1.47 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1243-goals | 0.805 | -0.449 | 1.35 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1243-online | 0.943 | -0.370 | 2.17 | 0 | 0 | 2 | 0 | 0 | 0 | 0.202% |
| longer-1244-physics | 0.825 | -0.327 | 1.46 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1244-goals | 0.828 | -0.412 | 1.54 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1244-online | 0.948 | -0.370 | 2.12 | 0 | 0 | 0 | 0 | 0 | 0 | 0.053% |
| longer-1245-physics | 0.932 | -0.311 | 1.53 | 0 | 0 | 2 | 0 | 0 | 0 | 0.260% |
| longer-1245-goals | 0.797 | -0.410 | 1.38 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1245-online | 0.947 | -0.371 | 1.99 | 0 | 0 | 2 | 0 | 0 | 0 | 0.021% |
| longer-1246-physics | 0.866 | -0.395 | 1.32 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1246-goals | 0.830 | -0.413 | 1.58 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1246-online | 0.931 | -0.386 | 2.05 | 0 | 0 | 1 | 0 | 0 | 0 | 0.117% |
| longer-1247-physics | 0.917 | -0.274 | 1.94 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1247-goals | 0.766 | -0.450 | 1.29 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000% |
| longer-1247-online | 0.954 | -0.330 | 2.06 | 0 | 0 | 1 | 0 | 0 | 0 | 0.084% |

## Reproduction

Run `python -m lab.continual.loop.hover_panel` for offline validation and the table. Use `--json` for both delays separately and per-visit pre-contact means and peaks averaged over nonempty trajectories. The archived rows retain each visit.

Use `--replay longer-1240-physics --delay 0 --batch 0` for the first eight starts. Omit the delay and batch for all 64 visits. References and capacity models replay from the checkout. Other controllers require `--sprint-root DIR` with the original public checkpoints under `DIR/<sprint>/control-<lesson>.npz`. Offline validation checks their [screen manifests](local-study/screens/) without requiring those weights.
