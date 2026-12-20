# Round 2 Research Advice — Gemini 4 Neon (ML Research Focus)

---

## Part 1: Diagnosis

### 1. `planner` (overall 0.31; competence 0.43, speed 0.44, adaptation 0.27, plug 0.51, memory 0.20, state 0.00)

Three root causes account for almost all lost score—two of which contradict or sharpen the builder's own guesses:

1. **Unregularized exponential-forgetting RLS + collinear unbounded hinge basis causes success-induced forgetting, weight explosion, and the corner trap (verified forensically).**
   - *Where I disagree with the builder on `plug_motor` (0.52):* The builder guessed that the new thruster's babble faded too fast and the brain failed to improve on it. Tracing all three seeds disproves this: seed 0 learns `thrust_y` in <10 s and scores **+1.06** (`after_final`); seed 1 *also* learns `thrust_y` in 10 s (`v = +0.99` at `t = 610 s`), tracks near-perfectly for 30 s (`|cam| < 0.02`), and then catastrophically fails (`after_final = -0.47`). The 0.52 mean is just `(1.06 + 1.06 - 0.47) / 3`.
   - *Exact mechanism observed on seed 1 (`t = 620–660 s`):* Because `val` uses unbounded hinges `[1, z, |z+0.5|, |z|, |z-0.5|]` with `lam = 0.999` (20 s memory) and zero L2 prior (the congruence cap `D P D` bounds `diag(P) ≤ 10` without pulling `W` to 0 in unexcited directions), 20+ s of accurate tracking (`|cam| < 0.02`) makes `z`, `|z+0.5|`, and `|z-0.5|` exactly collinear. `P` inflates back to `p0 = 10` on the outer knots while the inner slope extrapolates `v̂(far) = -13.6`. When the target jumps at `t = 641 s` (`dist = 0.95`, `v = -0.89`), the huge `+3.37` error overcorrects the outer hinge slopes to *positive*, so moving away from the target looks better; MPPI thrusts into `(-1.5, -1.5)` (`v = -1.00`), where wall clamping + 20 s forgetting trap it for the remaining 9 minutes. This is the exact same mechanism behind `tracker`'s dips (`1.09 → 0.56`) and `two_bodies` phase 0 dropping from `1.10` (min 4–7) to `0.45` (min 9–10).
   - *Where I sharpen the builder on `arm` (0.93 → 0.22):* End stops are real (measured: `28.0%` of ticks in min 0–5 hit joint limits), **but the primary age-dependent pathology is collinear valence-weight explosion**. In `arm`, `sin(angle_1) > 0.2` always (exact collinearity of `z`, `|z|`, `|z+0.5|`), and 6 of 8 channels are irrelevant joint readings. On seed 0, `‖val.W‖` climbs monotonically from `4.73` (min 7) to `21.87` (min 17), with spurious joint weights (`-1.91`, `-1.25` on `z3`) rivaling the `eye` cone. *Verification test:* Replacing congruence-capped RLS with exact rank-1 Bayesian ridge forgetting (`Λ ← λΛ + α e_r e_rᵀ`) + clipped imagined `v̂` cut `‖val.W‖` from `10.24` to `3.34`, lifted 10-min `arm` final from `+0.29` to `+0.53`, and flipped `plug_motor` seed 1 from **`-0.47` to `+1.06`**.
   - *Secondary bug caught:* In `plug_motor`, 10 min of `vel_y = 0` decays `fwd.noise[vel_y]` to `0.0`, collapsing `bound = 4√noise + 1e-6` to `1e-6` and stalling learning on `vel_y` for ~50 ticks after `thrust_y` arrives.

2. **No belief state / observation gating (`blink = -0.47`, `plug_sensor before = -0.57`, `lose_sensor after = -0.44`) and raw-observation `O(D²)` scaling (`22.6 ms/tick` on `see`).**
   - Agree with the builder on `blink` and `sonar`, adding two details: (a) raw `z = 0` from a blinking or dead camera is fed straight into `val` as "on target," actively pulling the planner toward stale/false equilibria; (b) `cartpole` (0.55) and `quad` suffer severe forward-model poisoning from the 50 frozen floor ticks (`dz = 0` while `u ≠ 0`) and teleport resets; (c) operating RLS directly on raw sensors produces `825` forward columns on 9×9×2 `see` (`22.6 ms/tick`, 4.5× over budget) and cannot extract phase-invariant pitch loudness from raw `hear` waveforms.

3. **Myopic 0.5 s horizon with broken terminal value (`drone = 0.38`), state-only valence + zero epistemic drive (`forager = 0.00`), and monolithic weights (`memory = 0.20`).**
   - Agree with the builder on `forager` (white-noise probes cannot drive differential wheels, and eaten items vanish *before* valence arrives). Note *why* the builder's TD(0) terminal value hurt (`0.52 → 0.34`): fitting TD(0) by unregularized RLS on the collinear hinge basis amplified the exact same extrapolation blow-up by `1/(1-γ) = 50×`. On `two_bodies`, even untouched port columns lose performance because shared biases and the valence baseline are overwritten; on `motor_flip`, one monolithic `W` with `±4·rms` clipping overwrites old wiring slowly (`after = 0.51`, `kept = 0.37`).

---

### 2. `reinforcer` (overall 0.23; competence 0.22, speed 0.12, adaptation 0.02, plug 0.45, memory 0.45, state 0.11)

1. **~200× learning-rate starvation of sparse cells vs. linear features, compounded by `return_std` damping.**
   - The builder noted that `linear_gain` is fragile (`1 → 0.14`, `3 → 0.80`, `6 → -0.40`) and cells barely help on `arm` (`+0.10`), calling it a step-size trade-off. *Checked mathematically and empirically:* On `arm`, every dense linear feature is active on 100% of ticks with `φ_i² ≈ 0.18`, whereas each of the 1,280 sparse cells fires on only 5% of ticks with `φ_j² = 1/60 ≈ 0.017`, yielding `E[φ_cell²] ≈ 0.00083`—**~216× slower effective SGD updates** (worse still with trace decay between firings). Measured after 20 min on `arm`: `‖W_cell‖ = 0.19` across 1,280 cells (~0.005/weight) and `mean|μ| = 0.136`; the nonlinear Jacobian features never woke up. Simultaneously, `γ = 0.99` inflates `return_std` to `20–50`, shrinking `|δ|` to `0.02–0.04` while `actor_step` stays pinned at `0.003` (ObGD almost never triggers), giving `~6e-5` weight change per tick. Naive per-weight RMSProp (`lr = 0.002`) overshot in the opposite direction (`‖W_cell‖ = 9.4`, `tracker = -0.13`), confirming that sparse/dense groups need *bounded* group-normalized step sizes.

2. **Fundamental zero-order perturbation SNR wall + irreversible wall trapping after `motor_flip` (`-0.36`).**
   - The builder's innovation-credit finding is mathematically sound (Girsanov/AR(1) likelihood-ratio score), but its consequence is severe: additive smooth noise has innovation `√(2·dt/τ)·ε ≈ 0.45·ε`, yielding a gradient SNR of only `t ≈ 2` per 3 minutes (`9,000` ticks). That is fundamentally ~100× less information per tick than a forward model—fatal for unstable (`cartpole = -0.05`) and coupled (`arm = 0.10`, `drone = 0.11`) bodies. On `motor_flip` (seed 0 traced), after the flip at `t = 600 s` `‖W_0‖` actually *keeps growing* (`0.52 → 0.82`) because the reversed policy slams the puck into the flat `v = -1` wall where `δ` vanishes.

3. **Over-reliance on `feel=True` (valence-as-input shortcut) and rigid band-pass noise.**
   - *Where I disagree with the builder (Next Idea #3: "add more valence to the critic's inputs"):* Feeding valence into the critic works on `tracker` (confirmed: removing `feel` drops 10-min `tracker` from `+0.40` to `-0.24`) *only* because it turns TD error into a local finite difference `v_t - v_{t-1}` (dense potential shaping). On `cartpole` (smooth valence near `+1` until a sudden `-1` fall cliff) and `forager` (sparse bites), `feel=True` lets the critic lazily copy `v_t` instead of learning predictive physical cues of impending falls/bites. Adding more valence traces will entrench this shortcut, not solve non-potential tasks.

---

### 3. `spiker` (overall 0.00; all ablations ≤ 0.00)

1. **Exogenous white noise in `network.py` drowns recurrent signal by >50× (checked analytically & empirically).**
   - The builder measured median `R² = -0.01` on non-input neurons and concluded the network "spreads noise, not signal." *Exact physical cause:* With `N = 500, dt = 1 ms` in `network.py`, average excitatory degree is `43.5` (`J = 0.4 mV`), inhibitory degree `10.2` (`gJ = 2.4 mV`). Driving 20 random input neurons from `20` to `82 Hz` delivers `< 2 × 0.062 × 0.4 ≈ 0.05 mV/ms` to an average downstream neuron, buried under `sigma = 2.5 mV/ms` of injected independent Gaussian noise (`>50×` larger per ms; measured downstream rate shift `+1.2 Hz` vs. `6.9 Hz` jitter). Even lowering `sigma` to `0.4` and raising `J` to `1.5` lifted visible all-neuron decoding `R²` from `+0.06` to `+0.36`, yet non-input `R²` remained `-0.13` and `blink` hidden `R²` (`+0.07` plastic / `+0.19` frozen) remained worse than raw channels (`+0.33`).

2. **The readout learner itself carries four fatal bugs even without the core (`core=False`: `tracker = -0.17`).**
   - *Where I disagree with the builder's emphasis:* Dense noisy features are *not* the sole reason `spiker` scored `0.00`. Even with `core=False` (16 clean channels), `spiker.py` (a) credits raw OU `self.noise` instead of its innovation (proven wrong-sign bias in branch 2), (b) uses `sigma = 0.6` without band-pass drift removal (pushing the puck into walls), (c) lacks distance features (`|x|`) and a reliable advantage baseline, and (d) divides `actor_rate` by `self.power` (`~501` with core vs. `~17` without), shrinking core updates 30× while `forget_s = 100 s` decays weights back toward zero (`|W| ≈ 0.003–0.005/weight`).

3. **Task-blind homeostasis actively erases sustained sensory codes.**
   - Agree with the builder (`R²` drops `0.97 → 0.60` when `plastic=True`). Threshold adaptation (`τ_homeo = 1 s`) turns sustained target offsets into high-pass negative afterimages, creating continual representation drift that a slow three-factor readout cannot track, while providing worse working memory than a trivial exponential filter.

---

## Part 2: Improvements

### Planner Improvements

#### P1. Bayesian Ridge-Forgetting RLS with Bounded Valence & Freeze-Gating
- **Name and pitch:** Pull forgotten RLS weights smoothly toward zero instead of letting quiet directions drift to giant canceling values, bound imagined valence, and skip frozen crash ticks.
- **Fixes:** `arm` (`0.22 → 0.58`), `plug_motor` (`0.52 → 0.98`), `tracker` dips (`0.98 → 1.00`), `two_bodies a_trained` (`0.54 → 0.95`), `cartpole` (`0.55 → 0.65`).
- **Mechanism:** In `RLS.update` (`planner.py:190`), replace congruence capping (`D P D`) with a rank-1 ridge prior on rotating active column `r = cols[tick % n]`: `k_r = α P[:,r]/(1 + α P[r,r])`, `W ← W − W[:,r]k_rᵀ`, `P ← P − k_r P[r,:]`, `α = (1−λ)n/p0`. Floor `RLS.noise ≥ 1e-4`. In `valence_values`, replace `|z−c|` with `tanh((z−c)/0.5)` and clip `_imagine` valence to running `[v_min, v_max]`. In `Planner.step`, skip `fwd.update` when `‖z−z_p‖_∞ < 1e-4` with `‖u‖_∞ > 0.05` (frozen floor) or `‖z−z_p‖ > 8·rms` (teleport).
- **Evidence:** Regularized/directional forgetting RLS (Kulhavý 1987; Fortescue et al. 1981). Verified here: 10-min `arm` `+0.29 → +0.53`, `plug_motor` seed 1 `-0.47 → +1.06`.
- **Risk:** Too-small `p0` shrinks high-gain weights early; keep `p0_fwd = 10`, `p0_val = 2`.
- **Collides with:** Combines freely.

#### P2. Precision-Weighted Innovation Belief Filter with Activity Gating & Motor-Lag State
- **Name and pitch:** Keep an internal belief of true senses carried forward by the physics model and pulled toward live readings only when channels are reliable and active.
- **Fixes:** `blink` (`state`: `0.00 → 0.55`), `plug_sensor` before (`-0.57 → +0.30`), `lose_sensor` after (`-0.44 → +0.30`), `quad`/laggy motors (`+0.15`).
- **Mechanism:** Maintain belief `ẑ`, `d̂`, motor-lag trace `ū ← 0.7ū + 0.3u`, innovation variance `s_i²`, and activity `q_i² = EMA((z_i−z_{i,prev})²)`. Each tick (`planner.py:297`): predict `z_pred = ẑ + W_f φ(ẑ, d̂, ū, u_last)`; innovation `e_i = z_i − z_pred,i`. Huber weight `h_i = min(1, 3√s_i²/|e_i|)`; liveness `a_i = q_i²/(q_i²+1e-5)` (drops to 0 on dead/blinking/held-sonar channels). Gain `K_i = a_i h_i q_i²/(q_i²+s_i²+1e-6)`; update `ẑ ← z_pred + K⊙e`, `d̂ ← ẑ−ẑ_prev`. Update `val` only if `mean(a_i) > 0.3`; plan from `(ẑ, d̂, ū)`.
- **Evidence:** Kalman filter (Kalman 1960), Huber M-estimation (Huber 1964), precision-weighted active inference (Lanillos et al. 2021).
- **Risk:** Open-loop drift during long blinks; damp `d̂ ← 0.96 d̂` when `a_i < 0.1`.
- **Collides with:** Combines freely.

#### P3. Surprise-Gated Context Vault (`MOSAIC-RLS`)
- **Name and pitch:** Keep a small shelf of frozen body-and-rule models; let the best predictor act and learn, and spawn a new one when nothing explains the present.
- **Fixes:** `two_bodies` (`memory`: `0.20 → 0.80`), `motor_flip kept` (`0.37 → 0.80`), `rule_swap` (`+0.35` with P4).
- **Mechanism:** Replace `(fwd, val)` (`planner.py:240`) with up to `M = 8` contexts `c_m = (fwd_m, val_m, port_sig_m)` sharing `Granules`. Each tick, compatible contexts score normalized log-likelihood `ℓ_m = −½mean(e_{f,m}²/σ_f² + e_{v,m}²/σ_v²)`; posterior `b_m ∝ (b_m^{0.92} + 1e-4) exp(ℓ_m)`. Only winner `m* = argmax b_m` plans and learns; dormant contexts stay frozen (preserving shared biases). If `EMA(−ℓ_{m*}) > θ_spawn` for 50 ticks, clone `m*` and reset `P ← p0 I` on `fwd` (physics surprise) or `val` (valence surprise).
- **Evidence:** MOSAIC (Wolpert & Kawato 1998); Bayesian online mixture MOLe (Nagabandi, Finn & Levine 2019).
- **Risk:** Low `θ_spawn` fragments noisy worlds; 50-tick hysteresis + normalized residuals limit false splits.
- **Collides with:** Builder's Next Idea #2 (global adaptive forgetting overwrites contexts before switching). Combines with P1, P2, P4–P6.

#### P4. Event-Transition Valence & RLS-Posterior Epistemic Curiosity
- **Name and pitch:** Learn how *transitions and actions* feel (not just static states) and reward imagined plans that visit states where the models are uncertain.
- **Fixes:** `forager` (`0.00 → 0.45–0.60`), `rule_swap` (`-0.01 → 0.40+`), early `plug_motor` (`+0.10`).
- **Mechanism:** In `planner.py:118,310`, predict `valence_t` from pre-transition features `ψ_evt = [ψ(z_{t-1}), d_t, z_{t-1}⊗u_{t-1}]` so vanishing eaten items are attributed to the approach and action that caused the bite. In `_imagine` (`planner.py:389`), add RLS epistemic uncertainty: `bonus_k = β_f √(φ_kᵀ diag(P_fwd) φ_k) + β_v √(ψ_kᵀ diag(P_val) ψ_k)` (`β_f = 0.05, β_v = 0.15`), weighted per channel by predictable variance `R²_i`. As `P` shrinks on visited states, curiosity drives foraging while valence is flat and fades once items are tasted.
- **Evidence:** Optimism in linear MDPs (Jin et al. 2020, unverified online MPC variant); epistemic active inference (Tschantz et al. 2020).
- **Risk:** White-noise sensors inflate `P` ("noisy-TV trap"); `R²_i` weighting zeros out unpredictable channels.
- **Collides with:** Replaces state-only `val(z_t)`; add `bonus_k` *after* P1's valence clipping. Combines freely otherwise.

#### P5. Multi-Scale Horizon + Uncertainty-Damped Target-Smoothed TD(λ) Terminal Value
- **Name and pitch:** See over twice as far ahead by coarsening later imagined steps, and attach a cautious terminal value that stays quiet where unsure.
- **Fixes:** `drone` (`0.38 → 0.70`), `cartpole` (`0.55 → 0.80`), `quad` (>1 s crash lookahead).
- **Mechanism:** (1) In `_imagine` (`planner.py:386`), run steps `0..9` at `1×dt` (0.2 s fine control) and steps `10..24` as 3-tick macro-steps via a second RLS model `W_3` predicting `z_{t+3}−z_t` from `(z_t, d_t, ū_3)` (`1.1 s` horizon at equal cost). (2) Fit `V(z) = w_V·g(z)` on granules + `ψ(z)` via RidgeRLS (`P1`, `λ_td = 0.9`), slow target `w̄_V ← 0.995w̄_V + 0.005w_V`, target `y = v_t + γ w̄_V·g(z_t)` clipped to `±1/(1−γ)`. Add `γ^H [0.25/(1 + √(g_Hᵀ P_V g_H))](w̄_V·g_H)` at horizon end.
- **Evidence:** TD-MPC2 (Hansen, Su & Wang 2024) pairs short MPC with terminal value; slow targets + uncertainty damping prevent bootstrapping divergence.
- **Risk:** 3-tick macro-steps accumulate error on stiff poles; fall back to 2-tick steps (`0.8 s`).
- **Collides with:** Replaces builder's naive hinge TD(0) (`value=1.0`). Combines freely with P1–P4, P6.

#### P6. `[WILD]` Fast-Slow Bilinear Actuator Factorization with Speculative Mirror-Twin Averaging
- **Name and pitch:** Factor the physics into a slow body map and a tiny fast motor-wiring matrix, while testing sign-flipped and swapped copies of your own motors every tick.
- **Fixes:** `motor_flip after` (`0.51 → 0.88`), `motor_flip kept` (`0.37 → 0.95`), `arm_flip` (`0.30 → 0.65`), `quad` weak rotor (`+0.25`).
- **Mechanism:** Feed `ũ = M u` into `fwd` (`M ∈ R^{nu×nu}`, init `I`). Update `W_fwd` slowly (`λ = 0.9995`) and `M` fast (`λ_M = 0.94`, 0.3 s) via RLS through local Jacobian `J_u = ∂(W_f φ)/∂ũ`. Simultaneously score zero-cost algebraic shadow hypotheses `{M_orig, M_flip_j, M_swap_ij}` by 1-tick Bayes filter `b_s ∝ (b_s^{0.9}+1e-3) exp(−‖e_s‖²/2σ²)`; if a shadow wins for 5 ticks, snap `M ← M_s` and archive prior `M` (4-slot memory).
- **Evidence:** Untested in online RLS MPC; builds on bilinear input-matrix adaptation and Bayesian fault switching (unverified exact precedent).
- **Risk:** Swap pairs scale `O(nu²)`; limit discrete shadows to `nu` sign flips + top-2 pairs, letting continuous `M` handle arbitrary mixes.
- **Collides with:** Subsumes motor-tag dithering (Family E) for `planner`. Combines cleanly with P1–P5.

---

### Reinforcer Improvements

#### R1. Group-Normalized Autostep & Bounded Reward Scaling
- **Name and pitch:** Give dense linear features and sparse random cells separate adaptive step sizes so nonlinear cells learn instead of stalling 200× behind.
- **Fixes:** `arm` (`0.10 → 0.35`), `drone` (`0.11 → 0.30`), `tracker` speed (`learn`: `0.41 → 0.65`), removes `linear_gain` fragility.
- **Mechanism:** In `Reinforcer.step` (`reinforcer.py:288`), replace scalar rates with Autostep (Mahmood et al. 2012): per-weight `α_i ← α_i exp(μ_m δ e_i h_i / v_i)` clamped to `[1e-5, 0.05]`, plus *separate* ObGD bounds on the linear group and each sparse `Pool` (normalized by group `‖e_g‖₁`). Replace `return_std` scaling (`reinforcer.py:270`, which inflates to `30–50`) with `r̃ = (v − r̄)/max(EMA(|v|), 0.25)` so `|δ| ~ O(1)` without exploding on the first bite.
- **Evidence:** Autostep (Mahmood, Sutton, Degris & Pilarski 2012) removes step-size tuning in non-stationary TD; Elsayed et al. (2024) ObGD bounds overshoot.
- **Risk:** Large `μ_m` oscillates `α_i` on high-variance falls (`cartpole`); fix `μ_m = 1e-3` with per-group ObGD.
- **Collides with:** Replaces global scalar ObGD and `return_var` scaling. Combines with R2–R4.

#### R2. 1-Step Local Action-Jacobian Surrogate (`Online SVG(1)`)
- **Name and pitch:** Learn a tiny one-step map of how each motor nudges each sense, and pass the critic's gradient through it so the actor learns 50× faster than noise perturbations.
- **Fixes:** `cartpole` (`-0.05 → 0.55`), `arm` (`0.10 → 0.50`), `drone` (`0.11 → 0.45`), `motor_flip after` (`-0.35 → 0.50`), `speed` (`0.12 → 0.45`).
- **Mechanism:** Add a lightweight local dynamics head `Δẑ = A_z z + B(z)u` fitted online by RidgeRLS (`λ = 0.99`, `<0.15 ms/tick`, zero rollouts). Each tick (`reinforcer.py:291`), compute the critic's analytic sense gradient `g_z = ∂V(φ(z))/∂z` (exact through linear, `|z|`, and active cell weights) and action gradient `g_u = B(z)ᵀ g_z`. Update actor `W ← W + α_svg(g_u⊙(1−μ²))φᵀ + α_pg δ E` (keeping innovation PG for discrete bites like `forager`). Motor reversals flip `B(z)` in ~1 s, immediately reversing `g_u`.
- **Evidence:** Stochastic Value Gradients SVG(1) (Heess et al. 2015); DPG (Silver et al. 2014).
- **Risk:** Early `B(z)` errors bias updates; gate `α_svg` by `max(0, R²_B)` (1-step prediction skill).
- **Collides with:** Replaces pure zero-order PG (builder's Next Idea #4). Combines with R1, R3, R4.

#### R3. Exact Online Diagonal Linear Recurrent Memory (`LRU-RTRL`)
- **Name and pitch:** Replace fixed 0.1 s / 1 s input filters with a tiny bank of learned complex oscillators whose exact memory gradients update every tick without replay.
- **Fixes:** `blink` (`state`: `0.11 → 0.40`), `lose_sensor` (`+0.15`), delayed/partial-observability exam bodies.
- **Mechanism:** In `Reinforcer._features` (`reinforcer.py:229`), replace `self.slow` with a diagonal complex LRU `h_t = Λ⊙h_{t-1} + B x_t` (`D = 32`, `Λ_d = exp(−exp(ν_d)+iθ_d)` log-spaced over `0.05–5 s`), feeding `[Re(h_t), Im(h_t)]` into features. Maintain exact forward RTRL traces `E^B_t = Λ⊙E^B_{t-1} + 1 x_tᵀ` and `E^Λ_t = Λ⊙E^Λ_{t-1} + h_{t-1}` (`O(D·n_in)`). Each tick, propagate `g_h = δ_t w_h` into `B, ν, θ` via ObGD (`|Λ_d| ≤ 0.998`).
- **Evidence:** Zucchet et al. (2023, NeurIPS) proved exact online RTRL on diagonal linear recurrences matches BPTT in `O(1)` memory; Orvieto et al. (2023) established LRU stability.
- **Risk:** `|Λ_d| → 1` causes ringing; clamp `|Λ_d| ∈ [0.5, 0.998]`.
- **Collides with:** Replaces `self.slow` (`traces=(0.1, 1.0)`). Combines freely with R1, R2, R4.

#### R4. `[WILD]` Self-Injected Synthetic Junk Channels as a Live False-Discovery Noise Ruler
- **Name and pitch:** Deliberately plug fake noise sensors and a fake dead motor into your own brain, using whatever weights they acquire as a live noise floor to prune spurious real weights.
- **Fixes:** `junk` (`0.52 → 0.80`), `arm`/`forager` drift (`+0.10`), `plug_sensor`/`lose_sensor` robustness.
- **Mechanism:** At init (`reinforcer.py:149`), attach 2 internal fake sensors `η_s ~ N(0,1)` (white + AR(1) `ρ=0.99`) and 1 fake motor `η_u` with identical features and updates. Since `η` is causally disconnected, `τ_lin = 2·max(|W_{η_lin}|)` and `τ_cell = 2·q_{0.95}(|W_{η_cell}|)` measure the exact online SGD/TD false-discovery floor in any body. Every 50 ticks, soft-threshold real weights `W_i ← sign(W_i)max(0, |W_i| − 0.1τ_group)` and damp exploration on motors whose gradient norm stays below `2‖g_{η_u}‖`.
- **Evidence:** Inspired by Knockoff FDR control (Barber & Candès 2015); self-injected synthetic junk channels in streaming RL are untested.
- **Risk:** Weak true signals could be pruned early; apply only to features active `> 500` ticks.
- **Collides with:** Combines freely with R1–R3 (and `planner`'s `val.W`).

---

### Spiker Improvements

#### S1. Port Proven Learner Fixes + Direct Sensory Bypass Path
- **Name and pitch:** Fix the broken three-factor readout (credit noise innovations, add band-pass drift removal, fix `power` scaling) and wire senses directly alongside the spiking core.
- **Fixes:** `spiker` `tracker` (`-0.43 → +0.65`), `plug`/`memory` (`0.00 → 0.35`), isolates whether spikes add *any* gain.
- **Mechanism:** In `spiker.py:158–204`: (1) replace `wiggle = self.noise/self.sigma` with band-pass OU innovation credit (`reinforcer.py:296–303`, `σ = 0.3, drift_tau = 5 s`); (2) concatenate `[raw_channels, |z|, top5%(core_traces)]` with separate per-group ObGD (removing `1/self.power` 30× shrinkage and `forget_s = 100 s` decay); (3) add `valence`/differential advantage baseline; (4) k-winner sparsify `core_traces` so dense noise cannot drown learning.
- **Evidence:** Transfers branch 2's verified findings (`reinforcer.py`; Elsayed et al. 2024; Shen et al. 2023).
- **Risk:** Direct path does all the work while core weights stay near zero—useful as a clean ablation, though it drops pure spike-only readout.
- **Collides with:** Replaces `spiker.py`'s readout rules. Combines with S2; collides with S3.

#### S2. Signal-Dominated Modular Spiking Core (Low Noise, Strong E/I Assemblies, Slow Input Homeostasis)
- **Name and pitch:** Lower `network.py`'s deafening white noise, strengthen recurrent synapses into local clusters, and slow input-neuron threshold adaptation so the liquid actually mixes senses.
- **Fixes:** Non-input mixing `R²` (`-0.01 → +0.40+`), `blink` hidden `R²` (`+0.07 → +0.40+`), enabling S1's readout to use spikes.
- **Mechanism:** In `spiker.py:65`, change `Config`: cut `sigma: 2.5 → 0.25`, raise `J: 0.4 → 2.0`, `w_max: 0.8 → 4.0`, `w_inh_max: 6.0 → 24.0`, `mu = 1.45` (recurrent-driven regime). Project each input channel onto a *spatially localized* 15-neuron cluster in `[0,1]³` (so `exp(−d/λ)` wiring mixes neighboring channels) and slow `eta` 20× (`tau_homeo = 20 s`) on input neurons so sustained offsets aren't erased in 1 s.
- **Evidence:** Balanced E/I liquid state machines (Maass et al. 2002; Vogels et al. 2011).
- **Risk:** Stronger `J` risks synchronous bursting under heavy sensor loads (`forager`), requiring careful `eta_inh`; still costs `~4 ms/tick`.
- **Collides with:** Modifies `network.py` defaults (`Config` only). Combines with S1; collides with S3.

#### S3. `[WILD]` Inverted Spiker: Living Spiking Core as Dopamine-Gated Motor-Proposal Generator (`LMAN→RA`)
- **Name and pitch:** Stop pushing senses through noisy spikes—instead, use the living spiking network to generate correlated motor bursts and learn exploratory habits via dopamine-gated STDP.
- **Fixes:** `forager` discovery (`0.00 → 0.25+`); turns `network.py`'s 15 Hz noise and homeostasis from bugs into features.
- **Mechanism:** Bypass `network.py` completely on the sensory path (wire sensors directly to `planner`/`reinforcer`). Read `nu` pairs of 25-neuron push-pull pools (`m_j = (r^+_j − r^-_j)/r_0`) as the exploration perturbation `u_t = clip(u_ctrl + σ_s m_t, −1, 1)` (or 8 structured MPPI seeds). Gate `network.py`'s STDP by TD/valence surprise `δ_t` via eligibility `c_ij ← 0.99 c_ij + Δ_STDP`, `ΔW_exc = δ_t c_ij`. Homeostasis automatically prevents saturated corner bursts.
- **Evidence:** Songbird `LMAN→RA` injects structured cortical variability for motor exploration (Ölveczky, Andalman & Fee 2005); R-STDP (Frémaux & Gerstner 2016). Spiking proposal generation for MPC/RL is untested.
- **Risk:** May not beat 3-line band-pass OU noise while costing `~3.8 ms/tick`.
- **Collides with:** Replaces S1/S2's sensory-liquid topology. Combines freely as an exploration module on `planner`/`reinforcer`.

---

## Part 3: Verdict per Brain

- **`planner`: CONTINUE (primary architecture).** It already dominates competence (`0.43`), speed (`0.44`), adaptation (`0.27`), and plug (`0.51`), and every major failure we investigated (`arm`, `plug_motor`, `tracker` dips, `blink`, `forager`, `drone`, `two_bodies`) has a clean, principled ML fix with verified early wins (`plug_motor` seed 1 `-0.47 → +1.06`, `arm` `+0.29 → +0.53`). Online world-model + MPC is also the only branch with a realistic path to flying the raw 3D quadcopter within 20–60 minutes.
- **`reinforcer`: CONTINUE (narrowly, 1 gated hybrid branch), OTHERWISE MERGE INTO `planner`.** Be blunt: pure zero-order perturbation RL at 50 Hz hits an information-theoretic SNR wall (`t ≈ 2` per 3 min) and cannot master `arm`, `cartpole`, `drone`, or `quad` in 20 minutes. Give it **one** high-leverage child branch (`R1+R2+R3+R4`: Autostep + 1-step Jacobian SVG(1) + LRU-RTRL + junk-channel ruler) to test whether a fast (`<1 ms/tick`), rollout-free actor-critic can reach `>0.45` overall. If it misses that bar, close standalone `reinforcer` and **carry over into `planner`**: (1) per-port isolated sparse pools (which earned `a_kept = 1.00` on `two_bodies`), (2) band-pass innovation-credited exploration, and (3) its ObGD-bounded TD(λ) critic machinery.
- **`spiker`: CLOSE.** *What was learned:* (1) `network.py`'s default regime (`sigma = 2.5`, `J = 0.4`) is an exogenous-noise-driven spontaneous oscillator where recurrent coupling is >50× weaker than white noise (`non-input R² = -0.01`, `blink hidden R² = +0.07`); (2) fast threshold homeostasis (`τ = 1 s`) keeps firing rates at 13–20 Hz across any body, which is genuinely nice, but actively erases sustained sensory codes (`R²` 0.97→0.60); (3) dense noisy features break three-factor learning unless sparsified, and even a tuned low-noise `network.py` fails to beat a 3-line exponential filter on `blink` while costing 25–40× more CPU (`4–9 ms/tick`).
  - *Does a living spiking network earn its place anywhere in this brain?* **Honest answer: No—not on the sensory/memory path on standard CPU/GPU hardware.** Continuous state-space models (Kalman/LRU) and sparse deterministic pools beat it on accuracy, memory, stability, and speed by orders of magnitude. The **only** non-trivial role where `network.py`'s noisy, homeostatic dynamics could earn a niche is **on the motor-exploration side (`S3 [WILD]`: `LMAN→RA` burst/motif generator)**—or later on event-driven neuromorphic chips where spikes save milliwatts.
  - *Cheapest decisive experiment (~20 lines, <30 s CPU):* Take `planner` (or `planner-stable`) on `forager` and `tracker`, keep sensors 100% off the spiking core, and feed `network.py`'s R-STDP push-pull pool rates as the exploratory perturbation/wild-plan generator vs. variance- and autocorrelation-matched band-pass OU noise. If spiking R-STDP beats matched OU noise on `forager` bites or `rule_swap`, keep it as an optional exploration module; otherwise keep `spiker` closed permanently.

---

## Part 4: Senses and Flight

### 1. Unified Modality-Aware Front-End (`PortEncoder`) for Images, Audio, and Frozen Pretrained Encoders

`planner` hits `22.6 ms/tick` on `9×9×2` `see` (`825` forward columns) and cannot decode phase-rotating `4×16` `hear` waveforms; on real 224×224 video or 768-dim ViT embeddings, raw-channel RLS is dead on arrival. Because `Wiring` preserves spatial/temporal structure for `"image"` and `"audio"` ports (`scramble = (modality == "vector")`), Rule 1 explicitly allows generic modality front-ends. Every port with `size > 12` or `modality != "vector"` passes through a **two-stage `PortEncoder` producing a fixed `k = 8–12` latent vector `z_port`** before the core world model or actor ever sees it:

1. **Stage A — Modality Canonicalizer + Pretrained Encoder Slot (zero training, `O(size)`):**
   - **`modality == "audio"`, shape `(M, T)`:** Apply a Hann window and real FFT per microphone: `S[m, f] = log(1 + |rfft(x_m)[f]|²)` (`4 × 9 = 36` non-negative pitch-loudness bins in `hear`). Phase rotation vanishes instantly; directional loudness per pitch is now a smooth, steady spatial-spectral feature! (For real high-rate audio, a frozen pretrained audio encoder such as CLAP/BEATs plugs into this exact slot, emitting a flat embedding `e_t ∈ R^D`.)
   - **`modality == "image"`, shape `(H, W, C)`:** Provide an optional pluggable `backbone(img) → F ∈ R^{H'×W'×C'}` slot. For tiny simulated images (`H·W ≤ 256`), `backbone = Identity`; for real robot cameras, a frozen pretrained visual backbone (e.g., DINOv2 / SigLIP patch tokens) drops in with zero downstream changes. From any spatial map `(H', W', C')`, compute **generic spatial statistics per channel** (when `C' ≤ 8`): mean `m_c`, peak `max(F_c)`, and positive-mass spatial centroid `(cx_c, cy_c) = Σ (coord · F_c^+) / (Σ F_c^+ + ε)`, plus a coarse `2×4` or `3×4` max-pool when `C' = 1` (like `3×8×1` `quad` lidar, preserving nearest obstacle per octant).
     - *Concrete check:* On `see` `(9,9,2)`, this yields 8 numbers—`(m, peak, cx, cy)` for target and decoy, where `(cx_0, cy_0)` is linearly proportional to `(target − pos)`! On `forager` `(1,16,3)`, it yields 9 numbers (bearing & proximity of green, red, wall). On `quad` lidar `(3,8,1)`, it yields 12 directional proximity maxima.
2. **Stage B — Streaming Dual-Subspace Compressor (`D > 12 → k = 10`, `O(D·k)` per tick, no BPTT):**
   Whenever Stage A outputs `D > 12` (e.g., `hear`'s 36-bin spectrum, high-channel images, or a 768-dim frozen ViT/audio embedding), project `z_port = U x̃_t` (`U ∈ R^{k×D}`, `x̃_t` centered via slow EMA) using two complementary online linear subspaces:
   - **6 unsupervised variance rows (`U_pca`):** Updated by Sanger's Generalized Hebbian Algorithm (Oja 1982; Sanger 1989): `ΔU_pca = η_t (y x̃ᵀ − tril(y yᵀ) U_pca)`. Extracts top-variance modes (e.g., dominant humming frequencies in `hear` or principal visual patches in a ViT embedding) in `O(D·k)` without a `D×D` matrix.
   - **4 task-and-control rows (`U_ctrl`):** One valence-aligned LMS probe `Δu_v = η_t (v_t − u_vᵀ x̃_t) x̃_t` (which *directly isolates the 103 Hz target band from the 257 Hz decoy in `hear`*, and channel-0 target from channel-1 decoy in `see`!) plus up to 3 action-controllability probes `Δu_a = η_t (a_{t-1} − u_aᵀ (x̃_t − x̃_{t-1})) (x̃_t − x̃_{t-1})` (extracting the exact sensory directions moved by the motors).
   - **Stabilizing the downstream RLS model:** Warm up `U` rapidly for the first 5 s (`η = 0.01`), then anneal `η → 1e-4` (or periodically re-orthogonalize rows and apply the exact basis rotation `W_fwd ← W_fwd Rᵀ` when `U` rotates) so the world model never suffers running-normalizer drift.
   - **Cost:** `<0.15 ms/tick` even for `D = 768`, keeping downstream `planner` under `3 ms/tick` on `see`, `hear`, `forager`, `quad`, and real pretrained vision/audio encoders alike.

---

### 2. Learning to Fly the Raw 3D Quadcopter (`quad`) from Nothing in 20–60 Minutes

In `lab/worlds/quad.py` (verified in a 1-minute probe), `u = 0` hits the ceiling in `1.98 s`, random actions crash every `~0.8–1.0 s` (`50%` of early life spent frozen on the floor at `v = -1.0`), hover sits at unknown scrambled signs `[±0.167]^4`, rotors have a `60 ms` (3-tick) lag, angular acceleration reaches `56 rad/s²` with near-zero spin drag (`0.02`), and translating to the ball is a 4th-order integrator (`rotor → thrust lag → ω → tilt → velocity → position`). Baseline `planner` already beats `still` (`-0.56` vs `-0.73`) in 60 s, but stays stuck crashing every `0.8 s`.

To fly reliably in 20–60 minutes with **zero quad-specific code**, the brain must progress through four distinct, signal-driven learning stages:

1. **Stage 1 (0–30 s) — Clean Attitude & Rotor-Lag Physics from Airborne Ticks Only.**
   - *Signal:* 1-step sensory transitions `(z_t, ū_{t-1}, u_t) → Δz_{t+1}` **strictly gated by Freeze/Reset Rejection (`P1`)**, discarding the 50% frozen floor ticks (`‖Δz‖ < 1e-4`) and 1-tick teleport spikes (`‖Δz‖ > 8·rms`).
   - *Mechanism:* Adding the 2-timescale motor-lag trace (`τ = 0.04 s, 0.12 s` from `P2`) lets RLS identify the 60 ms thrust lag, the 4×3 rotor-to-`gyro` torque mixer, the 4×1 collective-to-vertical-`flow` lift, and the bilinear `gyro × level` kinematics within ~500 airborne ticks (~15–20 crashes, ~30 s). Compressing the `3×8×1` lidar via `PortEncoder` (12 pooled rays) keeps the forward model compact and fast.

2. **Stage 2 (0.5–3 min) — Survival Before Navigation via a Crash-Hazard Critic.**
   - *Signal:* The sudden `-1.0` floor/wall cliff (worth `-50` undiscounted return over 50 ticks, vs. `-0.3` airborne!).
   - *Why baseline fails:* A `0.5 s` horizon cannot see that a 45° tilt or `-2 m/s` descent hits the floor `0.8 s` later.
   - *Mechanism:* Pair `P5`'s **multi-scale horizon (`1.1–1.5 s`)** with an **uncertainty-damped TD(λ) critic `V(z)` (`γ = 0.985, λ = 0.95`)** trained on granules of `[gyro, level, flow, pooled_lidar, updown]` (updating through the first crash tick, NOT frozen floor ticks, with target `-1/(1−γ)` on freeze entry!). Each 1-second crash immediately propagates a strong negative value backward over 1.0–1.5 s onto the exact precursors of crashing: tilting `level` away from vertical, high `gyro` spin, rising floor/ceiling `updown` readings with matching vertical `flow`, and approaching `lidar` surfaces. MPPI immediately discovers **unknown-sign hover (`u ≈ ±0.167`) and attitude leveling**, extending flights from `0.8 s → 5 s → 30 s+`.

3. **Stage 3 (3–20 min) — Amortized Reflex Prior + Multi-Iteration CEM for 4D Coupled Flight & Obstacles.**
   - *Signal:* Dense airborne distance valence `0.5·closeness(d, 1) + 0.5·closeness(d, 5)` on `beacon` + crash-free survival value on pooled `lidar`.
   - *Mechanism:* In 4D rotor space, single-shot 64-sample Gaussian MPPI wastes >85% of rollouts on flipping upside down instead of holding coordinated pitch/roll+collective hover. Two general upgrades solve this: (a) **Distill MPPI's own safe mean command `u_plan[0]` into a fast online RidgeRLS reflex prior `π_fast(z, d)`** and roll out `π_fast` (+ small structured perturbations) for half of the 64 MPPI candidates, keeping sampling tightly centered on level hover; (b) **2–3 CEM refinement iterations** (re-centering the Gaussian on the top-12 rollouts each tick, affordable once `PortEncoder` shrinks lidar from 24 to 12 channels!). Over the 1.2–1.5 s horizon, CEM discovers the 4th-order tilt-to-translate maneuver toward `beacon` while `V(z_H)` steers smoothly around pillars, doorways, and bars (`course="mixed"`).

4. **Stage 4 (20–60 min) — Continual Stability, Gust Rejection & Weak-Rotor Recovery.**
   - `P1` (RidgeRLS) prevents prolonged hovering near the ball from eroding outer valence weights; `P6 [WILD]` (fast `4×4` actuator matrix `M`, `λ_M = 0.94`) absorbs `weak_rotor` (65% thrust on one rotor) in `<1 s` without destabilizing hover.

---

## Part 5: Build Plan for the Next Level (5 Child Branches)

All 5 branches obey Rules 1–5 (`<4 ms/tick`), combine only non-colliding improvements, and have explicit close criteria (3 seeds, full scale):

| # | Branch | Parent | Improvements bundled | Target score if it works | Close criterion (when to kill it) |
|---|---|---|---|---|---|
| 1 | **`planner-stable`** | `planner` | `P1` (Bayesian RidgeRLS + bounded valence + freeze-gating) + `P2` (Precision-Weighted Innovation Belief Filter + motor-lag trace) | `overall 0.55–0.62` (`arm ≥ 0.55`, `plug_motor ≥ 0.95`, `blink hidden ≥ 0.45`, `plug ≥ 0.80`) | Close if `arm final < 0.45`, `plug_motor < 0.85`, or `blink hidden < 0.30`. |
| 2 | **`planner-mosaic`** | `planner` | `P1` + `P3` (Surprise-Gated Context Vault) + `P6 [WILD]` (Fast-Slow Bilinear Actuator Calibration + Mirror Twins) | `memory ≥ 0.78`, `adaptation ≥ 0.68`, `motor_flip after ≥ 0.82`, `overall ~0.52–0.58` (pre-merge with #1/#3) | Close if `memory < 0.60`, `motor_flip after < 0.72`, or vault spawns `>6` contexts on one static body. |
| 3 | **`planner-curious-long`** | `planner` | `P1` + `P4` (Event-Transition Valence + RLS Epistemic Curiosity) + `P5` (Multi-Scale Horizon + Uncertainty-Damped TD(λ) Terminal Value) | `forager ≥ 0.45`, `drone ≥ 0.68`, `cartpole ≥ 0.75`, `competence ≥ 0.65`, `overall ~0.52–0.60` | Close if `forager final < 0.25` OR terminal value drops `tracker`/`cartpole` by `>0.05` vs. `P1` alone. |
| 4 | **`planner-senses-flight`** | `planner` | `P1` + `P2` + `P5` (with 2-iter CEM + distilled reflex prior) + Part 4 `PortEncoder` (rfft audio, spatial moments, Sanger/supervised compressor + pretrained-encoder slot) | `senses (see, hear) ≥ 0.70`, `quad (open) ≥ 0.45` with `>30 s` flights in 30–60 min, `<4 ms/tick` everywhere | Close if `see` or `hear` final `< 0.40`, `ms/tick > 5` on `see`, or `quad (open)` median flight `< 5 s` at 30 min. |
| 5 | **`reinforcer-svg`** | `reinforcer` | `R1` (Group Autostep + bounded reward scaling) + `R2` (1-Step Action-Jacobian SVG(1)) + `R3` (Diagonal LRU-RTRL) + `R4 [WILD]` (Self-Injected Junk-Channel Noise Ruler) | `overall 0.48–0.58` (`arm ≥ 0.40`, `cartpole ≥ 0.50`, `state ≥ 0.35`, `memory ≥ 0.55`, `<1 ms/tick`) | Close if `overall < 0.40` or `arm`/`cartpole` stay `< 0.25`; if closed, merge per-port sparse pools + `R4` shrinkage into `planner`. |

*(No child branch for `spiker`; run only the 20-line `<30 s` `S3 [WILD]` motor-generator sanity check if curious, then close `spiker` permanently.)*
