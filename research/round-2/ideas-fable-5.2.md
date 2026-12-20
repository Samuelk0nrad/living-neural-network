# Round 2: diagnosis, improvements, verdicts and build plan (Fable 5.2)

How this was made:

- Parts 1 to 5 were written before I opened the other three reports, the evaluation or `research/round-2/experiments/`. Part 6 was written afterwards. Parts 1 to 5 were not changed after that.
- Experiments: my own scripts calling `lab.life.live(...)`, kept in a temp directory outside the repository. Never more than 2 processes. No exam lives, no `rough`, none of the six child brains. Compute: about 25 minutes for Parts 1 to 5, which is over the limit of about 20 (one run took four times longer than planned on the loaded machine), and about 3 more for Part 6: about 28 minutes in total.
- `research/results/planner.json` still held the old 14 lives when I wrote this, so I have no `see`, `hear`, `pilot` or `course` numbers for the planner.
- Three words are used strictly. **Measured**: I traced it in a life. **Read from the curve**: inferred from the saved 3-seed mean curves. **Reasoned**: from the code only.

## Part 1: diagnosis

### Reference levels that make the curves readable

From the bench's cached references (read only):

| body | still | random | expert | note |
|---|---|---|---|---|
| tracker (raw valence) | −0.39 | −0.92 | +0.79 | a puck pinned at a wall far from the target (valence ≈ −1) scores **−0.52**; a seed that tracks well scores ≈ **1.09** |
| quad, open room | −0.31 | −0.56 | +0.31 | "still" crashes 20 times a minute; a quad that only hovers where it is released and never crashes would get +0.07, which is **0.61** on `pilot` |

A 3-seed mean in a tracker life therefore has only four resting levels: 1.09 (no seed pinned), 0.55 (one), 0.02 (two), −0.52 (three). Most of the planner's "mysterious" plateaus are these numbers.

### 1.1 Planner

**Most of the lost score has one cause: the wall trap. The builder suspected it for the tracker's dips and did not trace it. It is everywhere.**

| life and phase | level in the saved curve | reading |
|---|---|---|
| tracker, dips at minutes 10.7–12.8, 15.5–16.2, 18.7 | 0.55–0.58 | one seed pinned |
| junk, first 10 minutes | 0.47 mean | one seed pinned most of the time (the bench scores only the last 5 minutes and does not see it) |
| motor_flip, the 10 reversed minutes | 0.07, then 0.58, then 1.07 from minute 18 | two, one, no seeds pinned |
| plug_motor, after the plug | 0.55–0.60, flat | one seed pinned for good |
| plug_sensor, after the camera arrives | 0.07 at minute 12, 0.57 from minute 13 to the end | two, then one pinned |
| two_bodies, tracker, second visit | 0.39 mean | one or two pinned throughout |
| sonar only, camera dead, blink | −0.57, −0.44, −0.45 | all three pinned |

Read from the curves: in tracker-family phases with a working camera, about **20 % of all seed-time is spent pinned** (2–7 % in quiet phases; 34–44 % after a flip, a plug or a change of body). If no seed were ever pinned in those phases, the arithmetic on the saved results gives overall 0.31 → about 0.40 on the old six scores, before anything else is improved.

**What the trap is (measured; first 3 minutes of `two_bodies` and `plug_motor` up to minute 12, 3 seeds each, with the model's weights mapped back into the true frame):**

1. The puck is at a wall on 84–99 % of ticks. The forward model's gain for the thruster on the stuck axis has fallen to about zero or slightly negative (−0.002 to −0.024; the true value is +0.06). Pushing against a wall teaches "this motor does nothing", and the sign of what is left is noise. The brain pushes *into* the wall (command +0.2 to +0.5).
2. The valence model's slope toward the target is only +0.04 to +0.19 per unit of distance: the valence `1 − 2·tanh(d/0.5)` is flat far away.
3. The plan scores differ by only 0.3–0.5 of the planner's temperature unit (2–5 when healthy). The planner is indifferent, and the softmax average of indifferent plans is "carry on".

Once, at 22–26 s, a trapped seed left the wall with a correct gain (+0.046) and still did not go to the target. So point 2 binds by itself.

**How an experienced brain gets into it (measured).** At a target jump the valence model predicted −4.3 to −6.3 (the true range is ±1) with a slope of +12 per unit. The plan scores spread over 22–35 temperature units, the brain gave full thrust (+0.48, +0.92) *away* from the target and was at the wall within 0.5 s. The mechanism is known in adaptive control as estimator wind-up and bursting (Åström & Wittenmark 1995; Anderson 1985):

- While the brain tracks well, the offset stays inside ±0.5. There the hinge features `|z + 0.5|` and `|z − 0.5|` are exact combinations of `1` and `z`: the data say nothing about the outer slopes.
- The forgetting (`λ = 0.999`) inflates the uncertainty `P` in every direction the data do not excite, up to the cap, and the cap is the birth value `p0 = 10`. From a 1000-fold confidence that takes ln(1000) × 20 s ≈ 140 s. After about two quiet minutes the brain is as gullible as a newborn about everything outside its daily range.
- Any tick that excites those directions a little then moves the weights with newborn-size steps, so the outer slopes random-walk. At the next big jump the model extrapolates garbage, and the ±4·rms error clip (rms is tiny after quiet tracking) lets it correct only about 0.1 per tick.

In one sentence: the better it tracks, the less it excites, the more it forgets.

**Check by intervention (measured).** `planner:lam_valence=1.0` (the valence model never forgets; a constructor option, nothing else changed) on the trapped `plug_motor` seed: raw valence per 10 s after the plug +0.45 to +0.94, mean +0.81 (default brain: −0.34), at a wall on 0–1 % of ticks. One seed, one life: an existence proof that fits the trace, not a statistic.

**Why the arm gets worse with age (measured; 8 minutes, seeds 0 and 1).**

- The forward model does *not* degrade. The direction of its predicted hand movement over 10 ticks agrees with the arm's true equations (cosine 0.88–0.98 in almost every 30 s bin, size ratio ≈ 1) and drops to about 0.6 only while the arm pushes at a joint stop. A blurred model was my own first suspicion; it is refuted.
- What changes is *which senses decide between plans*. I split the variance of the plan scores into the part that comes from the eye channels (where the target is) and the part from posture and speed channels. Seed 1, per 30 s: eye share 0.68, 0.58, 0.68, 0.47, then 0.07, 0.07, 0.25, 0.16, 0.18, 0.31, 0.13, 0.06, 0.03, 0.15, 0.50, 0.28. Performance follows it. Example, 210–240 s: the hand is 1.0 away from the target, not at a stop, commands are small (0.12–0.19), eye share 0.16–0.18. The brain likes its posture.
- This is the builder's second suspect (weights drifting in directions the data no longer pin down), but it sits in the **valence** model, and it is the same wind-up as in the tracker. The valence regression runs over all channels. A channel the brain can steer (joint angle, joint speed) can be driven to wherever a spurious weight says it feels good. Junk channels are harmless for exactly that reason: the brain cannot steer them.
- Check by intervention: `lam_valence=1.0`, 6 minutes. Seed 0: +0.41 (default +0.38). Seed 1: +0.43 (default +0.24). Minutes 2–6, mean of both seeds: 0.23 → 0.47. The eye share stays at 0.43–0.78. Limits: 2 seeds × 6 minutes, and the bench's steepest decline comes after minute 13, which I did not simulate.
- The builder's first suspect, the joint stops, is real but a separate and constant cost: the brain is at a stop on 30–45 % of ticks and pushes into it on almost every one of them (the expert: 16–17 %). The intervention left that unchanged (36 %).

**Where I disagree with the builder's explanations:**

| builder | what I found |
|---|---|
| plug_motor: "the new motor's babble fades within seconds and the plan then moves along the new axis mostly through the MPPI noise" | Refuted (measured). All three seeds drive the new thruster at expert level within 10 s (raw valence +0.9 at 610 s; model gain 0.05 of a true 0.06). Seed 1 is thrown to a wall at a target jump at 641.9 s and stays pinned to the end (95–100 % at a wall, both gains decayed to ≈ 0.007). Seed 2 is thrown out at 657.1 s and is back at 680 s. (1.1 + 1.1 − 0.5)/3 ≈ 0.57: that is the flat 0.55. |
| flips: "adapts, slowly"; one set of weights with a 20 s memory must be overwritten | Re-learning a flip takes 20 s or less: after the second flip the curve is back at 1.03 within two bins. The 10-minute average of 0.51 is trap time (read from the curve: 0.07 → 0.58 → 1.07 are the two-, one- and none-pinned levels). `kept` 0.37 is low for the reason the builder gives: there is one model and nothing is remembered. |
| two_bodies: "the shared bias and the valence model's bias are overwritten" | A bias adds the same number to every plan and cannot change which plan wins, and RLS re-fits it in under a second. Read from the curve: `a_trained` 0.54 is taken in a minute with one seed pinned (the same brains were at 1.05–1.11 in minutes 4–7), and the whole second visit sits at 0.39. Measured for the first visit: seed 1 is in the trap from 13 s to 160 s. |
| sonar only, camera dead, blink: the planner chases noise; a camera reading 0 looks like "on target" | All three sit at the pinned level (−0.57, −0.44, −0.45 against −0.52). The triggers differ; the resting state is the trap (read from the curve, not traced per seed). |
| arm: end stops first, weight drift second | Both are real. The order is the other way round, and the drift is in the valence model. |
| "the per-feature cap replaced trace-limited forgetting; unproven and may have cost something" | It did. The cap at birth uncertainty is what makes an experienced brain a newborn again in every direction it has not exercised lately. |

Not checked by me: cartpole, drone, forager. The builder's reading of the drone (valence flat beyond 1.5 m, a 0.5 s plan sees no difference) is the dead zone below.

**Root causes, by cost:**

1. **Knowledge that erases itself.** Forgetting + features that are redundant most of the time + a valence regression over every channel. It causes the trap entries of experienced brains, the arm's decline, and through them part of the plug and memory scores.
2. **The dead zone.** Valence saturates far from the target; the planner looks 0.5 s ahead with nothing beyond; its temperature is absolute, so small honest differences are averaged away. It causes every minute spent in the trap, the sonar-only, blind and blink results (−0.44 to −0.57), the drone's distant targets and the forager that never ate.
3. **Contact unlearning.** One signed gain per motor. Pushing against a wall or a joint stop drives it to zero, so the way out is forgotten exactly where it is needed. It turns a trap of seconds into minutes and keeps the arm at its stops.

### 1.2 Reinforcer

**Measured: `motor_flip`, 3 seeds, with the policy's own-axis weight read in the true frame.**

- Before the flip the weight is still climbing at minute 10 (+0.25 to +0.30): the brain has not finished learning the tracker when the test begins.
- During the 10 reversed minutes the puck is pinned far out on the reversed axis (offset 1.2–1.6; at a wall on 27–71 % of ticks). Valence is flat there, and a learner that lives on valence differences gets almost nothing. The reversed weight moves 0.281 → 0.269, 0.216 → 0.154 and 0.251 → 0.133: 4 %, 29 % and 47 % of the way to zero in 10 minutes.
- So the builder's "10 minutes are not enough to relearn" is true, but the reason is the dead zone, not the difficulty of the task.
- "Relearning destroys the old wiring" is wrong: 53–96 % of the weight is still there at flip-back, and two of three seeds are back near their pre-flip level within 1–3 minutes. The low `back` (−0.04) and `kept` (0.34) come from the scoring window (the first 30 s after flip-back, when the puck is still far out) and from one seed that stays pinned.
- A hypothesis of mine that failed: I suspected the centring normaliser (it subtracts a 20 s running mean, so a lasting offset fades from the input). With `reinforcer:center=False` the pre-flip level is similar and one seed, a different one, still stays pinned after flip-back. Not the cause. Why a seed stays pinned after flip-back is untraced.

**Root causes** (the first measured, the others reasoned from the code and the builder's own sweeps):

1. **The same dead zone, and it costs a model-free learner more**: no valence difference, no learning at all. It also dictates the step size of the whole brain. The builder found actor rate 0.01 "runs into walls" and 0.003 "a narrow optimum"; that rate is too small for a 20-minute life (tracker: 4 minutes of nothing; arm, drone, forager about 0.1).
2. **One fixed exploration noise for every body** (0.3 of full command, 0.2 s to 5 s). It knocks the pole over (cartpole −0.05) and is too local for the forager. The builder's own sweep shows no window that serves all bodies.
3. **No way to form products or energies.** Fixed random cells that add 4 inputs cannot make "offset × posture" (arm 0.10) or "loudness at a pitch" (hear −0.16, see −0.09).

### 1.3 Spiker

**Measured: the memory of the living core** (the owner's network with plasticity on, 6000 ticks, firing at 15.2 Hz). A linear decoder tries to recover a white-noise sense channel from k ticks ago.

| what the decoder reads | R² at lag 0, 1, 2, 3, 4, 5 ticks | sum over lags |
|---|---|---|
| the 500 spike traces of the living core | 0.70, 0.27, 0.15, 0.03, 0.00, 0.00 | 1.15 |
| the 8 current sense numbers | 1.00, 0, 0, 0, 0, 0 | 1.00 |
| the senses plus two leaky averages per channel (24 numbers) | 1.00, 0.38, 0.23, 0.15, 0.05, 0.02 | 1.86 |
| 1 s firing-rate estimates; thresholds | 0.00 at every lag | 0.00 |

For the lasting target offset the traces give R² 0.32 against 1.00 for the raw senses: homeostasis adapts a steady input away.

The builder's diagnosis holds and can be sharpened. The core is not only a noisy copy of its input (the builder: 275 of 500 neurons carry no sense information). It also remembers *less* than two leaky averages per channel, at 20 to 40 times the cost, and loses 30–70 % of the present. The "seconds-long afterimage" in the thresholds carried no decodable past in my test.

**Root causes:**

1. Random recurrent wiring with these weights and this noise neither mixes nor stores (builder's measurement and mine).
2. Homeostasis removes exactly what control needs: lasting error signals.
3. The learner on top is weak even without a core (tracker −0.17) and stops learning entirely when its features are dense and noisy (the builder's own noise-feature test).

## Part 2: improvements

Gain numbers are my estimates. Where one rests on a measurement of mine, the entry says so. "Focus" marks ideas from my assigned area.

| # | name | brain | focus area | wild |
|---|---|---|---|---|
| P1 | Two-speed memory | planner | | |
| P2 | One-way muscles | planner | | |
| P3 | Run and tumble | planner | biology of bacteria, dynamical systems | |
| P4 | Hindsight valence | planner | | |
| P5 | Home is where the pain stopped | planner | ethology, self-organisation | `[WILD]` |
| P6 | Flight school | planner | evolution inside one life | |
| P7 | The plan market | planner | markets inside a brain | `[WILD]` |
| P8 | Echo lines | planner | engineered reservoir | |
| R1 | Pink babble | reinforcer | physics of 1/f noise | |
| R2 | Try on a different self | reinforcer | evolution inside one life | |
| R3 | Feel the differences | reinforcer | slow chemical gain signals | |
| S1 | A spiking cochlea | spiker | oscillators, resonance | |
| S2 | Detectors that compete | spiker | self-organisation | |
| S3 | Memory by design | spiker | engineered reservoir | |
| S4 | The noise organ | spiker | criticality | `[WILD]` |

### Planner

#### P1. Two-speed memory

- **Name and pitch**: A slow copy of what the brain knows, which only repeated evidence changes, plus a fast copy for today's surprises. Quiet times no longer erase old knowledge.
- **Fixes**: trap entries and the arm's decline. Arm final 0.22 → 0.40; plug_motor after_final 0.52 → 0.9; pinned time 20 % → under 10 %; motor_flip kept 0.37 → 0.6.
- **Mechanism**: in `RLS`, two weight sets on the same features: `ŷ = (W_s + W_f)·f`, `e = y − ŷ`. Slow: `λ_s = 1`, floor `P_ii ≥ 1e-4·p0`. Fast: `λ_f = 0.99`, cap `0.1·p0`, `W_f ← (1 − ρ)·W_f + e·k_fᵀ`, `ρ = 0.002`: unexcited fast weights leak to zero and cannot wind up. Both models; `_unsure` reads the slow `P`.
- **Evidence**: Smith, Ghazizadeh & Shadmehr 2006: human motor adaptation is a fast plus a slow process, which explains savings. Wind-up: Åström & Wittenmark 1995. Measured: `lam_valence=1.0` freed the trapped seed and held the arm at 0.47 against 0.23.
- **Risk**: a real change of what valence means (rule_swap) lives in the fast copy only and fades.
- **Collides with**: the builder's adaptive forgetting (next idea 2), unless that is applied to `W_f` only.

#### P2. One-way muscles

- **Name and pitch**: The model treats "push" and "pull" on a motor as two separate things, as muscles are. Pushing against a wall then teaches only "pushing does nothing here"; the way back stays known.
- **Fixes**: how long a trap lasts (minutes → seconds) and the arm's time at joint stops (30–45 % → about 20 %). motor_flip after 0.51 → 0.8; plug_sensor gain 0.54 → 0.8; arm final +0.05.
- **Mechanism**: in `forward_values`, replace `u` and `z⊗u` by `u⁺ = max(u, 0)`, `u⁻ = max(−u, 0)`, `z⊗u⁺`, `z⊗u⁻`. A tick spent pushing has `u⁻ = 0` and carries no information about pulling, so that gain survives. `_unsure` is computed per direction, so babble returns in the direction that went dead: `σ_j± = 0.05 + 0.6·sqrt(unsure_j±)`. The 8 wild plans already try both signs.
- **Evidence**: untested here. Keeping the positive and the negative part of a signal as separate features: Shang, Sohn, Almeida & Lee 2016. Biology: every joint is moved by one-way muscles in opposing pairs.
- **Risk**: twice the motor features (the arm's `z⊗u` block doubles). Without two-speed memory the unused direction winds up instead.
- **Collides with**: combines freely.

#### P3. Run and tumble

- **Name and pitch**: When all plans look alike, the brain stops asking its model and does what a bacterium does: hold one command, keep it while things improve, pick another when they worsen.
- **Fixes**: every dead-zone life. plug_sensor before −0.57 → 0.2; lose_sensor after −0.44 → 0.2; blink hidden −0.47 → 0.2; trap time; forager 0.00 → 0.1; drone 0.38 → 0.5.
- **Mechanism**: in `_plan`, `s = std_i(S_i)/unit` (measured: 2–5 healthy, 0.3–0.5 trapped). `s < 1` for 25 ticks: mode RUN. State: held random command `c`, valence trend `g ← g + 0.1·((v_t − v_{t−25}) − g)`, jitter `j`: running mean of `|v_t − v_{t−1}|`. Each tick send `c`; if `g < −j`, tumble with probability 0.1 (new random `c`). Leave RUN when `s > 2`. The models keep learning.
- **Evidence**: Berg & Brown 1972: E. coli climbs chemical gradients this way, without model or sense of direction. The builder's dead end (temperature relative to score spread) shows the *model* must not decide here.
- **Risk**: flat or noisy valence gives a random walk; a held command crashes an unstable body (gate with P5's home).
- **Collides with**: the builder's relative temperature; otherwise combines freely.

#### P4. Hindsight valence

- **Name and pitch**: Besides "how good is this moment" the brain learns "how good were the two seconds after moments like this", from what really happened, and adds that at the end of every imagined plan.
- **Fixes**: seeing past 0.5 s without the builder's failed bootstrapped value. Cartpole 0.55 → 0.75; drone 0.38 → 0.55; forager 0.00 → 0.2 (credit reaches the senses *before* the bite); crash anticipation in the quad.
- **Mechanism**: delay line of the last 100 feature vectors and valences. Each tick, for the features of 100 ticks ago: `G = Σ_{k<100} γ^k·v_{t−100+k}`, `γ = 0.98`; a third `RLS` fits `Ĝ = w_G·[ψ(z), ψ(d)]`. In `_imagine`: `S = Σ_{k<H} γ^k·v̂(ẑ_k) + β·γ^H·Ĝ(ẑ_H)`, `β = clip(1 − mse(Ĝ)/var(G), 0, 1)`: no say until it predicts.
- **Evidence**: measured returns as targets: Sutton & Barto 2018. A learned value ending a short plan: Lowrey et al. 2019; Hansen, Wang & Su 2022.
- **Risk**: `G` describes the brain's own past behaviour: while it behaves badly, everything looks bad; `Ĝ` is flat in the dead zone too.
- **Collides with**: the builder's TD value (`value=1.0`, next idea 3): one terminal value only.

#### P5. Home is where the pain stopped `[WILD]`

- **Name and pitch**: The brain remembers what its senses looked like each time a pain ended, finds what those moments share, and treats that as a place to return to.
- **Fixes**: a goal before any reward exists. Quad: hovering instead of crashing is worth 0.61 by my reference calculation (I expect 0.4–0.5); cartpole +0.1.
- **Mechanism**: relief event: valence rises by over 0.5 within 5 ticks. Next 10 ticks: `h ← h + η·(z − h)`, `q ← q + η·((z − h)² − q)`, `η = max(1/events, 0.05)`. Channels alike at every relief (gyro, up-vector, speed) get small `q`; the others (target, rays) drop out. Added to plan scores in `_imagine`: `−κ·mean_i min(1, (ẑ_i − h_i)²/(q_i + ε))`, `κ = std(v)·(1 − skill_v)`: it fades as the valence model learns.
- **Evidence**: flies approach an odour that coincided with the *end* of a shock: Tanimoto, Heisenberg & Gerber 2004; Yarali et al. 2008. Familiarity-seeking agents learn to balance: Berseth et al. 2021. A set-point imprinted at pain offset: untested.
- **Risk**: arbitrary release states; "speed zero" slows the approach if κ does not fade.
- **Collides with**: curiosity bonuses (they pay for leaving the familiar).

#### P6. Flight school

- **Name and pitch**: Every crash ends a short flight. The brain tries slightly different reflex strengths on each flight and keeps those that stayed up longer: evolution inside one life.
- **Fixes**: `pilot`, `course`: from a crash every second to stable hover within minutes (0.5 at 20 minutes, with P5); cartpole 0.55 → 0.7.
- **Mechanism**: reflex `u = u₀ − B⁺·diag(θ)·[z − h; d]` on P5's home channels. `B`: the forward model's motor-to-sense matrix (it already solves the scrambled wiring); `B⁺`: its pseudo-inverse; `θ`: about 12 gains; `u₀ ← u₀ + 0.01·B⁺·(h − z)` learns hover thrust. Per flight: `θ' = θ·exp(σ·ε)`, `ε ~ N(0, I)`; fitness `F`: summed valence until the next pain. `F' > F̄`: `θ ← θ'`, `σ ← 1.2·σ`; else `σ ← 0.95·σ`. MPPI's mean plan starts as the reflex command.
- **Evidence**: Rechenberg 1973; Mania, Guy & Recht 2018: random search over *linear* policies matches deep RL on simulated locomotion; Sporns & Edelman 1993: selection among movement variants.
- **Risk**: a `B` learned while tumbling is wrong (babble must start small); fitness noise from the target's position.
- **Collides with**: nothing, if reflex and planner are nested as described, not added.

#### P7. The plan market `[WILD]`

- **Name and pitch**: Small controllers each offer a command and a promise of how good the next half second will be. The brain follows the richest credible bidder and afterwards fines it by how far the promise missed. Liars go broke.
- **Fixes**: acting on model errors (the sprint at a jump promised much, delivered −1); indifference; the socket for merging the reinforcer. Overall +0.05; exam +0.1.
- **Mechanism**: traders `i`: MPPI plan, reflex, run-and-tumble, the reinforcer's actor ("habit"), zero. Quotes `p_i`: imagined mean valence over 25 ticks (model-based) or own running realised mean (model-free). A 25-tick lease goes to `argmax_i (p_i + log w_i)`. Afterwards, realised mean `r`: holder's `w_i ← w_i·exp(−2·(p_i − r)²)`; then `w ← 0.99·w + 0.01·mean(w)`: nobody is ruined for ever. All traders learn from all ticks.
- **Evidence**: tracking the best expert: Herbster & Warmuth 1998; Bousquet & Warmuth 2002. A mind as an economy: Baum 1999. Plan sources priced by kept promises: untested.
- **Risk**: an honest pessimist is perfectly calibrated (hence the promise inside the bid); late effects are credited wrongly.
- **Collides with**: feeding the same sources into MPPI as candidates (its softmax ignores wealth): one arbiter only.

#### P8. Echo lines

- **Name and pitch**: Every sense and motor command leaves three fading echoes (0.1 s, 0.4 s, 1.6 s). The models read them too, so they know what was commanded and seen a moment ago.
- **Fixes**: motor lag (arm 0.1 s, quad 0.06 s), dead time and delayed senses. Arm +0.1; cartpole +0.05; blink +0.1 at most (a belief state does that better).
- **Mechanism**: per channel `c` of `[z, u]`: `m_{c,k} ← m_{c,k} + (dt/τ_k)·(x_c − m_{c,k})`, `τ = (0.1, 0.4, 1.6) s`. Appended, linear only, in `forward_values`; `_imagine` rolls them forward exactly, because their rule is known. Features grow by `3·(n_z + n_u)` (tracker +24).
- **Evidence**: measured here: senses plus two echoes per channel hold more of the past (summed R² 1.86) than the 500-neuron spiking core (1.15). Such filter banks as cheap memory for learning dynamics: Wahlberg 1991; de Vries & Principe 1992; Voelker, Kajić & Eliasmith 2019.
- **Risk**: echoes nearly copy their source when things move slowly: wind-up unless P1 is in.
- **Collides with**: the builder's belief state (next idea 1) overlaps for blink, not for lag; both can live together.

### Reinforcer

#### R1. Pink babble

- **Name and pitch**: Instead of one hand-tuned kind of random wiggling, the motors wiggle on all time scales at once, fast twitches and slow drifts equally strong, like the 1/f noise found all over nature.
- **Fixes**: the builder's "the right window depends on the body". Forager 0.05 → 0.15; drone 0.11 → 0.2; cartpole −0.05 → 0.05; speed 0.12 → 0.2.
- **Mechanism**: in `_jitter`, per motor 6 Ornstein-Uhlenbeck processes, `τ_m = 0.04·4^m s` (0.04 s to 41 s), equal variance: `x_m ← ρ_m·x_m + sqrt(1 − ρ_m²)·ξ_m`, `ρ_m = exp(−dt/τ_m)`, noise `n = Σ_m x_m/√6`. Credit the fresh part only, as now: `p = Σ_m sqrt(1 − ρ_m²)·ξ_m/√6`. Size per motor: `σ ← 0.8·σ` at each pain onset, `σ ← min(0.3, 1.01·σ)` per pain-free second.
- **Evidence**: Eberhard, Hollenstein, Pinneri & Martius 2023: pink action noise beats white and Ornstein-Uhlenbeck noise as a default across continuous-control benchmarks.
- **Risk**: the slow parts carry the puck to the walls (the builder's finding with plain OU noise): needs R3.
- **Collides with**: the builder's next idea 2 (learn σ and window per motor): two answers to one problem.

#### R2. Try on a different self

- **Name and pitch**: Instead of shaking the motors, the brain shakes its own wiring a little for a second or two and keeps the change if life went better than expected.
- **Fixes**: bodies that filter out or punish motor noise. Cartpole −0.05 → 0.3; arm 0.10 → 0.2; quad: towards hover.
- **Mechanism**: the actor's weights on the plain (linear) features only. A lease lasts until the next pain, at most 100 ticks: `W' = W + σ_w·E`, `E ~ N(0, I)`, motor noise off. Score `A = Σ_lease δ_t` (the critic's TD errors). `W ← W + η·(A/s_A)·E`, `s_A`: running spread of `A`. Leases come in mirrored pairs (`+E`, `−E`). `σ_w` × 1.2 after a better-than-average lease, × 0.95 otherwise. Hook: `step`; the critic is reused.
- **Evidence**: Sehnke et al. 2010; Plappert et al. 2018 (noise in weights explores more consistently than noise in actions); Mania, Guy & Recht 2018; Salimans et al. 2017.
- **Risk**: one number per lease: too slow for thousands of cell weights, hence linear weights only. In the dead zone `A` is as empty as `δ`.
- **Collides with**: R1 on the same motor (blurred credit): alternate.

#### R3. Feel the differences

- **Name and pitch**: Constant pain stops being news. Like a nose that stops smelling a constant odour, the brain turns up its sensitivity when valence barely changes, so that "slightly less bad" feels like something.
- **Fixes**: the dead zone, for a learner living on differences. motor_flip after −0.35 → 0.2; tracker learn 0.41 → 0.6; adaptation 0.02 → 0.2.
- **Mechanism**: in `_scaled`: level `v̄ ← v̄ + (v − v̄)/500`, spread `s ← s + ((v − v̄)² − s)/500`, output `r̃ = (v − v̄)/max(sqrt(s), s_min)`, `s_min`: 3 × valence's tick-to-tick jitter. Beyond distance 1.5 the tracker's valence changes by 0.005–0.04 per unit; this makes it order 1. The critic also reads `v̄` and `log s`, so a change of gain is predictable.
- **Evidence**: dopamine neurons rescale their response to the current reward range: Tobler, Fiorillo & Schultz 2005. Adaptive normalisation of learning targets: van Hasselt et al. 2016. The spiker builder's differential TD (valence minus its 30 s mean) is the centring half.
- **Risk**: a changing gain is a changing reward: the critic lags; truly flat valence becomes amplified noise.
- **Collides with**: the builder's reward scaling (`valence/max(std(G), 1)`): this replaces it.

### Spiker

#### S1. A spiking cochlea

- **Name and pitch**: Sound is where spikes are the natural tool. Neurons that each ring at one pitch, and fire when it is present, turn raw microphone samples into "how loud is each pitch at each microphone".
- **Fixes**: `hear`, for whichever brain sits behind: −0.16 → 0.5 behind a repaired planner; about 0.1 behind the spiker's own learner.
- **Mechanism**: per microphone 8 resonate-and-fire neurons, pitches 50–350 Hz. Complex state per neuron, updated per audio sample `x` (16 per tick, 800 Hz): `y ← y·exp((−b + iω_k)/800) + x`; fire and reset when `Re(y)` crosses threshold. Output per tick: low-passed spike counts, 32 numbers. The owner's threshold homeostasis sets sensitivity. Hook: an adapter for `modality == "audio"` before `Spiker._channels`.
- **Evidence**: Izhikevich 2001 (resonate-and-fire neurons answer selectively to their own frequency). Untested here.
- **Risk**: an honest rival: the 16-sample power spectrum does the same in three lines (50 Hz bins: the 103 Hz target lands in bin 2, the 257 Hz decoy in bin 5). The cochlea can win only by ringing across several ticks (sharper pitch) and must be compared with that rival.
- **Collides with**: combines freely.

#### S2. Detectors that compete

- **Name and pitch**: Spiking neurons that silence each other, and strengthen the inputs that made them fire, each end up owning one recurring pattern: an eye that grows its own "blob here" cells without a teacher.
- **Fixes**: `see` and any large port: any number of pixels becomes 32–64 numbers. see about 0.1 behind the spiker's learner, 0.5 behind a planner.
- **Mechanism**: per image port 48 of the owner's neurons, each connected to all pixels (rate-coded). The owner's STDP on those weights; the first neuron to fire resets the others; adaptive thresholds make every neuron win equally often; weight sums stay constant. Third factor: STDP size × `(1 + 4·|δ|)` from the critic, so patterns present when valence changes outnumber the decoy's.
- **Evidence**: Diehl & Cook 2015: this circuit learns digit prototypes without labels (95 % on MNIST). Masquelier & Thorpe 2007: STDP finds repeating visual features.
- **Risk**: in `see` the target's position is a *linear* function of the pixels; place cells code it worse than three numbers. Without the third factor half the cells go to the decoy.
- **Collides with**: Part 4's "moments" adapter on the same port: one adapter per port.

#### S3. Memory by design

- **Name and pitch**: A random spiking network forgets within three ticks (measured). Build slowness in on purpose: groups of neurons that keep each other active, and neurons that tire slowly.
- **Fixes**: `blink` for a spiker, nothing else. Target: memory sum from 1.15 to above 1.86 (two leaky averages). No bench gain unless the learner is replaced too.
- **Mechanism**: (a) 20 assemblies of 20 excitatory neurons, connection probability inside × 4, weights × 1.5: states lasting seconds. (b) Threshold adaptation with `τ_θ ∈ {0.3, 1, 3, 10} s`; the readout reads `θ` as well as traces. (c) Homeostasis off, or slower than 10 minutes, on input neurons (it erases lasting signals: R² 0.32). Only wiring and constants in `network.py` change.
- **Evidence**: Litwin-Kumar & Doiron 2012 (clustered networks switch slowly); Bellec et al. 2018 and Salaj et al. 2021 (slowly adapting thresholds as working memory); Mongillo, Barak & Tsodyks 2008 (facilitating synapses). Also the builder's next ideas 1a and 4.
- **Risk**: it reaches two leaky averages at 30 times their cost, no more.
- **Collides with**: the builder's direct path (next idea 2), unless the test compares "direct path + echoes" with "direct path + core".

#### S4. The noise organ `[WILD]`

- **Name and pitch**: Stop asking the spiking network to understand the world; let it be the brain's restlessness. Songbirds have a nucleus whose job is to vary the song so that it can improve.
- **Fixes**: exploration for any brain: babble with structure (bursts, pauses, motors moving together) instead of independent noise. Forager 0.00–0.05 → 0.15; elsewhere equal to R1.
- **Mechanism**: the owner's network without sense input, held at the edge between dying out and running away (one spike causes one further spike on average; the existing homeostasis sets it). Each motor reads the low-passed difference of two random groups of 20 neurons: `n_j = lp(r_{j+} − r_{j−})`. Credit by innovation, as in the reinforcer. Inside the network `Δw ∝ δ × STDP trace`: babble that preceded better-than-expected moments becomes more likely.
- **Evidence**: Ölveczky, Andalman & Fee 2005; Kao, Doupe & Brainard 2005: the songbird nucleus LMAN injects the variability song learning needs. Networks at that edge are active on all time scales: Beggs & Plenz 2003. For a robot: untested.
- **Risk**: six lines of pink noise do as well; then the organ is decoration.
- **Collides with**: R1 (same job; it is the comparison).

## Part 3: verdict per brain

**Planner: continue.** It is the only brain here that learns a body in seconds: a new thruster at expert level within 10 s (measured), a reversed motor re-learned within 20 s (read from the curve). Most of what it loses, it loses in one place, the trap, and the trap has three causes that can each be repaired. Repair first, stack second: any layer put on a core that spends a fifth of its time pinned to a wall will be judged on the trap and not on its merit.

**Reinforcer: merge into the planner.** As a root it is capped by its signal: the builder measured about t ≈ 2 of evidence per 3 minutes, and I measured that in the dead zone it gets next to none (4–47 % of one weight in 10 minutes). Exam 0.16, senses 0, flight 0. What carries over, exactly:

1. The innovation-credit rule (credit only the unpredictable part of smooth noise). It is the branch's real finding and belongs wherever the planner explores with smooth noise.
2. Weights per port that leave a returning body untouched (`a_kept` 1.00): the design rule for the planner's slow memory and for any later library of body models.
3. The actor itself, as the cheap "habit" trader in the plan market (0.12–0.24 ms per tick): trained by every tick, in control only where it has kept its promises.
4. Valence as an input.

What does not carry over: the fixed noise, random cells as the only nonlinearity, one global step size.

**Spiker: close as a root.** The lesson is clear and worth keeping: with the owner's wiring a random recurrent spiking network with local plasticity is not a feature bank. It is a noisy, short-lived copy of its input (memory sum 1.15 against 1.86 for two leaky averages per channel; 275 of 500 neurons carry nothing), its homeostasis removes lasting signals, and a three-factor rule cannot learn from dense noisy features. Whoever wants mixing or memory from spikes has to build it in.

*Is there a role in which a living spiking network earns its place?* In this simulation, where senses arrive as numbers 50 times a second and energy is not measured, I know of none in which spikes beat a non-spiking module of a twentieth of the cost. Two roles have a mechanism: sense organ for fast signals (S1) and noise organ (S4). On real hardware the answer may differ: event cameras and neuromorphic chips deliver spikes natively, and then a spiking front end is the natural adapter.

*The cheapest experiments:*

1. Three minutes of compute: the memory function after S3. It must exceed 1.86. If not, the memory role is closed.
2. About ten minutes: `hear` with three front ends before the same learner: the 16-sample power spectrum, non-spiking resonators, the spiking cochlea. If the spiking one is not at least equal, there is no role in simulation.

If both fail, `network.py` continues as what it is: the owner's own experiment in how living tissue organises itself. That is worth doing for its own sake, but not as this robot's brain.

## Part 4: senses and flight

### How one brain takes an image, sound, and later a pretrained encoder

**A port adapter with a fixed contract.** Every port passes through an adapter before the brain's core sees it. The contract: any port becomes at most `k = 16` numbers plus one "surprise" number; the adapter's cost is linear in the size of the port; the core never sees a pixel. The core's cost (it grows with the square of its feature count) then does not depend on the number of pixels at all.

The adapter has three stages. None needs to know what the port means.

1. **Innate transduction, chosen by the port's declared `modality` and `shape`** (the bench's `Port` carries both, and image and audio ports are not scrambled). Only geometry is used:
   - *image* (h × w × c): per channel, a 3 × 3 grid of average pools and the "moments" of what is bright: mass `m = Σ p`, centre `(x̄, ȳ) = Σ p·(x, y)/m`, spread. 9 × 9 × 2 gives 2 × (9 + 4) = 26 numbers. For large images the same on a fixed grid of patches; cost stays linear in pixels.
   - *audio* (microphones × samples): energy per pitch band per microphone, `log(ε + |FFT_k|²)` or the resonator bank of S1: 4 × 8 = 32 numbers. The raw samples average to zero, so no linear model on samples can ever work. A square has to come from somewhere, and an innate one is cheap.
   - *vector* of any length, including the 384–1024 numbers of a pretrained encoder: a count-sketch. Each input dimension is added with a random sign into 2 of 64 buckets (cost linear in the length; Charikar, Chen & Farach-Colton 2002).
2. **Compression to k numbers by what matters, not by what varies.** PCA keeps what varies most, and the decoy varies as much as the target. Keep instead the directions of the stage-1 output `x` that predict (i) hindsight valence `G` (P4), (ii) the brain's own last motor commands and the next change of its small senses: what I can influence. Mechanism: `x̃` = `x` divided by its running spread; running cross-covariance `C ← (1 − η)·C + η·x̃·yᵀ` with `y = [G, u_{t−1}, Δz_small]`; projection `A` = the top `k` left singular vectors of `C`, recomputed every 250 ticks (a 64 × 10 matrix: microseconds); output `a = A·x̃`. A decoy that my motors do not move and valence does not depend on has zero cross-covariance and drops out without anybody naming it. Related evidence: features learned to predict one's own action ignore what one cannot control (Pathak, Agrawal, Efros & Darrell 2017).
3. **A critical period, then freeze.** `A` adapts for the first 60–120 s after `attach`, then freezes. It reopens when the adapter's surprise (the error of predicting its own next output) stays above 3 times its settled level for 10 s. Reason: the planner's builder measured that inputs which keep being rescaled silently invalidate every model downstream (four-world mean 0.03 with a running normaliser, 0.34 without).

**Where the pretrained encoder plugs in:** stage 1. The owner registers "modality video → frozen encoder"; its output is a vector and goes through the count-sketch and stages 2 and 3 unchanged. The core cannot tell an encoder from the moments adapter. That is the point of the contract.

**Stated limits.** Stage 2 needs movement and valence changes before it finds directions; in a port's first minute a fixed random projection to `k` stands in. If an image port ever arrived scrambled, stage 1 would first have to recover the layout from which pixels change together (Pierce & Kuipers 1997), at a cost quadratic in pixels. And `see` is an easy test: the target's position is an exact linear function of the pixels, so it tests the contract, not vision. For real video everything rests on the frozen encoder.

Expected behind a repaired planner: `see` about 0.7, `hear` about 0.5.

### What it takes to fly the raw quad from nothing

Facts (from `quad.py` and the reference cache): a zero command climbs (hover needs about −0.17); the rotors lag by 0.06 s; "still" crashes 20 times a minute; in flight the valence is about −0.4 plus 0.05 per metre closer to the target, and a crash costs −1 for a second. Hovering where it is released, never crashing, is already worth 0.61. The expert earns the rest by collecting 23–29 balls in 2 minutes.

So the order is: stay up first, then go somewhere. **The first signal is prediction error, not valence.** Early valence carries one bit per second (crashed or not) and arrives too late to say which rotor was wrong. The body's own senses carry 9 numbers every tick from the first tick on.

| step | what is learned | from which signal | when |
|---|---|---|---|
| 1 | what each rotor does to gyro, up-vector and speed: a 4 × 9 matrix `B`, with the lag | prediction error on the body's own senses | first 5–20 s, *if the babble is small*. Commands of ±1 flip the craft in 0.3 s and the data are useless. ±0.1 around a common level gives 50 clean samples per one-second flight. Rule: babble as hard as you survive (× 0.8 at each crash, × 1.01 per second in the air) |
| 2 | where "safe" is: level, not turning, not moving | relief: the state at release is the same after every crash (P5) | after 3–5 crashes |
| 3 | hover thrust, and a reflex that returns to "safe" | `B` inverted gives the direction; flight time between crashes selects the strengths (P6) | minutes 1–3 |
| 4 | that surfaces hurt before they are touched | hindsight valence (P4): ray readings and speed toward a surface 0.5–2 s before a −1 | minutes 3–10; it needs crashes into walls, not only falls |
| 5 | that the target is worth flying to | the valence slope in flight: 0.05 per metre, and +0.8 within 0.7 m | after hover: only a brain that stays up for many seconds can see a slope that small |

**What the planner lacks for this today:** (i) babble scaled by survival; (ii) a set-point before any reward; (iii) a 50 Hz reflex under the planner: 64 sampled plans for 4 rotors over 25 ticks are too coarse to stabilise an unstable body by sampling alone, as cartpole 0.55 already shows; (iv) the rotor lag in the model (P8); (v) for step 5, a way to act on a difference of about 0.1 between plans. With the present absolute temperature (unit about 0.4 in this body: my calculation, not a measurement) the approach is invisible. Run-and-tumble on the valence trend (P3) finds it without a model.

**Honest expectation:** hover by minute 3–5; `pilot` about 0.5 and `course` about 0.4 at 20 minutes; target-seeking flight (0.7 and more) within 60 minutes only if step 5 works, and that is the step I am least sure of.

## Part 5: build plan for the next level

Five branches. A comes first; B, C and D inherit from it and can run in parallel; E comes last.

| branch | parent | improvements that go in together | expected if it works | close it if |
|---|---|---|---|---|
| **A. `keeper`** (the repaired core) | planner | P1 two-speed memory + P2 one-way muscles + P3 run and tumble | old six scores: overall 0.31 → 0.45. motor_flip after ≥ 0.8; plug_motor after_final ≥ 0.9; plug_sensor gain ≥ 0.8; arm final ≥ 0.4; lose_sensor after and blink hidden above 0 | pinned time (at a wall with valence below −0.8) is still above 8 % of seed-time in tracker lives, or arm final is still below arm learn |
| **B. `foresight`** | A | P4 hindsight valence + P8 echo lines | cartpole 0.75; drone 0.55; forager ≥ 0.15; arm +0.1 over A | the summed gain on cartpole, drone and forager is below 0.2 |
| **C. `pilot`** | A (with P8 from B when ready) | P5 home is where the pain stopped + P6 flight school + survival-scaled babble | fewer than 2 crashes a minute by minute 5; `pilot` ≥ 0.5 and `course` ≥ 0.4 at 20 minutes | it still crashes more than 5 times a minute at minute 20 |
| **D. `ports`** | A | the port adapters of Part 4 (moments, band energies, count-sketch, compression by what matters, critical period). Contains the spiker's deciding experiment: S1 against the power spectrum, same brain behind | `see` ≥ 0.7; `hear` ≥ 0.5; all vector-port lives within ±0.03 of A | `see` < 0.3 (the target is linear in the pixels: failing means the contract is wrong) |
| **E. `market`** | A, with the reinforcer as one trader | P7 plan market; the reinforcer's actor with R1 pink babble and R3 feel the differences as the habit trader; run-and-tumble and the reflex become traders | nowhere more than 0.03 below A; `two_bodies` kept ≥ 0.5 for body a; exam ≥ 0.3 (reinforcer alone: 0.16) | overall is below A − 0.03, or the habit trader holds under 5 % of the leases in every life (then the merge buys nothing) |

No collisions inside a branch: P1–P3 touch memory, motor features and the fallback when plans tie; P4 and P8 add a third regression and extra inputs; P5 and P6 are nested (home set-point, reflex toward it, planner around the reflex); in E the market is the only arbiter.

No spiker branch. Its two deciding experiments (Part 3) take minutes, not a branch; the second one rides inside D.

R2 (try on a different self) and S2–S4 are not in the plan: R2 competes with P6 for the same job and P6 starts from a model; S2–S4 wait for the two spiker experiments.

## Part 6: against the other three

Written after reading `evaluation.md` and, where needed, the three reports. Parts 1 to 5 above are unchanged. Two more 10-minute arm lives were run for this part (about 3 minutes of compute, 2 processes).

### 6.1 Where all four agree

Four models reached the same picture independently. That is the strongest result of this round.

- The planner's weak part is its valence model, not its physics (Astra's swap test, Opus's true-valence run, Neon's weight norms, my split of the plan scores and my check of the forward model's directions).
- `plug_motor` is two expert seeds and one seed at a wall. All four of us traced it. Neon and I landed on the same two seconds of the same seed (641–643 s, valence error +3.37).
- The reinforcer's old policy is not erased by the flip. Astra doubted the erasure, Neon saw the weights grow, I measured 53–96 % of the weight left. The builder and Opus say "overwritten"; the measurements say otherwise.
- The spiking core passes on less than it receives. Neon gives the cause (injected noise about 50 times stronger than what a neuron hears from the others). My memory measurement (1.15 against 1.86 for two leaky averages per channel) is the consequence.

### 6.2 Where we differ, and who is right

**1. Is the arm's decline a drift of the valence weights? Opus: no (their E5). Neon and I: yes. Settled by a measurement: each side is half right, and E5 mixed two things.**

Opus switched forgetting off in *both* models, saw the arm get worse and concluded "not drift". I reran that life, and one more with forgetting switched off in the valence model only. Seed 0, 10 minutes, bench units:

| run | first 5 min | last 5 min | whole |
|---|---|---|---|
| default (Opus E2) | 0.40 | 0.29 | 0.35 |
| forgetting off in both models (Opus E5; my rerun gives the same numbers, minutes 8–10 at −0.53, −0.97, −0.86 raw) | 0.38 | 0.16 | 0.27 |
| forgetting off in the valence model only (mine) | 0.41 | 0.43 | 0.42 |
| true valence (Opus E4) | 0.80 | 0.85 | 0.82 |

What the rerun of E5 shows: nothing is wrong until minute 7. Then the forward model's predicted directions go bad (agreement with the true arm 0.25–0.59, before that 0.84–0.98), and the arm sits at a joint stop on 92–100 % of ticks, pushing with commands of 0.6–0.8, to the end. With only the valence model not forgetting, the forward model stays good (0.89–0.99 in the second half), the eye keeps 0.7–0.9 of the decision, and there is no decline.

Conclusions:

- Opus's "not drift" does not follow from E5. The collapse there comes from a forward model that is not allowed to forget. Forgetting is what keeps a linear physics model local, and it is how the brain learns "pushing does nothing here".
- The decline with age is drift: take away the valence model's forgetting and the decline is gone.
- But Opus and Astra are right about the *level*, and I gave the drift too much credit in Part 1. Without drift the arm reaches 0.42; with the true valence 0.82. The larger half of the loss is the shape of the valence model: a sum of separate curves per wire, for something that is a distance.
- So the three recipes of family F1 are not "alternatives for the same slot". The anti-drift rule (Neon) repairs the decline; the distance feature (Opus, Astra) repairs the level. Branch 1.1 should keep both.
- A rule follows: **forget physics fast, keep values.** A model that is only used near where the body is (physics over the next half second) may be local and forgetful. A model that compares places the body is not in (valence) must not be. Nothing at level 3 should slow the forward model's forgetting: not my own two-speed memory (its fast copy is essential) and not a shelf of stored models (a model taken from the shelf must be free to adapt at once).

Limits: one seed, 10 minutes per run.

**2. What launches the sprint into the wall? Neon: the large error at the jump flips the outer slope, so that "further away" looks better. My trace: the sprint starts before that.**

Same seed, same jump (641.96 s). Two ticks later, at 642.00 s, the brain already gives full thrust away from the target (+0.47, +1.00), with plan scores spread over 55 temperature units. At that tick:

- the model's position slope still points *to* the target (+12.4 per unit, three times too steep);
- the forward gains have the right sign (+0.09, +0.03);
- the valence error has hardly been corrected (predicted −4.26, felt −0.89; the error clip holds the correction back).

The slope flattens and flips only afterwards: +6.7 at 642.5 s, +0.85 at 643.0 s, −0.51 at 643.5 s. The puck is at the wall at 643.0 s.

So the sprint is chosen by the weights from before the jump. The tracker's valence model reads two camera wires and two speed wires, and the camera terms said "approach". By elimination the speed wires said "accelerate"; their outer knots are just as unexcited during calm tracking as the camera's. I did not log those weights. Printing them at 641.9–642.1 s would settle it.

Why it matters:

- It is the same fault as on the arm: a wire the brain can steer directly (speed, posture) gets a say in what feels good.
- Clipping imagined valence to the range ever felt (Neon) stops the sprint whichever account is right.
- Distance features *per port* (Opus, Astra) hand the valence model "speed" as a ready-made feature of the motion port. They need the anti-drift rule with them.
- One sentence of my Part 1 is the weaker account: the clip limits the correction of the *value* to about 0.1 per tick, but the slopes move faster, as Neon says.

**3. "F3 only if the trap survives F1 and F2." I expect it to survive, because F1 closes one door of several.**

- Read from the curves: pinned time is 2–7 % in calm phases, but 34–44 % after a flip, a plug or a change of body, and 38 % in the first 10 minutes of `junk`. None of those begins with a long calm stretch.
- Measured: the entry at birth in `two_bodies` (seed 1, thrown out in the second second of life, pinned from 13 s to 160 s) has no forgetting in it.
- Inside the trap, the two things that hold it are untouched by F1. The motor's gain is zero or negative on the stuck side. And the tail of the valence is truly flat, so a sane valence model will learn it faithfully.
- Opus has the contact fact too ("true for thrust into the wall and false for thrust away from it; a model linear in u cannot represent that asymmetry"), but no family repairs it. F2 skips frozen ticks, and a body at a wall is not frozen. P2 (one-way muscles) is that repair.
- A stuck alarm that "searches wider" with a model that says the motor does nothing finds nothing. The exit has to work without the model (P3).

A prediction to check on branch 1.1: the tracker's dips and `plug_motor` are repaired; `motor_flip` after and the `plug_sensor` gain stay below 0.8 unless a model-free exit is built.

**4. "Zero is not nothing: the planner believes it has arrived" (diagnosis 4).** A brain that believes it has arrived, and rests, would score about 0: that is what standing still scores. Sonar only, dead camera and blink score −0.57, −0.44 and −0.45, the pinned level (−0.52). Whatever starts it, those lives end at a wall far from the target. Astra made the same reservation. For branch 1.4 it means: a belief layer on the unrepaired core is measured mostly on whether that core stays out of the trap.

**5. `two_bodies`: "the shared bias is overwritten" (Opus, Neon).** I keep my objection: a bias adds the same number to every plan. Not settled. A per-seed trace of minutes 20–25 would do it.

**6. Reinforcer.** Opus suspected the running normaliser (untested there). I tested its centring half: it did not change the flip result. Neon's finding that the cells learn about 200 times slower than the plain inputs is better than my "they cannot form products": they could, but they never get to learn. Neon is right there.

**7. A number of mine that is too high.** I valued "hover and never crash" at 0.61, from one two-minute life in the open room. Astra's three 20-minute hover lives on the course average −0.11 raw, which is about 0.33. A hovering quad never collects the ball, so its score depends on where the first ball happens to be. Read every "0.61" above as "0.3 to 0.6", and branch C's target (`pilot` ≥ 0.5) as one that needs target seeking, not hover alone.

### 6.3 Which of the six branches I expect to fail

| branch | what I expect | why |
|---|---|---|
| 1.1 `steady` | succeeds, less than hoped | arm, tracker dips and `plug_motor` repaired (points 1 and 2). Pinned plateaus remain after flips, plugs and body changes (point 3) |
| 1.2 `senses` | succeeds on `see`; on `hear` if the tone filters are in | the target's position is linear in the pixels. The score is capped by the old core underneath, whose tracker lives are pinned about a fifth of the time |
| 1.3 `reflex` | hovers, then stalls near 0.3 | Astra's hover is measured and solid. Approaching the target means acting on 0.05 of valence per metre, which the planner's fixed temperature cannot see. Astra's own caveats also apply: the gain is fixed after fitting, and the release detector needs exact repeats |
| 1.4 `belief` | a real gain on `blink`, less on the sonar | gaps of about a second are easy to bridge. The rest is point 4 |
| 2.1 `reinforcer2` | **misses its pass mark of 0.40** | on today's eight scores, senses and flight are 0 for this brain, so the other six would have to average 0.53; they average 0.24. On the old six scores it would still need 0.24 → 0.40. A one-step model gives almost no gradient where a motor reaches valence only through speed and then position, and none in the dead zone |
| 3.1 `spiker2` | **the core adds nothing; close** | the repaired learner with a direct path will work, because it then is the reinforcer. Two controls are needed or the result will be misread: (i) two leaky averages per channel in the direct path, which already beat the core's memory; (ii) pink noise as the rival for the exploration role, or a mere difference in spectrum will be credited to spikes |

### 6.4 What to add at the next level, on top of the stack

In this order:

1. **P3 run and tumble and P2 one-way muscles, in the core, before the layers are judged.** They are the exit from the trap (point 3). P3 also serves two later needs: long straight runs for the forager, which is most of what "curiosity" has to deliver there, and the approach on a slope of 0.05 per metre for the quad.
2. **P4 hindsight valence as the longer look ahead.** Neon explains why the old value hurt: bootstrapping amplified the valence model's defect fifty times. Measured returns have no bootstrap to amplify. The same regression gives "valence for what just happened" (F8) and the warning before a crash.
3. **P1 two-speed memory under the shelf of body models (F7).** The slow copy is what the shelf stores; the fast copy does the adapting. That removes the collision the evaluation lists between "forget faster after a surprise" and the shelf. With the rule from point 1: values slow, physics fast.
4. **P7 the plan market as the one arbiter of the stack.** Reflex against planner: after a motor reversal the reflex's promises fail and it loses its lease within a second, which answers the risk listed for F6. Habit against plan: "plan when unsure, act from habit when sure" needs a definition of "sure", and kept promises is one. Curiosity against the pull of home.
5. **P5 and P6 inside the reflex.** Astra's P6 is my P5, found independently, and Astra measured it. Two things of mine would turn it from a fitted part into a living one: the set-point taken from what is alike across all relief events (a variance, not a test for exact equality), and P6's selection by flight time, so that the gains keep improving for life.
6. **R3 feel the differences** for every part that learns from valence alone (the habit).

What I would not add: S2 to S4, until the two controls for `spiker2` are in.
