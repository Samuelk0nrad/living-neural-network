# Round 2: how to improve the three roots

After level 1 the same four models were asked a different question: not "what should
we build?" but "here are three brains, their code, their notes and their scores: why
do they fail where they fail, and what would you change?". Each model could run the
code. Their reports are in this folder (`ideas-*.md`), the test scripts they wrote
are in `experiments/`.

This file sorts what they found into families and says for each one what speaks for
it, what can go wrong, what it needs, and what we do with it.

| model | angle | report |
|---|---|---|
| Opus 5.5 | neuroscience | `ideas-opus-5.5.md` |
| GPT-6.3 Astra | animal brains and robotics | `ideas-astra-6.3.md` |
| Gemini 4 Neon | machine-learning research | `ideas-neon.md` |
| Fable 5.2 | unconventional approaches | `ideas-fable-5.2.md`: it arrived after level 2 was decided, so the families below come from the other three; see "The fourth report" at the end of this file |

## The verdicts at a glance

| root | Opus | Astra | Neon | what we do |
|---|---|---|---|---|
| 1 `planner` | continue, it is the trunk | continue | continue, "primary architecture" | **continue**: four children now, more after them |
| 2 `reinforcer` | close as a root, move its good parts into the planner | merge into the planner | one last child with a pass mark, otherwise merge | **one last child** with a pass mark (branch 2.1); its parts move into the planner line either way |
| 3 `spiker` | close as the core, after one cheap test | close as a motor brain, after one cheap test | close; the only open role is "source of exploration" | **one last, fair test** (branch 3.1) with the repairs all three asked for; then close or keep |

All three models, independently, would put the next effort into the planner. None of
them wants to drop the other two without a last measurement, and the measurements they
ask for are cheap. That is what level 2 does.

## What the models found out about the planner

These are diagnoses, not ideas, and most were measured, not guessed. They changed the
picture from the builder's own notes.

1. **The planner's sense of "good" goes wrong, not its sense of physics.** The valence
   model (which sensations feel good) is the weak part.
   - Astra gave the planner the true valence instead of its learned one: most of the
     arm's failure disappeared. Giving it the true physics instead did not help.
   - Neon traced the numbers: on the arm the valence weights grow without limit over
     the life (from 4.7 at minute 7 to 21.9 at minute 17). The learning rule forgets
     old data, and nothing pulls weights back that the present data no longer pins
     down. A corrected rule lifted the arm from +0.29 to +0.53 in a 10-minute test.
   - Opus pointed at the shape: valence is fitted as a sum of separate curves, one per
     wire. "Close to the target" is a distance, which needs several wires at once (the
     length of an arrow, not its parts).
2. **The wall trap.** After a long calm stretch the valence model has forgotten what
   "far away" feels like. When the target jumps, one large surprise can flip its
   slope, so that "further away" looks better. The body drives into a corner, where
   pushing changes nothing, and stays there. This one mechanism explains the dips of
   the tracker, the weak `plug_motor` score (one seed of three sits at the wall 97 % of
   the time; the other two score 1.06) and half of `two_bodies`. The builder had
   guessed at other causes for each.
3. **Bad lessons from frozen moments.** After a crash the body is frozen for a second.
   The planner learns from those ticks that motors do nothing. In the quadcopter half
   of early life is such ticks.
4. **Zero is not "nothing".** A blind camera, a dead sensor and a hidden target all
   deliver zeros, and zero is exactly what "on target" looks like. The planner then
   believes it has arrived.
5. **One memory for everything.** Every body and every wiring is learned into the same
   set of numbers, so the last one overwrites the one before.
6. **Too many numbers for pictures.** The planner models every pixel and every pixel
   times every motor. A 9×9 picture costs 23 ms per tick (the limit is 5) and is not
   understood anyway. Raw sound cannot be understood at all in this form, because the
   same tone looks different at every tick.
7. **It cannot fly.** Four rotors, an unstable body, a crash every second: sampling
   random plans almost never finds a hover, and half a second of looking ahead does
   not show the floor coming.

And about the other two:

8. **Reinforcer: its smart cells never woke up.** Each of its 1280 nonlinear cells is
   active 5 % of the time and learns about 200 times slower than the plain inputs
   (Neon, measured: almost zero weight on them after 20 minutes). And learning from
   random wiggles alone carries about a hundredth of the information per tick that a
   model of the body gets: too little for an unstable or a many-jointed body.
9. **Spiker: two separate failures.** The spiking core is driven by its own injected
   noise, about 50 times stronger than what one neuron hears from the others, so
   signals do not travel through it. And the learner on top has four errors of its own
   (it is not the careful learner of the reinforcer), which is why it also failed
   without the core. The level-1 result therefore does not yet show what a repaired
   version can do. Neon tried a quieter, more strongly coupled core: better, but still
   worse than using the senses directly.

## The families of improvements

Named by the model's own numbering: O = Opus, A = Astra, N = Neon; P = planner idea,
R = reinforcer idea, S = spiker idea. "Measured" means the model ran it here.

### F1. A valence model that stays sane

*O-P0 (arrow-length features per port, automatic shrinking of unused weights), A-P1
(distance heads per port, chosen by how well they predict), N-P1 (a learning rule that
pulls forgotten weights back to zero, a bounded curve shape, imagined valence kept
inside the range ever felt).*

- **For it.** All three found it, with different tools. Two measurements: true valence
  repairs the arm (Astra); the corrected learning rule gives arm +0.29 to +0.53 and
  turns the stuck `plug_motor` seed from -0.47 into +1.06 (Neon).
- **Risks.** The three recipes overlap and nobody tested them against each other. Too
  much pull towards zero erases true knowledge of rare situations. Arrow-length
  features assume a port is one arrow; a port may be something else.
- **Needs.** Changes inside the planner's two models. Nothing else.
- **Moves.** competence (arm, tracker dips, drone), plug (`plug_motor`), memory.
- **Decision.** Branch 1.1. The three recipes are compared inside that one build.

### F2. Learn only from moments that mean something

*N-P1 (skip frozen ticks and teleports), Neon's found bug (a silent wire makes the
error limit shrink to zero, so the wire cannot be learned for a second after it wakes
up), Astra's code notes (the update can damage the learner's own bookkeeping).*

- **For it.** Cheap, and it removes known poison. Needed before the quadcopter.
- **Risks.** Telling "frozen by a crash" from "standing still on purpose". A rule that
  skips too much stops learning in a body that really is slow.
- **Decision.** Branch 1.1.

### F3. Notice being stuck, and get out

*O-P1 (a "stuck" alarm like the brain's noradrenaline system: drop the plan, search
wider), A-P2 (veto a command that has been losing for a while).*

- **For it.** The wall trap is the most expensive single failure.
- **Risks.** It treats the symptom. If F1 removes the cause, the alarm only adds noise
  when things are fine. False alarms in bodies where valence is flat for good reasons.
- **Decision.** Branch 1.1, but only if the trap survives F1 and F2.

### F4. A belief instead of raw readings

*The builder's own first wish, O-P2 (a learned trust per wire, readings far off are
ignored), A-P3 (dead reckoning between fresh readings, with a judgement of whether a
reading is fresh at all), N-P2 (trust by how precise and how alive a wire is).*

The brain keeps its own estimate of every sense, moves it forward with what it knows
about its body, and corrects it with a reading only as far as that reading deserves.

- **For it.** Standard engineering (the Kalman filter, 1960) and how animals handle a
  target behind a tree. It is the direct answer to `blink` (-0.47), to the sonar
  (-0.57 where a simple hand-written controller reaches +0.55), and to diagnosis 4.
- **Risks.** The estimate drifts when nothing corrects it for long. Deciding that a
  reading is "not real" without knowing the sensor is the hard part: zeros, held
  values and honest zeros look alike. A belief that is confidently wrong is worse
  than a noisy reading.
- **Needs.** A small model of how senses change. It can be a layer of its own in front
  of any brain.
- **Moves.** state, plug (two of its four parts).
- **Decision.** Branch 1.4, as a layer.

### F5. A front end for each kind of sense

*O (per colour channel: how much, where, how spread; a bank of tone filters per
microphone), A-P8 (small maps, keep the features that help prediction), N (the same,
plus a compressor that learns which directions matter). All three add a slot for a
ready-made, frozen picture network, which was the project owner's idea.*

A picture becomes "where is the bright spot and how big"; a sound becomes "how loud is
each pitch at each microphone". A ready-made network's long output is squeezed into a
few numbers.

- **For it.** Animals do exactly this at the first stage, and the brain never has to
  model single pixels. Neon checked the picture case by hand: the position of the
  bright spot is a straight-line function of where the target is.
- **Risks.** A front end that is too clever knows the task (not allowed: it must
  follow from the kind and shape of the port only). A compressor that keeps learning
  changes the meaning of its outputs under the brain's feet, which is what killed the
  running normalisation in level 1.
- **Needs.** Nothing from the brain behind it: a layer.
- **Moves.** senses, competence (`forager`'s eye), flight (the distance rays), cost.
- **Decision.** Branch 1.2, as a layer.

### F6. A reflex underneath the planner

*A-P6 + A-P7 (learn to balance from the moments after each rescue, then let a fast
loop hold the body while the planner only makes slow requests), O-P7 (a drive to hold
still), O-P6 (move the motors in learned groups), N (a longer look ahead, a value for
danger, and the planner's own good moves stored as a habit).*

- **For it.** The only flight result so far: Astra built the balance part and it kept
  the raw quadcopter in the air for the rest of a 20-minute life after nine crashes,
  on every seed tried (`experiments/astra/long0.py`). It is also how real flight
  controllers and the spinal cord are organised: a fast inner loop, a slow outer one.
- **Risks.** Astra's version recognises the exact pose the simulator puts the drone
  back in, which a real robot would not offer. A reflex with a wrong model is worse
  than none: after a motor reversal it pushes the wrong way, faster than the planner
  can react. In bodies that are already stable it may only be a brake. It changes the
  body the planner is learning about while it learns.
- **Needs.** A small, fast model of how motors move the quick senses. A layer.
- **Moves.** flight; perhaps cartpole.
- **Decision.** Branch 1.3, as a layer. Neon's route (everything inside the planner)
  collides with it and waits: it is the fallback if the reflex stalls.

### F7. Memory: a shelf of models, and try the old wiring first

*O-P3 and O-P5 (up to six model pairs, the best predictor acts; consolidation during
"sleep"), A-P4 and A-P5 (before relearning, test whether a known wiring with one motor
reversed or two swapped explains the surprise; complete memories per body), N-P3 and
N-P6 (the same shelf with a spawn rule; a small fast "motor matrix" on top of a slow
body model).*

- **For it.** Level 1 already showed that keeping things apart is what preserves them.
  "Is it my old wiring, mirrored?" is a seconds-fast test where relearning takes
  minutes.
- **Risks.** Switching at the wrong moment, or splitting one body into many models
  when the world is merely noisy. Several models cost several times the computing.
  It needs models worth keeping: on top of today's valence model the shelf would
  compare garbage with garbage.
- **Decision.** Level 3, on top of branch 1.1.

### F8. Curiosity, and valence for what just happened

*The builder's wish 4, O-P4, N-P4, A-P8/R2/R3 for rare events.*

Valence is tied to what the brain just did and saw (the food vanishes the moment it is
eaten), and plans get a small bonus for going where the model is still unsure.

- **For it.** `forager` and `rule_swap` are at zero because nothing ever makes the
  creature drive anywhere.
- **Risks.** A sensor that is pure noise is forever "interesting". The bonus must fade
  where there is nothing to learn.
- **Decision.** Level 3, on top of branch 1.1 (it changes the same model as F1).

### F9. Seeing further ahead

*O-P8 (two time scales), N-P5 (the later part of a plan in coarser steps; a cautious
value for "where this leads"), the reinforcer's critic reused as that value (O-R2).*

- **For it.** Half a second is too short for the drone's far targets and the falling
  pole.
- **Risks.** Level 1 tried a value and it made things worse (0.52 to 0.34). Neon's
  explanation: it inherited the valence model's defect, fifty times amplified.
- **Decision.** Level 3, after F1.

### F10. The reinforcer's repairs

*N-R1 (separate step sizes for the plain inputs and the sparse cells), N-R2 and O-R3
(a one-step model of what each motor does to each sense, so the actor learns from a
gradient instead of from lucky wiggles), N-R3 (a small learned memory), N-R4 (fake
junk wires as a ruler for what counts as noise), A-R1 to A-R3, O-R1 and O-R4.*

- **For it.** Diagnosis 8 is specific and measured. At 0.1 to 0.4 ms per tick this
  brain is ten times cheaper than the planner, which matters on a robot.
- **Risks.** With a model inside, it is no longer pure trial and error, and may end up
  as a weaker planner. Neon's own pass mark: an overall of 0.40.
- **Decision.** Branch 2.1, once. Whatever it scores, its proven parts (separate
  weights per port, the careful learner, a value function) are candidates for the
  planner line at level 3, where "plan when unsure, act from habit when sure" is the
  natural way to join the two.

### F11. The spiker's last test

*S1 of all three (give it the reinforcer's proven learner and a direct path for the
senses), N-S2 and O-S2 (a quieter, clustered core that carries signals), A-S2/A-S3
(read the core's after-image; use spikes as a change alarm), N-S3 and O-S3 (turn it
round: senses bypass the core, and the living network produces the exploratory
movements, the way a songbird's brain produces babbling).*

- **For it.** Diagnosis 9: level 1 measured a broken learner on a core drowned in
  noise. Two models independently proposed the turned-round role.
- **Risks.** The expected outcome is "the direct path does all the work". The honest
  comparison is always against the same brain without the core, and against plain
  filtered noise of the same strength.
- **Decision.** Branch 3.1: repaired learner, quieter core, both roles, matched
  controls. If the core adds nothing measurable in any role, the branch is closed with
  that as its lesson.

## What collides with what

- The three recipes in F1, the two in F3 and the three in F4 are alternatives for the
  same slot. One build compares them and keeps the best.
- F6 (a reflex as a layer) and Neon's flight route (inside the planner) both want to
  be the thing that keeps the body up. Reflex first.
- "Forget faster after a surprise" (the planner builder's wish 2) collides with F7:
  it would erase the old body just before the shelf could store it. F7 wins.
- F7, F8 and F9 change the same code as F1 and need its result. They come after it.
- F4, F5 and F6 are layers around the planner. They collide with nothing, so they are
  built at the same time and stacked afterwards.

## Level 2: what gets built

| branch | parent | what | families | built as |
|---|---|---|---|---|
| 1.1 `steady` | planner | a valence model that stays sane, clean learning data, a way out of the wall trap | F1, F2, F3 | a new planner core |
| 1.2 `senses` | planner | front ends for pictures and sound, a slot for a ready-made picture network | F5 | layer |
| 1.3 `reflex` | planner | a learned reflex that holds the body steady under the planner | F6 | layer |
| 1.4 `belief` | planner | its own estimate of the senses instead of raw readings | F4 | layer |
| 2.1 `reinforcer2` | reinforcer | the repaired learner with a one-step model | F10 | new brain, pass mark 0.40 |
| 3.1 `spiker2` | spiker | repaired learner, quieter core, both roles, matched controls | F11 | new brain, or close |

Level 3 then stacks whatever works (`senses` on `belief` on `reflex` on `steady`) and
adds memory (F7), curiosity (F8) and a longer look ahead (F9) to the core.

## The fourth report (Fable 5.2)

It arrived on 19 December, when level 2 was decided and three of its branches were
being built. It wrote its own diagnosis and ideas first (its Parts 1 to 5) and read
this file and the other reports only afterwards; its Part 6 answers them. Its
measurements are small (one to three seeds, lives of 3 to 10 minutes), so each is a
lead to confirm, not a result.

### Where four models now agree

- The planner's weak part is its valence model, not its physics.
- `plug_motor` is two expert seeds and one seed at a wall.
- A motor reversal does not erase the reinforcer's old policy: 53 to 96 % of the
  weight is still there when the motor flips back.
- The spiking core passes on less than it receives.

### What it adds to the diagnoses

10. **The wall trap is most of the planner's lost score.** A three-seed mean in a
    tracker life has four resting levels: 1.09 (no seed pinned at a wall), 0.55 (one),
    0.02 (two), -0.52 (three). The plateaus in the saved curves are these numbers. In
    tracker lives with a working camera about a fifth of all time is spent pinned: 2
    to 7 % in quiet phases, 34 to 44 % after a flip, a plug or a change of body.
    Without pinning, the mean of the six old scores would be about 0.40 where it is
    0.31 (arithmetic on the saved curves).
11. **Three things hold the trap** (measured). Pushing against a wall teaches the
    model that this motor does nothing, so the way out is forgotten exactly where it
    is needed ("contact unlearning"). The valence really is flat far from the target
    ("the dead zone"). And the plans then differ by less than the planner's fixed
    temperature, so it averages them into "carry on".
12. **How an experienced brain gets in:** "the better it tracks, the less it excites,
    the more it forgets". During calm tracking the data say nothing about the outer
    parts of the valence curve. Forgetting lets the uncertainty there grow back to its
    birth value within about two minutes, and the next small excitation moves those
    weights with newborn-size steps. Adaptive control knows this as estimator wind-up.
13. **The arm: the dispute between Opus and Neon is settled, and each is half right.**
    The decline with age is drift of the valence weights: with forgetting switched off
    in the valence model alone it is gone (0.42 over 10 minutes, against 0.35 and
    falling). The low level is the shape of the valence model: with the true valence
    the arm reaches 0.82. Opus's test that spoke against drift had also stopped the
    forward model from forgetting, and that model then collapsed. The rule that
    follows: **forget physics fast, keep values.**
14. **Diagnosis 4 needs a correction.** A brain that believed it had arrived would
    rest and score about 0. The lives with the sonar alone, a dead camera and a
    blinking target score -0.57, -0.44 and -0.45, which is the level of a body pinned
    at a wall (-0.52). Whatever starts it, those lives end in the trap.
15. **The reinforcer after a motor reversal starves in the dead zone.** Where valence
    does not change, a learner that lives on valence differences learns next to
    nothing: 4 to 47 % of one weight in 10 minutes.
16. **The living spiking core holds less of the recent past than a plain filter.** A
    linear decoder recovers a sense reading of up to 5 ticks ago with a summed R² of
    1.15 from the 500 spike traces, and of 1.86 from the senses plus two leaky
    averages per channel, at a twentieth of the cost. Thresholds and firing rates
    carry no decodable past.

### Its improvements

Its own numbering: P = planner, R = reinforcer, S = spiker. The leaf numbers are those
of `../TREE.md`.

| idea | in one sentence | what we do |
|---|---|---|
| P1 two-speed memory | a slow copy that only repeated evidence changes, plus a fast copy for today that leaks back to zero | a candidate for the anti-drift rule in branch 1.1; at level 3 it goes under the shelf of body models (L33) |
| P2 one-way muscles | "push" and "pull" on a motor are separate features, so pushing into a wall does not erase the way back | offered to branch 1.1 for getting unstuck (L34) |
| P3 run and tumble | when all plans look alike, hold one command while valence improves and change it when it worsens | offered to branch 1.1 for getting unstuck (L35) |
| P4 hindsight valence | learn "how good were the two seconds after moments like this" from what really happened, and add it at the end of each imagined plan | level 3, as the longer look ahead (L36) |
| P5 home is where the pain stopped (wild) | what the senses have in common each time a pain ends becomes a place to return to | offered to branch 1.3 (L37) |
| P6 flight school | try slightly different reflex strengths on each flight and keep those that stayed up longer | offered to branch 1.3 (L38) |
| P7 the plan market (wild) | several small controllers promise how good the next half second will be; the richest credible one acts and is fined for a broken promise | level 3, as the one arbiter of the stack (L39) |
| P8 echo lines | every sense and every command leaves three fading echoes that the models read too | level 3, early: it is the idea aimed at late motors and late senses (L40) |
| R1 pink babble | exploration noise on all time scales at once | a candidate in branch 2.1 (L41) |
| R2 try on a different self | shake the weights for a second or two, not the motors, and keep the change if life went better | a candidate in branch 2.1 (L42) |
| R3 feel the differences | rescale valence by its recent level and spread, so that "slightly less bad" feels like something | a candidate in branch 2.1 and for every part that learns from valence alone (L43) |
| S1 a spiking cochlea | neurons that each ring at one pitch turn raw sound into loudness per pitch | the deciding experiment for "spikes as a sense organ", against the plain power spectrum (L44) |
| S2 detectors that compete | spiking neurons that silence each other each end up owning one recurring pattern | waits for the two deciding experiments (L45) |
| S3 memory by design | groups of neurons that keep each other active, and thresholds that tire slowly | part of branch 3.1, role B; it must beat two leaky averages per channel (L46) |
| S4 the noise organ (wild) | the network without senses, at the edge between dying out and running away, as the brain's restlessness | part of branch 3.1, role C, with pink noise as the rival (L47) |
| the port adapter | fixed features first, then compression "by what matters, not by what varies", adapting only in the first minutes after a port is attached | the fixed part is what branch 1.2 builds; the learned part waits (L48) |
| babble as hard as you survive | exploration shrinks at every crash and grows with every second without one | offered to branch 1.3 (L49) |

### What speaks for it, and what against

- **For it.** It is the only report that traced the trap from the inside, and its
  arithmetic on the saved curves (the four resting levels) can be checked by anyone.
  Two of its claims were tested by intervention. After reading the others it corrected
  itself in two places: the weight it had given to drift on the arm, and the value of
  hovering.
- **Against.** The measurements are small. The intervention on `plug_motor` is one
  seed in one life; the arm runs are one or two seeds of 6 to 10 minutes, and the arm's
  steepest decline in the bench comes after minute 13, which it did not simulate. Its
  gain estimates are guesses. Run and tumble holds a command blindly, which crashes an
  unstable body unless something else holds it up. The plan market credits late
  effects to whoever happens to be in charge at the time. P5 and P6 learn from pain
  that ends, which a body that never hurts never offers.

### What it changes

1. **Family F1: keep both.** The anti-drift rule repairs the decline, the distance
   features repair the level. They are not alternatives for one slot, as this file
   says above. Passed to the builder of 1.1.
2. **Family F3 is no longer "only if needed".** The trap has entries that no calm
   stretch precedes (after flips, plugs and changes of body, and in the first seconds
   of life), and inside it the unlearned motor and the flat valence remain. Its
   prediction, to be checked on 1.1: the tracker's dips and `plug_motor` are repaired,
   while `motor_flip` after and the gain in `plug_sensor` stay below 0.8 unless an exit
   is built that does not ask the model. One-way muscles and run and tumble were
   passed to the builder of 1.1 as candidates.
3. **The layers are judged on the repaired core.** A layer on a core that is pinned a
   fifth of the time is measured on the trap. `senses` and `reflex` are being built on
   the old planner; their final numbers are taken again on `steady`. `belief` waits
   for `steady`.
4. **The order at level 3.** First the exit from the trap, if 1.1 does not deliver it.
   Then echo lines for late motors and late senses, and hindsight valence as the
   longer look ahead: measured outcomes have no bootstrap that could amplify the
   valence model's errors, which is what sank the value in level 1. Then two-speed
   memory under the shelf of body models, which removes the collision between "forget
   faster after a surprise" and the shelf. And the plan market as the arbiter between
   reflex, plan and habit.
5. **The spiker's test gets cheaper and stricter.** Two deciding experiments of
   minutes come first (the memory function of a redesigned core against 1.86; `hear`
   with a spiking cochlea against the plain power spectrum), and two controls are
   added (two leaky averages per channel for the memory role, pink noise for the
   exploration role). The brief of 3.1 is updated.
6. **Its expectations for the six branches**, written down so that they can be
   checked: 1.1 succeeds, less than hoped; 1.2 succeeds on `see`, and on `hear` if
   tone filters are in; 1.3 hovers and then stalls near 0.3; 1.4 a real gain on
   `blink`, less on the sonar; 2.1 misses its pass mark; 3.1 the core adds nothing.
7. **Hovering alone is worth 0.3 to 0.6** in `pilot`, depending on where the first
   ball happens to be.

Its verdicts: the planner continues (repair first, stack second); the reinforcer is
merged into the planner (what carries over: crediting only the fresh part of smooth
noise, separate weights per port, valence as an input, and the actor as a cheap
habit); the spiker is closed as a root after the two deciding experiments. With this,
all four reports advise against the spiking network as the core of the brain, and
three of four against the reinforcer as a root of its own. None of the four had the
planner's exam number when it wrote (0.03, against the reinforcer's 0.16).
