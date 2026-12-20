# Round 1: the ideas, sorted and judged

Four models each wrote 10 ideas without seeing the others: Opus 5.5 (focus: mammalian
brain), Gemini 4 Neon (machine-learning research), GPT-6.3 Astra (animal brains and
robotics) and Fable 5.2 (unconventional approaches). The raw lists are in this folder
(`ideas-*.md`). This file groups the 40 ideas into families, and for each family says
what speaks for it, what can go wrong, what it needs to get running, and what we do
with it.

When several models arrive at the same idea independently, that counts as evidence.
Three families (A, D and E below) were proposed by all four models, and all four put
A first. The Fable list arrived after the first builds had started; it confirmed the
choice and is folded in below.

## Verdict at a glance

| family | proposed by | verdict |
|---|---|---|
| A. Learn a model of the body, plan with it | Opus 8 + 2, Neon 2, Astra 1, Fable 10 (every model's first choice) | **root 1 "planner"** |
| B. Trial and error with a dopamine signal | Neon 1, Opus 3, Astra 4 | **root 2 "reinforcer"** |
| C. The living spiking network as the core | the project itself; Opus, Astra and Fable 5 as a later test | **root 3 "spiker"** |
| D. A library of contexts: switch, don't overwrite | Opus 6, Neon 8, Astra 3, Fable 2 (in every top 3) | first add-on, level 2 |
| E. Motor tags: every motor hums its own tune | Opus 9, Neon 9, Astra 2, Fable 1 | add-on, level 2 |
| F. Surprise sets the learning rate | Opus 5, Fable 6 | add-on, with D |
| G. Trust sensors by how predictable they are; be curious | Opus 1, Neon 5, Neon 4 | add-on (junk sensors, exploration) |
| H. Replay and sleep | Opus 4, Opus 10 | add-on, later |
| I. Memory cores | Neon 3, Neon 6, Astra 6, Fable 5 | add-on for the `state` score |
| J. A bus for ports: every wire is a token | Opus 7, Neon 7, Fable 3 | later, when sensors get large |
| K. Separate "what will happen" from "do I like it" | Astra 10, Astra 9 | add-on for rule changes |
| L. Small-animal tricks | Astra 5, 7, 8 | parked, see below |
| M. A market of tiny policies | Neon 10 | parked |
| N. A diary: store everything, look up similar moments | Fable 9 | candidate add-on or rival for D |
| O. Neurons that each predict (compress) the stream | Fable 4 | candidate replacement for the body map |
| P. A drive to keep options open | Fable 7 | add-on (behaviour before any valence) |
| Q. Evolve the learning rule | Fable 8 | parked: days of compute, and it is a training phase |

Why these three roots: A and B are the two standard ways to get behaviour from a
feeling of good and bad, and the models ranked them first. D came second in the
votes, but it is a wrapper: it needs a learner underneath, so it is scheduled as the
first improvement instead of a root. The third root is C, because this project began
as a spiking network and the question "can the brain-like core do the job?" deserves
a direct answer, not an assumption.

## A. Learn a model of the body, then plan with it

**What it is.** The brain keeps learning two things: what its motors do to its senses,
and which sensations feel good. Every tick it imagines a handful of short futures and
takes the first step of the best one.

**For it.** Every transition teaches the model something, even when valence is flat,
so it learns in seconds to minutes. Physics and preferences are stored separately:
after a motor reversal only the physics is relearned, after a rule change only the
preferences. A new motor is usable as soon as its effect is known. Evidence: PETS
(Chua et al. 2018), TD-MPC2 (Hansen et al. 2024, one set of hyperparameters over 100+
control tasks), DreamerV3 (Hafner et al.), classic self-tuning regulators (Åström &
Wittenmark 1973), cerebellar forward models (Wolpert, Miall & Kawato 1998).

**Problems and risks.**
- The planner exploits errors of the model: it goes where the model is wrong in a
  flattering way.
- Sparse valence (the forager's food) gives the planner nothing to climb.
- Short horizons on unstable bodies: the pole may fall before the model is any good.
- The published successes have episodes and resets; a never-reset version is less
  tested.
- The deep versions need a GPU, a replay buffer and backprop, and lose plasticity
  over long runs (Dohare et al. 2024). The cheap linear versions cannot express
  motor effects that depend on the state (an arm, wheels and an eye).

**To get it running.** Online regression (recursive least squares), a sampling
planner, motor babbling. About 300 lines of NumPy, milliseconds per tick. Start
linear; add a fixed random expansion where needed; only go deep if that saturates.

## B. Trial and error with a dopamine signal

**What it is.** A critic predicts how good the near future will feel. When things turn
out better or worse than predicted, that surprise (the "dopamine") strengthens or
weakens whatever the brain just did. The situation is represented by a large sparse
random layer, like the fly's mushroom body.

**For it.** The simplest truly live learner: one small update per tick, no model, no
replay. Evidence: dopamine as TD error (Schultz, Dayan & Montague 1997), streaming
deep RL without replay (Elsayed et al. 2024), actor-critic on a real robot (Degris,
Pilarski & Sutton 2012), fly-inspired sparse codes reduce forgetting (Shen, Dasgupta
& Navlakha 2023).

**Problems and risks.**
- Sample-hungry. Opus expects "hours, not minutes" for cart-pole from scrambled
  senses.
- Random noise on every tick barely moves a body with inertia; exploration has to be
  correlated in time.
- Forgets a body when it learns another one. No memory for hidden things.
- After a rule change everything has to be unlearned through experience.

**To get it running.** About 200 lines of NumPy, microseconds per tick. The open
question is not whether it runs but whether 20 simulated minutes are enough.

## C. The living spiking network as the core

**What it is.** The spiking network that exists in this repository becomes the middle
of the brain. Senses are injected as currents, the network's activity is read out by
a critic and by motor outputs, and learning is a three-factor rule: activity before,
activity after, and dopamine.

**For it.** It is the brain-like answer, and recurrent activity gives memory for free
(a "liquid": Maass et al. 2002). Spiking actor-critics have solved cart-pole (Frémaux
et al. 2013). It is the only root in which the network itself keeps changing (STDP,
homeostasis) while it works.

**Problems and risks.**
- Spikes are noisy; readouts of 500 neurons are much noisier than exact numbers.
- Three-factor learning in spiking networks is slow in every published result.
- The network's own plasticity may scramble the code the readouts rely on.
- Cost: about 4 ms per tick for 500 neurons at a 1 ms step.

**To get it running.** The existing `network.py` unchanged (500 neurons, 1 ms step,
measured stable), ON/OFF current injection, trace readouts. Two switches make the
result interpretable: without the core, and with the core's plasticity frozen.

## D. A library of contexts

**What it is.** The brain keeps several models of "the body I am in". The one that
predicts the present best is in charge and is the only one that learns; when nothing
fits, a new one is born. Going back to an old body is a switch, not a relearning.

**For it.** The most direct answer to forgetting. Evidence: MOSAIC (Wolpert & Kawato
1998), the COIN model of human motor memory (Heald, Lengyel & Wolpert 2021), online
mixtures of dynamics models (Nagabandi, Finn & Levine 2019).

**Problems and risks.** The birth threshold: too low and the library fragments in
noise, too high and an old model is overwritten before a new one appears. A rule
change is invisible in the physics, so valence predictions must take part in the
switch. It needs a good forward model first, which is why it sits on top of root 1.

## E. Motor tags

**What it is.** Each motor gets a faint private signature added to its command (a
code or a tone). By listening for each signature in the senses, the brain always
knows which motor moves what, and in which direction. A reversed or swapped motor is
noticed in about a second and corrected without relearning the skill.

**For it.** All three models proposed it independently, two of them as their "wild"
idea. It is cheap (about 100 lines) and wraps any controller. Closest known work:
extremum-seeking control (Krstić & Wang 2000), spread-spectrum system
identification, songbird motor variability (Fiete, Fee & Seung 2007), self-modelling
robots (Bongard, Zykov & Lipson 2006). None of the models knows of anyone using it to
repair a learned policy.

**Problems and risks.** A motor's effect can depend on the state (wheels and an eye),
then one global map is too crude. Effects that arrive through integrators come late.
The hum can disturb delicate balance. A planner with a fast model (root 1) may
already adapt as quickly, which would make the tags unnecessary there; they matter
most for root 2.

## F. Surprise sets the learning rate

A few global knobs, like the brain's neuromodulators: when prediction errors suddenly
rise, learn faster and explore more; when the world is stable, calm down. Evidence:
Yu & Dayan 2005, Doya 2002, Behrens et al. 2007. Risk: thresholds that fit one world
misfire in another. About 80 lines around any learner; natural partner of D.

## G. Trust by predictability, and curiosity

Each sensor channel is weighted by how well it can be predicted, so noise and dead
sensors fade out by themselves (Opus 1, Neon 5). A committee of models that disagree
marks what is worth exploring (Neon 5); prediction error in a learned summary space
as curiosity (Neon 4). Risks: a broken sensor that emits noise looks "interesting"
forever unless curiosity is tied to learning progress; committees collapse to one
opinion over long runs. Needed for the `junk` and `lose_sensor` lives and for finding
food.

## H. Replay and sleep

Keep a diary of experience and rehearse old and new together (Opus 4; McClelland et
al. 1995). In sleep, dream of a damaged body and practise adapting (Opus 10, wild).
Risks: after a change the diary teaches the old world; dreams are worthless until the
model is good. Scheduled after D, because replay needs to know which context a memory
belongs to.

## I. Memory cores

Recurrent units whose gradients can be computed exactly online (Neon 3; Zucchet et
al. 2023), liquid time-constant units with synapses that store weights on three
timescales (Neon 6; Hasani et al. 2022, Benna & Fusi 2016), a ring attractor for
cyclic quantities like the fly's compass (Astra 6). They target the `state` score.
Root 3's recurrent network is another answer to the same need.

## J. A bus for ports

Every wire becomes a token with a learned identity; attention pools any number of
them into a fixed-size workspace; new ports start with a gate at zero (Opus 7, Neon
7; Tang & Ha 2021, Perceiver). Elegant, but it needs backprop training online and is
overkill for sensors with 2-6 numbers. Kept for the stage where images and audio
embeddings arrive.

## K. Separate "what will happen" from "do I like it"

Successor features (Astra 10; Barreto et al. 2017): learn which experiences follow an
action, and score them separately, so a rule change only changes the scores. "Value
of things that disappear" (Astra 9, wild): notice that eating is a pattern vanishing.
Both target `rule_swap` and the forager. Root 1 already separates physics from
preferences; this is the equivalent for root 2.

## L. Small-animal tricks (parked)

- Worm run-and-tumble on motor commands (Astra 5): keep going while things improve,
  change direction when they get worse. Cheap, but cannot balance anything.
- Spinal oscillator bank (Astra 7): rhythms to blend. Useful for legs; no body in the
  bench walks yet.
- A dying sensor teaches a movement that replaces it (Astra 8, wild): clever, narrow.

## M. A market of tiny policies (parked)

128 small "firms" bet on actions and are paid in valence; broke ones hibernate and
wake up when their body returns (Neon 10, wild). Credit assignment through a market
is roughly ten times slower than gradients; the hibernation idea is covered by D.

## What the models said about the test bench

Adopted before the first builds:
- junk devices (a noise sensor, a dead motor) must not hurt: the `junk` life;
- retention must be measured in the first seconds after a return, against the
  brain's own first seconds: `two_bodies`;
- memory of an earlier wiring of the same body: the flip-back in `motor_flip`
  (a brain cannot pass this by keeping one set of weights per port name);
- commands are checked for jerkiness (logged, not yet scored).

Noted for later rounds: a held-out world nobody tuned on, sensor and motor delays,
variable tick length, gradual drift instead of sudden events, a task where a cue has
to be remembered for many seconds, two tasks in the same body.

## N. A diary (Fable 9)

Store every moment verbatim: situation, action, what happened next, how it felt. To
act, look up the most similar moments, fit a tiny model to them and plan with it. Old
"eras" whose records stop predicting the present lose trust within a second and get
it back when their body returns. Nothing is overwritten, so nothing is forgotten.
Evidence: locally weighted learning for robot control (Atkeson, Moore & Schaal 1997),
a robot that learned juggling in 40-100 trials from memory (Schaal & Atkeson 1994),
episodic control (Blundell et al. 2016). Problems: nearest neighbours degrade in high
dimensions (an eye, embeddings), cost grows with age, no extrapolation. Fable calls
it "the bar the others must beat": if this plain brain matches them, the bench does
not test generalisation. It is the main rival of D for the memory score.

## O. Neurons that each predict the stream (Fable 4)

Gated linear networks (Veness et al. 2021): every neuron predicts the target itself
and is corrected on the spot, without backpropagation; the situation selects which of
its weight vectors is used, so new situations train different weights than old ones.
A drop-in replacement for the planner's body map with forgetting resistance built in.
Problems: no closed-loop control result known; random gating planes carve large
inputs poorly; a reversed motor is "the same situation with a different answer" and
is overwritten anyway.

## P. A drive to keep options open (Fable 7)

Empowerment (Klyubin, Polani & Nehaniv 2005): prefer states in which the next actions
make the most difference to what is sensed. A fallen pole offers none, a balanced one
the most; with a learned model this balanced a pole without any reward (Jung, Polani
& Stone 2011). About 80 lines on top of root 1. Problems: it measures control, not
goodness, and needs a decent body map first.

## Q. Evolve the learning rule (Fable 8)

Search for a local plasticity rule on thousands of random toy bodies (Najarro & Risi
2020: evolved Hebbian rules taught a random network to walk within 100 steps, despite
unseen leg damage). Parked: days of compute, an opaque result, and a strict reader
counts evolution as a training phase. A cheap variant, evolving only a handful of
constants of another idea, stays on the table.

## The Fable 5.2 list in short

Its top three are the same three families the other models converged on: a "two-map
brain" (A), a "brain bazaar" of specialists that bet on the next reading (D, with a
prediction market deciding who is in charge) and "humming motors" (E). Two things it
adds matter for what follows:

- It tested its motor-tag idea in a small simulation before writing it down. Result:
  with clean sensors a reversed motor was detected in 0.2 s; with a little sensor
  noise the fast detector failed completely, while plain regression survived but took
  5 s. And without any probing signal nothing was learned at all, because a brain's
  own commands carry no independent information about its motors.
- Its bench critique: none of the worlds has sensor noise or delay, crashes are free,
  nothing checks that learning late in life still works, and a brain could pass the
  two-body test by keeping one set of weights per port name. Noise, delays and a
  held-out world are scheduled for the second version of the bench.

Two ideas it left out on purpose, with reasons: valence as noise injected into the
spiking network (evidence stops at toy tasks), and plain STDP as the learner (the
measured negative result in this repository already answers it).
