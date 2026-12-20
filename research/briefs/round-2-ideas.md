You are one of four independent AI models advising a research project. In round 1 the four of you proposed ideas; three of them were built and measured. Now we need to know how to make each of the three better, or whether to stop it. Another agent (the orchestrator) will merge the four answers, decide what to build, have it built and measure it. Your output is ideas and judgement, not code.

## The goal (from the project owner, unchanged)

A neural-network "brain" for a robot that (1) is live: runs forever, with loops and inner state, never reset; (2) always learns: no training phase, no forgetting; (3) takes whatever sensors are plugged in (video, sound, anything), also mid-life; (4) takes whatever motors are plugged in and learns to drive them; (5) is general: one brain, one set of numbers, any body. Simulation only for now. Speed is not a goal: the owner expects much better hardware within 1-2 years. The owner is a hobbyist without ML background who started the project with a spiking network of their own (`network.py`).

## What exists now (work in the current directory; read these)

- The bench: `lab/README.md` (worlds, lives, scores, rules), `lab/api.py` (the brain interface), `lab/life.py`, `lab/suite.py`, `lab/worlds/*.py` (except `exam.py`, see below).
- Three root brains, each with lab notes written by its builder (what was built, measurements, dead ends, weak spots, the builder's own next ideas):
  1. `planner` — `lab/brains/planner.py` — `research/branches/1-planner.md`: learns a forward model and a valence model online (recursive least squares on fixed features), plans with them every tick (MPPI).
  2. `reinforcer` — `lab/brains/reinforcer.py` — `research/branches/2-reinforcer.md`: model-free actor-critic with eligibility traces on sparse random features.
  3. `spiker` — `lab/brains/spiker.py` — `research/branches/3-spiker.md`: the owner's spiking network, unchanged and with its plasticity on, as a "liquid"; a critic and a three-factor actor read its filtered spikes.
- Results. 0 = no better than doing nothing, 1 = as good as a hand-written expert that sees the true state. 3 seeds, 20 simulated minutes per life, learning never switched off:

  | brain | competence | speed | adaptation | plug | memory | state | overall |
  |---|---|---|---|---|---|---|---|
  | planner | 0.43 | 0.44 | 0.27 | 0.51 | 0.20 | 0.00 | 0.31 |
  | reinforcer | 0.22 | 0.12 | 0.02 | 0.45 | 0.45 | 0.11 | 0.23 |
  | spiker | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

  Per-life numbers and learning curves: `research/results/planner.json`, `reinforcer.json`, `spiker.json`, and the ablations `spiker-nocore.json`, `spiker-plastic.json`. The bench has been extended since these numbers were taken (see below). `reinforcer.json` is already a run on the extended bench (22 lives, eight scores; overall 0.18, exam 0.16). `planner.json` is being re-measured right now and will be replaced about 45 minutes after your start. `spiker.json` still holds the 14 old lives.
- Round 1: `research/round-1/evaluation.md` (all ideas grouped into families A-Q, with verdicts) and the four raw lists `research/round-1/ideas-*.md`.

## What was added to the bench since

These exist now and are described in `lab/README.md`:
- `see`: the tracker without its 2-number camera, with a `retina` instead: an image port, 9 x 9 pixels x 2 channels, the target as a soft blob in channel 0 and an irrelevant decoy in channel 1.
- `hear`: the tracker with `ears` instead: an audio port, 4 directional microphones x 16 raw samples per tick; the target hums at one pitch, a decoy at another; the raw samples average to zero, the information is in the loudness per pitch.
- `quad`: a 3D quadcopter in a room with pillars and walls. Four raw rotor commands, no stabilisation of any kind, a zero command does not hover. Senses in the body frame: gyro (3), up direction (3), velocity (3), vector to the target (3), 24 distance rays as a 3 x 8 image, 2 up/down rays. Touching anything: valence -1 for a second, then the drone is released again at rest, 1.5 m up. This is the owner's showcase: they want to watch a brain learn to fly it.
- An exam on bodies that no brain builder ever sees (a boat, a ball on a beam, a process with dead time, a noisy and delayed tracker), to measure how general a brain really is. It has to stay unseen by everyone who shapes the brains, you included: do not read `lab/worlds/exam.py`, and do not run the `exam_*` lives or the tracker's `rough` option.

The owner's own idea, to keep in mind: for heavy senses such as real video, put a frozen pretrained encoder in front, so that nobody has to train a video model. The pictures in the simulation are tiny, but the design should have the place where such an encoder plugs in.

## What happened in the meantime

Three other models have already answered this same brief (`research/round-2/ideas-opus-5.5.md`, `ideas-neon.md`, `ideas-astra-6.3.md`), the orchestrator has merged their answers (`research/round-2/evaluation.md`), and six child branches are being built from that right now. Their unfinished files are `lab/brains/steady.py`, `senses.py`, `reflex.py`, `belief.py`, `reinforcer2.py` and `spiker2.py`; `lab/layers.py` is the plumbing they share. Do not read or run those six brain files: they change from minute to minute and prove nothing yet.

Your answer is wanted as an independent fourth view, so the order matters. Write Parts 1 to 5 without opening the other three reports, the evaluation or `research/round-2/experiments/`. Then read `research/round-2/evaluation.md` (and the reports, where you need them) and write Part 6.

## What to deliver

One Markdown file, `research/round-2/ideas-fable-5.2.md` (the folder exists), with these parts.

**Part 1: diagnosis.** For each of the three brains: the two or three root causes that cost the most score, in your judgement. Check the builder's explanations against the code and the curves, and say where you disagree. Several weak spots were never traced by the builders (for example why the planner's arm gets worse with age, or why it stops improving after a second thruster is plugged in): a checked explanation is worth more than a new idea. You may run short experiments (rules below).

**Part 2: improvements.** For the planner at least 5, for the reinforcer and the spiker at least 3 each. Each at most 200 words, with these headings:
- **Name and pitch**: one or two sentences a non-expert understands.
- **Fixes**: which lives or scores, with your estimate of the gain as a number.
- **Mechanism**: concrete: the state, what is computed each tick, the learning rule as equations, and where it hooks into the existing code.
- **Evidence**: real papers (authors, year) and what they showed, or "untested". Never invent a citation; write "unverified" where you are unsure.
- **Risk**: the most likely way it fails.
- **Collides with**: which other improvements (yours or the builders' own "next ideas") cannot live in the same brain, and why. If none: "combines freely".

Required mix: at least 4 improvements from your focus area: **unconventional and cross-disciplinary approaches from outside mainstream deep learning and textbook neuroscience: physics and dynamical systems (oscillations, synchrony, criticality, reservoirs that are engineered rather than hoped for), compression and universal prediction, hyperdimensional computing and sparse distributed memory, self-organisation, development and evolution, glia and slow chemical signalling, markets and economies inside a brain, and combinations nobody has tried.** At least 2 marked `[WILD]`: things that, to your knowledge, nobody has tried in this form and that sound wrong at first but have a mechanism that could work (given your focus area, more than 2 is welcome).

**Part 3: verdict per brain.** Continue, merge into another brain (say exactly what carries over), or close (say what was learned). Be blunt. A closed branch with a clear lesson is a good result. For the spiker, also answer honestly: is there any role in which a living spiking network earns its place in this brain, and what is the cheapest experiment that would show it?

**Part 4: senses and flight.**
- How should one brain take an image port, an audio port and (later) the output of a pretrained encoder, without knowing in advance what any of them mean, and without its cost exploding with the number of pixels? Give the mechanism, not a wish.
- What does a brain need in order to learn to fly the raw quadcopter from nothing within 20 to 60 simulated minutes, when every early attempt ends in a crash after about a second? Be specific about what it learns first and from which signal.

**Part 5: your build plan for the next level.** At most 5 child branches in total. For each: its parent brain, which improvements go in together (they must not collide), what it should score if it works, and the result that would make you close it.

**Part 6: against the other three.** Written after reading `research/round-2/evaluation.md`. Where does your diagnosis differ from theirs, and who is right (settle it with a measurement if you can)? Which of the six branches now being built do you expect to fail, and why? Which of your improvements should be added at the next level on top of them? The plan for that level is to stack the layers on the repaired planner core and then add a library of several body models, curiosity, and a longer look ahead. Do not go back and change Parts 1 to 5 after reading; disagreements belong in this part.

## Rules

- Be specific and honest. A stated limitation is worth more than optimistic vagueness.
- Short experiments are welcome when they settle a question: write your own script that calls `lab.life.live(...)` or `lab.bench.run(...)` (which saves nothing), run it with `PYTHONPATH=. uv run python <script>` from the repository root. Limits: at most 2 processes at a time (six builders share the machine) and about 20 minutes of compute in total; scripts and outputs stay in a temp directory outside the repository; write nothing into `research/results/`.
- Create or modify no file except `research/round-2/ideas-fable-5.2.md`. No git commands that change anything. No subagents.
- When done, reply with only: the path of the file, your verdict for each of the three brains in one line each, the names of your five most important improvements, and the main point of Part 6 in two or three lines.