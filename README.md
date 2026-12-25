# Living Neural Network

Can one neural network learn how different bodies move, then make good
decisions with wiring it has never seen? The network gets anonymous
readings, motor commands and reward. It learns from generated physics
and uses recent outcomes to adapt during a trial.

**[Round 12](research/round-12/README.md) puts one recurrent network in control.**
The same weights read the sensors, maintain memory, predict consequences
and send continuous motor commands. A new measurement can change the
command while the body is still moving. With physics pretraining and live
practice the full-rate model beat Rank in all twelve paired training runs.
It lost all twelve when a hidden goal reversed. We gave the same architecture
more experience, with hidden goal changes in 60% of the final practice lives.
[Long Changing](research/round-12/frequency.md) beat Rank on both ordinary
control and goal reversals in all twelve runs. Compared with 20% changes,
ordinary steering and [transfer to a second simulator](research/round-12/frequency-transfer.md)
were weaker. Fit 460 remains the installed default.

[Watch the physics-first controller](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-joint&reference=r10-rank&seed=420000&stop=1)
· [Watch a hidden goal change](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-long-changing&reference=previous&seed=1120000&stop=1)
· [All live comparisons](research/round-12/live.md)
· [See the architecture](research/round-12/architecture.md)
· [Review the research](research/round-12/research.md)

**[Round 11](research/round-11/README.md) asks whether the model can generate its own commands.**
All three methods offered better options on identical states. Over
20 seconds of driving, both learned generators lost to the Rank sampler
in all twelve training blocks. Refinement came close, with more crashes
and falls. Fit 460 stays the live default.

[Explore the results](http://127.0.0.1:8770/dashboard.html#research?group=proposals)
· [Watch the delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r11-refine-slope&reference=r10-rank&seed=210000&delay=40&stop=1)
· [Try eight Live 3D comparisons](research/round-11/live.md)
· [Reproduce the evidence](research/round-11/reproduce.md)

**[Round 10](research/round-10/README.md) asks when to trust recent feedback.**
One shared ranker learned how strongly to correct the score of each
command. It improved reward after a hidden goal reversal in all 24
paired fits across two studies. Its ordinary driving gains were less
consistent, so Fit 460 stays the live default.

[Explore the results](http://127.0.0.1:8770/dashboard.html#research?group=trust)
· [Watch Noisy vs Rank](http://127.0.0.1:8770/live.html?body=rover&model=r10-noisy&reference=r10-rank&seed=180000&delay=40&stop=1)
· [Try ten Live 3D comparisons](research/round-10/live.md)
· [Reproduce the evidence](research/round-10/reproduce.md)

**[Round 9](research/round-9/README.md) tests how a model should
learn from recent rewards and from relationships between sensors.**
Matching the entire live calculation in training increased missed
reward by 56.5% on identical choices. Blocking two learning signals
recovered 88% of that loss in a fresh comparison. The original
training objective still gave better choices.

Letting sensors interact **only in the temporary reward correction**
cut missed reward by 6.5% in an independent repeat. The reaching arm
accounted for 88% of the gain. All four transfer bodies lost ground
on the same decision test. Fit 460 remains the live default.

[Compare reward learning](http://127.0.0.1:8770/dashboard.html#research?group=adaptationConfirm)
· [Inspect one decision](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=rover-64)
· [Try the nineteen trained models](research/round-9/live.md)
· [Reproduce the studies](research/round-9/reproduce.md)

**[Round 8](research/round-8/README.md) asks what happens if the
model learns from 21 possible commands at the same moment.** We
trained the same predictors to compare actions and measured both
their immediate choices and the outcome of driving for 20 seconds.
None of the 36 candidates passed all four development comparisons.
The [new training commands](research/round-8/reproduce.md#train-just-one-network-in-two-stages)
also let you save a model that has seen only movement and teach it
about goals in a separate run. On 10,752 shared decisions, adding
goal training reduced the reward missed by 41%. In full simulated
visits, physics pretraining helped with delayed motors when goal
training was limited, mostly on the telescoping arm. At equal total
updates, learning both from the start earned more average reward.
The live default remains Fit 460.

[See the training phases](http://127.0.0.1:8770/dashboard.html#model?memory=phases)
· [Inspect all 21 actions](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&timing=late)
· [Compare pretraining with joint learning](http://127.0.0.1:8770/dashboard.html#research?group=stagesConfirm)
· [Try six training recipes and three stage checkpoints](research/round-8/live.md)

The [GPU study](research/round-7/README.md) scales the same learner to
more than a million weights. The 277,818-weight **Large 341** gained
0.0614 over Adaptive 341 with a 40 ms motor delay on
[96 fresh starts](research/round-7/gpu-file-results.md). With ordinary
motors the difference was uncertain. Large 341 crashed the quadcopter
25 more times than fit 460. The default stays 460.

[Explore model size and training cost](http://127.0.0.1:8770/dashboard.html#research?group=gpu) ·
[Compare all three files by body](http://127.0.0.1:8770/dashboard.html#overview?set=gpu&body=polar&delay=40)

The [Round 7 handoff](research/round-7/handoff.md)
covers the architecture, the tests that replicated and the main limitations.
[Try the 16 earlier models](research/round-7/live.md) in Live 3D. They use
the same development seed for each method. The menu includes a reward
transformer and models with over a million weights.

## Watch the trained model live

Open [Live 3D](http://127.0.0.1:8770/live.html) on the running lab.
To start it from the repository root, run

```sh
uv run --locked -m lab.watch --live-3d
```

The arm starts alongside a copy receiving zero commands. Drag to
orbit, pause with Space and step with →. **Check other commands**
tries alternatives from the same state on separate simulator copies.
Each tab runs its own experiment. Try these [viewer](research/round-5/live.md) examples.

- [Try the learned correction on the reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=r9-980-fit-cross&reference=r9-980-original&seed=156000&stop=1)
- [Try the same two networks on connected tanks](http://127.0.0.1:8770/live.html?body=tanks&model=r9-980-original&reference=r9-980-fit-cross&seed=156000&stop=1)
- [Compare learned and equal sensor weights](http://127.0.0.1:8770/live.html?body=arm&model=r9-960-fit-select&reference=r9-960-fit-uniform&seed=152000&stop=1)
- [Compare the live reward calculation with the original training objective](http://127.0.0.1:8770/live.html?body=rover&model=r9-matched&reference=r9-original&seed=140000&stop=1)
- [Compare cross-sensor learning with its equal-size control](http://127.0.0.1:8770/live.html?body=rover&model=r9-cross&reference=r9-local&seed=140000&stop=1)
- [Watch the same network before and after goal training](http://127.0.0.1:8770/live.html?body=rover&model=r8-physics&reference=r8-world&seed=110000&stop=1)
- [Compare all pairs against comparisons with zero drive](http://127.0.0.1:8770/live.html?body=rover&model=r8-pairs&reference=r8-zero&seed=44004&stop=1)
- [Try the delayed arm with learned movement differences](http://127.0.0.1:8770/live.html?body=polar&model=r8-effects&reference=r8-zero&seed=44004&delay=40&stop=1)
- [Compare smaller updates on the million-weight models](http://127.0.0.1:8770/live.html?body=polar&model=r7-wide&reference=r7-wide-base&seed=44004&delay=40&stop=1)
- [Try the reward transformer on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r7-transformer&reference=selected&seed=44004&stop=1)
- [Compare Large 341 with Adaptive 341 on the delayed telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=gpu&reference=adaptive&seed=95000&delay=40&stop=1)
- [Try Adaptive 341 on the rover](http://127.0.0.1:8770/live.html?body=rover&model=adaptive&reference=candidate&seed=66000&stop=1)
- [Compare fit 341 and the default on the rover](http://127.0.0.1:8770/live.html?body=rover&model=selected&reference=candidate&seed=62000&stop=1)
- [Follow a target swap in two connected tanks](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=original460&seed=56000&stop=1)
- [Try the reaction-wheel pendulum](http://127.0.0.1:8770/live.html?body=wheel&model=effect&reference=original480&seed=60000&stop=1)
- [Compare the two releases on the rover](http://127.0.0.1:8770/live.html?body=rover&model=candidate&reference=immediate&seed=58000&stop=1)
- [Delay the tracker's motors by 40 ms](http://127.0.0.1:8770/live.html?body=tracker&model=candidate&reference=immediate&seed=58000&delay=40&stop=1)
- [Watch the quadcopter struggle against zero commands](http://127.0.0.1:8770/live.html?body=quad&model=candidate&reference=neutral&seed=56000&stop=1)

## Explore the experiments

Open [Living Lab](http://127.0.0.1:8770/dashboard.html) on an existing
lab server or start one from the repository root.

```sh
uv run --locked -m lab.watch --dashboard
```

**Overview** compares the current model with a retrained 100 ms
planner. Select a body, add motor delay or compare with zero commands.
[How it works](http://127.0.0.1:8770/dashboard.html#model) lets you
inspect all 19 commands from one rover decision. The model forecasts
80 ms, feeds its predicted movement back into the same network and
forecasts 160 ms. Training adjusts the weights from both errors. In
use it sends just the first command and replans after seeing the result.

The [training comparison behind the current release](research/round-6/control.md) found a
gain in 11 of 12 independent fits with ordinary motors and all 12 with
a 40 ms delay. The [exact two released files](research/round-6/checkpoints.md)
were close on average with ordinary motors. The new one did better
under delay and worse on the rover. The quadcopter still lost every
ordinary trial in the training comparison to zero commands. A later
[movement objective](research/round-6/motion.md) improved delayed
control but increased ordinary crashes and falls. Neither version
[balanced the pendulum](research/round-6/wheel-balance.md) reliably.

The [individual model test](http://127.0.0.1:8770/dashboard.html#overview?set=files)
compares three exact weight files on 96 new starts per body.
[Fit 341](research/round-6/file-results.md) gained 0.0694 in mean
reward over fit 460 and 0.0588 with delayed motors. It also got less
benefit from the correct reward on the ring task.

[Adaptive 341](http://127.0.0.1:8770/dashboard.html#overview?set=adaptive)
uses the same weights and estimates how much older feedback to trust.
It earned the highest mean reward in the [Round 6 three-way comparison](research/round-6/adaptive-results.md).
It recovered the ring skill and improved after goal reversals. It had
two more planar crashes and seven more quad crashes than 460, so 460
remains the default. [Twelve retrained models](research/round-6/history-results.md)
all improved on ring feedback and after a goal reversal with adaptive
history. Only eight improved with delayed motors. Together they had
21 more quad crashes in ordinary conditions.

We also [tested 1.20 seconds of consequences](research/round-6/averaged.md)
on simulator copies. This revealed room to improve on the cart and
quadcopter. In [48 training runs](research/round-6/branch-choice.md),
teaching which first move won over 1.20 seconds helped under delay
and hurt ordinary control. We kept both short predictions.

The [GPU reproduction guide](research/round-7/reproduce.md) covers
the larger models, data generation and CPU timing. [Round 6](research/round-6/reproduce.md)
documents the default controller, raw trials and tests. **Notebook** includes
the previous [continual learning studies](research/round-5/README.md)
and [return visits on the rover](http://127.0.0.1:8770/dashboard.html#model?memory=rover&visit=2).
The [original lab](lab/README.md) and spiking network remain available.

Replay the saved Round 5 models, check the published measurements or export
the dashboard and notebook as a single offline HTML file.

```sh
uv run --locked -m lab.continual.demo
uv run --locked -m lab.continual.demo --recurrent
uv run --locked -m lab.continual.demo --joint
uv run --locked -m lab.continual.demo --centered
uv run --locked -m lab.continual.report --check
uv run --locked -m lab.continual.offline
```

See the [initial tables](research/round-5/results.md),
[follow-up results](research/round-5/comparisons.md) and
[reproduction guide](research/round-5/reproduce.md) for retraining.

## Run the earlier pretraining pilot

The model learns from generated physical systems. It then tries a jointed
arm and a two-rotor drone. The experiment measures control, prediction and
forgetting from scratch, with frozen pretrained weights and with continued
learning. Run a small version from the project root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked -m lab.transfer --episodes 128 --seeds 1 --trials 2 --output lab/.cache/transfer/small.json
uv run --locked -m lab.transfer.report lab/.cache/transfer/small.json
```

In the [full pilot](research/round-4/results.md), pretraining helped on
the ordinary arm. The drone crashed more often than with neutral commands.
The [timing experiment](research/round-4/timing.md) shows how training
on several motor delays helped on an unseen delay and hurt on the ordinary
arm. Read the [decisions and reproduction guide](research/round-4/README.md)
for the limits of these findings. The
[pre-general-pretraining tag](https://github.com/Samuelk0nrad/living-neural-network/tree/pre-general-pretraining)
preserves the earlier work.

## Watch a brain learn a body

Run these commands separately from the project root.

```sh
uv run -m lab.watch stack --world "quad:course='mixed'" --seed 0
uv run -m lab.watch stack --world scene --seed 0
uv run -m lab.watch stack --bench-results
```

In the first view the brain commands four individual rotors. The simulator
provides no self-balancing controller. It returns the vehicle to the room
after a crash so learning can continue. Watch the target counter as well as
time airborne. A long flight can be a hover.

Try a different body in the live view to keep the same brain. **Fresh brain**
starts a new life. **Benchmark archive** opens the earlier measurements,
including the learning curves and individual trials. The [research tree](research/TREE.md)
records the evidence for each approach, failures and unused ideas.

For a flight you can inspect immediately, open **Recorded flights** in Living Lab.
Choose a course and a seed. Use **Jump to event** to see a target approach
or a crash, or **Longest flight** to study sustained control. A recording
plays the trajectory from that measurement. It leaves the live brain alone.
For a hard case, choose `reflex2-tumble-fresh`, **Obstacle course**, seed 5.
Select **27 quick crashes** to watch the recovery problem. **Second half**
starts at minute ten, after the initial motor experiments.

To keep a live brain between visits, start with
`uv run -m lab.watch stack --keep bird --world "quad:course='mixed'"`.
Reopen it with `uv run -m lab.watch --keep bird`. The [save guide](lab/README.md)
explains how to check the last saved tick and start a temporary life.

`stack` joins the picture and sound front end, a learned balance loop, a
sensor estimator and the online planner. It is an experiment in simulation.
The image encoder uses [pretrained weights](lab/brains/weights/squeezenet1_1.txt).
Its online learner still needs to discover which object matters in each life.

## Watch the spiking network

```sh
uv run -m dashboard
```

Opens a 3D view at <http://127.0.0.1:8765> of the neurons, their connections and
the spikes travelling between them, with live charts and sliders for the
network settings. `--port`, `--host` and `--no-browser` change how it starts.

## Static plot

```sh
uv run main.py
```

Runs 500 ms and plots the spike raster, the population rate and three membrane
potentials with matplotlib.
