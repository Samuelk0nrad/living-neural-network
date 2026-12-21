# Living Neural Network

Can one neural network learn how different bodies move, then keep learning
in a body it has never controlled? The [current experiments](research/round-5/README.md)
test that question in simulation and use recorded motor data to check
predictions outside the simulator. The [original lab](lab/README.md) and
the spiking network remain available.

## Watch the trained model live

Open [Live 3D](http://127.0.0.1:8770/live.html) on the running lab.
To start it from the repository root, run

```sh
uv run --locked -m lab.watch --live-3d
```

The arm starts with a trained model and a ghost receiving zero commands.
The simulator measures both as they move. Drag to orbit, pause with Space
and step with →. **Check other commands** reruns the alternatives on
separate copies. Use **Quick trials** to
[compare two models on the rover](http://127.0.0.1:8770/live.html?body=rovers&model=learned&reference=fixed&method=slow&seed=24000)
or [reverse the motors at ten seconds](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1).
Each tab gets its own experiment. Read the [viewer guide](research/round-5/live.md)
for how the scores, training options and 3D scenes work.

## Explore the experiments

Open [Living Lab](http://127.0.0.1:8770/dashboard.html) on an existing
lab server or start one from the repository root.

```sh
uv run --locked -m lab.watch --dashboard
```

Select a body on **Overview** to compare learned control with no motor
input. **How it works** lets you inspect the 25 motor commands considered
in a real simulated decision. **Learning & memory**, **Body control** and
**Pretraining** separate the three research questions. **Model tests**
groups the follow-up experiments by the question each one asks.
**Notebook** links each finding to the design, measurements, limitations and commands.
The original benchmark viewer and its recordings remain available.

The strongest result came from changing the order of experiences during
pretraining. A recurrent network that encountered changes during training
did better on return visits in all six new training runs on both routes.
It still lost skill while controlling other bodies. A separate model can
reuse its weights across different numbers of readings and motors. It
beat zero commands on two of five public bodies in its first comparison.
A [third network](research/round-5/README.md#what-happened-when-we-put-all-three-ideas-together)
combines these ideas. You can [inspect its learned memory](http://127.0.0.1:8770/dashboard.html#model?memory=learned)
after a motor command. On a previously unseen rover it beat fixed history
in 38 of 48 return trials. [Watch both trajectories](http://127.0.0.1:8770/dashboard.html#model?memory=rover&visit=2).
On flight and balance tasks the models still struggle.

The dashboard opens on a [sensor experiment](research/round-5/assignment.md).
After an eight-command opening, a learned rule often gives the most
weight to the two target readings on the tracker. We checked this by
deliberately moving the weights and measuring the loss of control.
The [research findings](research/round-5/findings.md) explain what
repeated, which ideas failed and why the new trials keep centered motion
as the default. [Two-step pretraining](research/round-5/center-path.md)
helped on a new telescoping arm but missed the flight safety criterion.

Replay the saved models, check the published measurements or export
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
