# Living Neural Network

Can one neural network learn how different bodies move, then keep learning
in a body it has never controlled? The [current experiments](research/round-4/README.md)
test that question in simulation. The [original lab](lab/README.md) and
the spiking network remain available.

## Pretrain a shared world model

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
uv run -m lab.watch stack --results
```

In the first view the brain commands four individual rotors. The simulator
provides no self-balancing controller. It returns the vehicle to the room
after a crash so learning can continue. Watch the target counter as well as
time airborne. A long flight can be a hover.

Try a different body in the live view to keep the same brain. **Fresh brain**
starts a new life. The results view opens saved measurements immediately,
including the learning curves and individual trials. The [research tree](research/TREE.md)
records the evidence for each approach, failures and unused ideas.

For a flight you can inspect immediately, open **Results → Recorded flights**.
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
