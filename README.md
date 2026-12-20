# Living Neural Network

Two connected experiments explore what a continuously learning brain can do.
The [lab](lab/README.md) gives different controllers unfamiliar sensors and
motors. The original spiking network lets you watch neurons and synapses.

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
