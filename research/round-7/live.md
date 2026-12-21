# Try the Round 7 models in Live 3D

[Start with the million-weight pair on the delayed arm](http://127.0.0.1:8770/live.html?body=polar&model=r7-wide&reference=r7-wide-base&seed=44004&delay=40&stop=1) ·
[See Large 341 against Adaptive 341](http://127.0.0.1:8770/live.html?body=polar&model=gpu&reference=adaptive&seed=95000&delay=40&stop=1) ·
[Read the Round 7 handoff](handoff.md)

The two controllers receive the same starting conditions. Each chooses
its own commands and experiences the consequences in a separate simulation.
Use **Quick trials** for a preset or choose any of the 16 demos under
**Model**. Pick a body, a comparison and a delay. Use Space to pause,
the right arrow to step and **Check other commands** to explore the
predicted and measured consequences at one decision.

**What is live?** These are new simulations with saved weights. The
models use recent observations and rewards as they run. They never
change their saved weights. Each decision advances simulated time by
80 ms, even if computing both controllers or drawing the scene takes
longer. Each link stops at 20 simulated seconds. Change the start or
motor delay to check whether the behavior repeats.

**Playback speed.** In one local check of both million-weight models
on the quadcopter (start 44004, 40 ms delay), the median step took
77.5 ms. Of 250 steps, 51 took longer than 80 ms. This includes both
controllers, both simulations and the local connection. Drawing the
scene takes additional time. The [single-controller timing test](model-latency.md)
measures a different workload. If the scene runs slowly, try a smaller
comparison model or step through the decisions while paused.

**Which weights?** The demos below all use training seed 341, including
unsuccessful methods. This keeps the seed consistent across methods.
The links use simulator start 44004. It is the first development start
for this seed. One live visit can look quite different from the average
over six development fits or twelve independent fits. None of those
independent test files was selected for the viewer. Fixed 460 remains
the default. The separate [Large 341 comparison](gpu-file-results.md)
reports results for that exact file on 96 new starts.

## Training changes

| Open a live trial | Compare with | What to look for |
| --- | --- | --- |
| [Width-scaled steps](http://127.0.0.1:8770/live.html?body=polar&model=r7-wide&reference=r7-wide-base&seed=44004&delay=40&stop=1) | Wide baseline | Compare smaller training updates with the original updates on two 1,075,130-weight networks. [Results](width.md) |
| [Extra practice](http://127.0.0.1:8770/live.html?body=rover&model=r7-practice&reference=r7-large-attention&seed=44004&stop=1) | Large attention | Both saw the same worlds. One repeated the examples 64 times in batches of 2,048, the other eight times in batches of 256. [Results](volume.md) |
| [Motor direction](http://127.0.0.1:8770/live.html?body=tracker&model=r7-direction&reference=r7-attention&seed=44004&delay=40&stop=1) | Small attention | During training, motor direction could change within a visit. Both controllers face the same fixed body now. [Results](physics.md) |
| [Signed memory](http://127.0.0.1:8770/live.html?body=cartpole&model=r7-signed&reference=adaptive&seed=44004&stop=1) | Adaptive 341 | Past movements can reinforce or cancel. Watch how often the pole falls, then try the delayed telescoping arm. [Results](scale.md) |

## Model size

| Open a live trial | Compare with | What to look for |
| --- | --- | --- |
| [Small](http://127.0.0.1:8770/live.html?body=rover&model=r7-small&reference=adaptive&seed=44004&stop=1) | Adaptive 341 | Keep the original architecture. Change from CPU to GPU training, with more examples and a larger batch. [Results](scale.md) |
| [Medium](http://127.0.0.1:8770/live.html?body=arm&model=r7-medium&reference=r7-small&seed=44004&stop=1) | Small | Increase the original predictor from 4,058 to 49,818 weights at the same update count. [Results](scale.md) |
| [Small attention](http://127.0.0.1:8770/live.html?body=tracker&model=r7-attention&reference=r7-small&seed=44004&delay=40&stop=1) | Small | Let the model choose which past movements matter for the next command. [Results](scale.md) |
| [Large attention](http://127.0.0.1:8770/live.html?body=quad&model=r7-large-attention&reference=r7-attention&seed=44004&stop=1) | Small attention | Compare 276,602 weights with 4,073. Watch crashes alongside reward. [Results](scale.md) |
| [Wide baseline](http://127.0.0.1:8770/live.html?body=rover&model=r7-wide-base&reference=r7-signed&seed=44004&delay=40&stop=1) | Signed memory | Increase the signed model to over one million weights and leave the optimizer unchanged. [Results](scale.md) |

## Sensors and goals

| Open a live trial | Compare with | What to look for |
| --- | --- | --- |
| [More sensors](http://127.0.0.1:8770/live.html?body=quad&model=r7-sensors&reference=r7-signed&seed=44004&stop=1) | Signed memory | Change both the number of correlated readings during training and how the model combines them. The viewer sends the same readings to both. [Results](density.md) |
| [Alternate goals](http://127.0.0.1:8770/live.html?body=tracker&model=r7-goals&reference=r7-signed&seed=44004&stop=1) | Signed memory | A second training goal rewards another pair of readings. The live task stays the same for both. [Results](twins.md) |
| [Mirrored goals](http://127.0.0.1:8770/live.html?body=rover&model=r7-mirror&reference=r7-signed&seed=44004&stop=1) | Signed memory | The second training goal mirrors a hidden target. The loss emphasizes differences between the goals. [Results](twins.md) |

## Memory

| Open a live trial | Compare with | What to look for |
| --- | --- | --- |
| [8-step memory](http://127.0.0.1:8770/live.html?body=rover&model=r7-history8&reference=r7-history32&seed=44004&stop=1) | 32-step memory | Compare movement histories after training on long visits. Both forecast 160 ms ahead. [Results](horizon-results.md) |
| [32-step memory](http://127.0.0.1:8770/live.html?body=arm&model=r7-history32&reference=r7-history8&seed=44004&stop=1) | 8-step memory | Use the last 2.56 seconds of motion instead of 0.64 seconds. [Results](horizon-results.md) |
| [128-step memory](http://127.0.0.1:8770/live.html?body=polar&model=r7-history128&reference=r7-history8&seed=44004&delay=40&stop=1) | 8-step memory | Use up to 10.24 seconds of movement. The reward window stays at eight observations. [Results](horizon-results.md) |
| [Reward transformer](http://127.0.0.1:8770/live.html?body=rover&model=r7-transformer&reference=selected&seed=44004&stop=1) | Selected fit 341 | A learned attention rule weights past rewards. The motion weights are identical to the comparison model. [Results](memory.md) |

## Running locally

From the repository root, start the viewer with
`uv run --locked -m lab.watch --dashboard`. The links use port 8770.
All 16 files are included. They run on the CPU without the training
cache. [Verify the exact files](reproduce.md) or inspect the
[model registry](../../lab/continual/attention/live_files.py).
