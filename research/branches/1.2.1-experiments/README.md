# Scripts of branch 1.2.1 (eyes)

All run from the repository root. Data files (recorded pictures) are large and are not
kept here; `collect.py` makes them again in a minute.

| script | what it does |
|---|---|
| `convert.py` | reads torchvision's SqueezeNet 1.1 `.pth` file by hand (NumPy and the standard library only) and writes `lab/brains/weights/squeezenet1_1.npz` |
| `check_network.py` | runs the whole network (from the `.pth` file) through the same NumPy convolutions as `eyes.py` on photographs and prints the five likeliest ImageNet classes; a check that the weights are laid out right (`uv run --with pillow`) |
| `collect.py` | records pictures of `scene` (every 5th tick, 8 bit) with the truth beside them: target and other things' offsets, the puck's position and velocity, valence. The puck is driven by a mixture of the expert and smooth random thrust |
| `probe.py` | the first look at the network: for every depth, how well a straight-line fit reads the target's offset from the moments of all maps, of a few maps chosen by valence, and of one map made by combining channels in two ways (valence fitted on a 5 x 5 grid of the maps, or on the middle cell only) |
| `probe_eye.py` | the eye of `eyes.py` itself on a record: it learns from the first half (pictures and valence), and its numbers are read against the truth on the rest; against the formula front end of `senses`, random weights and pooled pixels |
| `trace.py` | one camera life with a brain; per minute the valence, the time at a wall, and how well the eye's brightest spot follows the target and the twin |

The measure in both probes: a straight-line ridge fit from a front end's numbers to the
true offset is fitted on the third quarter of a record and tested on the fourth. The
picture is centred on the puck, so the table's edges in it tell where the puck is, and
that alone explains much of any offset (R^2 0.4 to 0.9). Every front end is therefore
given a basis of the true puck position for free, and what is reported is the share of
the rest that its numbers explain: (R^2(numbers + position) - R^2(position)) /
(1 - R^2(position)).
