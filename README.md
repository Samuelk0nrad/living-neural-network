# Living Neural Network

A network of leaky integrate-and-fire neurons placed in a cube and wired by
distance (`network.py`).

## Live dashboard

```sh
uv run -m dashboard
```

Opens <http://127.0.0.1:8765>: a 3D view of the neurons, their connections and
the spikes travelling between them, with live charts and sliders for the
network settings. `--port`, `--host` and `--no-browser` change how it starts.

## Static plot

```sh
uv run main.py
```

Runs 500 ms and plots the spike raster, the population rate and three membrane
potentials with matplotlib.
