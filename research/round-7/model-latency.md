# Can the trained controllers choose an action within 80 ms?

**0 of 216,000 warm decisions exceeded 80 ms.**
The highest per-layout p99 was 69.379 ms
for Largest signed · adaptive (scale) on Quad. The slowest decision took 73.531 ms
for Largest signed · adaptive (scale) on Quad. Among 216 first decisions, 0 exceeded 80 ms.
The slowest first decision took 49.204 ms for Largest attention · adaptive (scale) on Quad.

The controller time includes creating the menu, fitting the reward
correction, predicting and scoring two steps for every candidate,
choosing a command, reading the outcome and updating memory.
The simulator runs separately. Including it,
0 warm loops exceeded 80 ms. The longest took
74.540 ms for Largest signed · adaptive (scale) on Quad.

## How did model size affect decision time?

These four groups used the same 32,768 generated visits, eight passes
and batches of 256. Each cell gives the **highest p99 in milliseconds**
among the three motion models and two feedback rules at that size.
The separate replay and fresh-data controls appear below. This table
describes the cost of choosing actions. The control trials measure
whether those actions helped.

| Size | Weights | Rover | Arm | Quad | Generated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 4,058–4,073 | 1.082 | 2.174 | 4.566 | 3.998 |
| Medium | 49,818–49,913 | 1.862 | 2.474 | 11.484 | 8.436 |
| Large | 276,602–277,818 | 3.607 | 7.445 | 30.536 | 23.515 |
| Largest | 1,075,130–1,079,610 | 9.881 | 14.836 | 69.379 | 51.720 |

## Decision times for every trained controller

Each cell shows **p50 / p95 / p99 in milliseconds** over 1,000 warm
decisions. Maximum and misses span the four layouts for one controller.
Column headings give sensor and motor counts. A generated 30-sensor,
eight-motor layout tests computation on a synthetic sliding body.

### [Joint motion predictors](motion.md)

| Model | Weights | Rover 2/2 | Arm 8/2 | Quad 38/4 | Generated 30/8 | Max ms | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4,058 | 0.386 / 0.425 / 0.500 | 0.648 / 0.699 / 0.753 | 2.073 / 2.302 / 2.949 | 1.714 / 1.888 / 1.993 | 3.454 | 0 |
| Attention | 4,073 | 0.516 / 0.553 / 0.616 | 0.779 / 1.145 / 1.269 | 2.523 / 2.728 / 3.055 | 2.172 / 2.355 / 2.505 | 3.799 | 0 |
| Signed | 4,073 | 0.493 / 0.548 / 0.599 | 0.733 / 0.813 / 0.873 | 2.229 / 2.489 / 2.731 | 1.830 / 1.997 / 2.070 | 3.629 | 0 |
| Wide | 12,410 | 0.394 / 0.439 / 0.534 | 0.734 / 0.800 / 1.013 | 2.719 / 3.702 / 4.405 | 2.359 / 2.569 / 2.719 | 5.088 | 0 |
| Wide attention | 12,506 | 0.617 / 0.653 / 0.907 | 1.020 / 1.075 / 1.145 | 3.477 / 3.718 / 3.941 | 3.293 / 3.638 / 4.668 | 5.354 | 0 |
| Wide signed | 12,506 | 0.653 / 0.947 / 1.041 | 1.054 / 1.188 / 1.599 | 3.694 / 5.122 / 5.724 | 3.097 / 3.457 / 4.186 | 6.485 | 0 |
| Long original | 4,058 | 0.350 / 0.393 / 0.477 | 0.588 / 0.634 / 0.701 | 1.858 / 1.987 / 2.188 | 1.601 / 1.728 / 1.820 | 2.980 | 0 |
| Long attention 8 | 4,073 | 0.507 / 0.534 / 0.568 | 0.740 / 0.796 / 1.185 | 2.120 / 2.266 / 2.843 | 2.066 / 2.310 / 2.433 | 3.673 | 0 |
| Long attention 32 | 4,073 | 0.551 / 0.596 / 0.651 | 0.810 / 0.879 / 0.968 | 2.290 / 2.493 / 2.702 | 1.986 / 2.174 / 2.338 | 3.650 | 0 |
| Long signed 8 | 4,073 | 0.498 / 0.560 / 0.613 | 0.743 / 0.812 / 0.862 | 2.150 / 2.348 / 2.468 | 1.815 / 1.985 / 2.110 | 3.394 | 0 |
| Long signed 32 | 4,073 | 0.550 / 0.598 / 0.667 | 0.806 / 0.870 / 0.938 | 2.350 / 2.532 / 2.637 | 2.124 / 2.488 / 2.954 | 3.878 | 0 |

### [Motion history on 256-command visits](horizon-results.md)

| Model | Weights | Rover 2/2 | Arm 8/2 | Quad 38/4 | Generated 30/8 | Max ms | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4,058 | 0.299 / 0.329 / 0.366 | 0.505 / 0.556 / 0.657 | 1.742 / 1.877 / 1.939 | 1.474 / 1.575 / 1.631 | 2.881 | 0 |
| Attention 8 | 4,073 | 0.525 / 0.604 / 0.676 | 0.769 / 0.868 / 0.940 | 2.279 / 2.641 / 3.070 | 1.893 / 2.102 / 2.497 | 4.134 | 0 |
| Attention 32 | 4,073 | 0.589 / 0.629 / 0.657 | 0.857 / 0.926 / 0.972 | 2.342 / 2.773 / 3.512 | 1.962 / 2.110 / 2.209 | 4.041 | 0 |
| Attention 128 | 4,073 | 0.683 / 0.747 / 0.926 | 1.028 / 1.111 / 1.173 | 3.448 / 3.902 / 4.312 | 2.975 / 3.436 / 4.073 | 4.848 | 0 |
| Signed 8 | 4,073 | 0.492 / 0.534 / 0.572 | 0.736 / 0.804 / 0.909 | 2.271 / 3.560 / 3.751 | 1.833 / 1.992 / 2.737 | 4.696 | 0 |
| Signed 32 | 4,073 | 0.529 / 0.567 / 0.596 | 0.793 / 0.852 / 0.956 | 2.306 / 3.217 / 3.715 | 1.947 / 2.111 / 2.229 | 4.112 | 0 |
| Signed 128 | 4,073 | 0.715 / 0.802 / 0.900 | 1.078 / 1.181 / 1.269 | 3.482 / 3.851 / 4.363 | 3.128 / 3.868 / 4.973 | 6.667 | 0 |

### [Training scale and feedback rules](scale-protocol.md)

| Model | Weights | Rover 2/2 | Arm 8/2 | Quad 38/4 | Generated 30/8 | Max ms | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay original · fixed 8 | 4,058 | 0.307 / 0.345 / 0.382 | 0.515 / 0.568 / 0.625 | 1.732 / 1.940 / 2.052 | 1.443 / 1.614 / 1.873 | 3.282 | 0 |
| Replay original · adaptive | 4,058 | 0.527 / 0.625 / 0.690 | 0.840 / 0.980 / 1.053 | 2.566 / 3.786 / 4.345 | 2.092 / 2.358 / 2.469 | 4.885 | 0 |
| Replay attention · fixed 8 | 4,073 | 0.529 / 0.601 / 0.793 | 0.766 / 0.901 / 1.165 | 2.699 / 3.009 / 3.666 | 2.070 / 3.001 / 3.295 | 5.281 | 0 |
| Replay attention · adaptive | 4,073 | 0.855 / 0.992 / 1.068 | 1.093 / 1.242 / 1.393 | 3.110 / 3.940 / 5.037 | 2.715 / 3.934 / 4.301 | 9.829 | 0 |
| Replay signed · fixed 8 | 4,073 | 0.519 / 0.571 / 0.600 | 0.761 / 0.837 / 1.183 | 2.154 / 2.342 / 2.453 | 1.866 / 2.220 / 2.958 | 4.998 | 0 |
| Replay signed · adaptive | 4,073 | 0.756 / 0.865 / 0.932 | 1.089 / 1.233 / 1.300 | 3.114 / 3.569 / 4.607 | 2.666 / 2.972 / 3.066 | 5.132 | 0 |
| Fresh original · fixed 8 | 4,058 | 0.314 / 0.340 / 0.367 | 0.520 / 0.561 / 0.612 | 1.626 / 1.761 / 2.345 | 1.392 / 1.486 / 1.650 | 2.645 | 0 |
| Fresh original · adaptive | 4,058 | 0.515 / 0.604 / 0.666 | 0.823 / 0.952 / 1.047 | 2.633 / 2.956 / 3.163 | 2.120 / 2.408 / 2.651 | 4.197 | 0 |
| Fresh attention · fixed 8 | 4,073 | 0.533 / 0.586 / 0.797 | 0.791 / 0.859 / 0.908 | 2.158 / 2.355 / 2.456 | 1.890 / 3.085 / 3.207 | 5.064 | 0 |
| Fresh attention · adaptive | 4,073 | 0.724 / 0.817 / 1.182 | 1.061 / 1.189 / 1.227 | 2.997 / 3.736 / 4.047 | 2.554 / 2.850 / 3.432 | 4.586 | 0 |
| Fresh signed · fixed 8 | 4,073 | 0.507 / 0.584 / 0.762 | 0.758 / 1.196 / 1.353 | 2.224 / 2.480 / 2.590 | 1.855 / 2.043 / 2.151 | 3.633 | 0 |
| Fresh signed · adaptive | 4,073 | 0.734 / 0.857 / 0.952 | 1.072 / 1.217 / 1.288 | 2.916 / 3.871 / 4.963 | 2.598 / 2.952 / 3.131 | 6.224 | 0 |
| Small original · fixed 8 | 4,058 | 0.304 / 0.331 / 0.354 | 0.509 / 0.554 / 0.586 | 1.653 / 1.826 / 2.377 | 1.405 / 1.491 / 1.545 | 2.874 | 0 |
| Small original · adaptive | 4,058 | 0.494 / 0.573 / 0.613 | 0.797 / 0.918 / 0.978 | 2.305 / 2.559 / 2.725 | 2.071 / 3.068 / 3.558 | 5.194 | 0 |
| Small attention · fixed 8 | 4,073 | 0.524 / 0.644 / 0.736 | 0.766 / 0.920 / 1.005 | 2.293 / 2.569 / 3.123 | 1.929 / 2.202 / 2.784 | 3.726 | 0 |
| Small attention · adaptive | 4,073 | 0.763 / 0.897 / 1.082 | 1.106 / 1.799 / 2.174 | 3.160 / 3.926 / 4.566 | 3.023 / 3.518 / 3.998 | 5.672 | 0 |
| Small signed · fixed 8 | 4,073 | 0.492 / 0.553 / 0.598 | 0.732 / 0.801 / 0.860 | 2.162 / 2.372 / 2.471 | 1.887 / 2.023 / 2.096 | 3.459 | 0 |
| Small signed · adaptive | 4,073 | 0.744 / 0.846 / 0.921 | 1.073 / 1.226 / 1.613 | 2.892 / 3.217 / 3.436 | 2.499 / 2.822 / 2.987 | 4.257 | 0 |
| Medium original · fixed 8 | 49,818 | 0.796 / 0.859 / 1.050 | 1.606 / 1.740 / 1.811 | 6.019 / 6.901 / 8.151 | 5.781 / 6.636 / 7.220 | 11.076 | 0 |
| Medium original · adaptive | 49,818 | 0.874 / 0.983 / 1.120 | 1.686 / 1.878 / 2.024 | 6.475 / 7.097 / 7.749 | 5.801 / 6.603 / 8.047 | 9.434 | 0 |
| Medium attention · fixed 8 | 49,913 | 0.892 / 0.949 / 0.977 | 1.676 / 1.898 / 2.190 | 6.325 / 6.782 / 6.999 | 5.787 / 6.347 / 6.749 | 7.980 | 0 |
| Medium attention · adaptive | 49,913 | 1.245 / 1.370 / 1.764 | 2.177 / 2.375 / 2.474 | 7.625 / 8.441 / 11.484 | 6.366 / 6.993 / 7.265 | 13.654 | 0 |
| Medium signed · fixed 8 | 49,913 | 0.939 / 1.075 / 1.278 | 1.737 / 1.913 / 2.113 | 6.821 / 7.455 / 8.916 | 6.368 / 7.170 / 7.608 | 10.189 | 0 |
| Medium signed · adaptive | 49,913 | 1.289 / 1.464 / 1.862 | 2.062 / 2.260 / 2.388 | 7.519 / 8.432 / 9.031 | 6.624 / 7.343 / 8.436 | 11.148 | 0 |
| Large original · fixed 8 | 277,818 | 2.233 / 2.597 / 3.022 | 4.275 / 5.889 / 6.496 | 16.616 / 21.279 / 24.013 | 14.726 / 17.316 / 20.327 | 31.747 | 0 |
| Large original · adaptive | 277,818 | 2.144 / 2.512 / 3.141 | 4.477 / 6.052 / 6.748 | 17.249 / 19.606 / 21.273 | 14.777 / 17.109 / 19.500 | 24.641 | 0 |
| Large attention · fixed 8 | 276,602 | 2.330 / 2.607 / 2.764 | 4.608 / 6.820 / 7.445 | 19.496 / 20.820 / 21.484 | 14.841 / 16.192 / 16.857 | 22.064 | 0 |
| Large attention · adaptive | 276,602 | 2.631 / 2.887 / 3.083 | 4.983 / 5.486 / 5.841 | 21.151 / 22.778 / 27.779 | 15.792 / 17.618 / 18.895 | 34.284 | 0 |
| Large signed · fixed 8 | 276,602 | 2.508 / 2.911 / 3.523 | 4.941 / 5.599 / 6.583 | 21.972 / 24.320 / 30.536 | 16.919 / 19.082 / 23.515 | 34.219 | 0 |
| Large signed · adaptive | 276,602 | 2.901 / 3.361 / 3.607 | 5.372 / 6.200 / 7.300 | 22.275 / 24.426 / 28.667 | 16.233 / 17.885 / 19.848 | 34.051 | 0 |
| Largest original · fixed 8 | 1,079,610 | 5.235 / 5.901 / 6.974 | 9.024 / 9.840 / 10.451 | 37.388 / 41.339 / 47.710 | 31.103 / 34.269 / 39.951 | 67.317 | 0 |
| Largest original · adaptive | 1,079,610 | 5.500 / 6.017 / 6.613 | 9.439 / 10.538 / 11.259 | 36.726 / 39.647 / 46.248 | 31.035 / 33.869 / 40.080 | 52.773 | 0 |
| Largest attention · fixed 8 | 1,075,130 | 6.492 / 7.019 / 7.143 | 10.969 / 11.906 / 12.286 | 45.858 / 51.654 / 64.275 | 39.890 / 43.286 / 51.720 | 71.961 | 0 |
| Largest attention · adaptive | 1,075,130 | 7.056 / 7.809 / 8.151 | 11.143 / 12.482 / 13.129 | 43.781 / 48.346 / 53.035 | 37.016 / 39.958 / 41.231 | 61.340 | 0 |
| Largest signed · fixed 8 | 1,075,130 | 7.004 / 7.822 / 8.266 | 11.552 / 12.867 / 13.581 | 43.203 / 47.902 / 54.795 | 35.855 / 41.819 / 48.400 | 61.668 | 0 |
| Largest signed · adaptive | 1,075,130 | 6.961 / 7.967 / 9.881 | 11.712 / 13.293 / 14.836 | 47.119 / 56.958 / 69.379 | 39.933 / 44.622 / 46.714 | 73.531 | 0 |

## Where did the time go?

For each layout, take the controller with the highest warm p99.
First includes the initial menu bank. The next four columns give
separate warm medians. Loop p99 includes physics. Durations are
milliseconds. We sum phases within each cycle before taking percentiles.

| Layout | Controller | First | Menu | Choose | Read and update | Physics | Loop p99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rover | scale / largest-signed/adaptive | 8.192 | 0.022 | 6.897 | 0.045 | 0.060 | 9.966 |
| Arm | scale / largest-signed/adaptive | 11.677 | 0.020 | 11.643 | 0.046 | 0.161 | 15.093 |
| Quad | scale / largest-signed/adaptive | 40.698 | 0.019 | 47.013 | 0.053 | 0.600 | 70.216 |
| Generated | scale / largest-attention/fixed8 | 40.070 | 0.023 | 39.795 | 0.061 | 0.164 | 51.908 |

Menus with 19 candidates accounted for 0 warm deadline misses.
Menus with 21 accounted for 0. The longest menu bank
refill took 2.097 ms. Refills affect only four of
every 1,000 warm cycles, so a p99 alone can hide their cost.

## Conditions and limits

On 2026-12-21, one Python process ran for 21.0 minutes on CPU
6 of an Intel(R) Core(TM) i7-14700K. Python 3.13.13, NumPy 2.5.5
and scipy-openblas 0.3.34.237.2 used single-thread settings.
Other research jobs used the GPU and other CPU cores during this run.
The separate training and evaluation jobs avoided the timing core and
its sibling.
The one-minute system load average at the start of each
configuration ranged from 17.3 to 23.8. Other processes, shared
memory traffic and CPU clock changes can affect elapsed time.
All warm samples, including the slowest, remain in the statistics.

We used training seed 341 for all 36 files. The 18 scale files each
ran with fixed and adaptive feedback, giving 54 configurations.
Every file was matched to its training and evaluation records by
SHA-256. We shuffled checkpoint order with seed 7315, keeping the
two feedback rules together in randomized order for each scale file.
The controllers ran their ordinary NumPy inference paths on the CPU.

Every layout started at seed 44004 with 128 identical random commands
for all models. This filled even the longest memory before any timed
choice. The first decision includes a menu refill but excludes process
startup, checkpoint loading and prefill. Of the 50 warm-up decisions
we saved the first separately and discarded the other 49. The next
1,000 decisions included
500 menus each of 19 and 21 commands, with four bank refills. Each
model followed its own actions continuously after prefill.

Times come from `perf_counter_ns` with no deliberate waits. A miss means
the controller needed more than 80,000,000 ns before rounding.
This measures local
software cost and excludes real sensor and motor transport, rendering
and network delays. One run cannot guarantee a real-time deadline or
resolve small speed differences between otherwise similar controllers.

## Reproduce

Recompute all [timing summaries](./data/model-latency.json) from the
[compressed nanosecond samples](./data/model-latency.json.gz) and the
three published studies. This check needs no model files.

```sh
.venv/bin/python -m lab.continual.attention.model_latency_results --check
```

For a new measurement, recreate the 341 checkpoints and their adjacent
training records in the [default cache folders](reproduce.md), then pin
one available CPU. The output stays separate from the published run.
The comparison requires the exact archived weights. A different GPU
training trajectory can fail that check even with the same seed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=$(mktemp -d)
taskset -c 6 .venv/bin/python -m lab.continual.attention.model_latency --folder "$dir"
.venv/bin/python -m lab.continual.attention.model_latency_results --inspect "$dir/model-latency.json.gz"
```
