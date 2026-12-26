# Native quad simulator

[What changed in practice](practice.md) · [Generated flights](course-results.md) · [Arm controls](arm-retain.md)

Each frozen student flies the same 32 starts (seeds 2525000–2525031) with the target fixed at launch. Each pair shows 0 / 40 ms of motor delay. Each count is out of 32 flights. Both delays reuse the same starts and wiring. The 38 sensors include 26 range readings omitted in the 12-sensor test. Students send their own commands. These flights have no tied-motor control.

Clear counts flights without contact through the stated time. A flight can stay clear and drift. Hold counts flights stable on every 20 ms tick after the first second through that time. Stability requires distance below 0.4 m, vertical error at most 0.2 m, speed at most 0.5 m/s and tilt at most 15°. Stable time sums qualifying ticks from launch until first contact. Reward includes downtime and relaunches.

## 12 sensors

| Student | Clear 5 s | Clear 20 s | Hold 5 s | Hold 20 s | Mean stable s | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| course-flight-a-fade | 28 / 29 | 21 / 26 | 18 / 1 | 1 / 0 | 13.114 / 11.879 | 0.7095 / 0.7473 |
| course-flight-a-label | 2 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 1.279 / 0.946 | -0.1363 / -0.1880 |
| course-flight-a-plain | 12 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0.354 / 0.408 | -0.0656 / -0.0485 |
| course-flight-a-rattle | 28 / 29 | 24 / 23 | 21 / 4 | 3 / 0 | 13.343 / 11.629 | 0.7295 / 0.7031 |
| course-twin-a-fade | 30 / 29 | 18 / 21 | 14 / 1 | 1 / 0 | 11.082 / 7.501 | 0.6333 / 0.5950 |
| course-twin-a-label | 4 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1.167 / 0.744 | -0.1455 / -0.2337 |
| course-twin-a-plain | 3 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0.517 / 0.560 | -0.0776 / -0.1613 |
| course-twin-a-rattle | 30 / 21 | 15 / 16 | 22 / 4 | 4 / 1 | 11.906 / 9.123 | 0.6410 / 0.4616 |
| follow-slim-a-fade | 32 / 32 | 32 / 31 | 30 / 20 | 29 / 14 | 19.723 / 18.527 | 0.9855 / 0.9548 |
| follow-slim-a-label | 32 / 32 | 32 / 30 | 26 / 16 | 25 / 12 | 19.871 / 17.883 | 0.9907 / 0.9230 |
| follow-slim-a-plain | 32 / 31 | 32 / 31 | 27 / 18 | 26 / 15 | 19.699 / 18.844 | 0.9846 / 0.9632 |
| follow-slim-a-practice | 32 / 32 | 32 / 32 | 28 / 11 | 26 / 10 | 19.716 / 19.408 | 0.9881 / 0.9801 |
| follow-mixed-a-fade | 32 / 29 | 32 / 28 | 27 / 20 | 23 / 13 | 19.093 / 17.410 | 0.9648 / 0.8585 |
| follow-mixed-a-label | 32 / 30 | 31 / 28 | 24 / 14 | 22 / 11 | 18.135 / 16.626 | 0.9537 / 0.8770 |
| follow-mixed-a-plain | 32 / 30 | 32 / 29 | 20 / 12 | 17 / 8 | 19.552 / 17.446 | 0.9865 / 0.9016 |
| follow-mixed-a-practice | 32 / 31 | 30 / 31 | 30 / 20 | 29 / 10 | 19.188 / 17.603 | 0.9558 / 0.9330 |
| return-many-a-plain | 32 / 30 | 32 / 29 | 27 / 12 | 24 / 7 | 19.807 / 17.087 | 0.9885 / 0.8730 |
| return-many-a-rehearse | 31 / 31 | 29 / 29 | 28 / 15 | 26 / 10 | 18.094 / 17.791 | 0.9206 / 0.9124 |
| return-many-a-short | 32 / 30 | 32 / 28 | 30 / 18 | 26 / 7 | 19.273 / 16.628 | 0.9822 / 0.8608 |
| return-many-a-smooth | 31 / 31 | 31 / 29 | 25 / 17 | 23 / 13 | 18.844 / 17.334 | 0.9528 / 0.8845 |

## 38 sensors

| Student | Clear 5 s | Clear 20 s | Hold 5 s | Hold 20 s | Mean stable s | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| course-flight-a-fade | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.625 / 0.613 | -0.2350 / -0.2364 |
| course-flight-a-label | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.503 / 0.470 | -0.2914 / -0.2998 |
| course-flight-a-plain | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.287 / 0.345 | -0.3363 / -0.3577 |
| course-flight-a-rattle | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.705 / 0.631 | -0.2819 / -0.2888 |
| course-twin-a-fade | 31 / 29 | 23 / 18 | 13 / 3 | 1 / 0 | 11.549 / 8.883 | 0.7238 / 0.5785 |
| course-twin-a-label | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1.150 / 0.826 | -0.1642 / -0.2142 |
| course-twin-a-plain | 7 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0.589 / 0.531 | -0.0651 / -0.1571 |
| course-twin-a-rattle | 28 / 23 | 21 / 14 | 8 / 2 | 0 / 0 | 10.031 / 7.123 | 0.6292 / 0.4528 |
| follow-slim-a-fade | 4 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.732 / 0.682 | -0.1841 / -0.2453 |
| follow-slim-a-label | 2 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0.816 / 0.672 | -0.2195 / -0.2561 |
| follow-slim-a-plain | 3 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.754 / 0.694 | -0.2606 / -0.2626 |
| follow-slim-a-practice | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.762 / 0.698 | -0.2143 / -0.2404 |
| follow-mixed-a-fade | 32 / 32 | 32 / 30 | 27 / 13 | 24 / 6 | 19.633 / 18.461 | 0.9828 / 0.9419 |
| follow-mixed-a-label | 32 / 32 | 31 / 31 | 24 / 14 | 19 / 10 | 17.736 / 18.588 | 0.9388 / 0.9582 |
| follow-mixed-a-plain | 32 / 32 | 31 / 31 | 26 / 12 | 20 / 4 | 18.677 / 18.568 | 0.9624 / 0.9596 |
| follow-mixed-a-practice | 31 / 31 | 31 / 31 | 30 / 14 | 28 / 10 | 19.237 / 17.657 | 0.9602 / 0.9099 |
| return-many-a-plain | 32 / 30 | 32 / 28 | 29 / 7 | 26 / 4 | 19.733 / 16.549 | 0.9834 / 0.8425 |
| return-many-a-rehearse | 32 / 31 | 32 / 30 | 21 / 13 | 19 / 6 | 18.977 / 17.416 | 0.9759 / 0.9220 |
| return-many-a-short | 32 / 30 | 32 / 30 | 28 / 18 | 24 / 5 | 19.594 / 17.986 | 0.9784 / 0.9331 |
| return-many-a-smooth | 32 / 31 | 32 / 30 | 22 / 11 | 19 / 5 | 19.815 / 17.556 | 0.9879 / 0.9018 |
