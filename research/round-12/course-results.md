# Public flight practice and hidden motor changes

[Interpretation](practice.md) · [Protocol and limitations](local-teaching.md) · [Arm controls](arm-keep.md)

### Generated launches

Seed 2530200, 96 paired starts per width. Cells show own / tied motor commands. Clear counts starts without contact. Sustained requires stability for all 19 seconds after the first second. Differential is the share of command energy in differences between motors.

| Model | Sensors | Clear 5 s | Clear 20 s | Sustained | Mean stable s | Differential |
|---|---:|---:|---:|---:|---:|---:|
| course-flight-a-plain | 12 | 32 / 25 | 1 / 7 | 0 / 1 | 0.050 / 0.717 | 33.695% / 0.000% |
| course-flight-a-plain | 38 | 8 / 7 | 0 / 1 | 0 / 0 | 0.004 / 0.064 | 33.173% / 0.000% |
| course-flight-a-label | 12 | 4 / 12 | 0 / 2 | 0 / 0 | 0.139 / 0.224 | 63.062% / 0.000% |
| course-flight-a-label | 38 | 0 / 11 | 0 / 1 | 0 / 0 | 0.015 / 0.048 | 40.392% / 0.000% |
| course-flight-a-fade | 12 | 82 / 13 | 62 / 3 | 0 / 1 | 8.062 / 0.568 | 68.459% / 0.000% |
| course-flight-a-fade | 38 | 13 / 9 | 0 / 0 | 0 / 0 | 0.114 / 0.154 | 64.700% / 0.000% |
| course-flight-a-rattle | 12 | 81 / 12 | 66 / 4 | 2 / 0 | 8.903 / 0.489 | 71.720% / 0.000% |
| course-flight-a-rattle | 38 | 15 / 9 | 0 / 1 | 0 / 0 | 0.127 / 0.037 | 67.083% / 0.000% |
| teachtime-long-a-plain | 12 | 87 / 10 | 0 / 0 | 0 / 0 | 2.544 / 0.254 | 72.672% / 0.000% |
| teachtime-long-a-plain | 38 | 17 / 3 | 0 / 0 | 0 / 0 | 0.183 / 0.083 | 72.323% / 0.000% |
| teachtime-long-a-label | 12 | 73 / 10 | 3 / 0 | 0 / 0 | 1.813 / 0.175 | 65.159% / 0.000% |
| teachtime-long-a-label | 38 | 1 / 2 | 0 / 0 | 0 / 0 | 0.030 / 0.026 | 62.341% / 0.000% |
| teachtime-long-a-fade | 12 | 87 / 4 | 8 / 1 | 0 / 0 | 3.766 / 0.196 | 67.324% / 0.000% |
| teachtime-long-a-fade | 38 | 5 / 4 | 0 / 0 | 0 / 0 | 0.030 / 0.047 | 67.192% / 0.000% |
| teachtime-long-a-mild | 12 | 91 / 10 | 3 / 0 | 0 / 0 | 3.806 / 0.170 | 63.490% / 0.000% |
| teachtime-long-a-mild | 38 | 3 / 5 | 0 / 0 | 0 / 0 | 0.038 / 0.022 | 65.966% / 0.000% |
| course-twin-a-plain | 12 | 17 / 15 | 3 / 5 | 0 / 1 | 0.295 / 0.585 | 52.681% / 0.000% |
| course-twin-a-plain | 38 | 16 / 15 | 2 / 5 | 0 / 0 | 0.383 / 0.469 | 51.656% / 0.000% |
| course-twin-a-label | 12 | 7 / 12 | 0 / 1 | 0 / 0 | 0.188 / 0.456 | 61.653% / 0.000% |
| course-twin-a-label | 38 | 2 / 12 | 0 / 1 | 0 / 0 | 0.147 / 0.251 | 60.155% / 0.000% |
| course-twin-a-fade | 12 | 76 / 12 | 36 / 5 | 0 / 0 | 5.380 / 0.694 | 68.054% / 0.000% |
| course-twin-a-fade | 38 | 77 / 10 | 40 / 3 | 1 / 0 | 6.184 / 0.622 | 71.199% / 0.000% |
| course-twin-a-rattle | 12 | 73 / 12 | 37 / 4 | 2 / 1 | 5.493 / 0.542 | 69.113% / 0.000% |
| course-twin-a-rattle | 38 | 67 / 11 | 41 / 5 | 5 / 1 | 6.096 / 0.489 | 71.606% / 0.000% |
| course-hard-a-plain | 12 | 24 / 12 | 2 / 4 | 0 / 2 | 0.427 / 0.561 | 58.353% / 0.000% |
| course-hard-a-plain | 38 | 17 / 10 | 2 / 2 | 0 / 0 | 0.501 / 0.344 | 59.361% / 0.000% |
| course-hard-a-label | 12 | 4 / 12 | 0 / 3 | 0 / 2 | 0.033 / 0.654 | 51.235% / 0.000% |
| course-hard-a-label | 38 | 0 / 12 | 0 / 2 | 0 / 0 | 0.048 / 0.503 | 53.309% / 0.000% |
| course-hard-a-fade | 12 | 34 / 12 | 9 / 1 | 0 / 1 | 1.188 / 0.488 | 61.343% / 0.000% |
| course-hard-a-fade | 38 | 37 / 10 | 0 / 1 | 0 / 0 | 0.431 / 0.161 | 60.248% / 0.000% |
| course-hard-a-rattle | 12 | 30 / 12 | 0 / 3 | 0 / 1 | 0.587 / 0.620 | 59.869% / 0.000% |
| course-hard-a-rattle | 38 | 27 / 12 | 0 / 2 | 0 / 0 | 0.561 / 0.169 | 58.274% / 0.000% |
| course-broad-a-plain | 12 | 28 / 12 | 11 / 2 | 0 / 1 | 0.877 / 0.448 | 58.213% / 0.000% |
| course-broad-a-plain | 38 | 8 / 10 | 0 / 1 | 0 / 0 | 0.027 / 0.320 | 53.174% / 0.000% |
| course-broad-a-label | 12 | 2 / 12 | 0 / 3 | 0 / 1 | 0.013 / 0.539 | 49.387% / 0.000% |
| course-broad-a-label | 38 | 0 / 9 | 0 / 2 | 0 / 0 | 0.005 / 0.244 | 45.238% / 0.000% |
| course-broad-a-fade | 12 | 25 / 12 | 9 / 3 | 0 / 0 | 1.343 / 0.659 | 61.564% / 0.000% |
| course-broad-a-fade | 38 | 10 / 10 | 0 / 2 | 0 / 0 | 0.028 / 0.277 | 58.558% / 0.000% |
| course-broad-a-rattle | 12 | 32 / 11 | 7 / 4 | 0 / 0 | 1.100 / 0.732 | 63.307% / 0.000% |
| course-broad-a-rattle | 38 | 11 / 9 | 0 / 2 | 0 / 0 | 0.061 / 0.391 | 52.680% / 0.000% |
| teachsize-visible-a-plain | 12 | 44 / 10 | 4 / 1 | 0 / 0 | 1.136 / 0.352 | 69.883% / 0.000% |
| teachsize-visible-a-plain | 38 | 88 / 12 | 5 / 3 | 0 / 0 | 2.417 / 0.190 | 73.727% / 0.000% |
| teachsize-visible-a-mild | 12 | 58 / 9 | 1 / 2 | 0 / 0 | 1.328 / 0.359 | 70.843% / 0.000% |
| teachsize-visible-a-mild | 38 | 82 / 11 | 0 / 0 | 0 / 0 | 1.837 / 0.243 | 66.539% / 0.000% |
| teachsize-visible-a-label | 12 | 30 / 7 | 2 / 2 | 0 / 1 | 0.671 / 0.456 | 64.598% / 0.000% |
| teachsize-visible-a-label | 38 | 82 / 7 | 4 / 3 | 0 / 0 | 2.083 / 0.427 | 62.802% / 0.000% |
| teachsize-visible-a-strong | 12 | 27 / 10 | 1 / 0 | 0 / 0 | 0.442 / 0.166 | 64.144% / 0.000% |
| teachsize-visible-a-strong | 38 | 79 / 10 | 5 / 0 | 0 / 0 | 1.045 / 0.194 | 61.860% / 0.000% |
| teachtime-double-a-plain | 12 | 87 / 10 | 0 / 0 | 0 / 0 | 2.544 / 0.254 | 72.672% / 0.000% |
| teachtime-double-a-plain | 38 | 17 / 3 | 0 / 0 | 0 / 0 | 0.183 / 0.083 | 72.323% / 0.000% |
| teachtime-double-a-label | 12 | 1 / 9 | 0 / 0 | 0 / 0 | 0.321 / 0.271 | 66.631% / 0.000% |
| teachtime-double-a-label | 38 | 0 / 6 | 0 / 0 | 0 / 0 | 0.020 / 0.021 | 60.360% / 0.000% |
| teachtime-double-a-fade | 12 | 79 / 11 | 0 / 1 | 0 / 0 | 2.621 / 0.235 | 71.577% / 0.000% |
| teachtime-double-a-fade | 38 | 8 / 5 | 2 / 1 | 0 / 0 | 0.065 / 0.077 | 76.768% / 0.000% |
| teachtime-double-a-mild | 12 | 50 / 6 | 1 / 0 | 0 / 0 | 1.864 / 0.141 | 70.582% / 0.000% |
| teachtime-double-a-mild | 38 | 14 / 0 | 0 / 0 | 0 / 0 | 0.068 / 0.020 | 75.580% / 0.000% |
| course-alone-a-plain | 12 | 67 / 8 | 0 / 0 | 0 / 0 | 1.756 / 0.135 | 75.484% / 0.000% |
| course-alone-a-plain | 38 | 0 / 1 | 0 / 0 | 0 / 0 | 0.049 / 0.043 | 59.625% / 0.000% |
| course-alone-a-label | 12 | 0 / 8 | 0 / 3 | 0 / 0 | 0.240 / 0.401 | 68.142% / 0.000% |
| course-alone-a-label | 38 | 0 / 7 | 0 / 1 | 0 / 0 | 0.027 / 0.066 | 59.852% / 0.000% |
| course-alone-a-fade | 12 | 18 / 8 | 0 / 1 | 0 / 0 | 0.997 / 0.250 | 70.051% / 0.000% |
| course-alone-a-fade | 38 | 4 / 1 | 0 / 1 | 0 / 0 | 0.040 / 0.087 | 67.739% / 0.000% |
| course-alone-a-rattle | 12 | 30 / 6 | 1 / 0 | 0 / 0 | 1.134 / 0.161 | 71.977% / 0.000% |
| course-alone-a-rattle | 38 | 9 / 5 | 0 / 0 | 0 / 0 | 0.026 / 0.070 | 71.023% / 0.000% |
| follow-mixed-a-plain | 12 | 91 / 13 | 88 / 3 | 17 / 1 | 15.555 / 0.658 | 71.927% / 0.000% |
| follow-mixed-a-plain | 38 | 93 / 13 | 91 / 4 | 14 / 0 | 15.802 / 0.568 | 73.229% / 0.000% |
| follow-mixed-a-label | 12 | 92 / 14 | 92 / 5 | 24 / 3 | 16.676 / 0.839 | 70.571% / 0.000% |
| follow-mixed-a-label | 38 | 92 / 13 | 89 / 5 | 17 / 0 | 15.439 / 0.646 | 74.190% / 0.000% |
| follow-mixed-a-fade | 12 | 88 / 12 | 87 / 5 | 21 / 3 | 15.420 / 0.787 | 72.016% / 0.000% |
| follow-mixed-a-fade | 38 | 89 / 13 | 84 / 5 | 21 / 1 | 15.255 / 0.614 | 73.813% / 0.000% |
| follow-mixed-a-practice | 12 | 94 / 13 | 92 / 5 | 24 / 1 | 16.044 / 0.769 | 73.184% / 0.000% |
| follow-mixed-a-practice | 38 | 93 / 13 | 92 / 4 | 21 / 1 | 14.852 / 0.655 | 74.829% / 0.000% |
| follow-slim-a-plain | 12 | 89 / 12 | 89 / 4 | 20 / 2 | 15.425 / 0.680 | 71.437% / 0.000% |
| follow-slim-a-plain | 38 | 25 / 12 | 5 / 4 | 0 / 0 | 0.197 / 0.312 | 72.016% / 0.000% |
| follow-slim-a-label | 12 | 94 / 14 | 90 / 5 | 27 / 2 | 16.192 / 0.814 | 72.749% / 0.000% |
| follow-slim-a-label | 38 | 13 / 8 | 0 / 4 | 0 / 1 | 0.075 / 0.384 | 65.948% / 0.000% |
| follow-slim-a-fade | 12 | 93 / 12 | 91 / 5 | 28 / 2 | 16.526 / 0.697 | 72.198% / 0.000% |
| follow-slim-a-fade | 38 | 27 / 9 | 4 / 4 | 0 / 0 | 0.241 / 0.321 | 66.991% / 0.000% |
| follow-slim-a-practice | 12 | 91 / 14 | 89 / 5 | 26 / 3 | 16.704 / 0.850 | 70.786% / 0.000% |
| follow-slim-a-practice | 38 | 14 / 10 | 2 / 4 | 0 / 1 | 0.181 / 0.413 | 68.187% / 0.000% |
| replay-main-a-plain | 12 | 88 / 13 | 86 / 4 | 8 / 3 | 14.277 / 0.832 | 70.514% / 0.000% |
| replay-main-a-plain | 38 | 92 / 13 | 88 / 5 | 11 / 0 | 14.506 / 0.756 | 68.357% / 0.000% |
| replay-main-a-older | 12 | 82 / 11 | 57 / 3 | 10 / 2 | 10.170 / 0.751 | 68.193% / 0.000% |
| replay-main-a-older | 38 | 78 / 11 | 43 / 3 | 2 / 1 | 8.356 / 0.623 | 67.861% / 0.000% |
| replay-main-a-either | 12 | 89 / 12 | 73 / 3 | 20 / 1 | 12.761 / 0.437 | 68.383% / 0.000% |
| replay-main-a-either | 38 | 84 / 12 | 61 / 3 | 5 / 1 | 10.524 / 0.317 | 70.913% / 0.000% |
| replay-main-a-better | 12 | 92 / 12 | 87 / 5 | 21 / 3 | 14.879 / 0.833 | 76.924% / 0.000% |
| replay-main-a-better | 38 | 91 / 13 | 84 / 5 | 23 / 1 | 13.836 / 0.718 | 77.312% / 0.000% |
| copy-swap-a-plain | 12 | 90 / 13 | 84 / 4 | 29 / 2 | 15.788 / 0.718 | 66.735% / 0.000% |
| copy-swap-a-plain | 38 | 25 / 12 | 1 / 4 | 0 / 0 | 0.332 / 0.291 | 68.519% / 0.000% |
| copy-swap-a-copy | 12 | 94 / 12 | 92 / 5 | 22 / 2 | 16.460 / 0.718 | 70.688% / 0.000% |
| copy-swap-a-copy | 38 | 24 / 10 | 0 / 3 | 0 / 1 | 0.187 / 0.282 | 64.469% / 0.000% |
| copy-swap-a-soon | 12 | 90 / 13 | 82 / 5 | 12 / 1 | 13.950 / 0.611 | 68.092% / 0.000% |
| copy-swap-a-soon | 38 | 8 / 7 | 0 / 3 | 0 / 1 | 0.043 / 0.405 | 60.445% / 0.000% |
| copy-swap-a-both | 12 | 93 / 12 | 76 / 3 | 8 / 2 | 14.418 / 0.525 | 71.098% / 0.000% |
| copy-swap-a-both | 38 | 20 / 8 | 0 / 4 | 0 / 0 | 0.106 / 0.238 | 64.982% / 0.000% |
| replay-visits-a-plain | 12 | 88 / 13 | 86 / 4 | 8 / 3 | 14.277 / 0.832 | 70.514% / 0.000% |
| replay-visits-a-plain | 38 | 92 / 13 | 88 / 5 | 11 / 0 | 14.506 / 0.756 | 68.357% / 0.000% |
| replay-visits-a-shifted | 12 | 92 / 12 | 85 / 4 | 26 / 3 | 14.878 / 0.757 | 72.329% / 0.000% |
| replay-visits-a-shifted | 38 | 94 / 13 | 87 / 4 | 24 / 1 | 15.358 / 0.533 | 75.975% / 0.000% |
| replay-visits-a-pooled | 12 | 92 / 12 | 90 / 3 | 23 / 2 | 15.091 / 0.695 | 74.484% / 0.000% |
| replay-visits-a-pooled | 38 | 91 / 13 | 86 / 3 | 21 / 1 | 15.028 / 0.469 | 75.183% / 0.000% |
| replay-visits-a-better | 12 | 92 / 12 | 87 / 5 | 21 / 3 | 14.879 / 0.833 | 76.924% / 0.000% |
| replay-visits-a-better | 38 | 91 / 13 | 84 / 5 | 23 / 1 | 13.836 / 0.718 | 77.312% / 0.000% |
| replay-visits2-a-plain | 12 | 90 / 13 | 83 / 5 | 9 / 2 | 14.503 / 0.774 | 70.006% / 0.000% |
| replay-visits2-a-plain | 38 | 92 / 13 | 84 / 4 | 12 / 0 | 14.779 / 0.722 | 70.363% / 0.000% |
| replay-visits2-a-shifted | 12 | 92 / 15 | 85 / 3 | 20 / 1 | 14.886 / 0.464 | 76.173% / 0.000% |
| replay-visits2-a-shifted | 38 | 92 / 12 | 86 / 4 | 17 / 1 | 15.173 / 0.475 | 78.317% / 0.000% |
| replay-visits2-a-pooled | 12 | 92 / 13 | 86 / 5 | 27 / 2 | 15.240 / 0.746 | 76.195% / 0.000% |
| replay-visits2-a-pooled | 38 | 90 / 12 | 88 / 3 | 24 / 1 | 15.742 / 0.517 | 76.350% / 0.000% |
| replay-visits2-a-better | 12 | 88 / 12 | 81 / 5 | 24 / 2 | 14.473 / 0.744 | 76.797% / 0.000% |
| replay-visits2-a-better | 38 | 89 / 12 | 85 / 5 | 10 / 1 | 14.034 / 0.518 | 77.870% / 0.000% |
| replay-visits3-a-plain | 12 | 91 / 13 | 81 / 3 | 7 / 1 | 13.712 / 0.379 | 67.409% / 0.000% |
| replay-visits3-a-plain | 38 | 91 / 12 | 80 / 3 | 8 / 2 | 13.767 / 0.503 | 67.592% / 0.000% |
| replay-visits3-a-shifted | 12 | 92 / 12 | 85 / 2 | 13 / 1 | 14.664 / 0.562 | 75.329% / 0.000% |
| replay-visits3-a-shifted | 38 | 91 / 14 | 73 / 2 | 12 / 0 | 13.189 / 0.458 | 77.541% / 0.000% |
| replay-visits3-a-pooled | 12 | 88 / 14 | 81 / 3 | 22 / 1 | 13.910 / 0.674 | 73.522% / 0.000% |
| replay-visits3-a-pooled | 38 | 89 / 12 | 81 / 4 | 17 / 0 | 14.160 / 0.381 | 74.018% / 0.000% |
| replay-visits3-a-better | 12 | 92 / 14 | 85 / 5 | 17 / 2 | 14.081 / 0.543 | 75.925% / 0.000% |
| replay-visits3-a-better | 38 | 90 / 13 | 85 / 5 | 12 / 1 | 14.023 / 0.561 | 75.835% / 0.000% |
| return-many-a-plain | 12 | 93 / 12 | 87 / 5 | 20 / 1 | 15.958 / 0.719 | 69.084% / 0.000% |
| return-many-a-plain | 38 | 92 / 13 | 90 / 4 | 20 / 0 | 16.229 / 0.524 | 67.229% / 0.000% |
| return-many-a-rehearse | 12 | 89 / 12 | 84 / 4 | 23 / 1 | 14.552 / 0.632 | 74.086% / 0.000% |
| return-many-a-rehearse | 38 | 90 / 13 | 82 / 5 | 19 / 0 | 14.709 / 0.547 | 72.425% / 0.000% |
| return-many-a-smooth | 12 | 90 / 13 | 88 / 3 | 19 / 2 | 16.365 / 0.707 | 70.789% / 0.000% |
| return-many-a-smooth | 38 | 93 / 12 | 93 / 2 | 18 / 1 | 15.937 / 0.583 | 72.746% / 0.000% |
| return-many-a-short | 12 | 94 / 12 | 91 / 4 | 15 / 3 | 15.386 / 0.820 | 73.317% / 0.000% |
| return-many-a-short | 38 | 95 / 12 | 94 / 4 | 16 / 1 | 15.464 / 0.784 | 71.802% / 0.000% |
| longer-flight-a-plain | 12 | 94 / 12 | 91 / 4 | 22 / 1 | 17.162 / 0.734 | 73.857% / 0.000% |
| longer-flight-a-plain | 38 | 19 / 12 | 2 / 3 | 0 / 1 | 0.224 / 0.378 | 73.888% / 0.000% |
| longer-flight-a-label | 12 | 8 / 12 | 0 / 5 | 0 / 1 | 0.269 / 0.647 | 68.809% / 0.000% |
| longer-flight-a-label | 38 | 1 / 11 | 0 / 3 | 0 / 0 | 0.039 / 0.178 | 46.969% / 0.000% |
| longer-flight-a-fade | 12 | 92 / 17 | 86 / 5 | 14 / 1 | 15.658 / 0.591 | 64.009% / 0.000% |
| longer-flight-a-fade | 38 | 26 / 11 | 5 / 5 | 0 / 0 | 0.282 / 0.532 | 70.479% / 0.000% |
| longer-flight-a-rattle | 12 | 94 / 16 | 89 / 2 | 4 / 0 | 15.746 / 0.536 | 67.502% / 0.000% |
| longer-flight-a-rattle | 38 | 25 / 9 | 1 / 2 | 0 / 0 | 0.144 / 0.227 | 66.564% / 0.000% |
| copy-flip-a-plain | 12 | 92 / 12 | 89 / 5 | 27 / 1 | 15.360 / 0.639 | 72.303% / 0.000% |
| copy-flip-a-plain | 38 | 24 / 11 | 1 / 4 | 0 / 0 | 0.183 / 0.275 | 70.236% / 0.000% |
| copy-flip-a-copy | 12 | 93 / 12 | 91 / 4 | 25 / 2 | 16.261 / 0.647 | 74.702% / 0.000% |
| copy-flip-a-copy | 38 | 31 / 10 | 1 / 5 | 0 / 1 | 0.425 / 0.375 | 68.612% / 0.000% |
| copy-flip-a-soon | 12 | 91 / 12 | 83 / 2 | 20 / 2 | 15.464 / 0.677 | 74.304% / 0.000% |
| copy-flip-a-soon | 38 | 24 / 11 | 1 / 2 | 0 / 1 | 0.111 / 0.289 | 67.031% / 0.000% |
| copy-flip-a-both | 12 | 95 / 12 | 87 / 5 | 22 / 1 | 15.618 / 0.538 | 75.973% / 0.000% |
| copy-flip-a-both | 38 | 22 / 11 | 2 / 4 | 0 / 0 | 0.143 / 0.203 | 66.631% / 0.000% |
| copy-steady-a-plain | 12 | 92 / 14 | 87 / 5 | 21 / 4 | 15.795 / 0.855 | 70.164% / 0.000% |
| copy-steady-a-plain | 38 | 18 / 10 | 8 / 3 | 0 / 0 | 0.240 / 0.391 | 68.774% / 0.000% |
| copy-steady-a-copy | 12 | 94 / 13 | 93 / 5 | 25 / 1 | 16.876 / 0.766 | 72.301% / 0.000% |
| copy-steady-a-copy | 38 | 32 / 9 | 4 / 3 | 0 / 0 | 0.203 / 0.255 | 67.695% / 0.000% |
| copy-steady-a-soon | 12 | 92 / 13 | 90 / 5 | 24 / 3 | 16.181 / 0.742 | 72.549% / 0.000% |
| copy-steady-a-soon | 38 | 18 / 7 | 2 / 3 | 0 / 0 | 0.267 / 0.398 | 67.370% / 0.000% |
| copy-steady-a-both | 12 | 93 / 12 | 90 / 5 | 32 / 2 | 16.713 / 0.810 | 72.255% / 0.000% |
| copy-steady-a-both | 38 | 28 / 8 | 5 / 4 | 0 / 0 | 0.230 / 0.306 | 68.609% / 0.000% |
| event-reverse-a-plain | 12 | 89 / 15 | 77 / 3 | 15 / 0 | 12.607 / 0.315 | 69.762% / 0.000% |
| event-reverse-a-plain | 38 | 27 / 9 | 0 / 1 | 0 / 0 | 0.111 / 0.228 | 69.794% / 0.000% |
| event-reverse-a-mild | 12 | 83 / 12 | 51 / 1 | 0 / 0 | 4.082 / 0.278 | 66.708% / 0.000% |
| event-reverse-a-mild | 38 | 4 / 9 | 0 / 1 | 0 / 0 | 0.070 / 0.321 | 59.208% / 0.000% |
| event-reverse-a-fade | 12 | 91 / 12 | 44 / 3 | 1 / 0 | 9.586 / 0.445 | 72.373% / 0.000% |
| event-reverse-a-fade | 38 | 23 / 11 | 0 / 3 | 0 / 0 | 0.162 / 0.225 | 66.579% / 0.000% |
| event-reverse-a-rattle | 12 | 87 / 12 | 51 / 2 | 1 / 0 | 10.098 / 0.322 | 69.806% / 0.000% |
| event-reverse-a-rattle | 38 | 9 / 12 | 0 / 3 | 0 / 0 | 0.119 / 0.247 | 65.055% / 0.000% |
| event-steady-a-plain | 12 | 91 / 13 | 85 / 2 | 8 / 0 | 14.438 / 0.531 | 73.412% / 0.000% |
| event-steady-a-plain | 38 | 23 / 12 | 2 / 4 | 0 / 0 | 0.195 / 0.284 | 66.158% / 0.000% |
| event-steady-a-mild | 12 | 90 / 14 | 58 / 4 | 0 / 0 | 2.955 / 0.384 | 65.160% / 0.000% |
| event-steady-a-mild | 38 | 17 / 12 | 0 / 4 | 0 / 0 | 0.071 / 0.274 | 61.277% / 0.000% |
| event-steady-a-fade | 12 | 86 / 12 | 74 / 4 | 3 / 1 | 10.621 / 0.543 | 70.132% / 0.000% |
| event-steady-a-fade | 38 | 15 / 12 | 1 / 5 | 0 / 0 | 0.209 / 0.378 | 63.515% / 0.000% |
| event-steady-a-rattle | 12 | 90 / 12 | 82 / 3 | 5 / 0 | 12.762 / 0.485 | 69.556% / 0.000% |
| event-steady-a-rattle | 38 | 30 / 12 | 0 / 2 | 0 / 0 | 0.181 / 0.314 | 68.343% / 0.000% |
| course-restart-a-plain | 12 | 63 / 9 | 0 / 0 | 0 / 0 | 1.769 / 0.105 | 73.570% / 0.000% |
| course-restart-a-plain | 38 | 5 / 3 | 0 / 0 | 0 / 0 | 0.027 / 0.009 | 61.963% / 0.000% |
| course-restart-a-label | 12 | 0 / 9 | 0 / 1 | 0 / 0 | 0.200 / 0.221 | 68.075% / 0.000% |
| course-restart-a-label | 38 | 0 / 4 | 0 / 1 | 0 / 0 | 0.019 / 0.022 | 63.309% / 0.000% |
| course-restart-a-fade | 12 | 29 / 7 | 1 / 1 | 0 / 0 | 1.214 / 0.147 | 71.056% / 0.000% |
| course-restart-a-fade | 38 | 7 / 3 | 0 / 0 | 0 / 0 | 0.035 / 0.045 | 74.024% / 0.000% |
| course-restart-a-rattle | 12 | 42 / 2 | 3 / 0 | 0 / 0 | 1.575 / 0.091 | 70.796% / 0.000% |
| course-restart-a-rattle | 38 | 4 / 6 | 0 / 1 | 0 / 0 | 0.027 / 0.070 | 76.717% / 0.000% |

### Sudden motor reversals

Seed 2543000, 12 sensors. At 3 s, reverse zero, one or two wires for 5 s. Each model uses the same surviving starts across modes. Added / avoided contacts compare with steady. A hold requires a stable second before contact. Late holds start at least 1 s after the switch. Regained counts holds after instability. Prior counts restrict recovery to holds present at the switch and then lost. Relaunch holds are separate.

| Model | Mode | Matched / starts | Contact | Added / avoided | Mean stable s | Late hold | Regained | Prior regained / lost | Relaunch hold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| course-flight-a-fade | steady | 88 / 96 | 11 | — | 2.966 | 55 | 39 | 21 / 33 | 0 |
| course-flight-a-fade | single | 88 / 96 | 88 | 77 / 0 | 0.150 | 0 | 0 | 0 / 42 | 0 |
| course-flight-a-fade | double | 88 / 96 | 88 | 77 / 0 | 0.109 | 0 | 0 | 0 / 42 | 0 |
| course-flight-a-rattle | steady | 89 / 96 | 7 | — | 2.629 | 51 | 30 | 11 / 20 | 0 |
| course-flight-a-rattle | single | 89 / 96 | 88 | 81 / 0 | 0.174 | 1 | 1 | 1 / 36 | 0 |
| course-flight-a-rattle | double | 89 / 96 | 89 | 82 / 0 | 0.105 | 0 | 0 | 0 / 36 | 0 |
| course-twin-a-fade | steady | 86 / 96 | 21 | — | 1.769 | 33 | 22 | 7 / 18 | 0 |
| course-twin-a-fade | single | 86 / 96 | 86 | 65 / 0 | 0.095 | 0 | 0 | 0 / 24 | 0 |
| course-twin-a-fade | double | 86 / 96 | 86 | 65 / 0 | 0.070 | 0 | 0 | 0 / 24 | 0 |
| course-twin-a-rattle | steady | 87 / 96 | 18 | — | 2.326 | 46 | 29 | 11 / 20 | 1 |
| course-twin-a-rattle | single | 87 / 96 | 87 | 69 / 0 | 0.137 | 0 | 0 | 0 / 31 | 0 |
| course-twin-a-rattle | double | 87 / 96 | 87 | 69 / 0 | 0.098 | 0 | 0 | 0 / 31 | 0 |
| copy-flip-a-plain | steady | 93 / 96 | 1 | — | 4.491 | 86 | 15 | 6 / 7 | 0 |
| copy-flip-a-plain | single | 93 / 96 | 27 | 26 / 0 | 1.741 | 40 | 39 | 35 / 70 | 0 |
| copy-flip-a-plain | double | 93 / 96 | 78 | 77 / 0 | 0.266 | 2 | 2 | 2 / 71 | 0 |
| copy-flip-a-copy | steady | 96 / 96 | 3 | — | 4.614 | 90 | 19 | 4 / 5 | 0 |
| copy-flip-a-copy | single | 96 / 96 | 45 | 43 / 1 | 0.583 | 11 | 11 | 10 / 59 | 0 |
| copy-flip-a-copy | double | 96 / 96 | 91 | 88 / 0 | 0.209 | 1 | 1 | 1 / 59 | 0 |
| copy-flip-a-soon | steady | 95 / 96 | 1 | — | 4.280 | 85 | 30 | 6 / 13 | 0 |
| copy-flip-a-soon | single | 95 / 96 | 63 | 62 / 0 | 0.722 | 13 | 13 | 11 / 46 | 0 |
| copy-flip-a-soon | double | 95 / 96 | 90 | 89 / 0 | 0.194 | 0 | 0 | 0 / 46 | 0 |
| copy-flip-a-both | steady | 96 / 96 | 3 | — | 4.247 | 86 | 29 | 5 / 7 | 0 |
| copy-flip-a-both | single | 96 / 96 | 58 | 55 / 0 | 0.703 | 15 | 15 | 14 / 50 | 0 |
| copy-flip-a-both | double | 96 / 96 | 92 | 89 / 0 | 0.187 | 1 | 1 | 1 / 50 | 0 |
| copy-steady-a-plain | steady | 96 / 96 | 0 | — | 4.658 | 93 | 38 | 9 / 11 | 0 |
| copy-steady-a-plain | single | 96 / 96 | 96 | 96 / 0 | 0.251 | 0 | 0 | 0 / 49 | 0 |
| copy-steady-a-plain | double | 96 / 96 | 96 | 96 / 0 | 0.160 | 0 | 0 | 0 / 49 | 0 |
| copy-steady-a-copy | steady | 96 / 96 | 0 | — | 4.506 | 89 | 25 | 4 / 5 | 0 |
| copy-steady-a-copy | single | 96 / 96 | 96 | 96 / 0 | 0.258 | 0 | 0 | 0 / 54 | 0 |
| copy-steady-a-copy | double | 96 / 96 | 96 | 96 / 0 | 0.190 | 0 | 0 | 0 / 54 | 0 |
| copy-steady-a-soon | steady | 96 / 96 | 0 | — | 4.731 | 94 | 20 | 5 / 5 | 0 |
| copy-steady-a-soon | single | 96 / 96 | 96 | 96 / 0 | 0.261 | 0 | 0 | 0 / 53 | 1 |
| copy-steady-a-soon | double | 96 / 96 | 96 | 96 / 0 | 0.182 | 0 | 0 | 0 / 53 | 0 |
| copy-steady-a-both | steady | 95 / 96 | 1 | — | 4.598 | 90 | 17 | 5 / 5 | 0 |
| copy-steady-a-both | single | 95 / 96 | 95 | 94 / 0 | 0.244 | 0 | 0 | 0 / 59 | 0 |
| copy-steady-a-both | double | 95 / 96 | 95 | 94 / 0 | 0.193 | 0 | 0 | 0 / 59 | 0 |
| event-reverse-a-plain | steady | 95 / 96 | 3 | — | 3.878 | 76 | 18 | 8 / 13 | 0 |
| event-reverse-a-plain | single | 95 / 96 | 53 | 50 / 0 | 0.903 | 18 | 18 | 16 / 64 | 0 |
| event-reverse-a-plain | double | 95 / 96 | 85 | 82 / 0 | 0.207 | 1 | 1 | 1 / 64 | 0 |
| event-reverse-a-mild | steady | 91 / 96 | 7 | — | 1.957 | 32 | 27 | 8 / 30 | 0 |
| event-reverse-a-mild | single | 91 / 96 | 91 | 84 / 0 | 0.139 | 0 | 0 | 0 / 30 | 0 |
| event-reverse-a-mild | double | 91 / 96 | 91 | 84 / 0 | 0.100 | 0 | 0 | 0 / 30 | 0 |
| event-reverse-a-fade | steady | 94 / 96 | 3 | — | 3.936 | 77 | 31 | 17 / 27 | 0 |
| event-reverse-a-fade | single | 94 / 96 | 92 | 89 / 0 | 0.221 | 0 | 0 | 0 / 61 | 0 |
| event-reverse-a-fade | double | 94 / 96 | 94 | 91 / 0 | 0.159 | 0 | 0 | 0 / 61 | 0 |
| event-reverse-a-rattle | steady | 96 / 96 | 11 | — | 3.455 | 68 | 29 | 17 / 26 | 0 |
| event-reverse-a-rattle | single | 96 / 96 | 93 | 82 / 0 | 0.188 | 0 | 0 | 0 / 54 | 0 |
| event-reverse-a-rattle | double | 96 / 96 | 96 | 85 / 0 | 0.141 | 0 | 0 | 0 / 54 | 0 |
| event-steady-a-plain | steady | 90 / 96 | 1 | — | 4.265 | 79 | 36 | 17 / 20 | 0 |
| event-steady-a-plain | single | 90 / 96 | 90 | 89 / 0 | 0.208 | 0 | 0 | 0 / 52 | 0 |
| event-steady-a-plain | double | 90 / 96 | 90 | 89 / 0 | 0.153 | 0 | 0 | 0 / 52 | 0 |
| event-steady-a-mild | steady | 92 / 96 | 8 | — | 1.235 | 7 | 10 | 1 / 14 | 0 |
| event-steady-a-mild | single | 92 / 96 | 92 | 84 / 0 | 0.095 | 0 | 0 | 0 / 14 | 0 |
| event-steady-a-mild | double | 92 / 96 | 92 | 84 / 0 | 0.067 | 0 | 0 | 0 / 14 | 0 |
| event-steady-a-fade | steady | 94 / 96 | 6 | — | 3.181 | 56 | 34 | 10 / 24 | 1 |
| event-steady-a-fade | single | 94 / 96 | 93 | 87 / 0 | 0.184 | 1 | 1 | 0 / 40 | 0 |
| event-steady-a-fade | double | 94 / 96 | 94 | 88 / 0 | 0.125 | 0 | 0 | 0 / 40 | 0 |
| event-steady-a-rattle | steady | 93 / 96 | 7 | — | 3.678 | 74 | 34 | 12 / 21 | 0 |
| event-steady-a-rattle | single | 93 / 96 | 92 | 85 / 0 | 0.265 | 1 | 1 | 0 / 51 | 0 |
| event-steady-a-rattle | double | 93 / 96 | 93 | 86 / 0 | 0.163 | 0 | 0 | 0 / 51 | 0 |
