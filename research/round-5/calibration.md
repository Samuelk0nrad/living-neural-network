# Offline rate calibration

Fit an update rate from generated pretraining episodes before deployment. For each episode, use its first half as support and its later half as query. Histories remain forward ordered, and no transition row appears on both sides. A one step support update is simulated from the trained model, then query loss supplies the rate signal.

For support gradient g, the cold first Adam direction is d = g / (abs(g) + 1e-8 / sqrt(1 - 0.999)), elementwise, after bias correction. The simulated weights are W' = W - alpha d. The first order derivative is d L_query / d log(alpha) = - alpha times the inner product of q and d. `fit_rates` follows this direction in bounded log-rate space. The tensor method fits one value per weight tensor. The scalar method ties all values and uses the same episodes and search steps.

The fit samples up to 64 generated episodes with the supplied seed, starts every rate at 1e-4 and performs 24 normalized log-rate steps. Rates are bounded from 1e-6 to 1e-2. At deployment, `Calibrated` uses Adam-normalized gradients with each fitted rate and the latest 32 compatible observed transitions. It sees only actual observations, commands and changes.

This is a first order approximation. It does not differentiate the support direction through model curvature, tune later Adam moments offline, or represent episode identity. The split is fixed by sequence position and the calibration objective may not match closed-loop control. Offline generated data must remain separate from any held-out or exam data.
