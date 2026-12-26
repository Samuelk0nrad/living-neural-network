"""Round 12 training schedule. Also used for offline provenance checks."""

from dataclasses import dataclass

REPRICE = ("paired_prices", "price_difference", "changing_price")
MEASURED = ("paired", "local_value", "weighted_value", *REPRICE)
# Train the same outputs on a longer horizon or a different reward reference.
# All four cases use the full-rate clock without a request decision.
EFFECTS = {"outcome": (1, False), "later_outcome": (4, False), "later_effect": (4, True), "effect": (1, True)}
# Same action and value targets, changing only the cost of sensory forecast errors.
SENSITIVITY = {"sensitive_outcome": "own", "sensitive_effect": "own", "exchanged_effect": "other"}
EFFECTS.update({k: (4, k != "sensitive_outcome") for k in SENSITIVITY})
# Every guidance variant uses the same centered four-event return.
GUIDANCE = ("amplify", "slope", "own_slope", "real_slope", "crossed_slope")
# Additional private calls use the same weights. In the matched control
# the current candidate only enters the second call.
COUPLING = {
    f"{mode}_{loss}": (mode, loss) for loss in ("amplify", "slope", "own_slope") for mode in ("prepare", "joint")
}
COUPLING.update({f"local_{loss}": ("local", loss) for loss in ("amplify", "slope", "own_slope")})
PILOT_COUPLING = tuple(COUPLING)
COUPLING["joint_crossed_slope"] = ("joint", "crossed_slope")
COUPLING["joint_effect"] = ("joint", "later_effect")
GAP_LOSSES = ("amplify", "order", "strong")
for key in ("order", "strong"):
    COUPLING[key] = ("single", key)
    COUPLING["joint_" + key] = ("joint", key)
for key, weighting in (("joint_focus", "own"), ("joint_exchange", "other")):
    COUPLING[key] = ("joint", "amplify")
    SENSITIVITY[key] = weighting
# A private training replay can teach the recurrent state what information
# to retain. The same clock, commands and predictions are used in each pair.
HISTORY = {
    "history_effect": "later_effect",
    "history_joint_effect": "joint_effect",
    "history_joint_slope": "joint_slope",
    "history_joint_own_slope": "joint_own_slope",
    "history_joint_crossed_slope": "joint_crossed_slope",
    **{
        f"history_{k}": k
        for k in ("amplify", "joint_amplify", "joint_order", "joint_strong", "joint_focus", "joint_exchange")
    },
}
COUPLING.update({name: COUPLING.get(base, ("single", base)) for name, base in HISTORY.items()})
SENSITIVITY.update({name: SENSITIVITY[k] for name, k in HISTORY.items() if k in SENSITIVITY})
# The controller is unchanged. These variants only affect private teaching
# examples, their weight and the destination of the teaching signal.
CORRECTIONS = {
    f"{reach}_{teacher}": (reach, teacher)
    for reach in ("broad", "near", "rescaled")
    for teacher in ("base", "real", "self", "crossed")
}
COUPLING.update(dict.fromkeys(CORRECTIONS, ("single", "amplify")))
INTERVENTIONS = {**EFFECTS, **dict.fromkeys((*GUIDANCE, *COUPLING), (4, True))}
# These four experiments keep both clocks at full rate. They differ
# only in the spare work available after each command and its teaching.
BETWEEN = {
    "vary": "motor_only",
    "vary_effects": "joint_amplify",
    "hold": "motor_only",
    "hold_effects": "joint_amplify",
}
FULL_RATE = (*INTERVENTIONS, "motor_only", *BETWEEN)
# (randomly shortened opportunities, price per extra update at full quote)
STAMP = ("marked", "marked_limited")
CLOCK_FEATURE = (*STAMP, "damped", "damped_limited")
SPARE = {
    "available": (False, 0.0),
    "metered": (False, 0.01),
    "interrupted": (True, 0.0),
    "limited": (True, 0.01),
    **{k: (k.endswith("_limited"), 0.01) for k in CLOCK_FEATURE},
}
# A separate training comparison uses Metered's interface and environment,
# keeping the earlier private-timing cohort and its controls closed.
DEPTH_CREDIT = ("depth_return", "depth_exchange")
# Training boundaries affect the backward pass only. The physical visit
# and all recurrent state continue through each boundary.
CREDIT_WINDOWS = {"chunk64": 64}
ONLINE = ("online", *MEASURED, *FULL_RATE, *SPARE, *DEPTH_CREDIT, *CREDIT_WINDOWS)
RETURN_SPANS = {"brief": 1, "distant": 8, "conditioned": 1, "conditional_return": 8}
CONDITIONED = ("conditioned", "conditional_return")
PACKETS = ("packets", "packets_latent")
VOLATILITY = (14, 15)
MESSAGES = {"affine": 16, "sparse": 17, "varied": 18}
UTILITY = (10, 11, 12, 13, *VOLATILITY)
HORIZONS = ("horizon", "coverage", "relative", *RETURN_SPANS)
GROUNDED = ("prefix", "continuous", *HORIZONS, *PACKETS)
FUTURES = ("future", "anchored", "isolated", *GROUNDED)
TIME_FEATURE = ("anchored", "isolated", *GROUNDED, *CLOCK_FEATURE)


@dataclass(frozen=True)
class Recipe:
    seed: int = 1200
    width: int = 32
    batch: int = 256
    steps: int = 40
    sensors: int = 4
    motors: int = 2
    updates: int = 2048
    pretrain: int = 0
    auxiliary: float = 0
    variety: int = 0
    depth: int = 1
    lr: float = 0.003
    bound: float = 0.0
    layouts: str = ""
    stream: int = 0
    attention: int = 0  # 0 mean, 1 shared attention, 2 separate vote and memory attention
    change: float = 0.0
    clock: str = "fixed"
    cost: float = 0.02
    replay: int = 0
    compare: int = 0
    fork: int = 4
    wait: float = 0.0
    reuse: int = 0
    local: int = 0
    fast: float = 0.0
    availability: float = 0.8

    def shapes(self):
        sizes = (
            tuple(tuple(map(int, item.split("x"))) for item in self.layouts.split(","))
            if self.layouts
            else ((self.sensors, self.motors),)
        )
        if (
            min(self.steps, self.batch, self.width, self.depth, self.updates) < 1
            or self.attention not in (0, 1, 2)
            or self.pretrain < 0
            or self.clock not in {"fixed", "random", "learned", "forked", *ONLINE, "paths", "detached", *FUTURES}
            or self.cost < 0
            or self.clock in FUTURES
            and (
                self.depth < 2
                or self.depth > self.steps
                or self.fork < 1
                or self.fast != 1
                or self.wait
                or not self.attention
                or self.variety not in (2, 4)
                or self.steps % 2
                or not 0 <= self.availability <= 1
                or self.auxiliary
                and not self.local
            )
            or self.clock in ("paths", "detached")
            and (
                self.depth < 2
                or self.fork < 1
                or self.fast
                or self.wait
                or not self.attention
                or self.variety not in (2, 4)
                or self.auxiliary
                and not self.local
            )
            or self.clock in HORIZONS
            and (self.depth not in (3, 4) or self.steps < 4)
            or self.clock in PACKETS
            and (
                self.depth != 4
                or self.fork not in (1, 3)
                or not self.auxiliary
                or self.variety != 4
                or self.availability != 1.0
            )
            or self.clock in RETURN_SPANS
            and (
                self.steps < 4 + max(RETURN_SPANS.values()) - 1
                or self.depth != 4
                or not self.auxiliary
                or self.fork < 2
            )
            or self.clock in MEASURED
            and not 1 <= self.fork <= self.steps // 2
            or self.clock in (*SPARE, *DEPTH_CREDIT)
            and (
                self.availability != 1.0
                or self.steps % 8
                or self.auxiliary
                or self.pretrain
                or self.cost != SPARE["metered" if self.clock in DEPTH_CREDIT else self.clock][1]
                or self.clock in DEPTH_CREDIT
                and self.batch % 2
                or self.variety != 4
            )
            or self.clock in FULL_RATE
            and (
                self.variety not in (4, 10, 12)
                or self.local != 4
                or self.availability != 1.0
                or (self.auxiliary <= 0 if BETWEEN.get(self.clock, self.clock) != "motor_only" else self.auxiliary != 0)
                or not self.compare
                or self.cost
                or self.steps % 8
                or self.pretrain
                or (
                    HISTORY.get(self.clock, self.clock) in ("crossed_slope", "joint_crossed_slope")
                    or SENSITIVITY.get(self.clock) == "other"
                    or CORRECTIONS.get(self.clock, (None, None))[1] == "crossed"
                )
                and self.batch < 2
            )
            or self.clock in CREDIT_WINDOWS
            and (self.steps <= CREDIT_WINDOWS[self.clock] or self.steps % CREDIT_WINDOWS[self.clock] or self.pretrain)
            or self.clock in ONLINE
            and (
                self.steps % 2
                or self.depth != 2
                or self.fast != 1
                or not 0 <= self.availability <= 1
                or self.variety in (5, 6)
                or self.wait
                or self.auxiliary
                and not self.local
            )
            or self.clock == "forked"
            and (self.depth != 2 or not 1 <= self.fork <= self.steps)
            or self.wait < 0
            or self.wait * (self.depth - 1) > 1
            or self.reuse < 0
            or self.reuse
            and (self.stream == 0 or self.reuse % len(sizes))
            or self.local < 0
            or self.local
            and not self.replay
            or not 0 <= self.fast <= 1
            or self.variety not in range(19)
            or self.variety in MESSAGES.values()
            and (self.clock != "online" or self.pretrain or self.steps < 10)
            or self.fast
            and self.variety < 2
            or self.variety in UTILITY
            and (self.clock not in ("online", *FULL_RATE) or self.pretrain)
            or self.bound < 0
            or self.auxiliary < 0
            or self.lr <= 0
            or any(len(s) != 2 or min(s) < 1 for s in sizes)
            or self.variety in (8, 9)
            and (self.clock not in ONLINE or self.pretrain or len(sizes) % 2 or any(s[0] < 2 for s in sizes[1::2]))
            or any(s[0] > 8 for s in (sizes[::2] if self.variety in (8, 9) else sizes))
        ):
            raise ValueError("Invalid training recipe or layout")
        return sizes

    def batches(self):
        """A mixed curriculum varies *experience* only. The model never sees an index."""
        shapes = self.shapes()
        if self.variety in (8, 9):
            return tuple((*s, 4 if j % 2 == 0 else self.variety) for j, s in enumerate(shapes))
        if self.variety != 7:
            return tuple((*s, self.variety) for s in shapes)
        # Every layout gets both distributions. Keep co-prime periods for the
        # six-slot curriculum, with two cue batches per five updates.
        blend = (4, 6, 4, 6, 4)
        return tuple(
            (*s, blend[(j + j // len(shapes)) % len(blend)] if len(shapes) % 5 == 0 else blend[j % len(blend)])
            for j, s in enumerate(shapes * len(blend))
        )
