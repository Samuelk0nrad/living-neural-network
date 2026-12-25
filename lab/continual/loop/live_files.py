"""Closed list of Round 12 live controllers. No training runtime or lookup tables."""

import numpy as np

from .. import file_trials, latency_check, timing_check
from .imagine import PathStream
from .policy import Stream
from .policy import load as weights
from .rhythm import Rhythm

# The first fit is chosen before measuring the cohort.
INIT = 1240
DIGESTS = {
    "changes": "c6531eb378b364af86a9ae159a908ae50c6058801c730f9d659ae9c529999d5a",
    "long_changes": "87a03a595f5a3b8073ac8a650a6f61dd7b1a2fcc44f0cfd4507e4a49daee501c",
    "long_together": "db69a892ddf6de6aac87825f7331bf8cccc39b774cb71bfbf3907f2074918b86",
    "lag": "9245aeead4902280b3b2eaad2feac7bb4330d0aafa25aabdaf4b7f913ec6daf2",
    "focus": "df45e5be99bf8b8db68fe7e06041592cd7413cf43d586c6b2c318b8177afb726",
    "extended": "2344b194381f056defd7445d4af08b7e8396dee48e9dee755425df35d98a794a",
    "preserve": "be99dac94d2135fefeeda51e915c1e386a2e83f7feb28eccf773cdc2f7b0d23c",
    "varied": "6c23326fcf2fbc6c069a384265d3da604fab11030f62ff5e60676ac5a363bf0a",
    "long_run": "64d2fda79760ff3816e599627ea25d918bdc04279d01c15e6a92e5df32afedaa",
    "long_changing": "a5338b9754b1479adf0624921b1346ba6a72af4cb0b1683b6f3a2ee1ca97b37a",
    "long": "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345",
    "long_mixed": "b1653e391817b3e8c62aed1f51d3b316ec566592aca68ebca02685b5e2348371",
    "metered": "e5f5f986cfbba6772dc95a0f9fd33651ade240cc1f02f4da94be848fcff99f30",
    "allocation": "06bb0469a06654a2b404c7abeebf4f12a58b3dbd6ed67eac35891ab10ff1199a",
    "base": "b81924e4546f4c632a22fce7ce2fa0eaf31424098a1612a0c61558e9ccc71a5b",
    "single": "e951187f2745fe5788de0875f95223398b4491c8a6f7f201899c91588194ed91",
    "stream": "54d7866511a41787cec04562b9fcc4a8ccc761aa2f6b2b10ef9463a3cd2d29a0",
    "physics": "f674d50b526fb3af0d8fc1f4763ec1eef89832005310e09a684b86a3cc729586",
    "post-direct": "3bdce36a7eff2da2649e070d2d2a65cd192336ac4b85c60243d2255c49d3c9b1",
    "post-physics": "35ccc6213ba3a3320cdbd1372d4a1f7721a419ef4652c95484ebcec8ec2342c8",
    "ae": "05bd5601600bd0e72acf319c84b31e0c9d85a02a3473935c32a598d0f144cc69",
    "af": "b6f94cb11981614acf7ed2b1a2c481f75ca0a0d5238560e3c4fd8da2c017236e",
    "ag": "4b4d8babaabc8c9985e223ed28ed198b81bb1d4b659d5be7ac085932d48584fd",
}


# The separate goal experiment has twelve fresh parents. Use the first one
# and all four continuations on native bodies and generated reward reversals.
FIRST_GOAL = 201260
GOAL_DIGESTS = {
    "parent": "34a57e660e6b890bd63ec4a94d45ee2a2742702cc5aec4aa0e520804645778b4",
    "visible": "67846c805a9e2bdb0d033bb7aceeb25c9c933b27510d03bd7f8f89abd2643468",
    "fixed": "c884105e54b95bdbffc9808857869589875470c55f50c8c027eafd856c792559",
    "changing": "d67b39eb9d25cb831f2e1a6f10c9ce1ff0850a74d1ac455070e0ca24dc8e3bf8",
    "mixed": "efa01919b24f2580e7a18fde76be26aa01ac8cbbe8e89d36b72483051d13c4bb",
}


def entry(label, case, reference, text, *, full=False, goal=None):
    seed = INIT if goal is None else FIRST_GOAL
    suffix = "-8192" if case == "physics" else ""
    return {
        "label": f"{label} · {seed}",
        "case": case,
        "seed": seed,
        "file": f"models/{case}-{seed}{suffix}.npz",
        "sha256": DIGESTS[case] if goal is None else GOAL_DIGESTS[goal],
        "description": f"Experimental · training seed {seed}. {text}",
        "report": "live.md",
        "parameters": 101640,
        "group": "Round 12 · One recurrent network" if goal is None else "Round 12 · Goal training",
        "reference": reference,
        "adaptive": False,
        "full": full,
        "online": goal is not None or case in ("stream", "allocation") or case.startswith("post-"),
    }


def pilot(label, case, reference, text, *, extra=2):
    projected = case in ("af", "ag")
    return {
        "label": f"{label} · 1200",
        "case": case,
        "seed": 1200,
        "file": f"development/pilot-{case}/step-3072.npz",
        "sha256": DIGESTS[case],
        "description": "Development pilot · single training seed 1200. " + text,
        "report": "live.md",
        "parameters": 101896 if projected else 101640,
        "group": "Round 12 · Development pilots",
        "reference": reference,
        "adaptive": False,
        "full": False,
        "online": True,
        "paths": projected,
        "continuous": case == "ag",
        "extra": extra,
    }


def metered(label, reference, text, limit):
    """Run one frozen controller with its private writes enabled or disabled."""
    spec = entry(label, "metered", reference, text, full=True)
    return dict(spec, file=f"private-timing/models/metered-{INIT}.npz", online=True, private=limit)


def extended(label, name, reference, text):
    spec = entry(label, name, reference, text, full=True)
    file = {
        "long": "capacity/models/longer-1240-online.npz",
        "long_mixed": "duration/models/long_mixed-1240.npz",
        "long_changing": "frequency/models/long_changing-1240.npz",
    }[name]
    return dict(spec, file=file, group="Round 12 · Longer training", online=True, duration=name)


def physical(label, name, reference, text):
    spec = entry(label, name, reference, text, full=True)
    root = "coverage" if name in ("lag", "focus") else "refinement"
    if name == "long_run":
        root = "batch-scale"
    return dict(
        spec, file=f"{root}/models/{name}-{INIT}.npz", group="Round 12 · Physical practice", online=True, physical=name
    )


def action_practice(label, name, reference, text):
    spec = entry(label, name, reference, text, full=True)
    series = "combined" if name == "changes" else "scaled"
    return dict(
        spec,
        file=f"consequences/{series}/models/{name}-{INIT}.npz",
        group="Round 12 · Learning from alternatives",
        online=True,
        consequence=name,
    )


SPECS = {
    "r12-joint": entry(
        "Physics + live practice",
        "post-physics",
        "r10-rank",
        "The same network learned physics, then practiced goals and 40 ms corrections. It gets every available update.",
        full=True,
    ),
    "r12-budget": entry(
        "Physics + learned timing",
        "post-physics",
        "r12-joint",
        "Identical weights to Physics + live practice. Now the network requests its own intermediate updates.",
    ),
    "r12-value": entry(
        "Value of a reading",
        "allocation",
        "r12-budget",
        "The same physics training, with extra practice estimating what a fresh reading adds. Both models request updates.",
    ),
    "r12-private": metered(
        "Between readings",
        "r12-skip",
        "The network can update its memory up to twice between readings. Each motor command stays in force for 40 ms.",
        2,
    ),
    "r12-skip": metered(
        "No extra updates",
        "r12-private",
        "The same weights and the same 40 ms readings as Between readings. No extra memory updates are allowed.",
        0,
    ),
    "r12-practiced": entry(
        "Direct + live practice",
        "post-direct",
        "r12-joint",
        "The same goal practice and 40 ms corrections without the initial prediction stage. It gets every available update.",
        full=True,
    ),
    "r12-stream": entry(
        "Stream",
        "stream",
        "r10-rank",
        "The same network can update its command after another 40 ms of movement. It learns how often to ask for this update.",
    ),
    "r12-full": entry(
        "Full rate",
        "stream",
        "r12-stream",
        "Exactly the Stream weights. The simulator grants every update, so the model reads the sensors every 40 ms.",
        full=True,
    ),
    "r12-single": entry(
        "Single pass",
        "single",
        "r10-rank",
        "One 80 ms update directly controls all motors. Trained on changing mechanics, distractors and brief losses of visibility.",
    ),
    "r12-physics": entry(
        "Physics first",
        "physics",
        "r12-base",
        "The same goal practice as Direct training after learning to predict movement under random commands. One update every 80 ms.",
    ),
    "r12-base": entry(
        "Direct training",
        "base",
        "r12-single",
        "One 80 ms update. This is the first goal training stage before adding the broader mix of mechanics.",
    ),
    "r12-parent": entry(
        "Before goal variation",
        "post-physics",
        "r10-rank",
        "This is the common starting model before any of the four continuations.",
        full=True,
        goal="parent",
    ),
    "r12-visible": entry(
        "Visible goals",
        "utility-visible",
        "r12-parent",
        "More practice in worlds where approaching the visible goal always pays.",
        full=True,
        goal="visible",
    ),
    "r12-fixed": entry(
        "Hidden goal",
        "utility-fixed",
        "r12-visible",
        "In 60% of training lives a hidden offset changes the best position. It stays fixed for that life.",
        full=True,
        goal="fixed",
    ),
    "r12-changing": entry(
        "Changing hidden goal",
        "utility-changing",
        "r12-visible",
        "In 60% of training lives a hidden offset changes the best position, then changes again.",
        full=True,
        goal="changing",
    ),
    "r12-mixed": entry(
        "Occasional hidden goals",
        "utility-mixed",
        "r12-changing",
        "In 20% of training lives a hidden offset changes the best position, then changes again.",
        full=True,
        goal="mixed",
    ),
    "r12-long": extended(
        "Longer training",
        "long",
        "r12-joint",
        "Four times the physics, goal and online practice with exactly the same network size.",
    ),
    "r12-long-mixed": extended(
        "Longer training + 20% changes",
        "long_mixed",
        "r12-long",
        "The same longer-trained parent then practiced in worlds where one in five lives included a hidden change of goal.",
    ),
    "r12-long-changing": extended(
        "Longer training + 60% changes",
        "long_changing",
        "r12-long-mixed",
        "Same longer-trained parent and practice budget. Three in five lives included a hidden change of goal.",
    ),
    "r12-changes-short": action_practice(
        "Changes · 3,072 updates",
        "changes",
        "r12-joint",
        "The original physics and practice model received 3,072 further updates on changing goals.",
    ),
    "r12-changes-long": action_practice(
        "Changes · 12,288 updates",
        "long_changes",
        "r12-changes-short",
        "The same starting model had four times as much practice with changing goals. Only the final stage grew.",
    ),
    "r12-action-long": action_practice(
        "Together · 12,288 updates",
        "long_together",
        "r12-changes-long",
        "The network also learned from alternative actions during training. It sends its own continuous commands here.",
    ),
    "r12-lag": physical(
        "Lag · mixed practice",
        "lag",
        "r12-long-changing",
        "Half the practice uses coupled force and torque with varying motor delays. Compare with the same model before this practice.",
    ),
    "r12-focus": physical(
        "Focus · flight only",
        "focus",
        "r12-lag",
        "Every practice batch uses the new flight mechanics. Try the tray or a changing goal to check what it lost.",
    ),
    "r12-extended": physical(
        "Extended · 4,096 updates",
        "extended",
        "r12-lag",
        "A lower learning rate and four times the practice. Lag uses the original rate and 1,024 updates.",
    ),
    "r12-preserve": physical(
        "Preserve · rehearse earlier commands",
        "preserve",
        "r12-extended",
        "Both networks had 4,096 updates. Only Preserve learned from the parent’s commands on familiar worlds.",
    ),
    "r12-varied": physical(
        "Varied · more mechanisms",
        "varied",
        "r12-preserve",
        "Half of the flight groups gave way to a sideways drive or a hanging load. The same network still handles all bodies.",
    ),
    "r12-flight-long": physical(
        "Flight practice · 16,384 updates",
        "long_run",
        "r12-extended",
        "Four times the practice of Extended. Both began from the same parent. This is the original discovery file.",
    ),
    "r12-measured": pilot(
        "Practice when to update",
        "ae",
        "r12-budget",
        "The network learned from paired trials with and without a fresh reading. The reference uses another training seed.",
    ),
    "r12-prefix": pilot(
        "Project after the first command",
        "af",
        "r12-measured",
        "Three paths share the first command. Each may predict ahead until the next real packet at 40 ms.",
    ),
    "r12-ongoing": pilot(
        "Project after both commands",
        "ag",
        "r12-no-extra",
        "Three paths in one network can continue after each command. Extra computation has no guaranteed benefit.",
    ),
    "r12-no-extra": pilot(
        "Projections disabled",
        "ag",
        "r12-ongoing",
        "Identical weights and real readings to Project after both commands. Every speculative update is disabled.",
        extra=0,
    ),
}


def load(key, folder):
    spec = SPECS[key]
    path = folder / spec["file"]
    if file_trials.fingerprint(path) != spec["sha256"]:
        raise ValueError(f"Different Round 12 checkpoint for {key}")
    net, meta = weights(path)
    if net.count != spec["parameters"] or meta["recipe"]["seed"] != spec["seed"]:
        raise ValueError("Unexpected recurrent checkpoint")
    return net


class Live:
    """Issue real commands on a continuous 20 ms simulator clock."""

    def __init__(self, key, net, seed):
        self.model, self.seed = net, seed
        self.online = SPECS[key]["online"]
        self.full = SPECS[key]["full"]
        self.spec = SPECS[key]
        self.paths = bool(self.spec.get("paths"))
        self.private = self.spec.get("private")
        if self.private is not None:
            from .spare import CLOCK

            self.writes = np.random.default_rng([seed, CLOCK])
        self.agent = None
        self.queue = None

    def connect(self, inputs, motors):
        # The watch transport counts feedback as its final scalar.
        if self.agent is None:
            args = self.model, inputs - 1, motors, [self.seed]
            if self.paths:
                self.driver = PathStream(*args, extra=self.spec["extra"], continuous=self.spec["continuous"])
                self.agent = self.driver.agent
            elif self.online:
                self.driver = Rhythm(*args)
                self.agent = self.driver.agent
            else:
                self.agent = Stream(*args)
        copies = self.agent.paths if self.paths else 1
        if self.agent.h.shape[1:3] != ((inputs - 1) * copies, motors):
            raise ValueError("This live trial uses a fixed body")

    def move(self, body, action, on_tick):
        if not isinstance(body, timing_check.Delay):
            return body.step(action, ticks=2, on_tick=on_tick)
        # Keep the actual signed input of every pending tick. At 60 ms
        # delay the queue spans two different 40 ms motor commands.
        if self.queue is None:
            self.queue = [body.pending.copy() for _ in range(body.delay)]
        inputs = []
        for _ in range(2):
            delayed = not isinstance(body, latency_check.Onset) or body.active
            self.queue.append(action.copy())
            old = self.queue.pop(0)
            inputs.append(old if delayed else action)
            if isinstance(body, latency_check.Onset):
                body.elapsed += 1
        body.pending = action.copy()
        if np.array_equal(*inputs):
            return body.body.step(inputs[0], ticks=2, on_tick=on_tick)
        return sum(body.body.step(u, ticks=1, on_tick=on_tick) for u in inputs) * 0.5

    def advance(self, body, before, reverse, on_tick):
        x, r = before[None, :-1], before[-1:]

        def signed(u):
            return -u[0] if reverse else u[0]

        record = {"direct": True, "readings": x[0].tolist(), "count": 0, "chosen": None, "explore": False}
        if self.online:
            d = self.driver
            first = d.start(x, r) if self.paths else d.start(x, r, requests=[True] if self.full else None)
            early = self.move(body, signed(first), on_tick)
            if self.private is not None:
                from .spare import MAX_CAP, write

                # Consume the same full tape even when an opportunity is
                # denied. A silent update can affect only subsequent commands.
                tape = self.writes.random((2, MAX_CAP, 1))[:, : self.private]
                before_reading = write(self.agent, tape[0])
            command = d.middle(body.observation[None], [early])
            late = self.move(body, signed(command), on_tick)
            if self.private is not None:
                after_reading = write(self.agent, tape[1])
            mean, next_reward = d.complete(np.array([late]))
            score, feedback = float(mean[0]), float(next_reward[0])
            record.update(
                firstAction=first[0].tolist(),
                firstReward=float(early),
                fullRate=self.full,
            )
            if "consequence" in self.spec:
                # The two recipes no longer supervise comparable 40 ms predictions.
                record["commandChange"] = float(np.mean(np.abs(command[0] - first[0])))
            elif self.private is None:
                record.update(prediction=float(d.predicted[0]), winChance=float(d.win[0]))
            if self.paths:
                record.update(
                    pathBefore=d.before[0].tolist(),
                    pathAfter=d.after[0].tolist(),
                    pathPredictions=d.estimates[0].tolist(),
                    maxDepth=d.extra,
                    continuous=d.continuous,
                )
            elif self.private is not None:
                # Return-only continuation. No fresh supervision of the
                # auxiliary readouts, so the viewer reports actual work.
                record.update(privateCalls=[int(before_reading[0]), int(after_reading[0])], privateLimit=self.private)
            elif "consequence" not in self.spec:
                record["requestChance"] = float(d.probability[0])
        else:
            command = self.agent.step(x, r)
            score = feedback = float(body.step(signed(command), ticks=4, on_tick=on_tick))
        record.update(action=command[0].tolist(), reward=score, calls=int(self.agent.calls[0]))
        return record, feedback
