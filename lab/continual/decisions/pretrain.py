"""An optional reward-free first phase on the same pair and menu batches."""

from ...transfer.model import SCALE
from ..attention import accelerated
from . import loss


def motion_only(examples):
    """Remove goal-related fields before creating any tensors. Leave the source available for post-training."""

    def motion_batch(packed, actions, target):
        history = packed.copy()
        delta = target.copy()
        split = actions.shape[-1] + target.shape[-1] - 1
        # The past begins with motor inputs and sensor differences.
        # The final frame holds the absolute sensors there instead.
        history[:, :-1, split:-1] = 0
        history[:, -1] = 0
        delta[..., -1] = 0
        return history, actions, delta

    return [(*motion_batch(*row[:3]), *motion_batch(*row[3:])) for row in examples]


def error(weights, batch, mode):
    packed, actions, delta = batch
    _, _, _, prediction = accelerated.forecast_commands(weights, packed, actions, delta.shape[-1] - 1, mode)
    measured = delta[..., :-1].cumsum(dim=2).reshape_as(prediction)
    return loss._motion(prediction - measured / SCALE)


class PhysicsTrainer(loss.Trainer):
    """Learn only the two displacements. The reward estimator receives no gradients."""

    def prepare(self, examples, schedule, **kwargs):
        super().prepare(motion_only(examples), schedule, **kwargs)

    def batch_loss(self, layout):
        pairs, menus = self.batches(layout)
        weights = self.weights()
        n = pairs[1].shape[0] * pairs[1].shape[1]
        m = menus[1].shape[0] * menus[1].shape[1]
        return (n * error(weights, pairs, self.mode) + m * error(weights, menus, self.mode)) / (n + m)
