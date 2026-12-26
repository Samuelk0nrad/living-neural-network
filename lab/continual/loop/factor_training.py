"""Optional training arithmetic for the existing packed controller."""

import torch

from .pulse import Packed


class Factored(Packed):
    """Project shared inputs once per wire. Inherited unpack still returns an ordinary Loop."""

    def forward(self, h, x, dx, reward, dr, u, noise, elapsed, price, *, motor_pool=None):
        # Conditional summaries and sensor-specific packets can have different sharing axes.
        if (
            not self.training
            or not torch.is_grad_enabled()
            or motor_pool is not None
            or x.shape != h.shape[:2]
            or reward.shape != (len(h), 1)
            or u.shape != (len(h), h.shape[2])
        ):
            return super().forward(h, x, dx, reward, dr, u, noise, elapsed, price, motor_pool=motor_pool)

        if self.change:
            dx, dr = (dx * self.change).asinh() * 0.1, (dr * self.change).asinh() * 0.1
        context = torch.cat((reward, dr * 5, elapsed, price), 1)
        if self.time_feature:
            context = torch.cat((context, (elapsed == 0).to(h.dtype)), 1)
        if self.attention:
            pooled = (h * self._attention_logits(h).softmax(1)).sum(1)
        else:
            pooled = h.mean(1)
        sensor = torch.cat((h.mean(2), x[..., None], (dx * 5)[..., None]), -1)
        motor = torch.cat((u[..., None], noise[..., None], context[:, None].expand(-1, u.shape[1], -1)), -1)

        # Contiguous column ranges in Loop's packet order. All four are views of
        # the live parameter, including after optimizer steps and during graph replay.
        d = self.width
        state_w, pool_w, sensor_w, motor_w = self.mix_weight.split((d, d, d + 2, motor.shape[-1]), -1)
        per_motor = self._project(pooled, pool_w) + self._project(motor, motor_w, self.mix_bias)
        per_sensor = self._project(sensor, sensor_w)
        mixed = per_motor[:, None] + per_sensor[:, :, None]
        mixed.add_(self._project(h, state_w))
        feature, update = mixed.chunk(2, dim=-1)
        state = torch.lerp(h, feature.tanh(), update.sigmoid())
        return state, self.read(state)
