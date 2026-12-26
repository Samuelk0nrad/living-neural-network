"""Training definition. Every port pair and every call share these two affine maps."""

import torch
from torch import nn

INPUTS = 8
OUTPUTS = 8


class _SplitReadout(nn.Linear):
    """Keep the original eight outputs. Only the memory pool uses the extra weight."""

    def __init__(self, width):
        super().__init__(width, OUTPUTS)
        # Copy the vote row without consuming any extra random draws. A shared
        # scalar bias would cancel in the softmax, so there is no ninth bias.
        weight = self.weight.detach()
        self.weight = nn.Parameter(torch.cat((weight, weight[-1:])))

    def forward(self, state):
        return torch.nn.functional.linear(state, self.weight[:OUTPUTS], self.bias)


class Loop(nn.Module):
    """The state is [life, sensor, motor, feature]. No port indices or body embeddings."""

    def __init__(self, width, *, attention=False, change=0.0, time_feature=False):
        super().__init__()
        if type(attention) not in (int, bool) or attention not in (0, 1, 2):
            raise ValueError("Choose mean, shared attention or separate attention")
        self.width = width
        self.attention = attention
        self.change = change
        self.time_feature = time_feature
        self.mix = nn.Linear(3 * width + INPUTS + int(time_feature), 2 * width)
        self.read = _SplitReadout(width) if attention == 2 else nn.Linear(width, OUTPUTS)
        if time_feature:
            # The added coordinate is 1 when no physical time passed. Start
            # internal writes small. Both halves of this column can change.
            with torch.no_grad():
                self.mix.weight[:width, -1].zero_()
                self.mix.weight[width:, -1].fill_(-2.0)

    def start(self, x, u):
        return x.new_zeros((len(x), x.shape[1], u.shape[1], self.width))

    def _attention_logits(self, h):
        return torch.nn.functional.linear(h, self.read.weight[-1:])

    def forward(self, h, x, dx, reward, dr, u, noise, elapsed, price, *, motor_pool=None):
        # The second and third summaries communicate along each wire. All
        # permutations commute with the cell when the noise follows its wire.
        if self.change:
            dx, dr = (dx * self.change).asinh() * 0.1, (dr * self.change).asinh() * 0.1
        s = torch.stack((x, dx * 5), -1).unsqueeze(2)
        m = torch.stack((u, noise), -1)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        if reward.ndim == 3:
            shared = torch.cat((reward, dr * 5, elapsed.expand_as(reward), price[:, None].expand_as(reward)), -1)[
                :, :, None
            ]
        else:
            shared = torch.cat((reward, dr * 5, elapsed, price), 1)[:, None, None]
        if self.time_feature:
            shared = torch.cat((shared, (shared[..., 2:3] == 0).to(h.dtype)), -1)
        shape = h.shape[:3]
        if self.attention:
            # The last weight row pools memory. Row 7 always weights motor votes.
            logits = self._attention_logits(h)
            over_sensors = (h * logits.softmax(1)).sum(1, keepdim=True)
        else:
            over_sensors = h.mean(1, keepdim=True)
        packet = torch.cat(
            (
                h,
                over_sensors.expand_as(h),
                (h.mean(2, keepdim=True) if motor_pool is None else motor_pool).expand_as(h),
                s.expand(*shape, -1),
                m.expand(*shape, -1),
                shared.expand(*shape, -1),
            ),
            -1,
        )
        feature, update = self.mix(packet).chunk(2, dim=-1)
        state = torch.lerp(h, feature.tanh(), update.sigmoid())
        out = self.read(state)
        return state, out

    def motor(self, out):
        if self.attention:
            return (out[..., 0] * out[..., 7].softmax(1)).sum(1).tanh()
        return out[..., 0].mean(1).tanh()
