"""First order cross entropy for a frozen linear output projection."""

import torch
from torch.nn import functional as F


class _Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, target, tile):
        ctx.save_for_backward(x, weight, target)
        ctx.tile = tile
        projected = F.linear(x, weight)
        return torch.cat(
            [
                F.cross_entropy(z.float(), y, reduction="none")
                for z, y in zip(projected.split(tile), target.split(tile), strict=True)
            ]
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        x, weight, target = ctx.saved_tensors
        # Recompute only the projection. Use its private output as gradient scratch.
        work = F.linear(x, weight)
        for i in range(0, len(x), ctx.tile):
            s = slice(i, i + ctx.tile)
            with torch.enable_grad():
                z = work[s].detach().requires_grad_()
                ce = F.cross_entropy(z.float(), target[s], reduction="none")
                (g,) = torch.autograd.grad(ce, z, grad_outputs=scale[s])
            work[s].copy_(g)
            del g, ce, z
        return work @ weight, None, None, None


def loss(head, h, target, weights, batch_size, tile=16):
    if (
        type(head) is not torch.nn.Linear
        or head.bias is not None
        or head.weight.requires_grad
        or weights.requires_grad
    ):
        raise ValueError("expected frozen bias-free projection and fixed token weights")
    if (
        h.ndim != 2
        or len(h) == 0
        or target.shape != weights.shape
        or target.shape != (len(h),)
        or min(batch_size, tile) <= 0
    ):
        raise ValueError("invalid active token rows")
    total = 0.0
    for i in range(0, len(h), 192):
        s = slice(i, i + 192)
        values = _Rows.apply(h[s], head.weight, target[s], tile)
        total = total + (values * weights[s]).sum() / batch_size
    return total
