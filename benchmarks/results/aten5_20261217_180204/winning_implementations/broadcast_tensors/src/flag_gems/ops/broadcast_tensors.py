import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _broadcast_backward_kernel(grad, output, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * width
    acc = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, width, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        values = tl.load(grad + base + offsets, offsets < width, other=0.0)
        acc += values.to(tl.float32)
    tl.store(output + row, tl.sum(acc, axis=0))


class _BroadcastView(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, shape, strides):
        ctx.shape = inp.shape
        return torch.as_strided(inp.detach(), shape, strides, inp.storage_offset())

    @staticmethod
    def backward(ctx, grad):
        rows = math.prod(ctx.shape)
        if grad.numel() == rows:
            return grad.reshape(ctx.shape), None, None
        if not grad.numel():
            return grad.new_zeros(ctx.shape), None, None

        padded = (1,) * (grad.ndim - len(ctx.shape)) + ctx.shape
        kept = [axis for axis, size in enumerate(padded) if size != 1]
        reduced = [axis for axis, size in enumerate(padded) if size == 1]
        packed = grad.permute(kept + reduced).contiguous()
        output = grad.new_empty(ctx.shape)
        width = grad.numel() // rows
        block = min(1024, triton.next_power_of_2(width))
        with torch_device_fn.device(grad.device):
            _broadcast_backward_kernel[(rows,)](packed, output, width, BLOCK=block)
        return output, None, None


def broadcast_tensors(tensors):
    logger.debug("GEMS BROADCAST_TENSORS")
    if len(tensors) < 2:
        return list(tensors)
    shapes = [tensor.shape for tensor in tensors]
    if all(shape == shapes[0] for shape in shapes):
        return list(tensors)

    rank = max(map(len, shapes))
    target = [1] * rank
    for shape in shapes:
        for axis, size in enumerate(shape, rank - len(shape)):
            if size == 1:
                continue
            if target[axis] not in (1, size):
                raise RuntimeError(
                    f"The size of tensor a ({target[axis]}) must match the size "
                    f"of tensor b ({size}) at non-singleton dimension {axis}"
                )
            target[axis] = size

    target = tuple(target)
    outputs = []
    for tensor, shape in zip(tensors, shapes):
        if shape == target:
            outputs.append(tensor)
            continue
        padding = rank - len(shape)
        strides = [0] * padding + list(tensor.stride())
        for axis in range(rank - 1, -1, -1):
            if axis < padding:
                if target[axis] == 1 and axis + 1 < rank:
                    strides[axis] = target[axis + 1] * strides[axis + 1]
            elif shape[axis - padding] != target[axis]:
                strides[axis] = 0
        if tensor.requires_grad and torch.is_grad_enabled():
            outputs.append(_BroadcastView.apply(tensor, target, strides))
        else:
            outputs.append(torch.as_strided(tensor, target, strides, tensor.storage_offset()))
    return outputs
