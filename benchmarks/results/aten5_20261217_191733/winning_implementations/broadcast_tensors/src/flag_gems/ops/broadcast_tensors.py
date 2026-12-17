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
def _uniform_gradient(src, dst, count, repeats, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src).to(tl.float32) * repeats
    tl.store(dst + offsets, value, offsets < count)


@libentry()
@triton.jit
def _reduce_slab(src, dst, rows, width, ROWS: tl.constexpr, COLS: tl.constexpr):
    slab = tl.program_id(0)
    parts = tl.cdiv(rows, ROWS)
    base = (slab // parts) * rows
    row = (slab % parts) * ROWS + tl.arange(0, ROWS)
    if COLS == 1:
        values = tl.load(src + base + row, row < rows, 0.0)
        tl.store(dst + slab, tl.sum(values.to(tl.float32), 0))
    else:
        col = tl.program_id(1) * COLS + tl.arange(0, COLS)
        offsets = (base + row[:, None]) * width + col[None, :]
        mask = (row[:, None] < rows) & (col[None, :] < width)
        values = tl.load(src + offsets, mask, 0.0)
        sums = tl.sum(values.to(tl.float32), 0)
        tl.store(dst + slab * width + col, sums, col < width)


def _reduce_gradient(grad, shape):
    if not grad.numel():
        return grad.new_zeros(shape)
    padded = (1,) * (grad.ndim - len(shape)) + shape
    axes = [axis for axis, size in enumerate(grad.shape) if size != padded[axis]]
    if not axes:
        return grad.reshape(shape)
    with torch_device_fn.device(grad.device):
        if not any(grad.stride()):
            dst = grad.new_empty(shape)
            count = dst.numel()
            grid = (triton.cdiv(count, 1024),)
            _uniform_gradient[grid](grad, dst, count, grad.numel() // count, 1024)
            return dst
        src = grad.contiguous()
        while axes:
            last = first = axes.pop()
            while axes and axes[-1] == first - 1:
                first = axes.pop()
            width = math.prod(padded[last + 1 :])
            rows = math.prod(grad.shape[first : last + 1])
            outer = src.numel() // (width * rows)
            cols = min(32, triton.next_power_of_2(width))
            while rows > 1:
                tile = min(4096 // cols, triton.next_power_of_2(rows))
                parts = triton.cdiv(rows, tile)
                dtype = torch.float32 if axes or parts > 1 else grad.dtype
                dst = grad.new_empty((outer * parts * width,), dtype=dtype)
                grid = (outer * parts, triton.cdiv(width, cols))
                _reduce_slab[grid](src, dst, rows, width, tile, cols)
                src, rows = dst, parts
    return src.view(shape)


class _BroadcastView(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, shape, strides):
        ctx.shape = tuple(inp.shape)
        return torch.as_strided(inp.detach(), shape, strides, inp.storage_offset())

    @staticmethod
    def backward(ctx, grad):
        return _reduce_gradient(grad, ctx.shape), None, None


def broadcast_tensors(tensors):
    logger.debug("GEMS BROADCAST_TENSORS")
    shapes = [inp.shape for inp in tensors]
    rank = max(map(len, shapes), default=0)
    target = [1] * rank
    for shape in shapes:
        for axis, size in enumerate(shape, rank - len(shape)):
            if size != 1:
                if target[axis] not in (1, size):
                    raise RuntimeError(
                        f"The size of tensor a ({target[axis]}) must match the size "
                        f"of tensor b ({size}) at non-singleton dimension {axis}"
                    )
                target[axis] = size

    result = []
    target = tuple(target)
    for inp, shape in zip(tensors, shapes):
        if shape == target:
            result.append(inp)
            continue
        pad = rank - len(shape)
        strides = [0] * pad + list(inp.stride())
        for axis in reversed(range(rank)) if shape else ():
            if axis < pad:
                if target[axis] == 1 and axis + 1 < rank:
                    strides[axis] = target[axis + 1] * strides[axis + 1]
            elif shape[axis - pad] != target[axis]:
                strides[axis] = 0
        if torch.is_grad_enabled() and inp.requires_grad:
            result.append(_BroadcastView.apply(inp, target, strides))
        else:
            result.append(torch.as_strided(inp, target, strides, inp.storage_offset()))
    return result
