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
def _narrow_backward_kernel(grad, out, total, dim_size, start, length, inner, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < total
    row = offsets // (length * inner)
    within = offsets % (length * inner)
    dst = row * (dim_size * inner) + start * inner + within
    tl.store(out + dst, tl.load(grad + offsets, mask=valid, other=0), mask=valid)


def _narrow_view(inp, dim, start, length):
    ndim = inp.dim()
    if ndim == 0:
        raise IndexError("Dimension out of range (expected to be in range of [-1, 0], but got 0)")
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
        )
    dim %= ndim
    size = inp.shape[dim]
    if start < 0:
        start += size
    if start < 0 or start > size:
        raise RuntimeError(f"start ({start}) out of range for dimension {dim} with size {size}")
    if length < 0 or start + length > size:
        raise RuntimeError(f"length must be non-negative, got {length}")
    shape = list(inp.shape)
    shape[dim] = length
    return torch.ops.aten.as_strided.default(
        inp, shape, inp.stride(), inp.storage_offset() + start * inp.stride(dim)
    )


class _NarrowFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, start, length):
        ctx.shape = tuple(inp.shape)
        ctx.dim = dim if dim >= 0 else dim + inp.dim()
        ctx.start = start
        ctx.length = length
        return _narrow_view(inp.detach(), dim, start, length).detach()

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None, None, None
        out = torch.zeros(ctx.shape, dtype=grad.dtype, device=grad.device)
        inner = math.prod(ctx.shape[ctx.dim + 1 :])
        total = grad.numel()
        if total:
            block = 2048
            with torch_device_fn.device(grad.device):
                _narrow_backward_kernel[(triton.cdiv(total, block),)](
                    grad.contiguous(), out, total, ctx.shape[ctx.dim], ctx.start, ctx.length, inner, BLOCK=block
                )
        return out, None, None, None


def narrow(inp, dim, start, length):
    logger.debug("GEMS NARROW")
    if isinstance(start, torch.Tensor):
        start = int(start)
    start = int(start)
    length = int(length)
    if torch.is_grad_enabled() and inp.requires_grad:
        return _NarrowFunction.apply(inp, dim, start, length)
    return _narrow_view(inp, dim, start, length)

