import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def _and_kernel(
    left, right, out, count: tl.constexpr, SCALAR: tl.constexpr,
    SHAPE: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    if tl.constexpr(len(SHAPE) > 0):
        remaining = offsets
        left_idx = tl.full((BLOCK,), 0, tl.int32)
        right_idx = tl.full((BLOCK,), 0, tl.int32)
        for axis in tl.static_range(len(SHAPE)):
            coord = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
            left_idx += coord * LEFT[axis]
            right_idx += coord * RIGHT[axis]
    else:
        left_idx = offsets
        right_idx = offsets
    lhs = tl.load(left + left_idx, mask, other=0)
    if SCALAR:
        rhs = right.to(lhs.dtype)
    else:
        rhs = tl.load(right + right_idx, mask, other=0)
    tl.store(out + offsets, lhs & rhs, mask)


def _prepare(value, shape, dtype):
    if value.dtype != dtype:
        value = value.to(dtype)
    if value.shape != shape:
        value = value.expand(shape)
    return value.view(torch.int8) if dtype == torch.uint8 else value


def _and_impl(left, right, scalar):
    dtype = torch.result_type(left, right)
    if dtype.is_floating_point or dtype.is_complex:
        raise RuntimeError(f"bitwise_and is not implemented for {dtype}")
    shape = left.shape
    if not scalar and shape != right.shape:
        shape = torch.broadcast_shapes(shape, right.shape)
    left = _prepare(left, shape, dtype)
    if not scalar:
        right = _prepare(right, shape, dtype)
    out = torch.empty(shape, device=left.device, dtype=left.dtype)
    count = out.numel()
    if count:
        dims = left_steps = right_steps = ()
        block = 2048 if dtype == torch.int64 else 4096
        if not left.is_contiguous() or (not scalar and not right.is_contiguous()):
            dims = tuple(reversed(shape))
            left_steps = left.stride()[::-1]
            right_steps = (0,) * len(shape) if scalar else right.stride()[::-1]
            block = 512
        with torch_device_fn.device(left.device):
            _and_kernel[(triton.cdiv(count, block),)](
                left, right, out, count, scalar, dims, left_steps, right_steps, block
            )
    return out.view(torch.uint8) if dtype == torch.uint8 else out


def and_tensor(self, other):
    return _and_impl(self, other, False)


def and_scalar(self, other):
    return _and_impl(self, other, True)
