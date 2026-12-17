import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext


@libentry()
@triton.jit
def _split_with_sizes_backward_kernel(src, dst, size, BLOCK: tl.constexpr):
    offsets = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


def _split_views(inp, split_sizes, dim):
    stride = inp.stride(dim)
    offset = inp.storage_offset()
    shape = list(inp.shape)
    views = []
    start = 0
    for length in split_sizes:
        shape[dim] = length
        views.append(torch.as_strided(inp, shape, inp.stride(), offset + start * stride))
        start += length
    return tuple(views)


def _normalize_split_sizes(inp, split_sizes, dim):
    dim = dim if dim >= 0 else dim + inp.dim()
    if dim < 0 or dim >= inp.dim():
        raise IndexError(f"Dimension out of range (expected to be in range of [{-inp.dim()}, {inp.dim() - 1}], but got {dim})")
    sizes = [int(size) for size in split_sizes]
    if any(size < 0 for size in sizes) or sum(sizes) != inp.shape[dim]:
        raise RuntimeError("split_with_sizes expects split_sizes to sum exactly to the dimension size")
    return sizes, dim


def _split_backward(grads, inp_shape, dim, split_sizes):
    pieces = [grad for grad in grads if grad is not None]
    if not pieces:
        return torch.zeros(inp_shape, device=grads[0].device)
    merged = torch.cat(
        [grad if grad is not None else torch.zeros_like(pieces[0].new_empty(tuple(inp_shape[:dim]) + (split_sizes[len(grads)],) + tuple(inp_shape[dim + 1:]))) for grad in grads],
        dim=dim,
    ).contiguous()
    result = torch.empty(inp_shape, dtype=merged.dtype, device=merged.device)
    size = merged.numel()
    block = 256
    with torch_device_fn.device(merged.device):
        _split_with_sizes_backward_kernel[(triton.cdiv(size, block),)](merged, result, size, BLOCK=block)
    return result


class _SplitWithSizesFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, split_sizes, dim):
        sizes, dim = _normalize_split_sizes(inp, split_sizes, dim)
        ctx.inp_shape = tuple(inp.shape)
        ctx.dim = dim
        ctx.split_sizes = sizes
        return _split_views(inp.detach(), sizes, dim)

    @staticmethod
    def backward(ctx, *grads):
        return _split_backward(grads, ctx.inp_shape, ctx.dim, ctx.split_sizes), None, None


def split_with_sizes(self, split_sizes, dim=0):
    sizes, dim = _normalize_split_sizes(self, split_sizes, dim)
    if torch.is_grad_enabled() and self.requires_grad:
        return _SplitWithSizesFunction.apply(self, sizes, dim)
    return _split_views(self, sizes, dim)
