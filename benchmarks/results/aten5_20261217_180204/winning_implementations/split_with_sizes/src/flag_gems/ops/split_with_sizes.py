"""Zero-copy implementation of ``aten.split_with_sizes``."""

import logging

import torch

logger = logging.getLogger(__name__)


def _normalize_dim(ndim, dim):
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[-{ndim}, {ndim - 1}], but got {dim}"
        )
    return dim % ndim


def _normalize_sizes(split_sizes):
    if isinstance(split_sizes, torch.Tensor):
        split_sizes = split_sizes.tolist()
    return [int(size) for size in split_sizes]


def _split_views(inp, split_sizes, dim):
    sizes = list(inp.shape)
    stride = list(inp.stride())
    offset = inp.storage_offset()
    result = []
    start = 0
    for size in split_sizes:
        shape = sizes.copy()
        shape[dim] = size
        result.append(torch.as_strided(inp, shape, stride, offset + start * stride[dim]))
        start += size
    return tuple(result)


class SplitWithSizesFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, split_sizes, dim):
        ctx.dim = dim
        ctx.split_sizes = tuple(split_sizes)
        return _split_views(inp.detach(), ctx.split_sizes, dim)

    @staticmethod
    def backward(ctx, *grads):
        from flag_gems.ops.chunk_backward import chunk_backward

        reference = next((grad for grad in grads if grad is not None), None)
        if reference is None:
            return None, None, None
        filled = []
        shape = list(reference.shape)
        for grad, size in zip(grads, ctx.split_sizes):
            if grad is None:
                shape[ctx.dim] = size
                grad = torch.zeros(shape, dtype=reference.dtype, device=reference.device)
            filled.append(grad)
        return chunk_backward(filled, ctx.dim), None, None


def split_with_sizes(inp, split_sizes, dim=0):
    logger.debug("GEMS SPLIT_WITH_SIZES")
    dim = _normalize_dim(inp.dim(), dim)
    split_sizes = _normalize_sizes(split_sizes)
    if any(size < 0 for size in split_sizes) or sum(split_sizes) != inp.shape[dim]:
        raise RuntimeError("split_with_sizes expects split_sizes to sum exactly to the dimension size")
    if torch.is_grad_enabled() and inp.requires_grad:
        return SplitWithSizesFunction.apply(inp, split_sizes, dim)
    return _split_views(inp, split_sizes, dim)
