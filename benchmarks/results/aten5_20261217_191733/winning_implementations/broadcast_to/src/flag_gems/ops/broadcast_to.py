import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _broadcast_to_backward_1d_kernel(
    grad_output_ptr,
    grad_input_ptr,
    input_numel,
    repeat_count,
    BLOCK_SIZE: tl.constexpr,
    REPEAT_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    input_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    repeat_offsets = tl.arange(0, REPEAT_TILE)
    offsets = input_offsets[:, None] + repeat_offsets[None, :] * input_numel
    mask = (input_offsets[:, None] < input_numel) & (repeat_offsets[None, :] < repeat_count)
    values = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
    tl.store(grad_input_ptr + input_offsets, tl.sum(values, axis=1), mask=input_offsets < input_numel)


def _broadcast_view(inp, size):
    size = tuple(int(dim) for dim in size)
    if len(size) < inp.dim():
        raise RuntimeError(
            f"expand(torch.FloatTensor{{{list(inp.shape)}}}, size={list(size)}): "
            "the number of sizes provided must be greater or equal to the number of dimensions"
        )
    in_shape = (1,) * (len(size) - inp.dim()) + tuple(inp.shape)
    in_strides = (0,) * (len(size) - inp.dim()) + tuple(inp.stride())
    out_strides = []
    normalized_size = list(size)
    for index, input_dim in enumerate(in_shape):
        if normalized_size[index] == -1:
            normalized_size[index] = input_dim
    size = tuple(normalized_size)
    for input_dim, output_dim, stride in zip(in_shape, size, in_strides):
        if input_dim != output_dim and input_dim != 1:
            raise RuntimeError(
                f"The expanded size of the tensor ({output_dim}) must match the existing size ({input_dim})"
            )
        out_strides.append(0 if input_dim == 1 and output_dim != 1 else stride)
    return torch.as_strided(inp, size, out_strides, inp.storage_offset())


def _broadcast_to_backward(grad_output, input_shape, output_shape):
    leading = len(output_shape) - len(input_shape)
    reduce_dims = list(range(leading))
    reduce_dims.extend(
        leading + dim
        for dim, (input_dim, output_dim) in enumerate(zip(input_shape, output_shape[leading:]))
        if input_dim == 1 and output_dim != 1
    )
    if not reduce_dims:
        return grad_output.reshape(input_shape)
    if grad_output.is_contiguous() and len(input_shape) == 1 and len(output_shape) == 1:
        input_numel = input_shape[0]
        repeat_count = output_shape[0] // input_numel if input_numel else 0
        if input_numel and repeat_count * input_numel == output_shape[0] and repeat_count <= 128:
            grad_input = torch.empty(input_shape, dtype=grad_output.dtype, device=grad_output.device)
            block_size = 128
            with torch_device_fn.device(grad_output.device):
                _broadcast_to_backward_1d_kernel[(triton.cdiv(input_numel, block_size),)](
                    grad_output, grad_input, input_numel, repeat_count,
                    BLOCK_SIZE=block_size, REPEAT_TILE=repeat_count,
                )
            return grad_input
    return grad_output.sum(dim=tuple(reduce_dims), keepdim=True).reshape(input_shape)


class _BroadcastToFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, size):
        output_shape = tuple(int(dim) for dim in size)
        ctx.input_shape = tuple(inp.shape)
        ctx.output_shape = output_shape
        return _broadcast_view(inp.detach(), output_shape)

    @staticmethod
    def backward(ctx, grad_output):
        return _broadcast_to_backward(grad_output, ctx.input_shape, ctx.output_shape), None


def broadcast_to(self, size):
    logger.debug("GEMS BROADCAST_TO")
    if torch.is_grad_enabled() and self.requires_grad:
        return _BroadcastToFunction.apply(self, tuple(size))
    return _broadcast_view(self, size)
