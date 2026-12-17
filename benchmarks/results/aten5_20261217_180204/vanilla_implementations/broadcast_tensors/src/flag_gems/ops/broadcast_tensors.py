import torch


def broadcast_tensors(tensors):
    if len(tensors) == 0:
        return []
    output_shape = torch.broadcast_shapes(*(tensor.shape for tensor in tensors))
    return [tensor.expand(output_shape) for tensor in tensors]
