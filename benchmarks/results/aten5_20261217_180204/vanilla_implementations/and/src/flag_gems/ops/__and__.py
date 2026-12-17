import logging

from flag_gems.ops.bitwise_and import bitwise_and_scalar, bitwise_and_tensor

logger = logging.getLogger(__name__)


def and_tensor(self, other):
    logger.debug("GEMS __AND__.TENSOR")
    return bitwise_and_tensor(self, other)


def and_scalar(self, other):
    logger.debug("GEMS __AND__.SCALAR")
    return bitwise_and_scalar(self, other)
