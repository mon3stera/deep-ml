import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def run_blocks(blocks, x, use_checkpoint=False):
    # TODO: apply each block in sequence to x
    # TODO: when use_checkpoint is True, run each block through
    #       checkpoint(...) with use_reentrant explicitly set to False
    I = x
    for block in blocks:
        if use_checkpoint:
            I = checkpoint(block, I, use_reentrant=False)
        else:
            I = block(I)
    return I
