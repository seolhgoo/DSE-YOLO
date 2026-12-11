import torch
from torch import nn
from ultralytics.nn.modules.block import Bottleneck, C3k2
from ultralytics.nn.modules.conv import Conv

__all__ = ("SFEConv", "SFE")


class SFEConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.regular = Conv(c1, c2, 3)
        self.control = Conv(c1, c2, 3)
        self.fuse = Conv(2 * c2, c2, 1)

    def forward(self, x):
        return self.fuse(torch.cat((self.regular(x), self.control(x)), dim=1))


class SFE(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        for block in list(self.m.modules()):
            if isinstance(block, Bottleneck):
                incoming = block.cv1.conv.in_channels
                outgoing = block.cv2.conv.out_channels
                block.cv1 = Conv(incoming, outgoing, 3)
                block.cv2 = SFEConv(outgoing, outgoing)
