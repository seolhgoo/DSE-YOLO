import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv, DWConv

__all__ = ("DSGF",)


class DSGF(nn.Module):
    def __init__(self, ch, c2, cross_guidance=True):
        super().__init__()
        if len(ch) != 2 or c2 < 1:
            raise ValueError(
                "DSGF requires [detail_channels, semantic_channels] and a positive width"
            )
        self.p2_detail = Conv(ch[0], c2, 1)
        self.p2_semantic = Conv(ch[1], c2, 1)
        self.p2_local = DWConv(c2, c2, 3)
        self.p2_semantic_gate = nn.Conv2d(c2, c2, 1)
        self.p2_detail_gate = nn.Conv2d(c2, c2, 1)
        self.p2_merge = nn.Sequential(
            Conv(2 * c2, c2, 1), DWConv(c2, c2, 3), Conv(c2, c2, 1, act=False)
        )
        nn.init.constant_(self.p2_merge[-1].bn.weight, 0.1)
        if not cross_guidance:
            self.p2_semantic_gate = self.p2_detail_gate = None

    def forward(self, x):
        detail = self.p2_detail(x[0])
        semantic = self.p2_semantic(x[1])
        semantic = F.interpolate(
            semantic, size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        detail_value = self.p2_local(detail)
        semantic_value = semantic
        if self.p2_semantic_gate is not None:
            detail_value = detail_value * self.p2_semantic_gate(semantic).sigmoid()
            detail_context = F.avg_pool2d(
                detail, 3, stride=1, padding=1, count_include_pad=False
            )
            semantic_value = semantic * self.p2_detail_gate(detail_context).sigmoid()
        return detail + self.p2_merge(torch.cat((detail_value, semantic_value), 1))
