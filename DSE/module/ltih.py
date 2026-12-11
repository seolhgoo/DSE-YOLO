import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect


class LTIHInteraction(nn.Module):
    def __init__(self, cls_channels, reg_channels, hidden=8):
        super().__init__()
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
            raise ValueError("LTIH hidden width must be a positive integer")
        self.hidden = hidden
        self.cls_reduce = Conv(cls_channels, hidden, 1)
        self.reg_reduce = Conv(reg_channels, hidden, 1)
        self.local_context = DWConv(hidden, hidden, 3)
        self.selector = nn.Conv2d(2 * hidden, 3, 1)
        self.project = Conv(hidden, cls_channels, 1, act=False)
        nn.init.zeros_(self.selector.weight)
        nn.init.zeros_(self.selector.bias)
        nn.init.constant_(self.project.bn.weight, 0.1)
        nn.init.zeros_(self.project.bn.bias)

    def forward(self, classification, regression):
        cls_value = self.cls_reduce(classification)
        reg_value = self.reg_reduce(regression.detach())
        context = self.local_context(cls_value)
        weights = self.selector(torch.cat((cls_value, reg_value), dim=1)).softmax(dim=1)
        selected = (
            weights[:, :1] * cls_value
            + weights[:, 1:2] * reg_value
            + weights[:, 2:] * context
        )
        return classification + self.project(selected)


class LTIH(Detect):
    def __init__(self, nc=80, hidden=48, interaction_hidden=8, ch=()):
        super().__init__(nc, (*ch[1:], ch[0]))
        self.cv2 = nn.ModuleList([self.cv2[3], *self.cv2[:3]])
        self.cv3 = nn.ModuleList([self.cv3[3], *self.cv3[:3]])
        self.reg_hidden = hidden
        self.cv2 = nn.ModuleList(
            (
                nn.Sequential(
                    nn.Sequential(DWConv(c, c, 3), Conv(c, hidden, 1)),
                    nn.Sequential(DWConv(hidden, hidden, 3), Conv(hidden, hidden, 1)),
                    nn.Conv2d(hidden, 4 * self.reg_max, 1),
                )
                for c in ch
            )
        )
        self.interaction_hidden = interaction_hidden
        self.interaction_levels = (0, 1)
        self.task_interact = nn.ModuleList(
            (
                LTIHInteraction(self.cv3[i][-1].in_channels, hidden, interaction_hidden)
                for i in self.interaction_levels
            )
        )

    def forward(self, x):
        outputs = []
        for i, feature in enumerate(x):
            if i in self.interaction_levels:
                reg_feature = self.cv2[i][0](feature)
                cls_feature = self.cv3[i][0](feature)
                cls_feature = self.task_interact[i](cls_feature, reg_feature)
                boxes = self.cv2[i][2](self.cv2[i][1](reg_feature))
                classes = self.cv3[i][2](self.cv3[i][1](cls_feature))
            else:
                boxes, classes = (self.cv2[i](feature), self.cv3[i](feature))
            outputs.append(torch.cat((boxes, classes), dim=1))
        if self.training:
            return outputs
        prediction = self._inference(outputs)
        return prediction if self.export else (prediction, outputs)
