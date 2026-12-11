import torch
from torch import nn


def check_class_names(names):
    names = dict(enumerate(names)) if isinstance(names, list) else names
    names = {int(k): str(v) for k, v in names.items()}
    if set(names) != set(range(len(names))):
        raise ValueError("Class IDs must be contiguous and start at zero.")
    return names


class AutoBackend(nn.Module):
    def __init__(
        self,
        weights,
        device=torch.device("cpu"),
        dnn=False,
        data=None,
        fp16=False,
        batch=1,
        fuse=True,
        verbose=True,
    ):
        super().__init__()
        from .tasks import attempt_load_one_weight

        model = (
            weights.to(device)
            if isinstance(weights, nn.Module)
            else attempt_load_one_weight(weights, device=device)[0]
        )
        if fuse:
            model = model.fuse(verbose=verbose)
        self.fp16 = fp16 and device.type == "cuda"
        self.model = model.half() if self.fp16 else model.float()
        self.model.eval()
        self.device = device
        self.stride = max(int(model.stride.max()), 32)
        self.names = model.names
        self.pt, self.jit, self.engine = (True, False, False)
        self.end2end = False
        self.batch_size = batch

    def forward(self, im, augment=False, visualize=False, embed=None):
        return self.model(im.half() if self.fp16 else im.float(), augment=augment)

    def warmup(self, imgsz=(1, 3, 640, 640)):
        if self.device.type != "cpu":
            im = torch.empty(
                *imgsz,
                dtype=torch.float16 if self.fp16 else torch.float32,
                device=self.device,
            )
            self.forward(im)
