import pickle
import types
from copy import deepcopy
import torch
from torch import nn
from ultralytics.nn.modules import C2PSA, C3k2, SPPF, Concat, Conv, Detect
from DSE.module import SFE, DSGF, LTIH
from DSE.module.sfe import SFEConv
from DSE.module.ltih import LTIHInteraction
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, YAML
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
    scale_img,
    time_sync,
)


class BaseModel(torch.nn.Module):
    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        y, dt, embeddings = ([], [], [])
        embed = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:
                x = (
                    y[m.f]
                    if isinstance(m.f, int)
                    else [x if j == -1 else y[j] for j in m.f]
                )
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)
            y.append(x if m.i in self.save else None)
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(
                    torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                    .squeeze(-1)
                    .squeeze(-1)
                )
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def _predict_augment(self, x):
        LOGGER.warning(
            f"{self.__class__.__name__} does not support 'augment=True' prediction. Reverting to single-scale prediction."
        )
        return self._predict_once(x)

    def _profile_one_layer(self, m, x, dt):
        try:
            import thop
        except ImportError:
            thop = None
        c = m == self.model[-1] and isinstance(x, list)
        flops = (
            thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0]
            / 1000000000.0
            * 2
            if thop
            else 0
        )
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, Conv) and hasattr(m, "bn"):
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)
                    delattr(m, "bn")
                    m.forward = m.forward_fuse
            self.info(verbose=verbose)
        return self

    def is_fused(self, thresh=10):
        bn = tuple((v for k, v in torch.nn.__dict__.items() if "Norm" in k))
        return sum((isinstance(v, bn) for v in self.modules())) < thresh

    def info(self, detailed=False, verbose=True, imgsz=640):
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        self = super()._apply(fn)
        m = self.model[-1]
        if isinstance(m, Detect):
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        model = weights["model"] if isinstance(weights, dict) else weights
        state = intersect_dicts(model.float().state_dict(), self.state_dict())
        self.load_state_dict(state, strict=False)
        if verbose:
            LOGGER.info(f"Transferred {len(state)}/{len(self.state_dict())} items")

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        preds = self.forward(batch["img"]) if preds is None else preds
        return self.criterion(preds, batch)

    def init_criterion(self):
        raise NotImplementedError(
            "compute_loss() needs to be implemented by task heads"
        )


class DetectionModel(BaseModel):
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True):
        super().__init__()
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)
        self.yaml["channels"] = ch
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}
        self.inplace = self.yaml.get("inplace", True)
        self.end2end = getattr(self.model[-1], "end2end", False)
        m = self.model[-1]
        if isinstance(m, Detect):
            s = 256
            m.inplace = self.inplace

            def _forward(x):
                if self.end2end:
                    return self.forward(x)["one2many"]
                output = self.forward(x)
                return output

            self.model.eval()
            m.training = True
            m.stride = torch.tensor(
                [s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))]
            )
            self.stride = m.stride
            self.model.train()
            m.bias_init()
        else:
            self.stride = torch.Tensor([32])
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def _predict_augment(self, x):
        if (
            getattr(self, "end2end", False)
            or self.__class__.__name__ != "DetectionModel"
        ):
            LOGGER.warning(
                "Model does not support 'augment=True', reverting to single-scale prediction."
            )
            return self._predict_once(x)
        img_size = x.shape[-2:]
        s = [1, 0.83, 0.67]
        f = [None, 3, None]
        y = []
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)
        return (torch.cat(y, -1), None)

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        p[:, :4] /= scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y
        elif flips == 3:
            x = img_size[1] - x
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        nl = self.model[-1].nl
        g = sum((4**x for x in range(nl)))
        e = 1
        i = y[0].shape[-1] // g * sum((4**x for x in range(e)))
        y[0] = y[0][..., :-i]
        i = y[-1].shape[-1] // g * sum((4 ** (nl - 1 - x) for x in range(e)))
        y[-1] = y[-1][..., i:]
        return y

    def init_criterion(self):
        return v8DetectionLoss(self)


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    ckpt, weight = torch_safe_load(weight)
    args = {**DEFAULT_CFG_DICT, **ckpt.get("train_args", {})}
    model = (ckpt.get("ema") or ckpt["model"]).to(device).float()
    model.args = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}
    model.pt_path = weight
    model.task = getattr(model, "task", guess_model_task(model))
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])
    model = model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, torch.nn.Upsample) and (
            not hasattr(m, "recompute_scale_factor")
        ):
            m.recompute_scale_factor = None
    return (model, ckpt)


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("SFE.", "research.", "ultralytics.nn.modules.")):
            classes = {
                "SFE": SFE,
                "C3k2SFE": SFE,
                "C3k2DualConv": SFE,
                "DualBranchConv": SFEConv,
                "SFEConv": SFEConv,
                "DSGF": DSGF,
                "P2GuidedFusion": DSGF,
                "LTIH": LTIH,
                "DetectP2Task": LTIH,
                "TaskInteraction": LTIHInteraction,
                "LTIHInteraction": LTIHInteraction,
            }
            if name in classes:
                return classes[name]
        return super().find_class(module, name)


def torch_safe_load(weight):
    loader = types.ModuleType("dse_pickle")
    loader.Unpickler = CheckpointUnpickler
    loader.load = pickle.load
    return (
        torch.load(
            weight, map_location="cpu", pickle_module=loader, weights_only=False
        ),
        str(weight),
    )


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    return attempt_load_one_weight(weights, device=device, inplace=inplace, fuse=fuse)[
        0
    ]


def yaml_model_load(path):
    config = YAML.load(path)
    config["yaml_file"] = str(path)
    return config


def guess_model_task(model):
    return "detect"


def parse_model(d, ch, verbose=True):
    nc = d["nc"]
    scale = d["scale"]
    depth, width, max_channels = d["scales"][scale]
    channels = [ch]
    layers, save = ([], [])
    if verbose:
        LOGGER.info(
            f"{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<40}{'arguments'}"
        )
    for i, (f, n, name, args) in enumerate(d["backbone"] + d["head"]):
        m = getattr(nn, name[3:]) if name.startswith("nn.") else globals()[name]
        args = [nc if a == "nc" else None if a == "None" else a for a in args]
        n = n_ = max(round(n * depth), 1) if n > 1 else n
        if m in {Conv, SPPF, C3k2, SFE, C2PSA}:
            c1, c2 = (
                channels[f],
                make_divisible(min(args[0], max_channels) * width, 8),
            )
            args = [c1, c2, *args[1:]]
            if m in {C3k2, SFE, C2PSA}:
                args.insert(2, n)
                n = 1
            if m in {C3k2, SFE} and scale in "ml":
                args[3] = True
        elif m is DSGF:
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [[channels[j] for j in f], c2, *args[1:]]
        elif m is Concat:
            c2 = sum((channels[j] for j in f))
        elif m is LTIH:
            args.append([channels[j] for j in f])
            m.legacy = False
        else:
            c2 = channels[f]
        module = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        module.i, module.f, module.type = (i, f, m.__name__)
        module.np = sum((p.numel() for p in module.parameters()))
        if verbose:
            LOGGER.info(
                f"{i:>3}{str(f):>20}{n_:>3}{module.np:10d}  {module.type:<40}{args}"
            )
        save.extend((j % i for j in ([f] if isinstance(f, int) else f) if j != -1))
        layers.append(module)
        if i == 0:
            channels = []
        channels.append(c2)
    return (nn.Sequential(*layers), sorted(save))
