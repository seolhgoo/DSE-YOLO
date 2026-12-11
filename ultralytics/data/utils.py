import os
import random
import time
import zipfile
from pathlib import Path
from tarfile import is_tarfile
from typing import Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import (
    DATASETS_DIR,
    LOGGER,
    MACOS,
    SETTINGS_FILE,
    YAML,
    clean_url,
    colorstr,
    emojis,
    is_dir_writeable,
)
from ultralytics.utils.checks import check_file, check_font, is_ascii
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.ops import segments2boxes

HELP_URL = "See https://docs.ultralytics.com/datasets for dataset formatting guidance."
IMG_FORMATS = {
    "bmp",
    "dng",
    "jpeg",
    "jpg",
    "mpo",
    "png",
    "tif",
    "tiff",
    "webp",
    "pfm",
    "heic",
}
VID_FORMATS = {
    "asf",
    "avi",
    "gif",
    "m4v",
    "mkv",
    "mov",
    "mp4",
    "mpeg",
    "mpg",
    "ts",
    "wmv",
    "webm",
}
PIN_MEMORY = str(os.getenv("PIN_MEMORY", not MACOS)).lower() == "true"
FORMATS_HELP_MSG = (
    f"Supported formats are:\nimages: {IMG_FORMATS}\nvideos: {VID_FORMATS}"
)


def img2label_paths(img_paths: List[str]) -> List[str]:
    sa, sb = (f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    return [sb.join(x.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt" for x in img_paths]


def check_file_speeds(
    files: List[str],
    threshold_ms: float = 10,
    threshold_mb: float = 50,
    max_files: int = 5,
    prefix: str = "",
):
    if not files or len(files) == 0:
        LOGGER.warning(f"{prefix}Image speed checks: No files to check")
        return
    files = random.sample(files, min(max_files, len(files)))
    ping_times = []
    file_sizes = []
    read_speeds = []
    for f in files:
        try:
            start = time.perf_counter()
            file_size = os.stat(f).st_size
            ping_times.append((time.perf_counter() - start) * 1000)
            file_sizes.append(file_size)
            start = time.perf_counter()
            with open(f, "rb") as file_obj:
                _ = file_obj.read()
            read_time = time.perf_counter() - start
            if read_time > 0:
                read_speeds.append(file_size / (1 << 20) / read_time)
        except Exception:
            pass
    if not ping_times:
        LOGGER.warning(f"{prefix}Image speed checks: failed to access files")
        return
    avg_ping = np.mean(ping_times)
    std_ping = np.std(ping_times, ddof=1) if len(ping_times) > 1 else 0
    size_msg = f", size: {np.mean(file_sizes) / (1 << 10):.1f} KB"
    ping_msg = f"ping: {avg_ping:.1f}±{std_ping:.1f} ms"
    if read_speeds:
        avg_speed = np.mean(read_speeds)
        std_speed = np.std(read_speeds, ddof=1) if len(read_speeds) > 1 else 0
        speed_msg = f", read: {avg_speed:.1f}±{std_speed:.1f} MB/s"
    else:
        speed_msg = ""
    if avg_ping < threshold_ms or avg_speed < threshold_mb:
        LOGGER.info(f"{prefix}Fast image access ✅ ({ping_msg}{speed_msg}{size_msg})")
    else:
        LOGGER.warning(
            f"{prefix}Slow image access detected ({ping_msg}{speed_msg}{size_msg}). Use local storage instead of remote/mounted storage for better performance. See https://docs.ultralytics.com/guides/model-training-tips/"
        )


def get_hash(paths: List[str]) -> str:
    size = 0
    for p in paths:
        try:
            size += os.stat(p).st_size
        except OSError:
            continue
    h = __import__("hashlib").sha256(str(size).encode())
    h.update("".join(paths).encode())
    return h.hexdigest()


def exif_size(img: Image.Image) -> Tuple[int, int]:
    s = img.size
    if img.format == "JPEG":
        try:
            if exif := img.getexif():
                rotation = exif.get(274, None)
                if rotation in {6, 8}:
                    s = (s[1], s[0])
        except Exception:
            pass
    return s


def verify_image_label(args: Tuple) -> List:
    im_file, lb_file, prefix, keypoint, num_cls, nkpt, ndim, single_cls = args
    nm, nf, ne, nc, msg, segments, keypoints = (0, 0, 0, 0, "", [], None)
    try:
        im = Image.open(im_file)
        im.verify()
        shape = exif_size(im)
        shape = (shape[1], shape[0])
        assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
        assert im.format.lower() in IMG_FORMATS, (
            f"invalid image format {im.format}. {FORMATS_HELP_MSG}"
        )
        if im.format.lower() in {"jpg", "jpeg"}:
            with open(im_file, "rb") as f:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":
                    ImageOps.exif_transpose(Image.open(im_file)).save(
                        im_file, "JPEG", subsampling=0, quality=100
                    )
                    msg = f"{prefix}{im_file}: corrupt JPEG restored and saved"
        if os.path.isfile(lb_file):
            nf = 1
            with open(lb_file, encoding="utf-8") as f:
                lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
                if any((len(x) > 6 for x in lb)) and (not keypoint):
                    classes = np.array([x[0] for x in lb], dtype=np.float32)
                    segments = [
                        np.array(x[1:], dtype=np.float32).reshape(-1, 2) for x in lb
                    ]
                    lb = np.concatenate(
                        (classes.reshape(-1, 1), segments2boxes(segments)), 1
                    )
                lb = np.array(lb, dtype=np.float32)
            if nl := len(lb):
                if keypoint:
                    assert lb.shape[1] == 5 + nkpt * ndim, (
                        f"labels require {5 + nkpt * ndim} columns each"
                    )
                    points = lb[:, 5:].reshape(-1, ndim)[:, :2]
                else:
                    assert lb.shape[1] == 5, (
                        f"labels require 5 columns, {lb.shape[1]} columns detected"
                    )
                    points = lb[:, 1:]
                assert points.max() <= 1, (
                    f"non-normalized or out of bounds coordinates {points[points > 1]}"
                )
                assert lb.min() >= 0, f"negative label values {lb[lb < 0]}"
                if single_cls:
                    lb[:, 0] = 0
                max_cls = lb[:, 0].max()
                assert max_cls < num_cls, (
                    f"Label class {int(max_cls)} exceeds dataset class count {num_cls}. Possible class labels are 0-{num_cls - 1}"
                )
                _, i = np.unique(lb, axis=0, return_index=True)
                if len(i) < nl:
                    lb = lb[i]
                    if segments:
                        segments = [segments[x] for x in i]
                    msg = f"{prefix}{im_file}: {nl - len(i)} duplicate labels removed"
            else:
                ne = 1
                lb = np.zeros((0, 5 + nkpt * ndim if keypoint else 5), dtype=np.float32)
        else:
            nm = 1
            lb = np.zeros((0, 5 + nkpt * ndim if keypoints else 5), dtype=np.float32)
        if keypoint:
            keypoints = lb[:, 5:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                kpt_mask = np.where(
                    (keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0
                ).astype(np.float32)
                keypoints = np.concatenate([keypoints, kpt_mask[..., None]], axis=-1)
        lb = lb[:, :5]
        return (im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg)
    except Exception as e:
        nc = 1
        msg = f"{prefix}{im_file}: ignoring corrupt image/label: {e}"
        return [None, None, None, None, None, nm, nf, ne, nc, msg]


def polygon2mask(
    imgsz: Tuple[int, int],
    polygons: List[np.ndarray],
    color: int = 1,
    downsample_ratio: int = 1,
) -> np.ndarray:
    mask = np.zeros(imgsz, dtype=np.uint8)
    polygons = np.asarray(polygons, dtype=np.int32)
    polygons = polygons.reshape((polygons.shape[0], -1, 2))
    cv2.fillPoly(mask, polygons, color=color)
    nh, nw = (imgsz[0] // downsample_ratio, imgsz[1] // downsample_ratio)
    return cv2.resize(mask, (nw, nh))


def polygons2masks(
    imgsz: Tuple[int, int],
    polygons: List[np.ndarray],
    color: int,
    downsample_ratio: int = 1,
) -> np.ndarray:
    return np.array(
        [
            polygon2mask(imgsz, [x.reshape(-1)], color, downsample_ratio)
            for x in polygons
        ]
    )


def polygons2masks_overlap(
    imgsz: Tuple[int, int], segments: List[np.ndarray], downsample_ratio: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    masks = np.zeros(
        (imgsz[0] // downsample_ratio, imgsz[1] // downsample_ratio),
        dtype=np.int32 if len(segments) > 255 else np.uint8,
    )
    areas = []
    ms = []
    for si in range(len(segments)):
        mask = polygon2mask(
            imgsz,
            [segments[si].reshape(-1)],
            downsample_ratio=downsample_ratio,
            color=1,
        )
        ms.append(mask.astype(masks.dtype))
        areas.append(mask.sum())
    areas = np.asarray(areas)
    index = np.argsort(-areas)
    ms = np.array(ms)[index]
    for i in range(len(segments)):
        mask = ms[i] * (i + 1)
        masks = masks + mask
        masks = np.clip(masks, a_min=0, a_max=i + 1)
    return (masks, index)


def find_dataset_yaml(path: Path) -> Path:
    files = list(path.glob("*.yaml")) or list(path.rglob("*.yaml"))
    assert files, f"No YAML file found in '{path.resolve()}'"
    if len(files) > 1:
        files = [f for f in files if f.stem == path.stem]
    assert len(files) == 1, (
        f"Expected 1 YAML file in '{path.resolve()}', but found {len(files)}.\n{files}"
    )
    return files[0]


def check_det_dataset(dataset: str, autodownload: bool = True) -> Dict:
    file = check_file(dataset)
    extract_dir = ""
    if zipfile.is_zipfile(file) or is_tarfile(file):
        new_dir = safe_download(file, dir=DATASETS_DIR, unzip=True, delete=False)
        file = find_dataset_yaml(DATASETS_DIR / new_dir)
        extract_dir, autodownload = (file.parent, False)
    data = YAML.load(file, append_filename=True)
    for k in ("train", "val"):
        if k not in data:
            if k != "val" or "validation" not in data:
                raise SyntaxError(
                    emojis(
                        f"{dataset} '{k}:' key missing ❌.\n'train' and 'val' are required in all data YAMLs."
                    )
                )
            LOGGER.warning(
                "renaming data YAML 'validation' key to 'val' to match YOLO format."
            )
            data["val"] = data.pop("validation")
    if "names" not in data and "nc" not in data:
        raise SyntaxError(
            emojis(
                f"{dataset} key missing ❌.\n either 'names' or 'nc' are required in all data YAMLs."
            )
        )
    if "names" in data and "nc" in data and (len(data["names"]) != data["nc"]):
        raise SyntaxError(
            emojis(
                f"{dataset} 'names' length {len(data['names'])} and 'nc: {data['nc']}' must match."
            )
        )
    if "names" not in data:
        data["names"] = [f"class_{i}" for i in range(data["nc"])]
    else:
        data["nc"] = len(data["names"])
    data["names"] = check_class_names(data["names"])
    data["channels"] = data.get("channels", 3)
    path = Path(
        extract_dir or data.get("path") or Path(data.get("yaml_file", "")).parent
    )
    if not path.exists() and (not path.is_absolute()):
        path = (DATASETS_DIR / path).resolve()
    data["path"] = path
    for k in ("train", "val", "test", "minival"):
        if data.get(k):
            if isinstance(data[k], str):
                x = (path / data[k]).resolve()
                if not x.exists() and data[k].startswith("../"):
                    x = (path / data[k][3:]).resolve()
                data[k] = str(x)
            else:
                data[k] = [str((path / x).resolve()) for x in data[k]]
    val, s = (data.get(x) for x in ("val", "download"))
    if val:
        val = [Path(x).resolve() for x in (val if isinstance(val, list) else [val])]
        if not all((x.exists() for x in val)):
            name = clean_url(dataset)
            LOGGER.info("")
            m = f"Dataset '{name}' images not found, missing path '{[x for x in val if not x.exists()][0]}'"
            if s and autodownload:
                LOGGER.warning(m)
            else:
                m += f"\nNote dataset download directory is '{DATASETS_DIR}'. You can update this in '{SETTINGS_FILE}'"
                raise FileNotFoundError(m)
            t = time.time()
            r = None
            if s.startswith("http") and s.endswith(".zip"):
                safe_download(url=s, dir=DATASETS_DIR, delete=True)
            elif s.startswith("bash "):
                LOGGER.info(f"Running {s} ...")
                r = os.system(s)
            else:
                exec(s, {"yaml": data})
            dt = f"({round(time.time() - t, 1)}s)"
            s = (
                f"success ✅ {dt}, saved to {colorstr('bold', DATASETS_DIR)}"
                if r in {0, None}
                else f"failure {dt} ❌"
            )
            LOGGER.info(f"Dataset download {s}\n")
    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")
    return data


def load_dataset_cache_file(path: Path) -> Dict:
    import gc

    gc.disable()
    cache = np.load(str(path), allow_pickle=True).item()
    gc.enable()
    return cache


def save_dataset_cache_file(prefix: str, path: Path, x: Dict, version: str):
    x["version"] = version
    if is_dir_writeable(path.parent):
        if path.exists():
            path.unlink()
        with open(str(path), "wb") as file:
            np.save(file, x)
        LOGGER.info(f"{prefix}New cache created: {path}")
    else:
        LOGGER.warning(
            f"{prefix}Cache directory {path.parent} is not writeable, cache not saved."
        )
