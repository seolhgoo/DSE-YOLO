import contextlib
import importlib.metadata
import inspect
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path as Path
from threading import Lock as Lock
from types import SimpleNamespace as SimpleNamespace
from typing import Union as Union
from urllib.parse import unquote as unquote
import cv2
import numpy as np
import torch
import tqdm
from ultralytics import __version__ as __version__
from ultralytics.utils.patches import (
    imread as imread,
    imshow as imshow,
    imwrite as imwrite,
    torch_load as torch_load,
    torch_save as torch_save,
)

RANK = int(os.getenv("RANK", -1))
LOCAL_RANK = int(os.getenv("LOCAL_RANK", -1))
ARGV = sys.argv or ["", ""]
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
ASSETS = ROOT / "assets"
ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
DEFAULT_CFG_PATH = ROOT / "cfg/default.yaml"
NUM_THREADS = min(8, max(1, os.cpu_count() - 1))
AUTOINSTALL = str(os.getenv("YOLO_AUTOINSTALL", False)).lower() == "true"
VERBOSE = str(os.getenv("YOLO_VERBOSE", True)).lower() == "true"
TQDM_BAR_FORMAT = "{l_bar}{bar:10}{r_bar}" if VERBOSE else None
LOGGING_NAME = "ultralytics"
MACOS, LINUX, WINDOWS = (platform.system() == x for x in ["Darwin", "Linux", "Windows"])
MACOS_VERSION = platform.mac_ver()[0] if MACOS else None
ARM64 = platform.machine() in {"arm64", "aarch64"}
PYTHON_VERSION = platform.python_version()
TORCH_VERSION = torch.__version__
TORCHVISION_VERSION = importlib.metadata.version("torchvision")
IS_VSCODE = os.environ.get("TERM_PROGRAM", False) == "vscode"
RKNN_CHIPS = frozenset(
    {
        "rk3588",
        "rk3576",
        "rk3566",
        "rk3568",
        "rk3562",
        "rv1103",
        "rv1106",
        "rv1103b",
        "rv1106b",
        "rk2118",
    }
)
torch.set_printoptions(linewidth=320, precision=4, profile="default")
np.set_printoptions(linewidth=320, formatter=dict(float_kind="{:11.5g}".format))
cv2.setNumThreads(0)
os.environ["NUMEXPR_MAX_THREADS"] = str(NUM_THREADS)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["KINETO_LOG_LEVEL"] = "5"
if TQDM_RICH := (str(os.getenv("YOLO_TQDM_RICH", False)).lower() == "true"):
    from tqdm import rich


class TQDM(rich.tqdm if TQDM_RICH else tqdm.tqdm):
    def __init__(self, *args, **kwargs):
        warnings.filterwarnings("ignore", category=tqdm.TqdmExperimentalWarning)
        kwargs["disable"] = not VERBOSE or kwargs.get("disable", False)
        kwargs.setdefault("bar_format", TQDM_BAR_FORMAT)
        super().__init__(*args, **kwargs)

    def __iter__(self):
        return super().__iter__()


class DataExportMixin:
    def to_df(self, normalize=False, decimals=5):
        import pandas as pd

        return pd.DataFrame(self.summary(normalize=normalize, decimals=decimals))

    def to_csv(self, normalize=False, decimals=5):
        return self.to_df(normalize=normalize, decimals=decimals).to_csv()

    def to_xml(self, normalize=False, decimals=5):
        from ultralytics.utils.checks import check_requirements

        check_requirements("lxml")
        df = self.to_df(normalize=normalize, decimals=decimals)
        return (
            '<?xml version="1.0" encoding="utf-8"?>\n<root></root>'
            if df.empty
            else df.to_xml()
        )

    def to_html(self, normalize=False, decimals=5, index=False):
        df = self.to_df(normalize=normalize, decimals=decimals)
        return "<table></table>" if df.empty else df.to_html(index=index)

    def tojson(self, normalize=False, decimals=5):
        LOGGER.warning(
            "'result.tojson()' is deprecated, replace with 'result.to_json()'."
        )
        return self.to_json(normalize, decimals)

    def to_json(self, normalize=False, decimals=5):
        return self.to_df(normalize=normalize, decimals=decimals).to_json(
            orient="records", indent=2
        )

    def to_sql(
        self, normalize=False, decimals=5, table_name="results", db_path="results.db"
    ):
        df = self.to_df(normalize, decimals)
        if df.empty or df.columns.empty:
            return
        import sqlite3

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        columns = []
        for col in df.columns:
            sample_val = df[col].dropna().iloc[0] if not df[col].dropna().empty else ""
            if isinstance(sample_val, dict):
                col_type = "TEXT"
            elif isinstance(sample_val, (float, int)):
                col_type = "REAL"
            else:
                col_type = "TEXT"
            columns.append(f'"{col}" {col_type}')
        cursor.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        cursor.execute(
            f'''CREATE TABLE "{table_name}" (id INTEGER PRIMARY KEY AUTOINCREMENT, {", ".join(columns)})'''
        )
        for _, row in df.iterrows():
            values = [json.dumps(v) if isinstance(v, dict) else v for v in row]
            column_names = ", ".join((f'"{col}"' for col in df.columns))
            placeholders = ", ".join(("?" for _ in df.columns))
            cursor.execute(
                f'INSERT INTO "{table_name}" ({column_names}) VALUES ({placeholders})',
                values,
            )
        conn.commit()
        conn.close()
        LOGGER.info(f"Results saved to SQL table '{table_name}' in '{db_path}'.")


class SimpleClass:
    def __str__(self):
        attr = []
        for a in dir(self):
            v = getattr(self, a)
            if not callable(v) and (not a.startswith("_")):
                if isinstance(v, SimpleClass):
                    s = f"{a}: {v.__module__}.{v.__class__.__name__} object"
                else:
                    s = f"{a}: {repr(v)}"
                attr.append(s)
        return (
            f"{self.__module__}.{self.__class__.__name__} object with attributes:\n\n"
            + "\n".join(attr)
        )

    def __repr__(self):
        return self.__str__()

    def __getattr__(self, attr):
        name = self.__class__.__name__
        raise AttributeError(
            f"'{name}' object has no attribute '{attr}'. See valid attributes below.\n{self.__doc__}"
        )


class IterableSimpleNamespace(SimpleNamespace):
    def __iter__(self):
        return iter(vars(self).items())

    def __str__(self):
        return "\n".join((f"{k}={v}" for k, v in vars(self).items()))

    def __getattr__(self, attr):
        name = self.__class__.__name__
        raise AttributeError(
            f"\n            '{name}' object has no attribute '{attr}'. This may be caused by a modified or out of date ultralytics\n            'default.yaml' file.\nPlease update your code with 'pip install -U ultralytics' and if necessary replace\n            {DEFAULT_CFG_PATH} with the latest version from\n            https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/default.yaml\n            "
        )

    def get(self, key, default=None):
        return getattr(self, key, default)


def plt_settings(rcparams=None, backend="Agg"):
    if rcparams is None:
        rcparams = {"font.size": 11}

    def decorator(func):
        def wrapper(*args, **kwargs):
            import matplotlib.pyplot as plt

            original_backend = plt.get_backend()
            switch = backend.lower() != original_backend.lower()
            if switch:
                plt.close("all")
                plt.switch_backend(backend)
            try:
                with plt.rc_context(rcparams):
                    result = func(*args, **kwargs)
            finally:
                if switch:
                    plt.close("all")
                    plt.switch_backend(original_backend)
            return result

        return wrapper

    return decorator


def set_logging(name="LOGGING_NAME", verbose=True):
    level = logging.INFO if verbose and RANK in {-1, 0} else logging.ERROR

    class PrefixFormatter(logging.Formatter):
        def format(self, record):
            if record.levelno == logging.WARNING:
                prefix = "WARNING ⚠️" if not WINDOWS else "WARNING"
                record.msg = f"{prefix} {record.msg}"
            elif record.levelno == logging.ERROR:
                prefix = "ERROR ❌" if not WINDOWS else "ERROR"
                record.msg = f"{prefix} {record.msg}"
            formatted_message = super().format(record)
            return emojis(formatted_message)

    formatter = PrefixFormatter("%(message)s")
    if WINDOWS and hasattr(sys.stdout, "encoding") and (sys.stdout.encoding != "utf-8"):
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            elif hasattr(sys.stdout, "buffer"):
                import io

                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
        except Exception:
            pass
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(level)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


LOGGER = set_logging(LOGGING_NAME, verbose=VERBOSE)
for logger in ("sentry_sdk", "urllib3.connectionpool"):
    logging.getLogger(logger).setLevel(logging.CRITICAL + 1)


def emojis(string=""):
    return string.encode().decode("ascii", "ignore") if WINDOWS else string


class ThreadingLocked:
    def __init__(self):
        self.lock = threading.Lock()

    def __call__(self, f):
        from functools import wraps

        @wraps(f)
        def decorated(*args, **kwargs):
            with self.lock:
                return f(*args, **kwargs)

        return decorated


class YAML:
    _instance = None

    @classmethod
    def _get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        import yaml

        self.yaml = yaml
        try:
            self.SafeLoader = yaml.CSafeLoader
            self.SafeDumper = yaml.CSafeDumper
        except (AttributeError, ImportError):
            self.SafeLoader = yaml.SafeLoader
            self.SafeDumper = yaml.SafeDumper

    @classmethod
    def save(cls, file="data.yaml", data=None, header=""):
        instance = cls._get_instance()
        if data is None:
            data = {}
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        valid_types = (int, float, str, bool, list, tuple, dict, type(None))
        for k, v in data.items():
            if not isinstance(v, valid_types):
                data[k] = str(v)
        with open(file, "w", errors="ignore", encoding="utf-8") as f:
            if header:
                f.write(header)
            instance.yaml.dump(
                data, f, sort_keys=False, allow_unicode=True, Dumper=instance.SafeDumper
            )

    @classmethod
    def load(cls, file="data.yaml", append_filename=False):
        instance = cls._get_instance()
        assert str(file).endswith((".yaml", ".yml")), f"Not a YAML file: {file}"
        with open(file, errors="ignore", encoding="utf-8") as f:
            s = f.read()
        try:
            data = instance.yaml.load(s, Loader=instance.SafeLoader) or {}
        except Exception:
            s = re.sub(
                "[^\\x09\\x0A\\x0D\\x20-\\x7E\\x85\\xA0-\\uD7FF\\uE000-\\uFFFD\\U00010000-\\U0010ffff]+",
                "",
                s,
            )
            data = instance.yaml.load(s, Loader=instance.SafeLoader) or {}
        if "None" in data.values():
            data = {k: None if v == "None" else v for k, v in data.items()}
        if append_filename:
            data["yaml_file"] = str(file)
        return data

    @classmethod
    def print(cls, yaml_file):
        instance = cls._get_instance()
        yaml_dict = (
            cls.load(yaml_file) if isinstance(yaml_file, (str, Path)) else yaml_file
        )
        dump = instance.yaml.dump(
            yaml_dict,
            sort_keys=False,
            allow_unicode=True,
            width=-1,
            Dumper=instance.SafeDumper,
        )
        LOGGER.info(f"Printing '{colorstr('bold', 'black', yaml_file)}'\n\n{dump}")


DEFAULT_CFG_DICT = YAML.load(DEFAULT_CFG_PATH)
DEFAULT_CFG_KEYS = DEFAULT_CFG_DICT.keys()
DEFAULT_CFG = IterableSimpleNamespace(**DEFAULT_CFG_DICT)


def read_device_model() -> str:
    return platform.release().lower()


def is_ubuntu() -> bool:
    try:
        with open("/etc/os-release") as f:
            return "ID=ubuntu" in f.read()
    except FileNotFoundError:
        return False


def is_colab():
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_BACKEND_VERSION" in os.environ


def is_kaggle():
    return (
        os.environ.get("PWD") == "/kaggle/working"
        and os.environ.get("KAGGLE_URL_BASE") == "https://www.kaggle.com"
    )


def is_jupyter():
    return IS_COLAB or IS_KAGGLE


def is_runpod():
    return "RUNPOD_POD_ID" in os.environ


def is_docker() -> bool:
    try:
        return os.path.exists("/.dockerenv")
    except Exception:
        return False


def is_raspberrypi() -> bool:
    return "rpi" in DEVICE_MODEL


def is_jetson() -> bool:
    return "tegra" in DEVICE_MODEL


def is_online() -> bool:
    try:
        assert str(os.getenv("YOLO_OFFLINE", "")).lower() != "true"
        import socket

        for dns in ("1.1.1.1", "8.8.8.8"):
            socket.create_connection(address=(dns, 80), timeout=2.0).close()
            return True
    except Exception:
        return False


def is_pip_package(filepath: str = __name__) -> bool:
    import importlib.util

    spec = importlib.util.find_spec(filepath)
    return spec is not None and spec.origin is not None


def is_dir_writeable(dir_path: Union[str, Path]) -> bool:
    return os.access(str(dir_path), os.W_OK)


def is_pytest_running():
    return (
        "PYTEST_CURRENT_TEST" in os.environ
        or "pytest" in sys.modules
        or "pytest" in Path(ARGV[0]).stem
    )


def is_github_action_running() -> bool:
    return (
        "GITHUB_ACTIONS" in os.environ
        and "GITHUB_WORKFLOW" in os.environ
        and ("RUNNER_OS" in os.environ)
    )


def get_git_dir():
    for d in Path(__file__).parents:
        if (d / ".git").is_dir():
            return d


def is_git_dir():
    return GIT_DIR is not None


def get_git_origin_url():
    if IS_GIT_DIR:
        try:
            origin = subprocess.check_output(
                ["git", "config", "--get", "remote.origin.url"]
            )
            return origin.decode().strip()
        except subprocess.CalledProcessError:
            return None


def get_git_branch():
    if IS_GIT_DIR:
        try:
            origin = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"]
            )
            return origin.decode().strip()
        except subprocess.CalledProcessError:
            return None


def get_default_args(func):
    signature = inspect.signature(func)
    return {
        k: v.default
        for k, v in signature.parameters.items()
        if v.default is not inspect.Parameter.empty
    }


def get_ubuntu_version():
    if is_ubuntu():
        try:
            with open("/etc/os-release") as f:
                return re.search('VERSION_ID="(\\d+\\.\\d+)"', f.read())[1]
        except (FileNotFoundError, AttributeError):
            return None


def get_user_config_dir(sub_dir="Ultralytics"):
    if WINDOWS:
        path = Path.home() / "AppData" / "Roaming" / sub_dir
    elif MACOS:
        path = Path.home() / "Library" / "Application Support" / sub_dir
    elif LINUX:
        path = Path.home() / ".config" / sub_dir
    else:
        raise ValueError(f"Unsupported operating system: {platform.system()}")
    if not is_dir_writeable(path.parent):
        LOGGER.warning(
            f"user config directory '{path}' is not writeable, defaulting to '/tmp' or CWD.Alternatively you can define a YOLO_CONFIG_DIR environment variable for this path."
        )
        path = (
            Path("/tmp") / sub_dir
            if is_dir_writeable("/tmp")
            else Path().cwd() / sub_dir
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


DEVICE_MODEL = read_device_model()
ONLINE = False
IS_COLAB = is_colab()
IS_KAGGLE = is_kaggle()
IS_DOCKER = is_docker()
IS_JETSON = is_jetson()
IS_JUPYTER = is_jupyter()
IS_PIP_PACKAGE = is_pip_package()
IS_RASPBERRYPI = is_raspberrypi()
GIT_DIR = get_git_dir()
IS_GIT_DIR = is_git_dir()
USER_CONFIG_DIR = Path(os.getenv("YOLO_CONFIG_DIR") or get_user_config_dir())
SETTINGS_FILE = USER_CONFIG_DIR / "settings.json"


def colorstr(*input):
    *args, string = input if len(input) > 1 else ("blue", "bold", input[0])
    colors = {
        "black": "\x1b[30m",
        "red": "\x1b[31m",
        "green": "\x1b[32m",
        "yellow": "\x1b[33m",
        "blue": "\x1b[34m",
        "magenta": "\x1b[35m",
        "cyan": "\x1b[36m",
        "white": "\x1b[37m",
        "bright_black": "\x1b[90m",
        "bright_red": "\x1b[91m",
        "bright_green": "\x1b[92m",
        "bright_yellow": "\x1b[93m",
        "bright_blue": "\x1b[94m",
        "bright_magenta": "\x1b[95m",
        "bright_cyan": "\x1b[96m",
        "bright_white": "\x1b[97m",
        "end": "\x1b[0m",
        "bold": "\x1b[1m",
        "underline": "\x1b[4m",
    }
    return "".join((colors[x] for x in args)) + f"{string}" + colors["end"]


def remove_colorstr(input_string):
    ansi_escape = re.compile("\\x1B\\[[0-9;]*[A-Za-z]")
    return ansi_escape.sub("", input_string)


class TryExcept(contextlib.ContextDecorator):
    def __init__(self, msg="", verbose=True):
        self.msg = msg
        self.verbose = verbose

    def __enter__(self):
        pass

    def __exit__(self, exc_type, value, traceback):
        if self.verbose and value:
            LOGGER.warning(f"{self.msg}{(': ' if self.msg else '')}{value}")
        return True


class Retry(contextlib.ContextDecorator):
    def __init__(self, times=3, delay=2):
        self.times = times
        self.delay = delay
        self._attempts = 0

    def __call__(self, func):
        def wrapped_func(*args, **kwargs):
            self._attempts = 0
            while self._attempts < self.times:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    self._attempts += 1
                    LOGGER.warning(f"Retry {self._attempts}/{self.times} failed: {e}")
                    if self._attempts >= self.times:
                        raise e
                    time.sleep(self.delay * 2**self._attempts)

        return wrapped_func


def threaded(func):
    def wrapper(*args, **kwargs):
        if kwargs.pop("threaded", True):
            thread = threading.Thread(
                target=func, args=args, kwargs=kwargs, daemon=True
            )
            thread.start()
            return thread
        else:
            return func(*args, **kwargs)

    return wrapper


def deprecation_warn(arg, new_arg=None):
    msg = f"'{arg}' is deprecated and will be removed in in the future."
    if new_arg is not None:
        msg += f" Use '{new_arg}' instead."
    LOGGER.warning(msg)


def clean_url(url):
    url = Path(url).as_posix().replace(":/", "://")
    return unquote(url).split("?", 1)[0]


def url2file(url):
    return Path(clean_url(url)).name


def vscode_msg(ext="ultralytics.ultralytics-snippets") -> str:
    path = (
        USER_CONFIG_DIR.parents[2] if WINDOWS else USER_CONFIG_DIR.parents[1]
    ) / ".vscode/extensions"
    obs_file = path / ".obsolete"
    installed = any(path.glob(f"{ext}*")) and ext not in (
        obs_file.read_text("utf-8") if obs_file.exists() else ""
    )
    url = "https://docs.ultralytics.com/integrations/vscode"
    return (
        ""
        if installed
        else f"{colorstr('VS Code:')} view Ultralytics VS Code Extension ⚡ at {url}"
    )


PREFIX = colorstr("Ultralytics: ")
SETTINGS = {
    "datasets_dir": str(ROOT.parent / "datasets"),
    "weights_dir": str(ROOT.parent / "weights"),
    "runs_dir": str(ROOT.parent / "runs"),
    "sync": False,
    "tensorboard": False,
}
PERSISTENT_CACHE = {}
DATASETS_DIR = Path(SETTINGS["datasets_dir"])
WEIGHTS_DIR = Path(SETTINGS["weights_dir"])
RUNS_DIR = Path(SETTINGS["runs_dir"])
ENVIRONMENT = (
    "Colab"
    if IS_COLAB
    else "Kaggle"
    if IS_KAGGLE
    else "Jupyter"
    if IS_JUPYTER
    else "Docker"
    if IS_DOCKER
    else platform.system()
)
TESTS_RUNNING = is_pytest_running() or is_github_action_running()
torch.load = torch_load
torch.save = torch_save
if WINDOWS:
    cv2.imread, cv2.imwrite, cv2.imshow = (imread, imwrite, imshow)
