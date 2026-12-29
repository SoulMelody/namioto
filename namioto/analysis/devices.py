# SPDX-License-Identifier: AGPL-3.0-only
"""Where a model runs: one registry of the devices the program can offer.

A device names the ONNX Runtime providers that put a model on it (plus `torch`, the PyTorch device
torch models use when the two differ, as for torchvulkan), the runtime a person would have to
install and what to do when that runtime is missing. The settings spec reads the keys and labels,
`model_store` its provider lists, the settings window asks `available` / `missing` whether the
runtime is there, `validate` says whether a run can open a model at all, and a run's CPU/GPU choice
is turned into a device key by `resolve`. ONNX Runtime is imported only inside `installed` and
`validate`, so the GUI's startup path stays free of it. A provider that ships as a plugin is named
by its module in `plugin`; it has to be registered before the runtime offers it, which `installed`
does as a side effect.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import pathlib
import sys
from dataclasses import dataclass

# what a run asks for; the GPU one is turned into a device key by `resolve`
RUN_CHOICES = ("cpu", "gpu")
RUN_LABELS = ("CPU", "GPU")
# the WebGPU provider's own hint for which of the machine's GPUs to put the work on: it defaults to
# the discrete one, and asking for the integrated one is how a run is made lighter
POWER_PREFERENCES = ("high-performance", "low-power")
POWER_LABELS = ("High performance", "Low power")
# the settings value that lets a GPU run pick the first device whose runtime is installed
AUTO = ""


@dataclass(frozen=True)
class Device:
    key: str
    label: str
    kind: str  # cpu or gpu
    providers: tuple[str, ...]
    runtime: str = ""  # the runtime a person would install, named for one
    hint: str = ""  # what to do when that runtime is missing
    plugin: str = ""  # the module a plugin execution provider comes from, empty for a built-in one
    torch: str = "cpu"  # the PyTorch device a run on this device uses (cpu, cuda or vulkan)


DEVICES: tuple[Device, ...] = (
    Device("cpu", "CPU", "cpu", ("CPUExecutionProvider",)),
    Device(
        "cuda",
        "CUDA",
        "gpu",
        ("CUDAExecutionProvider", "CPUExecutionProvider"),
        runtime="NVIDIA CUDA",
        hint="install an onnxruntime build with the CUDA provider",
        torch="cuda",
    ),
    # one Vulkan entry drives both backends: ONNX models run on the WebGPU plugin EP (itself on
    # Vulkan), PyTorch models on torchvulkan's native `vulkan` device
    Device(
        "vulkan",
        "Vulkan",
        "gpu",
        ("WebGpuExecutionProvider", "CPUExecutionProvider"),
        runtime="Vulkan",
        hint="comes with namioto[vulkan] and needs a working Vulkan driver on a GPU with the required features",
        plugin="onnxruntime_ep_webgpu",
        torch="vulkan",
    ),
    # Apple Silicon's MLX stack: ONNX models on the MLX plugin EP, PyTorch models on MPS
    Device(
        "mlx",
        "MLX",
        "gpu",
        ("MLXExecutionProvider", "CPUExecutionProvider"),
        runtime="MLX",
        hint="comes with namioto[cpu] on Apple Silicon and needs macOS 14 or later",
        plugin="onnxruntime_ep_mlx",
        torch="mps",
    ),
)
KEYS = tuple(device.key for device in DEVICES)
# `webgpu` was its own GPU key before it merged into `vulkan`; old settings and callers still name it
_ALIASES = {"webgpu": "vulkan"}
LABELS = tuple(device.label for device in DEVICES)
GPU_KEYS = tuple(device.key for device in DEVICES if device.kind == "gpu")
GPU_LABELS = tuple(device.label for device in DEVICES if device.kind == "gpu")
PROVIDERS = {device.key: device.providers for device in DEVICES}


def get(key: str) -> Device:
    key = _ALIASES.get(key, key)
    for device in DEVICES:
        if device.key == key:
            return device
    raise ValueError(f"unknown device {key!r}, expected one of {', '.join(KEYS)}")


def providers(key: str) -> tuple[str, ...]:
    """The ONNX Runtime providers a device runs with, its own first and the CPU as the fallback."""
    return get(key).providers


def provider_options(name: str) -> dict[str, str]:
    """The provider options a session opens with, empty for a provider that takes none.

    The WebGPU provider takes `powerPreference`, the hint that decides which of the machine's GPUs
    actually runs the model: a plugin device does not name one of its own, so which device it is
    handed says nothing about the GPU behind it.
    """
    if name != "WebGpuExecutionProvider":
        return {}
    from namioto import settings as store  # the spec table imports this module, so import it late

    return {"powerPreference": store.load().devices.power}


def installed() -> tuple[str, ...]:
    """The providers the ONNX Runtime on this machine can run with; imports it, never at startup.

    A plugin provider is put up here too: the runtime only lists one once its library is registered,
    so a check that skipped it would call a device that is there missing.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return ()
    _register(ort)
    return tuple(ort.get_available_providers())


# the plugin libraries already put up; the runtime refuses a second registration of one
_REGISTERED: set[str] = set()


# handles returned by `os.add_dll_directory` / `ctypes.CDLL` must stay alive as long as the process
_DLL_HANDLES: list[object] = []
_DLL_PATHS: set[str] = set()
_CUDA_READY = False


def prepare_cuda_runtime() -> None:
    """Make pip-installed and torch-bundled CUDA/cuDNN libraries findable by ONNX Runtime, once.

    cuDNN 9 is loaded lazily by the CUDA provider (`LoadLibrary` on Windows, `dlopen` on Linux),
    which does not search site-packages directly. The PyTorch CUDA wheel keeps its libraries in
    `torch/lib`, while the `nvidia-*` wheels keep theirs in `nvidia/*/bin` (Windows) or
    `nvidia/*/lib` (Linux). On Linux `LD_LIBRARY_PATH` is only read at process startup, so the
    libraries are also preloaded with `RTLD_GLOBAL` and `LD_LIBRARY_PATH` is updated for children.
    """
    global _CUDA_READY
    if _CUDA_READY or sys.platform not in ("win32", "linux"):
        return
    _CUDA_READY = True

    import ctypes

    lib_dirs: list[pathlib.Path] = []
    bin_dirs: list[pathlib.Path] = []
    spec = importlib.util.find_spec("torch")
    if spec and spec.submodule_search_locations:
        root = pathlib.Path(spec.submodule_search_locations[0])
        lib_dirs.append(root / "lib")
        bin_dirs.append(root / "bin")
    nvidia_spec = importlib.util.find_spec("nvidia")
    if nvidia_spec and nvidia_spec.submodule_search_locations:
        for base in nvidia_spec.submodule_search_locations:
            for sub in pathlib.Path(base).iterdir():
                lib_dirs.extend((sub / "lib", sub))
                bin_dirs.append(sub / "bin")

    if sys.platform == "win32":
        candidates = bin_dirs + lib_dirs
        for directory in candidates:
            if directory.is_dir() and str(directory) not in _DLL_PATHS:
                _DLL_PATHS.add(str(directory))
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
        return

    dirs = [d for d in lib_dirs if d.is_dir()]
    if dirs:
        prefix = os.pathsep.join(str(d) for d in dirs)
        os.environ["LD_LIBRARY_PATH"] = prefix + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")

    # base CUDA runtime/math libraries before cuDNN; repeat passes resolve remaining inter-library deps
    patterns = ("libcudart.so*", "libcublasLt.so*", "libcublas.so*", "libcufft.so*", "libcurand.so*", "libcudnn*.so*")
    libraries: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for pattern in patterns:
        for directory in dirs:
            for candidate in sorted(directory.glob(pattern)):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    libraries.append(resolved)
    pending = libraries
    for _ in range(4):
        failed: list[pathlib.Path] = []
        for library in pending:
            try:
                _DLL_HANDLES.append(ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL))
            except OSError:
                failed.append(library)
        if len(failed) == len(pending):
            break
        pending = failed


def _register(ort) -> None:
    """Bring up the plugin execution providers this registry names; one not installed is left out."""
    for device in DEVICES:
        if not device.plugin or device.key in _REGISTERED:
            continue
        try:
            plugin = importlib.import_module(device.plugin)
            # WebGPU names the helper `get_library_path()`; MLX names it `library_path()`
            path_fn = getattr(plugin, "get_library_path", None) or plugin.library_path
            library = path_fn()
        except (ImportError, AttributeError, RuntimeError, FileNotFoundError):
            continue
        # stable library names for the plugins, independent of the UI-facing device key
        if device.plugin == "onnxruntime_ep_webgpu":
            library_key = "webgpu"
        elif device.plugin == "onnxruntime_ep_mlx":
            library_key = "mlx"
        else:
            library_key = device.key
        ort.register_execution_provider_library(library_key, library)
        _REGISTERED.add(device.key)


# what the interface says when a run cannot open a model; kept as the English a catalog can key on,
# since the interface is the side that translates it
MISSING_RUNTIME = "ONNX Runtime is not installed; install namioto[cpu], namioto[cuda] or namioto[vulkan] and restart"
MIXED_RUNTIME = (
    "two onnxruntime builds are installed; remove all but one and reinstall "
    "namioto[cpu], namioto[cuda] or namioto[vulkan]"
)


def validate() -> str | None:
    """What is wrong with the runtime a run needs, or None when one can go ahead.

    The CPU build is an optional dependency, so a machine may hold no ONNX Runtime at all; and two
    builds that provide the same `onnxruntime` module may have been installed over each other, which
    installs cleanly yet leaves one of them half-overwritten. Either is said before a model is loaded.
    """
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, OSError):
        return MISSING_RUNTIME
    if len(_owners()) > 1:
        return MIXED_RUNTIME
    return None


def _owners() -> tuple[str, ...]:
    """The distributions providing the `onnxruntime` module; more than one is a broken install."""
    from importlib.metadata import packages_distributions

    return tuple(packages_distributions().get("onnxruntime", ()))


def mps_available() -> bool:
    """Whether PyTorch's Metal (MPS) backend is built and a Metal device answers."""
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def missing(key: str) -> tuple[str, ...]:
    """The providers and torch runtime a device needs that this machine does not have."""
    found = installed()
    gaps = [name for name in get(key).providers if name not in found]
    torch_kind = get(key).torch
    if torch_kind == "vulkan" and not vulkan_available():
        gaps.append("torchvulkan")
    elif torch_kind == "mps" and not mps_available():
        gaps.append("mps")
    return tuple(gaps)


def available(key: str) -> bool:
    """Whether a device can be used at all: its backends decide, not a CPU fallback."""
    device = get(key)
    if get(key).providers[0] not in installed():
        return False
    if device.torch == "vulkan":
        return vulkan_available()
    if device.torch == "mps":
        return mps_available()
    return True


def vulkan_available() -> bool:
    """Whether `torchvulkan` is installed and a GPU with its required Vulkan features answers."""
    try:
        import torchvulkan
    except Exception:  # missing package, or a native loader failure on an unsupported machine
        return False
    try:
        return bool(torchvulkan.is_available())
    except Exception:
        return False


def torch_target(key: str) -> str:
    """The PyTorch device string (`cpu`, `cuda`, `vulkan` or `mps`) for a device key.

    Importing `torchvulkan` is what registers PyTorch's `vulkan` device, so it happens here before
    any caller calls `.to("vulkan")`; an unavailable GPU always falls back to `"cpu"`.
    """
    key = _ALIASES.get(key, key)
    backend = get(key).torch if key in KEYS else (key if key in ("cpu", "cuda", "vulkan", "mps") else "cpu")
    if backend == "cuda":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    if backend == "mps":
        return "mps" if mps_available() else "cpu"
    if backend == "vulkan":
        if not vulkan_available():
            return "cpu"
        import torchvulkan  # noqa: F401  (importing registers torch's `vulkan` device backend)

        return "vulkan"
    return "cpu"


def first_available_gpu() -> str:
    """The first GPU device whose runtime is installed, or the first GPU there is when none is."""
    for key in GPU_KEYS:
        if available(key):
            return key
    return GPU_KEYS[0]


def configured_gpu() -> str:
    """The GPU device a GPU run stands for: the one settings name, or the first available for auto."""
    from namioto import settings as store

    key = _ALIASES.get(store.load().devices.gpu, store.load().devices.gpu)
    return key if key in GPU_KEYS else first_available_gpu()


def resolve(choice: str) -> str:
    """The device key a run's CPU/GPU choice stands for; an unavailable GPU falls back to the CPU."""
    if choice != "gpu":
        return "cpu"
    key = configured_gpu()
    return key if available(key) else "cpu"
