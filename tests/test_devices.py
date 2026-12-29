# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the device registry: what a device is, and how a CPU/GPU choice reaches one."""

from __future__ import annotations

import sys
import types

import pytest

from namioto import settings as store
from namioto.analysis import devices


def test_every_device_names_the_provider_it_runs_with() -> None:
    assert devices.providers("cpu") == ("CPUExecutionProvider",)
    assert devices.providers("cuda") == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert devices.providers("vulkan") == ("WebGpuExecutionProvider", "CPUExecutionProvider")
    with pytest.raises(ValueError, match="unknown device"):
        devices.providers("gpu")


def test_a_gpu_device_is_told_apart_from_the_cpu() -> None:
    assert tuple(device.key for device in devices.DEVICES if device.kind == "gpu") == devices.GPU_KEYS
    assert devices.GPU_KEYS == ("cuda", "vulkan", "mlx")
    assert devices.get("cpu").kind == "cpu"
    assert devices.AUTO not in devices.KEYS


def test_the_vulkan_device_drives_webgpu_for_onnx_and_torchvulkan_for_torch(monkeypatch) -> None:
    assert devices.get("vulkan").kind == "gpu"
    assert devices.get("vulkan").plugin == "onnxruntime_ep_webgpu"
    assert devices.providers("vulkan") == ("WebGpuExecutionProvider", "CPUExecutionProvider")
    assert "vulkan" in store.FIELD_SPECS[("devices", "gpu")].choices
    assert "webgpu" not in store.FIELD_SPECS[("devices", "gpu")].choices
    # the old setting value still reads as the merged device
    assert devices.get("webgpu") is devices.get("vulkan")

    monkeypatch.setattr(devices, "installed", lambda: ("WebGpuExecutionProvider", "CPUExecutionProvider"))
    module = types.ModuleType("torchvulkan")
    module.is_available = lambda: True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchvulkan", module)
    assert devices.vulkan_available() is True
    assert devices.available("vulkan") is True
    assert devices.missing("vulkan") == ()
    assert devices.torch_target("vulkan") == "vulkan"  # string only: torch.device() is never called on a fake

    module.is_available = lambda: False  # type: ignore[attr-defined]
    assert devices.available("vulkan") is False
    assert devices.missing("vulkan") == ("torchvulkan",)
    assert devices.torch_target("vulkan") == "cpu"
    assert devices.torch_target("webgpu") == "cpu"  # legacy alias follows the same availability rule

    # WebGPU plugin absent while torchvulkan works: ONNX has no WebGPU backend, so still unavailable
    module.is_available = lambda: True  # type: ignore[attr-defined]
    monkeypatch.setattr(devices, "installed", lambda: ("CPUExecutionProvider",))
    assert devices.available("vulkan") is False
    assert devices.missing("vulkan") == ("WebGpuExecutionProvider",)


def test_vulkan_availability_survives_a_broken_native_loader(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torchvulkan", None)
    assert devices.vulkan_available() is False
    assert devices.torch_target("vulkan") == "cpu"


def test_the_mlx_device_pairs_the_mlx_plugin_with_pytorch_mps(monkeypatch) -> None:
    entry = devices.get("mlx")
    assert entry.kind == "gpu" and entry.torch == "mps"
    assert entry.providers == ("MLXExecutionProvider", "CPUExecutionProvider")
    assert entry.plugin == "onnxruntime_ep_mlx"

    monkeypatch.setattr(devices, "installed", lambda: ("MLXExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setattr(devices, "mps_available", lambda: True)
    assert devices.available("mlx") is True and devices.missing("mlx") == ()
    assert devices.torch_target("mlx") == "mps"

    monkeypatch.setattr(devices, "mps_available", lambda: False)
    assert devices.available("mlx") is False and devices.missing("mlx") == ("mps",)
    assert devices.torch_target("mlx") == "cpu"


def test_the_mlx_plugin_registers_through_library_path_with_a_stable_library_key(monkeypatch) -> None:
    module = types.ModuleType("onnxruntime_ep_mlx")
    module.library_path = lambda: "/lib/libonnxruntime_mlx_ep.dylib"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_mlx", module)
    monkeypatch.setattr(devices, "_REGISTERED", set())
    calls = []

    class Runtime:
        @staticmethod
        def get_available_providers():
            return ("MLXExecutionProvider", "CPUExecutionProvider")

        @staticmethod
        def register_execution_provider_library(name, path):
            calls.append((name, path))

    monkeypatch.setitem(sys.modules, "onnxruntime", Runtime)
    assert "MLXExecutionProvider" in devices.installed()
    assert ("mlx", "/lib/libonnxruntime_mlx_ep.dylib") in calls


def test_torch_target_maps_the_existing_devices(monkeypatch) -> None:
    assert devices.torch_target("cpu") == "cpu"

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.torch_target("cuda") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert devices.torch_target("cuda") == "cpu"


def test_availability_reads_what_the_runtime_was_built_with(monkeypatch) -> None:
    monkeypatch.setattr(devices, "installed", lambda: ("CPUExecutionProvider",))
    assert devices.available("cpu") is True
    assert devices.available("cuda") is False
    assert devices.missing("cuda") == ("CUDAExecutionProvider",)

    monkeypatch.setattr(devices, "installed", lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert devices.available("cuda") is True
    assert devices.missing("cuda") == ()


def test_the_first_available_gpu_skips_what_is_not_there(monkeypatch) -> None:
    monkeypatch.setattr(devices, "available", lambda key: key == "vulkan")
    assert devices.first_available_gpu() == "vulkan"

    monkeypatch.setattr(devices, "available", lambda key: False)
    assert devices.first_available_gpu() == devices.GPU_KEYS[0]  # nothing to pick from, so the first


def test_the_setting_names_the_gpu(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NAMIOTO_SETTINGS", str(tmp_path / "settings.json"))
    saved = store.Settings()
    store.set_value(saved, "devices", "gpu", "vulkan")
    store.save(saved)

    assert devices.configured_gpu() == "vulkan"


def test_an_old_webgpu_setting_maps_to_vulkan(monkeypatch, tmp_path) -> None:
    # a hand-written or older config file still names `webgpu`; `from_dict` coerces to auto, and
    # `configured_gpu` itself also maps a raw `webgpu` value to `vulkan`
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"devices": {"gpu": "webgpu"}}', encoding="utf-8")
    monkeypatch.setenv("NAMIOTO_SETTINGS", str(settings_file))
    monkeypatch.setattr(devices, "available", lambda key: key == "vulkan")
    assert devices.configured_gpu() in devices.GPU_KEYS

    monkeypatch.setattr(store, "load", lambda: store.Settings())  # replace with an explicit raw key below
    settings = store.Settings()
    settings.devices.gpu = "webgpu"
    monkeypatch.setattr(store, "load", lambda: settings)
    assert devices.configured_gpu() == "vulkan"


def test_an_auto_setting_takes_the_first_available_gpu(monkeypatch) -> None:
    monkeypatch.setattr(devices, "available", lambda key: key == "vulkan")
    assert devices.configured_gpu() == "vulkan"


def test_a_run_choice_resolves_through_the_setting(monkeypatch) -> None:
    monkeypatch.setattr(devices, "configured_gpu", lambda: "vulkan")
    monkeypatch.setattr(devices, "available", lambda key: True)
    assert devices.resolve("cpu") == "cpu"
    assert devices.resolve("gpu") == "vulkan"


def test_the_webgpu_provider_is_told_which_gpu_to_prefer(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NAMIOTO_SETTINGS", str(tmp_path / "settings.json"))
    saved = store.Settings()
    store.set_value(saved, "devices", "power", "low-power")
    store.save(saved)

    assert devices.provider_options("WebGpuExecutionProvider") == {"powerPreference": "low-power"}
    assert devices.provider_options("CPUExecutionProvider") == {}


def test_a_gpu_that_is_not_there_falls_back_to_the_cpu(monkeypatch) -> None:
    monkeypatch.setattr(devices, "configured_gpu", lambda: "cuda")
    monkeypatch.setattr(devices, "available", lambda key: False)
    assert devices.resolve("gpu") == "cpu"


def test_a_working_runtime_has_nothing_to_report() -> None:
    assert devices.validate() is None


def test_a_missing_runtime_is_named(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert devices.validate() == devices.MISSING_RUNTIME


def test_a_mixed_runtime_is_named(monkeypatch) -> None:
    monkeypatch.setattr(devices, "_owners", lambda: ("onnxruntime", "onnxruntime-gpu"))
    assert devices.validate() == devices.MIXED_RUNTIME


def test_a_plugin_provider_is_registered_before_it_is_listed(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []
    plugin = types.ModuleType("onnxruntime_ep_webgpu")
    plugin.get_library_path = lambda: "/lib/plugin.so"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    monkeypatch.setattr(devices, "_REGISTERED", set())

    class Runtime:
        @staticmethod
        def get_available_providers():
            return ("WebGpuExecutionProvider", "CPUExecutionProvider")

        @staticmethod
        def register_execution_provider_library(name, path):
            calls.append((name, path))

    monkeypatch.setitem(sys.modules, "onnxruntime", Runtime)
    assert "WebGpuExecutionProvider" in devices.installed()
    devices.installed()  # a second check must not register the same library again
    assert calls == [("webgpu", "/lib/plugin.so")]


def test_a_plugin_that_is_not_installed_is_simply_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", None)
    monkeypatch.setattr(devices, "_REGISTERED", set())

    class Runtime:
        @staticmethod
        def get_available_providers():
            return ("CPUExecutionProvider",)

    monkeypatch.setitem(sys.modules, "onnxruntime", Runtime)
    assert "WebGpuExecutionProvider" not in devices.installed()
    assert devices.available("webgpu") is False
