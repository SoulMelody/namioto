# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the device registry: what a device is, and how a CPU/GPU choice reaches one."""

from __future__ import annotations

import ctypes
import os
import sys
import types
from pathlib import Path

import pytest

from namioto import settings as store
from namioto.analysis import devices


def test_every_device_names_the_provider_it_runs_with() -> None:
    assert devices.providers("cpu") == ("CPUExecutionProvider",)
    assert devices.providers("cuda") == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert devices.providers("webgpu") == ("WebGpuExecutionProvider", "CPUExecutionProvider")
    with pytest.raises(ValueError, match="unknown device"):
        devices.providers("gpu")


def test_a_gpu_device_is_told_apart_from_the_cpu() -> None:
    assert tuple(device.key for device in devices.DEVICES if device.kind == "gpu") == devices.GPU_KEYS
    assert devices.GPU_KEYS == ("cuda", "webgpu", "directml", "mlx", "openvino")
    assert devices.get("cpu").kind == "cpu"
    assert devices.AUTO not in devices.KEYS


def test_webgpu_uses_both_the_onnx_plugin_and_torch_webgpu(monkeypatch) -> None:
    entry = devices.get("webgpu")
    assert entry.kind == "gpu" and entry.torch == "webgpu"
    assert entry.label == entry.runtime == "WebGPU"
    assert entry.plugin == "onnxruntime_ep_webgpu"
    assert store.FIELD_SPECS[("devices", "gpu")].choices == ("", "cuda", "webgpu", "directml", "mlx", "openvino")
    assert devices.get("vulkan") is entry

    monkeypatch.setattr(devices, "installed", lambda: ("WebGpuExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setattr(devices, "_prepare_webgpu_runtime", lambda: None)
    backend = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch_webgpu", types.SimpleNamespace(webgpu=backend))
    assert devices.available("webgpu") is True
    assert devices.missing("webgpu") == ()
    assert devices.torch_target("webgpu") == devices.torch_target("vulkan") == "webgpu"

    backend.is_available = lambda: False
    assert devices.available("webgpu") is False
    assert devices.missing("webgpu") == ("torch-webgpu",)
    assert devices.torch_target("webgpu") == devices.torch_target("vulkan") == "cpu"

    backend.is_available = lambda: True
    monkeypatch.setattr(devices, "installed", lambda: ("CPUExecutionProvider",))
    assert devices.available("webgpu") is False
    assert devices.missing("webgpu") == ("WebGpuExecutionProvider",)
    assert devices.torch_target("webgpu") == "webgpu"


def test_webgpu_availability_survives_missing_extension_or_driver(monkeypatch) -> None:
    monkeypatch.setattr(devices, "_prepare_webgpu_runtime", lambda: None)
    monkeypatch.setitem(sys.modules, "torch_webgpu", None)
    assert devices.torch_target("webgpu") == "cpu"

    def broken_loader():
        raise OSError("missing driver")

    monkeypatch.setattr(devices, "_prepare_webgpu_runtime", broken_loader)
    assert devices.webgpu_available() is False


@pytest.mark.parametrize(
    ("backend", "has_vulkan", "expected"),
    [(None, True, "vulkan"), (None, False, "d3d12"), ("d3d12", True, "d3d12"), ("vulkan", False, "vulkan")],
)
def test_windows_webgpu_preloads_driver_libraries_once(monkeypatch, tmp_path, backend, has_vulkan, expected) -> None:
    system = tmp_path / "System32"
    system.mkdir()
    if has_vulkan:
        (system / "vulkan-1.dll").touch()
    monkeypatch.setattr(sys, "platform", "win32")
    env = {"WINDIR": str(tmp_path)}
    if backend:
        env["TORCH_WEBGPU_BACKEND"] = backend
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(devices, "_DLL_HANDLES", [])
    monkeypatch.setattr(devices, "_DLL_PATHS", set())
    monkeypatch.setattr(ctypes, "WinDLL", Path, raising=False)
    devices._prepare_webgpu_runtime()
    devices._prepare_webgpu_runtime()
    assert os.environ["TORCH_WEBGPU_BACKEND"] == expected
    libraries = (
        ["vulkan-1.dll"] if expected == "vulkan" else ["DXGI.dll", "d3dcompiler_47.dll", "d3d12.dll", "D3D11.dll"]
    )
    loaded = devices._DLL_HANDLES
    assert loaded == [system / name for name in libraries]


def test_non_windows_webgpu_keeps_native_defaults(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("TORCH_WEBGPU_BACKEND", raising=False)
    devices._prepare_webgpu_runtime()
    assert "TORCH_WEBGPU_BACKEND" not in os.environ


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


def test_openvino_device_pairs_the_openvino_plugin_with_torch_xpu(monkeypatch) -> None:
    entry = devices.get("openvino")
    assert entry.kind == "gpu" and entry.torch == "xpu"
    assert entry.providers == ("OpenVINOExecutionProvider", "CPUExecutionProvider")
    assert entry.plugin == "onnxruntime_ep_openvino"
    assert "intel" in entry.hint

    monkeypatch.setattr(devices, "installed", lambda: ("OpenVINOExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setattr(devices, "xpu_available", lambda: True)
    assert devices.available("openvino") is True and devices.missing("openvino") == ()
    assert devices.torch_target("openvino") == "xpu"

    monkeypatch.setattr(devices, "xpu_available", lambda: False)
    assert devices.available("openvino") is False and devices.missing("openvino") == ("torch-xpu",)
    assert devices.torch_target("openvino") == "cpu"

    monkeypatch.setattr(devices, "installed", lambda: ("CPUExecutionProvider",))
    assert devices.available("openvino") is False


def test_xpu_availability_survives_a_cpu_build_of_torch(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert devices.xpu_available() is False


def test_directml_device_routes_onnx_to_dml_and_torch_to_webgpu(monkeypatch) -> None:
    entry = devices.get("directml")
    assert entry.providers == ("DmlExecutionProvider", "CPUExecutionProvider")
    assert entry.plugin == ""  # built into onnxruntime-windowsml, never a plugin library
    assert entry.torch == "webgpu"
    assert devices.torch_target("directml") == devices.torch_target("webgpu")
    monkeypatch.setattr(devices, "webgpu_available", lambda: True)
    assert devices.torch_target("directml") == "webgpu"
    monkeypatch.setattr(devices, "webgpu_available", lambda: False)
    assert devices.torch_target("directml") == "cpu"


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
    monkeypatch.setattr(devices, "available", lambda key: key == "webgpu")
    assert devices.first_available_gpu() == "webgpu"

    monkeypatch.setattr(devices, "available", lambda key: False)
    assert devices.first_available_gpu() == devices.GPU_KEYS[0]  # nothing to pick from, so the first


def test_the_setting_names_the_gpu(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NAMIOTO_SETTINGS", str(tmp_path / "settings.json"))
    saved = store.Settings()
    store.set_value(saved, "devices", "gpu", "webgpu")
    store.save(saved)

    assert devices.configured_gpu() == "webgpu"


def test_a_saved_vulkan_choice_migrates_before_validation(monkeypatch, tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"devices": {"gpu": "vulkan", "power": "low-power"}}', encoding="utf-8")
    monkeypatch.setenv("NAMIOTO_SETTINGS", str(settings_file))
    monkeypatch.setattr(devices, "available", lambda key: key == "cuda")
    settings = store.load()
    assert settings.devices.gpu == devices.configured_gpu() == "webgpu"
    assert settings.devices.power == "low-power"
    assert store.to_dict(settings)["devices"]["gpu"] == "webgpu"
    assert store.from_dict({"devices": {"gpu": []}}).devices.gpu == devices.AUTO

    store.set_value(settings, "devices", "gpu", "vulkan")
    assert settings.devices.gpu == "webgpu"
    settings.devices.gpu = "vulkan"
    assert store.to_dict(settings)["devices"]["gpu"] == "webgpu"
    monkeypatch.setattr(store, "load", lambda: settings)
    assert devices.configured_gpu() == "webgpu"


def test_an_auto_setting_takes_the_first_available_gpu(monkeypatch) -> None:
    monkeypatch.setattr(devices, "available", lambda key: key == "webgpu")
    assert devices.configured_gpu() == "webgpu"


def test_a_run_choice_resolves_through_the_setting(monkeypatch) -> None:
    monkeypatch.setattr(devices, "configured_gpu", lambda: "webgpu")
    monkeypatch.setattr(devices, "available", lambda key: True)
    assert devices.resolve("cpu") == "cpu"
    assert devices.resolve("gpu") == "webgpu"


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
