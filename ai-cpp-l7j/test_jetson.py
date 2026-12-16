"""
Unit tests for Jetson lesson components.

Tests:
  - Unified memory allocation works on GPU
  - Fused kernel correctness (normalize + transpose)
  - Device detection function
  - Skips appropriately if no GPU or not on Jetson

Usage:
    pytest test_jetson.py -v
"""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import helpers with graceful fallback
# ---------------------------------------------------------------------------

try:
    import torch

    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_TORCH = False
    HAS_CUDA = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="No CUDA device available")


def _is_jetson():
    """Check if running on Jetson hardware."""
    model_path = Path("/proc/device-tree/model")
    if not model_path.exists():
        return False
    try:
        model_str = model_path.read_text().strip().rstrip("\x00").lower()
        return "jetson" in model_str or "nvidia" in model_str
    except OSError:
        return False


requires_jetson = pytest.mark.skipif(not _is_jetson(), reason="Not running on Jetson")


# ---------------------------------------------------------------------------
# Device detection tests
# ---------------------------------------------------------------------------

class TestDeviceDetection:
    """Tests for detect_jetson() and related helpers."""

    def test_detect_jetson_returns_dict_or_none(self):
        """detect_jetson() should return a dict on Jetson, None otherwise."""
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_jetson import detect_jetson

        result = detect_jetson()
        if _is_jetson():
            assert isinstance(result, dict)
            assert "model" in result
            assert "cuda_cores" in result
            assert "memory_total_mb" in result
        else:
            assert result is None

    def test_detect_jetson_model_string(self):
        """On Jetson, model string should contain 'jetson' or 'nvidia'."""
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_jetson import detect_jetson

        result = detect_jetson()
        if result is not None:
            model_lower = result["model"].lower()
            assert "jetson" in model_lower or "nvidia" in model_lower

    def test_detect_jetson_memory(self):
        """On Jetson, memory should be a positive integer."""
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_jetson import detect_jetson

        result = detect_jetson()
        if result is not None:
            assert isinstance(result["memory_total_mb"], int)
            assert result["memory_total_mb"] > 0

    @requires_jetson
    def test_power_mode_readable(self):
        """On Jetson, power mode should be readable via nvpmodel."""
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_jetson import _get_power_mode

        mode = _get_power_mode()
        # May be None if nvpmodel requires sudo, but should not raise
        assert mode is None or isinstance(mode, str)


COURSE_BENCHMARKS = Path(__file__).parent.parent / "course" / "jetson" / "jetson-benchmarks.py"
L7_BENCHMARK_CUDA_IPC = Path(__file__).parent.parent / "ai-cpp-l7" / "benchmark_cuda_ipc.py"
NV_TEGRA_RELEASE = (
    "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, "
    "EABI: aarch64, DATE: Wed Jan  8 01:49:37 UTC 2025\n"
)


def _load_detectors():
    sys.path.insert(0, str(Path(__file__).parent))
    import benchmark_jetson

    spec = importlib.util.spec_from_file_location("course_jetson_benchmarks", COURSE_BENCHMARKS)
    course = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course)
    return [benchmark_jetson, course]


@pytest.mark.parametrize("module_index", [0, 1], ids=["l7j", "course"])
class TestContainerDetection:
    def _patch(self, monkeypatch, tmp_path, module_index, model=None, release=None):
        module = _load_detectors()[module_index]
        model_path = tmp_path / "model"
        release_path = tmp_path / "nv_tegra_release"
        if model is not None:
            model_path.write_text(model)
        if release is not None:
            release_path.write_text(release)
        monkeypatch.setattr(module, "DEVICE_TREE_MODEL_PATH", model_path)
        monkeypatch.setattr(module, "TEGRA_RELEASE_PATH", release_path)
        return module

    def test_missing_device_tree_with_tegra_release_is_a_jetson(
        self, monkeypatch, tmp_path, module_index
    ):
        module = self._patch(monkeypatch, tmp_path, module_index, release=NV_TEGRA_RELEASE)
        info = module.detect_jetson()
        assert info is not None
        assert info["model"] == "NVIDIA Jetson (L4T R36.4.3)"

    def test_device_tree_model_wins_over_tegra_release(
        self, monkeypatch, tmp_path, module_index
    ):
        module = self._patch(
            monkeypatch, tmp_path, module_index,
            model="NVIDIA Jetson Orin NX\x00", release=NV_TEGRA_RELEASE,
        )
        assert module.detect_jetson()["model"] == "NVIDIA Jetson Orin NX"

    def test_neither_file_present_is_not_a_jetson(self, monkeypatch, tmp_path, module_index):
        module = self._patch(monkeypatch, tmp_path, module_index)
        assert module.detect_jetson() is None

    @pytest.mark.parametrize(
        ("sm_count", "major", "minor", "expected"),
        [
            (8, 8, 7, 1024),
            (16, 8, 7, 2048),
            (6, 7, 2, 384),
            (8, 7, 2, 512),
            (2, 6, 2, 256),
            (1, 5, 3, 128),
            (8, 9, 9, "unknown"),
        ],
        ids=["orin-nx", "agx-orin", "xavier-nx", "agx-xavier", "tx2", "nano", "unlisted-capability"],
    )
    def test_cuda_cores_come_from_sm_count_and_capability_not_name(
        self, monkeypatch, tmp_path, module_index, sm_count, major, minor, expected
    ):
        module = self._patch(monkeypatch, tmp_path, module_index, release=NV_TEGRA_RELEASE)
        props = SimpleNamespace(multi_processor_count=sm_count, major=major, minor=minor)
        fake_cuda = SimpleNamespace(
            get_device_name=lambda index: "Orin",
            get_device_properties=lambda index: props,
        )
        monkeypatch.setattr(module, "torch", SimpleNamespace(cuda=fake_cuda))
        monkeypatch.setattr(module, "HAS_CUDA", True)
        assert module.detect_jetson()["cuda_cores"] == expected

    def test_non_jetson_device_tree_is_not_a_jetson_even_with_tegra_release(
        self, monkeypatch, tmp_path, module_index
    ):
        module = self._patch(
            monkeypatch, tmp_path, module_index,
            model="Raspberry Pi 4 Model B", release=NV_TEGRA_RELEASE,
        )
        assert module.detect_jetson() is None


def _module_with_release(monkeypatch, tmp_path, module_index, release_line):
    module = _load_detectors()[module_index]
    release_path = tmp_path / "nv_tegra_release"
    release_path.write_text(release_line + "\n")
    monkeypatch.setattr(module, "TEGRA_RELEASE_PATH", release_path)
    monkeypatch.setattr(module, "DEVICE_TREE_MODEL_PATH", tmp_path / "absent")
    return module


@pytest.mark.parametrize("module_index", [0, 1], ids=["l7j", "course"])
@pytest.mark.parametrize(
    ("release_line", "l4t", "jetpack"),
    [
        ("# R36 (release), REVISION: 4.3, GCID: 1", "R36.4.3", "6.2"),
        ("# R36 (release), REVISION: 4.0, GCID: 1", "R36.4.0", "6.1"),
        ("# R35 (release), REVISION: 6.4, GCID: 1", "R35.6.4", "5.1.6"),
        ("# R35 (release), REVISION: 6.2, GCID: 1", "R35.6.2", "5.1.5"),
    ],
    ids=["orin-jp62", "jp61-boundary", "jp516", "jp515-second-l4t"],
)
def test_reports_jetpack_and_l4t_release_separately(
    monkeypatch, tmp_path, module_index, release_line, l4t, jetpack
):
    module = _module_with_release(monkeypatch, tmp_path, module_index, release_line)
    info = module.detect_jetson()
    assert (info["l4t_release"], info["jetpack_version"]) == (l4t, jetpack)


@pytest.mark.parametrize("module_index", [0, 1], ids=["l7j", "course"])
def test_l4t_release_missing_from_table_reports_unknown_jetpack(
    monkeypatch, tmp_path, module_index
):
    module = _module_with_release(
        monkeypatch, tmp_path, module_index, "# R99 (release), REVISION: 1.0, GCID: 1"
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    info = module.detect_jetson()
    assert (info["l4t_release"], info["jetpack_version"]) == ("R99.1.0", "unknown")


def test_jetpack_table_is_identical_in_both_scripts():
    benchmark_jetson, course = _load_detectors()
    assert benchmark_jetson.JETPACK_BY_L4T_RELEASE == course.JETPACK_BY_L4T_RELEASE


# ---------------------------------------------------------------------------
# Unified memory tests
# ---------------------------------------------------------------------------

class TestUnifiedMemory:
    """Tests for unified memory allocation behavior."""

    @requires_cuda
    def test_cpu_to_gpu_transfer(self):
        """Tensors created on CPU should transfer to GPU correctly."""
        n = 1024
        cpu_tensor = torch.randn(n)
        gpu_tensor = cpu_tensor.to("cuda:0")

        assert gpu_tensor.device.type == "cuda"
        assert gpu_tensor.shape == (n,)
        np.testing.assert_allclose(
            cpu_tensor.numpy(), gpu_tensor.cpu().numpy(), rtol=1e-6
        )

    @requires_cuda
    def test_unified_allocation_roundtrip(self):
        """Data should survive CPU -> GPU -> CPU roundtrip without corruption."""
        data = np.random.randn(1000).astype(np.float32)
        cpu_tensor = torch.from_numpy(data.copy())
        gpu_tensor = cpu_tensor.to("cuda:0")
        result = gpu_tensor.cpu().numpy()

        np.testing.assert_allclose(data, result, rtol=1e-6)

    @requires_cuda
    def test_gpu_compute_produces_correct_result(self):
        """GPU vector addition should match CPU computation."""
        n = 4096
        a = torch.randn(n)
        b = torch.randn(n)
        expected = a + b

        a_gpu = a.to("cuda:0")
        b_gpu = b.to("cuda:0")
        result_gpu = (a_gpu + b_gpu).cpu()

        np.testing.assert_allclose(
            expected.numpy(), result_gpu.numpy(), rtol=1e-5
        )

    @requires_cuda
    def test_large_unified_allocation(self):
        """Allocating a moderately large tensor should work on GPU."""
        # 16 MB of float32
        n = 4 * 1024 * 1024
        t = torch.randn(n, device="cuda:0")
        assert t.shape == (n,)
        assert t.device.type == "cuda"

        # Verify it is usable
        result = t.sum().item()
        assert np.isfinite(result)


# ---------------------------------------------------------------------------
# Fused kernel correctness tests
# ---------------------------------------------------------------------------

class TestFusedKernel:
    """Tests for preprocessing kernel correctness."""

    def _numpy_reference_preprocess(self, image, mean, std):
        """Reference NumPy implementation of image preprocessing."""
        img = image.astype(np.float32) / np.float32(255.0)
        img = (img - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        img = img.transpose(2, 0, 1)
        return np.ascontiguousarray(img)

    def test_numpy_preprocess_shape(self):
        """Preprocessing should produce CHW output from HWC input."""
        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        result = self._numpy_reference_preprocess(image, mean, std)
        assert result.shape == (3, 480, 640)
        assert result.dtype == np.float32

    def test_numpy_preprocess_normalization(self):
        """Preprocessing should correctly normalize pixel values."""
        # Create a known image
        image = np.full((2, 2, 3), 128, dtype=np.uint8)
        mean = [0.5, 0.5, 0.5]
        std = [1.0, 1.0, 1.0]

        result = self._numpy_reference_preprocess(image, mean, std)

        # 128/255 = 0.50196, then (0.50196 - 0.5) / 1.0 = 0.00196
        expected_val = np.float32((np.float32(128.0) / np.float32(255.0) - np.float32(0.5)) / np.float32(1.0))
        np.testing.assert_allclose(result, expected_val, rtol=1e-4)

    @requires_cuda
    def test_torch_gpu_preprocess_matches_numpy(self):
        """PyTorch GPU preprocessing should match NumPy reference."""
        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        # NumPy reference
        expected = self._numpy_reference_preprocess(image, mean, std)

        # PyTorch GPU version
        device = torch.device("cuda:0")
        image_gpu = torch.from_numpy(image).to(device)
        mean_gpu = torch.tensor(mean, device=device).view(1, 1, 3)
        std_gpu = torch.tensor(std, device=device).view(1, 1, 3)

        result_gpu = image_gpu.float() / 255.0
        result_gpu = (result_gpu - mean_gpu) / std_gpu
        result_gpu = result_gpu.permute(2, 0, 1).contiguous()
        result = result_gpu.cpu().numpy()

        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)

    def test_preprocess_various_sizes(self):
        """Preprocessing should work for different image sizes."""
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        for h, w in [(224, 224), (480, 640), (1080, 1920), (64, 64)]:
            image = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
            result = self._numpy_reference_preprocess(image, mean, std)
            assert result.shape == (3, h, w), f"Failed for size {h}x{w}"

    def test_cpp_fused_kernel_if_available(self):
        """If the C++ fused kernel module is built, test its correctness."""
        try:
            sys.path.insert(0, str(Path(__file__).parent))
            sys.path.insert(0, str(Path(__file__).parent / "build"))
            import gpu_preprocess as gpu_mod
        except ImportError:
            pytest.skip("gpu_preprocess module not built")

        if not gpu_mod.cuda_available():
            pytest.skip("CUDA not available in gpu_preprocess")

        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        expected = self._numpy_reference_preprocess(image, mean, std)
        result = gpu_mod.fused_preprocess(image, mean, std)

        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)


class TestPinnedRoundtrip:

    @requires_cuda
    def test_pinned_roundtrip_never_stages_through_a_pageable_tensor(self, monkeypatch):
        course = _load_detectors()[1]

        def forbidden_cpu(self, *args, **kwargs):
            raise AssertionError("D2H went through a pageable Tensor.cpu()")

        monkeypatch.setattr(torch.Tensor, "cpu", forbidden_cpu)
        course._share_pinned_roundtrip(1024, torch.device("cuda:0"))


class TestPageableRoundtrip:

    @requires_cuda
    @pytest.mark.parametrize("module_name", ["l7", "course"])
    def test_pageable_roundtrip_never_allocates_a_device_temporary(self, monkeypatch, module_name):
        if module_name == "course":
            module, function = _load_detectors()[1], "_share_pageable_roundtrip"
        else:
            spec = importlib.util.spec_from_file_location("l7_benchmark_cuda_ipc", L7_BENCHMARK_CUDA_IPC)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            function = "_bench_pageable_roundtrip"

        def forbidden_to(self, *args, **kwargs):
            raise AssertionError("H2D went through a Tensor.to(device) temporary")

        monkeypatch.setattr(torch.Tensor, "to", forbidden_to)
        getattr(module, function)(1024, torch.device("cuda:0"))


# ---------------------------------------------------------------------------
# Import smoke tests
# ---------------------------------------------------------------------------

class TestImports:
    """Verify that lesson modules are importable."""

    def test_import_benchmark_jetson(self):
        """benchmark_jetson module should be importable."""
        sys.path.insert(0, str(Path(__file__).parent))
        import benchmark_jetson
        assert hasattr(benchmark_jetson, "detect_jetson")
        assert hasattr(benchmark_jetson, "main")

    def test_import_power_mode_demo(self):
        """power_mode_demo module should be importable."""
        sys.path.insert(0, str(Path(__file__).parent))
        import power_mode_demo
        assert hasattr(power_mode_demo, "is_jetson")
        assert hasattr(power_mode_demo, "main")
