import subprocess
import sys
import sysconfig

import pytest

FREE_THREADED_MODULES = [
    "my_module",
    "shm_roundtrip_native",
    "bbox_native",
    "buffer_pool_native",
    "latency_timer",
    "cache_benchmark",
    "gpu_preprocess",
    "gpu_preprocess_cpu_ref",
    "pinned_allocator",
    "concepts_demo",
    "compile_time_lut",
    "builtins_demo",
    "tracker_utils._native",
    "safe_views",
    "device_mock_native",
    "ipc_native",
    "falsifier_native",
    "filter_native",
    "record_parser_native",
    "module_a_native",
    "module_b_native",
    "robustness_native",
    "tax_bench",
    "kalman_native",
    "preprocess_native",
    "history_native",
]


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="needs a free-threaded interpreter",
)
@pytest.mark.parametrize("module", FREE_THREADED_MODULES)
def test_importing_the_module_alone_leaves_the_gil_off(module):
    """A fresh interpreter per module: one undeclared import turns the GIL on for the whole process."""
    probe = f"import sys, {module}; sys.exit(sys._is_gil_enabled())"
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-c", probe],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
