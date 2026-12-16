import importlib.util
import os

import numpy as np
import pytest

import portable_simd_sum_vectors as simd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("l1_sum", os.path.join(HERE, "sum.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_shows_cpp_call_faster_than_pure_python():
    times = _load_benchmark().measure(size=10**6, number=3)
    assert times["cpp_simd"] < times["python"]


def test_sum_of_int32_buffers_returns_array_with_elementwise_sum():
    a = np.arange(1000, dtype=np.int32)
    b = np.full(1000, 7, dtype=np.int32)
    result = simd.portable_simd_sum_vectors(a, b)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int32
    assert np.array_equal(result, a + b)


def test_buffers_of_different_length_raise():
    a = np.zeros(4, dtype=np.int32)
    b = np.zeros(5, dtype=np.int32)
    with pytest.raises(RuntimeError, match="same size"):
        simd.portable_simd_sum_vectors(a, b)
