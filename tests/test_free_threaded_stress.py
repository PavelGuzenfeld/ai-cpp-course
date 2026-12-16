import faulthandler
import importlib
import importlib.util
import math
import os
import socket
import subprocess
import sys
import sysconfig
import threading

import numpy as np
import pytest

THREADS = 8
ITERATIONS = 1000
ROUNDS = 500
HANG_TIMEOUT_S = 120


def _load(name):
    """The capstone modules are listed by bare name, so their package directory goes on the path."""
    capstone = importlib.util.find_spec("fast_tracker_utils")
    if capstone is not None:
        sys.path.extend(p for p in capstone.submodule_search_locations if p not in sys.path)
    module = importlib.import_module(name)
    assert not sys._is_gil_enabled(), f"importing {name} turned the GIL on"
    return module


def _hammer(work, iterations=ITERATIONS):
    barrier = threading.Barrier(THREADS)
    results = [None] * THREADS
    errors = []

    def run(index):
        try:
            barrier.wait()
            results[index] = [work(index) for _ in range(iterations)]
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    assert not sys._is_gil_enabled(), "the GIL came back on while the threads ran"
    return results


def _canonical(value):
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v) for v in value)
    return value


def _finite_non_negative(ns):
    return math.isfinite(ns) and ns >= 0


_RNG = np.random.default_rng(160)
_RGB = _RNG.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
_GRAY = _RNG.integers(0, 256, size=(48, 64), dtype=np.uint8)
_FLOAT_IMAGE = _RNG.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
_SERIES = [float(v) for v in _RNG.normal(size=64)]
_WORDS = [int(v) for v in _RNG.integers(0, 2**63, size=64, dtype=np.uint64)]
_VALID_RECORD = bytes([ord("R"), ord("C"), ord("1"), 0, 0, 3, 0, 6, 1, 2, 3])
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _my_module(m):
    def work():
        obj = m.MyClass(3)
        obj.set_value(obj.get_value() + 4)
        return obj.get_value()

    return work


def _shm_roundtrip(m):
    def work():
        name = f"ft_stress_{os.getpid()}_{threading.get_ident()}"
        writer, reader = m.ShmWriter(name), m.ShmReader(name)
        writer.write(1.5, -2.5, 3.25, 7)
        return reader.read()

    return work


def _bbox(m):
    a, b = m.BBox(0.0, 0.0, 10.0, 10.0), m.BBox(5.0, 5.0, 10.0, 10.0)
    return lambda: (a.iou(b), a.area, b.cx, a.contains_point(9.5, 0.5), m.BBox.from_array(b.to_array()).to_array())


def _buffer_pool(m):
    def work():
        pool = m.BufferPool(2, 16)
        index = pool.acquire_index()
        pool.get_buffer(index)[:] = 3.0
        pool.release(index)
        return (pool.available, pool.active, pool.get_buffer(index).copy())

    return work


def _pinned_allocator(m):
    def work():
        pool = m.PinnedBufferPool(2, 16)
        buffer, index = pool.acquire_with_index()
        buffer[:] = 9
        filled = buffer.copy()
        pool.release(index)
        return (pool.available_count(), filled)

    return work


def _concepts(m):
    def work():
        image = m.ImageRGB()
        image.set_pixel(63, 47, 2, 200)
        box = m.BBox()
        box.x, box.y, box.w, box.h = 1.0, 2.0, 3.0, 4.0
        restored = m.deserialize_bbox(m.serialize_bbox(box))
        return (image.get_pixel(63, 47, 2), restored.x, restored.h, m.clamp_int(300, 0, 255))

    return work


def _device_mock(m):
    def work():
        device = m.MockDevice("/dev/mock0")
        frames = [device.read_frame() for _ in range(3)]
        return [(f.width, f.height, f.timestamp_ns, f.data_checksum) for f in frames]

    return work


def _ipc(m):
    def work():
        frame = m.ShmFrame(f"/ft_stress_{os.getpid()}_{threading.get_ident()}", 8)
        frame.write(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        return bytes(frame.read())

    return work


def _record_parser(m):
    def work():
        record = m.parse_record(_VALID_RECORD)
        return (record.version, list(record.payload), m.parse_record(b"bad"))

    return work


def _robustness(m):
    def work():
        naive, coasting = m.NaiveFilter(0.3), m.CoastingFilter(0.3)
        for x in _SERIES:
            naive.update(x)
            coasting.update(x)
        return (naive.value, coasting.value, m.log_sum_exp(_SERIES), m.naive_normalize(_SERIES, 3))

    return work


def _kalman(m):
    def work():
        kf = m.FastKalmanFilter(1.0, 0.01, 0.1)
        for step in range(10):
            kf.predict()
            kf.update(np.array([float(step), 2.0 * step]))
        return (np.array(kf.state), np.array(kf.covariance))

    return work


def _preprocess(m):
    preprocessor = m.FusedPreprocessor()
    return lambda: preprocessor.process(_RGB)


def _history(m):
    def work():
        buffer = m.CircularBuffer(4, 3)
        for step in range(6):
            buffer.push(np.full(3, float(step)))
        return (len(buffer), buffer.latest(4))

    return work


def _variant_state_machine(m):
    def work():
        sm = m.VariantStateMachine()
        trace = []
        for step in range(12):
            sm.update(step % 3 == 0, 1.0, 2.0, 3.0, 4.0)
            trace.append((sm.state(), sm.lost_frames()))
        return trace

    return work


def _capstone_state_machine(m):
    def work():
        sm = m.StateMachine()
        return [sm.on_event(event) for event in ("detect", "detect", "miss", "detect", "reset")]

    return work


def _sched(m):
    def work():
        err, elapsed, ran_on = m.workload_ns(0, 2, 100, 0)
        return (m.pinned_thread_cpu(0), err, len(elapsed), ran_on)

    return work


PER_CALL_CASES = {
    "my_module": _my_module,
    "shm_roundtrip_native": _shm_roundtrip,
    "bbox_native": _bbox,
    "buffer_pool_native": _buffer_pool,
    "latency_timer": lambda m: lambda: _finite_non_negative(m.measure_steady_clock_ns()),
    "cache_benchmark": lambda m: lambda: _finite_non_negative(m.benchmark_sequential(64 * 1024, 1)),
    "gpu_preprocess_cpu_ref": lambda m: lambda: (
        m.fused_preprocess(_RGB, _IMAGENET_MEAN, _IMAGENET_STD),
        m.numpy_style_preprocess(_RGB, _IMAGENET_MEAN, _IMAGENET_STD),
    ),
    "pinned_allocator": _pinned_allocator,
    "concepts_demo": _concepts,
    "compile_time_lut": lambda m: lambda: (
        m.apply_grayscale_lut(_RGB),
        m.apply_gamma_lut(_GRAY, 2.2),
        m.get_gamma_lut_value(128, 2.2),
    ),
    "builtins_demo": lambda m: lambda: (
        m.popcount_sum_builtin(_WORDS),
        m.bswap_xor_std(_WORDS),
        m.apply_builtin(1, 6, 7),
    ),
    "tracker_utils._native": _bbox,
    "safe_views": lambda m: lambda: (m.span_sum(_SERIES), m.span_slice(_SERIES, 8, 16), m.safe_at(_SERIES, 5)),
    "device_mock_native": _device_mock,
    "ipc_native": _ipc,
    "falsifier_native": lambda m: lambda: _finite_non_negative(m.time_std_sort(64, 3)),
    "filter_native": lambda m: lambda: (m.box_blur(_FLOAT_IMAGE, 2), m.threshold_mask(_FLOAT_IMAGE, 0.5)),
    "record_parser_native": _record_parser,
    "robustness_native": _robustness,
    "tax_bench": lambda m: lambda: (
        m.work_per_call(1000),
        m.noop_batch(1000),
        _finite_non_negative(m.syscall_floor_ns(100)),
    ),
    "kalman_native": _kalman,
    "preprocess_native": _preprocess,
    "history_native": _history,
    "state_machine": _variant_state_machine,
    "memory_safety_demo": lambda m: lambda: (
        m.detect_in_frame(4).has_value(),
        m.create_model("yolo", 7).info(),
        m.SharedBuffer(8, "frame").share().use_count(),
    ),
    "state_machine_native": _capstone_state_machine,
    "sched_native": _sched,
}


def concurrent_calls_return_the_single_thread_result(m, name):
    """Pure functions, per-call instances and read-only shared instances: nothing may leak between threads."""
    work = PER_CALL_CASES[name](m)
    expected = _canonical(work())
    results = _hammer(lambda _index: _canonical(work()))
    mismatches = sum(result != expected for per_thread in results for result in per_thread)
    assert mismatches == 0, f"{mismatches} of {THREADS * ITERATIONS} concurrent calls differ from the single-thread result"


def shared_touch_counter_loses_no_increment(m, _name):
    before = m.current_count()
    results = _hammer(lambda _index: m.register_touch())
    returned = [count for per_thread in results for count in per_thread]
    assert m.current_count() - before == THREADS * ITERATIONS, m.current_count() - before
    assert len(set(returned)) == THREADS * ITERATIONS, len(set(returned))


def zero_copy_counter_counts_every_received_fd(m, _name):
    pairs = [socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM) for _ in range(THREADS)]

    def transfer(index):
        sender, receiver = pairs[index]
        m.send_fd(sender.fileno(), sender.fileno())
        os.close(m.recv_fd(receiver.fileno()))

    before = m.zero_copy_transfer_count()
    try:
        _hammer(transfer)
    finally:
        for pair in pairs:
            for end in pair:
                end.close()
    assert m.zero_copy_transfer_count() - before == THREADS * ITERATIONS


def shared_timer_singleton_keeps_every_record(m, _name):
    timer = m.Timer.instance()
    names = [f"ft_stress_{index}" for index in range(THREADS)]
    before = timer.count()

    def record(index):
        timer.record(names[index], index)
        return timer.count_for(names[index])

    _hammer(record)
    assert [timer.count_for(name) for name in names] == [ITERATIONS] * THREADS
    assert timer.count() - before == THREADS * ITERATIONS


_POOL_ACQUIRE = {
    "buffer_pool_native": lambda m: (
        m.BufferPool(THREADS, 64),
        lambda pool: (lambda slot: (pool.get_buffer(slot), slot))(pool.acquire_index()),
    ),
    "pinned_allocator": lambda m: (m.PinnedBufferPool(THREADS, 64), lambda pool: pool.acquire_with_index()),
}


def shared_pool_never_hands_one_buffer_to_two_threads(m, name):
    pool, acquire = _POOL_ACQUIRE[name](m)

    def borrow(index):
        buffer, slot = acquire(pool)
        buffer[:] = index
        owned = bool(np.all(buffer == index))
        pool.release(slot)
        return owned

    results = _hammer(borrow)
    assert all(owned for per_thread in results for owned in per_thread)


def shared_buffer_pool_counts_return_to_idle(m, _name):
    pool = m.BufferPool(THREADS, 64)

    def cycle_and_poll_counts(_index):
        pool.release(pool.acquire_index())
        return pool.available, pool.active

    results = _hammer(cycle_and_poll_counts)
    readings = [reading for per_thread in results for reading in per_thread]
    assert all(0 <= available <= THREADS and 0 <= active <= THREADS for available, active in readings)
    assert (pool.available, pool.active) == (THREADS, 0)


def shared_pinned_pool_counts_return_to_idle(m, _name):
    pool = m.PinnedBufferPool(THREADS, 64)

    def cycle(_index):
        _, slot = pool.acquire_with_index()
        pool.release(slot)
        return pool.available_count()

    _hammer(cycle)
    assert pool.available_count() == THREADS


def shared_history_buffer_racing_pushes_stay_in_bounds(m, _name):
    """#152's bar for a shared instance: lost updates are allowed, out-of-bounds reads are not."""
    capacity, dim = 16, 4
    buffer = m.CircularBuffer(capacity, dim)
    rows = [np.full(dim, float(index)) for index in range(THREADS)]

    def push_and_read(index):
        buffer.push(rows[index])
        return buffer.latest(capacity)

    results = _hammer(push_and_read)
    snapshots = [snapshot for per_thread in results for snapshot in per_thread]
    assert all(1 <= s.shape[0] <= capacity and s.shape[1] == dim for s in snapshots)
    assert set(np.unique(np.concatenate(snapshots))) <= set(range(THREADS))
    assert len(buffer) == capacity


def shared_my_class_reads_only_values_some_thread_wrote(m, _name):
    shared = m.MyClass(0)
    written = range(1, THREADS + 1)

    def write_and_read(index):
        shared.set_value(written[index])
        return shared.get_value()

    results = _hammer(write_and_read)
    assert {value for per_thread in results for value in per_thread} <= set(written)


def shared_mock_device_counts_every_frame_once(m, _name):
    device = m.MockDevice("/dev/mock0")
    results = _hammer(lambda _index: device.read_frame().timestamp_ns)
    timestamps = [stamp for per_thread in results for stamp in per_thread]
    assert device.frame_count == THREADS * ITERATIONS
    assert len(set(timestamps)) == THREADS * ITERATIONS


def shared_real_device_never_overlaps_vendor_reads(m, _name):
    """device_fake_native is device_real_native's binding over a vendor stub that fails an overlapping read."""
    device = m.RealDevice("fake:0")
    _hammer(lambda _index: device.read_frame())
    assert device.frame_count == THREADS * ITERATIONS


def shared_history_view_never_returns_a_torn_row(m, _name):
    view = m.HistoryView(4, 256)
    rows = [np.full(256, float(index)) for index in range(THREADS)]

    def push_and_read(index):
        view.push(rows[index])
        return [row.min() == row.max() for row in view.latest(4)]

    results = _hammer(push_and_read)
    assert all(all(untorn) for per_thread in results for untorn in per_thread)


def shared_string_state_machine_only_reports_known_states(m, _name):
    sm = m.StringStateMachine()

    def update_and_read(index):
        sm.update(index % 2 == 0, 1.0, 2.0, 3.0, 4.0)
        return sm.state()

    results = _hammer(update_and_read)
    assert {name for per_thread in results for name in per_thread} <= {"idle", "tracking", "lost", "search"}


def shared_capstone_state_machine_counts_every_frame_in_state(m, _name):
    """Lost expires on a miss once frames_in_state exceeds 10: 2 + 8 ticks + the miss is 11 only if no tick is lost."""
    unexpired = 0
    for _ in range(ROUNDS):
        sm = m.StateMachine()
        sm.on_event("detect")
        sm.on_event("miss")
        sm.on_event("tick")
        sm.on_event("tick")
        ticks = _hammer(lambda _index: sm.on_event("tick"), iterations=1)
        assert {name for per_thread in ticks for name in per_thread} == {"lost"}
        unexpired += sm.on_event("miss") != "expired"
    assert unexpired == 0, f"{unexpired} of {ROUNDS} rounds lost a frames_in_state increment"


def raii_buffer_count_returns_to_baseline(m, _name):
    before = m.RAIIBuffer.active_count()
    _hammer(lambda _index: m.RAIIBuffer(1).size())
    assert m.RAIIBuffer.active_count() == before


def handle_registry_hands_out_unique_ids(m, _name):
    before = m.live_count()

    def churn(_index):
        m.OwnedHandle()
        return m.create_handle()

    results = _hammer(churn)
    created = [handle for per_thread in results for handle in per_thread]
    assert len(set(created)) == THREADS * ITERATIONS
    assert m.live_count() - before == THREADS * ITERATIONS
    assert m.double_destroy_count() == 0


STRESS_CHECKS = [
    ("device_fake_native", shared_real_device_never_overlaps_vendor_reads),
    ("history_view_native", shared_history_view_never_returns_a_torn_row),
    ("state_machine", shared_string_state_machine_only_reports_known_states),
    ("state_machine_native", shared_capstone_state_machine_counts_every_frame_in_state),
    ("memory_safety_demo", raii_buffer_count_returns_to_baseline),
    ("ownership_native", handle_registry_hands_out_unique_ids),
    *((name, concurrent_calls_return_the_single_thread_result) for name in PER_CALL_CASES),
    ("module_a_native", shared_touch_counter_loses_no_increment),
    ("module_b_native", shared_touch_counter_loses_no_increment),
    ("ipc_native", zero_copy_counter_counts_every_received_fd),
    ("latency_timer", shared_timer_singleton_keeps_every_record),
    ("buffer_pool_native", shared_pool_never_hands_one_buffer_to_two_threads),
    ("pinned_allocator", shared_pool_never_hands_one_buffer_to_two_threads),
    ("buffer_pool_native", shared_buffer_pool_counts_return_to_idle),
    ("pinned_allocator", shared_pinned_pool_counts_return_to_idle),
    ("history_native", shared_history_buffer_racing_pushes_stay_in_bounds),
    ("my_module", shared_my_class_reads_only_values_some_thread_wrote),
    ("device_mock_native", shared_mock_device_counts_every_frame_once),
]


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="needs a free-threaded interpreter",
)
@pytest.mark.parametrize(
    ("module", "check"),
    STRESS_CHECKS,
    ids=[f"{module}-{check.__name__}" for module, check in STRESS_CHECKS],
)
def test_declared_module_under_concurrent_load(module, check):
    """A fresh interpreter per check: several modules register a nanobind type named BBox."""
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", __file__, module, check.__name__],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    faulthandler.dump_traceback_later(HANG_TIMEOUT_S, exit=True)
    module_name, check_name = sys.argv[1:]
    globals()[check_name](_load(module_name), module_name)
