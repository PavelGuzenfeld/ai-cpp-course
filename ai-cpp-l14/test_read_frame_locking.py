import gc
import sys
import sysconfig
import threading
import time

import pytest

sys.path.insert(0, ".")

fake = pytest.importorskip(
    "device_fake_native",
    reason="device_fake_native is not built; it is the no-camera seam for read_frame locking",
)

BLOCKING_READ_S = 1.0


def test_stop_the_world_pause_is_not_held_up_by_a_blocked_read_frame():
    device = fake.RealDevice(f"fake:{int(BLOCKING_READ_S * 1000)}")
    reader = threading.Thread(target=device.read_frame)
    reader.start()
    started = time.monotonic()
    time.sleep(0.2)
    gc.collect()
    elapsed = time.monotonic() - started
    reader.join()

    assert elapsed < BLOCKING_READ_S / 2


def test_concurrent_reads_never_overlap_inside_the_vendor_call():
    device = fake.RealDevice("fake:5")
    thread_count, reads_each = 4, 5
    start = threading.Barrier(thread_count)
    errors = []

    def read_some():
        start.wait()
        for _ in range(reads_each):
            try:
                device.read_frame()
            except RuntimeError as error:
                errors.append(error)

    threads = [threading.Thread(target=read_some) for _ in range(thread_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert device.frame_count == thread_count * reads_each


FREE_THREADED_ONLY = pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="with the GIL a getter cannot race read_frame; the race exists only on a free-threaded build",
)


def _frame_counts_seen_while_reading(device):
    reader_count, writer_count, reads_each = 4, 4, 2_000
    start = threading.Barrier(reader_count + writer_count)
    writers_done = threading.Event()
    seen_by_reader = [[] for _ in range(reader_count)]

    def read_counts(seen):
        start.wait()
        while not writers_done.is_set():
            seen.append(device.frame_count)

    def read_frames():
        start.wait()
        for _ in range(reads_each):
            device.read_frame()

    readers = [threading.Thread(target=read_counts, args=(seen,)) for seen in seen_by_reader]
    writers = [threading.Thread(target=read_frames) for _ in range(writer_count)]
    for thread in readers + writers:
        thread.start()
    for thread in writers:
        thread.join()
    writers_done.set()
    for thread in readers:
        thread.join()
    return seen_by_reader, writer_count * reads_each


def _assert_monotone_and_ends_at_total(device):
    seen_by_reader, total = _frame_counts_seen_while_reading(device)
    for seen in seen_by_reader:
        assert seen == sorted(seen)
    assert device.frame_count == total


@FREE_THREADED_ONLY
def test_mock_frame_count_read_during_read_frame_is_monotone():
    mock = pytest.importorskip("device_mock_native", reason="device_mock_native is not built")
    _assert_monotone_and_ends_at_total(mock.MockDevice("mock://camera0"))


@FREE_THREADED_ONLY
def test_real_frame_count_read_during_read_frame_is_monotone():
    _assert_monotone_and_ends_at_total(fake.RealDevice("fake:0"))
