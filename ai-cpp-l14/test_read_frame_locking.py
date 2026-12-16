import gc
import sys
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
