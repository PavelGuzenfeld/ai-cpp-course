# Lesson 14 Quiz: Mocking a Vendor C API So CI Runs on a Laptop

## Q1: `mock_device_header_broken.h` swaps `width` and `height`. Why does `sizeof(MockDeviceFrame) == sizeof(DeviceFrame)` still pass, and what catches it?

- a) The `sizeof` assert is wrong and must be replaced with a runtime test
- b) The nanobind module warns about the swapped fields at import
- c) Both fields are `std::uint32_t`, so the size is unchanged; the `offsetof` `static_assert`s fail at compile time before any test runs
- d) The `device_real_layout_check` library fails at link time

**Answer: c)** Swapping two same-sized fields changes offsets but not the total size. The README's `static_assert`s on `offsetof(..., width)` and `offsetof(..., height)` catch it before a single test runs.

## Q2: Both `device_mock_native` and `device_real_native` load into one Python process, each compiling its own `DeviceBuffer`. What goes wrong without a fix, and what is the fix?

- a) Two `::DeviceBuffer` definitions with different layouts violate the ODR and the linker stays silent; nanobind warns at import, and per-API namespaces (`device_mock_api::`, `device_real_api::`) give distinct mangled names
- b) The linker reports a duplicate symbol error; the fix is a `-D` flag
- c) Python refuses to import the second module; the fix is to load them in separate processes
- d) The mock silently wins and the real module is never built; the fix is to delete `device_real_native`

**Answer: a)** The README says the linker "picks one and both modules use it", nanobind prints `type 'DeviceBuffer' was already registered!`, and the per-API namespaces in `device_buffer.hpp` are the fix.

## Q3: What does the lesson's "skip, never stub" rule say about a hardware-only test on the mock build?

- a) Stub it to return a plausible frame so the suite stays green
- b) Delete it, since it cannot run in CI
- c) Gate it on an invented path so it never runs
- d) Mark it `skipif` on the absence of a real `/dev/video*` node: a skip is honest about what was not tested, a green stub is not

**Answer: d)** `TestRealDevice` is skipped when no `/dev/video*` node exists. The README also warns that an earlier version gated on a path no driver creates, which made the test unreachable even on the hardware it named.

## Q4: `device_read_frame` spun `100000` times on `EAGAIN` and gave up, about 24 ms on the author's machine. What did measurement show, and what is the fix?

- a) The loop was fine; the cameras were faulty
- b) Both cameras need more than that budget (first frames 1592 ms and 72 ms, steady state 200 ms and 32 ms), so the real path failed every time; use `poll()` with a timeout in milliseconds
- c) Only the first frame is slow; raise the spin count to `1000000`
- d) The failures were intermittent; add a retry

**Answer: b)** The README's table lists 1592 ms / 200 ms for the USB2.0 HD UVC WebCam and 72 ms / 32 ms for the Logitech C925e. It states the real path failed 100% of the time and that "a spin count is not a duration".

## Q5: Why was the test asserting that `data_checksum` differs across five frames replaced?

- a) Checksums are too slow to compute
- b) It asserted a property of the camera that real MJPG cameras always satisfy
- c) The mock guarantees varying payloads by construction, but the API contract never promised it; on the MJPG camera the same 64 bytes repeated for 82 consecutive frames once settled
- d) `data[64]` is too small to checksum

**Answer: c)** The README says those 64 bytes are JPEG headers and tables, not pixels. The test now asserts five reads return five distinct timestamps, a property of the API.

## Q6: What is the purpose of `device_real_layout_check`?

- a) A compile-only `OBJECT` library with `-DDEVICE_REAL_API`, proving `DeviceBuffer` type-checks against the real header's layout with nothing to link against
- b) A nanobind module that opens `/dev/video0`
- c) A runtime test that compares frame pixels to the mock
- d) A script that modprobes `vivid` in CI

**Answer: a)** The README describes it as compile-only, proving layout compatibility on whatever ABI you target. The opening-the-device path belongs to `device_real_native`.

## Q7: The `device_caps` fix has no test. Why does the README say none can exist?

- a) Kernel ioctls cannot be tested
- b) The field is only valid on the mock
- c) Tests for hardware are never allowed
- d) Reverting it changes nothing observable: the metadata node is still rejected three lines later because `VIDIOC_G_FMT` with `V4L2_BUF_TYPE_VIDEO_CAPTURE` returns `EINVAL`, so any test would really test `G_FMT`

**Answer: d)** The caps check is redundant with the `G_FMT` ioctl on every node reachable there. A test would pass either way, the same trap as a test that only passes against the mock.
