# Lesson 14: Mocking a Vendor C API So CI Runs on a Laptop

## Video 14.1: The Vendor Header and the Mock (~10 min)

### Slides
- Slide 1: The problem -- Edge code is written against a vendor's C header you cannot change. The real implementation is a `.so` that only exists on the target board. CI runs on a laptop with no camera and no SDK.
- Slide 2: The vendor header -- `real_device_header.h` stands in for the SDK: a `DeviceFrame` struct (`width`, `height`, `timestamp_ns`, `data[64]`) and three `extern "C"` functions: `device_open`, `device_read_frame`, `device_close`.
- Slide 3: The mock -- `MockDeviceFrame` has the same fields in the same order with the same size, and `static_assert` proves it at compile time: one on `sizeof`, one on `offsetof` per field.
- Slide 4: Close is worse than absent -- A mock that is merely close passes its own tests and misreads every field against real code. `mock_device_header_broken.h` swaps `width` and `height`: same `sizeof`, wrong offsets, caught by the `offsetof` assert before any test runs.

### Key Takeaway
- A mock's layout is verified by the compiler, not by eye.

## Video 14.2: One Implementation, Two Headers (~10 min)

### Slides
- Slide 1: One class, two compilations -- `device_buffer.hpp` selects `ActiveFrame` with `-DDEVICE_MOCK_API` or `-DDEVICE_REAL_API`. The logic under test is never duplicated.
- Slide 2: Three build targets -- `device_mock_native` (synthetic frames, what CI runs), `device_real_native` (linked against `real_device_v4l2.cpp`; building works everywhere, opening the device fails without a camera), `device_real_layout_check` (compile-only `OBJECT` library proving `DeviceBuffer` type-checks against the real layout).
- Slide 3: The name collision -- Both modules load into one Python process, and `DeviceBuffer` has different members in each. Two definitions of `::DeviceBuffer` is an ODR violation the linker does not report. nanobind warns at import: `type 'DeviceBuffer' was already registered!`.
- Slide 4: The fix -- Per-API namespaces `device_mock_api::` and `device_real_api::` give distinct mangled names. L19 was one name with two linkages; here it is one name with two layouts.

### Key Takeaway
- Extracting a header-agnostic class is what makes this testable at all.

## Video 14.3: Which Mock Tests Are Real Tests? (~10 min)

### Slides
- Slide 1: The acceptance question -- "Do the same tests pass against the real path?" Most cannot, and noticing why is the point.
- Slide 2: Contract vs mock tests -- `TestTheContractBothImplementationsOwe` is parametrized over every implementation and may not name a resolution or pixel value. `TestMockDeviceFrames` asserts the mock's own fill pattern: tests of the mock.
- Slide 3: Adding an implementation -- One entry in `IMPLEMENTATIONS`, not a parallel test file. If a contract test fails on the real device, either the implementation is wrong or the contract was describing the mock.
- Slide 4: Skip, never stub -- `TestRealDevice` is `skipif` on no `/dev/video*` node. A skip is honest about what was not tested; a green stub is not. An earlier version gated on a path no driver creates: unreachable everywhere.
- Slide 5: What can you still test? -- `TestTheRealModuleWithoutRealHardware` is not skipped: a nonexistent node and `/dev/null` (opens, then fails `VIDIOC_QUERYCAP`) must both raise.

### Key Takeaway
- A skipped test is an unexecuted test. Ask of any hardware-gated suite what can still run without the hardware.

## Video 14.4: What Running It on a Camera Found (~12 min)

### Slides
- Slide 1: Six failures, two causes -- The real path had never run. Pointed at two USB cameras it failed six tests.
- Slide 2: A timeout with no time in it -- `device_read_frame` spun `100000` times on `EAGAIN`, about 24 ms on the author's box. Measured: USB2.0 HD UVC WebCam (MJPG 1280x720) 1592 ms first frame, 200 ms steady; Logitech C925e (YUYV 640x480) 72 ms first, 32 ms steady. Both exceed the budget, so it failed 100% of the time.
- Slide 3: The fix -- A spin count is not a duration. `poll()` takes milliseconds, and the number has a measurement behind it.
- Slide 4: Misleading cascade -- Only the first test said `device_read_frame failed`. Later ones said `device_open failed` because the kept traceback keeps the `RealDevice` alive and the node open.
- Slide 5: A test describing the mock -- `data_checksum` differing across five frames is guaranteed by the mock. On the MJPG camera the 64 bytes are `FF D8`, `FF C0` and the `FF DB` marker at byte 21; once settled they repeated for 82 consecutive frames. The test now asserts five distinct timestamps.

### Key Takeaway
- The contract never promised a varying payload; the mock did.

## Video 14.5: A Fix With No Test (~5 min)

### Slides
- Slide 1: The bug -- `device_open` gated on `v4l2_capability.capabilities`, the union over every node of the physical device. The metadata node reads `0x84a00001` (capture bit set) while its own `device_caps` is `0x04a00000`.
- Slide 2: The fix -- Read `device_caps`, the per-node field, valid when `V4L2_CAP_DEVICE_CAPS` is set.
- Slide 3: Why no test -- Flip it back and the metadata node is still rejected: `VIDIOC_G_FMT` returns `EINVAL` three lines later. No observable behaviour moves, so a test would be a `G_FMT` test named after the caps check.

### Key Takeaway
- The honest move is sometimes not to write the test.
