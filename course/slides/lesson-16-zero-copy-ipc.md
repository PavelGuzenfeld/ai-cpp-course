# Lesson 16: Zero-Copy IPC Across Processes, and Proving the Fast Path Is Live

## Video 16.1: The Naive Path and the fd Handoff (~10 min)

### Slides
- Slide 1: Threads are not enough -- L3 shares memory between threads in one process. Real pipelines split work across processes: capture, inference, display. The frame has to cross a process boundary.
- Slide 2: The naive path -- `send_bytes(socket_fd, frame_bytes)` on the producer, `recv_bytes(socket_fd, n)` on the consumer. A real memory copy twice: once into the kernel buffer, once out. Correct, portable, and it pays for the size of every frame, every time.
- Slide 3: The fast path -- A POSIX shared-memory segment (`shm_open` + `mmap`) is backed by a file descriptor. `SCM_RIGHTS` is a Unix-domain-socket control message that transfers an open fd to another process. Not a copy of the contents: the same kernel-held object.
- Slide 4: The API -- Producer: `ShmFrame frame("/my_frame", size); frame.write(payload); send_fd(client_socket, frame.fd());`. Consumer: `int fd = recv_fd(server_socket); ShmFrameView view(fd, size); auto data = view.read();`. No `shm_open` by name on the consumer side, no copy.
- Slide 5: What crosses the socket -- One small control message (`sendmsg`/`recvmsg` with `SCM_RIGHTS`) regardless of frame size. The frame data never does.

### Key Takeaway
- Passing the fd of a shared-memory segment is what makes the transfer zero-copy, not the shared-memory segment by itself.

## Video 16.2: The Control Size (~10 min)

### Slides
- Slide 1: The question a benchmark must answer -- Did you remove the copy, or just move work around? `benchmark_ipc.py` measures both paths at two sizes: a 64x64 RGBA control (16 KB) and a 1080p RGB frame (~6 MB).
- Slide 2: Reading the two sizes -- If zero-copy only wins on the large frame, you avoided copying bytes. If it also wins by roughly the same margin on the tiny control, the win is dominated by synchronization overhead, not by the copy you think you removed.
- Slide 3: Jetson numbers (Orin NX 16GB Super, median of 5 runs, us per transfer) -- copy 10.55 at 16 KB and 5295.33 at ~6 MB; zero-copy 5.22 at 16 KB and 4.98 at ~6 MB.
- Slide 4: The shape that matters -- Zero-copy is flat: one `SCM_RIGHTS` handoff plus a synchronization round trip regardless of segment size. Copy scales with payload, 10.55 to 5295.33 us, a 502x spread over a 380x size increase.
- Slide 5: Zero-copy is fixed-cost, not free -- At the control size it is only ~2x better on the Jetson, and it would lose to a plain socket write at a small enough frame. Re-measure on your own box before quoting any number: the table is two specific machines.

### Key Takeaway
- Measure both a control size and the real size. A flat zero-copy line against a payload-scaling copy line says the win came from not copying bytes.

## Video 16.3: Falsification and Correctness (~10 min)

### Slides
- Slide 1: Plausible numbers prove nothing -- If the code silently fell back to copying, a benchmark would still print numbers. You need to know the fast path actually ran.
- Slide 2: Instrument the call site -- `ipc_native` exposes `int zero_copy_transfer_count() noexcept`, incremented once per `recv_fd()`.
- Slide 3: The discriminating half -- `TestZeroCopyVerification` asserts the zero-copy consumer's count is at least 1, and that the copy path's count is exactly 0. A verification that cannot fail on the thing it is supposed to catch is not verifying anything.
- Slide 4: Fast is not correct -- `test_integration_ipc.py` sends a deterministic byte pattern through both paths across two real processes and asserts the consumer's bytes are identical to the producer's, byte for byte.
- Slide 5: Exercise -- Change the consumer to always use `recv_bytes` regardless of mode. Does `test_zerocopy_mode_actually_receives_an_fd` catch it? What would a benchmark-only suite have shown?

### Key Takeaway
- A benchmark number is not proof the fast path ran. Assert on the real call site, including that the other path's counter stays at zero, and verify correctness separately.
