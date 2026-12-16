# Lesson 16 Quiz: Zero-Copy IPC Across Processes

## Q1: Why does the naive socket path pay for the size of every frame?

- a) The kernel compresses each frame before delivery
- b) Each frame is copied into the kernel buffer on send and copied out of it on receive
- c) Unix-domain sockets cannot carry more than one message at a time
- d) The consumer must re-open the shared-memory segment by name for each frame

**Answer: b)** `send_bytes` copies the frame into the kernel buffer and `recv_bytes` copies it out, so the bytes are copied twice and the cost grows with frame size.

## Q2: What does `SCM_RIGHTS` transfer between processes?

- a) A copy of the segment's contents
- b) Read and write permissions on a file path
- c) An open file descriptor referring to the same kernel-held object
- d) A pointer into the producer's address space

**Answer: c)** `SCM_RIGHTS` is a Unix-domain-socket control message that transfers an open fd. The receiver maps the same kernel object; the contents are not copied.

## Q3: Which statement about what crosses the socket on the zero-copy path is correct?

- a) The frame data, in chunks of at most 16 KB
- b) The frame data, but only for frames larger than the control size
- c) The segment's name, which the consumer passes to `shm_open`
- d) One small control message (`sendmsg`/`recvmsg` with `SCM_RIGHTS`), regardless of frame size

**Answer: d)** Only the control message carrying the fd crosses the socket. The frame data never does, which is why the consumer needs no `shm_open` by name.

## Q4: Why does `benchmark_ipc.py` measure a 64x64 RGBA control (16 KB) as well as a 1080p RGB frame?

- a) The 16 KB frame is the only size `SCM_RIGHTS` supports
- b) To make the benchmark run faster
- c) 1080p frames are too large to send over a socket
- d) To separate "we removed the copy" from "we removed the work": if zero-copy wins by the same margin on the tiny control, the win is synchronization overhead, not the copy

**Answer: d)** The README says that if zero-copy also wins by roughly the same margin on the tiny control, the win is dominated by synchronization overhead rather than the copy. Measuring both sizes is how you tell which one you are looking at.

## Q5: On the Jetson, zero-copy measured 5.22 us at 16 KB and 4.98 us at ~6 MB, while copy went from 10.55 us to 5295.33 us. What does that shape show?

- a) Zero-copy is faster only because the 6 MB frame fits in cache
- b) Both paths scale with payload, but zero-copy has a smaller constant
- c) Zero-copy cost is flat because it is one `SCM_RIGHTS` handoff plus a synchronization round trip; copy scales with payload, so the win came from not copying bytes
- d) The copy path is broken at 16 KB because it is slower than zero-copy there

**Answer: c)** The README reads the flat zero-copy line against the payload-scaling copy line (a 502x spread over a 380x size increase) as evidence that the win came from not copying bytes, not from a cheaper wakeup.

## Q6: At the 16 KB control size on the Jetson, how much better is zero-copy, and what does the README conclude?

- a) About 500x better; zero-copy always wins at every size
- b) About 2x better; zero-copy is fixed-cost rather than free, and would lose to a plain socket write at a small enough frame
- c) About 2x worse; zero-copy should be avoided for small frames in every case
- d) Identical; the control size hides any difference

**Answer: b)** 10.55 us versus 5.22 us is only about 2x. The README states zero-copy is not free but fixed-cost, and that it would lose outright to a plain socket write at a small enough frame.

## Q7: What does `TestZeroCopyVerification` assert that makes it a real falsification check?

- a) The zero-copy path is faster than the copy path
- b) The zero-copy consumer's `zero_copy_transfer_count` is at least 1, and the copy path's count is exactly 0
- c) Both consumers report a count of at least 1
- d) The counter is incremented once per byte received

**Answer: b)** The counter is incremented once per `recv_fd()`. Asserting that the copy path's count is exactly 0 is the discriminating half: a silent fallback to copying would leave the zero-copy count at 0 and fail the check.

## Q8: Why does `test_integration_ipc.py` also compare the consumer's bytes with the producer's?

- a) The byte comparison replaces the `zero_copy_transfer_count` check
- b) Byte comparison is needed only for the copy path
- c) Fast is not the same claim as correct, so it sends a deterministic byte pattern across two real processes on both paths and asserts the bytes are identical
- d) It measures the benchmark's us per transfer

**Answer: c)** The README separates the two claims: the roundtrip test checks correctness byte for byte on both the zero-copy and copy paths, while the counter checks that the fast path ran.
