# Lesson 13: Ownership of a C Handle

## Video 13.1: Who Owns This Handle?

### Slides
- Slide 1: Python never asks -- Every object has exactly one implicit owner, the interpreter. The question "who owns this" never comes up.
- Slide 2: A C API has no such guarantee -- `handle_t create(); void destroy(handle_t);` Any function can be handed a handle without knowing whether it owns it.
- Slide 3: The stand-in -- `c_api::handle_t` is a `std::uint64_t`. `destroy()` is instrumented to count a double-destroy, a call on a handle that was already destroyed, so tests observe the bug directly without a sanitizer or a crash.

### Key Takeaway
- An opaque C handle has no owner unless something says so explicitly.

## Video 13.2: OwnedHandle -- Move-Only RAII

### Slides
- Slide 1: Copy is deleted -- Two owners of the same handle is the bug this type exists to prevent, so the compiler refuses it outright.
- Slide 2: Move steals and nulls the source -- After `b = std::move(a)`, `a` no longer owns anything and its destructor is a no-op.
- Slide 3: `get()` borrows -- Look at the handle without taking it.
- Slide 4: `release()` is the escape hatch -- Hand a handle to code outside RAII's reach (a callback, a C API, a caller who will manage it) and opt out of the destructor without leaking.
- Slide 5: `OwnedHandle(handle_t h, bool owns)` -- Wraps an existing handle. The destructor destroys only if the wrapper owns.

### Key Takeaway
- Ownership is move-only: copy is deleted, move steals and nulls, `release()` hands ownership out without destroying.

## Video 13.3: The Borrowed-Pointer Double-Free

### Slides
- Slide 1: The production bug -- A transform function wrapped a non-owned pointer in the RAII type. When the wrapper went out of scope, its destructor freed memory the pipeline still owned.
- Slide 2: Buggy versus fixed -- `OwnedHandle(h, true)` on a borrowed handle is wrong. `OwnedHandle(h, false)` makes the destructor a no-op.
- Slide 3: The symptom is delayed -- The buggy wrapper frees the handle immediately but nothing crashes. The pool discovers the problem later, when it tries to free the same id.
- Slide 4: Seeing it in the test -- `test_one_buggy_transform_corrupts_the_pool` shows the double-destroy count going non-zero only when the pool is cleared, not when the buggy transform runs.

### Key Takeaway
- Wrapping a borrowed pointer as owned is a double-free, and the symptom appears far from the bug.

## Video 13.4: Borrow vs. Own at a Function Boundary

### Slides
- Slide 1: Borrow -- Take a raw `handle_t` (or `OwnedHandle const&`). Read through it, never outlive the call, never wrap it as owning.
- Slide 2: Own -- Take an `OwnedHandle` by value, forcing the caller to `std::move` it in, or return one. The function is now responsible for its lifetime.
- Slide 3: The signature is documentation -- A raw `handle_t` says "I am borrowing this." An `OwnedHandle&&` says "I am taking this from you."

### Key Takeaway
- A parameter type documents borrow versus own. Losing that distinction is how the production bug happened.
