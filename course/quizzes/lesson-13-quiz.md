# Lesson 13 Quiz: Ownership of a C Handle

## Q1: Why does a C API built around opaque handles need an ownership convention that Python code never needs?

- a) C handles are always larger than Python objects
- b) `destroy()` can only be called from the thread that called `create()`
- c) Any function can be handed a handle without knowing whether it owns it, while in Python the interpreter is the one implicit owner of every object
- d) Python objects cannot be destroyed, so ownership never matters

**Answer: c)** In Python every object has exactly one implicit owner and the question never comes up. A handle passed to a C function carries no such information, so the owner has to be stated explicitly, which is what `OwnedHandle` does at compile time.

## Q2: What happens when `OwnedHandle` is copied?

- a) The copy is a compile error, because the copy constructor is deleted
- b) The handle is duplicated with a second call to `create()`
- c) Both wrappers share the handle and the last one to be destroyed frees it
- d) The copy is a non-owning wrapper

**Answer: a)** Two owners of the same handle is the bug the type exists to prevent, so the compiler refuses the copy outright. Ownership can only be transferred with a move.

## Q3: After `b = std::move(a)`, what is true of `a`?

- a) `a` still owns the handle and destroys it first
- b) `a` is destroyed immediately and the handle is freed
- c) Using `a` is a compile error
- d) `a` no longer owns anything, so its destructor is a no-op

**Answer: d)** Move steals the handle and nulls the source. The destructor of `a` destroys only if it owns, so exactly one destroy happens, from `b`.

## Q4: A function must hand a handle to a C API that will manage it itself. Which `OwnedHandle` member fits, and why?

- a) `get()`, because it returns the raw handle without touching ownership
- b) `release()`, because it opts out of the destructor without leaking
- c) The move constructor, because it destroys the source
- d) `OwnedHandle(h, false)`, because it destroys the handle early

**Answer: b)** `release()` is the escape hatch for code outside RAII's reach: a callback, a C API, or a caller who will manage the handle. `get()` only borrows, so the wrapper would still destroy the handle later and the C API would then use or free it a second time.

## Q5: What was the production bug that this lesson reproduces?

- a) A transform function wrapped a non-owned pointer in the RAII type, and the destructor freed memory the pipeline still owned
- b) A transform function called `release()` twice on the same handle
- c) A move constructor forgot to null the source, so two wrappers owned the handle
- d) A pool leaked handles because the wrapper was non-owning

**Answer: a)** The README cites `PRODUCTION_PLAN.md` section 1.1. The fix was `release()`, but only once someone noticed the destructor was firing on memory it never allocated. In the lesson, the correct wrapper is `OwnedHandle(h, false)`.

## Q6: In `test_one_buggy_transform_corrupts_the_pool`, when does the double-destroy count become non-zero?

- a) As soon as the buggy transform returns
- b) When the pool is cleared and tries to free the same id
- c) When the buggy wrapper is constructed
- d) Never, because the test only checks `live_count()`

**Answer: b)** The buggy wrapper frees the handle immediately but nothing crashes. The count goes non-zero only when the pool is cleared, long after the buggy call site, which is why the bug is hard to trace.

## Q7: What does the signature `void f(OwnedHandle&& h)` tell a reader, compared with `void g(handle_t h)`?

- a) `f` borrows the handle and `g` takes it
- b) Nothing, the two signatures document the same thing
- c) `g` takes the handle from the caller and `f` merely looks at it
- d) `f` takes the handle from the caller, and `g` is borrowing it

**Answer: d)** A raw `handle_t` parameter says "I am borrowing this". An `OwnedHandle&&` says "I am taking this from you". Losing that distinction is exactly how the production bug happened.
