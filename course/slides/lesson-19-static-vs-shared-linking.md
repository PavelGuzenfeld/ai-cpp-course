# Lesson 19: Linking Changes Semantics -- Static vs Shared

## Video 19.1: One Symbol, Two Copies (~8 min)

### Slides
- Slide 1: Python has one copy -- A Python module is imported once, so there is one copy of its state. In C++, the same symbol can exist twice in one process, and which one you get changes program behavior, not just binary size.
- Slide 2: The setup -- `registry.cpp` holds one process-global counter behind `register_touch()` and `current_count()`. It is the minimal stand-in for the process-global GType type cache in `gst-nvmm-cpp`. `module_a_native` and `module_b_native` are two separate nanobind modules that both link it.
- Slide 3: Static build -- Each `add_library(linking_registry STATIC ...)` object file is copied whole into every binary that links it. Both `.so` files get their own `linking_demo::g_touch_count`: same source, same name, two storage locations.
- Slide 4: Shared build -- `liblinking_registry.so` is built once. Both modules carry an undefined reference to `register_touch`/`current_count`, resolved to the same loaded copy by the dynamic linker at runtime.
- Slide 5: The switch -- `-DLINKING_REGISTRY_SHARED=ON` rebuilds the registry as one shared library. The default is static.

### Key Takeaway
- Static linking is a compile-time copy, not a runtime reference. For anything with global state, that changes behavior.

## Video 19.2: Making the Bug Deterministic (~10 min)

### Slides
- Slide 1: The test -- `test_linking.py` uses `threading.Barrier(2)` so both modules touch the registry at the same synchronized instant. An explicit barrier, not timing luck, so the result is deterministic on every run.
- Slide 2: The assertion -- After both touches, `module_a_native.current_count()` and `module_b_native.current_count()` must each equal `baseline + 2`.
- Slide 3: Static result -- Two touches happen, but module A reads back `baseline + 1`. It never sees module B's touch. The test fails, and that failure is the point of the lesson.
- Slide 4: Shared result -- One counter, one increment sequence, both modules observe every touch. The test passes.
- Slide 5: The real-world shape -- Two plugins each believe they have fully registered a shared resource, and each is wrong about the other's state.
- Slide 6: Five rounds -- `test_integration_linking.py` repeats the same check across 5 rounds.

### Live Demo
- Build with `colcon build --packages-select nanobind-l19`, run `pytest ai-cpp-l19/ -v` and watch it fail. Remove `build/nanobind-l19` and `install/nanobind-l19`, rebuild with `-DLINKING_REGISTRY_SHARED=ON`, and watch it pass.

### Key Takeaway
- A correct build that produces wrong behavior: nothing here is a compile error or a link error.

## Video 19.3: Proving It With nm and ldd (~10 min)

### Slides
- Slide 1: nm -D symbol codes -- `T` means defined here, in the text section. `U` means undefined here, resolved elsewhere.
- Slide 2: Static build -- `ldd module_a_native.so | grep registry` prints nothing. `nm -D` shows `T _ZN12linking_demo14register_touchEv` in both `.so` files. The identical address is coincidental; it does not mean they share memory at runtime.
- Slide 3: Shared build -- `ldd` now lists `liblinking_registry.so`. `nm -D module_a_native.so` shows `U` for the symbol, and `nm -D liblinking_registry.so` shows the single `T`.
- Slide 4: Why symbol merging does not rescue you -- `sys.getdlopenflags() & os.RTLD_GLOBAL` is `0` on the lesson's interpreter. CPython does not set `RTLD_GLOBAL` for extension modules, so each `.so`'s symbols stay local to it regardless of visibility attributes.
- Slide 5: `-fvisibility=hidden` anyway -- Still good practice on extension modules: internal helper names stay out of `nm -D` and cannot collide with an unrelated module. An embedder that does set `RTLD_GLOBAL` makes it matter more.

### Key Takeaway
- `nm -D` and `ldd` tell you which build you actually got. Verify `RTLD_LOCAL` on your own interpreter before assuming it.

## Video 19.4: ODR and the ABI Boundary (~8 min)

### Slides
- Slide 1: The ODR -- Exactly one definition of `linking_demo::g_touch_count` must exist in the running program. Static linking gives each translation unit only a declaration at compile time, but produces two definitions in the same process. Neither the compiler nor the linker can catch it.
- Slide 2: ABI mismatch -- `_GLIBCXX_USE_CXX11_ABI` controls how `std::string` and `std::vector` are laid out. Two modules built with different values can pass a `std::string` across their boundary and read garbage.
- Slide 3: Same class, more dangerous -- A memory-layout mismatch instead of duplicated state. `readelf -p .comment module_a_native.so` shows the compiler and flags a `.so` was built with.
- Slide 4: Why L9 matters -- Two extension modules bundling different copies of the same static library is a live correctness bug, not a packaging inefficiency.

### Exercises
- Set `CXX_VISIBILITY_PRESET default` on `module_a_native` and rebuild static: does the divergence still reproduce?
- Change the integration test to 4 threads, 2 per module: does the static divergence still land on the expected per-module count?
- Run `readelf -p .comment` against both builds and compare.

### Key Takeaway
- Duplicated global state and mismatched layouts are the same class of bug: two copies of what must be one.
