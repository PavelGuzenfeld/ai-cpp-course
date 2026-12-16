# Lesson 19 Quiz: Linking Changes Semantics -- Static vs Shared

## Q1: In the static build, two touches happen but `module_a_native.current_count()` reads back `baseline + 1`. Why?

- a) The barrier releases the threads at different times, so one touch is lost
- b) Each `.so` received its own copy of `linking_demo::g_touch_count`, so module A never sees module B's touch
- c) `register_touch()` is not thread-safe, so one increment overwrites the other
- d) The dynamic linker unloads `module_b_native` before A reads the count

**Answer: b)** Static linking copies the registry object file whole into every binary that links it. Same source and same symbol name, but two separate storage locations. The test uses `threading.Barrier`, so the result is deterministic on every run, not a race.

## Q2: In the shared build, how does `nm -D module_a_native.so | grep register_touch` show the symbol?

- a) As `T`, defined in the text section of the module
- b) As nothing, because the symbol is hidden
- c) As `U`, undefined here and resolved at load time to `liblinking_registry.so`
- d) As `D`, defined in the data section

**Answer: c)** `U` means undefined here, resolved elsewhere. In the shared build the module no longer carries its own copy; it asks the dynamic linker for one and gets the same one `module_b_native.so` gets. In the static build the same command shows `T`.

## Q3: In the static build, `nm -D` shows the same address (`0000000000049143`) for `register_touch` in both modules. What does that mean?

- a) Both modules share the same memory at runtime
- b) The linker merged the two copies into one
- c) Nothing about runtime sharing; the identical address is coincidental because both were built from the same object layout
- d) The registry is secretly a shared library

**Answer: c)** The lesson states the identical address is coincidental and does not mean they share memory at runtime. Each `.so` defines the symbol independently, and `ldd module_a_native.so | grep registry` prints nothing.

## Q4: Why does the static-build divergence reproduce without `-fvisibility=hidden`?

- a) `-fvisibility=hidden` is the default for nanobind modules
- b) The static library is stripped of symbols
- c) The compiler removes duplicate globals
- d) CPython's `dlopen` flags for extension modules do not set `RTLD_GLOBAL`, so each `.so`'s symbols stay local regardless of visibility attributes

**Answer: d)** The lesson checks `sys.getdlopenflags() & os.RTLD_GLOBAL` and gets `0` on its interpreter. Without a global symbol table to merge into, the two default-visibility copies are never interposed. The lesson tells you to verify this on your own interpreter.

## Q5: Why is the duplicated counter an ODR problem that no tool catches at build time?

- a) The compiler reports a multiple-definition error, but only with `-Wall`
- b) Each translation unit sees only a declaration, but the process ends up with two definitions; nothing is a compile error or a link error, and the build is correct yet behaves wrongly
- c) The ODR only applies to templates, so there is no violation
- d) The linker silently picks the first definition and discards the second

**Answer: b)** Both modules include `registry.hpp` and see only the declaration. The ODR concerns definitions in the running program, and static linking yields two in one process. The lesson says it is a correct build that produces the wrong behavior.

## Q6: What does `_GLIBCXX_USE_CXX11_ABI` add to this lesson's problem?

- a) It makes static libraries load twice
- b) It selects between static and shared linking
- c) It controls how `std::string` and `std::vector` are laid out, so modules built with different values can pass a `std::string` across their boundary and read garbage
- d) It controls whether `RTLD_GLOBAL` is set

**Answer: c)** The lesson calls this the same class of problem one level more dangerous: a memory-layout mismatch rather than duplicated state. `readelf -p .comment module_a_native.so` shows the compiler and flags a `.so` was built with.
