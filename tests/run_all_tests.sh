#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PASS=0
FAIL=0
SKIP=0

# L3's components are submodules. Uninitialised, they are empty directories
# that colcon skips without complaint, so say so rather than reporting a pass.
if [ ! -f "$PROJECT_ROOT/ai-cpp-l3/shm/CMakeLists.txt" ]; then
    echo "ERROR: ai-cpp-l3 submodules are not initialised."
    echo "Run: git submodule update --init --recursive"
    exit 1
fi

echo "========================================="
echo "  edge-ai-performance-aware-course Test Runner"
echo "  All tests run inside Docker container"
echo "========================================="
echo ""

run_test() {
    local label="$1"
    local cmd="$2"
    echo "--- $label ---"
    if eval "$cmd" 2>&1; then
        echo "$label: PASSED"
        PASS=$((PASS + 1))
    else
        local exit_code=$?
        if [ $exit_code -eq 5 ]; then
            echo "$label: NO TESTS COLLECTED (skipped)"
            SKIP=$((SKIP + 1))
        else
            echo "$label: FAILED"
            FAIL=$((FAIL + 1))
        fi
    fi
    echo ""
}

l12_tidy_lane() (
    local tidy
    tidy="$(command -v clang-tidy-23 || command -v clang-tidy)" || return 1
    cd "$PROJECT_ROOT/ai-cpp-l12"
    if "$tidy" dirty_code.cpp -- -std=c++23 > /dev/null 2>&1; then
        echo "dirty_code.cpp passed clang-tidy"
        return 1
    fi
    "$tidy" clean_code.cpp -- -std=c++23
)

# ---- Phase 1: Python-only tests (no build required) ----
run_test "L5 Python Optimization" \
    "pytest $PROJECT_ROOT/ai-cpp-l5/ -v"

# ---- Phase 2: Tests requiring compiled modules ----
# Source colcon install if available
if [ -f "$PROJECT_ROOT/install/setup.bash" ]; then
    # install/setup.bash references COLCON_TRACE without a default, which
    # aborts under our own `set -u` (unbound variable).
    set +u
    source "$PROJECT_ROOT/install/setup.bash"
    set -u
fi

run_test "L2 Image Processing" \
    "pytest $PROJECT_ROOT/ai-cpp-l2/ -v"

run_test "L3 Shared Memory" \
    "PYTHONPATH=$PROJECT_ROOT/ai-cpp-l3:\${PYTHONPATH:-} pytest $PROJECT_ROOT/ai-cpp-l3/test_shm.py $PROJECT_ROOT/ai-cpp-l3/test_integration_shm.py -v"

run_test "L4 Nanobind" \
    "pytest $PROJECT_ROOT/ai-cpp-l4/ -v"

run_test "L6 Measurement" \
    "pytest $PROJECT_ROOT/ai-cpp-l6/ -v"

run_test "L7 GPU" \
    "REQUIRE_CUDA_KERNEL=\$(command -v nvcc >/dev/null && echo 1 || echo 0) pytest $PROJECT_ROOT/ai-cpp-l7/ -v"

run_test "L8 Compile-Time Concepts" \
    "pytest $PROJECT_ROOT/ai-cpp-l8/ -v"

run_test "L7J GPU on Jetson" \
    "PYTHONPATH=$PROJECT_ROOT/ai-cpp-l7j:\${PYTHONPATH:-} pytest $PROJECT_ROOT/ai-cpp-l7j/ -v"

run_test "L1 Portable SIMD" \
    "pytest $PROJECT_ROOT/ai-cpp-l1/ -v"

run_test "L9 Packaging" \
    "pip3 install -q $PROJECT_ROOT/ai-cpp-l9 && pytest $PROJECT_ROOT/ai-cpp-l9/ -v"

run_test "L10 Optimization Rounds" \
    "pytest $PROJECT_ROOT/ai-cpp-l10/ -v"

run_test "L11 Memory Safety" \
    "PYTHONPATH=$PROJECT_ROOT/ai-cpp-l11:\${PYTHONPATH:-} pytest $PROJECT_ROOT/ai-cpp-l11/ -v"

run_test "L13 Ownership of a C Handle" \
    "pytest $PROJECT_ROOT/ai-cpp-l13/ -v"

run_test "L14 Mocking a Vendor C API" \
    "pytest $PROJECT_ROOT/ai-cpp-l14/ -v"

run_test "L15 Threading and Atomics" \
    "pytest $PROJECT_ROOT/ai-cpp-l15/ -v"

run_test "L16 Zero-Copy IPC" \
    "pytest $PROJECT_ROOT/ai-cpp-l16/ -v"

run_test "L17 Falsifier-First" \
    "pytest $PROJECT_ROOT/ai-cpp-l17/ -v"

run_test "L20 Numerical Robustness" \
    "pytest $PROJECT_ROOT/ai-cpp-l20/ -v"

run_test "L18 Golden Oracles and Sanitizers" \
    "pytest $PROJECT_ROOT/ai-cpp-l18/ -v"

run_test "L21 Machine Model: the tax table" \
    "pytest $PROJECT_ROOT/ai-cpp-l21/ -v"

run_test "L22 Affinity, Hybrid Cores and Real-Time Scheduling" \
    "pytest $PROJECT_ROOT/ai-cpp-l22/ -v -rs"

run_test "L23 Same Hardware, New Toolchain" \
    "pytest $PROJECT_ROOT/ai-cpp-l23/ -v -rs"

run_test "L24 Stage-by-Engine Placement" \
    "pytest $PROJECT_ROOT/ai-cpp-l24/ -v -rs"

run_test "L25 Jetson Deployment Checklist" \
    "pytest $PROJECT_ROOT/ai-cpp-l25/ -v -rs"

run_test "L12 clang-tidy rejects dirty_code, accepts clean_code" \
    "l12_tidy_lane"

# L19's default (static) build is SUPPOSED to fail this test -- that failure
# is the lesson. See ai-cpp-l19/README.md.
echo "--- L19 Linking Semantics (static build, expected FAIL) ---"
if pytest "$PROJECT_ROOT/ai-cpp-l19/" -v 2>&1; then
    echo "L19 Linking Semantics: FAILED (static build should not pass this -- see README.md)"
    FAIL=$((FAIL + 1))
else
    echo "L19 Linking Semantics: PASSED (failed as expected for a static build)"
    PASS=$((PASS + 1))
fi
echo ""

# ---- Summary ----
echo "========================================="
echo "  Summary"
echo "========================================="
echo "  Passed:  $PASS"
echo "  Failed:  $FAIL"
echo "  Skipped: $SKIP"
echo "========================================="

if [ $FAIL -gt 0 ]; then
    exit 1
fi

exit 0
