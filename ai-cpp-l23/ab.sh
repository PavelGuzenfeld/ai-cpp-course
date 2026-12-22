#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-build/l23}
OLD_IMAGE=${OLD_IMAGE:-edge-ai-performance-aware-course:u2204}
NEW_IMAGE=${NEW_IMAGE:-edge-ai-performance-aware-course}
P_CPU=${P_CPU:-6}
E_CPU=${E_CPU:-16}
REPEATS=${REPEATS:-7}
QUIET_WAIT_S=${QUIET_WAIT_S:-1800}
POLY_FLAGS=("-O2" "-O3" "-O2 -march=x86-64-v3" "-O3 -march=x86-64-v3")

in_image() {
    local image=$1 cpus=$2 pythonpath=$3 ref
    shift 3
    case "$image" in
        u2204) ref=$OLD_IMAGE ;;
        full-run) ref=$NEW_IMAGE ;;
    esac
    docker run --rm --cpuset-cpus="$cpus" --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -e PYTHONPATH="$pythonpath" -v "$ROOT":/w -w /w "$ref" "$@"
}

wait_for_quiet() {
    local deadline=$((SECONDS + QUIET_WAIT_S)) load containers
    while true; do
        load=$(cut -d' ' -f1 /proc/loadavg)
        containers=$(docker ps -q | wc -l)
        if awk -v l="$load" 'BEGIN { exit !(l <= 1.0) }' && [ "$containers" -eq 0 ]; then
            echo "quiet: load $load, no running containers, $(date -u +%H:%M:%SZ)"
            return 0
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "still busy after ${QUIET_WAIT_S}s: load $load, $containers container(s); row skipped" >&2
            return 1
        fi
        sleep 30
    done
}

flag_tag() { echo "$1" | tr -d ' =' | tr -c 'A-Za-z0-9\n' '_'; }

build_modules() {
    local image=$1 cxx=$2
    in_image "$image" "$P_CPU" "" bash -c "
        for lesson in l21 l6; do
            cmake -S ai-cpp-\$lesson -B $OUT/$image/$cxx/\$lesson -DCMAKE_CXX_COMPILER=$cxx > /dev/null
            cmake --build $OUT/$image/$cxx/\$lesson -j2 > /dev/null
        done"
}

build_binaries() {
    local image=$1 cxx=$2 flags
    in_image "$image" "$P_CPU" "" bash -c \
        "mkdir -p $OUT/$image/$cxx && $cxx -O3 -std=c++23 ai-cpp-l23/tax_probe.cpp -o $OUT/$image/$cxx/tax_probe"
    for flags in "${POLY_FLAGS[@]}"; do
        in_image "$image" "$P_CPU" "" bash -c \
            "$cxx $flags -std=c++23 ai-cpp-l12/polynomial_flags.cpp -o $OUT/$image/$cxx/poly$(flag_tag "$flags")"
    done
}

harness_run() {
    local image=$1 cpu=$2 pythonpath=$3 label=$4 result=$5 artifact=$6 flags=$7
    shift 7
    wait_for_quiet || return 0
    mkdir -p "$ROOT/$OUT/results"
    in_image "$image" "$cpu" "$pythonpath" python3 ai-cpp-l23/toolchain_ab.py run --cpu "$cpu" \
        --label "$label" --out "$OUT/results/$result.json" --artifact "$artifact" --flags="$flags" \
        --repeats "$REPEATS" "$@" || echo "row '$label' not recorded" >&2
}

TAX_METRICS=(--metric "malloc+free+fault, 1 MiB" --metric "pipe round trip, 1 B"
    --metric "socketpair round trip, 1 B" --metric "mutex lock+unlock, uncontended" --metric "malloc+free, 64 B")

measure_tax() {
    local image=$1 cxx=$2 label=$3 dir=$OUT/$1/$2/l21
    harness_run "$image" "$P_CPU" "$dir" "$label" tax "$dir/tax_bench.so" "L21 CMake: -O3" \
        "${TAX_METRICS[@]}" -- python3 ai-cpp-l21/measure_tax.py
}

measure_probe() {
    local built_in=$1 run_in=$2 cxx=$3 label=$4 binary=$OUT/$1/$3/tax_probe
    harness_run "$run_in" "$P_CPU" "" "$label" probe "$binary" "-O3" "${TAX_METRICS[@]}" -- "$binary"
}

measure_sequential() {
    local image=$1 cxx=$2 cpu=$3 label=$4 dir=$OUT/$1/$2/l6
    harness_run "$image" "$cpu" "$dir" "$label" sequential "$dir/cache_benchmark.so" "L6 CMake: -O3 -march=native -funroll-loops -ffast-math -flto" \
        --metric "sequential 32 KB" --metric "sequential 64 MB" -- python3 -c \
        "import cache_benchmark as c; print('sequential 32 KB', c.benchmark_sequential(32 << 10, 20000)); print('sequential 64 MB', c.benchmark_sequential(64 << 20, 10))"
}

measure_poly() {
    local built_in=$1 run_in=$2 cxx=$3 flags=$4 label=$5
    local binary=$OUT/$built_in/$cxx/poly$(flag_tag "$flags")
    harness_run "$run_in" "$P_CPU" "" "$label" poly "$binary" "$flags" --metric total -- "$binary"
}

build_all() {
    build_modules u2204 g++-13
    build_modules full-run g++-15
    build_modules full-run g++-16
    build_binaries u2204 g++-13
    build_binaries full-run g++-15
    build_binaries full-run g++-16
    build_binaries u2204 clang++-19
    build_binaries full-run clang++-23
}

measure_tax_rows() {
    measure_tax u2204 g++-13 "old: u2204 g++-13"
    measure_tax full-run g++-15 "new: full-run g++-15"
    measure_tax full-run g++-16 "new: full-run g++-16"
    measure_tax u2204 g++-13 "old again: u2204 g++-13"
}

measure_probe_rows() {
    measure_probe u2204 u2204 g++-13 "probe g++-13, u2204"
    measure_probe u2204 full-run g++-13 "probe g++-13, built u2204, run full-run"
    measure_probe full-run full-run g++-16 "probe g++-16, full-run"
    measure_probe u2204 u2204 g++-13 "probe g++-13, u2204, again"
}

measure_sequential_rows() {
    measure_sequential u2204 g++-13 "$P_CPU" "old: u2204 g++-13, P"
    measure_sequential full-run g++-16 "$P_CPU" "new: full-run g++-16, P"
    measure_sequential u2204 g++-13 "$E_CPU" "old: u2204 g++-13, E"
    measure_sequential full-run g++-16 "$E_CPU" "new: full-run g++-16, E"
    measure_sequential full-run g++-15 "$P_CPU" "new: full-run g++-15, P"
    measure_sequential u2204 g++-13 "$P_CPU" "old again: u2204 g++-13, P"
}

measure_poly_rows() {
    local flags
    for flags in "${POLY_FLAGS[@]}"; do
        measure_poly u2204 u2204 g++-13 "$flags" "g++-13 $flags, u2204"
        measure_poly u2204 full-run g++-13 "$flags" "g++-13 $flags, built u2204, run full-run"
        measure_poly full-run full-run g++-15 "$flags" "g++-15 $flags"
        measure_poly full-run full-run g++-16 "$flags" "g++-16 $flags"
    done
    measure_poly u2204 u2204 clang++-19 "-O2" "clang++-19 -O2, u2204"
    measure_poly full-run full-run clang++-23 "-O2" "clang++-23 -O2"
}

report_all() {
    local result
    for result in tax probe sequential poly; do
        echo "== $result"
        in_image full-run "$E_CPU" "" python3 ai-cpp-l23/toolchain_ab.py report "$OUT/results/$result.json"
    done
}

case "${1:-}" in
    build) build_all ;;
    measure)
        for part in ${2:-tax probe sequential poly}; do
            "measure_${part}_rows"
        done ;;
    report) report_all ;;
    *) echo "usage: $0 build | measure [tax|probe|sequential|poly] | report" >&2; exit 2 ;;
esac
