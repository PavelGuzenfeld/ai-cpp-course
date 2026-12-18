#!/usr/bin/env python3
"""Static Jetson deployment checks: release file, Dockerfile, slim rootfs, host compiler.
Runs without a board. Each check prints its failures and exits 1 if there are any."""

import argparse
import pathlib
import re
import sys

JETPACK_BY_L4T = {"R36": "jetpack6", "R35": "jetpack5"}
MAX_PARALLEL_JOBS = 4
SLIM_FORBIDDEN_TOOLS = ["gcc", "g++", "cc", "ninja", "gdb", "valgrind"]
SLIM_TOOL_DIRS = ["bin", "usr/bin", "usr/local/bin"]
SLIM_REQUIRED_LIBS = ["libnvinfer.so.10", "libcublasLt.so.12", "libcudart.so.12"]
NVCC_MAX_HOST_GCC = {"12.6": 13}
JOB_PATTERNS = [
    re.compile(r"(?:^|\s)-j\s*(\d+)"),
    re.compile(r"--parallel\s+(\d+)"),
    re.compile(r"MAX_JOBS=(\d+)"),
]
UNBOUNDED_JOBS = re.compile(r"-j\s*\$\(nproc\)|-j\s*\$\{?nproc|-j\s*$|--parallel\s*$", re.MULTILINE)


def l4t_major(release_file):
    try:
        match = re.match(r"#\s*(R\d+)\b", pathlib.Path(release_file).read_text())
    except OSError:
        return None
    return match.group(1) if match else None


def check_release(args):
    major = l4t_major(args.release_file)
    if major not in JETPACK_BY_L4T:
        return [f"unsupported or unreadable release: {major}"], None
    return [], JETPACK_BY_L4T[major]


def check_dockerfile(args):
    text = pathlib.Path(args.dockerfile).read_text()
    failures = []
    base = re.search(r"^FROM\s+(\S+)", text, re.MULTILINE)
    tag = re.search(r":(r\d+)", base.group(1)) if base else None
    major = l4t_major(args.release)
    if tag is None or major is None or tag.group(1) != major.lower():
        failures.append(f"base {tag and tag.group(1)} does not match release {major and major.lower()}")
    if base and "dustynv/" in base.group(1) and "PIP_INDEX_URL" not in text:
        failures.append("dustynv base needs PIP_INDEX_URL set")
    if UNBOUNDED_JOBS.search(text):
        failures.append("unbounded parallel jobs")
    for pattern in JOB_PATTERNS:
        failures += [
            f"parallel jobs {n} above {MAX_PARALLEL_JOBS}"
            for n in map(int, pattern.findall(text))
            if n > MAX_PARALLEL_JOBS
        ]
    return failures, None


def check_slim(args):
    root = pathlib.Path(args.rootfs)
    failures = [
        f"forbidden: {tool}"
        for tool in SLIM_FORBIDDEN_TOOLS
        if any((root / d / tool).exists() for d in SLIM_TOOL_DIRS)
    ]
    failures += [
        f"missing: {lib}" for lib in SLIM_REQUIRED_LIBS if not any(root.rglob(lib))
    ]
    return failures, None


def check_host_compiler(args):
    limit = NVCC_MAX_HOST_GCC.get(args.nvcc)
    if limit is None:
        return [f"unknown nvcc version: {args.nvcc}"], None
    if int(args.gcc) > limit:
        return [f"nvcc {args.nvcc} accepts host gcc up to {limit}, got {args.gcc}"], None
    return [], None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rel = sub.add_parser("release")
    rel.add_argument("release_file")
    rel.set_defaults(run=check_release)
    dock = sub.add_parser("dockerfile")
    dock.add_argument("dockerfile")
    dock.add_argument("--release", required=True)
    dock.set_defaults(run=check_dockerfile)
    slim = sub.add_parser("slim")
    slim.add_argument("rootfs")
    slim.set_defaults(run=check_slim)
    host = sub.add_parser("host-compiler")
    host.add_argument("--nvcc", required=True)
    host.add_argument("--gcc", required=True)
    host.set_defaults(run=check_host_compiler)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    failures, result = args.run(args)
    for failure in failures:
        print(failure)
    if result:
        print(result)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
