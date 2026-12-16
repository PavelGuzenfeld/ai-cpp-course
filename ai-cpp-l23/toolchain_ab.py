"""Lesson 23 harness: record the configuration, gate on load, repeat, compare. Run with no arguments for help."""

import argparse
import dataclasses
import json
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "ai-cpp-l22"))
from cpu_topology import core_label, core_types, power_state  # noqa: E402

VARIABLES = ("compiler", "flags", "python", "libc", "kernel", "core")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
COMMENT_LINE = re.compile(r"^\s*\[\s*\w+\]\s+(.*\S)")


@dataclasses.dataclass(frozen=True)
class Image:
    python: str
    libc: str
    compilers: tuple


IMAGES = {
    "u2204": Image("3.10", "glibc 2.35", ("g++-11", "g++-13", "clang++-19")),
    "full-run": Image("3.14", "glibc 2.43", ("g++-15", "g++-16", "clang++-23")),
}


@dataclasses.dataclass(frozen=True)
class Build:
    """One cell of the matrix. A module is tied to its build image's python; a binary may run in either image."""

    build_image: str
    run_image: str
    compiler: str
    flags: str
    core: str
    kind: str

    def __post_init__(self):
        built = IMAGES[self.build_image]
        if self.compiler not in built.compilers:
            raise ValueError(f"{self.compiler} is not in {self.build_image}")
        if self.kind == "module" and self.build_image != self.run_image:
            raise ValueError(f"a module built in {self.build_image} is built against python {built.python}; "
                             f"{self.run_image} has python {IMAGES[self.run_image].python}")

    def resolved(self):
        ran = IMAGES[self.run_image]
        return {"compiler": self.compiler, "flags": self.flags,
                "python": ran.python if self.kind == "module" else "not in the timed path",
                "libc": ran.libc, "kernel": "host", "core": self.core}

    def __str__(self):
        where = self.build_image if self.build_image == self.run_image else f"{self.build_image}, run in {self.run_image}"
        return f"{self.kind} {self.compiler} {self.flags} in {where}, {self.core}-core"


def differing(a, b):
    ra, rb = a.resolved(), b.resolved()
    return [v for v in VARIABLES if ra[v] != rb[v]]


def _binary(build, run, compiler, flags="-O2", core="P"):
    return Build(build, run, compiler, flags, core, "binary")


def _module(image, compiler, core="P"):
    return Build(image, image, compiler, "lesson CMake flags", core, "module")


COMPARISONS = [
    ("flags, g++-16: -O3", _binary("full-run", "full-run", "g++-16"), _binary("full-run", "full-run", "g++-16", "-O3"), "flags"),
    ("flags, g++-16: -march", _binary("full-run", "full-run", "g++-16"),
     _binary("full-run", "full-run", "g++-16", "-O2 -march=x86-64-v3"), "flags"),
    ("flags, g++-16: both", _binary("full-run", "full-run", "g++-16"),
     _binary("full-run", "full-run", "g++-16", "-O3 -march=x86-64-v3"), "flags"),
    ("flags, g++-13: both", _binary("u2204", "u2204", "g++-13"),
     _binary("u2204", "u2204", "g++-13", "-O3 -march=x86-64-v3"), "flags"),
    ("compiler, new userland", _binary("full-run", "full-run", "g++-15"), _binary("full-run", "full-run", "g++-16"), "compiler"),
    ("compiler, new userland, clang", _binary("full-run", "full-run", "g++-16"),
     _binary("full-run", "full-run", "clang++-23"), "compiler"),
    ("compiler, old userland, clang", _binary("u2204", "u2204", "g++-13"), _binary("u2204", "u2204", "clang++-19"), "compiler"),
    ("compiler 13 to 16, runtime held", _binary("u2204", "full-run", "g++-13"), _binary("full-run", "full-run", "g++-16"), "compiler"),
    ("libc and userland, binary held", _binary("u2204", "u2204", "g++-13"), _binary("u2204", "full-run", "g++-13"), "libc"),
    ("core type", _binary("full-run", "full-run", "g++-16"), _binary("full-run", "full-run", "g++-16", core="E"), "core"),
    ("compiler, module, new image", _module("full-run", "g++-15"), _module("full-run", "g++-16"), "compiler"),
    ("compiler, module, old image", _module("u2204", "g++-13"), _module("u2204", "clang++-19"), "compiler"),
    ("core type, module", _module("full-run", "g++-16"), _module("full-run", "g++-16", core="E"), "core"),
    ("the ticket's upgrade, module", _module("u2204", "g++-13"), _module("full-run", "g++-16"), None),
]


def variable_status(variable):
    if variable == "kernel":
        return "cannot vary here: both images run on the host kernel"
    isolating = [name for name, a, b, _ in COMPARISONS if differing(a, b) == [variable]]
    return "isolated by: " + "; ".join(isolating) if isolating else "not isolated: moves only with the image"


def print_table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def cmd_matrix(_args):
    print_table(["comparison", "A", "B", "differs in", "isolated"],
                [[name, str(a), str(b), ", ".join(differing(a, b)), "yes" if len(differing(a, b)) == 1 else "no"]
                 for name, a, b, _ in COMPARISONS])
    print()
    print_table(["variable", "status"], [[v, variable_status(v)] for v in VARIABLES])
    print()
    print(f"every row runs on kernel {platform.release()}")


def compiler_of(artifact):
    if artifact is None:
        return "not stated: pass --artifact"
    try:
        dump = subprocess.run(["readelf", "-p", ".comment", artifact], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return "unknown, readelf not found"
    found = [m.group(1) for m in map(COMMENT_LINE.match, dump.splitlines()) if m]
    if not found:
        return f"unknown, no .comment section in {artifact}"
    return "; ".join(dict.fromkeys(found))


def os_image():
    try:
        fields = dict(line.split("=", 1) for line in pathlib.Path("/etc/os-release").read_text().splitlines() if "=" in line)
    except OSError:
        return "unknown"
    return fields.get("PRETTY_NAME", "unknown").strip('"')


def pinning():
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) == 1:
        return cpus[0], f"cpu {cpus[0]} ({core_label(cpus[0], core_types())})"
    return None, "not pinned (cpus " + ",".join(map(str, cpus)) + ")"


def read_load(path):
    return float(pathlib.Path(path).read_text().split()[0])


def configuration(args, python_in_path=True):
    cpu, pin_text = pinning()
    return {
        "image": os_image(),
        "compiler": compiler_of(args.artifact),
        "flags": args.flags,
        "python": platform.python_version() if python_in_path else "not in the timed path",
        "libc": " ".join(platform.libc_ver()),
        "kernel": platform.release(),
        "core": core_label(cpu, core_types()) if cpu is not None else "not pinned",
        "pinning": pin_text,
        "power": power_state(),
    }


def print_configuration(config):
    for key in ("image", "compiler", "flags", "python", "libc"):
        print(f"{key}: {config[key]}")
    print(f"kernel: {config['kernel']} (the host's: no image changes it)")
    print(f"pinning: {config['pinning']}")
    print("power: " + ", ".join(f"{k} {v}" for k, v in config["power"].items()))


def refuse(message):
    print(f"refused: {message}", file=sys.stderr)
    sys.exit(3)


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(1)


def apply_cpu(args):
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})


def cmd_config(args):
    apply_cpu(args)
    print_configuration(configuration(args))
    print(f"load: {read_load(args.loadavg):.2f} (1-minute)")


def metric_value(text, prefix):
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            numbers = NUMBER.findall(stripped[len(prefix):])
            if numbers:
                return float(numbers[-1])
    return None


def summary(samples):
    return statistics.median(samples), min(samples), max(samples)


def verdict(a, b):
    if min(a) <= max(b) and min(b) <= max(a):
        return "not distinguishable"
    return "slower" if min(b) > max(a) else "faster"


def run_once(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"{' '.join(command)} exited {result.returncode}: {result.stderr.strip()}")
    return result.stdout


def cmd_run(args):
    apply_cpu(args)
    if pinning()[0] is None:
        refuse("not pinned; pass --cpu N, or run under taskset -c N or docker run --cpuset-cpus=N")
    load_before = read_load(args.loadavg)
    if load_before > args.max_load:
        refuse(f"1-minute load average {load_before:.2f} is above {args.max_load:.2f}; wait and retry")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    config = configuration(args, python_in_path=pathlib.Path(command[0]).name.startswith("python"))
    print_configuration(config)
    for _ in range(args.warmup):
        run_once(command)
    samples = {m: [] for m in args.metric}
    for _ in range(args.repeats):
        out = run_once(command)
        for metric in args.metric:
            value = metric_value(out, metric)
            if value is None:
                fail(f"no line starting with {metric!r} in the output of {' '.join(command)}")
            samples[metric].append(value)
    load_after = read_load(args.loadavg)
    print(f"load: {load_before:.2f} before, {load_after:.2f} after; {args.warmup} warm-up run(s) discarded")
    print_table(["metric", "median", "range", "n"],
                [[m, f"{summary(s)[0]:.2f}", f"{summary(s)[1]:.2f}-{summary(s)[2]:.2f}", str(len(s))] for m, s in samples.items()])
    if args.out:
        out_path = pathlib.Path(args.out)
        records = json.loads(out_path.read_text()) if out_path.exists() else []
        records.append({"label": args.label, "config": config, "metrics": samples,
                        "load_before": load_before, "load_after": load_after, "warmup": args.warmup})
        out_path.write_text(json.dumps(records, indent=1) + "\n")


def config_differences(a, b):
    return [v for v in VARIABLES if a.get(v) != b.get(v)]


def cmd_report(args):
    records = [r for path in args.results for r in json.loads(pathlib.Path(path).read_text())]
    print_table(["label", "image"] + list(VARIABLES),
                [[r["label"], r["config"].get("image", "not recorded")] + [str(r["config"].get(v, "not recorded")) for v in VARIABLES]
                 for r in records])
    print()
    metrics = list(dict.fromkeys(m for r in records for m in r["metrics"]))
    rows = []
    for metric in metrics:
        having = [r for r in records if metric in r["metrics"]]
        chosen = [r for r in having if r["label"] == args.baseline]
        if args.baseline and not chosen:
            fail(f"no record labelled {args.baseline!r} has {metric!r}")
        base = chosen[0] if chosen else having[0]
        having = [base] + [r for r in having if r is not base]
        base_samples = base["metrics"][metric]
        median, lo, hi = summary(base_samples)
        rows.append([metric, base["label"], f"{median:.2f}", f"{lo:.2f}-{hi:.2f}", "baseline", "", ""])
        for other in having[1:]:
            samples = other["metrics"][metric]
            m, lo, hi = summary(samples)
            rows.append([metric, other["label"], f"{m:.2f}", f"{lo:.2f}-{hi:.2f}", f"{(m - median) / median * 100:+.1f}%",
                         verdict(base_samples, samples), ", ".join(config_differences(base["config"], other["config"])) or "nothing recorded"])
    print_table(["metric", "label", "median", "range", "change", "verdict", "differs in"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, func, text in (("config", cmd_config, "print the configuration a number would be recorded with"),
                             ("run", cmd_run, "run a benchmark command pinned, gated on load, repeated")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--cpu", type=int, help="pin this process and the benchmark to one cpu")
        p.add_argument("--artifact", help="the binary or module being measured; its .comment names the compiler")
        p.add_argument("--flags", default="not stated", help="the compile flags, as text for the record")
        p.add_argument("--loadavg", default="/proc/loadavg")
        p.set_defaults(run=func)
        if name == "run":
            p.add_argument("--metric", action="append", required=True, help="output line prefix; the last number on it is the value")
            p.add_argument("--repeats", type=int, default=5)
            p.add_argument("--warmup", type=int, default=1)
            p.add_argument("--max-load", type=float, default=1.0)
            p.add_argument("--label", default="unlabelled")
            p.add_argument("--out", help="append the record to this JSON file")
            p.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("matrix", help="the one-variable-at-a-time comparisons these two images allow").set_defaults(run=cmd_matrix)
    report = sub.add_parser("report", help="compare recorded runs against a baseline label, the first by default")
    report.add_argument("--baseline")
    report.add_argument("results", nargs="+")
    report.set_defaults(run=cmd_report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
