#!/usr/bin/env python3
"""Turns PREFAULT_FAULT and THP_SYSTEM tagged lines into the fault table.

Stdlib only, so the lines a board prints can be rendered where tax_bench is not built.
"""

import sys
from dataclasses import dataclass
from typing import Optional

NOT_AVAILABLE = "n/a"
FAULT_TAG = "PREFAULT_FAULT"
THP_TAG = "THP_SYSTEM"

FAULT_FIELDS = (
    "bytes", "mode", "repeat", "page_bytes", "first_minflt", "first_majflt", "first_ns",
    "second_minflt", "second_majflt", "second_ns", "anon_huge_before_kb", "anon_huge_after_kb",
)
COLUMNS = (
    "region", "mode", "first minflt", "first majflt", "first ns/page",
    "second minflt", "second ns/page", "AnonHugePages kB",
)


@dataclass(frozen=True)
class FaultRun:
    bytes: int
    mode: str
    page_bytes: int
    first_minflt: Optional[int]
    first_majflt: Optional[int]
    first_ns: Optional[int]
    second_minflt: Optional[int]
    second_majflt: Optional[int]
    second_ns: Optional[int]
    anon_huge_after_kb: Optional[int]

    @property
    def pages(self):
        return self.bytes // self.page_bytes


def size_label(nbytes):
    return f"{nbytes >> 20} MiB" if nbytes >= 1 << 20 else f"{nbytes >> 10} KiB"


def _fields(line, tag, required):
    fields = dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)
    missing = [name for name in required if name not in fields]
    if missing:
        raise ValueError(f"{tag} line lacks {', '.join(missing)}: {line!r}")
    return fields


def _number(text):
    return None if text == NOT_AVAILABLE else int(text)


def _tagged(text, tag):
    return [line for line in text.splitlines() if line.split(maxsplit=1)[:1] == [tag]]


def parse_runs(text):
    runs = []
    for line in _tagged(text, FAULT_TAG):
        f = _fields(line, FAULT_TAG, FAULT_FIELDS)
        runs.append(FaultRun(
            bytes=int(f["bytes"]), mode=f["mode"], page_bytes=int(f["page_bytes"]),
            first_minflt=_number(f["first_minflt"]), first_majflt=_number(f["first_majflt"]),
            first_ns=_number(f["first_ns"]), second_minflt=_number(f["second_minflt"]),
            second_majflt=_number(f["second_majflt"]), second_ns=_number(f["second_ns"]),
            anon_huge_after_kb=_number(f["anon_huge_after_kb"]),
        ))
    return runs


def parse_thp(text):
    lines = _tagged(text, THP_TAG)
    if not lines:
        return {"enabled": NOT_AVAILABLE, "anon_huge_kb": NOT_AVAILABLE}
    return _fields(lines[-1], THP_TAG, ("enabled", "anon_huge_kb"))


def _span(values, fmt="{:.0f}"):
    if not values or any(v is None for v in values):
        return NOT_AVAILABLE
    low, high = min(values), max(values)
    return fmt.format(low) if low == high else f"{fmt.format(low)}-{fmt.format(high)}"


def _per_page(ns, run):
    return None if ns is None else ns / run.pages


def fault_cells(text):
    groups = {}
    for run in parse_runs(text):
        groups.setdefault((run.bytes, run.mode), []).append(run)
    return [
        {
            "region": size_label(nbytes),
            "mode": mode,
            "first minflt": _span([r.first_minflt for r in runs]),
            "first majflt": _span([r.first_majflt for r in runs]),
            "first ns/page": _span([_per_page(r.first_ns, r) for r in runs], "{:.1f}"),
            "second minflt": _span([r.second_minflt for r in runs]),
            "second ns/page": _span([_per_page(r.second_ns, r) for r in runs], "{:.1f}"),
            "AnonHugePages kB": _span([r.anon_huge_after_kb for r in runs]),
        }
        for (nbytes, mode), runs in groups.items()
    ]


def render_fault_table(text):
    rows = fault_cells(text)
    widths = {c: max([len(c)] + [len(row[c]) for row in rows]) for c in COLUMNS}
    lines = ["  ".join(c.ljust(widths[c]) for c in COLUMNS).rstrip()]
    lines += ["  ".join(row[c].ljust(widths[c]) for c in COLUMNS).rstrip() for row in rows]
    thp = parse_thp(text)
    kb = thp["anon_huge_kb"]
    system_kb = kb if kb == NOT_AVAILABLE else f"{kb} kB"
    lines.append(f"THP enabled: {thp['enabled']}, system AnonHugePages: {system_kb}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render_fault_table(sys.stdin.read()))
