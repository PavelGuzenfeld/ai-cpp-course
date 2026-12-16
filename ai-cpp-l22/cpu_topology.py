"""Hybrid P/E split and power state, read from sysfs. Read-only."""

import pathlib

SYSFS_DEVICES = pathlib.Path("/sys/devices")
CPUFREQ = SYSFS_DEVICES / "system/cpu/cpu0/cpufreq"
INTEL_PSTATE = SYSFS_DEVICES / "system/cpu/intel_pstate"


def parse_cpulist(text):
    cpus = []
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


def core_types(sysfs_devices=SYSFS_DEVICES):
    """{"P": cpus, "E": cpus} from the cpu_core and cpu_atom PMU nodes, or None on a non-hybrid part."""
    p_list = sysfs_devices / "cpu_core" / "cpus"
    e_list = sysfs_devices / "cpu_atom" / "cpus"
    if not (p_list.exists() and e_list.exists()):
        return None
    return {"P": parse_cpulist(p_list.read_text()), "E": parse_cpulist(e_list.read_text())}


def core_label(cpu, types):
    if types is None:
        return "type unknown"
    return "P-core" if cpu in types["P"] else "E-core" if cpu in types["E"] else "type unknown"


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return "unreadable"


def power_state():
    return {
        "governor": _read(CPUFREQ / "scaling_governor"),
        "energy_performance_preference": _read(CPUFREQ / "energy_performance_preference"),
        "intel_pstate": _read(INTEL_PSTATE / "status"),
        "no_turbo": _read(INTEL_PSTATE / "no_turbo"),
    }
