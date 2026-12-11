"""Bind the parent and each loader worker to verified CPU topology."""

import ctypes
import os
from pathlib import Path
import struct

import psutil


def physical_groups(allowed):
    """Return logical siblings grouped by physical core, restricted to allowed CPUs."""
    if os.name == "nt":
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, RelationProcessorCore, AMD64.
        if ctypes.sizeof(ctypes.c_void_p) != 8 or psutil.cpu_count() > 64:
            raise RuntimeError("Windows CPU topology is implemented for x64 with one processor group")
        get_info = ctypes.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformationEx
        get_info.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        length = ctypes.c_ulong()
        get_info(0, None, ctypes.byref(length))
        buf = ctypes.create_string_buffer(length.value)
        if not get_info(0, buf, ctypes.byref(length)):
            raise ctypes.WinError(ctypes.get_last_error())
        pos = 0
        groups = []
        while pos < length.value:
            rel, size = struct.unpack_from("<II", buf, pos)
            group_count = struct.unpack_from("<H", buf, pos + 30)[0]
            mask, group_id = struct.unpack_from("<QH", buf, pos + 32)
            if rel != 0 or size < 48 or group_count != 1 or group_id != 0:
                raise RuntimeError("Unexpected Windows physical CPU topology")
            groups.append([i for i in allowed if mask & (1 << i)])
            pos += size
        return sorted(g for g in groups if g)
    groups = {}
    for cpu in allowed:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((topo / "physical_package_id").read_text().strip(), (topo / "core_id").read_text().strip())
        groups.setdefault(key, []).append(cpu)
    return sorted(groups.values())


def select_cpus(groups, count, kind):
    one_per_core = [g[0] for g in groups]
    ordered = one_per_core if kind == "physical" else one_per_core + [cpu for g in groups for cpu in g[1:]]
    if kind not in {"physical", "logical"} or count <= 0 or count > len(ordered):
        raise ValueError(f"Unavailable affinity: {count} {kind}; topological groups={groups}")
    return sorted(ordered[:count])


def bind(cpus):
    process = psutil.Process()
    process.cpu_affinity(cpus)
    actual = sorted(process.cpu_affinity())
    if actual != sorted(cpus):
        raise RuntimeError(f"CPU affinity verification failed: requested={cpus}, actual={actual}")
    return actual
