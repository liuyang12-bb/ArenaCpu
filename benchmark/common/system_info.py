"""Collect machine and software provenance outside the timed phase."""

import importlib.metadata
import os
import platform
import subprocess
import sys

import psutil

from .affinity import physical_groups


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            return next(line.split(":", 1)[1].strip() for line in stream if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def machine_info():
    allowed = sorted(psutil.Process().cpu_affinity())
    groups = physical_groups(allowed)
    versions = {"python": platform.python_version()}
    for package in ("numpy", "Pillow", "psutil", "tiktoken", "pyarrow", "matplotlib", "torch", "torchvision"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    power = None
    if os.name == "nt":
        result = subprocess.run(["powercfg", "/GETACTIVESCHEME"], capture_output=True, check=False)
        for encoding in ("utf-8", "gbk", "cp1252"):
            try:
                power = result.stdout.decode(encoding).strip() or None
                break
            except UnicodeError:
                continue
    mem = psutil.virtual_memory()
    return {"cpu_model": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_threads": psutil.cpu_count(), "allowed_cpu_ids": allowed, "physical_cpu_groups": groups,
            "host_memory_total_bytes": mem.total, "available_bytes_before_plan": mem.available,
            "os": platform.platform(), "power_mode": power, "software_versions": versions,
            "python_implementation": sys.implementation.name}
