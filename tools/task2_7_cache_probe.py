"""Record the permission result and system memory state for a Windows standby purge attempt."""
import ctypes as c
from datetime import datetime, timezone
import json
from pathlib import Path


class PerformanceInformation(c.Structure):
    _fields_ = [("cb", c.c_ulong)] + [(n, c.c_size_t) for n in (
        "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
        "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [
        (n, c.c_ulong) for n in ("HandleCount", "ProcessCount", "ThreadCount")]


def measure():
    perf = PerformanceInformation()
    perf.cb = c.sizeof(perf)
    if not c.WinDLL("psapi", use_last_error=True).GetPerformanceInfo(c.byref(perf), perf.cb):
        raise c.WinError(c.get_last_error())
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system_cache_bytes": perf.SystemCache*perf.PageSize,
            "physical_available_bytes": perf.PhysicalAvailable*perf.PageSize,
            "physical_total_bytes": perf.PhysicalTotal*perf.PageSize,
            "system_commit_bytes": perf.CommitTotal*perf.PageSize}


def main():
    out = Path(__file__).resolve().parents[1]/"data/cpu_benchmark/224x224"
    save = out/"raw/cold_cache_probe.json"
    if save.exists():
        raise FileExistsError(save)
    elevated = bool(c.WinDLL("shell32").IsUserAnAdmin())
    before = measure()
    # Same system-request class used for clearing the standby list. The Windows
    # kernel enforces privileges. No privilege is added or bypassed.
    native = c.WinDLL("ntdll").NtSetSystemInformation
    native.restype = c.c_uint32
    native.argtypes = [c.c_ulong, c.c_void_p, c.c_ulong]
    purge = c.c_ulong(4)  # MemoryPurgeStandbyList
    status = native(80, c.byref(purge), c.sizeof(purge))  # SystemMemoryListInformation
    after = measure()
    row = {"evidence": "measured", "method": "Windows standby list purge request",
           "administrator_token": elevated, "ntstatus": f"0x{status:08x}", "before": before, "after": after,
           "rammap_vendor": "https://learn.microsoft.com/en-us/sysinternals/downloads/rammap",
           "file_page_eviction_verified": False, "cold_trials_run": 0,
           "interpretation": "Cold cache is unverified. Aggregate counters cannot establish per-file eviction."}
    save.write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
    processed = out/"processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed/"cold_summary.json").write_text(json.dumps(
        {"evidence": "derived", "status": "unverified", "trials": 0, "throughput": None, "cpu_cost": None,
         "probe_ntstatus": row["ntstatus"]}, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
