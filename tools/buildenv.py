"""Shared build helpers: Zig discovery, memory queries, generated-file lookup.

Imported by tools/build.py, tools/builder.py and the analysis tools that need the
generated C code or its objects (the recompiler writes several files, see
tools/recomp/cli.py).
"""
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def zig():
    """Path of zig.exe: $ZIG_EXE, then the release layout
    (<root>/toolchain/zig/zig.exe or .../zig/ziglang/zig.exe; in the release
    layout the root is also the parent of src/), then the `ziglang` Python
    package."""
    env = os.environ.get("ZIG_EXE")
    if env:
        if not os.path.isfile(env):
            raise SystemExit("ERROR: ZIG_EXE points to a missing file: %s" % env)
        return env
    roots = [ROOT]
    if os.path.basename(ROOT).lower() == "src":
        roots.append(os.path.dirname(ROOT))
    for r in roots:
        for rel in (("toolchain", "zig", "zig.exe"), ("toolchain", "zig", "ziglang", "zig.exe")):
            p = os.path.join(r, *rel)
            if os.path.isfile(p):
                return p
    import ziglang
    return os.path.join(os.path.dirname(ziglang.__file__), "zig.exe")


def memory():
    """(total, available) physical memory in bytes; (None, None) if unknown."""
    if os.name == "nt":
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MemStatus()
        st.dwLength = ctypes.sizeof(MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullTotalPhys, st.ullAvailPhys
        return None, None
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"], info.get("MemAvailable", info["MemFree"])
    except (OSError, KeyError, ValueError):
        return None, None


# Peak working set of one `zig cc -O1` compile of a generated part
# (measured with tools/build.py).
PART_COMPILE_RAM = 1200 << 20
# Peak private memory of the recompiler (scan + generate), measured.
RECOMP_RAM = 4900 << 20
# Memory kept free for the OS and everything else while compiling.
RAM_RESERVE = 1024 << 20


def max_compile_jobs(parts, cores=None):
    """Compile job count: min(cores, parts), limited by available memory
    (at least 1)."""
    cores = cores or os.cpu_count() or 1
    jobs = min(cores, parts)
    _, avail = memory()
    if avail is not None:
        jobs = min(jobs, max(1, (avail - RAM_RESERVE) // PART_COMPILE_RAM))
    return max(1, int(jobs))


def gen_sources(build_dir):
    """Generated translation units in build_dir: gen_tables.c + gen_partNN.c."""
    out = []
    t = os.path.join(build_dir, "gen_tables.c")
    if os.path.isfile(t):
        out.append(t)
    out += sorted(glob.glob(os.path.join(build_dir, "gen_part*.c")))
    return out


def gen_objects(build_dir):
    """Object files belonging to gen_sources (existing ones)."""
    return [os.path.splitext(s)[0] + ".o" for s in gen_sources(build_dir)
            if os.path.isfile(os.path.splitext(s)[0] + ".o")]


def read_gen_text(build_dir, encoding="utf-8"):
    """Concatenated text of all generated C sources (header excluded)."""
    parts = []
    for s in gen_sources(build_dir):
        with open(s, "r", encoding=encoding, errors="replace") as f:
            parts.append(f.read())
    return "\n".join(parts)
