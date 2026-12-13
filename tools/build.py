"""Builds out/port.exe from the ROM code.

  python tools/build.py              # full build: patches -> recompiler -> C -> exe
  python tools/build.py --no-gen     # only recompile the runtime (gen objects are kept)
  python tools/build.py --pristine   # without code patches (shows what the workarounds hide)
  python tools/build.py --release    # no debug info (no port.pdb): smaller, for end users
  python tools/build.py --jobs N     # parallel compile jobs (default: see below)
  python tools/build.py --out-dir O --build-dir B   # builder package (tools/builder.py):
                                     # O instead of out/, B instead of build/
  python tools/build.py --no-seeds   # version-independent: ignore the game's address seed
                                     # file (its addresses belong to one code version) and
                                     # find self-relative addresses instead

Steps:
 1. tools/workarounds/apply.py      code.bin -> out/exefs/code_decomp.bin (+ patches)
 2. tools/recomp_main.py gen        -> build/gen_common.h, gen_tables.c, gen_part00..15.c
 3. tools/workarounds/gen_patches   text replacements in the generated files (the culprit)
 4. zig cc (parallel)               each gen_*.c -> gen_*.o (only if changed: the
                                    SHA-256 of source + header + flags is stored in
                                    gen_*.o.sha256)
 5. zig cc                          runtime + gen_*.o -> out/port.exe

The number of parallel compile jobs is min(cores, parts), limited by the
available memory (tools/buildenv.py: PART_COMPILE_RAM per job).
"""
import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)
import buildenv  # noqa: E402
BUILD = os.path.join(ROOT, "build")
RUNTIME = os.path.join(ROOT, "runtime")

# All runtime sources. Register new files here.
SOURCES = [
    "main.c",
    "cpu/arm_cpu.c",
    "cpu/arm_trace.c",
    "cpu/arm_hooks.c",
    "kernel/hle.c",
    "kernel/fs_archive.c",
    "kernel/romfs_overlay.c",
    "modding/lua_host.c",
    "modding/mod_hooks.c",
    "gpu/gpu.c",
    "gpu/hw_d3d11.c",
    "gpu/hw_present.c",
    "gpu/imgc.c",
    "audio/audio_codec.c",
    "audio/dsp_hle.c",
    "audio/host_output.c",
    "platform/window.c",
    "platform/logtee.c",
    "workarounds.c",
]
INCLUDES = ["", "cpu", "kernel", "gpu", "audio", "platform", "modding"]

# Lua 5.4.7: only the core + sandbox libraries, sources
# unchanged. No lua.c/luac.c/linit.c/liolib.c/loslib.c/ldblib.c/loadlib.c.
LUA_DIR = os.path.join(ROOT, "third_party", "lua")
LUA_SOURCES = [
    "lapi.c", "lcode.c", "lctype.c", "ldebug.c", "ldo.c", "ldump.c", "lfunc.c",
    "lgc.c", "llex.c", "lmem.c", "lobject.c", "lopcodes.c", "lparser.c",
    "lstate.c", "lstring.c", "ltable.c", "ltm.c", "lundump.c", "lvm.c", "lzio.c",
    "lauxlib.c", "lbaselib.c", "lcorolib.c", "lmathlib.c", "lstrlib.c",
    "ltablib.c", "lutf8lib.c",
]
# Fixed string hash seed (otherwise lstate.c takes the time and addresses): mods
# behave the same on every start (order of pairs over string keys).
LUA_DEFINES = ["-Dluai_makeseed(L)=0x4C756121u"]


def lua_flags():
    return ["-I", LUA_DIR] + LUA_DEFINES


def lua_sources():
    return [os.path.join(LUA_DIR, s) for s in LUA_SOURCES]


zig = buildenv.zig


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        sys.stdout.write(p.stdout[-3000:])
        sys.stdout.write(p.stderr[-3000:])
        raise SystemExit("ERROR: %s" % " ".join(cmd[:3]))
    return p


class gen_lock:
    """System-wide lock (temp directory) around generating and compiling the
    gen_*.c files."""

    def __init__(self, folder=None):
        self.folder = folder

    def __enter__(self):
        import tempfile
        import time
        self.f = open(os.path.join(self.folder or tempfile.gettempdir(),
                                   "3ds_gen_build.lock"), "a+")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                    return self
                except OSError:
                    time.sleep(2)
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        self.f.close()


def cflags(release=False):
    flags = ["-std=c11", "-O1"]
    if release:
        flags.append("-s")      # no debug info, no port.pdb
    for inc in INCLUDES:
        flags += ["-I", os.path.join(RUNTIME, inc)]
    return flags


def compile_digest(src, header, flags):
    """Cache key of one generated object: source, shared header, runtime CPU
    headers they include, compiler flags."""
    h = hashlib.sha256()
    for path in [src, header] + sorted(glob.glob(os.path.join(RUNTIME, "cpu", "*.h"))):
        with open(path, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    h.update(" ".join(flags).encode())
    return h.hexdigest()


def part_cost(src):
    """Estimated compile cost of a generated file (see tools/recomp/cli.py);
    files without an estimate (gen_tables.c) are rated by size."""
    with open(src, "rb") as f:
        m = re.search(rb"cost (\d+)", f.read(200))
    return int(m.group(1)) if m else os.path.getsize(src) // 30


def compile_parts(build_dir, release, jobs=None):
    """Compiles the stale gen_*.c to gen_*.o in parallel. Returns the list of
    all gen object paths."""
    srcs = buildenv.gen_sources(build_dir)
    header = os.path.join(build_dir, "gen_common.h")
    flags = cflags(release) + ["-I", build_dir]
    zig_exe = zig()
    todo = []
    objs = []
    for src in srcs:
        obj = os.path.splitext(src)[0] + ".o"
        objs.append(obj)
        digest = compile_digest(src, header, flags)
        stamp = obj + ".sha256"
        old = open(stamp).read().strip() if os.path.exists(stamp) else ""
        if digest != old or not os.path.exists(obj):
            todo.append((src, obj, stamp, digest))
    if not todo:
        print("gen objects up to date (%d files)" % len(objs))
        return objs
    jobs = jobs or buildenv.max_compile_jobs(len(todo))
    jobs = max(1, min(jobs, len(todo)))
    print("compiling %d of %d generated files with %d parallel jobs (takes a few minutes) ..."
          % (len(todo), len(objs), jobs), flush=True)
    t0 = time.time()
    done = [0]

    def one(item):
        src, obj, stamp, digest = item
        run([zig_exe, "cc"] + flags + ["-c", src, "-o", obj])
        with open(stamp, "w") as f:
            f.write(digest)
        done[0] += 1
        print("compiled %s (%d/%d, %.0f s)" % (os.path.basename(src), done[0],
                                              len(todo), time.time() - t0), flush=True)

    # Most expensive first (the generator's cost estimate is in the first line
    # of each part): the long jobs start early and the tail stays short.
    todo.sort(key=lambda t: -part_cost(t[0]))
    # Plain worker threads (the trimmed stdlib of the portable Python has no
    # concurrent.futures). The first error stops the remaining parts.
    pending = list(todo)
    lock = threading.Lock()
    errors = []

    def worker():
        while True:
            with lock:
                if errors or not pending:
                    return
                item = pending.pop(0)
            try:
                one(item)
            except BaseException as e:      # SystemExit from run() included
                with lock:
                    errors.append(e)
                return

    threads = [threading.Thread(target=worker) for _ in range(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--pristine", action="store_true")
    ap.add_argument("--release", action="store_true",
                    help="no debug info (no port.pdb), for end-user builds")
    ap.add_argument("--jobs", type=int, default=0,
                    help="parallel compile jobs for the generated files "
                    "(default: min(cores, parts), limited by free memory)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "out"),
                    help="expects exefs/code.bin, writes exefs/code_decomp.bin + port.exe")
    ap.add_argument("--build-dir", default=BUILD)
    ap.add_argument("--game", default=None,
                    help="game profile from tools/games.py (default: miracle_mask)")
    ap.add_argument("--no-seeds", action="store_true",
                    help="do not use the profile's function seed file (its addresses "
                    "belong to one specific code version); the recompiler seeds self-relative "
                    "addresses (initializer tables, PIC pointers) from the code itself instead")
    a = ap.parse_args()
    import games
    game = games.GAMES[a.game or games.DEFAULT_GAME]
    seed_args = []
    if game["seeds"] and not a.no_seeds:
        seed_args = ["--seed-file", os.path.join(TOOLS, *game["seeds"].split("/"))]
    elif a.no_seeds:
        seed_args = ["--seed-relative"]
    out_dir = os.path.abspath(a.out_dir)
    build_dir = os.path.abspath(a.build_dir)
    os.makedirs(build_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    if not a.no_gen:
        apply_cmd = [sys.executable, os.path.join(TOOLS, "workarounds", "apply.py"),
                     "--code", os.path.join(out_dir, "exefs", "code.bin"),
                     "--out", os.path.join(out_dir, "exefs", "code_decomp.bin")]
        if a.pristine:
            apply_cmd.append("--none")
        print(run(apply_cmd).stdout.strip())

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        # Generate and compile under the same system-wide lock: concurrent
        # builds in the same tree would rewrite files a running zig still
        # reads, and several parallel compile farms exhaust the memory.
        # Release (end-user) builds keep the lock in their own build folder instead
        # of leaving a file in %TEMP%.
        with gen_lock(build_dir if a.release else None):
            # Files of the pre-split layout.
            for old in ("gen_boot.c", "gen_boot.o", "gen_boot.o.sha256"):
                try:
                    os.remove(os.path.join(build_dir, old))
                except OSError:
                    pass
            run([sys.executable, os.path.join(TOOLS, "recomp_main.py"), "gen",
                 "--in", os.path.join(out_dir, "exefs", "code_decomp.bin"),
                 "--out", build_dir, "--prologues", "--seed-pointers", "--trace"]
                + seed_args,
                cwd=ROOT, env=env)
            if not a.pristine:
                sys.path.insert(0, os.path.join(TOOLS, "workarounds"))
                import gen_patches
                gen_patches.apply(buildenv.gen_sources(build_dir))
            # Drop objects of parts that no longer exist.
            keep = set(buildenv.gen_sources(build_dir))
            for o in glob.glob(os.path.join(build_dir, "gen_*.o")):
                if os.path.splitext(o)[0] + ".c" not in keep:
                    for f in (o, o + ".sha256"):
                        if os.path.exists(f):
                            os.remove(f)
            compile_parts(build_dir, a.release, a.jobs or None)

    gen_objs = buildenv.gen_objects(build_dir)
    if not gen_objs:
        raise SystemExit("ERROR: no gen_*.o in %s - run without --no-gen first" % build_dir)
    srcs = [os.path.join(RUNTIME, s) for s in SOURCES] + lua_sources()
    title_def = ["-DGAME_TITLE=\"%s\"" % game["title"]]
    # --release: PORT_RELEASE = no log file by default (runtime/main.c, port.ini [debug] log_file)
    release_def = ["-DPORT_RELEASE=1"] if a.release else []
    run([zig(), "cc"] + cflags(a.release) + lua_flags() + title_def + release_def + srcs + gen_objs
        + ["-o", os.path.join(out_dir, "port.exe"),
           "-luser32", "-lgdi32", "-lwinmm",
           # Work package 7: Windows program without
           # console (--console shows it; pipes
           # for the tools keep working).
           "-Wl,--subsystem,windows"])
    print("built: %s" % os.path.join(out_dir, "port.exe"))


if __name__ == "__main__":
    main()
