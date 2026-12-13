"""Dump check and one-shot build of port.exe from a cartridge dump.

  python tools/builder.py check <dump.3ds>
  python tools/builder.py build <dump.3ds> --game <folder> [--keep-build] [--release]
  python tools/builder.py rebuild --game <folder> [--keep-build] [--release]
  python tools/builder.py stamp

`build` creates under <folder> the same layout as the repo
(<folder>/out/port.exe, out/exefs/, out/romfs/, out/romfs_image.bin), so that
port.exe runs unchanged (data paths relative to <folder>, see
runtime/main.c data_root_fallback). Intermediate results (gen_*.c/.o,
zig cache) are kept in <folder>/build and deleted after success.
--release builds without debug info (no port.pdb).

`rebuild` recompiles the game from the ExeFS code kept by an earlier `build`
(<folder>/out/exefs/code.bin): no dump, no extraction. It is the update path of
the launcher after a release brought a newer recompiler. It
fails with an @error if the kept files are missing.

Both commands write <folder>/out/build.stamp after success: a hash of
everything that determines the generated game code (recompiler, workarounds,
runtime, Lua, build script, Zig version). `stamp` prints the stamp of this
source tree; a launcher compares it with the file to decide about an update.
Saves (out/savedata) and port.ini are never touched by either command.

The dump is only read, never copied or modified.

Game versions: every region of the game (product code CTR-P-AKK + any region
letter) is accepted. Only the exact European dump the recompiler's seed file
was taken from counts as tested; any other region or code hash is built without
that seed file (it lists addresses of the tested code) and announces itself
with an `@warning untested version: ...` line (tools/games.py).

Output protocol for a wrapping GUI/launcher (one line per event, UTF-8):
  @step <n>/<m> <Text>   new step
  @progress <0..100>     overall progress
  @error <Text>          error message for the user (English), followed by exit != 0
  @done <port.exe>       done
  @warning <Text>        not an error; shown in the log (e.g. untested game version)
  @version <tested|untested> <Text>   (check only) which version the dump is
All other lines are log.

Messages for the user are in English.
"""
import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))

# --- Identifier of the supported release (EUR module) -------------------------
# Program ID and product code are stored unencrypted in the NCCH header (0x118,
# 0x150). The SHA-256 of the (compressed) ExeFS .code is that of the dump from
# which the addresses in the repo (tools/recomp/seeds_miracle_mask.txt) originate;
# it is also stored in the ExeFS header of the dump itself. No game content,
# only checksums. Per-game identifiers live in tools/games.py; the names below
# are the default profile for existing callers and self-tests.
sys.path.insert(0, TOOLS)
import buildenv  # noqa: E402
import games  # noqa: E402

_DEF = games.GAMES[games.DEFAULT_GAME]
EUR_PROGRAM_ID = _DEF["program_id"]
EUR_PRODUCT = _DEF["product"]
GAME_PREFIX = games.prefix(games.DEFAULT_GAME)
CODE_SHA256 = _DEF["code_sha256"]
REGION_NAMES = games.REGION_NAMES
NOCRYPTO = 0x04          # NCCH-Flag 7, Bit 2
MIN_FREE = 3 << 30       # RomFS files + image + intermediate results (~2.3 GiB)
# One compile job of a generated part needs ~PART_COMPILE_RAM; the rest is for the
# OS and everything else running (tools/buildenv.py).
MIN_RAM = buildenv.PART_COMPILE_RAM + buildenv.RAM_RESERVE
APPDATA_FALLBACK = None  # set by cmd_build: folder used if %APPDATA% is missing


class DumpError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _u32(b, off):
    return struct.unpack_from("<I", b, off)[0]


def check_dump(path, code_sha256=None, game=None):
    """Validate a dump. Returns a dict of identifiers: "game" (profile ID from
    tools/games.py), "product", "region" (name), "tested" (True only for the
    exact version the repo's seed file belongs to: matching product code, title
    ID and code SHA-256) and the usual size/hash fields. Otherwise raises
    DumpError (code: not_found, not_3ds, cia, ncch, truncated, wrong_game,
    encrypted).

    Every region of a known game is accepted (product code = profile prefix +
    any region letter); only the tested version counts as tested.
    game=None accepts any known profile. code_sha256 overrides the profile's
    hash (used by self-tests)."""
    if not os.path.isfile(path):
        raise DumpError("not_found", "The file does not exist: %s" % path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(0x200)
        if len(head) < 0x200:
            raise DumpError("not_3ds", "The file is too small to be a 3DS cartridge dump.")
        if head[0x100:0x104] != b"NCSD":
            if head[0x100:0x104] == b"NCCH":
                raise DumpError("ncch", "This is a single NCCH/CXI partition, not a full "
                                "cartridge dump. Please dump the whole cartridge as a "
                                "decrypted .3ds file (e.g. with GodMode9).")
            if _u32(head, 0) == 0x2020:
                raise DumpError("cia", "This is a CIA file (installable title), not a "
                                "cartridge dump. Please dump the cartridge as a decrypted "
                                ".3ds file (e.g. with GodMode9).")
            raise DumpError("not_3ds", "This is not a 3DS cartridge dump (.3ds). "
                            "No NCSD header found.")
        mu_ncsd = 0x200 << head[0x188 + 6]
        p0_off, p0_size = struct.unpack_from("<II", head, 0x120)
        p0_off *= mu_ncsd
        p0_size *= mu_ncsd
        if p0_size == 0 or p0_off < 0x200:
            raise DumpError("not_3ds", "The cartridge dump has no game partition.")
        if p0_off + 0x200 > size:
            raise DumpError("truncated", "The dump is incomplete (file ends before the "
                            "game partition).")
        f.seek(p0_off)
        ncch = f.read(0x200)
        if ncch[0x100:0x104] != b"NCCH":
            raise DumpError("not_3ds", "Partition 0 of the dump is not a valid NCCH "
                            "(bad or corrupted dump).")
        program_id = struct.unpack_from("<Q", ncch, 0x118)[0]
        product = ncch[0x150:0x160].split(b"\0")[0].decode("ascii", "replace")
        gid = games.by_prefix(product)
        if gid is not None and game is not None and gid != game:
            gid = None
        if gid is None:
            want = [game] if game else list(games.GAMES)
            raise DumpError("wrong_game", "This is not a supported game (found product "
                            "code '%s', title ID %016X; expected %s)." % (
                                product, program_id, ", ".join(
                                    "%s, product code %s + region letter" % (
                                        games.GAMES[g]["title"], games.prefix(g))
                                    for g in want)))
        prof = games.GAMES[gid]
        if code_sha256 is None:
            code_sha256 = prof["code_sha256"]
        mu = 0x200 << ncch[0x188 + 6]
        flags7 = ncch[0x188 + 7]
        exefs_off = _u32(ncch, 0x1A0) * mu
        romfs_off, romfs_size = struct.unpack_from("<II", ncch, 0x1B0)
        romfs_off *= mu
        romfs_size *= mu
        if exefs_off == 0 or romfs_off == 0:
            raise DumpError("not_3ds", "The game partition has no ExeFS/RomFS "
                            "(bad or corrupted dump).")
        if p0_off + romfs_off + romfs_size > size:
            raise DumpError("truncated", "The dump is incomplete (file ends inside the "
                            "game data). Please dump the cartridge again.")
        f.seek(p0_off + exefs_off)
        exefs = f.read(0x200)
        f.seek(p0_off + romfs_off)
        romfs_magic = f.read(4)
        plain = exefs[0:8] == b".code\0\0\0" and romfs_magic == b"IVFC"
        if not plain:
            raise DumpError("encrypted", "The dump is encrypted. Please create a "
                            "decrypted dump (GodMode9: dump the cartridge, then use "
                            "'Decrypt file (...)' on the .3ds) and select that file.")
        code_off, code_size = struct.unpack_from("<II", exefs, 8)
        f.seek(p0_off + exefs_off + 0x200 + code_off)
        digest = hashlib.sha256(f.read(code_size)).hexdigest()
    tested = (product == prof["product"] and program_id == prof["program_id"]
              and digest == code_sha256)
    return {"game": gid, "size": size, "program_id": program_id, "product": product,
            "region": games.region_name(product), "tested": tested,
            "nocrypto_flag": bool(flags7 & NOCRYPTO), "code_sha256": digest}


def untested_warning(info):
    return "@warning untested version: %s (%s)" % (info["region"], info["product"])


def seeds_apply(out, game=None):
    """True if the recompiler may use the profile's seed file for the code kept
    in <out>/exefs/code.bin: only for the exact code the seeds were taken from
    (their addresses are wrong for any other code). Decided from the file
    itself, so `rebuild` needs no dump."""
    prof = games.GAMES[game or games.DEFAULT_GAME]
    if not prof["seeds"]:
        return False
    try:
        h = hashlib.sha256()
        with open(os.path.join(out, "exefs", "code.bin"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return False
    return h.hexdigest() == prof["code_sha256"]


# --- Bau -------------------------------------------------------------------

STEPS = [  # (title, weight in % of total time, roughly measured: ~240 s build step of 8 cores)
    ("Checking the dump", 1),
    ("Extracting ExeFS", 1),
    ("Extracting RomFS files", 3),
    ("Extracting RomFS image", 3),
    ("Recompiling and compiling (takes several minutes)", 90),
    ("Cleaning up", 2),
]


REBUILD_STEPS = [
    ("Checking the game files", 1),
    ("Recompiling and compiling (takes several minutes)", 96),
    ("Cleaning up", 3),
]
STAMP_NAME = "build.stamp"
MIN_FREE_REBUILD = 3 << 29   # generated C + objects + cache, no RomFS (~1.5 GiB)


class Progress:
    def __init__(self, steps=None):
        self.steps = steps or STEPS
        self.base = 0
        self.idx = 0
        self.last = 0

    def step(self, i):
        self.idx = i
        self.base = sum(w for _, w in self.steps[:i])
        self.last = self.base
        emit("@step %d/%d %s" % (i + 1, len(self.steps), self.steps[i][0]))
        emit("@progress %d" % self.base)

    def part(self, frac):
        v = self.base + int(self.steps[self.idx][1] * max(0.0, min(1.0, frac)))
        if v >= self.last:      # never move backwards (parallel jobs report out of order)
            self.last = v
            emit("@progress %d" % v)


def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def fail(message, rc=2):
    emit("@error " + message.replace("\n", " "))
    sys.exit(rc)


def run_step(cmd, env=None, on_line=None):
    """Starts a Python tool and passes its output through line by line."""
    full = [sys.executable, "-u"] + cmd
    env = dict(os.environ if env is None else env)
    if not env.get("APPDATA") and APPDATA_FALLBACK:
        # pyctr needs a per-user config folder and crashes without APPDATA
        os.makedirs(APPDATA_FALLBACK, exist_ok=True)
        env["APPDATA"] = APPDATA_FALLBACK
    emit("> " + " ".join(os.path.basename(c) if i < 2 else c for i, c in enumerate(full)))
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=env, cwd=os.path.dirname(TOOLS),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        emit("  " + line)
        if on_line:
            on_line(line)
    if p.wait() != 0:
        return False
    return True


def cmd_check(a):
    try:
        info = check_dump(a.rom)
    except DumpError as e:
        fail(e.message)
    # Machine-readable version line for the launcher (launcher/protocol.h).
    emit("@version %s %s (%s)" % ("tested" if info["tested"] else "untested",
                                  info["region"], info["product"]))
    emit("OK: %s (%s), %s version, %s, title ID %016X, %.1f MiB, code SHA-256 %s"
         % (games.GAMES[info["game"]]["title"], info["product"], info["region"],
            "tested" if info["tested"] else "UNTESTED", info["program_id"],
            info["size"] / 2**20, info["code_sha256"]))
    return 0


def source_stamp():
    """Hash of everything that determines the generated game code: recompiler,
    workarounds, build script, runtime, Lua and the Zig version. Line endings
    are normalized, so a checkout and a packaged copy give the same value."""
    root = os.path.dirname(TOOLS)
    files = []
    for sub, exts in (("tools/recomp", (".py", ".txt")),
                      ("tools/workarounds", (".py", ".json")),
                      ("runtime", (".c", ".h")),
                      ("third_party/lua", (".c", ".h"))):
        for dp, dns, fns in os.walk(os.path.join(root, *sub.split("/"))):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in fns:
                if fn.lower().endswith(exts):
                    files.append(os.path.join(dp, fn))
    for fn in ("build.py", "games.py", "recomp_main.py"):
        files.append(os.path.join(TOOLS, fn))

    def rel(path):
        return os.path.relpath(path, root).replace("\\", "/")
    h = hashlib.sha256()
    for path in sorted(files, key=rel):
        with open(path, "rb") as f:
            data = f.read().replace(b"\r\n", b"\n")
        h.update(rel(path).encode() + b"\0")
        h.update(data + b"\0")
    try:
        zv = subprocess.run([buildenv.zig(), "version"], capture_output=True, text=True,
                            timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                            ).stdout.strip()
    except (OSError, subprocess.SubprocessError, SystemExit):
        zv = "unknown"
    h.update(("zig " + zv).encode())
    return h.hexdigest()


def write_stamp(out):
    with open(os.path.join(out, STAMP_NAME), "w") as f:
        f.write(source_stamp() + "\n")


def preflight(game, out, build, min_free):
    """Checks shared by build and rebuild: output folder, disk space, memory,
    running port.exe. Returns the path of port.exe."""
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as e:
        fail("Cannot create the output folder %s (%s). Choose a folder you can "
             "write to." % (out, e.strerror))
    free = shutil.disk_usage(game).free
    if free < min_free:
        fail("Not enough disk space in %s: %.1f GB free, about %.1f GB needed."
             % (game, free / 1e9, min_free / 1e9))
    _, avail = buildenv.memory()
    if avail is not None and avail < MIN_RAM:
        fail("Not enough free memory: %.1f GB available, about %.1f GB needed to compile "
             "the game code. Close other programs (browser, games) and try again."
             % (avail / 1e9, MIN_RAM / 1e9))
    if avail is not None and avail < buildenv.RECOMP_RAM:
        # Not fatal: Windows can page, but the recompiler step will be slow.
        emit("warning: only %.1f GB of memory is free; the recompiler step uses up to "
             "%.1f GB, so the build may be slow. Closing other programs helps."
             % (avail / 1e9, buildenv.RECOMP_RAM / 1e9))
    global APPDATA_FALLBACK
    APPDATA_FALLBACK = os.path.join(build, "appdata")
    exe = os.path.join(out, "port.exe")
    if os.path.exists(exe):
        try:
            open(exe, "ab").close()       # fails while port.exe is still running
        except OSError:
            fail("port.exe is still running. Close the game and try again.")
    return exe


def build_env(build):
    return dict(os.environ, PYTHONIOENCODING="utf-8",
                ZIG_GLOBAL_CACHE_DIR=os.path.join(build, "zig-cache"),
                ZIG_LOCAL_CACHE_DIR=os.path.join(build, "zig-cache"))


def compile_step(prog, out, build, exe, env, release):
    seeds = seeds_apply(out)
    emit("recompiler seed file: %s" % ("used (tested code version)" if seeds
         else "not used (code differs from the tested version)"))
    """recompile + compile + link (tools/build.py), with progress."""
    cpat = re.compile(r"compiled \S+ \((\d+)/(\d+),")

    def build_line(line):
        m = cpat.search(line)
        if "compiling " in line and "parallel jobs" in line:
            prog.part(0.1)
        elif m:
            prog.part(0.1 + 0.8 * int(m.group(1)) / max(1, int(m.group(2))))
        elif "gen objects up to date" in line:
            prog.part(0.9)
    t_build = time.time()
    cmd = [os.path.join(TOOLS, "build.py"), "--out-dir", out, "--build-dir", build]
    if release:
        cmd.append("--release")
    if not seeds:
        cmd.append("--no-seeds")
    if not run_step(cmd, env, build_line):
        fail("Building port.exe failed (see log).")
    if not os.path.isfile(exe):
        fail("Building port.exe failed: %s is missing." % exe)
    emit("build step: %.0f s" % (time.time() - t_build))


# The launcher extracts the toolchain and sources into
# <game>/build/<PAYLOAD_TMP> and runs this very script from there; it deletes that
# folder itself afterwards. The clean-up below must leave it alone: the running
# Python and its working directory live in it.
PAYLOAD_TMP = "toolchain-tmp"


def clean_build_dir(build):
    """Deletes the intermediate files in <game>/build (everything except the
    launcher's extracted payload) and the folder itself if nothing is left."""
    try:
        names = os.listdir(build)
    except OSError:
        return
    for name in names:
        if name == PAYLOAD_TMP:
            continue
        p = os.path.join(build, name)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                os.remove(p)
            except OSError:
                pass
    try:
        os.rmdir(build)
    except OSError:
        pass


def finish(out, build, exe, keep_build, t0):
    write_stamp(out)
    if not keep_build:
        clean_build_dir(build)
    emit("@progress 100")
    emit("finished in %.0f s" % (time.time() - t0))
    emit("@done " + exe)
    return 0


def cmd_build(a):
    t0 = time.time()
    prog = Progress()
    game = os.path.abspath(a.game)
    out = os.path.join(game, "out")
    build = os.path.join(game, "build")
    rom = os.path.abspath(a.rom)

    prog.step(0)
    try:
        info = check_dump(rom)
    except DumpError as e:
        fail(e.message)
    emit("dump OK: %s (%016X)" % (info["product"], info["program_id"]))
    if not info["tested"]:
        emit(untested_warning(info))
    if os.path.normcase(os.path.dirname(rom)).startswith(os.path.normcase(out)):
        fail("Please keep the dump outside the output folder.")
    exe = preflight(game, out, build, MIN_FREE)
    env = build_env(build)
    tools = TOOLS

    prog.step(1)
    if not run_step([os.path.join(tools, "extract.py"), "--rom", rom, "--out", out,
                     "--reports", os.path.join(build, "reports")], env):
        fail("Extracting the ExeFS failed (see log).")

    prog.step(2)
    pat = re.compile(r"^\s*(\d+)/(\d+) ")

    def romfs_line(line):
        m = pat.match(line)
        if m and int(m.group(2)):
            prog.part(int(m.group(1)) / int(m.group(2)))
    if not run_step([os.path.join(tools, "extract_romfs.py"), "--rom", rom, "--out", out],
                    env, romfs_line):
        fail("Extracting the RomFS files failed (see log).")

    prog.step(3)
    if not run_step([os.path.join(tools, "romfs_image.py"), rom,
                     os.path.join(out, "romfs_image.bin")], env):
        fail("Extracting the RomFS image failed (see log).")

    prog.step(4)
    compile_step(prog, out, build, exe, env, a.release)

    prog.step(5)
    return finish(out, build, exe, a.keep_build, t0)


def cmd_rebuild(a):
    """Update path: rebuild port.exe from the kept ExeFS code, no dump."""
    t0 = time.time()
    prog = Progress(REBUILD_STEPS)
    game = os.path.abspath(a.game)
    out = os.path.join(game, "out")
    build = os.path.join(game, "build")

    prog.step(0)
    code = os.path.join(out, "exefs", "code.bin")
    if not os.path.isfile(code):
        fail("The kept game files are missing (%s). Please build the game again from "
             "your dump." % code)
    for name in ("romfs_image.bin", "romfs"):
        if not os.path.exists(os.path.join(out, name)):
            fail("The kept game files are incomplete (%s is missing). Please build the "
                 "game again from your dump." % os.path.join(out, name))
    exe = preflight(game, out, build, MIN_FREE_REBUILD)
    env = build_env(build)

    prog.step(1)
    compile_step(prog, out, build, exe, env, a.release)

    prog.step(2)
    return finish(out, build, exe, a.keep_build, t0)


def cmd_stamp(a):
    print(source_stamp())
    return 0


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("rom")
    b = sub.add_parser("build")
    b.add_argument("rom")
    b.add_argument("--game", required=True, help="target folder (afterwards contains out/port.exe)")
    b.add_argument("--keep-build", action="store_true",
                   help="keep gen_*.c/.o and the zig cache in <game>/build")
    b.add_argument("--release", action="store_true",
                   help="build without debug info (no port.pdb)")
    r = sub.add_parser("rebuild", help="rebuild from the kept ExeFS code (no dump)")
    r.add_argument("--game", required=True, help="folder of an earlier build")
    r.add_argument("--keep-build", action="store_true")
    r.add_argument("--release", action="store_true")
    sub.add_parser("stamp", help="print the build stamp of this source tree")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "build": cmd_build, "rebuild": cmd_rebuild,
            "stamp": cmd_stamp}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
