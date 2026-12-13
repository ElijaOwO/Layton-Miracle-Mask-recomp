"""Builds the one-file release: <out>/Layton Miracle Mask Recomp.exe.

  python tools/package.py --toolchain <dir> --out <dir> [--stage <dir>] [--keep-stage]
                          [--launcher <exe>]

<toolchain dir> contains python/ (portable, isolated ._pth) and zig/ (either
zig/zig.exe + lib/ or zig/ziglang/zig.exe + lib/); it is normalized to
toolchain/python and toolchain/zig. The launcher is built with
tools/build_launcher.py unless --launcher points at a built exe.

The script
  1. stages the payload (toolchain/ + src/, the folder layout the builder runs
     from) in --stage (default <out>/_stage, deleted afterwards unless
     --keep-stage),
  2. verifies that no game data, bytecode or git data ended up in it,
  3. computes the build stamp of the staged sources (builder.py stamp, run by the
     staged Python and Zig: the launcher compares it with the game's stamp to offer
     an update without decompressing anything),
  4. packs the staged files into a stream, cuts it into 32 MiB chunks and
     compresses every chunk with the Windows Compression API (LZMS, cabinet.dll
     through ctypes, so no third-party code is involved),
  5. appends chunks + header + trailer to the launcher exe (format: launcher/launcher.c)
     and verifies the result by decompressing every chunk again.

The release contains no game data: a fixed list of source folders is copied, and
the script refuses to finish if a dump, extracted data, test output, bytecode
cache or git data ends up in the result. Next to the exe it writes LICENSE,
THIRD_PARTY_NOTICES.txt and README.txt as the text for the download page.
"""
import argparse
import ctypes
import hashlib
import importlib.metadata
import os
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_launcher  # noqa: E402

NAME = "Layton Miracle Mask Recomp"            # launcher exe name
# Repo subset needed to build the game (src/). Everything else (tests, docs,
# analysis tools, azahar, reports, out) stays out.
SRC_TOOL_FILES = ["builder.py", "build.py", "buildenv.py", "games.py", "recomp_main.py",
                  "extract.py", "extract_romfs.py", "romfs_image.py", "nokeys.py"]
SRC_TOOL_DIRS = ["recomp", "workarounds"]
SRC_DIRS = ["runtime"]
FORBIDDEN_SUFFIX = (".3ds", ".cci", ".cia", ".cxi", ".cfa", ".3dsx", ".bcstm", ".bcsar",
                    ".moflex", ".fa", ".pyc", ".pdb")
# Not allowed anywhere in src/ (the toolchain legitimately has binary data files).
FORBIDDEN_SRC_SUFFIX = (".bin", ".bmp", ".png", ".json.bak")
FORBIDDEN_DIRS = ("__pycache__", ".git")
FORBIDDEN_SRC_DIRS = ("out", "reports", "scratch", "build", "tmp", "mods")

# Payload format (see launcher/launcher.c)
MAGIC = b"MMRPAYL1"
CHUNK = 32 << 20                    # raw bytes per chunk; also the LZMS block size
LZMS = 5                            # COMPRESS_ALGORITHM_LZMS
BLOCK_SIZE_CLASS = 1                # COMPRESS_INFORMATION_CLASS_BLOCK_SIZE


def ignore(_dir, names):
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pdb"))]


def copy_tree(src, dst):
    shutil.copytree(src, dst, ignore=ignore)


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(text)


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().replace("\r\n", "\n")


def dist_license(dist, names=("license", "licence", "copying")):
    """Text of the license file(s) shipped in an installed distribution."""
    try:
        d = importlib.metadata.distribution(dist)
    except importlib.metadata.PackageNotFoundError:
        return None
    out = []
    for f in d.files or []:
        low = f.name.lower()
        if any(low.startswith(n) for n in names) and "test" not in str(f).lower():
            out.append(read_text(str(d.locate_file(f))))
    return "\n".join(out) if out else None


def find_zig_layout(tc):
    """Returns (zig_dir containing zig.exe and lib/, license file)."""
    for cand in (os.path.join(tc, "zig"), os.path.join(tc, "zig", "ziglang")):
        if os.path.isfile(os.path.join(cand, "zig.exe")) and \
                os.path.isdir(os.path.join(cand, "lib")):
            return cand
    raise SystemExit("ERROR: no zig.exe + lib/ under %s\\zig" % tc)


def stage_toolchain(tc, out):
    py_src = os.path.join(tc, "python")
    if not os.path.isfile(os.path.join(py_src, "python.exe")):
        raise SystemExit("ERROR: %s has no python.exe" % py_src)
    py_dst = os.path.join(out, "toolchain", "python")
    copy_tree(py_src, py_dst)
    # Isolated Python: a ._pth file replaces sys.path completely. The spike's
    # file pointed at ..\zig for `import ziglang`; the layout has no such package.
    for fn in os.listdir(py_dst):
        if fn.endswith("._pth"):
            keep = [l for l in read_text(os.path.join(py_dst, fn)).split("\n")
                    if l.strip() and "zig" not in l.lower()]
            write_text(os.path.join(py_dst, fn), "\n".join(keep) + "\n")
    zig_src = find_zig_layout(tc)
    zig_dst = os.path.join(out, "toolchain", "zig")
    os.makedirs(zig_dst)
    shutil.copy2(os.path.join(zig_src, "zig.exe"), zig_dst)
    copy_tree(os.path.join(zig_src, "lib"), os.path.join(zig_dst, "lib"))
    lic = os.path.join(zig_src, "LICENSE")
    if os.path.isfile(lic):
        shutil.copy2(lic, zig_dst)
    return zig_src


def stage_src(out):
    src = os.path.join(out, "src")
    for d in SRC_DIRS:
        copy_tree(os.path.join(ROOT, d), os.path.join(src, d))
    os.makedirs(os.path.join(src, "tools"))
    for f in SRC_TOOL_FILES:
        shutil.copy2(os.path.join(ROOT, "tools", f), os.path.join(src, "tools", f))
    for d in SRC_TOOL_DIRS:
        copy_tree(os.path.join(ROOT, "tools", d), os.path.join(src, "tools", d))
    lua = os.path.join(ROOT, "third_party", "lua")
    os.makedirs(os.path.join(src, "third_party", "lua"))
    for f in os.listdir(lua):
        if f.endswith((".c", ".h")) or f == "LICENSE":
            shutil.copy2(os.path.join(lua, f), os.path.join(src, "third_party", "lua", f))
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(src, "LICENSE"))


NOTICE_HEAD = """THIRD-PARTY NOTICES - Miracle Mask Recomp
=========================================

This download contains no game code and no game data. It contains the source code
of the recompiler and the runtime (GPL-3.0, see LICENSE) and the following
third-party components, used under their own licenses. The full license texts
follow below. All of them are bundled inside Layton Miracle Mask Recomp.exe and
are unpacked only temporarily while the game is built.

Component                         License
--------------------------------  ----------------------------------------------
Lua 5.4 (src/third_party/lua)     MIT
capstone 5.0 (Python package)     BSD 3-clause
pyctr (Python package)            MIT
pycryptodomex (Python package)    BSD 2-clause / public domain parts
Python 3.13 (toolchain/python)    PSF License Agreement
Zig (toolchain/zig)               MIT; contains parts of LLVM (Apache-2.0 with
                                  LLVM exception) and the mingw-w64 runtime
                                  (public domain / ZPL / BSD parts, see COPYING)
xBRZ-like texture filter          The filter in runtime/gpu is an own
                                  implementation after the published description
                                  of xBRZ (GPL-3.0); it is covered by this
                                  project's GPL-3.0 license (LICENSE).

The bundled tools are stored compressed with the LZMS compressor of the Windows
Compression API (cabinet.dll, part of Windows); no third-party compression code
is used.
"""


def stage_notices(out, zig_src):
    sections = [NOTICE_HEAD]

    def add(title, text):
        if not text:
            print("warning: no license text found for", title)
            text = "(license text not available in this build environment)"
        sections.append("\n\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78 + "\n\n" + text.strip() + "\n")

    add("Lua (MIT)", read_text(os.path.join(ROOT, "third_party", "lua", "LICENSE")))
    add("capstone (BSD 3-clause)", dist_license("capstone"))
    add("pyctr (MIT)", dist_license("pyctr"))
    add("pycryptodomex (BSD / public domain)", dist_license("pycryptodomex"))
    py_lic = os.path.join(sys.base_prefix, "LICENSE.txt")
    add("Python (PSF License Agreement)", read_text(py_lic) if os.path.isfile(py_lic) else None)
    zl = os.path.join(zig_src, "LICENSE")
    add("Zig (MIT)", read_text(zl) if os.path.isfile(zl) else None)
    mingw = os.path.join(zig_src, "lib", "libc", "mingw", "COPYING")
    add("mingw-w64 runtime (as shipped in Zig)", read_text(mingw) if os.path.isfile(mingw) else None)
    llvm = None
    try:
        import ziglang
        p = os.path.join(os.path.dirname(ziglang.__file__), "lib", "libcxx", "LICENSE.TXT")
        if os.path.isfile(p):
            llvm = read_text(p)
    except ImportError:
        pass
    add("LLVM (Apache-2.0 with LLVM exception; Zig is built on LLVM/Clang)", llvm)
    write_text(os.path.join(out, "THIRD_PARTY_NOTICES.txt"), "".join(sections))


README = """Professor Layton and the Miracle Mask - Recomp
==============================================

A native Windows port of the 3DS game, made by static recompilation. This download
is ONE file and contains NO game data and no game code. You build the game on your
own PC from your own copy of the game.

What you need
-------------
* Windows 10 or 11 (64-bit), a DirectX 11 capable graphics card
* Your own dump of the game as a DECRYPTED .3ds or .cci file (for example made
  with GodMode9 on your own console: dump the cartridge, then "Decrypt file" on
  the dump). Tested with the European version; other versions are accepted but
  untested (they may crash or show errors; please report problems). Encrypted
  dumps, CIA files and other games are rejected with a message.
* Free disk space: about 3.5 GB while the game is built, about 1.6 GB afterwards
* 8 GB of RAM or more; close other programs while the game is built
* Do not put the game folder into "C:\\Program Files" or any other protected folder.

First start
-----------
1. Start Layton Miracle Mask Recomp.exe (it can stay in your Downloads folder).
   Windows SmartScreen may warn ("Windows protected your PC") because the file
   is not code-signed: click "More info", then "Run anyway".
2. Click "Select dump...", choose your .3ds file. The launcher checks it.
3. The game is built into the folder "Layton Miracle Mask Recomp" next to the
   exe. "Change..." next to "Game folder" chooses another empty folder (for
   example on a drive with more free space). Click "Build". This takes a few
   minutes (typically 5-20 minutes, depending on your processor). The
   processor is busy meanwhile. "Show log" shows the details; "Cancel" stops the
   build.
4. Click "Play". The launcher closes and the game starts.

How it works: the exe contains the build tools (compressed). During a build they
are unpacked into a temporary folder inside the game folder (build\\toolchain-tmp)
and deleted again when the build ends, also after an error or a cancel. The
finished game folder holds only what is needed to play.

Later starts go to the launcher with "Play" ready. If a newer release brings an
improved game build, the launcher offers "Update game": it rebuilds from the data
kept in the game folder, without asking for the dump again. The launcher only
looks at the folder "Layton Miracle Mask Recomp" next to the exe on start. If you
built into another folder, click "Change..." and choose that folder again: the
launcher recognizes the finished game there. You can also start out\\port.exe in
the game folder directly; the exe is not needed to play.

Settings and saves
------------------
* In the game: right-click into the game window or press F1 for the settings
  menu (resolution 1x-4x, texture filter, fullscreen, volume, FPS display).
  F11 toggles fullscreen. Keys, gamepad and more are in out\\port.ini.
* Saves: out\\savedata, settings: out\\port.ini, both inside the game folder.
  They are not touched by builds and updates. Copy these two to back them up.

Known limits
------------
* Work in progress: not every part of the game has been tested. Only the
  European version is tested; other versions are built without the address list
  of the tested one and may behave differently.
* The first build and every update need several minutes and temporarily ~3.5 GB.
* The exe is unsigned, so SmartScreen warns once. Antivirus programs may
  also scan the freshly built port.exe for a while.
* No log files are left behind. If a build fails or is cancelled, the launcher
  writes build.log into the game folder: please attach it to a bug report. The game
  itself writes no log either; for a bug report set "log_file = 1" in the [debug]
  section of out\\port.ini, then logs\\port-*.log is written next to port.exe.

Uninstall: delete the game folder (and the exe).

Licenses: LICENSE (GPL-3.0) and THIRD_PARTY_NOTICES.txt.
This is an unofficial fan project, not affiliated with or endorsed by the
rights holders of Professor Layton. No game content is distributed.
"""


def verify_clean(out):
    problems = []
    for dp, dns, fns in os.walk(out):
        rel = os.path.relpath(dp, out)
        in_src = rel == "src" or rel.startswith("src" + os.sep)
        for d in dns:
            if d.lower() in FORBIDDEN_DIRS or (in_src and d.lower() in FORBIDDEN_SRC_DIRS):
                problems.append(os.path.join(rel, d))
        for fn in fns:
            low = fn.lower()
            if low.endswith(FORBIDDEN_SUFFIX) and not low.endswith(".log") or \
                    (in_src and low.endswith(FORBIDDEN_SRC_SUFFIX)):
                problems.append(os.path.join(rel, fn))
    if problems:
        raise SystemExit("ERROR: unwanted files in the release:\n  " + "\n  ".join(problems[:30]))


# --- payload ---------------------------------------------------------------

def compute_stamp(stage):
    """Build stamp of the staged sources, computed by the staged Python and Zig
    exactly as the launcher's build will see them."""
    py = os.path.join(stage, "toolchain", "python", "python.exe")
    builder = os.path.join(stage, "src", "tools", "builder.py")
    env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
           "ZIG_EXE": os.path.join(stage, "toolchain", "zig", "zig.exe"),
           "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([py, "-I", "-u", builder, "stamp"], cwd=os.path.join(stage, "src"),
                       env=env, capture_output=True, text=True)
    lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    if p.returncode != 0 or not lines or len(lines[-1]) != 64:
        raise SystemExit("ERROR: builder.py stamp failed:\n" + p.stdout + p.stderr)
    return lines[-1]


def list_files(stage):
    """(relative path with '/', full path) of every staged file, sorted."""
    out = []
    for dp, dns, fns in os.walk(stage):
        dns.sort()
        for f in fns:
            full = os.path.join(dp, f)
            out.append((os.path.relpath(full, stage).replace("\\", "/"), full))
    out.sort()
    return out


def stream_pieces(files):
    """The raw stream: [u32 path length][path][u64 size][data] per file."""
    for rel, full in files:
        name = rel.encode("utf-8")
        size = os.path.getsize(full)
        yield struct.pack("<I", len(name)) + name + struct.pack("<Q", size)
        with open(full, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                yield b


def raw_chunks(files):
    buf = bytearray()
    for piece in stream_pieces(files):
        buf += piece
        while len(buf) >= CHUNK:
            yield bytes(buf[:CHUNK])
            del buf[:CHUNK]
    if buf:
        yield bytes(buf)


class Cabinet:
    """Windows Compression API (cabinet.dll) through ctypes."""

    def __init__(self):
        if os.name != "nt":
            raise SystemExit("ERROR: the payload is compressed with the Windows Compression API")
        c = ctypes.WinDLL("cabinet.dll", use_last_error=True)
        vp = ctypes.c_void_p
        c.CreateCompressor.argtypes = [W.DWORD, vp, ctypes.POINTER(vp)]
        c.SetCompressorInformation.argtypes = [vp, W.DWORD, vp, ctypes.c_size_t]
        c.Compress.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                               ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        c.CloseCompressor.argtypes = [vp]
        c.CreateDecompressor.argtypes = [W.DWORD, vp, ctypes.POINTER(vp)]
        c.Decompress.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                 ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        c.CloseDecompressor.argtypes = [vp]
        self.c = c

    def compress(self, data):
        h = ctypes.c_void_p()
        if not self.c.CreateCompressor(LZMS, None, ctypes.byref(h)):
            raise OSError(ctypes.get_last_error(), "CreateCompressor failed")
        try:
            blk = W.DWORD(CHUNK)
            if not self.c.SetCompressorInformation(h, BLOCK_SIZE_CLASS, ctypes.byref(blk), 4):
                raise OSError(ctypes.get_last_error(), "SetCompressorInformation failed")
            out = ctypes.create_string_buffer(len(data) + (4 << 20))
            used = ctypes.c_size_t()
            if not self.c.Compress(h, data, len(data), out, len(out), ctypes.byref(used)):
                raise OSError(ctypes.get_last_error(), "Compress failed")
            return out.raw[:used.value]
        finally:
            self.c.CloseCompressor(h)

    def decompress(self, data, raw_size):
        h = ctypes.c_void_p()
        if not self.c.CreateDecompressor(LZMS, None, ctypes.byref(h)):
            raise OSError(ctypes.get_last_error(), "CreateDecompressor failed")
        try:
            out = ctypes.create_string_buffer(raw_size)
            used = ctypes.c_size_t()
            if not self.c.Decompress(h, data, len(data), out, raw_size, ctypes.byref(used)):
                raise OSError(ctypes.get_last_error(), "Decompress failed")
            if used.value != raw_size:
                raise OSError(0, "Decompress returned %d bytes, expected %d" % (used.value, raw_size))
            return out.raw
        finally:
            self.c.CloseDecompressor(h)


def build_payload(files, launcher, out_exe, stamp):
    """Writes launcher + payload to out_exe. Returns (compressed bytes, raw bytes)."""
    with open(launcher, "rb") as f:
        base = f.read()
    if len(base) >= 24 and base[-24:-16] == MAGIC:
        raise SystemExit("ERROR: %s already carries a payload" % launcher)
    cab = Cabinet()
    unpacked = sum(os.path.getsize(full) for _, full in files)
    stream_bytes = unpacked + sum(4 + len(r.encode("utf-8")) + 8 for r, _ in files)
    workers = max(1, min(4, os.cpu_count() or 1))
    table = []                    # (offset, comp size, raw size)
    sha = hashlib.sha256()
    comp_total = 0
    with open(out_exe, "wb") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        out.write(base)
        pending = []

        def drain(limit):
            nonlocal comp_total
            while len(pending) > limit:
                raw_len, fut = pending.pop(0)
                comp = fut.result()
                table.append((out.tell(), len(comp), raw_len))
                out.write(comp)
                comp_total += len(comp)
                print("  chunk %d: %.1f -> %.1f MiB" % (len(table), raw_len / 2**20,
                                                      len(comp) / 2**20), flush=True)
        for raw in raw_chunks(files):
            sha.update(raw)
            pending.append((len(raw), pool.submit(cab.compress, raw)))
            drain(workers * 2 - 1)
        drain(0)
        stamp_b = stamp.encode("ascii")
        header = struct.pack("<IIIIQQ", 1, len(table), len(files), len(stamp_b),
                             unpacked, stream_bytes) + stamp_b
        for off, comp, raw in table:
            header += struct.pack("<QII", off, comp, raw)
        hoff = out.tell()
        out.write(header)
        out.write(MAGIC + struct.pack("<QQ", hoff, len(header)))
    return comp_total, stream_bytes, sha.hexdigest(), table


def verify_payload(exe, stream_bytes, digest, table, stamp):
    """Reads the finished exe back like the launcher does and checks every chunk."""
    cab = Cabinet()
    with open(exe, "rb") as f:
        data = f.read()
    assert data[-24:-16] == MAGIC
    hoff, hsize = struct.unpack("<QQ", data[-16:])
    assert hoff + hsize + 24 == len(data), "bad trailer"
    ver, nch, nfiles, slen, unpacked, stream = struct.unpack_from("<IIIIQQ", data, hoff)
    assert ver == 1 and nch == len(table) and stream == stream_bytes
    assert data[hoff + 32:hoff + 32 + slen].decode("ascii") == stamp
    sha = hashlib.sha256()
    total = 0
    for i in range(nch):
        off, comp, raw = struct.unpack_from("<QII", data, hoff + 32 + slen + 16 * i)
        raw_data = cab.decompress(data[off:off + comp], raw)
        sha.update(raw_data)
        total += len(raw_data)
    if total != stream_bytes or sha.hexdigest() != digest:
        raise SystemExit("ERROR: payload verification failed (decompressed data differs)")


def folder_size(path):
    total = 0
    for dp, _d, fns in os.walk(path):
        for f in fns:
            total += os.path.getsize(os.path.join(dp, f))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--toolchain", required=True, help="folder with python/ and zig/")
    ap.add_argument("--out", required=True, help="output folder; creates <out>/%s.exe" % NAME)
    ap.add_argument("--stage", help="staging folder for the payload files (default <out>/_stage)")
    ap.add_argument("--keep-stage", action="store_true", help="do not delete the staging folder")
    ap.add_argument("--launcher", help="built %s.exe (default: build it now)" % NAME)
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    stage = os.path.abspath(a.stage) if a.stage else os.path.join(out, "_stage")
    tc = os.path.abspath(a.toolchain)
    if os.path.exists(stage):
        shutil.rmtree(stage)
    os.makedirs(out, exist_ok=True)
    os.makedirs(stage)
    exe_out = os.path.join(out, NAME + ".exe")

    launcher = a.launcher
    if not launcher:
        launcher = build_launcher.build(os.path.join(ROOT, "out", "launcher", NAME + ".exe"))

    zig_src = stage_toolchain(tc, stage)
    stage_src(stage)
    verify_clean(stage)
    files = list_files(stage)
    stamp = compute_stamp(stage)
    print("staged %d files, %.1f MiB, stamp %s" % (len(files), folder_size(stage) / 2**20, stamp))

    print("compressing with LZMS (Windows Compression API) ...", flush=True)
    comp, stream_bytes, digest, table = build_payload(files, launcher, exe_out, stamp)
    verify_payload(exe_out, stream_bytes, digest, table, stamp)

    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(out, "LICENSE"))
    stage_notices(out, zig_src)
    write_text(os.path.join(out, "README.txt"), README)
    if not a.keep_stage:
        shutil.rmtree(stage, ignore_errors=True)

    print("release exe: %s" % exe_out)
    print("size: %.1f MiB (launcher %.0f KiB + payload %.1f MiB compressed from %.1f MiB, %d files)"
          % (os.path.getsize(exe_out) / 2**20, os.path.getsize(launcher) / 1024, comp / 2**20,
             stream_bytes / 2**20, len(files)))


if __name__ == "__main__":
    main()
