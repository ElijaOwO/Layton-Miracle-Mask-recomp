"""Builds the release launcher (launcher/launcher.c) into Layton Miracle Mask Recomp.exe.

  python tools/build_launcher.py [--out <exe>]     # default: out/launcher/Layton Miracle Mask Recomp.exe

Plain C + Win32, compiled with the same Zig as the runtime (tools/buildenv.py).
launcher.rc embeds the manifest (Common Controls 6, per-monitor DPI awareness)
and version info; this needs the resource compiler of a full Zig. The trimmed
release Zig does not have it, in which case the launcher is built without the
resource (classic look, still works). The release launcher is built in the
development tree; the user never builds it.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import buildenv  # noqa: E402

LAUNCHER = os.path.join(ROOT, "launcher")
LIBS = ["-luser32", "-lgdi32", "-lcomctl32", "-lcomdlg32", "-lshell32", "-lole32", "-luuid"]


def build(out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    base = [buildenv.zig(), "cc", "-std=c11", "-O2", "-s", "-Wall", "-Wextra",
            "-Wno-unused-function", "-municode", "-I", LAUNCHER,
            os.path.join(LAUNCHER, "launcher.c")]
    tail = ["-o", out] + LIBS + ["-Wl,--subsystem,windows"]
    p = subprocess.run(base + [os.path.join(LAUNCHER, "launcher.rc")] + tail,
                       capture_output=True, text=True, cwd=LAUNCHER)
    if p.returncode != 0:
        print("note: resource compile failed (trimmed Zig?), building without manifest")
        p = subprocess.run(base + tail, capture_output=True, text=True, cwd=LAUNCHER)
    if p.returncode != 0:
        sys.stdout.write(p.stdout[-3000:] + p.stderr[-3000:])
        raise SystemExit("ERROR: launcher build failed")
    if p.stderr.strip():
        sys.stdout.write(p.stderr[-3000:])
    print("built: %s (%d KiB)" % (out, os.path.getsize(out) // 1024))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "launcher", "Layton Miracle Mask Recomp.exe"))
    a = ap.parse_args()
    build(os.path.abspath(a.out))


if __name__ == "__main__":
    main()
