"""Builds and runs tests/ini_edit_selftest.c (port.ini in-place update).

  python tests/ini_edit_test.py

Checks runtime/platform/ini_edit.h: comments, blank lines and unknown keys are
kept, an existing key is rewritten in place, a missing key is added at the end
of its section, a missing section at the end of the file, CRLF stays CRLF, and
the atomic file wrapper (temp file + replace) round-trips.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'tools', 'out')
EXE = os.path.join(OUT, 'ini_edit_selftest.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(OUT, exist_ok=True)
    cmd = [zig, 'cc', '-std=c11', '-O1', '-Wall', '-Wextra',
           '-I', os.path.join(ROOT, 'runtime', 'platform'),
           os.path.join(ROOT, 'tests', 'ini_edit_selftest.c'),
           '-o', EXE]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print('BUILD ERROR:\n' + p.stderr[-3000:])
        return 1
    r = subprocess.run([EXE, os.path.join(OUT, 'ini_edit_selftest.ini')], cwd=ROOT,
                       capture_output=True, text=True)
    print(r.stdout, end='')
    if r.stderr:
        print(r.stderr, end='')
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
