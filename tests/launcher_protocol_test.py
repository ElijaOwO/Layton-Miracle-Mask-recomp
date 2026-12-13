"""Builds and runs tests/launcher_protocol_selftest.c (builder protocol parser).

  python tests/launcher_protocol_test.py

Checks launcher/protocol.h: @step/@progress/@error/@done events, clamping,
malformed lines and indented child output stay plain log.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'tools', 'out')
EXE = os.path.join(OUT, 'launcher_protocol_selftest.exe')


def main():
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import buildenv
    os.makedirs(OUT, exist_ok=True)
    cmd = [buildenv.zig(), 'cc', '-std=c11', '-O1', '-Wall', '-Wextra',
           '-I', os.path.join(ROOT, 'launcher'),
           os.path.join(ROOT, 'tests', 'launcher_protocol_selftest.c'), '-o', EXE]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print('BUILD ERROR:\n' + p.stderr[-3000:])
        return 1
    r = subprocess.run([EXE], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout, end='')
    if r.stderr:
        print(r.stderr, end='')
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
