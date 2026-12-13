"""Builds and runs tests/hid_ring_test.c (HID ring buffer behavior).

  python tests/hid_ring_test.py

Checks the pure ring logic from runtime/platform/hid_ring.h without guest:
index wrap-around of all four rings (8/8/8/32), key bits, circle pad
direction bits (right/left/up/down/diagonal/threshold 40), the
delta_additions/delta_removals against the previous entry, event signaling
as a return mask, touch coordinates without pressure (0,0) and with pressure
(incl. clamp), and the accelerometer rest position (0,-512,0) and its raw
entry as in Azahar.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'tools', 'out', 'hid_ring_test.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, 'cc', '-std=c11', '-O1', '-Wall', '-Wextra',
           '-I', os.path.join(ROOT, 'runtime', 'platform'),
           os.path.join(ROOT, 'tests', 'hid_ring_test.c'),
           '-o', EXE]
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
