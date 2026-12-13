"""Builds and runs tests/framebuffer_selftest.c (image output).

  python tests/framebuffer_test.py

Checks with synthetic framebuffers (no game code, no reference images):
column layout addr + x*stride + (rows-1-y)*bpp, stride/fallback, all five
GSP pixel formats (RGBA8/RGB8/RGB565/RGB5A1/RGBA4), the composition of both
screens (400x240 top, 320x240 bottom centered) and the GSP FrameBufferInfo
(active_fb/address_left1/2/shown_fb) including the VBlank latch.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'tools', 'out', 'framebuffer_selftest.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, 'cc', '-std=c11', '-O1',
           '-I', os.path.join(ROOT, 'runtime', 'platform'),
           os.path.join(ROOT, 'tests', 'framebuffer_selftest.c'),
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
