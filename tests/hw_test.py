"""Builds and runs tests/hw_selftest.c (D3D11 against software rasterizer).

  python tests/hw_test.py          # D3D11 hardware driver, fallback WARP
  python tests/hw_test.py --warp   # forces the WARP driver

Renders the same synthetic PICA command lists once with the software path
(runtime/gpu/gpu.c) and once with the hardware path (runtime/gpu/hw_d3d11.c)
and compares the guest framebuffers pixel by pixel (tolerance max. 1 LSB per
channel; edge pixels per top-left rule are counted and limited per scene).
Scenes: constant and vertex-colored triangles, viewport, scissor, depth test
incl. depth write-back, RGBA8 and RGB565, textures/TEV, output merger,
stencil, fog and fragment lighting (L0..L5, tolerance 2 LSB there).
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'tools', 'out', 'hw_selftest.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, 'cc', '-std=c11', '-O1',
           '-I', os.path.join(ROOT, 'runtime', 'cpu'),
           '-I', os.path.join(ROOT, 'runtime', 'gpu'),
           os.path.join(ROOT, 'tests', 'hw_selftest.c'),
           os.path.join(ROOT, 'runtime', 'gpu', 'gpu.c'),
           os.path.join(ROOT, 'runtime', 'gpu', 'hw_d3d11.c'),
           os.path.join(ROOT, 'runtime', 'cpu', 'arm_cpu.c'),
           '-o', EXE,
           '-ld3d11', '-ldxgi', '-ld3dcompiler_47']
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print('BUILD ERROR:\n' + p.stderr[-3000:])
        return 1
    args = [EXE]
    if '--warp' in sys.argv:
        args.append('--warp')
    r = subprocess.run(args, capture_output=True, text=True)
    print(r.stdout, end='')
    if r.stderr:
        print(r.stderr, end='')
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
