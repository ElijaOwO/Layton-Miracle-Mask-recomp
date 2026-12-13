"""Builds and runs tests/lighting_selftest.c (fragment lighting against Azahar).

  python tests/lighting_test.py [configurations]

Part A compares p_compute_fragments (runtime/gpu/gpu.c) with a faithful C
transcription of Azahar sw_lighting.cpp ComputeFragmentsColors for many
random register states (tolerance 1 LSB). Part B checks the perspective-
correct interpolation of view and quaternion (Azahar sw_rasterizer.cpp
MakeScreenCoords / get_interpolated_attribute) via real draws with different w.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'tools', 'out', 'lighting_selftest.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    # gpu.c is included into the test translation unit (static
    # functions p_compute_fragments/p_light_lut_write directly callable).
    cmd = [zig, 'cc', '-std=c11', '-O1',
           '-I', os.path.join(ROOT, 'runtime', 'cpu'),
           '-I', os.path.join(ROOT, 'runtime', 'gpu'),
           os.path.join(ROOT, 'tests', 'lighting_selftest.c'),
           os.path.join(ROOT, 'runtime', 'gpu', 'hw_d3d11.c'),
           os.path.join(ROOT, 'runtime', 'cpu', 'arm_cpu.c'),
           '-o', EXE,
           '-ld3d11', '-ldxgi', '-ld3dcompiler_47']
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print('BUILD ERROR:\n' + p.stderr[-3000:])
        return 1
    env = dict(os.environ)
    env['HLE_PICA_RENDER'] = '1'
    r = subprocess.run([EXE] + sys.argv[1:], capture_output=True, text=True, env=env)
    print(r.stdout, end='')
    if r.stderr:
        print(r.stderr, end='')
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
