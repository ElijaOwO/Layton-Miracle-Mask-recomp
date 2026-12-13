"""Builds and runs tests/pica_selftest.c (PICA register map + command list).

  python tools\\test_pica_c.py

Checks the 0x200 base, 0x201 formats, 0x203 loader stride, 0x228/0x22F draw,
0x80 texture enable and texture sampling without guest code. In addition the
Azahar semantics of the command stream: header mask, consecutive writes
(group=0/1), 8-byte alignment, 0x010 finalize (P3D/autostop),
command buffer jump 0x238/0x23A/0x23C and the mapping of physical
PICA addresses to the guest linear memory.

Vertex pipeline (Azahar shader_interpreter.cpp / vertex_loader.cpp):
float24 uniform upload 0x2C0/0x2C1, program 0x2CB/0x2CC, swizzle
0x2D5/0x2D6, bool/int uniforms 0x2B0/0x2B1, input mapping 0x2B9/0x2BB,
output mapping 0x04F/0x050, output_mask 0x2BD, arithmetic/swizzle,
LOOP+aL, IFU, default attribute 0x232, attribute_mask, index buffer 0x227
(0x22F/u16) and immediate mode 0x232=0xF.

Rasterizer/fragment (Azahar renderer_software): clipping, viewport 0x41/0x43/
0x68, perspective-correct interpolation, 12.4 coverage, TEV 0x0C0..0x0FD.

Textures (Azahar texture_decode.cpp, sw_texturing.cpp): all 14 formats
RGBA8/RGB8/RGB5A1/RGB565/RGBA4/IA8/RG8/I8/A8/IA4/I4/A4/ETC1/ETC1A4 with
8x8 Morton tiles and Azahar channel order, tile Morton test,
ETC1 subtile x/4+2*(y/4) and ETC1A4 alpha shift, wrap modes 0..5
(border color), nearest sampling as in Azahar (no filtering).

Framebuffer (Azahar sw_framebuffer.cpp, sw_rasterizer.cpp): color target
formats 0x117/0x11D/0x11E incl. byte order, all 16 LogicOps,
alpha test, blending (Add/SrcAlpha/1-SrcAlpha), depth test/write (D24S8),
stencil test and write bounds of the color target.

Fog (Azahar sw_rasterizer.cpp WriteFog): LUT upload 0xE6/0xE8..0xEF
(offset + increment), fog_mode 0xE0 bits 0..2, fog_flip bit 16, fog_color
0xE1, index/fraction and blending before the depth test. Texture state:
TEXCOORD2 is semantic 22/23 (not 16/17), and only unit 0 honours
the texture type (bits 28..30, 3dbrew/Azahar sw_rasterizer.cpp TextureColor).

Texture types (Azahar sw_rasterizer.cpp TextureColor, sw_clipper.cpp
ConvertCubeCoord, output_vertex.cpp): Projection2D divides u/v by
TEXCOORD0_W (semantic 16), Cube/ShadowCube select face + coordinates
via the dominant axis (u'=x/z*0.5+0.5), Shadow2D divides perspectively
and compares z_ref = (a<<16)|(b<<8)|g against z_int incl. bias 0x8B.

Fragment lighting (Azahar sw_lighting.cpp/regs_lighting.h) 0x140..0x1D9:
light sources (f16 position, f20 distance attenuation, fix1.1.11 spot,
10-bit colors), LUT upload 0x1C5/0x1C8..0x1CF (type/index + increment),
distance LUT, Fresnel alpha, two_sided_diffuse, clamp and bump mapping
(NormalMap with/without renormalization) as well as feeding in as TEV source 1/2.
Review checks: abs branch only for two_sided fabs (otherwise max(0,...)) for
negative NH/LN, FlipQuaternionIfOpposite before clipping, bump_mode 3
(normal/tangent 0), multiple lights, spot attenuation, D0/D1 specular,
reflect RGB, clamp highlights and global ambient.

Procedural texture unit 3 (Azahar sw_proctex.cpp, pica_core.cpp):
LUT upload 0x0AF/0xB0..0xB7 (index increment, 128/256 modulo),
noise (Rand1D/Rand2D, frequency/phase/amplitude, noise LUT), shift
(odd/even), clamp (ToZero/ToEdge/SymRepeat/MirrorRepeat/Pulse), all
ten combiners, color map/alpha map, separate_alpha, nearest/linear
filter incl. mipmap aliases, lut_offset/width and the coordinate selection
0x80 texture3_coordinates (TEXCOORD0/1). Expected values computed independently
from the Azahar formulas (red ramp, floor/round).

Geometry shader (Azahar pica/geometry_pipeline.cpp, shader_unit.cpp
GeometryEmitter, pica_core.cpp HandleSpecialReg, regs_pipeline.h): own
shader unit 3 with registers 0x280..0x2AF (program 0x29B/0x29C, swizzle
0x2A5/0x2A6, input configuration 0x289, entry point 0x28A, input map 0x28B/
0x28C, output_mask 0x28D), pipeline configuration 0x229 (use_gs,
variable_primitive), 0x244 (gs_unit_exclusive_configuration, program/
swizzle/uniform mirroring), 0x24A/0x251 (VS output attributes), 0x252
(point/VariablePrimitive/FixedPrimitive incl. vertex count/stride/start index),
0x254, shader topology 0x25E and EMIT 0x2A / SETEMIT 0x2B (vertex_id,
prim_emit, winding, duplicate output bank, output_mask copy on reconfigure).
Immediate mode (0x232 = 0xF, attributes 0x233..0x235) also goes through the
pipeline (PicaCore::DrawImmediate). Expectations: buffer layout in
point mode, vertex data in uniforms (variable/fixed), index = vertex count,
mirroring only without exclusive configuration, winding inversion (also in
immediate mode) and bank switching.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'tools', 'out', 'pica_selftest.exe')


def main():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), 'zig.exe')
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, 'cc', '-std=c11', '-O1',
           '-I', os.path.join(ROOT, 'runtime', 'cpu'), '-I', os.path.join(ROOT, 'runtime', 'gpu'),
           os.path.join(ROOT, 'tests', 'pica_selftest.c'),
           os.path.join(ROOT, 'runtime', 'gpu', 'gpu.c'),
           os.path.join(ROOT, 'runtime', 'gpu', 'hw_d3d11.c'),
           os.path.join(ROOT, 'runtime', 'cpu', 'arm_cpu.c'), '-o', EXE,
           '-ld3d11', '-ldxgi', '-ld3dcompiler_47']
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print('BUILD ERROR:\n' + p.stderr[-3000:])
        return 1
    env = dict(os.environ)
    env['HLE_PICA_RENDER'] = '1'
    if '--bench' in sys.argv:
        env['PICA_BENCH'] = '1'
    r = subprocess.run([EXE], capture_output=True, text=True, env=env)
    print(r.stdout, end='')
    if r.stderr:
        print(r.stderr, end='')
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
