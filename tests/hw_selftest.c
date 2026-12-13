/* Hardware renderer self-test (M9 scaffold).
 *
 * Renders the same synthetic PICA command lists once with the software rasterizer
 * (runtime/gpu/gpu.c) and once with the D3D11 path
 * (runtime/gpu/hw_d3d11.c, WARP or hardware) and compares the
 * written guest framebuffers pixel by pixel.
 *
 * Tolerance: at most 1 LSB per color channel (rounding float->UNORM8 against the
 * byte rounding of the software path). Pixels with a larger deviation count
 * as edge/coverage pixels (top-left rule and subpixel precision of
 * D3D versus the 12.4 fixed-point rasterizer) and are counted; per scene
 * only a small budget is allowed.
 *
 * Invoked via tests/hw_test.py (builds and starts this file).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <windows.h>

#include "arm_cpu.h"
#include "gpu.h"
#include "hw_d3d11.h"

uint32_t arm_last_block = 0;
void arm_trace_svc(uint32_t imm) { (void)imm; }

#define LIST   0x00001000u
#define VTX    0x00020000u
#define FB     0x00030000u
#define DEPTH  0x00038000u
#define RTTDST 0x00040000u
#define TEX0   0x00050000u
#define TEX1   0x00051000u

static int fails = 0;
static void check(int cond, const char *whatprints) {
    printf("%s %s\n", cond ? "OK  " : "FAIL", whatprints);
    if (!cond) fails++;
}

static void wr32(ArmCpu *c, uint32_t a, uint32_t v) {
    memcpy(c->mem + (a & 0x1FFFFFFFu), &v, 4);
}

static uint32_t *emit_h(uint32_t *p, uint32_t val, uint32_t id, uint32_t mask) {
    p[0] = val;
    p[1] = (id & 0xFFFFu) | ((mask & 0xFu) << 16);
    return p + 2;
}
static uint32_t *emit(uint32_t *p, uint32_t id, uint32_t val) {
    return emit_h(p, val, id, 0xFu);
}

static uint32_t f24raw(float f) {
    uint32_t u, sign, exp, mant;
    memcpy(&u, &f, 4);
    sign = (u >> 31) & 1u;
    exp = (u >> 23) & 0xFFu;
    mant = u & 0x7FFFFFu;
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    if (exp == 0u || exp >= 255u) return 0u;
    exp = exp - 127u + 63u;
    if (exp >= 128u) return 0u;
    return (sign << 23) | ((exp & 0x7Fu) << 16) | (mant >> 7);
}

static uint32_t ins_common(uint32_t op, uint32_t desc, uint32_t src1,
                           uint32_t src2, uint32_t dest, uint32_t ari) {
    return (op << 26) | (desc & 0x7Fu) | ((src2 & 0x1Fu) << 7) |
           ((src1 & 0x7Fu) << 12) | ((ari & 3u) << 19) | ((dest & 0x1Fu) << 21);
}
static uint32_t swz_xyzw(void) {
    return 0xFu | (1u << 9) | (2u << 7) | (3u << 5) |
           (1u << 18) | (2u << 16) | (3u << 14);
}
static uint32_t *emit_program(uint32_t *p, const uint32_t *words, int n) {
    int i;
    p = emit(p, 0x2CB, 0);
    for (i = 0; i < n; i++) p = emit(p, 0x2CC, words[i]);
    return p;
}

/* Vertex shader: o0 = v0 (position), o1 = v1 (color). */
static uint32_t *emit_vs_real(uint32_t *q) {
    uint32_t w[3];
    q = emit(q, 0x2B9, 1u);
    q = emit(q, 0x2BB, 0x10u);             /* attr0->v0, attr1->v1 */
    q = emit(q, 0x4F, 2u);
    q = emit(q, 0x50, 0x03020100u);        /* o0 -> POSITION */
    q = emit(q, 0x51, 0x0B0A0908u);        /* o1 -> COLOR r,g,b,a */
    q = emit(q, 0x2BD, 3u);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);  /* mov o0,v0 */
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);  /* mov o1,v1 */
    w[2] = 0x22u << 26;                                 /* end */
    q = emit_program(q, w, 3);
    q = emit(q, 0x2D5, 0);
    return emit(q, 0x2D6, swz_xyzw());
}

static uint32_t *emit_viewport(uint32_t *q, int w, int h) {
    q = emit(q, 0x41, f24raw((float)w * 0.5f));
    q = emit(q, 0x43, f24raw((float)h * 0.5f));
    return emit(q, 0x68, 0u);
}

static uint32_t *emit_tev0(uint32_t *q, uint32_t src, uint32_t cst) {
    int s;
    q = emit(q, 0xC0, (src & 0xFu) | ((src & 0xFu) << 16));
    q = emit(q, 0xC1, 0u);
    q = emit(q, 0xC2, 0u);
    q = emit(q, 0xC3, cst);
    q = emit(q, 0xC4, 0u);
    for (s = 1; s < 6; s++) {
        uint32_t base = (s < 4) ? (0xC0u + (uint32_t)s * 8u)
                                : (0xF0u + (uint32_t)(s - 4) * 8u);
        q = emit(q, base + 0u, 0x000F000Fu);
        q = emit(q, base + 1u, 0u);
        q = emit(q, base + 2u, 0u);
        q = emit(q, base + 3u, 0u);
        q = emit(q, base + 4u, 0u);
    }
    return q;
}

typedef struct {
    float pos[3];
    float col[4];
} Vtx;

static void put_vertices(ArmCpu *c, const Vtx *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        memcpy(c->mem + ((VTX + (uint32_t)i * 28u) & 0x1FFFFFFFu), v[i].pos, 12);
        memcpy(c->mem + ((VTX + (uint32_t)i * 28u + 12u) & 0x1FFFFFFFu), v[i].col, 16);
    }
}

static void put_vertices_at(ArmCpu *c, uint32_t base, const Vtx *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        memcpy(c->mem + ((base + (uint32_t)i * 28u) & 0x1FFFFFFFu), v[i].pos, 12);
        memcpy(c->mem + ((base + (uint32_t)i * 28u + 12u) & 0x1FFFFFFFu), v[i].col, 16);
    }
}

typedef struct {
    float pos[3];
    float col[4];
    float uv[2];
} Vtx3;

static void put_vertices3(ArmCpu *c, const Vtx3 *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        uint32_t a = VTX + (uint32_t)i * 36u;
        memcpy(c->mem + (a & 0x1FFFFFFFu), v[i].pos, 12);
        memcpy(c->mem + ((a + 12u) & 0x1FFFFFFFu), v[i].col, 16);
        memcpy(c->mem + ((a + 28u) & 0x1FFFFFFFu), v[i].uv, 8);
    }
}

static void put_vertices3_at(ArmCpu *c, uint32_t base, const Vtx3 *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        uint32_t a = base + (uint32_t)i * 36u;
        memcpy(c->mem + (a & 0x1FFFFFFFu), v[i].pos, 12);
        memcpy(c->mem + ((a + 12u) & 0x1FFFFFFFu), v[i].col, 16);
        memcpy(c->mem + ((a + 28u) & 0x1FFFFFFFu), v[i].uv, 8);
    }
}

/* Vertex shader with position/color/UV; two_uv = additionally TEXCOORD1. */
static uint32_t *emit_vs_tex(uint32_t *q, int two_uv) {
    uint32_t w[5];
    /* Three inputs (v0..v2 <- attr0..2). Unused output components
       must carry semantic 0x1F; 0x00 would be POSITION_X and
       would overwrite the position (p_out_vertex). */
    q = emit(q, 0x2B9, 2u);
    q = emit(q, 0x2BB, 0x210u);
    q = emit(q, 0x4F, two_uv ? 4u : 3u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x51, 0x0B0A0908u);
    q = emit(q, 0x52, 0x1F1F0D0Cu);
    q = emit(q, 0x2BD, two_uv ? 0xFu : 0x7u);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);  /* mov o0,v0 */
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);  /* mov o1,v1 */
    w[2] = ins_common(0x13u, 0u, 0x02u, 0u, 2u, 0u);  /* mov o2,v2 */
    if (two_uv) {
        q = emit(q, 0x53, 0x1F1F0F0Eu);                    /* TEXCOORD1 */
        w[3] = ins_common(0x13u, 0u, 0x02u, 0u, 3u, 0u);
        w[4] = 0x22u << 26;
        q = emit_program(q, w, 5);
    } else {
        w[3] = 0x22u << 26;
        q = emit_program(q, w, 4);
    }
    q = emit(q, 0x2D5, 0);
    return emit(q, 0x2D6, swz_xyzw());
}

static uint32_t *emit_attrs(uint32_t *q, int nv) {
    q = emit(q, 0x200, VTX >> 3);
    q = emit(q, 0x201, 0xFB);              /* attr0 float3, attr1 float4 */
    q = emit(q, 0x202, 1u << 28);          /* 2 attributes */
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x210u);
    q = emit(q, 0x205, (3u << 28) | (28u << 16));
    q = emit(q, 0x206, 12u);
    q = emit(q, 0x207, 1u);
    q = emit(q, 0x208, (1u << 28) | (28u << 16));
    return emit(q, 0x228, (uint32_t)nv);
}

/* Three attributes: float3 position, float4 color, float2 UV (stride 36). */
static uint32_t *emit_attrs3_at(uint32_t *q, uint32_t base, int nv) {
    q = emit(q, 0x200, base >> 3);
    q = emit(q, 0x201, 0xB | (0xFu << 4) | (0x7u << 8));
    q = emit(q, 0x202, 2u << 28);          /* 3 attributes */
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x210u);            /* attr0, attr1, attr2 */
    q = emit(q, 0x205, (3u << 28) | (36u << 16));
    return emit(q, 0x228, (uint32_t)nv);
}

static uint32_t *emit_attrs3(uint32_t *q, int nv) {
    return emit_attrs3_at(q, VTX, nv);
}

/* Configure texture units 0..2 (8x8 tiles, format as 0x8E). */
static uint32_t *emit_tex(uint32_t *q, int unit, uint32_t addr, int w, int h,
                          uint32_t fmt, uint32_t wrap_s, uint32_t wrap_t,
                          uint32_t border, uint32_t mag_linear) {
    uint32_t base = (unit == 0) ? 0x81u : ((unit == 1) ? 0x91u : 0x99u);
    uint32_t fmtreg = (unit == 0) ? 0x8Eu : ((unit == 1) ? 0x96u : 0x9Eu);
    q = emit(q, base + 0u, border);
    q = emit(q, base + 1u, ((uint32_t)w << 16) | (uint32_t)h);
    q = emit(q, base + 2u, (wrap_t << 8) | (wrap_s << 12) | (mag_linear << 1));
    q = emit(q, base + 3u, 0u);
    q = emit(q, base + 4u, addr >> 3);
    return emit(q, fmtreg, fmt);
}

/* Set TEV stage; base 0xC0/0xC8/0xD0/0xD8/0xF0/0xF8. */
static uint32_t *emit_tev_stage(uint32_t *q, int s, uint32_t src, uint32_t mod,
                                uint32_t op, uint32_t cst, uint32_t scl) {
    uint32_t base = (s < 4) ? (0xC0u + (uint32_t)s * 8u)
                            : (0xF0u + (uint32_t)(s - 4) * 8u);
    q = emit(q, base + 0u, src);
    q = emit(q, base + 1u, mod);
    q = emit(q, base + 2u, op);
    q = emit(q, base + 3u, cst);
    return emit(q, base + 4u, scl);
}

/* Set all six stages to pass through Previous. */
static uint32_t *emit_tev_passthrough(uint32_t *q, int from) {
    int s;
    for (s = from; s < 6; s++) {
        q = emit_tev_stage(q, s, 0x000F000Fu, 0u, 0u, 0u, 0u);
    }
    return q;
}

/* Fill an RGBA8 8x8 texture (one tile) in the PICA Morton layout.
 * r/g/b/a are computed from (x,y,seed); memory order a,b,g,r. */
static void fill_tex_rgba8(ArmCpu *c, uint32_t base, int seed) {
    static const int mx[8] = {0, 1, 4, 5, 16, 17, 20, 21};
    static const int my[8] = {0, 2, 8, 10, 32, 34, 40, 42};
    int x, y;
    for (y = 0; y < 8; y++) {
        for (x = 0; x < 8; x++) {
            unsigned char *p = c->mem + ((base + (uint32_t)(mx[x] + my[y]) * 4u)
                                         & 0x1FFFFFFFu);
            int rr = (x * 32 + seed * 8) & 0xFF;
            int gg = (y * 32 + seed * 16) & 0xFF;
            int bb = (x * 16 + y * 16 + seed * 32) & 0xFF;
            int aa = (seed == 3) ? ((x < 4) ? 40 : 240) : 255;
            p[0] = (unsigned char)aa;
            p[1] = (unsigned char)bb;
            p[2] = (unsigned char)gg;
            p[3] = (unsigned char)rr;
        }
    }
}

static uint32_t *emit_target(uint32_t *q, uint32_t addr, int w, int h,
                             uint32_t fmt, uint32_t depth_fmt, int depth,
                             uint32_t depth_func) {
    uint32_t dm = 0x00000F00u;             /* full channel mask */
    q = emit(q, 0x117, (fmt & 7u) << 16);
    q = emit(q, 0x11D, addr >> 3);
    q = emit(q, 0x11E, (uint32_t)w | ((uint32_t)(h - 1) << 12));
    q = emit(q, 0x6D, 1u);                 /* no W-buffer */
    q = emit(q, 0x4D, f24raw(-1.0f));      /* depth = -z/w */
    q = emit(q, 0x4E, 0u);
    if (depth) {
        dm |= 1u | (depth_func << 4) | (1u << 12);
        q = emit(q, 0x115, 1u);            /* allow_depth_stencil_write */
        q = emit(q, 0x11C, DEPTH >> 3);
        q = emit(q, 0x116, depth_fmt & 3u);
    }
    q = emit(q, 0x107, dm);
    q = emit(q, 0x102, 3u);                /* LogicOp Copy */
    q = emit(q, 0x113, 1u);
    q = emit(q, 0x100, 0u);                /* no blending */
    return emit(q, 0x1C6, 1u);             /* fragment lighting off */
}

static uint32_t scene_a(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.8f, -0.8f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.8f, -0.8f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.8f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tev0(q, 0xEu, 0xFF0000FFu);   /* constant red */
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_b(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.85f, -0.85f, 0.0f}, {1, 0, 0, 1}},
        {{ 0.85f, -0.85f, 0.0f}, {0, 1, 0, 1}},
        {{ 0.0f,   0.85f, 0.0f}, {0, 0, 1, 1}},
    };
    uint32_t *q;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tev0(q, 0u, 0u);              /* PrimaryColor */
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_c(ArmCpu *c) {
    static const Vtx v[6] = {
        /* far: blue, z = -0.8 */
        {{-0.8f, -0.8f, -0.8f}, {0, 0, 1, 1}},
        {{ 0.8f, -0.8f, -0.8f}, {0, 0, 1, 1}},
        {{ 0.0f,  0.8f, -0.8f}, {0, 0, 1, 1}},
        /* near: red, z = -0.2 */
        {{-0.8f, -0.8f, -0.2f}, {1, 0, 0, 1}},
        {{ 0.8f, -0.8f, -0.2f}, {1, 0, 0, 1}},
        {{ 0.0f,  0.8f, -0.2f}, {1, 0, 0, 1}},
    };
    uint32_t *q;
    put_vertices(c, v, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 6);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tev0(q, 0u, 0u);
    /* PICA comparison 4 = LessThan, writes on. */
    q = emit_target(q, FB, 16, 16, 0u, 0u, 1, 4u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_d(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tev0(q, 0xEu, 0xFF20E020u);   /* constant green (b=0x20,g=0xE0,r=0x20) */
    q = emit_target(q, FB, 16, 16, 3u, 0u, 0, 0u);  /* RGB565 */
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_e(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-1.0f, -1.0f, 0.0f}, {1, 0, 1, 1}},
        {{ 1.0f, -1.0f, 0.0f}, {1, 0, 1, 1}},
        {{ 0.0f,  1.0f, 0.0f}, {1, 0, 1, 1}},
    };
    uint32_t *q;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tev0(q, 0xEu, 0xFFFF00FFu);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x65, 3u);                 /* Include */
    q = emit(q, 0x66, (0u << 16) | 8u);    /* x1=8, y1=0 */
    q = emit(q, 0x67, (15u << 16) | 15u);  /* x2=16, y2=16 */
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene F: RGBA8 texture, Repeat, Nearest; TEV stage 0 Replace(Tex0),
 * stage 1 Modulate(Previous, PrimaryColor). scene_tex_cmd emits only the
 * command list, so that a test is able to change the guest texture between
 * two lists. */
static uint32_t scene_tex_cmd(ArmCpu *c) {
    static const Vtx3 v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {0.0f, 0.0f}},
        {{ 0.9f, -0.9f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 0.0f}},
        {{ 0.0f,  0.9f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {0.5f, 1.0f}},
    };
    uint32_t *q;
    put_vertices3(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 3);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 1u);                 /* only unit 0 */
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_stage(q, 1, 0x0F0F0F0Fu, 0u, 0x00010001u, 0u, 0u);
    q = emit_tev_passthrough(q, 2);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Like scene_tex_cmd, but an 8x32 texture (four tile rows) on a
   full-screen rectangle, target 8x32: one texel per pixel, sampling at
   the texel center (partial-upload test). */
static uint32_t scene_tex_tall(ArmCpu *c) {
    static const Vtx3 v[6] = {
        {{-1.0f, -1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 1.0f}},
        {{-1.0f, -1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 1.0f}},
        {{-1.0f,  1.0f, 0.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {0.0f, 1.0f}},
    };
    uint32_t *q;
    put_vertices3(c, v, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 6);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 8, 32);
    q = emit(q, 0x80, 1u);                 /* only unit 0 */
    q = emit_tex(q, 0, TEX0, 8, 32, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_stage(q, 1, 0x0F0F0F0Fu, 0u, 0x00010001u, 0u, 0u);
    q = emit_tev_passthrough(q, 2);
    q = emit_target(q, FB, 8, 32, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_f(ArmCpu *c) {
    fill_tex_rgba8(c, TEX0, 1);
    return scene_tex_cmd(c);
}

/* Scene G: two textures with Dot3_RGBA (stage 0), alpha = red. */
static uint32_t scene_g(ArmCpu *c) {
    static const Vtx3 v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.5f, 1.0f}},
    };
    uint32_t *q;
    fill_tex_rgba8(c, TEX0, 1);
    fill_tex_rgba8(c, TEX1, 2);
    put_vertices3(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 3);
    q = emit_vs_tex(q, 1);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 3u);                 /* units 0 and 1 */
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tex(q, 1, TEX1, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x0F0FF43u, 0u, 0x00000007u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene H: ClampToBorder + alpha test (Greater 128). */
static uint32_t scene_h(ArmCpu *c) {
    static const Vtx3 v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {-0.25f, -0.25f}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.25f, -0.25f}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.5f, 1.25f}},
    };
    uint32_t *q;
    fill_tex_rgba8(c, TEX0, 3);
    put_vertices3(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 3);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 1u, 1u, 0x8020E010u, 0u);
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x104, 1u | (6u << 4) | (128u << 8));  /* Greater 128 */
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene I: I8 texture (8 bit), its own decoding path in the upload. */
static uint32_t scene_i(ArmCpu *c) {
    static const Vtx3 v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 1.0f}},
    };
    static const int mx[8] = {0, 1, 4, 5, 16, 17, 20, 21};
    static const int my[8] = {0, 2, 8, 10, 32, 34, 40, 42};
    uint32_t *q;
    int x, y;
    for (y = 0; y < 8; y++)
        for (x = 0; x < 8; x++)
            c->mem[(TEX0 + (uint32_t)(mx[x] + my[y])) & 0x1FFFFFFFu] =
                (unsigned char)((x * 20 + y * 7) & 0xFF);
    put_vertices3(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 3);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, TEX0, 8, 8, 7u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* --- Scenes J..O: output merger, stencil, fog ------------------------- */

static uint32_t morton_off(int x, int y, uint32_t bpp) {
    static const uint32_t xlut[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static const uint32_t ylut[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
    uint32_t i = xlut[x & 7] + ylut[y & 7];
    return (i + (uint32_t)(x & ~7) * 8u) * bpp;
}

/* Prefill the guest color target (RGBA8, PICA tiling) with a pattern. */
static void fill_fb_rgba8(ArmCpu *c, uint32_t base, int w, int h) {
    int x, y;
    for (y = 0; y < h; y++) {
        int yp = h - 1 - y;
        for (x = 0; x < w; x++) {
            uint32_t off = morton_off(x, yp, 4u) + (uint32_t)(yp & ~7) * (uint32_t)w * 4u;
            unsigned char *p = c->mem + ((base + off) & 0x1FFFFFFFu);
            p[0] = (unsigned char)(40 + x * 10);       /* a */
            p[1] = (unsigned char)(200 - y * 8);       /* b */
            p[2] = (unsigned char)(x * 12 + y * 4);    /* g */
            p[3] = (unsigned char)(255 - x * 9);       /* r */
        }
    }
}

static uint32_t *emit_blend(uint32_t *q, uint32_t enable, uint32_t eq_rgb,
                            uint32_t eq_a, uint32_t src_rgb, uint32_t dst_rgb,
                            uint32_t src_a, uint32_t dst_a, uint32_t cst) {
    q = emit(q, 0x100, enable ? (1u << 8) : 0u);
    q = emit(q, 0x101, (eq_rgb & 7u) | ((eq_a & 7u) << 8) |
                        ((src_rgb & 0xFu) << 16) | ((dst_rgb & 0xFu) << 20) |
                        ((src_a & 0xFu) << 24) | ((dst_a & 0xFu) << 28));
    return emit(q, 0x103, cst);
}

/* One triangle, constant TEV color. z per vertex for fog/depth. */
static uint32_t *emit_tri_color(uint32_t *q, uint32_t cst, float z) {
    Vtx v[3];
    v[0].pos[0] = -0.9f; v[0].pos[1] = -0.9f; v[0].pos[2] = z;
    v[1].pos[0] = 0.9f;  v[1].pos[1] = -0.9f; v[1].pos[2] = z;
    v[2].pos[0] = 0.0f;  v[2].pos[1] = 0.9f;  v[2].pos[2] = z;
    q = emit_tev0(q, 0xEu, cst);
    return q;
}

/* Scene J: alpha blending SrcAlpha/OneMinusSrcAlpha (native). */
static uint32_t scene_j(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    fill_fb_rgba8(c, FB, 16, 16);
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0x60C08040u, 0.0f);   /* a=0x60 b=0xC0 g=0x80 r=0x40 */
    q = emit_blend(q, 1u, 0u, 0u, 6u, 7u, 6u, 7u, 0u);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene K: LogicOp Xor in the pixel shader. */
static uint32_t scene_k(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    fill_fb_rgba8(c, FB, 16, 16);
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0x80706050u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x102, 11u);                    /* Xor */
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene L: color write mask only red+alpha. */
static uint32_t scene_l(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    fill_fb_rgba8(c, FB, 16, 16);
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF20E010u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x107, (1u << 8) | (1u << 11));  /* only R + A */
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene M: stencil Equal 0x0F in D24S8, only left half matches. */
static uint32_t scene_m(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    int x, y;
    for (y = 0; y < 16; y++) {
        int yp = 15 - y;
        for (x = 0; x < 16; x++) {
            uint32_t off = morton_off(x, yp, 4u) + (uint32_t)(yp & ~7) * 16u * 4u;
            c->mem[((DEPTH + off + 3u) & 0x1FFFFFFFu)] =
                (unsigned char)(x < 8 ? 0x0F : 0x00);
        }
    }
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF20E010u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 3u, 0, 0u);
    q = emit(q, 0x116, 3u);                     /* D24S8 */
    q = emit(q, 0x11C, DEPTH >> 3);
    q = emit(q, 0x115, 3u);                     /* writes allowed */
    q = emit(q, 0x105, 1u | (2u << 4) | (0xFFu << 8) | (0x0Fu << 16) | (0xFFu << 24));
    q = emit(q, 0x106, 2u << 8);                /* Pass -> Replace */
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene N: fog (mode 5) with 128 LUT entries (value 0..0x7FF ramp). */
static uint32_t scene_n(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, -1.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, -0.5f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    int i;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF20E010u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0xE0, 5u);                      /* Fog, no flip */
    q = emit(q, 0xE1, 0x00204080u);             /* b,g,r */
    for (i = 0; i < 128; i++)
        q = emit(q, 0xE8, ((((uint32_t)i * 8u) & 0x7FFu) << 13) | 8u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene O: min blending (shader path) and constant color + constant alpha. */
static uint32_t scene_o(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    fill_fb_rgba8(c, FB, 16, 16);
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0x60C08040u, 0.0f);
    q = emit_blend(q, 1u, 3u, 3u, 10u, 12u, 10u, 12u, 0x20304050u);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene S: batching with shader blending under deep overlap. 42
   full-screen triangles (each covers all pixels and must read the result of
   all previous ones), with small triangles in between in the four
   quadrants (without shared pixels among them). Blend as the figures in the dialog: RGB Add SrcA/1-SrcA,
   Alpha Max SrcA/DstA; the result per pixel depends on the number and
   order of the triangles. One color per triangle (no interpolation),
   edges only at the small triangles. */
#define SCENE_S_TRIS 56
static uint32_t scene_s(ArmCpu *c) {
    static Vtx v[SCENE_S_TRIS * 3];
    static const float quad[4][2] = {{-0.8f, -0.8f}, {0.2f, -0.8f},
                                     {-0.8f, 0.2f}, {0.2f, 0.2f}};
    uint32_t *q;
    int t, k, n = 0, sm = 0;
    for (t = 0; t < SCENE_S_TRIS; t++) {
        float r = (float)((t * 37) % 256) / 255.0f;
        float g = (float)((t * 91 + 40) % 256) / 255.0f;
        float b = (float)((t * 53 + 100) % 256) / 255.0f;
        float a = (float)((t * 29 + 60) % 200 + 30) / 255.0f;
        float px[3], py[3];
        if (t % 4 == 3) {                    /* small triangle in the quadrant */
            const float *o = quad[sm++ & 3];
            px[0] = o[0]; py[0] = o[1];
            px[1] = o[0] + 0.55f; py[1] = o[1] + 0.05f;
            px[2] = o[0] + 0.2f; py[2] = o[1] + 0.5f;
        } else {                             /* full-screen */
            px[0] = -3.0f; py[0] = -3.0f;
            px[1] = 3.0f;  py[1] = -3.0f;
            px[2] = 0.0f;  py[2] = 3.0f;
        }
        for (k = 0; k < 3; k++, n++) {
            v[n].pos[0] = px[k]; v[n].pos[1] = py[k]; v[n].pos[2] = 0.0f;
            v[n].col[0] = r; v[n].col[1] = g; v[n].col[2] = b; v[n].col[3] = a;
        }
    }
    fill_fb_rgba8(c, FB, 32, 32);
    put_vertices(c, v, n);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, n);
    q = emit_vs_real(q);
    q = emit_viewport(q, 32, 32);
    q = emit_tev0(q, 0u, 0u);                /* PrimaryColor */
    q = emit_target(q, FB, 32, 32, 0u, 0u, 0, 0u);
    /* after emit_target: this resets 0x100 (blending) */
    q = emit_blend(q, 1u, 0u, 4u, 6u, 7u, 6u, 8u, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene P: two draws in the same list, texture address changes. */
static uint32_t scene_p(ArmCpu *c) {
    static const Vtx3 v[6] = {
        {{-0.95f, -0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{-0.05f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{-0.50f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.5f, 1.0f}},
        {{ 0.05f, -0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 0.95f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{ 0.50f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.5f, 1.0f}},
    };
    uint32_t *q;
    fill_tex_rgba8(c, TEX0, 1);
    fill_tex_rgba8(c, TEX1, 2);
    put_vertices3(c, v, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 3);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x00030003u, 0u, 0u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    q = emit(q, 0x25E, 0u);
    q = emit_tex(q, 0, TEX1, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit(q, 0x200, (VTX + 3u * 36u) >> 3);
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene Q: D16 depth target prefilled in the guest (left near, right far). */
static uint32_t scene_q(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.95f, -0.95f, -0.5f}, {1, 1, 1, 1}},
        {{ 0.95f, -0.95f, -0.5f}, {1, 1, 1, 1}},
        {{ 0.00f,  0.95f, -0.5f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    int x, y;
    for (y = 0; y < 16; y++) {
        int yp = 15 - y;
        for (x = 0; x < 16; x++) {
            uint32_t off = morton_off(x, yp, 2u) + (uint32_t)(yp & ~7) * 16u * 2u;
            uint16_t z = (x < 8) ? 0x0000u : 0xFFFFu;
            memcpy(c->mem + ((DEPTH + off) & 0x1FFFFFFFu), &z, 2);
        }
    }
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF0000FFu, -0.5f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 1, 4u);
    q = emit(q, 0x116, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene R: D24 target bound, but without depth/stencil writes. */
static uint32_t scene_r(ArmCpu *c) {
    static const Vtx v[3] = {
        {{-0.95f, -0.95f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.95f, -0.95f, 0.0f}, {1, 1, 1, 1}},
        {{ 0.00f,  0.95f, 0.0f}, {1, 1, 1, 1}},
    };
    uint32_t *q;
    int x, y;
    for (y = 0; y < 16; y++) {
        int yp = 15 - y;
        for (x = 0; x < 16; x++) {
            uint32_t off = morton_off(x, yp, 3u) + (uint32_t)(yp & ~7) * 16u * 3u;
            unsigned char *p = c->mem + ((DEPTH + off) & 0x1FFFFFFFu);
            p[0] = (unsigned char)(x * 13 + y);
            p[1] = (unsigned char)(x * 5 + y * 11);
            p[2] = (unsigned char)(x * 3 + y * 7);
        }
    }
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF20E010u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x11C, DEPTH >> 3);
    q = emit(q, 0x116, 2u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene T: one half (left/right) with constant color. Called twice for the
 * test "CPU write access between two lists". */
static uint32_t scene_half(ArmCpu *c, int right) {
    Vtx v[3];
    uint32_t *q;
    if (right) {
        v[0].pos[0] = 0.1f;  v[0].pos[1] = -0.9f;
        v[1].pos[0] = 0.9f;  v[1].pos[1] = -0.9f;
        v[2].pos[0] = 0.5f;  v[2].pos[1] =  0.9f;
    } else {
        v[0].pos[0] = -0.9f; v[0].pos[1] = -0.9f;
        v[1].pos[0] =  0.0f; v[1].pos[1] = -0.9f;
        v[2].pos[0] = -0.45f; v[2].pos[1] = 0.9f;
    }
    v[0].pos[2] = v[1].pos[2] = v[2].pos[2] = 0.0f;
    v[0].col[0] = v[0].col[1] = v[0].col[2] = v[0].col[3] = 1.0f;
    v[1].col[0] = v[1].col[1] = v[1].col[2] = v[1].col[3] = 1.0f;
    v[2].col[0] = v[2].col[1] = v[2].col[2] = v[2].col[3] = 1.0f;
    put_vertices(c, v, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_tri_color(q, 0xFF20E010u, 0.0f);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene U: four draws in one list, HW/SW/HW/SW. The software fallback
 * is forced via the W buffer (0x6D Bit0 = 0) (fragment lighting
 * now runs on the GPU). */
static uint32_t scene_u(ArmCpu *c) {
    Vtx v[12];
    uint32_t *q;
    int i, k;
    for (i = 0; i < 4; i++) {
        float cx = -0.6f + 0.4f * (float)i;
        k = i * 3;
        v[k + 0].pos[0] = cx - 0.15f; v[k + 0].pos[1] = -0.9f;
        v[k + 1].pos[0] = cx + 0.15f; v[k + 1].pos[1] = -0.9f;
        v[k + 2].pos[0] = cx;         v[k + 2].pos[1] = -0.3f;
        v[k + 0].pos[2] = v[k + 1].pos[2] = v[k + 2].pos[2] = 0.0f;
        v[k + 0].col[0] = v[k + 0].col[3] = 1.0f;
        v[k + 1].col[1] = v[k + 1].col[3] = 1.0f;
        v[k + 2].col[2] = v[k + 2].col[3] = 1.0f;
    }
    for (i = 0; i < 4; i++) put_vertices_at(c, VTX + (uint32_t)i * 0x100u,
                                            v + i * 3, 3);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs(q, 3);
    q = emit_vs_real(q);
    q = emit_viewport(q, 16, 16);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    for (i = 0; i < 4; i++) {
        q = emit(q, 0x6D, (i & 1) ? 0u : 1u);    /* 0 = W-buffer -> SW */
        q = emit_tri_color(q, 0xFFu - (uint32_t)i * 0x30u, 0.0f);
        /* Own 16-byte slot per triangle (0x200 = addr>>3, bit 0 ignored). */
        q = emit(q, 0x200, (VTX + (uint32_t)i * 0x100u) >> 3);
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22E, 0u);
    }
    q = emit(q, 0x6D, 1u);                 /* state for follow-up tests */
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

#define FILL   0x00060000u
#define CPSRC  0x00068000u
#define CPDST  0x00070000u

/* Scene V (Review 8): the software fallback draw writes, in HW mode, a
 * texture that a later HW draw of the same list samples. Sequence:
 *   1 HW  target FB, samples A (RTTDST, 8x8)     -> cache entry A
 *   2 SW  target A, color 1 (lighting -> fallback) -> flush FB, generation+1
 *   3 HW  target FB, binds A, triangle culled     -> A checks generation+1
 *   4 SW  target A, color 2 (no HW state pending, so no flush)
 *   5 HW  target FB, samples A                    -> must show color 2
 * Without a generation increase from step 4, step 5 samples color 1. */
static uint32_t scene_v(ArmCpu *c) {
    static const Vtx3 tri[3] = {
        {{-0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 0.9f, -0.9f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{ 0.0f,  0.9f, 0.0f}, {1, 1, 1, 1}, {0.5f, 1.0f}},
    };
    static const Vtx3 quad[6] = {
        {{-1.2f, -1.2f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 1.2f, -1.2f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
        {{ 1.2f,  1.2f, 0.0f}, {1, 1, 1, 1}, {1.0f, 1.0f}},
        {{-1.2f, -1.2f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
        {{ 1.2f,  1.2f, 0.0f}, {1, 1, 1, 1}, {1.0f, 1.0f}},
        {{-1.2f,  1.2f, 0.0f}, {1, 1, 1, 1}, {0.0f, 1.0f}},
    };
    static const uint32_t col[2] = { 0xFF3060C0u, 0xFFC04020u };
    uint32_t *q;
    int pass;
    memset(c->mem + RTTDST, 0, 8 * 8 * 4);
    put_vertices3_at(c, VTX, tri, 3);
    put_vertices3_at(c, VTX + 0x200u, quad, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3_at(q, VTX, 3);
    q = emit_vs_tex(q, 0);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, RTTDST, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    /* 1: HW draw samples A. */
    q = emit_viewport(q, 16, 16);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit_tev_stage(q, 0, 0x00030003u, 0u, 0u, 0u, 0u);
    q = emit_attrs3_at(q, VTX, 3);
    q = emit(q, 0x25E, 0u);
    q = emit(q, 0x22E, 0u);
    for (pass = 0; pass < 2; pass++) {
        /* 2/4: software fallback (W buffer) renders into A. */
        q = emit_viewport(q, 8, 8);
        q = emit_target(q, RTTDST, 8, 8, 0u, 0u, 0, 0u);
        q = emit(q, 0x6D, 0u);
        q = emit(q, 0x40, 0u);
        q = emit_tev_stage(q, 0, 0x000E000Eu, 0u, 0u, col[pass], 0u);
        q = emit_attrs3_at(q, VTX + 0x200u, 6);
        q = emit(q, 0x25E, 0u);
        q = emit(q, 0x22E, 0u);
        /* 3: HW draw binds A, the triangle is culled (area > 0,
           KeepClockWise): no rendering, no pending HW state.
           5: the same draw without culling samples A. */
        q = emit_viewport(q, 16, 16);
        q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
        q = emit_tev_stage(q, 0, 0x00030003u, 0u, 0u, 0u, 0u);
        q = emit(q, 0x40, pass == 0 ? 1u : 0u);
        q = emit_attrs3_at(q, VTX, 3);
        q = emit(q, 0x25E, 0u);
        q = emit(q, 0x22E, 0u);
    }
    q = emit(q, 0x40, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Minimal HwDrawState for direct API tests (TEV constant, no depth
 * target, full color mask, LogicOp Copy). */
static void hw_test_state(HwDrawState *st, ArmCpu *c, uint32_t fb, uint32_t cst) {
    int i;
    memset(st, 0, sizeof(*st));
    st->color_mem = c->mem + fb;
    st->color_size = (uint32_t)c->mem_size - fb;
    st->color_width = 16;
    st->color_height = 16;
    st->color_format = 0u;
    st->viewport_half_w = 8.0f;
    st->viewport_half_h = 8.0f;
    st->depth_range = -1.0f;
    st->logic_op = 3u;
    st->color_write_enable = 1;
    st->color_write_mask = 0xFu;
    for (i = 0; i < 6; i++) st->tev_src[i] = 0x000F000Fu;
    st->tev_src[0] = 0x000E000Eu;
    st->tev_cst[0] = cst;
    st->guest_mem = c->mem;
    st->guest_size = (uint32_t)c->mem_size;
    st->tex_generation = gpu_pica_tex_generation();
}

static const HwVertex g_hw_tri[3] = {
    {{-0.9f, -0.9f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
    {{ 0.9f, -0.9f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
    {{ 0.0f,  0.9f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
};

/* Completely outside the clip volume: sets depth_dirty, without pixels. */
static const HwVertex g_hw_off[3] = {
    {{2.0f, 2.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
    {{3.0f, 2.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
    {{2.5f, 3.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
};

/* --- Scenes with fragment lighting (0x140..0x1D9) --------------------------
 * A 6x6 grid (72 triangles, w 1..1.6 for perspective interpolation)
 * with hemisphere normals as quaternions, VIEW and TEXCOORD0/1 per vertex.
 * The vertex shader passes the attributes through:
 *   o0 POSITION, o1 (u, v, tc0_w), o2 QUATERNION, o3 VIEW, o4 TEXCOORD1=uv0.
 * TEV stage 0: 0x03210321 (PrimaryFragment, SecondaryFragment, Texture0),
 * combiner AddMultiply: (diffuse + specular) * texture. */

#define TEX2    0x00052000u
#define LITVTX  0x00020000u
#define LITVTX2 0x00028000u
#define LIT_N   6

static uint32_t lit_f16(float v) {
    int e;
    float m;
    uint32_t sign = 0;
    if (v == 0.0f) return 0;
    if (v < 0.0f) { sign = 0x8000u; v = -v; }
    m = frexpf(v, &e);
    return sign | ((uint32_t)(e - 1 + 15) << 10) |
           ((uint32_t)((m * 2.0f - 1.0f) * 1024.0f + 0.5f) & 0x3FFu);
}

static uint32_t lit_f20(float v) {
    int e;
    float m;
    uint32_t sign = 0;
    if (v == 0.0f) return 0;
    if (v < 0.0f) { sign = 0x80000u; v = -v; }
    m = frexpf(v, &e);
    return sign | ((uint32_t)(e - 1 + 63) << 12) |
           ((uint32_t)((m * 2.0f - 1.0f) * 4096.0f + 0.5f) & 0xFFFu);
}

/* LightColor: 10-bit fields, 255 = 1.0 */
static uint32_t lit_col(uint32_t r, uint32_t g, uint32_t b) {
    return (r << 20) | (g << 10) | b;
}

/* fix1.1.11 (13 bits) */
static uint32_t lit_s13(float v) {
    return (uint32_t)((int)(v * 2047.0f)) & 0x1FFFu;
}

/* Write mesh: 6x6 cells, two triangles each, stride 64 bytes. */
static int lit_mesh(ArmCpu *c, uint32_t base, float ox, float oy, float zz,
                    float bend) {
    int gx, gy, k, n = 0;
    for (gy = 0; gy < LIT_N; gy++) {
        for (gx = 0; gx < LIT_N; gx++) {
            static const int cx[6] = {0, 1, 1, 0, 1, 0};
            static const int cy[6] = {0, 0, 1, 0, 1, 1};
            for (k = 0; k < 6; k++) {
                float f[16];
                float u = (float)(gx + cx[k]) / (float)LIT_N;
                float v = (float)(gy + cy[k]) / (float)LIT_N;
                float px = u * 2.0f - 1.0f, py = v * 2.0f - 1.0f;
                float w = 1.0f + 0.6f * u;
                float nx = px * bend, ny = py * bend, nz = 1.0f;
                float nl = sqrtf(nx * nx + ny * ny + nz * nz);
                float qx, qy, qz, qw, ql;
                nx /= nl; ny /= nl; nz /= nl;
                /* Rotation (0,0,1) -> n */
                qx = -ny; qy = nx; qz = 0.0f; qw = 1.0f + nz;
                ql = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
                f[0] = (px * 0.9f + ox) * w;
                f[1] = (py * 0.9f + oy) * w;
                f[2] = zz * w;
                f[3] = w;
                f[4] = u; f[5] = v; f[6] = 1.0f; f[7] = 0.0f;
                /* unnormalized quaternion (length 2): shader normalizes */
                f[8] = 2.0f * qx / ql; f[9] = 2.0f * qy / ql;
                f[10] = 2.0f * qz / ql; f[11] = 2.0f * qw / ql;
                f[12] = -px * 2.0f; f[13] = -py * 1.5f; f[14] = 3.0f + u; f[15] = 0.0f;
                memcpy(c->mem + ((base + (uint32_t)n * 64u) & 0x1FFFFFFFu), f, 64);
                n++;
            }
        }
    }
    return n;
}

static uint32_t *lit_vs(uint32_t *q) {
    uint32_t w[6];
    q = emit(q, 0x2B9, 3u);
    q = emit(q, 0x2BB, 0x3210u);
    q = emit(q, 0x4F, 5u);
    q = emit(q, 0x50, 0x03020100u);        /* POSITION */
    q = emit(q, 0x51, 0x1F100D0Cu);        /* TEXCOORD0 u,v, TEXCOORD0_W */
    q = emit(q, 0x52, 0x07060504u);        /* QUATERNION */
    q = emit(q, 0x53, 0x1F141312u);        /* VIEW */
    q = emit(q, 0x54, 0x1F1F0F0Eu);        /* TEXCOORD1 */
    q = emit(q, 0x2BD, 0x1Fu);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);
    w[2] = ins_common(0x13u, 0u, 0x02u, 0u, 2u, 0u);
    w[3] = ins_common(0x13u, 0u, 0x03u, 0u, 3u, 0u);
    w[4] = ins_common(0x13u, 0u, 0x01u, 0u, 4u, 0u);
    w[5] = 0x22u << 26;
    q = emit_program(q, w, 6);
    q = emit(q, 0x2D5, 0);
    return emit(q, 0x2D6, swz_xyzw());
}

static uint32_t *lit_draw(uint32_t *q, uint32_t base, int nv) {
    q = emit(q, 0x200, base >> 3);
    q = emit(q, 0x201, 0xFFFFu);           /* 4 x float4 */
    q = emit(q, 0x202, 3u << 28);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x3210u);
    q = emit(q, 0x205, (4u << 28) | (64u << 16));
    q = emit(q, 0x228, (uint32_t)nv);
    return emit(q, 0x22E, 0u);
}

/* Smooth LUT: entry k stands for r = k/256 (abs) or int8(k)/128,
 * difference = f(next entry) - f(entry), like the game LUTs. */
static float lit_lut_fn(int kind, float r) {
    float v;
    switch (kind) {
    case 0: v = r > 0.0f ? r * r * r * r : 0.0f; break;   /* gloss */
    case 1: v = 0.5f + 0.5f * r; break;
    case 2: v = 1.0f - 0.5f * r; break;
    case 3: v = r < 0.0f ? -r : r; break;
    case 4: v = 0.8f; break;
    case 5: v = 1.0f - r; break;                          /* distance */
    case 6: v = r * 1.2f; break;                          /* Spot */
    case 7: v = 1.0f - 0.7f * r; break;                   /* Fresnel */
    default: v = r; break;
    }
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return v;
}

static uint32_t *lit_lut(uint32_t *q, uint32_t lut, int kind, int absmode) {
    int k;
    q = emit(q, 0x1C5, lut << 8);
    for (k = 0; k < 256; k++) {
        float r0, r1, v0, d;
        uint32_t val, dif, e;
        if (absmode) { r0 = (float)k / 256.0f; r1 = (float)(k + 1) / 256.0f; }
        else { r0 = (float)(int8_t)k / 128.0f; r1 = r0 + 1.0f / 128.0f; }
        v0 = lit_lut_fn(kind, r0);
        d = lit_lut_fn(kind, r1) - v0;
        val = (uint32_t)(v0 * 4095.0f + 0.5f) & 0xFFFu;
        dif = (uint32_t)((d < 0.0f ? -d : d) * 2047.0f + 0.5f) & 0x7FFu;
        e = val | (dif << 12) | (d < 0.0f ? (1u << 23) : 0u);
        q = emit(q, 0x1C8, e);
    }
    return q;
}

static uint32_t *lit_light(uint32_t *q, uint32_t n, uint32_t spec0, uint32_t spec1,
                           uint32_t diff, uint32_t amb, float x, float y, float z,
                           float sx, float sy, float sz, uint32_t lcfg,
                           float dscale, float dbias) {
    uint32_t b = 0x140u + n * 0x10u;
    q = emit(q, b + 0u, spec0);
    q = emit(q, b + 1u, spec1);
    q = emit(q, b + 2u, diff);
    q = emit(q, b + 3u, amb);
    q = emit(q, b + 4u, lit_f16(x) | (lit_f16(y) << 16));
    q = emit(q, b + 5u, lit_f16(z));
    q = emit(q, b + 6u, lit_s13(sx) | (lit_s13(sy) << 16));
    q = emit(q, b + 7u, lit_s13(sz));
    q = emit(q, b + 9u, lcfg);
    q = emit(q, b + 0xAu, lit_f20(dbias));
    return emit(q, b + 0xBu, lit_f20(dscale));
}

static int g_lit_cfg;

static uint32_t scene_lit(ArmCpu *c) {
    uint32_t *q;
    int nv, nv2 = 0;
    const int cfg = g_lit_cfg;
    fill_tex_rgba8(c, TEX0, cfg == 5 ? 3 : 1);
    fill_tex_rgba8(c, TEX1, 2);
    fill_tex_rgba8(c, TEX2, 4);
    nv = lit_mesh(c, LITVTX, 0.0f, 0.0f, -0.5f, 0.8f);
    /* second mesh: D16 depth test (0) resp. overlap during blending (5) */
    if (cfg == 0 || cfg == 5)
        nv2 = lit_mesh(c, LITVTX2, 0.25f, 0.2f, -0.7f, -0.6f);

    q = (uint32_t *)(c->mem + LIST);
    q = lit_vs(q);
    q = emit_viewport(q, 32, 32);
    if (cfg == 0)
        q = emit_target(q, FB, 32, 32, 0u, 0u, 1, 5u);   /* D16, LessEqual */
    else
        q = emit_target(q, FB, 32, 32, 0u, 0u, 0, 0u);
    if (cfg == 5)   /* like the figures: RGB Add SrcA/1-SrcA, Alpha Max SrcA/DstA */
        q = emit_blend(q, 1u, 0u, 4u, 6u, 7u, 6u, 8u, 0u);
    q = emit(q, 0x80, (cfg == 3) ? (7u | (1u << 13)) : (cfg == 4 ? 3u : 1u));
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tex(q, 1, TEX1, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tex(q, 2, TEX2, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x03210321u, 0u, 0x00090009u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);

    q = emit(q, 0x1C6, 0u);                /* lighting on */
    q = emit(q, 0x1C0, lit_col(20, 22, 30));
    switch (cfg) {
    case 0:   /* figure: only diffuse + ambient, config1 0xFF7FFFFF */
    case 5:
        q = emit(q, 0x1C2, 0u);
        q = emit(q, 0x1D9, 0u);
        q = emit(q, 0x1C3, 0u);
        q = emit(q, 0x1C4, 0xFF7FFFFFu);
        q = emit(q, 0x1D0, 0u);
        q = emit(q, 0x1D1, 0u);
        q = emit(q, 0x1D2, 0u);
        q = lit_light(q, 0, 0, 0, lit_col(200, 190, 170), lit_col(60, 50, 50),
                      0.3f, 0.5f, 1.0f, 0, 0, 0, 1u, 0, 0);
        break;
    case 1:   /* D0/D1/RR/RG/RB, two lights, distance, geometry factors */
        q = emit(q, 0x1C2, 1u);
        q = emit(q, 0x1D9, 0x10u);
        q = emit(q, 0x1C3, (4u << 4) | (1u << 27));
        q = emit(q, 0x1C4, 0xFD08FFFFu);
        q = emit(q, 0x1D0, 0x20u);          /* D1 without abs */
        q = emit(q, 0x1D1, 0x00320010u);    /* D0 NH, D1 VH, RB NV, RG LN, RR NH */
        q = emit(q, 0x1D2, 0x00600070u);    /* D1 x0.5, RG x0.25 */
        q = lit_light(q, 0, lit_col(255, 240, 200), lit_col(120, 160, 255),
                      lit_col(150, 150, 150), lit_col(30, 30, 30),
                      0.2f, 0.4f, 1.0f, 0, 0, 0, 1u | 4u, 0, 0);
        q = lit_light(q, 1, lit_col(80, 255, 80), lit_col(255, 80, 80),
                      lit_col(90, 60, 200), lit_col(10, 10, 20),
                      1.0f, 1.0f, 2.0f, 0, 0, 0, 8u, 0.1f, 0.05f);
        q = lit_lut(q, 0, 0, 1);
        q = lit_lut(q, 1, 1, 0);
        q = lit_lut(q, 6, 2, 1);
        q = lit_lut(q, 5, 3, 1);
        q = lit_lut(q, 4, 4, 1);
        q = lit_lut(q, 17, 5, 1);
        break;
    case 2:   /* Spot + Fresnel (Alpha), config 5, Two-Sided */
        q = emit(q, 0x1C2, 0u);
        q = emit(q, 0x1D9, 0u);
        q = emit(q, 0x1C3, (5u << 4) | 4u | 8u);
        q = emit(q, 0x1C4, 0xFF02FEFFu);
        q = emit(q, 0x1D0, 0x200u);         /* Spot without abs */
        q = emit(q, 0x1D1, 0x00142403u);    /* D0 LN, Spot SP, Fresnel NV, RB SP, RG VH, RR NH */
        q = emit(q, 0x1D2, 0x100u);         /* Spot x2 */
        q = lit_light(q, 0, lit_col(200, 200, 255), lit_col(255, 200, 100),
                      lit_col(220, 180, 140), lit_col(40, 40, 40),
                      0.0f, 0.0f, 3.0f, 0.0f, 0.3f, -1.0f, 2u, 0, 0);
        q = lit_lut(q, 0, 0, 1);
        q = lit_lut(q, 8, 6, 0);
        q = lit_lut(q, 3, 7, 1);
        q = lit_lut(q, 6, 1, 1);
        q = lit_lut(q, 5, 2, 1);
        q = lit_lut(q, 4, 3, 1);
        break;
    case 3:   /* NormalMap (unit 2) + shadow (unit 1) */
        q = emit(q, 0x1C2, 0u);
        q = emit(q, 0x1D9, 0u);
        q = emit(q, 0x1C3, 1u | (1u << 16) | (1u << 17) | (1u << 19) |
                           (2u << 22) | (1u << 24) | (1u << 28) | 4u);
        q = emit(q, 0x1C4, 0xFF7AFFFEu);
        q = emit(q, 0x1D0, 0u);
        q = emit(q, 0x1D1, 0u);
        q = emit(q, 0x1D2, 0u);
        q = lit_light(q, 0, lit_col(255, 255, 255), 0,
                      lit_col(200, 200, 200), lit_col(50, 40, 40),
                      -0.3f, 0.2f, 1.0f, 0, 0, 0, 1u, 0, 0);
        q = lit_lut(q, 0, 0, 1);
        break;
    default:  /* TangentMap + CP (config 8), lights 2 and 5 */
        q = emit(q, 0x1C2, 1u);
        q = emit(q, 0x1D9, 0x52u);
        q = emit(q, 0x1C3, (8u << 4) | (2u << 28) | (1u << 22) | (1u << 27));
        q = emit(q, 0x1C4, 0xFF68FFFFu);
        q = emit(q, 0x1D0, 0x2u);           /* D0 without abs */
        q = emit(q, 0x1D1, 0x03000005u);    /* D0 CP, D1 NH, RR LN */
        q = emit(q, 0x1D2, 0u);
        q = lit_light(q, 2, lit_col(255, 128, 64), lit_col(64, 128, 255),
                      lit_col(180, 180, 180), lit_col(20, 30, 20),
                      0.5f, -0.2f, 1.0f, 0, 0, 0, 1u | 4u | 8u, 0, 0);
        q = lit_light(q, 5, lit_col(100, 255, 100), lit_col(255, 255, 0),
                      lit_col(60, 90, 160), lit_col(0, 0, 0),
                      -0.6f, 0.4f, 0.8f, 0, 0, 0, 1u | 2u, 0, 0);
        q = lit_lut(q, 0, 1, 0);
        q = lit_lut(q, 1, 0, 1);
        q = lit_lut(q, 6, 2, 1);
        break;
    }
    q = lit_draw(q, LITVTX, nv);
    if (nv2) q = lit_draw(q, LITVTX2, nv2);
    q = emit(q, 0x1C6, 1u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

static uint32_t scene_lit0(ArmCpu *c) { g_lit_cfg = 0; return scene_lit(c); }
static uint32_t scene_lit1(ArmCpu *c) { g_lit_cfg = 1; return scene_lit(c); }
static uint32_t scene_lit2(ArmCpu *c) { g_lit_cfg = 2; return scene_lit(c); }
static uint32_t scene_lit3(ArmCpu *c) { g_lit_cfg = 3; return scene_lit(c); }
static uint32_t scene_lit4(ArmCpu *c) { g_lit_cfg = 4; return scene_lit(c); }
static uint32_t scene_lit5(ArmCpu *c) { g_lit_cfg = 5; return scene_lit(c); }

static int any_nonzero(const unsigned char *p, int n) {
    int i;
    for (i = 0; i < n; i++) if (p[i]) return 1;
    return 0;
}

static int bpp_of(uint32_t fmt) {
    switch (fmt) {
    case 1: return 3;
    case 2: case 3: case 4: return 2;
    default: return 4;
    }
}

typedef uint32_t (*SceneFn)(ArmCpu *c);

/* Render a scene with the selected path and copy the color target. */
static void render(ArmCpu *c, SceneFn fn, int hw, unsigned char *out,
                   int bytes, uint32_t fmt, int depth_fmt, int w, int h) {
    uint32_t size;
    gpu_pica_reset();
    gpu_pica_set_render_hw(hw);
    memset(c->mem + FB, 0, (size_t)w * h * (size_t)bpp_of(fmt));
    memset(c->mem + DEPTH, 0xFF, (size_t)w * h * 4u);
    size = fn(c);
    gpu_run_pica_list(c, LIST, size);
    memcpy(out, c->mem + FB, (size_t)bytes);
}

/* Channel tolerance in LSB: 1 for all scenes without fragment lighting, 2 for
 * the lighting scenes. Reason: the GPU does not compute normalization, division and
 * square root exactly per IEEE (D3D11 allows a few ULP for division/sqrt); the
 * primary/secondary color is truncated as in the software path
 * ((u8)(x*255)), a difference at the threshold yields 1 LSB there. The
 * TEV stage AddMultiply adds primary and secondary color; if the
 * Fresnel term gives both alphas the same value (config0 bit 2+3),
 * 1 LSB in the Fresnel value becomes 2 LSB in the result (measured: scene L2, alpha). */
static int g_tol = 1;

/* Compare two color targets. Returns: pixels with channel deviation > g_tol. */
static int compare_pixels(const unsigned char *a, const unsigned char *b,
                          int nbytes, int bpp, int *one_lsb, int *edge,
                          int *first_bad) {
    int i, bad = 0;
    *one_lsb = 0;
    *edge = 0;
    *first_bad = -1;
    for (i = 0; i + bpp <= nbytes; i += bpp) {
        int k, maxdiff = 0, anydiff = 0;
        for (k = 0; k < bpp; k++) {
            int d = (int)a[i + k] - (int)b[i + k];
            if (d < 0) d = -d;
            if (d > maxdiff) maxdiff = d;
            if (d != 0) anydiff = 1;
        }
        if (maxdiff > g_tol) {
            bad++;
            if (*first_bad < 0) *first_bad = i / bpp;
        }
        if (maxdiff >= 1 && maxdiff <= g_tol) (*one_lsb)++;
        if (anydiff && maxdiff > g_tol) (*edge)++;
    }
    return bad;
}

static void scene_case(ArmCpu *c, const char *name, SceneFn fn, uint32_t fmt,
                       int depth_fmt, int w, int h, int max_edge) {
    static unsigned char sw[64 * 64 * 4], hw[64 * 64 * 4];
    int bytes = w * h * bpp_of(fmt);
    int one_lsb, edge, first_bad, bad;
    char msg[160];

    render(c, fn, 0, sw, bytes, fmt, depth_fmt, w, h);
    render(c, fn, 1, hw, bytes, fmt, depth_fmt, w, h);
    /* An empty reference would be an error in the test scene (all zeros match). */
    snprintf(msg, sizeof(msg), "%s: software reference draws", name);
    check(any_nonzero(sw, bytes), msg);
    bad = compare_pixels(sw, hw, bytes, bpp_of(fmt), &one_lsb, &edge, &first_bad);
    if (bad > 0)
        printf("     %s: %d pixels >%d LSB (first at %d), %d pixels 1..%d LSB, %d edge pixels\n",
               name, bad, g_tol, first_bad, one_lsb, g_tol, edge);
    else
        printf("     %s: identical/<=%d LSB (%d pixels 1..%d LSB, %d edge pixels)\n",
               name, g_tol, one_lsb, g_tol, edge);
    snprintf(msg, sizeof(msg), "%s: software vs. D3D11 (%s), at most %d edge pixels",
             name, hw_driver_name(), max_edge);
    check(bad <= max_edge, msg);
    if (bad > 0) {
        int idx, shown = 0;
        for (idx = 0; idx + bpp_of(fmt) <= bytes && shown < 6; idx += bpp_of(fmt)) {
            int k, maxdiff = 0;
            for (k = 0; k < bpp_of(fmt); k++) {
                int d = (int)sw[idx + k] - (int)hw[idx + k];
                if (d < 0) d = -d;
                if (d > maxdiff) maxdiff = d;
            }
            if (maxdiff > g_tol) {
                printf("       px#%d sw=%02X%02X%02X%02X hw=%02X%02X%02X%02X\n",
                       idx / bpp_of(fmt),
                       sw[idx], sw[idx + 1], sw[idx + 2], sw[idx + 3],
                       hw[idx], hw[idx + 1], hw[idx + 2], hw[idx + 3]);
                shown++;
            }
        }
    }
}

/* --- Scenes X0..X2: findings of the M9 image comparison ---------------------
 * Run with tolerance 0 and without edge budget: every deviation is an
 * error. */

/* Full-screen quad from two triangles (pixels 0..w-1 fully covered). */
static const Vtx3 g_full_quad[6] = {
    {{-1.0f, -1.0f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
    {{ 1.0f, -1.0f, 0.0f}, {1, 1, 1, 1}, {1.0f, 0.0f}},
    {{ 1.0f,  1.0f, 0.0f}, {1, 1, 1, 1}, {1.0f, 1.0f}},
    {{-1.0f, -1.0f, 0.0f}, {1, 1, 1, 1}, {0.0f, 0.0f}},
    {{ 1.0f,  1.0f, 0.0f}, {1, 1, 1, 1}, {1.0f, 1.0f}},
    {{-1.0f,  1.0f, 0.0f}, {1, 1, 1, 1}, {0.0f, 1.0f}},
};

/* Scene X0: three stacked alpha-blend layers (SrcAlpha/OneMinusSrcAlpha)
 * over a pattern. The PICA computes (s*a + d*(255-a)) / 255 in integers
 * and truncates; D3D fixed-function blending rounds (before the fix: title
 * in the game up to +5 LSB, here up to +1 per layer). */
static uint32_t scene_x0(ArmCpu *c) {
    static const uint32_t layer[3] = {0x60C08041u, 0x3317A9F3u, 0xA5402B7Du};
    uint32_t *q;
    int i;
    fill_fb_rgba8(c, FB, 16, 16);
    put_vertices3(c, g_full_quad, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 6);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 0u);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit_blend(q, 1u, 0u, 0u, 6u, 7u, 6u, 7u, 0u);
    for (i = 0; i < 3; i++) {
        q = emit_tev0(q, 0xEu, layer[i]);
        q = emit(q, 0x22E, 0u);
    }
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene X1: quad with edges just next to half pixels (x = n + 0.5 +- 1/64).
 * The PICA snaps to 1/16 pixel, the edges then lie exactly on the
 * pixel centers (top-left rule); without snapping, D3D (1/256) covers one
 * column/row fewer or more (sprite offset by one pixel). */
static uint32_t scene_x1(ArmCpu *c) {
    const float e = 1.0f / 64.0f;
    const float x0 = (3.5f + e) / 8.0f - 1.0f, x1 = (12.5f - e) / 8.0f - 1.0f;
    const float y0 = (2.5f - e) / 8.0f - 1.0f, y1 = (10.5f + e) / 8.0f - 1.0f;
    Vtx3 v[6];
    uint32_t *q;
    int i;
    for (i = 0; i < 6; i++) v[i] = g_full_quad[i];
    for (i = 0; i < 6; i++) {
        v[i].pos[0] = (v[i].pos[0] < 0.0f) ? x0 : x1;
        v[i].pos[1] = (v[i].pos[1] < 0.0f) ? y0 : y1;
    }
    put_vertices3(c, v, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 6);
    q = emit_vs_tex(q, 0);
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 0u);
    q = emit_tev0(q, 0xEu, 0xFF3080E0u);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene X2: 32x32 texture reduced 2:1 to 16x16 (nearest). Each
 * pixel center hits exactly one texel boundary (u*w = 2x+1); the software path
 * takes texel 2x+1, the D3D interpolation lay just below (2x) -
 * in the game the 3D intermediate images of the dialog (mouth/eye lines). */
/* I8 test pattern of scene X2: neighboring texels differ in s by 7,
   in t by 13. */
static int x2_texel(int s, int t) { return (s * 7 + t * 13) & 0xFF; }
#define X2_FB  0x00200000u
#define X2_TEX 0x00280000u

static uint32_t scene_x2(ArmCpu *c) {
    /* Replica of the dialog composite in the game (values probed from the
       dialog scene): target 240x400, viewport 120/200, full-screen quad with
       w = 1, z = -0.5 in the same vertex order, 512x1024 texture
       (here I8), u = 0..0.9375, v = 0.21875..1 -> 2:1, each pixel center
       lies exactly on a texel boundary (u*w = 2x + 1, v*h = 224 + 2y + 1). */
    static const float pq[6][4] = {
        { 1, -1, 1, 0}, {-1, -1, 0, 0}, { 1,  1, 1, 1},
        {-1,  1, 0, 1}, { 1,  1, 1, 1}, {-1, -1, 0, 0},
    };
    Vtx3 v[6];
    uint32_t *q;
    int x, y, i;
    for (y = 0; y < 1024; y++)
        for (x = 0; x < 512; x++)
            c->mem[X2_TEX + morton_off(x, y, 1u) + (uint32_t)(y & ~7) * 512u] =
                (unsigned char)x2_texel(x, y);
    for (i = 0; i < 6; i++) {
        v[i] = g_full_quad[0];
        v[i].pos[0] = pq[i][0];
        v[i].pos[1] = pq[i][1];
        v[i].pos[2] = -0.5f;
        v[i].uv[0] = pq[i][2] > 0.5f ? 0.9375f : 0.0f;
        v[i].uv[1] = pq[i][3] > 0.5f ? 1.0f : 0.21875f;
    }
    put_vertices3(c, v, 6);
    q = (uint32_t *)(c->mem + LIST);
    q = emit_attrs3(q, 6);
    q = emit_vs_tex(q, 0);
    q = emit(q, 0x41, f24raw(120.0f));
    q = emit(q, 0x43, f24raw(200.0f));
    q = emit(q, 0x68, 0u);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, X2_TEX, 512, 1024, 7u, 0u, 0u, 0u, 0u);
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, X2_FB, 240, 400, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0u);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Scene PJ: Projection2D (texture unit 0, type 3). Per vertex TEXCOORD0 is
 * (s*q, t*q) with TEXCOORD0_W = q (semantic 0x10); the pixel result is
 * u/v = (s, t) after the division by the interpolated q. The quad is
 * skewed (q = 1 on the left, 3 on the right) so a missing or wrong division
 * is clearly visible (affine interpolation would warp the texture). */
static uint32_t scene_proj(ArmCpu *c) {
    static const float p[4][2] = {{-0.9f, -0.9f}, {0.9f, -0.7f}, {0.9f, 0.7f}, {-0.9f, 0.9f}};
    static const float st[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    static const float qv[4] = {1.0f, 3.0f, 3.0f, 1.0f};
    static const int idx[6] = {0, 1, 2, 0, 2, 3};
    uint32_t *q;
    uint32_t w[4];
    int i;
    fill_tex_rgba8(c, TEX0, 0);
    for (i = 0; i < 6; i++) {
        int k = idx[i];
        float pos[3], col[4] = {1, 1, 1, 1}, uvw[3];
        uint32_t a = VTX + (uint32_t)i * 40u;
        pos[0] = p[k][0]; pos[1] = p[k][1]; pos[2] = 0.0f;
        uvw[0] = st[k][0] * qv[k]; uvw[1] = st[k][1] * qv[k]; uvw[2] = qv[k];
        memcpy(c->mem + (a & 0x1FFFFFFFu), pos, 12);
        memcpy(c->mem + ((a + 12u) & 0x1FFFFFFFu), col, 16);
        memcpy(c->mem + ((a + 28u) & 0x1FFFFFFFu), uvw, 12);
    }
    q = (uint32_t *)(c->mem + LIST);
    /* Attributes: float3 position, float4 color, float3 uv (stride 40). */
    q = emit(q, 0x200, VTX >> 3);
    q = emit(q, 0x201, 0xB | (0xFu << 4) | (0xBu << 8));
    q = emit(q, 0x202, 2u << 28);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x210u);
    q = emit(q, 0x205, (3u << 28) | (40u << 16));
    q = emit(q, 0x228, 6u);
    /* VS: o0 = v0, o1 = v1, o2 = v2 with U, V, TEXCOORD0_W. */
    q = emit(q, 0x2B9, 2u);
    q = emit(q, 0x2BB, 0x210u);
    q = emit(q, 0x4F, 3u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x51, 0x0B0A0908u);
    q = emit(q, 0x52, 0x1F100D0Cu);
    q = emit(q, 0x2BD, 0x7u);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);
    w[2] = ins_common(0x13u, 0u, 0x02u, 0u, 2u, 0u);
    w[3] = 0x22u << 26;
    q = emit_program(q, w, 4);
    q = emit(q, 0x2D5, 0);
    q = emit(q, 0x2D6, swz_xyzw());
    q = emit_viewport(q, 16, 16);
    q = emit(q, 0x80, 1u);
    q = emit_tex(q, 0, TEX0, 8, 8, 0u, 2u, 2u, 0u, 0u);
    q = emit(q, 0x83, (3u << 28) | (2u << 12) | (2u << 8));   /* type Projection2D */
    q = emit_tev_stage(q, 0, 0x00000003u, 0u, 0u, 0u, 0u);
    q = emit_tev_passthrough(q, 1);
    q = emit_target(q, FB, 16, 16, 0u, 0u, 0, 0u);
    q = emit(q, 0x22E, 0);
    return (uint32_t)((unsigned char *)q - (c->mem + LIST));
}

/* Reference for the overlap check: pixel test per pixel of the target according to
   the D3D11 rasterization rules (16.8 fixed point, pixel center, top-left), as
   cov_mark before the row-span computation. */
static int cov_ref_mask(const HwVertex *t, float hw_, float hh, int cx, int cy,
                        int w, int h, unsigned char *mask)
{
    long long x[3], y[3], ex[3], ey[3], area;
    int tl[3], i, px, py, n = 0;
    memset(mask, 0, (size_t)w * h);
    for (i = 0; i < 3; i++) {
        float iw = 1.0f / t[i].pos[3];
        float fx = (t[i].pos[0] * iw + 1.0f) * hw_ + (float)cx;
        float fy = (t[i].pos[1] * iw + 1.0f) * hh + (float)cy;
        x[i] = llrint((double)fx * 256.0);
        y[i] = llrint((double)fy * 256.0);
    }
    area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    if (area == 0) return 0;
    if (area < 0) {
        long long tx = x[1], ty = y[1];
        x[1] = x[2]; y[1] = y[2]; x[2] = tx; y[2] = ty;
    }
    for (i = 0; i < 3; i++) {
        int j = (i + 1) % 3;
        ex[i] = x[j] - x[i]; ey[i] = y[j] - y[i];
        tl[i] = (ey[i] < 0) || (ey[i] == 0 && ex[i] > 0);
    }
    for (py = 0; py < h; py++) {
        long long sy = (long long)py * 256 + 128;
        for (px = 0; px < w; px++) {
            long long sx = (long long)px * 256 + 128;
            int k, in = 1;
            for (k = 0; k < 3; k++) {
                long long e = ex[k] * (sy - y[k]) - ey[k] * (sx - x[k]);
                if (e < 0 || (e == 0 && !tl[k])) { in = 0; break; }
            }
            if (in) { mask[(size_t)py * w + px] = 1; n++; }
        }
    }
    return n;
}

/* Row spans of the overlap check (hw_cov_tri_mask) against the
   pixel test: random triangles (some partly outside too, corners on pixel
   centers/edges, horizontal/vertical edges, both winding orders,
   w != 1). The result must be bit-identical. */
static void test_cov_spans(void)
{
    enum { W = 48, H = 40 };
    static unsigned char a[W * H], b[W * H];
    unsigned seed = 12345u;
    int it, bad = 0, total = 0, grid = 0;
    for (it = 0; it < 20000; it++) {
        HwVertex t[3];
        int k;
        memset(t, 0, sizeof(t));
        for (k = 0; k < 3; k++) {
            float wv;
            seed = seed * 1103515245u + 12345u;
            wv = (it & 1) ? 1.0f : 0.5f + (float)((seed >> 8) & 255u) / 128.0f;
            seed = seed * 1103515245u + 12345u;
            if (it % 3 == 0) {
                /* Corner exactly on a pixel center or edge (equality cases) */
                int gx = (int)((seed >> 4) % (W + 8)) - 4;
                int gy = (int)((seed >> 14) % (H + 8)) - 4;
                float hx = (float)gx + (((seed >> 24) & 1u) ? 0.5f : 0.0f);
                float hy = (float)gy + (((seed >> 25) & 1u) ? 0.5f : 0.0f);
                t[k].pos[0] = (hx / (W / 2.0f) - 1.0f) * wv;
                t[k].pos[1] = (hy / (H / 2.0f) - 1.0f) * wv;
                grid++;
            } else {
                t[k].pos[0] = ((float)((seed >> 4) & 4095u) / 2048.0f - 1.0f) * 1.3f * wv;
                seed = seed * 1103515245u + 12345u;
                t[k].pos[1] = ((float)((seed >> 4) & 4095u) / 2048.0f - 1.0f) * 1.3f * wv;
            }
            t[k].pos[3] = wv;
        }
        if (it % 7 == 0) t[1].pos[1] = t[0].pos[1] * t[1].pos[3] / t[0].pos[3];  /* horizontal */
        if (it % 11 == 0) t[2].pos[0] = t[0].pos[0] * t[2].pos[3] / t[0].pos[3]; /* vertical */
        {
            int na = hw_cov_tri_mask(t, W / 2.0f, H / 2.0f, 0, 0, W, H, a);
            int nb = cov_ref_mask(t, W / 2.0f, H / 2.0f, 0, 0, W, H, b);
            total += nb;
            if (na != nb || memcmp(a, b, sizeof(a)) != 0) bad++;
        }
    }
    {
        char msg[220];
        snprintf(msg, sizeof(msg), "Overlap check: row spans == pixel test "
                 "(20000 triangles, %d pixels, %d raster corners, %d deviating)",
                 total, grid, bad);
        check(bad == 0 && total > 100000, msg);
    }
}

/* --- Texture filter of the internal resolution -------------------------------
 * Synthetic atlas 16x16 RGBA8: left half (s 0..7) is a "glyph"
 * with a diagonal staircase edge (opaque white where s + t >= 8; otherwise
 * transparent with garbage RGB red), right half (s 8..15) an opaque
 * green neighbor directly at the glyph. A quad samples only the left
 * half 1:1 into the left half of a 16x16 target. Expected:
 *   - guest image (native) bit-identical for scale 1, scale 4 without/with filter,
 *   - scale 4 without filter: 4x4 blocks (nearest texel, as before),
 *   - xbrz: intermediate values at the edge, edge closer to the straight line
 *     s + t = 8.5 than the staircase, no green from the neighbor, no red
 *     fringe from the transparent texels. */
#define TF_DISP 0x00300000u
static uint32_t g_tf_mag;                /* tex[0].mag_linear */

static void tf_texel(ArmCpu *c, int s, int t, uint32_t rgba)
{
    int y = 15 - t;                         /* image row in the decoder */
    uint32_t off = morton_off(s, y, 4u) + (uint32_t)(y & ~7) * 16u * 4u;
    unsigned char *p = c->mem + TEX0 + off;
    p[0] = (unsigned char)rgba;             /* guest bytes A, B, G, R */
    p[1] = (unsigned char)(rgba >> 8);      /* (rgba = 0xRRGGBBAA) */
    p[2] = (unsigned char)(rgba >> 16);
    p[3] = (unsigned char)(rgba >> 24);
}

static void tf_draw(ArmCpu *c)
{
    static const HwVertex quad[6] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 0.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.5f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 0.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.5f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 0.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.5f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
    };
    HwDrawState st;
    hw_invalidate_guest();
    memset(c->mem + FB, 0, 16 * 16 * 4);
    hw_test_state(&st, c, FB, 0u);
    st.tex[0].enabled = 1;
    st.tex[0].offset = TEX0;
    st.tex[0].bytes = 16u * 16u * 4u;
    st.tex[0].format = 0u;
    st.tex[0].width = 16u;
    st.tex[0].height = 16u;
    st.tex[0].wrap_s = 0u;                   /* ClampToEdge */
    st.tex[0].wrap_t = 0u;
    st.tex[0].mag_linear = g_tf_mag;
    st.tev_src[0] = 0x00030003u;             /* Replace(Texture0) */
    hw_begin_draw(&st);
    hw_triangles(quad, 6);
    hw_flush_to_guest();
}

/* Renders the scene at scale `scale` with filter `filt`: guest image to guest,
 * surface in internal resolution to hd (64x64 at scale 4). */
/* Work package 10: publish without waiting. With a second view of the
 * guest memory, hw_publish protects the target's pages; the first access
 * (here a memcpy like guest code) raises an access violation; the
 * handler writes the result back. A MemoryFill that overwrites the target
 * completely discards it without reading. Result in each case bit-identical
 * to the synchronous write-back. */
static void test_async(void)
{
    enum { SZ = 0x400000 };
    static unsigned char ref[16 * 16 * 4], got[16 * 16 * 4];
    HANDLE sec = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                                    0, SZ, NULL);
    unsigned char *a = NULL, *b = NULL;
    MEMORY_BASIC_INFORMATION mbi;
    ArmCpu c2;
    uint32_t size, fw[8];
    int i, ok;
    if (sec != NULL) {
        a = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
        b = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
    }
    check(a != NULL && b != NULL, "Async: guest memory with second view");
    if (a == NULL || b == NULL) return;
    memset(&c2, 0, sizeof(c2));
    arm_cpu_init(&c2, a, SZ);
    render(&c2, scene_b, 1, ref, sizeof(ref), 0u, 0, 16, 16);   /* synchronous */

    hw_set_guest_alias(a, b, SZ);
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    memset(a + FB, 0, sizeof(ref));
    memset(a + DEPTH, 0xFF, 16 * 16 * 4);
    size = scene_b(&c2);
    gpu_run_pica_list(&c2, LIST, size);
    ok = VirtualQuery(a + FB, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_NOACCESS;
    check(ok, "Async: list end published, target pages protected");
    memcpy(got, a + FB, sizeof(got));          /* access violation -> write back */
    check(memcmp(got, ref, sizeof(ref)) == 0, "Async: first access reads the result bit-identically");
    ok = VirtualQuery(a + FB, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_READWRITE;
    check(ok, "Async: protection lifted after the access");

    /* Access reported via hw_guest_access (second view, no error). */
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    memset(a + FB, 0, sizeof(ref));
    gpu_run_pica_list(&c2, LIST, scene_b(&c2));
    {
        const unsigned char *v = hw_guest_access(a + FB, sizeof(got), 0, "test");
        check(v == b + FB, "Async: hw_guest_access returns the second view");
        check(memcmp(v, ref, sizeof(ref)) == 0, "Async: reported access reads the result");
    }

    /* MemoryFill over the whole target: discard instead of read. */
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    gpu_run_pica_list(&c2, LIST, scene_b(&c2));
    memset(fw, 0, sizeof(fw));
    fw[1] = FB; fw[2] = 0x11223344u; fw[3] = FB + (uint32_t)sizeof(ref); fw[7] = 0x201u;
    gpu_gsp_memory_fill_cmd(&c2, fw);
    ok = VirtualQuery(a + FB, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_READWRITE;
    check(ok, "Async: MemoryFill lifts the protection");
    for (i = 0, ok = 1; i < (int)sizeof(ref); i += 4)
        if (a[FB + i] != 0x44u || a[FB + i + 3] != 0x11u) ok = 0;
    check(ok, "Async: MemoryFill bytes stay (discarded result does not write back)");
    hw_set_guest_alias(NULL, NULL, 0);
}

/* Follow-up step of work package 10: GPU DisplayTransfer and textures from
 * pending targets. Each sequence runs twice: synchronously (without a second
 * view: each result immediately in the guest, like master) and asynchronously;
 * all guest bytes must be equal, and asynchronously the source must not be
 * read (pages stay protected). */
#define AG_OUT  0x00070000u              /* transfer target (own page) */
#define AG_FB2  0x00080000u              /* second target (samples AG_TEX) */
#define AG_TEX  (FB - 512u)              /* RGB8 16x16 = 768 B, last 256 B in the FB */

static int ag_noaccess(const unsigned char *p)
{
    MEMORY_BASIC_INFORMATION mbi;
    return VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_NOACCESS;
}

/* Quad over the whole 16x16 target AG_FB2, texture 0 = AG_TEX (RGB8) replaced. */
static void ag_draw_tex(ArmCpu *c)
{
    static const HwVertex quad[6] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
    };
    HwDrawState st;
    hw_list_begin();
    hw_test_state(&st, c, AG_FB2, 0u);
    st.tex[0].enabled = 1;
    st.tex[0].offset = AG_TEX;
    st.tex[0].bytes = 16u * 16u * 3u;
    st.tex[0].format = 1u;                   /* RGB8 */
    st.tex[0].width = 16u;
    st.tex[0].height = 16u;
    st.tev_src[0] = 0x00030003u;             /* Replace(Texture0) */
    hw_begin_draw(&st);
    hw_triangles(quad, 6);
    hw_publish();
}

/* One sequence; async: with second view. out: FB, AG_OUT, AG_FB2 after each
 * step (3 KB each), prot: source resp. FB still protected (async only). */
static void ag_run(ArmCpu *c, unsigned char *a, unsigned char *b, int async, uint32_t flags,
                   unsigned char *out, int *prot)
{
    static const uint32_t fl_out = 16u * 16u * 4u + 64u;
    uint32_t w[8], fw[8];
    int k;
    hw_set_guest_alias(async ? a : NULL, async ? b : NULL, async ? 0x400000u : 0u);
    for (k = 0; k < 768; k++) a[AG_TEX + k] = (unsigned char)(k * 37u + 11u);
    for (k = 0; k < 7; k++) prot[k] = 0;
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    /* 1: scene B into FB, DisplayTransfer FB -> AG_OUT (flags). */
    memset(a + FB, 0, 1024);
    memset(a + DEPTH, 0xFF, 16 * 16 * 4);
    memset(a + AG_OUT, 0xCD, fl_out);
    memset(a + AG_FB2, 0, 1024);
    gpu_run_pica_list(c, LIST, scene_b(c));
    memset(w, 0, sizeof(w));
    w[1] = FB; w[2] = AG_OUT;
    w[3] = (16u << 16) | 16u; w[4] = (16u << 16) | 16u; w[5] = flags;
    gpu_gsp_display_transfer_cmd(c, w);
    prot[0] = ag_noaccess(a + AG_OUT);
    prot[1] = ag_noaccess(a + FB);
    memcpy(out, a + AG_OUT, fl_out);              /* async: access violation */
    prot[2] = ag_noaccess(a + FB);                /* source still unread */
    /* 2: texture whose last tile row lies in the (pending) FB. */
    ag_draw_tex(c);
    prot[3] = ag_noaccess(a + FB);
    memcpy(out + 1024 + 64, a + AG_FB2, 1024);
    /* 3: FB cleared (MemoryFill 0, discards the result) and redrawn
       as in the game per field, two lists in a row (second state of the
       same entry), texture again. */
    memset(fw, 0, sizeof(fw));
    fw[1] = FB; fw[2] = 0u; fw[3] = FB + 1024u; fw[7] = 0x201u;
    gpu_gsp_memory_fill_cmd(c, fw);
    gpu_run_pica_list(c, LIST, scene_b(c));
    gpu_run_pica_list(c, LIST, scene_a(c));
    ag_draw_tex(c);
    prot[4] = ag_noaccess(a + FB);
    memcpy(out + 2048 + 64, a + AG_FB2, 1024);
    /* 4: MemoryFill 0 over the FB discards the result; the texture must
       afterwards show the fill bytes. The old guest bytes under the result
       are also 0 (step 3): hash and partial upload see no
       change, only the unregistering in pub_post forces the re-decoding. */
    gpu_gsp_memory_fill_cmd(c, fw);
    ag_draw_tex(c);
    memcpy(out + 3072 + 64, a + AG_FB2, 1024);
    memcpy(out + 4096 + 64, a + FB, 1024);
    /* 5/6: MemoryFill over start resp. end of a pending result
       (pub_trim): then fill bytes at the front resp. back, rest the result. */
    gpu_run_pica_list(c, LIST, scene_b(c));
    fw[1] = FB; fw[2] = 0x55667788u; fw[3] = FB + 512u;
    gpu_gsp_memory_fill_cmd(c, fw);
    prot[5] = ag_noaccess(a + FB + 1023);
    memcpy(out + 5120 + 64, a + FB, 1024);
    gpu_run_pica_list(c, LIST, scene_b(c));
    fw[1] = FB + 256u; fw[2] = 0x99AABBCCu; fw[3] = FB + 1024u;
    gpu_gsp_memory_fill_cmd(c, fw);
    memcpy(out + 6144 + 64, a + FB, 1024);
    /* 7 (Review 2a51b98): texture from the GPU copy, result read,
       then MemoryFill back to exactly the old guest bytes (0): hash and
       partial upload see no change, the texture must not
       keep the result. */
    fw[1] = FB; fw[2] = 0u; fw[3] = FB + 1024u;
    gpu_gsp_memory_fill_cmd(c, fw);
    gpu_run_pica_list(c, LIST, scene_b(c));
    ag_draw_tex(c);
    hw_guest_access(a + FB, 1024u, 0, "test");
    gpu_gsp_memory_fill_cmd(c, fw);
    ag_draw_tex(c);
    memcpy(out + 7168 + 64, a + AG_FB2, 1024);
    /* 8 (Review 2a51b98): truncated twice, the second fill writes the
       old bytes (0): texture rows outside the new window must show the
       fill bytes, not the GPU copy. */
    gpu_gsp_memory_fill_cmd(c, fw);
    gpu_run_pica_list(c, LIST, scene_b(c));
    ag_draw_tex(c);
    fw[1] = FB; fw[2] = 0u; fw[3] = FB + 128u;
    gpu_gsp_memory_fill_cmd(c, fw);
    ag_draw_tex(c);
    fw[1] = FB + 128u; fw[2] = 0u; fw[3] = FB + 256u;
    gpu_gsp_memory_fill_cmd(c, fw);
    prot[6] = ag_noaccess(a + FB + 1023);
    ag_draw_tex(c);
    memcpy(out + 8192 + 64, a + AG_FB2, 1024);
    hw_guest_access(a, 0x400000u, 2, "test");     /* write everything back before switching */
    hw_set_guest_alias(NULL, NULL, 0);
}

static void test_async_gpu(void)
{
    enum { SZ = 0x400000, N = 9 * 1024 + 64 };
    static const struct { uint32_t flags; const char *name; } fv[] = {
        { 0x00001000u, "RGBA8 -> RGB8" },
        { 0x00000000u, "RGBA8 -> RGBA8" },
        { 0x00001001u, "RGB8 + Flip" },
        { 0x01002000u, "RGB565, 2x1 averaging" },
        { 0x02004001u, "RGBA4, 2x2 averaging + flip" },
        { 0x00003000u, "RGB5A1" },
    };
    static unsigned char ref[N], got[N];
    HANDLE sec = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                                    0, SZ, NULL);
    unsigned char *a = NULL, *b = NULL;
    ArmCpu c2;
    int prot[7], dummy[7], i;
    char msg[200];
    if (sec != NULL) {
        a = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
        b = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
    }
    check(a != NULL && b != NULL, "GPU transfer: guest memory with second view");
    if (a == NULL || b == NULL) return;
    memset(&c2, 0, sizeof(c2));
    arm_cpu_init(&c2, a, SZ);
    for (i = 0; i < (int)(sizeof(fv) / sizeof(fv[0])); i++) {
        int t, tex_ok;
        memset(ref, 0, sizeof(ref));
        memset(got, 0, sizeof(got));
        ag_run(&c2, a, b, 0, fv[i].flags, ref, dummy);
        ag_run(&c2, a, b, 1, fv[i].flags, got, prot);
        snprintf(msg, sizeof(msg), "GPU transfer %s: target protected, source unread, "
                 "first access bit-identical", fv[i].name);
        check(prot[0] && prot[1] && prot[2] && any_nonzero(ref, 1024) &&
              memcmp(ref, got, 1024 + 64) == 0, msg);
        tex_ok = 1;
        for (t = 1; t <= 4; t++)
            if (memcmp(ref + t * 1024 + 64, got + t * 1024 + 64, 1024) != 0) tex_ok = 0;
        if (i == 0) {
            check(prot[3] && prot[4], "Texture over pending target: target stays unread");
            check(tex_ok && any_nonzero(ref + 1024 + 64, 1024) &&
                      memcmp(ref + 1024 + 64, ref + 2048 + 64, 1024) != 0 &&
                      memcmp(ref + 2048 + 64, ref + 3072 + 64, 1024) != 0,
                  "Texture over pending target: bit-identical (states, MemoryFill in between)");
        } else if (!tex_ok) {
            check(0, "Texture over pending target: bit-identical");
        }
        if (i == 0)
            check(prot[5] && memcmp(ref + 5120 + 64, got + 5120 + 64, 2048) == 0 &&
                      memcmp(ref + 5120 + 64, ref + 4096 + 64, 1024) != 0,
                  "MemoryFill over start/end of a pending target: rest stays "
                  "pending, bit-identical");
        if (i == 0) {
            check(memcmp(ref + 7168 + 64, got + 7168 + 64, 1024) == 0 &&
                      memcmp(ref + 7168 + 64, ref + 1024 + 64, 1024) != 0,
                  "Texture after read and MemoryFill onto the old bytes: bit-identical");
            check(prot[6] && memcmp(ref + 8192 + 64, got + 8192 + 64, 1024) == 0,
                  "Texture after clipping twice (old bytes): bit-identical");
        }
    }
    UnmapViewOfFile(a);
    UnmapViewOfFile(b);
    CloseHandle(sec);
}

/* --- Deferred TextureCopy (follow-up of work package 10) -------------------
 * Scene B is rendered into FB (pending) and copied by a GX TextureCopy into
 * part of a 32x32 RGBA8 texture (output gap of 2 tiles, tile row 1, tile
 * column 1, the rest a byte pattern). With a second view the copy is only
 * published: destination protected, source not read back; a draw sampling
 * the texture gets the rows from the GPU copy. Every state is compared with
 * the synchronous run (without second view): sampled image, CPU read of the
 * destination, sample after the read, CPU write, MemoryFill over all/start of
 * the pending destination, and overlaps with a pending DisplayTransfer target
 * (DisplayTransfer into a pending copy, copy into a pending DisplayTransfer,
 * copy out of a DisplayTransfer result). */
#define AT_TEX   0x000A0000u
#define AT_DST   (AT_TEX + 1u * 1024u + 1u * 256u)
#define AT_FB3   0x000A2000u
#define AT_OUT   0x000A4000u
#define AT_N     (13 * 4096)

static void at_draw_tex(ArmCpu *c)
{
    static const HwVertex quad[6] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
    };
    HwDrawState st;
    hw_list_begin();
    hw_test_state(&st, c, AT_FB3, 0u);
    st.color_width = 32;
    st.color_height = 32;
    st.viewport_half_w = 16.0f;
    st.viewport_half_h = 16.0f;
    st.tex[0].enabled = 1;
    st.tex[0].offset = AT_TEX;
    st.tex[0].bytes = 32u * 32u * 4u;
    st.tex[0].format = 0u;
    st.tex[0].width = 32u;
    st.tex[0].height = 32u;
    st.tev_src[0] = 0x00030003u;             /* Replace(Texture0) */
    hw_begin_draw(&st);
    hw_triangles(quad, 6);
    hw_publish();
}

static void at_copy(ArmCpu *c)
{
    uint32_t w[8];
    memset(w, 0, sizeof(w));
    w[1] = FB;
    w[2] = AT_DST;
    w[3] = 16u * 16u * 4u;
    w[4] = 0u;                               /* contiguous input */
    w[5] = 32u | (32u << 16);                /* 512-byte rows, 512-byte gap */
    w[6] = 8u;
    gpu_gsp_texture_copy_cmd(c, w);
}

static void at_fill(ArmCpu *c, uint32_t lo, uint32_t hi, uint32_t v)
{
    uint32_t fw[8];
    memset(fw, 0, sizeof(fw));
    fw[1] = lo; fw[2] = v; fw[3] = hi; fw[7] = 0x201u;
    gpu_gsp_memory_fill_cmd(c, fw);
}

static void at_dt(ArmCpu *c, uint32_t dst)
{
    uint32_t w[8];
    memset(w, 0, sizeof(w));
    w[1] = FB; w[2] = dst;
    w[3] = (16u << 16) | 16u; w[4] = (16u << 16) | 16u; w[5] = 0u;   /* RGBA8 -> RGBA8 */
    gpu_gsp_display_transfer_cmd(c, w);
}

/* One sequence (async: with second view); out: 4 KB per step. */
static void at_run(ArmCpu *c, unsigned char *a, unsigned char *b, int async,
                   unsigned char *out, int *prot)
{
    int k;
    hw_set_guest_alias(async ? a : NULL, async ? b : NULL, async ? 0x400000u : 0u);
    for (k = 0; k < 8; k++) prot[k] = 0;
    for (k = 0; k < 4096; k++) a[AT_TEX + k] = (unsigned char)(k * 29u + 3u);
    memset(a + AT_FB3, 0, 4096);
    memset(a + AT_OUT, 0x5A, 4096);
    memset(a + FB, 0, 1024);
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    /* 1: render, copy, sample. */
    gpu_run_pica_list(c, LIST, scene_b(c));
    at_copy(c);
    prot[0] = ag_noaccess(a + AT_DST);
    prot[1] = ag_noaccess(a + FB);
    at_draw_tex(c);
    prot[2] = ag_noaccess(a + AT_DST);
    prot[3] = ag_noaccess(a + FB);
    memcpy(out + 0 * 4096, a + AT_FB3, 4096);
    /* 1b: the next frame: new source state, the same copy again over the
       pending one (overtaken), sample. */
    at_fill(c, FB, FB + 1024u, 0u);
    gpu_run_pica_list(c, LIST, scene_a(c));
    at_copy(c);
    prot[7] = ag_noaccess(a + AT_DST);
    at_draw_tex(c);
    memcpy(out + 12 * 4096, a + AT_FB3, 4096);
    /* 2: CPU reads the destination (access violation resolves the copy). */
    memcpy(out + 1 * 4096, a + AT_TEX, 4096);
    /* 3: sample after the read. */
    at_draw_tex(c);
    memcpy(out + 2 * 4096, a + AT_FB3, 4096);
    /* 4: new state, copy again (replaces nothing pending), CPU write into it. */
    at_fill(c, FB, FB + 1024u, 0u);
    gpu_run_pica_list(c, LIST, scene_a(c));
    at_copy(c);
    prot[4] = ag_noaccess(a + AT_DST);
    a[AT_DST + 520] = 0x77;                       /* inside a gap: not written by the copy */
    a[AT_DST + 8] ^= 0xFF;                        /* inside a copied row */
    at_draw_tex(c);
    memcpy(out + 3 * 4096, a + AT_FB3, 4096);
    memcpy(out + 4 * 4096, a + AT_TEX, 4096);
    /* 5: copy, then MemoryFill over the whole destination (discarded). */
    gpu_run_pica_list(c, LIST, scene_b(c));
    at_copy(c);
    at_fill(c, AT_TEX, AT_TEX + 4096u, 0x11223344u);
    at_draw_tex(c);
    memcpy(out + 5 * 4096, a + AT_FB3, 4096);
    memcpy(out + 6 * 4096, a + AT_TEX, 4096);
    /* 6: copy, MemoryFill over its start (truncated), sample and read. */
    gpu_run_pica_list(c, LIST, scene_a(c));
    at_copy(c);
    at_fill(c, AT_TEX, AT_DST + 1024u, 0x55667788u);
    prot[5] = ag_noaccess(a + AT_DST + 1535);
    at_draw_tex(c);
    memcpy(out + 7 * 4096, a + AT_FB3, 4096);
    memcpy(out + 8 * 4096, a + AT_TEX, 4096);
    /* 7: pending DisplayTransfer into the texture, then a copy over it. */
    gpu_run_pica_list(c, LIST, scene_b(c));
    at_dt(c, AT_TEX + 2048u);
    gpu_run_pica_list(c, LIST, scene_a(c));
    at_copy(c);
    at_draw_tex(c);
    memcpy(out + 9 * 4096, a + AT_TEX, 4096);
    /* 8: pending copy, then a DisplayTransfer over it. */
    gpu_run_pica_list(c, LIST, scene_b(c));
    at_copy(c);
    gpu_run_pica_list(c, LIST, scene_a(c));
    at_dt(c, AT_TEX + 2048u);
    prot[6] = ag_noaccess(a + AT_TEX + 2048u);
    memcpy(out + 10 * 4096, a + AT_TEX, 4096);
    /* 9: copy out of a pending DisplayTransfer result (synchronous path). */
    gpu_run_pica_list(c, LIST, scene_b(c));
    at_dt(c, AT_OUT);
    {
        uint32_t w[8];
        memset(w, 0, sizeof(w));
        w[1] = AT_OUT; w[2] = AT_DST; w[3] = 1024u; w[4] = 0u; w[5] = 32u | (32u << 16);
        w[6] = 8u;
        gpu_gsp_texture_copy_cmd(c, w);
    }
    memcpy(out + 11 * 4096, a + AT_TEX, 4096);
    hw_guest_access(a, 0x400000u, 2, "test");     /* write everything back before switching */
    hw_set_guest_alias(NULL, NULL, 0);
}

static void test_async_texcopy(void)
{
    enum { SZ = 0x400000 };
    static unsigned char ref[AT_N], got[AT_N];
    HANDLE sec = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                                    0, SZ, NULL);
    unsigned char *a = NULL, *b = NULL;
    ArmCpu c2;
    int prot[8], dummy[8], k, bad = -1;
    if (sec != NULL) {
        a = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
        b = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
    }
    check(a != NULL && b != NULL, "GPU TextureCopy: guest memory with second view");
    if (a == NULL || b == NULL) return;
    memset(&c2, 0, sizeof(c2));
    arm_cpu_init(&c2, a, SZ);
    memset(ref, 0, sizeof(ref));
    memset(got, 0, sizeof(got));
    at_run(&c2, a, b, 0, ref, dummy);
    at_run(&c2, a, b, 1, got, prot);
    for (k = 0; k < AT_N / 4096 && bad < 0; k++)
        if (memcmp(ref + k * 4096, got + k * 4096, 4096) != 0) bad = k;
    if (bad >= 0) printf("     GPU TextureCopy: first deviating step %d\n", bad + 1);
    check(prot[0] && prot[1] && prot[2] && prot[3],
          "GPU TextureCopy: destination protected, source and destination unread after sampling");
    check(any_nonzero(ref, 4096) && memcmp(ref, got, 4096) == 0,
          "GPU TextureCopy: texture sample of the pending destination bit-identical");
    check(prot[7] && memcmp(ref + 12 * 4096, got + 12 * 4096, 4096) == 0 &&
              memcmp(ref + 12 * 4096, ref, 4096) != 0,
          "GPU TextureCopy: copy over a pending identical copy, sample bit-identical");
    check(memcmp(ref + 4096, got + 4096, 2 * 4096) == 0 &&
              memcmp(ref + 4096, ref + 3 * 4096, 4096) != 0,
          "GPU TextureCopy: CPU read of the destination and sample after it bit-identical");
    check(prot[4] && memcmp(ref + 3 * 4096, got + 3 * 4096, 2 * 4096) == 0,
          "GPU TextureCopy: CPU write into the pending destination bit-identical");
    check(memcmp(ref + 5 * 4096, got + 5 * 4096, 2 * 4096) == 0,
          "GPU TextureCopy: MemoryFill over the whole pending destination bit-identical");
    check(prot[5] && memcmp(ref + 7 * 4096, got + 7 * 4096, 2 * 4096) == 0,
          "GPU TextureCopy: MemoryFill over the start (truncated) bit-identical");
    check(prot[6] && memcmp(ref + 9 * 4096, got + 9 * 4096, 3 * 4096) == 0,
          "GPU TextureCopy: overlap with pending DisplayTransfer targets bit-identical");
    UnmapViewOfFile(a);
    UnmapViewOfFile(b);
    CloseHandle(sec);
}

static int tf_render(ArmCpu *c, int scale, int filt, unsigned char *guest,
                     unsigned char *hd, int hd_cap, int *w, int *h)
{
    hw_set_scale(scale);
    hw_set_texture_filter(filt);
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    tf_draw(c);
    /* Only a DisplayTransfer makes the target the screen content; from then on
       the renderer additionally draws it at internal resolution. */
    hw_display_transfer(c->mem + FB, c->mem + TF_DISP, (16u << 16) | 16u,
                        (16u << 16) | 16u, 0u, 16u * 16u * 4u);
    tf_draw(c);
    memcpy(guest, c->mem + FB, 16 * 16 * 4);
    return hd == NULL || hw_surface_read(c->mem + FB, hd, hd_cap, w, h);
}

/* Mean deviation of the alpha (0..1) from the ideal edge s + t = 8.5
 * (area fraction per output pixel, 8x8 subsamples) in the rows
 * t 1..6 of the glyph; there the staircase runs, without the rectangle edge. */
static double tf_edge_err(const unsigned char *hd, int w)
{
    double err = 0.0;
    int n = 0, px, py;
    for (py = 4; py < 28; py++) {
        for (px = 0; px < 32; px++) {
            double cov = 0.0, a;
            int i, j;
            for (j = 0; j < 8; j++)
                for (i = 0; i < 8; i++) {
                    double s = (px + (i + 0.5) / 8.0) / 4.0;
                    double t = (py + (j + 0.5) / 8.0) / 4.0;
                    if (s + t >= 8.5) cov += 1.0 / 64.0;
                }
            a = hd[((size_t)py * w + px) * 4 + 3] / 255.0;
            err += fabs(a - cov);
            n++;
        }
    }
    return err / n;
}

static void test_texture_filter(ArmCpu *c)
{
    static unsigned char g1[1024], g4n[1024], g4x[1024], g4l[1024];
    static unsigned char hdn[64 * 64 * 4], hdx[64 * 64 * 4], hdl[64 * 64 * 4];
    int s, t, w = 0, h = 0, wx = 0, hx = 0, wl = 0, hl = 0, x, y;
    int blocky = 1, mid_n = 0, mid_x = 0, mid_l = 0, green = 0, halo = 0;
    double en, ex;

    for (t = 0; t < 16; t++)
        for (s = 0; s < 16; s++)
            tf_texel(c, s, t, s >= 8 ? 0x00FF00FFu
                              : (s + t >= 8 ? 0xFFFFFFFFu : 0xFF000000u));

    hw_texture_filter_sync(1);
    tf_render(c, 1, HW_TEXFILTER_NONE, g1, NULL, 0, NULL, NULL);
    check(tf_render(c, 4, HW_TEXFILTER_NONE, g4n, hdn, (int)sizeof(hdn), &w, &h) &&
              w == 64 && h == 64,
          "Texture filter: 64x64 surface readable at scale 4");
    check(tf_render(c, 4, HW_TEXFILTER_XBRZ, g4x, hdx, (int)sizeof(hdx), &wx, &hx) &&
              wx == 64 && hx == 64,
          "Texture filter: xbrz surface readable");
    check(tf_render(c, 4, HW_TEXFILTER_LINEAR, g4l, hdl, (int)sizeof(hdl), &wl, &hl) &&
              wl == 64 && hl == 64,
          "Texture filter: linear surface readable");
    check(any_nonzero(g1, 1024) && memcmp(g1, g4n, 1024) == 0 &&
              memcmp(g1, g4x, 1024) == 0 && memcmp(g1, g4l, 1024) == 0,
          "Texture filter: guest image bit-identical (scale 1, scale 4 none/xbrz/linear)");

    for (y = 0; y < 64; y++)
        for (x = 0; x < 32; x++) {
            const unsigned char *pn = hdn + ((size_t)y * 64 + x) * 4;
            const unsigned char *pb = hdn + ((size_t)(y & ~3) * 64 + (x & ~3)) * 4;
            const unsigned char *px = hdx + ((size_t)y * 64 + x) * 4;
            const unsigned char *pl = hdl + ((size_t)y * 64 + x) * 4;
            if (memcmp(pn, pb, 4) != 0) blocky = 0;
            if (pn[3] != 0 && pn[3] != 255) mid_n++;
            if (px[3] != 0 && px[3] != 255) mid_x++;
            if (pl[3] != 0 && pl[3] != 255) mid_l++;
            /* green only possible from the neighbor (glyph white/transparent) */
            if ((int)px[1] - (int)px[2] > 8 || (int)pl[1] - (int)pl[2] > 8) green++;
            /* red fringe: visible pixel with red clearly above green/blue */
            if ((px[3] > 0 && (int)px[0] - (int)px[1] > 8) ||
                (pl[3] > 0 && (int)pl[0] - (int)pl[1] > 8)) halo++;
        }
    en = tf_edge_err(hdn, 64);
    ex = tf_edge_err(hdx, 64);
    printf("     Texture filter: intermediate alpha none=%d xbrz=%d linear=%d, "
           "edge error none=%.4f xbrz=%.4f, green=%d fringe=%d\n",
           mid_n, mid_x, mid_l, en, ex, green, halo);
    check(blocky && mid_n == 0, "Texture filter none: 4x4 blocks as before");
    check(mid_x > 0 && mid_l > 0, "Texture filter: smooth edge (intermediate values) with xbrz/linear");
    check(ex < 0.5 * en, "Texture filter xbrz: edge closer to the straight line than the staircase");
    check(green == 0, "Texture filter: no bleeding from the neighbor in the atlas");
    check(halo == 0, "Texture filter: no color fringe from transparent texels");
    /* If the game requires linear magnification, the texture appears natively
       but 1:1 (font), the chosen filter still applies. */
    {
        static unsigned char gm[1024], hdm[64 * 64 * 4];
        int wm = 0, hm = 0;
        g_tf_mag = 1u;
        tf_render(c, 4, HW_TEXFILTER_XBRZ, gm, hdm, (int)sizeof(hdm), &wm, &hm);
        g_tf_mag = 0u;
        check(memcmp(gm, g1, 1024) == 0 && memcmp(hdm, hdx, sizeof(hdm)) == 0,
              "Texture filter: game linear filter at native 1:1 -> xbrz as selected");
    }
    hw_set_texture_filter(HW_TEXFILTER_NONE);
    hw_set_scale(1);
}

/* --- TextureCopy out of a render target at internal resolution -------------
 * Like the location change on the map: a 16x16 RGBA8 screen target (red
 * triangle with a diagonal edge) is copied by a GX TextureCopy into a 32x32
 * RGBA8 texture (output gap of 2 tiles, destination at tile row 1, tile
 * column 1, the rest of the texture opaque blue); a second 32x32 screen target
 * samples the texture 1:1. Expected:
 *   - guest images bit-identical for scale 1 and 4,
 *   - scale 4: the copied area in the second surface is exactly the scaled
 *     first surface (hd2(X, Y) = hd1(X - 32, Y - 32), same orientation as the
 *     native images), i.e. not 4x4 blocks; outside it the native texture
 *     enlarged (blue),
 *   - scale 4 with a CPU write into the copied bytes before the draw: the
 *     second surface is the native guest image enlarged (4x4 blocks), the
 *     scaled copy is no longer used. */
#define TC_FB2   0x00060000u
#define TC_TEX   0x00062000u
#define TC_DST   (TC_TEX + 1u * 1024u + 1u * 256u)
#define TC_DISP  0x00310000u
#define TC_DISP2 0x00318000u
static int g_tc_async;                   /* publish instead of synchronous write-back */

static void tc_finish(void)
{
    if (g_tc_async) hw_publish();
    else hw_flush_to_guest();
}

static void tc_draw_src(ArmCpu *c)
{
    static const HwVertex tri[3] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
        {{-1.0f,  0.7f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0, 0}, {0, 0}, {0, 0}}},
    };
    HwDrawState st;
    hw_invalidate_guest();
    memset(c->mem + FB, 0, 16 * 16 * 4);
    hw_test_state(&st, c, FB, 0xFF0000FFu);
    hw_begin_draw(&st);
    hw_triangles(tri, 3);
    tc_finish();
}

static void tc_draw_dst(ArmCpu *c)
{
    static const HwVertex quad[6] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
    };
    HwDrawState st;
    hw_invalidate_guest();
    memset(c->mem + TC_FB2, 0, 32 * 32 * 4);
    hw_test_state(&st, c, TC_FB2, 0u);
    st.color_width = 32;
    st.color_height = 32;
    st.viewport_half_w = 16.0f;
    st.viewport_half_h = 16.0f;
    st.tex[0].enabled = 1;
    st.tex[0].offset = TC_TEX;
    st.tex[0].bytes = 32u * 32u * 4u;
    st.tex[0].format = 0u;
    st.tex[0].width = 32u;
    st.tex[0].height = 32u;
    st.tex[0].wrap_s = 0u;
    st.tex[0].wrap_t = 0u;
    st.tev_src[0] = 0x00030003u;             /* Replace(Texture0) */
    hw_begin_draw(&st);
    hw_triangles(quad, 6);
    tc_finish();
}

/* Guest pixel (x, D3D row yd) of an RGBA8 target of width w/height h as R,G,B,A. */
static void tc_guest_px(const ArmCpu *c, uint32_t base, int w, int h, int x, int yd,
                        unsigned char out[4])
{
    int m = h - 1 - yd;
    const unsigned char *p = c->mem + base + morton_off(x, m, 4u) + (uint32_t)(m & ~7) * (uint32_t)w * 4u;
    out[0] = p[3]; out[1] = p[2]; out[2] = p[1]; out[3] = p[0];
}

static void tc_run(ArmCpu *c, int scale, int cpu_write, unsigned char *guest2,
                   unsigned char *hd1, unsigned char *hd2, int *ok1, int *ok2)
{
    uint32_t w[8];
    int i, w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    hw_set_scale(scale);
    gpu_pica_reset();
    gpu_pica_set_render_hw(1);
    for (i = 0; i < 32 * 32; i++) {                  /* opaque blue (A, B, G, R) */
        unsigned char *p = c->mem + TC_TEX + (uint32_t)i * 4u;
        p[0] = 0xFF; p[1] = 0xFF; p[2] = 0x00; p[3] = 0x00;
    }
    hw_list_begin();
    tc_draw_src(c);
    /* Screen source from now on (rendered at internal resolution as well). */
    hw_display_transfer(c->mem + FB, c->mem + TC_DISP, (16u << 16) | 16u,
                        (16u << 16) | 16u, 0u, 16u * 16u * 4u);
    tc_draw_src(c);
    memset(w, 0, sizeof(w));
    w[1] = FB;
    w[2] = TC_DST;
    w[3] = 16u * 16u * 4u;                           /* two source tile rows */
    w[4] = 0u;                                       /* contiguous input */
    w[5] = 32u | (32u << 16);                        /* 512-byte rows, 512-byte gap */
    w[6] = 8u;                                       /* TextureCopy */
    gpu_gsp_texture_copy_cmd(c, w);
    tc_draw_dst(c);
    hw_display_transfer(c->mem + TC_FB2, c->mem + TC_DISP2, (32u << 16) | 32u,
                        (32u << 16) | 32u, 0u, 32u * 32u * 4u);
    if (cpu_write) {
        /* CPU changes one copied texel (green) between the lists. */
        unsigned char *p = c->mem + TC_DST + 4u * 64u + 8u;
        p[0] = 0xFF; p[1] = 0x00; p[2] = 0xFF; p[3] = 0x00;
        hw_list_begin();
    }
    tc_draw_dst(c);
    memcpy(guest2, c->mem + TC_FB2, 32 * 32 * 4);
    *ok1 = hd1 == NULL || (hw_surface_read(c->mem + FB, hd1, 64 * 64 * 4, &w1, &h1) &&
                           w1 == 16 * scale && h1 == 16 * scale);
    *ok2 = hd2 == NULL || (hw_surface_read(c->mem + TC_FB2, hd2, 128 * 128 * 4, &w2, &h2) &&
                           w2 == 32 * scale && h2 == 32 * scale);
}

static void test_texture_copy_scaled(ArmCpu *c)
{
    static unsigned char g1[4096], g4[4096], g1w[4096], g4w[4096];
    static unsigned char hd1[64 * 64 * 4], hd2[128 * 128 * 4], hd2w[128 * 128 * 4];
    int ok1 = 0, ok2 = 0, ok1w = 0, ok2w = 0, x, y;
    int same = 1, fine = 0, blue = 1, src_fine = 0, blocky_w = 1, native_w = 1, green = 0;

    tc_run(c, 1, 0, g1, NULL, NULL, &ok1, &ok2);
    tc_run(c, 4, 0, g4, hd1, hd2, &ok1, &ok2);
    tc_run(c, 1, 1, g1w, NULL, NULL, &ok1w, &ok2w);
    tc_run(c, 4, 1, g4w, NULL, hd2w, &ok1w, &ok2w);
    hw_set_scale(1);
    check(ok1 && ok2 && ok2w, "TextureCopy scaled: surfaces readable at scale 4");
    check(any_nonzero(g1, 4096) && memcmp(g1, g4, 4096) == 0 && memcmp(g1w, g4w, 4096) == 0 &&
              memcmp(g1, g1w, 4096) != 0,
          "TextureCopy scaled: guest image bit-identical (scale 1/4, with/without CPU write)");
    for (y = 0; y < 128; y++)
        for (x = 0; x < 128; x++) {
            const unsigned char *p = hd2 + ((size_t)y * 128 + x) * 4;
            const unsigned char *b = hd2 + ((size_t)(y & ~3) * 128 + (x & ~3)) * 4;
            if (x >= 32 && x < 96 && y >= 32 && y < 96) {
                const unsigned char *q = hd1 + ((size_t)(y - 32) * 64 + (x - 32)) * 4;
                if (memcmp(p, q, 4) != 0) same = 0;
                if (memcmp(p, b, 4) != 0) fine++;
            } else if (!(p[0] == 0 && p[1] == 0 && p[2] == 255 && p[3] == 255)) {
                blue = 0;
            }
        }
    for (y = 0; y < 64; y++)
        for (x = 0; x < 64; x++)
            if (memcmp(hd1 + ((size_t)y * 64 + x) * 4,
                       hd1 + ((size_t)(y & ~3) * 64 + (x & ~3)) * 4, 4) != 0)
                src_fine++;
    for (y = 0; y < 128; y++)
        for (x = 0; x < 128; x++) {
            unsigned char n[4];
            const unsigned char *p = hd2w + ((size_t)y * 128 + x) * 4;
            tc_guest_px(c, TC_FB2, 32, 32, x / 4, y / 4, n);
            if (memcmp(p, hd2w + ((size_t)(y & ~3) * 128 + (x & ~3)) * 4, 4) != 0) blocky_w = 0;
            if (memcmp(p, n, 4) != 0) native_w = 0;
            if (p[0] == 0 && p[1] == 255 && p[2] == 0) green++;
        }
    printf("     TextureCopy scaled: source edge pixels %d, copied area non-block pixels %d, "
           "green after CPU write %d\n", src_fine, fine, green);
    check(src_fine > 0 && fine > 0 && same,
          "TextureCopy scaled: texture samples the scaled copy (copied area = hd1)");
    check(blue, "TextureCopy scaled: rest of the texture native, enlarged");
    check(blocky_w && native_w && green == 16,
          "TextureCopy scaled: after a CPU write the guest-memory texture is used");
}

/* The same with a second view of the guest memory: the TextureCopy is deferred
 * (source and destination stay pending, the texture rows come from the GPU
 * copy); the scaled copy must be used all the same, guest image identical. */
static void test_texture_copy_scaled_async(void)
{
    enum { SZ = 0x400000 };
    static unsigned char g1[4096], g4[4096];
    static unsigned char hd1[64 * 64 * 4], hd2[128 * 128 * 4];
    HANDLE sec = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                                    0, SZ, NULL);
    unsigned char *a = NULL, *b = NULL;
    ArmCpu c2;
    int ok1 = 0, ok2 = 0, x, y, same = 1, fine = 0, prot = 0;
    if (sec != NULL) {
        a = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
        b = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, SZ);
    }
    if (a == NULL || b == NULL) {
        check(0, "TextureCopy scaled (deferred): guest memory with second view");
        return;
    }
    memset(&c2, 0, sizeof(c2));
    arm_cpu_init(&c2, a, SZ);
    tc_run(&c2, 1, 0, g1, NULL, NULL, &ok1, &ok2);
    hw_set_guest_alias(a, b, SZ);
    g_tc_async = 1;
    tc_run(&c2, 4, 0, g4, hd1, hd2, &ok1, &ok2);
    g_tc_async = 0;
    /* tc_run read the second target (guest2) at the end; the copy itself is still
       pending unless something needed its bytes. */
    prot = ag_noaccess(a + TC_DST);
    hw_guest_access(a, SZ, 2, "test");
    hw_set_guest_alias(NULL, NULL, 0);
    hw_set_scale(1);
    for (y = 32; y < 96; y++)
        for (x = 32; x < 96; x++) {
            const unsigned char *p = hd2 + ((size_t)y * 128 + x) * 4;
            if (memcmp(p, hd1 + ((size_t)(y - 32) * 64 + (x - 32)) * 4, 4) != 0) same = 0;
            if (memcmp(p, hd2 + ((size_t)(y & ~3) * 128 + (x & ~3)) * 4, 4) != 0) fine++;
        }
    check(ok1 && ok2 && prot && fine > 0 && same && memcmp(g1, g4, 4096) == 0,
          "TextureCopy scaled (deferred): copy stays pending, scaled copy used, guest identical");
    UnmapViewOfFile(a);
    UnmapViewOfFile(b);
    CloseHandle(sec);
}

int main(int argc, char **argv) {
    static unsigned char mem[0x400000];   /* Scene X2: 240x400 target from 0x200000 */
    ArmCpu c;
    int i;

    memset(&c, 0, sizeof(c));
    memset(mem, 0, sizeof(mem));
    arm_cpu_init(&c, mem, sizeof(mem));
    gpu_pica_set_raster_threads(0);

    if (!hw_init(argc > 1 && strcmp(argv[1], "--warp") == 0 ? "warp" : NULL)) {
        printf("FAIL D3D11 device could not be created\n");
        return 1;
    }
    printf("D3D11 driver: %s\n", hw_driver_name());
    test_cov_spans();

    /* Reference run software, then hardware; scenes cover viewport,
       constant/vertex-colored triangles, depth test, RGB565 and scissor. */
    scene_case(&c, "Scene A: constant red, RGBA8", scene_a, 0u, 0, 16, 16, 8);
    scene_case(&c, "Scene B: vertex colors, RGBA8", scene_b, 0u, 0, 16, 16, 12);
    scene_case(&c, "Scene C: depth test, RGBA8", scene_c, 0u, 0, 16, 16, 12);
    scene_case(&c, "Scene D: constant green, RGB565", scene_d, 3u, 0, 16, 16, 8);
    scene_case(&c, "Scene E: scissor include, RGBA8", scene_e, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene F: texture RGBA8 modulate, RGBA8", scene_f, 0u, 0, 16, 16, 32);
    scene_case(&c, "Scene G: two textures Dot3, RGBA8", scene_g, 0u, 0, 16, 16, 32);
    scene_case(&c, "Scene H: ClampToBorder + alpha test, RGBA8", scene_h, 0u, 0, 16, 16, 48);
    scene_case(&c, "Scene I: I8 texture, RGBA8", scene_i, 0u, 0, 16, 16, 32);
    scene_case(&c, "Scene J: alpha blending, RGBA8", scene_j, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene K: LogicOp Xor, RGBA8", scene_k, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene L: color mask R+A, RGBA8", scene_l, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene M: stencil equal, D24S8", scene_m, 0u, 3, 16, 16, 16);
    scene_case(&c, "Scene N: fog, RGBA8", scene_n, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene O: min + constant color blend", scene_o, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene P: texture change within a list", scene_p, 0u, 0, 16, 16, 32);
    scene_case(&c, "Scene Q: depth loaded from the guest", scene_q, 0u, 0, 16, 16, 16);
    scene_case(&c, "Scene R: depth target without writing", scene_r, 0u, 2, 16, 16, 16);
    scene_case(&c, "Scene PJ: Projection2D (u/v / tc0_w)", scene_proj, 0u, 0, 16, 16, 0);

    /* M9 image comparison: exact, without edge budget. */
    g_tol = 0;
    scene_case(&c, "Scene X0: 3 alpha blend layers, PICA integer rounding",
               scene_x0, 0u, 0, 16, 16, 0);
    scene_case(&c, "Scene X1: edges on half pixels (1/16 snapping)",
               scene_x1, 0u, 0, 16, 16, 0);
    g_tol = 1;
    {
        /* Scene X2: exact texel boundaries. Mathematically each
           pixel center hits u*w = 2x+1 resp. v*h = 2y+1; the software path lies with
           float32 barycentrics per triangle sometimes on k, sometimes on k - ulp
           (measured: in one of the two triangles the row is offset by one
           and is therefore no reference here. It is checked that
           the hardware path picks the same, exact choice in both triangles
           (before the fix: columns 2x instead of 2x+1 = whole plane offset). */
        static unsigned char swb[240 * 400 * 4], hwb[240 * 400 * 4];
        int x, y, k, bad_hw = 0, off_sw = 0;
        char msg[200];
        for (k = 0; k < 2; k++) {
            uint32_t size;
            gpu_pica_reset();
            gpu_pica_set_render_hw(k);
            memset(c.mem + X2_FB, 0, sizeof(swb));
            size = scene_x2(&c);
            gpu_run_pica_list(&c, LIST, size);
            memcpy(k ? hwb : swb, c.mem + X2_FB, sizeof(swb));
        }
        for (y = 0; y < 400; y++) {
            for (x = 0; x < 240; x++) {
                uint32_t o = morton_off(x, y, 4u) + (uint32_t)(y & ~7) * 240u * 4u;
                /* Column s = u*w = 2x + 1; texture rows lie from the top
                   in memory: row 1023 - (224 + 2y' + 1) with the row y' counted from
                   the bottom, y' = 399 - y, gives 2y. */
                int want = x2_texel(2 * x + 1, 2 * y);
                if (hwb[o + 3] != want) bad_hw++;
                if (swb[o + 3] != want) off_sw++;
            }
        }
        printf("     Scene X2: HW %d/96000 pixels deviating from the exact texel, "
               "SW %d/96000 (float noise at the boundary)\n", bad_hw, off_sw);
        snprintf(msg, sizeof(msg), "Scene X2: 2:1 downscale, pixel center on "
                 "texel boundary: D3D11 (%s) picks the exact texel everywhere", hw_driver_name());
        check(bad_hw == 0, msg);
    }

    /* Fragment lighting on the GPU against p_compute_fragments (software):
       tolerance 2 LSB per channel (reason at g_tol), budget for
       larger deviations 8 of 1024 pixels. */
    g_tol = 2;
    scene_case(&c, "Scene L0: lighting figure (TEV 0x03210321, D16, cfg1 FF7FFFFF)",
               scene_lit0, 0u, 0, 32, 32, 8);
    scene_case(&c, "Scene L1: lighting D0/D1/RR/RG/RB, 2 lights, distance",
               scene_lit1, 0u, 0, 32, 32, 8);
    scene_case(&c, "Scene L2: lighting spot + Fresnel alpha, two-sided",
               scene_lit2, 0u, 0, 32, 32, 8);
    scene_case(&c, "Scene L3: lighting normal map + shadow",
               scene_lit3, 0u, 0, 32, 32, 8);
    scene_case(&c, "Scene L4: lighting tangent map + CP (config 8)",
               scene_lit4, 0u, 0, 32, 32, 8);
    /* Shader blending (Alpha Max with DstAlpha) over two
       overlapping grids: the triangles are batched, but a batch may
       not contain any pixel twice (snapshot per batch). */
    scene_case(&c, "Scene L5: lighting + blend Max/DstAlpha, overlap",
               scene_lit5, 0u, 0, 32, 32, 8);
    g_tol = 1;
    /* Deep overlap: each full-screen triangle reads the result of all
       previous ones (one batch per overlap, snapshot per batch). */
    {
        /* Many D3D draws in one list: the commands go early to the GPU every 32 draws
           (ID3D11DeviceContext::Flush); the image must nevertheless
           match the software path. */
        unsigned long long b0, s0, b1, s1;
        char msg[160];
        hw_submit_stats(&b0, &s0);
        scene_case(&c, "Scene S: shader blending, 42 full-screen triangles + quadrants",
                   scene_s, 0u, 0, 32, 32, 16);
        hw_submit_stats(&b1, &s1);
        snprintf(msg, sizeof(msg), "Scene S: %llu D3D draws, %llu early handoffs to the GPU",
                 b1 - b0, s1 - s0);
        check(b1 - b0 >= 32u && s1 - s0 >= 1u, msg);
    }
    /* D16 depth of the figure scene: both bytes as p_depth_set. */
    {
        static unsigned char col[32 * 32 * 4], sd[32 * 32 * 2], hd[32 * 32 * 2];
        int k, diff = 0, maxd = 0, written = 0;
        render(&c, scene_lit0, 0, col, sizeof(col), 0u, 0, 32, 32);
        memcpy(sd, c.mem + DEPTH, sizeof(sd));
        render(&c, scene_lit0, 1, col, sizeof(col), 0u, 0, 32, 32);
        memcpy(hd, c.mem + DEPTH, sizeof(hd));
        for (k = 0; k < 32 * 32; k++) {
            int zs = sd[2 * k] | (sd[2 * k + 1] << 8);
            int zh = hd[2 * k] | (hd[2 * k + 1] << 8);
            int d = zs > zh ? zs - zh : zh - zs;
            if (zs != 0xFFFF) written++;
            if (d > 1) diff++;
            if (d > maxd) maxd = d;
        }
        printf("     D16 depth L0: %d values written, %d deviate by > 1 (max %d)\n",
               written, diff, maxd);
        check(written > 0 && diff <= 24, "D16 depth hardware like software (2 bytes)");
    }

    /* Stencil bytes must be written as in the software path. */
    {
        static unsigned char sd[16 * 16 * 4], hd[16 * 16 * 4], col[16 * 16 * 4];
        int diff = 0, k;
        render(&c, scene_m, 0, col, sizeof(col), 0u, 3, 16, 16);
        memcpy(sd, c.mem + DEPTH, sizeof(sd));
        render(&c, scene_m, 1, col, sizeof(col), 0u, 3, 16, 16);
        memcpy(hd, c.mem + DEPTH, sizeof(hd));
        for (k = 0; k < 16 * 16 * 4; k += 4)
            if (sd[k + 3] != hd[k + 3]) diff++;
        printf("     Stencil bytes: %d deviations software/hardware\n", diff);
        check(diff == 0, "Stencil write-back identical to the software path");
    }

    /* Depth buffer must be written after the hardware draw. */
    {
        unsigned char swd[16 * 16 * 4], hwd[16 * 16 * 4];
        int nz_sw = 0, nz_hw = 0, k;
        render(&c, scene_c, 0, swd, 16 * 16 * 4, 0u, 0, 16, 16);
        memcpy(swd, c.mem + DEPTH, sizeof(swd));
        render(&c, scene_c, 1, hwd, 16 * 16 * 4, 0u, 0, 16, 16);
        memcpy(hwd, c.mem + DEPTH, sizeof(hwd));
        for (k = 0; k < 16 * 16 * 4; k++) {
            if (swd[k] != 0xFF) nz_sw++;
            if (hwd[k] != 0xFF) nz_hw++;
        }
        printf("     Depth buffer: software %d bytes written, hardware %d\n",
               nz_sw, nz_hw);
        check(nz_hw > 0, "Hardware path writes the depth buffer back");
    }

    /* --- Review cases: target creation, invalidation, readback, cache ---- */
    {
        HwDrawState st, bad;
        unsigned long long d0 = 0, f0 = 0, d1 = 0, f1 = 0;
        unsigned long long u0, u1, g0, g1, dw0, dw1;
        uint32_t fw[8];
        int size;
        static unsigned char before[16 * 16 * 4];

        /* (1) create_targets fails (width 0): no state may
           remain, hw_flush_to_guest must not point to NULL. */
        hw_test_state(&bad, &c, FB, 0xFF0000FFu);
        bad.color_width = 0u;
        check(hw_begin_draw(&bad) == 0, "create_targets error is reported");
        check(hw_flush_to_guest() == 0, "Flush after a failed target is safe");

        /* (2a) Before a GX operation, pending HW results must be written into
           guest VRAM. */
        memset(c.mem + FB, 0, 16 * 16 * 4);
        memset(c.mem + FILL, 0, 0x200);
        hw_test_state(&st, &c, FB, 0xFF0000FFu);
        check(hw_begin_draw(&st) != 0, "HW target for direct draw");
        hw_triangles(g_hw_tri, 3);
        memset(fw, 0, sizeof(fw));
        fw[1] = FILL; fw[2] = 0x11223344u; fw[3] = FILL + 0x100u; fw[7] = 0x101u;
        gpu_gsp_memory_fill_cmd(&c, fw);
        check(any_nonzero(c.mem + FB, 16 * 16 * 4),
              "GX MemoryFill secures previously pending HW results");
        check(c.mem[FILL] == 0x44u && c.mem[FILL + 1] == 0x33u,
              "GX MemoryFill then writes the guest buffer");

        /* (2b) If the guest itself wrote, the outdated GPU state must not be
           written back (CPU/Y2R write access). */
        memset(c.mem + FB, 0, 16 * 16 * 4);
        check(hw_begin_draw(&st) != 0, "HW target bound again");
        hw_triangles(g_hw_tri, 3);
        memset(c.mem + FB, 0x5A, 16 * 16 * 4);
        hw_invalidate_guest();
        check(hw_flush_to_guest() == 0, "no readback after guest write access");
        check(c.mem[FB] == 0x5Au && c.mem[FB + 100] == 0x5Au,
              "guest write access stays unchanged");

        /* (5) HW write-back increases the texture generation. */
        g0 = gpu_pica_tex_generation();
        check(hw_begin_draw(&st) != 0, "HW target for generation test");
        hw_triangles(g_hw_tri, 3);
        hw_flush_to_guest();
        g1 = gpu_pica_tex_generation();
        check(g1 > g0, "HW write-back increases the texture generation");

        /* (6) Two draws in one list: exactly one readback at the end of the list
           (no full GPU->CPU transfer per draw). */
        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        size = (int)scene_p(&c);
        hw_stats(&d0, &f0);
        u0 = hw_texture_uploads();
        gpu_run_pica_list(&c, LIST, (uint32_t)size);
        hw_stats(&d1, &f1);
        u1 = hw_texture_uploads();
        check(d1 - d0 >= 2, "Scene P runs two draws");
        check(f1 - f0 <= 1, "at most one readback per command list");
        check(u1 - u0 <= 2, "Texture cache decodes at most one new texture per draw");
        /* (3b) Without depth/stencil writes the guest depth target stays
           untouched (no D24 round trip, no readback). */
        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        size = (int)scene_r(&c);
        memcpy(before, c.mem + DEPTH, sizeof(before));
        dw0 = hw_depth_writes();
        gpu_run_pica_list(&c, LIST, (uint32_t)size);
        dw1 = hw_depth_writes();
        check(dw1 == dw0, "no depth readback without depth writing");
        check(memcmp(before, c.mem + DEPTH, sizeof(before)) == 0,
              "D24 guest buffer stays unchanged without depth writing");
    }


    /* (E2) CPU write access of the guest CPU between two command lists:
       the second HW draw must reload the target from the guest, otherwise
       the flush overwrites the CPU value with the old D3D state. */
    {
        uint32_t size, offl, offr;
        offl = morton_off(2, 7, 4u);
        offr = morton_off(12, 7, 4u);
        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        size = scene_half(&c, 0);
        gpu_run_pica_list(&c, LIST, size);
        memset(c.mem + FB, 0x5A, 16 * 16 * 4);
        size = scene_half(&c, 1);
        gpu_run_pica_list(&c, LIST, size);
        check(c.mem[FB + offl] == 0x5A && c.mem[FB + offl + 1] == 0x5A &&
              c.mem[FB + offl + 2] == 0x5A && c.mem[FB + offl + 3] == 0x5A,
              "CPU write access between two lists is preserved");
        check(c.mem[FB + offr + 3] == 0x10,
              "second list draws into the newly loaded target");
    }

    /* (E5) Texture changes between two command lists: the second draw
       must sample the new guest bytes. The byte hash runs once per list
       per texture, a warm-up cache must not swallow the change. */
    {
        static unsigned char hwb[16 * 16 * 4], swb[16 * 16 * 4];
        uint32_t sz;
        int bad, one, edge, first;

        /* Hardware: list 1 with seed 1, then change the guest texture to seed 2. */
        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        sz = scene_f(&c);
        gpu_run_pica_list(&c, LIST, sz);
        fill_tex_rgba8(&c, TEX0, 2);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        sz = scene_tex_cmd(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(hwb, c.mem + FB, sizeof(hwb));

        /* Software reference with exactly these guest bytes. */
        gpu_pica_reset();
        gpu_pica_set_render_hw(0);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        fill_tex_rgba8(&c, TEX0, 2);
        sz = scene_tex_cmd(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(swb, c.mem + FB, sizeof(swb));

        bad = compare_pixels(swb, hwb, (int)sizeof(swb), 4, &one, &edge, &first);
        if (bad > 0)
            printf("     Texture change: %d pixels >1 LSB (first %d), %d edge pixels\n",
                   bad, first, edge);
        check(bad <= 32, "Texture content between two lists is resampled");
    }

    /* (E6) Partial upload: 8x32 texture (4 tile rows), between two lists
       changes only tile row 2. The upload may only replace this row;
       the image must match the software reference with the new guest bytes
       (old and new rows). */
    {
        static unsigned char hwb[8 * 32 * 4], swb[8 * 32 * 4];
        unsigned long long p0 = hw_texture_partial_uploads();
        uint32_t sz;
        int bad, one, edge, first, r;

        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        for (r = 0; r < 4; r++) fill_tex_rgba8(&c, TEX0 + (uint32_t)r * 256u, 4 + r);
        memset(c.mem + FB, 0, 8 * 32 * 4);
        sz = scene_tex_tall(&c);
        gpu_run_pica_list(&c, LIST, sz);
        fill_tex_rgba8(&c, TEX0 + 2u * 256u, 1);
        memset(c.mem + FB, 0, 8 * 32 * 4);
        sz = scene_tex_tall(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(hwb, c.mem + FB, sizeof(hwb));

        gpu_pica_reset();
        gpu_pica_set_render_hw(0);
        memset(c.mem + FB, 0, 8 * 32 * 4);
        sz = scene_tex_tall(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(swb, c.mem + FB, sizeof(swb));

        bad = compare_pixels(swb, hwb, (int)sizeof(swb), 4, &one, &edge, &first);
        if (bad > 0)
            printf("     Partial upload: %d pixels >1 LSB (first %d), %d edge pixels\n",
                   bad, first, edge);
        check(any_nonzero(swb, (int)sizeof(swb)) && bad == 0,
              "Partial upload: changed tile row new, others as before");
        check(hw_texture_partial_uploads() == p0 + 1u,
              "Partial upload: exactly one box upload for the one changed tile row");
    }

    /* (E7) RGBA8 direct decoder and row ranges against gpu_pica_decode_texel
       for all 14 formats with random bytes. */
    {
        static unsigned char srcb[32 * 32 * 4], ref[32 * 32 * 4], got[32 * 32 * 4];
        unsigned seed = 777u;
        int fmt, i, bad = 0;
        for (i = 0; i < (int)sizeof(srcb); i++) {
            seed = seed * 1103515245u + 12345u;
            srcb[i] = (unsigned char)(seed >> 16);
        }
        for (fmt = 0; fmt < 14; fmt++) {
            uint32_t ts = gpu_pica_tex_tile_size((uint32_t)fmt), tx, ty, k;
            for (ty = 0; ty < 4u; ty++)
                for (tx = 0; tx < 4u; tx++)
                    for (k = 0; k < 64u; k++) {
                        unsigned char px[4];
                        gpu_pica_decode_texel(srcb + (ty * 4u + tx) * ts, (uint32_t)fmt,
                                              k & 7u, k >> 3, px);
                        memcpy(ref + (((ty * 8u + (k >> 3)) * 32u) + tx * 8u + (k & 7u)) * 4u,
                               px, 4);
                    }
            hw_tex_decode_rows(srcb, (uint32_t)fmt, 32u, 0u, 4u, got);
            if (memcmp(ref, got, sizeof(ref)) != 0) bad++;
            /* only tile rows 1..2: must yield rows 8..23 of the reference */
            memset(got, 0, sizeof(got));
            hw_tex_decode_rows(srcb, (uint32_t)fmt, 32u, 1u, 3u, got);
            if (memcmp(ref + 8u * 32u * 4u, got, 16u * 32u * 4u) != 0) bad++;
        }
        check(bad == 0, "Texture decoder (RGBA8 direct, row ranges) == gpu_pica_decode_texel");
    }

    /* (E3) D24 via D32_FLOAT: loading and writing back without a draw must
       be bit-identical (no 1-LSB drift through the float detour). */
    {
        HwDrawState st;
        static unsigned char d0[16 * 16 * 4], d1[16 * 16 * 4];
        int x, y;
        for (y = 0; y < 16; y++) {
            int yp = 15 - y;
            for (x = 0; x < 16; x++) {
                uint32_t off = morton_off(x, yp, 3u) +
                               (uint32_t)(yp & ~7) * 16u * 3u;
                uint32_t z = ((uint32_t)(x * 16 + y) * 2654435761u) & 0xFFFFFFu;
                unsigned char *p = c.mem + ((DEPTH + off) & 0x1FFFFFFFu);
                if (x == 0 && y == 0) z = 0xFFFFFFu;
                if (x == 1 && y == 0) z = 0x000001u;
                p[0] = (unsigned char)(z & 0xFFu);
                p[1] = (unsigned char)((z >> 8) & 0xFFu);
                p[2] = (unsigned char)((z >> 16) & 0xFFu);
            }
        }
        memcpy(d0, c.mem + DEPTH, 16 * 16 * 3);
        hw_test_state(&st, &c, FB, 0xFF0000FFu);
        st.depth_mem = c.mem + DEPTH;
        st.depth_size = (uint32_t)c.mem_size - DEPTH;
        st.depth_format = 2u;              /* D24 */
        st.depth_test = 0;
        st.depth_write = 1;
        check(hw_begin_draw(&st) != 0, "D24 target for bit accuracy");
        hw_triangles(g_hw_off, 3);         /* sets depth_dirty, no pixel */
        hw_flush_to_guest();
        memcpy(d1, c.mem + DEPTH, 16 * 16 * 3);
        check(memcmp(d0, d1, 16 * 16 * 3) == 0,
              "D24 load+write back bit-identical (without draw)");
    }

    /* (E1) Render-to-texture: the first draw after a target change must
       re-upload the texture just rendered. hw_begin_draw therefore reads the
       texture generation only AFTER the flush of the old target; without the
       fix this draw samples the old cache state (here: null instead of color). */
    {
        HwDrawState st;
        static const HwVertex quad[6] = {
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
        };
        HwDrawState stc, stb;
        int i;

        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        memset(c.mem + RTTDST, 0, 16 * 16 * 4);

        hw_test_state(&st, &c, FB, 0u);
        st.tex[0].enabled = 1;
        st.tex[0].offset = FB;
        st.tex[0].bytes = 16u * 16u * 4u;
        st.tex[0].format = 0u;
        st.tex[0].width = 16u;
        st.tex[0].height = 16u;
        st.tex[0].wrap_s = 2u;
        st.tex[0].wrap_t = 2u;
        st.tex[0].type = 0u;
        st.tev_src[0] = 0x00030003u;         /* Replace(Texture0) */
        st.tev_ops[0] = 0u;
        check(hw_begin_draw(&st) != 0, "RTT: texture target bound");
        hw_triangles(quad, 6);               /* cache slot with null content */

        stc = st;
        stc.tev_src[0] = 0x000E000Eu;        /* Replace(Constant) */
        stc.tev_cst[0] = 0x80402010u;
        check(hw_begin_draw(&stc) != 0, "RTT: constant color into the target");
        hw_triangles(quad, 6);

        stb = st;
        stb.color_mem = c.mem + RTTDST;
        stb.color_size = (uint32_t)c.mem_size - RTTDST;
        check(hw_begin_draw(&stb) != 0, "RTT: target change after rendering");
        hw_triangles(quad, 6);
        hw_flush_to_guest();
        i = (int)morton_off(8, 7, 4u);
        {
            const unsigned char *px = c.mem + RTTDST + i;
            printf("     RTT pixel: %02X%02X%02X%02X (expected 80402010)\n",
                   px[0], px[1], px[2], px[3]);
            check(px[0] == 0x80u && px[1] == 0x40u && px[2] == 0x20u &&
                  px[3] == 0x10u,
                  "Render-to-texture samples the target just rendered");
        }
    }

    /* (R6) Generation per cache entry: in one command list a draw samples
       texture A, then renders into A; after the target change (flush,
       Generation+1) one draw binds only B, then A again. With a
       global "generation seen" marker the B draw has consumed the new
       generation and A is sampled with old content. */
    {
        static const HwVertex quad[6] = {
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
        };
        HwDrawState sa, sr, sb;
        const unsigned char *px;

        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        memset(c.mem + RTTDST, 0, 16 * 16 * 4);
        fill_tex_rgba8(&c, TEX1, 2);

        hw_test_state(&sa, &c, FB, 0u);
        sa.tex[0].enabled = 1;
        sa.tex[0].offset = RTTDST;           /* A */
        sa.tex[0].bytes = 16u * 16u * 4u;
        sa.tex[0].format = 0u;
        sa.tex[0].width = 16u;
        sa.tex[0].height = 16u;
        sa.tex[0].wrap_s = 2u;
        sa.tex[0].wrap_t = 2u;
        sa.tev_src[0] = 0x00030003u;         /* Replace(Texture0) */
        check(hw_begin_draw(&sa) != 0, "R6: draw samples A");
        hw_triangles(quad, 6);               /* cache entry A = null */

        sr = sa;
        sr.tex[0].enabled = 0;
        sr.color_mem = c.mem + RTTDST;
        sr.color_size = (uint32_t)c.mem_size - RTTDST;
        sr.tev_src[0] = 0x000E000Eu;
        sr.tev_cst[0] = 0x80402010u;
        check(hw_begin_draw(&sr) != 0, "R6: render into A");
        hw_triangles(quad, 6);

        sb = sa;                             /* target FB: flush of A */
        sb.tex[0].offset = TEX1;             /* B */
        sb.tex[0].bytes = 8u * 8u * 4u;
        sb.tex[0].width = 8u;
        sb.tex[0].height = 8u;
        check(hw_begin_draw(&sb) != 0, "R6: draw binds only B");
        hw_triangles(quad, 6);

        check(hw_begin_draw(&sa) != 0, "R6: draw binds A again");
        hw_triangles(quad, 6);
        hw_flush_to_guest();
        px = c.mem + FB + morton_off(8, 7, 4u);
        printf("     R6 pixel: %02X%02X%02X%02X (expected 80402010)\n",
               px[0], px[1], px[2], px[3]);
        check(px[0] == 0x80u && px[1] == 0x40u && px[2] == 0x20u &&
              px[3] == 0x10u,
              "R6: A rechecked after an intermediate draw with B (generation per entry)");
    }

    /* (R7) TextureCopy with output gap: [dst, dst+0x80) are written
       and [dst+0x100, dst+0x180). A texture at dst+0x100 lies behind
       'size' (0x100) and must still count as outdated. */
    {
        static const HwVertex quad[6] = {
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 0.0f}, {0, 0}, {0, 0}}},
            {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{1.0f, 1.0f}, {0, 0}, {0, 0}}},
            {{-1.0f,  1.0f, 0.0f, 1.0f}, {1, 1, 1, 1}, {{0.0f, 1.0f}, {0, 0}, {0, 0}}},
        };
        static unsigned char got[16 * 16 * 4], want[16 * 16 * 4];
        HwDrawState st;
        uint32_t w[8];
        int bad, one, edge, first;

        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        fill_tex_rgba8(&c, CPDST + 0x100u, 1);
        memset(c.mem + CPSRC, 0xC8, 0x100);

        hw_test_state(&st, &c, FB, 0u);
        st.tex[0].enabled = 1;
        st.tex[0].offset = CPDST + 0x100u;
        st.tex[0].bytes = 8u * 8u * 4u;
        st.tex[0].format = 0u;
        st.tex[0].width = 8u;
        st.tex[0].height = 8u;
        st.tex[0].wrap_s = 2u;
        st.tex[0].wrap_t = 2u;
        st.tev_src[0] = 0x00030003u;
        check(hw_begin_draw(&st) != 0, "R7: draw samples texture behind the gap");
        hw_triangles(quad, 6);
        hw_flush_to_guest();                 /* generation+1, nothing pending */
        check(hw_begin_draw(&st) != 0, "R7: texture with new generation checked");

        memset(w, 0, sizeof(w));
        w[1] = CPSRC;
        w[2] = CPDST;
        w[3] = 0x100u;                       /* size */
        w[4] = 0u;                           /* input contiguous */
        w[5] = (8u << 16) | 8u;              /* output 0x80 bytes, gap 0x80 */
        w[6] = 8u;                           /* TextureCopy */
        gpu_gsp_texture_copy_cmd(&c, w);
        check(c.mem[CPDST + 0x100u] == 0xC8u && c.mem[CPDST + 0x180u] != 0xC8u,
              "R7: TextureCopy writes behind the gap");

        memset(c.mem + FB, 0, 16 * 16 * 4);
        check(hw_begin_draw(&st) != 0, "R7: draw after TextureCopy");
        hw_triangles(quad, 6);
        hw_flush_to_guest();
        memcpy(got, c.mem + FB, sizeof(got));

        /* Reference: the same texture freshly uploaded from the guest. */
        memset(c.mem + FB, 0, 16 * 16 * 4);
        hw_invalidate_textures();
        check(hw_begin_draw(&st) != 0, "R7: reference draw");
        hw_triangles(quad, 6);
        hw_flush_to_guest();
        memcpy(want, c.mem + FB, sizeof(want));
        bad = compare_pixels(want, got, (int)sizeof(got), 4, &one, &edge, &first);
        printf("     R7: %d pixels deviating (first %d)\n", bad, first);
        check(bad == 0, "R7: TextureCopy invalidates the range including gaps");
    }

    /* (R8) Software fallback draw in HW mode writes a texture; a later
       HW draw of the same list must sample the new content. */
    {
        static unsigned char hwb[16 * 16 * 4], swb[16 * 16 * 4];
        uint32_t sz;
        int bad, one, edge, first;

        gpu_pica_reset();
        gpu_pica_set_render_hw(0);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        sz = scene_v(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(swb, c.mem + FB, sizeof(swb));

        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        sz = scene_v(&c);
        gpu_run_pica_list(&c, LIST, sz);
        memcpy(hwb, c.mem + FB, sizeof(hwb));
        bad = compare_pixels(swb, hwb, (int)sizeof(swb), 4, &one, &edge, &first);
        printf("     R8: %d pixels >1 LSB (first %d), SW center %02X%02X%02X%02X "
               "HW-Mitte %02X%02X%02X%02X\n", bad, first,
               swb[morton_off(8, 7, 4u)], swb[morton_off(8, 7, 4u) + 1],
               swb[morton_off(8, 7, 4u) + 2], swb[morton_off(8, 7, 4u) + 3],
               hwb[morton_off(8, 7, 4u)], hwb[morton_off(8, 7, 4u) + 1],
               hwb[morton_off(8, 7, 4u) + 2], hwb[morton_off(8, 7, 4u) + 3]);
        check(any_nonzero(swb, (int)sizeof(swb)), "R8: software reference draws");
        check(bad <= 32,
              "R8: SW fallback increases the texture generation (HW samples new content)");
    }

    /* (E4) Alternating hardware and software draws in one list: the
       number of full transfers per switch is measured (report). */
    {
        unsigned long long d0, f0, d1, f1, k0, r0, k1, r1, u0, u1, l0, l1;
        clock_t t0, t1;
        uint32_t size;
        gpu_pica_reset();
        gpu_pica_set_render_hw(1);
        memset(c.mem + FB, 0, 16 * 16 * 4);
        size = scene_u(&c);
        hw_stats(&d0, &f0);
        hw_target_sync_stats(&k0, &r0);
        u0 = hw_texture_uploads();
        l0 = hw_target_loads();
        t0 = clock();
        gpu_run_pica_list(&c, LIST, size);
        t1 = clock();
        hw_stats(&d1, &f1);
        hw_target_sync_stats(&k1, &r1);
        u1 = hw_texture_uploads();
        l1 = hw_target_loads();
        printf("     HW/SW switch: draws=%llu flushes=%llu loads=%llu reloads=%llu "
               "kept=%llu uploads=%llu, %.2f ms\n",
               d1 - d0, f1 - f0, l1 - l0, r1 - r0, k1 - k0, u1 - u0,
               1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC);
        check(d1 - d0 >= 2u, "two hardware draws in the HW/SW switch");
        check(f1 - f0 >= 2u, "one readback per SW draw with a pending HW state");
    }

    test_texture_filter(&c);
    test_texture_copy_scaled(&c);
    test_texture_copy_scaled_async();
    test_async();
    test_async_gpu();
    test_async_texcopy();

    {
        unsigned long long nd = 0, nf = 0;
        hw_stats(&nd, &nf);
        printf("     Hardware draws=%llu flushes=%llu texture uploads=%llu\n",
               nd, nf, hw_texture_uploads());
        check(nd > 0, "Hardware path executed draws");
        check(hw_texture_uploads() > 0, "Hardware path uploads textures");
    }
    hw_shutdown();
    printf("%s (%d errors)\n", fails == 0 ? "HW-SELFTEST OK" : "HW-SELFTEST ERROR", fails);
    return fails == 0 ? 0 : 1;
}
