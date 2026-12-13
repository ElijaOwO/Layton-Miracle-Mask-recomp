/* PICA register map and command list test (without guest code).
 *
 * Builds synthetic PICA command lists and checks:
 *   0x200  Vertex base (base = (reg>>1)*16)
 *   0x201  Attribute formats (attr0 float3, attr1 float2)
 *   0x203+ Loader (byte_count = stride 16 in word 2)
 *   0x228  num_vertices, 0x22F draw trigger
 *   0x80   Texture enable is bit 0 of main_config
 *   0x82/0x85/0x8E size/address/format
 *
 * Additionally (semantics from Azahar pica_core.cpp ProcessCmdList/WriteInternalReg):
 *   - Header fields id/mask/extra/group
 *   - Byte mask (only marked bytes are written)
 *   - Consecutive writes: group=1 (id+1..id+n) and group=0 (id n times)
 *   - 8-byte alignment after odd records
 *   - 0x010 Finalize: P3D interrupt + irq_autostop
 *   - 0x238/0x23A/0x23C command buffer jump (replaces the running list)
 *   - physical -> guest linear memory (VRAM 0x18000000, FCRAM 0x20000000)
 *
 * Expected: the triangle is filled with the texture (red); after
 * 0x80=0 the disabled unit returns (0,0,0,0), as Azahar does.
 * The runner (tools/test_pica_c.py) sets HLE_PICA_RENDER=1.
 *
 * Added (Azahar texture_decode.cpp/sw_texturing.cpp/sw_framebuffer.cpp):
 * 8x8 Morton textures in all 14 formats, wrap modes, nearest sampling,
 * ETC1 subtiles, color target 0x117/0x11D/0x11E, LogicOps, alpha/depth/
 * stencil test and blending.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "arm_cpu.h"
#include "gpu.h"

/* Stubs: arm_cpu.c references the trace runtime. */
uint32_t arm_last_block = 0;
void arm_trace_svc(uint32_t imm) { (void)imm; }

#define FB 0x00030000u
#define TEX 0x00020000u
#define VTX 0x00021000u
#define LIST 0x00001000u
#define LIST2 0x00005000u
#define VTX3 0x00023000u

static int fails = 0;

static void check(int cond, const char *what) {
    printf("%s %s\n", cond ? "OK  " : "FAIL", what);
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

static int irq_count = 0;
static void test_irq(int id) { if (id == 5) irq_count++; }

/* GSP MMIO register field: collects all GSP interrupt IDs. */
static int mmio_irq_count = 0;
static int mmio_irq_last = -1;
static void mmio_irq(int id) { mmio_irq_count++; mmio_irq_last = id; }

/* Azahar VideoCore::GPU::ReadReg/WriteReg + MemoryFill/MemoryTransfer.
 * Addresses are those of the GSP clients (REGS_BEGIN = 0x1EB00000). */
static void test_gpu_mmio(ArmCpu *c, uint8_t *mem) {
    const uint32_t REG = 0x1EB00000u;
    uint32_t v;
    uint16_t w0, w1;

    gpu_pica_reset();
    gpu_pica_set_irq_handler(mmio_irq);
    mmio_irq_count = 0;
    mmio_irq_last = -1;

    /* Internal PICA registers that the game sets via WriteHWRegs. */
    gpu_gsp_write_reg(c, REG + 0x401080u, 0x12345678u);   /* irq_compare */
    gpu_gsp_write_reg(c, REG + 0x4010C0u, 0xFFFFFFF0u);   /* irq_mask */
    gpu_gsp_write_reg(c, REG + 0x4010D0u, 1u);            /* irq_autostop */
    check(gpu_pica_reg(0x020) == 0x12345678u &&
          gpu_pica_reg(0x030) == 0xFFFFFFF0u &&
          gpu_pica_reg(0x034) == 1u,
          "MMIO 0x401080/C0/D0 -> PICA 0x020/0x030/0x034");
    check(gpu_gsp_read_reg(c, REG + 0x401080u) == 0x12345678u,
          "ReadHWRegs reads the stored register");

    gpu_gsp_write_reg_masked(c, REG + 0x401080u, 0xAABBCCDDu, 0x0000FF00u);
    check(gpu_gsp_read_reg(c, REG + 0x401080u) == 0x1234CC78u,
          "WriteHWRegsWithMask changes only masked bytes");

    /* LCD page (0x1ED02000, RegsLcd::NumIds = 0x400 words): ColorFill
       is at index 0x81/0x281, backlight at 0x90/0x290. */
    gpu_gsp_set_lcd_color_fill(c, 1);
    check(gpu_gsp_read_reg(c, REG + 0x202204u) == 0x01000000u &&
          gpu_gsp_read_reg(c, REG + 0x202A04u) == 0x01000000u,
          "SetLcdForceBlack writes color_fill_top/bottom (is_enabled bit 24)");
    gpu_gsp_set_lcd_color_fill(c, 0);
    check(gpu_gsp_read_reg(c, REG + 0x202204u) == 0u &&
          gpu_gsp_read_reg(c, REG + 0x202A04u) == 0u,
          "SetLcdForceBlack(0) clears the ColorFill again");
    gpu_gsp_write_reg(c, REG + 0x202C00u, 0x12345678u);
    check(gpu_gsp_read_reg(c, REG + 0x202C00u) == 0x12345678u,
          "LCD register window spans RegsLcd::NumIds() = 0x400 words");

    /* MemoryFill 0 (0x1EF00010..0x1C): 16-bit value, trigger, finished, PSC0 */
    gpu_gsp_write_reg(c, REG + 0x400010u, 0x00080000u >> 3);
    gpu_gsp_write_reg(c, REG + 0x400014u, 0x00080008u >> 3);
    gpu_gsp_write_reg(c, REG + 0x400018u, 0x0000BEEFu);
    mmio_irq_count = 0;
    gpu_gsp_write_reg(c, REG + 0x40001Cu, 1u);
    v = gpu_gsp_read_reg(c, REG + 0x40001Cu);
    check((v & 1u) == 0u && (v & 2u) != 0u,
          "MemoryFill: trigger cleared, finished set");
    memcpy(&w0, mem + 0x80000, 2);
    memcpy(&w1, mem + 0x80006, 2);
    check(w0 == 0xBEEFu && w1 == 0xBEEFu,
          "MemoryFill writes the 16-bit value into the range");
    check(mmio_irq_count == 1 && mmio_irq_last == 0,
          "MemoryFill 0 reports PSC0");

    /* DisplayTransfer trigger without size: PPF is still reported. */
    mmio_irq_count = 0;
    gpu_gsp_write_reg(c, REG + 0x400C18u, 1u);
    v = gpu_gsp_read_reg(c, REG + 0x400C18u);
    check((v & 1u) == 0u, "Transfer trigger is cleared after the operation");
    check(mmio_irq_count == 1 && mmio_irq_last == 4,
          "DisplayTransfer reports PPF");

    /* GX command 2 with both buffers: only buffer 1 reports PSC0. */
    {
        uint32_t w[8];
        memset(w, 0, sizeof(w));
        w[0] = 0x02u;
        w[1] = 0x00081000u; w[2] = 0x11223344u; w[3] = 0x00081010u;
        w[4] = 0x00081020u; w[5] = 0x55667788u; w[6] = 0x00081030u;
        w[7] = (1u | 0x200u) | ((1u | 0x200u) << 16);  /* Trigger + 32-bit */
        mmio_irq_count = 0;
        gpu_gsp_memory_fill_cmd(c, w);
        check(mmio_irq_count == 1 && mmio_irq_last == 0,
              "GX MemoryFill (both buffers) reports only PSC0");
        memcpy(&v, mem + 0x81000, 4);
        check(v == 0x11223344u, "GX MemoryFill 0 writes 32-bit value");
        memcpy(&v, mem + 0x81028, 4);
        check(v == 0x55667788u, "GX MemoryFill 1 writes 32-bit value");
    }

    /* GX command 4 (TextureCopy): Azahar regs_external.h places
       texture_copy.size/input/output at 0x308/0x309/0x30A (after
       trigger@0x306 and one pad word@0x307); 0x307 stays unused. */
    {
        uint32_t w[8];
        int i;
        for (i = 0; i < 0x100; i++) mem[0x82000 + i] = (uint8_t)(i + 1);
        memset(mem + 0x83000, 0, 0x100);
        memset(w, 0, sizeof(w));
        w[0] = 0x04u;                       /* TextureCopy */
        w[1] = 0x00082000u;                 /* Source (guest, unmapped) */
        w[2] = 0x00083000u;                 /* Destination */
        w[3] = 0x40u;                       /* size */
        w[4] = 0x00040001u;                 /* input_width 1*16, gap 4*16 */
        w[5] = 0x00040001u;                 /* output_width 1*16, gap 4*16 */
        w[6] = 8u;                          /* flags: is_texture_copy */
        mmio_irq_count = 0;
        gpu_gsp_texture_copy_cmd(c, w);
        check(gpu_gsp_read_reg(c, REG + 0x400C20u) == 0x40u &&
              gpu_gsp_read_reg(c, REG + 0x400C24u) == 0x00040001u &&
              gpu_gsp_read_reg(c, REG + 0x400C28u) == 0x00040001u,
              "GX TextureCopy writes 0x308/0x309/0x30A");
        check(gpu_gsp_read_reg(c, REG + 0x400C1Cu) == 0u,
              "GX TextureCopy leaves the pad register 0x307 empty");
        check(memcmp(mem + 0x83000, mem + 0x82000, 16) == 0 &&
              mem[0x83010] == 0 &&
              memcmp(mem + 0x83050, mem + 0x82050, 16) == 0,
              "TextureCopy copies 16-byte lines and respects the gap");
        check(mmio_irq_count == 1 && mmio_irq_last == 4,
              "TextureCopy reports PPF");
        check(gpu_gsp_read_reg(c, REG + 0x400C18u) == 0u,
              "TextureCopy clears the trigger");
    }
}


static void set_vertex(ArmCpu *c, uint32_t off, float x, float y, float z,
                       float u, float v) {
    float f[5];
    f[0] = x; f[1] = y; f[2] = z; f[3] = u; f[4] = v;
    memcpy(c->mem + ((VTX + off) & 0x1FFFFFFFu), f, sizeof(f));
}

/* float24 (Pica::Float<16,7>) for test vectors; Azahar FromRaw format:
   Bit23 Sign, Bits16..22 Exponent (Bias 64), Bits0..15 mantissa. */
static uint32_t f24raw(float v)
{
    int e;
    float m;
    uint32_t sign, mant, ex;
    if (v == 0.0f) return 0u;
    m = frexpf(v < 0.0f ? -v : v, &e);   /* v = m*2^e, m in [0.5,1) */
    sign = (v < 0.0f) ? 0x800000u : 0u;
    mant = (uint32_t)((m * 2.0f - 1.0f) * 65536.0f + 0.5f) & 0xFFFFu;
    ex = (uint32_t)(e - 1 + 63);   /* PICA-f24-Bias 63 */
    return sign | (ex << 16) | mant;
}

/* Three packed words for Vec4<f24> (Azahar PackedAttribute::AsFloat24). */
static void f24_pack3(float x, float y, float z, float w, uint32_t out[3])
{
    uint32_t X = f24raw(x), Y = f24raw(y), Z = f24raw(z), W = f24raw(w);
    out[0] = (W << 8) | (Z >> 16);
    out[1] = ((Z & 0xFFFFu) << 16) | (Y >> 8);
    out[2] = ((Y & 0xFFu) << 24) | X;
}

/* Instruction encoding according to nihstro shader_bytecode.h. */
static uint32_t ins_common(uint32_t op, uint32_t desc, uint32_t src1,
                           uint32_t src2, uint32_t dest, uint32_t ari)
{
    return (op << 26) | (desc & 0x7Fu) | ((src2 & 0x1Fu) << 7) |
           ((src1 & 0x7Fu) << 12) | ((ari & 3u) << 19) | ((dest & 0x1Fu) << 21);
}

/* SrcInversed format (nihstro Info::SrcInversed): DPHI 0x18, DSTI 0x19,
   SGEI 0x1A, SLTI 0x1B. src1i = Bits14..18 (5 bits), src2i = Bits7..13
   (7 bits); only src2i can address a float uniform. */
static uint32_t ins_common_inv(uint32_t op, uint32_t desc, uint32_t src1i,
                               uint32_t src2i, uint32_t dest, uint32_t ari)
{
    return (op << 26) | (desc & 0x7Fu) | ((src2i & 0x7Fu) << 7) |
           ((src1i & 0x1Fu) << 14) | ((ari & 3u) << 19) |
           ((dest & 0x1Fu) << 21);
}

static uint32_t ins_flow(uint32_t op, uint32_t num, uint32_t dest,
                         uint32_t bid, uint32_t refx, uint32_t refy)
{
    return (op << 26) | (num & 0xFFu) | ((dest & 0xFFFu) << 10) |
           ((bid & 0xFu) << 22) | ((refy & 1u) << 24) | ((refx & 1u) << 25);
}

/* Full swizzle pattern xyzw for source 1 and 2, dest mask xyzw. */
static uint32_t swz_xyzw(void)
{
    return 0xFu | (1u << 9) | (2u << 7) | (3u << 5) |
           (1u << 18) | (2u << 16) | (3u << 14);
}

static uint32_t *emit_program(uint32_t *p, const uint32_t *words, int n)
{
    int i;
    p = emit(p, 0x2CB, 0);
    for (i = 0; i < n; i++) p = emit(p, 0x2CC, words[i]);
    return p;
}

static uint32_t *emit_swizzle0(uint32_t *p, uint32_t w)
{
    p = emit(p, 0x2D5, 0);
    return emit(p, 0x2D6, w);
}

/* Viewport 0x41/0x43 (half size, float24) + corner 0x68. */
static uint32_t *emit_viewport(uint32_t *p, int w, int h)
{
    p = emit(p, 0x41, f24raw((float)w * 0.5f));
    p = emit(p, 0x43, f24raw((float)h * 0.5f));
    return emit(p, 0x68, 0u);
}

/* TEV stage 0: color = source `src`, alpha = source `asrc`, op Replace.
   sources: 0 PrimaryColor, 3 Texture0, 0xe Constant, 0xf Previous. */
static uint32_t *emit_tev0(uint32_t *p, uint32_t src, uint32_t asrc,
                           uint32_t const_rgba)
{
    int s;
    p = emit(p, 0xC0, (src & 0xFu) | ((asrc & 0xFu) << 16));
    p = emit(p, 0xC1, 0u);          /* no modifiers */
    p = emit(p, 0xC2, 0u);          /* Replace, Alpha Replace */
    p = emit(p, 0xC3, const_rgba);  /* const_color */
    p = emit(p, 0xC4, 0u);          /* scale 1x */
    /* Unused stages 1..5 pass through (source Previous, Replace).
       The hardware/Azahar always executes all 6 TEV stages. */
    for (s = 1; s < 6; s++) {
        uint32_t base = (s < 4) ? (0xC0u + (uint32_t)s * 8u) : (0xF0u + (uint32_t)(s - 4) * 8u);
        p = emit(p, base + 0u, 0x000F000Fu);  /* color/alpha source1 = Previous */
        p = emit(p, base + 1u, 0u);
        p = emit(p, base + 2u, 0u);
        p = emit(p, base + 3u, 0u);
        p = emit(p, base + 4u, 0u);
    }
    return p;
}

/* Standard attribute setup: 1 attribute (float3) from VTX, stride 16. */
static uint32_t *emit_attr0(uint32_t *p, uint32_t base)
{
    p = emit(p, 0x200, base >> 3);
    p = emit(p, 0x201, 0xBu);              /* attr0: float, 3 components */
    p = emit(p, 0x202, 0u);                /* max_attribute_index = 0 */
    p = emit(p, 0x203, 0u);                /* Loader 0: offset 0 */
    p = emit(p, 0x204, 0u);                /* comp0 = attr0 */
    p = emit(p, 0x205, (1u << 28) | (16u << 16));  /* cc=1, stride=16 */
    return p;
}

/* ================= Extended PICA tests =================
 * Expected values from Azahar: texture_decode.cpp (8x8 Morton tiles,
 * channel order), sw_texturing.cpp (wrap), sw_framebuffer.cpp (formats,
 * blending, LogicOp), sw_rasterizer.cpp (alpha/depth/stencil test). */

static uint32_t t_morton(int x, int y)
{
    static const uint32_t xl[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static const uint32_t yl[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
    return xl[x % 8] + yl[y % 8];
}

/* Byte offset of a pixel in the tiled color target (Azahar sw_framebuffer). */
static uint32_t t_fb_off(uint32_t base, int x, int y, int w, int h, int bpp)
{
    int yp = (h - 1) - y;
    uint32_t i = t_morton(x, yp) + (uint32_t)(x & ~7) * 8u;
    return base + (i + (uint32_t)(yp & ~7) * (uint32_t)w) * (uint32_t)bpp;
}

/* Six vertices for a quad over the clip space (2 triangles),
   Position float3 + UV float2, stride 20. */
static void t_quad_vertices(ArmCpu *c, uint32_t vtx, float z,
                            float u0, float v0, float u1, float v1)
{
    static const float xy[6][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
    int i;
    for (i = 0; i < 6; i++) {
        float f[5];
        f[0] = xy[i][0];
        f[1] = xy[i][1];
        f[2] = z;
        f[3] = u0 + (xy[i][0] + 1.0f) * 0.5f * (u1 - u0);
        f[4] = v0 + (xy[i][1] + 1.0f) * 0.5f * (v1 - v0);
        memcpy(c->mem + ((vtx + (uint32_t)i * 20u) & 0x1FFFFFFFu), f, sizeof(f));
    }
}

/* Standard vertex program: attr0 -> POSITION, attr1 -> TEXCOORD0.
   Without an uploaded program, Azahar draws nothing; all tests using
   t_emit_quad therefore need this program. */
static uint32_t *t_emit_vs_basic(uint32_t *q)
{
    uint32_t w[3];
    q = emit(q, 0x2B9, 2u);                /* max_input_attribute_index */
    q = emit(q, 0x2BB, 0x210u);            /* attr0->v0, attr1->v1 */
    q = emit(q, 0x4F, 2u);
    q = emit(q, 0x50, 0x03020100u);        /* o0 -> POSITION */
    q = emit(q, 0x51, 0x1F1F0D0Cu);        /* o1 -> TEXCOORD0 (12/13) */
    q = emit(q, 0x2BD, 3u);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);
    w[2] = 0x22u << 26;
    q = emit_program(q, w, 3);
    return emit_swizzle0(q, swz_xyzw());
}

static uint32_t *t_emit_quad(uint32_t *q, uint32_t vtx, int vw, int vh)
{
    q = emit(q, 0x200, vtx >> 3);
    q = emit(q, 0x201, 0x7B);              /* attr0 float3, attr1 float2 */
    q = emit(q, 0x202, 1u << 28);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x210u);
    q = emit(q, 0x205, (3u << 28) | (20u << 16));
    q = emit(q, 0x206, 12u);
    q = emit(q, 0x207, 1u);
    q = emit(q, 0x208, (1u << 28) | (20u << 16));
    q = emit(q, 0x228, 6u);
    q = t_emit_vs_basic(q);
    q = emit_viewport(q, vw, vh);
    return q;
}

static uint32_t *t_emit_fb(uint32_t *q, uint32_t addr, int w, int h, uint32_t fmt)
{
    q = emit(q, 0x117, (fmt & 7u) << 16);  /* color_format */
    q = emit(q, 0x11D, addr >> 3);         /* color_buffer_address */
    q = emit(q, 0x11E, (uint32_t)w | ((uint32_t)(h - 1) << 12));
    q = emit(q, 0x107, 0x00000F00u);
    q = emit(q, 0x102, 3u);                /* LogicOp Copy */
    q = emit(q, 0x113, 1u);                /* allow_color_write */
    return q;
}

static uint32_t *t_emit_tex(uint32_t *q, uint32_t addr, int w, int h, int fmt,
                            uint32_t cfg)
{
    q = emit(q, 0x80, 1u);                 /* texture0_enable */
    q = emit(q, 0x82, ((uint32_t)w << 16) | (uint32_t)h);
    q = emit(q, 0x83, cfg);
    q = emit(q, 0x85, addr >> 3);
    q = emit(q, 0x8E, (uint32_t)fmt);
    return q;
}

/* Encode a texel in Azahar layout (mo = Morton index within the tile). */
static void t_tex_encode(unsigned char *tile, int fmt, unsigned mo,
                         const unsigned char c[4])
{
    switch (fmt) {
    case 0:                                /* RGBA8: a,b,g,r */
        tile[mo * 4 + 0] = c[3]; tile[mo * 4 + 1] = c[2];
        tile[mo * 4 + 2] = c[1]; tile[mo * 4 + 3] = c[0];
        break;
    case 1:                                /* RGB8: b,g,r */
        tile[mo * 3 + 0] = c[2]; tile[mo * 3 + 1] = c[1]; tile[mo * 3 + 2] = c[0];
        break;
    case 2: case 3: case 4: {
        unsigned v;
        if (fmt == 2)
            v = ((c[0] >> 3) << 11) | ((c[1] >> 3) << 6) | ((c[2] >> 3) << 1) | (c[3] >> 7);
        else if (fmt == 3)
            v = ((c[0] >> 3) << 11) | ((c[1] >> 2) << 5) | (c[2] >> 3);
        else
            v = ((c[0] >> 4) << 12) | ((c[1] >> 4) << 8) | ((c[2] >> 4) << 4) | (c[3] >> 4);
        tile[mo * 2 + 0] = (unsigned char)(v & 0xFFu);
        tile[mo * 2 + 1] = (unsigned char)(v >> 8);
        break;
    }
    case 5:                                /* IA8: a,i */
        tile[mo * 2 + 0] = c[3]; tile[mo * 2 + 1] = c[0];
        break;
    case 6:                                /* RG8: g,r */
        tile[mo * 2 + 0] = c[1]; tile[mo * 2 + 1] = c[0];
        break;
    case 7:
        tile[mo] = c[0];
        break;
    case 8:
        tile[mo] = c[3];
        break;
    case 9:                                /* IA4 */
        tile[mo] = (unsigned char)(((c[0] >> 4) << 4) | (c[3] >> 4));
        break;
    case 10: case 11: {
        unsigned v = (fmt == 10) ? (c[0] >> 4) : (c[3] >> 4);
        unsigned char *s = tile + mo / 2;
        if (mo & 1u) *s = (unsigned char)((*s & 0x0Fu) | (v << 4));
        else *s = (unsigned char)((*s & 0xF0u) | v);
        break;
    }
    default:
        break;
    }
}

static void test_textures(ArmCpu *c, unsigned char *mem)
{
    static const struct {
        int fmt; const char *name;
        unsigned char col[4]; unsigned char exp[4];
    } cases[] = {
        {0, "RGBA8",  {0x11, 0x22, 0x33, 0x44}, {0x11, 0x22, 0x33, 0x44}},
        {1, "RGB8",   {0x12, 0x34, 0x56, 0xFF}, {0x12, 0x34, 0x56, 0xFF}},
        {2, "RGB5A1", {0xF8, 0x08, 0x10, 0xFF}, {0xFF, 0x08, 0x10, 0xFF}},
        {3, "RGB565", {0xF8, 0xFC, 0x10, 0xFF}, {0xFF, 0xFF, 0x10, 0xFF}},
        {4, "RGBA4",  {0xFF, 0x22, 0x33, 0x44}, {0xFF, 0x22, 0x33, 0x44}},
        {5, "IA8",    {0x55, 0x55, 0x55, 0xAA}, {0x55, 0x55, 0x55, 0xAA}},
        {6, "RG8",    {0x12, 0x34, 0x00, 0xFF}, {0x12, 0x34, 0x00, 0xFF}},
        {7, "I8",     {0x77, 0x77, 0x77, 0xFF}, {0x77, 0x77, 0x77, 0xFF}},
        {8, "A8",     {0x00, 0x00, 0x00, 0x99}, {0x00, 0x00, 0x00, 0x99}},
        {9, "IA4",    {0x55, 0x55, 0x55, 0xAA}, {0x55, 0x55, 0x55, 0xAA}},
        {10, "I4",    {0x77, 0x77, 0x77, 0xFF}, {0x77, 0x77, 0x77, 0xFF}},
        {11, "A4",    {0x00, 0x00, 0x00, 0x33}, {0x00, 0x00, 0x00, 0x33}},
    };
    uint32_t *q, size;
    int ci, x, y;

    for (ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ci++) {
        int fmt = cases[ci].fmt;
        uint32_t tile = 0x20000u;
        uint32_t ts = (uint32_t)(fmt == 0 ? 256 : fmt == 1 ? 192 :
                                 (fmt <= 6 ? 128 : (fmt <= 9 ? 64 : 32)));
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x200);
        memset(mem + tile, 0, ts);
        for (y = 0; y < 8; y++)
            for (x = 0; x < 8; x++)
                t_tex_encode(mem + tile, fmt, t_morton(x, y), cases[ci].col);
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_tex(q, tile, 8, 8, fmt, 0u);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);      /* RGBA8 */
        q = emit_tev0(q, 3u, 3u, 0u);              /* Texture0 */
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        {
            char msg[96];
            int ok = 1;
            for (y = 0; y < 8 && ok; y++)
                for (x = 0; x < 8; x++) {
                    uint32_t o = t_fb_off(0x40000u, x, y, 8, 8, 4);
                    if (mem[o + 3] != cases[ci].exp[0] || mem[o + 2] != cases[ci].exp[1] ||
                        mem[o + 1] != cases[ci].exp[2] || mem[o + 0] != cases[ci].exp[3]) {
                        ok = 0;
                        break;
                    }
                }
            sprintf(msg, "Texture %s (Morton 8x8), pixel (x,y) == texel (x,7-y)",
                    cases[ci].name);
            check(ok, msg);
        }
    }
}

static void test_texture_morton(ArmCpu *c, unsigned char *mem)
{
    /* Only (1,2) red and (6,5) green; all other texels black. */
    uint32_t *q, size;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(mem + 0x20000u, 0, 256);
    mem[0x20000u + t_morton(1, 2) * 4 + 3] = 0xFF;   /* r */
    mem[0x20000u + t_morton(6, 5) * 4 + 2] = 0xFF;   /* g (byte 2) */
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_tex(q, 0x20000u, 8, 8, 0, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    {
        uint32_t a = t_fb_off(0x40000u, 1, 5, 8, 8, 4);   /* Texel (1,2) */
        uint32_t b = t_fb_off(0x40000u, 6, 2, 8, 8, 4);   /* Texel (6,5) */
        uint32_t z = t_fb_off(0x40000u, 0, 0, 8, 8, 4);
        check(mem[a + 3] == 0xFF && mem[a + 2] == 0 && mem[a + 1] == 0,
              "Morton: texel (1,2) is at pixel (1,5)");
        check(mem[b + 3] == 0 && mem[b + 2] == 0xFF,
              "Morton: texel (6,5) is at pixel (6,2)");
        check(mem[z + 3] == 0 && mem[z + 2] == 0 && mem[z + 1] == 0,
              "Morton: unused texels stay black");
    }
}

static void test_texture_wrap(ArmCpu *c, unsigned char *mem)
{
    static const struct {
        uint32_t cfg; const char *name; unsigned exp_r;
    } cases[] = {
        {2u << 12, "Repeat", 0x40},
        {0u, "ClampToEdge", 0x30},
        {3u << 12, "MirroredRepeat", 0x30},
        {1u << 12, "ClampToBorder", 0xDD},
        {5u << 12, "ClampToBorder2 (negative = Repeat)", 0x40},
    };
    int i;
    for (i = 0; i < (int)(sizeof(cases) / sizeof(cases[0])); i++) {
        uint32_t *q, size, o;
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        memset(mem + 0x20000u, 0, 64);
        /* 2x2 I8; one tile (width/8 = 0 => stride 0). */
        mem[0x20000u + t_morton(0, 0)] = 0x10;
        mem[0x20000u + t_morton(1, 0)] = 0x20;
        mem[0x20000u + t_morton(0, 1)] = 0x30;
        mem[0x20000u + t_morton(1, 1)] = 0x40;
        t_quad_vertices(c, VTX, 0.0f, -1.0f, 0.0f, 2.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_tex(q, 0x20000u, 2, 2, 7, cases[i].cfg);
        q = emit(q, 0x81, 0xAABBCCDDu);          /* border_color */
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit_tev0(q, 3u, 3u, 0u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 0, 0, 8, 8, 4);
        {
            char msg[96];
            sprintf(msg, "Sampler-Wrap %s => 0x%02X", cases[i].name, cases[i].exp_r);
            check(mem[o + 3] == cases[i].exp_r, msg);
        }
    }
}

static void test_texture_filter(ArmCpu *c, unsigned char *mem)
{
    /* Azahar sw_rasterizer.cpp does not evaluate the min/mag filters; instead
       the nearest texel is always read ("TODO: Apply the min and mag
       filters"). Both filter configurations therefore yield 0. */
    int pass;
    for (pass = 0; pass < 2; pass++) {
        uint32_t *q, size, o;
        uint32_t cfg = pass ? ((1u << 1) | (1u << 2)) : 0u;   /* linear / nearest */
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        memset(mem + 0x20000u, 0, 64);
        mem[0x20000u + t_morton(0, 0)] = 0x00;
        mem[0x20000u + t_morton(1, 0)] = 0xFF;
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_tex(q, 0x20000u, 2, 1, 7, cfg);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit_tev0(q, 3u, 3u, 0u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 3, 0, 8, 8, 4);
        check(mem[o + 3] == 0,
              pass ? "Sampler filter linear: Azahar does not filter => 0"
                   : "Sampler-Filter nearest: u=0.4375 => 0");
    }
}

/* ================= Procedural textures (unit 3) =================
 * Azahar sw_proctex.cpp + pica_core.cpp (LUT upload). The expected values
 * are derived independently from the Azahar formulas (scratch script):
 * color_map/alpha_map = linear ramp value=i*32 (diff 0), color table
 * color[i] = (i,0,0,255), width 128, offset 0. Red = floor/round of
 * lut_coord*127. */

/* Load value table: 0xAF = table no./start index, then one entry per data word
 * (Azahar PicaCore::ProcTex increments the index). */
static uint32_t *t_emit_proctex_lut(uint32_t *q, uint32_t table, uint32_t start,
                                    const uint32_t *values, int n)
{
    int i;
    q = emit(q, 0xAF, ((table & 0xFu) << 8) | (start & 0xFFu));
    for (i = 0; i < n; i++)
        q = emit(q, 0xB0u + (uint32_t)(i & 7), values[i]);
    return q;
}

/* Linear ramps for color_map/alpha_map (value=i*32) and the color table
 * (color[i]=i, alpha 255); optionally set the entire noise LUT to 4095. */
static uint32_t *t_emit_proctex_ramps(uint32_t *q, int noise_lut_full)
{
    uint32_t buf[256];
    int i;

    if (noise_lut_full) {
        for (i = 0; i < 128; i++) buf[i] = 0x0FFFu;
        q = t_emit_proctex_lut(q, 0u, 0u, buf, 128);
    }
    for (i = 0; i < 128; i++) buf[i] = (uint32_t)i * 32u;
    q = t_emit_proctex_lut(q, 2u, 0u, buf, 128);
    q = t_emit_proctex_lut(q, 3u, 0u, buf, 128);
    memset(buf, 0, sizeof(buf));
    q = t_emit_proctex_lut(q, 5u, 0u, buf, 256);
    for (i = 0; i < 256; i++) buf[i] = (uint32_t)i | 0xFF000000u;
    q = t_emit_proctex_lut(q, 4u, 0u, buf, 256);
    return q;
}

/* Draw a quad with constant (u,v); TEV source 6 = Texture3.
   Returns the RGBA8 bytes of pixel (4,4). */
static int t_proctex_render(ArmCpu *c, unsigned char *mem, float u, float v,
                            uint32_t cfg, uint32_t lut, uint32_t off,
                            int noise_lut_full, unsigned char out[4])
{
    uint32_t *q, size, o;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, 0.0f, u, v, u, v);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x80, 1u << 10);               /* texture3_enable */
    q = emit(q, 0xA9, 0x00000FFFu);            /* amplitude u/v */
    q = emit(q, 0xAA, 0x00000FFFu);
    q = emit(q, 0xAB, 0x38003800u);            /* frequency u/v = 0.5 */
    q = emit(q, 0xA8, cfg);
    q = emit(q, 0xAC, lut);
    q = emit(q, 0xAD, off);
    q = t_emit_proctex_ramps(q, noise_lut_full);
    q = emit_tev0(q, 6u, 6u, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    if (size > LIST2 - LIST) return 0;
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    out[0] = mem[o + 3];
    out[1] = mem[o + 2];
    out[2] = mem[o + 1];
    out[3] = mem[o + 0];
    return 1;
}

static void test_proctex_combiner(ArmCpu *c, unsigned char *mem)
{
    static const struct { uint32_t comb; float u, v; int red; const char *name; } cases[] = {
        {0u, 0.50f, 0.50f, 64,  "U"},
        {1u, 0.50f, 0.50f, 32,  "U2"},
        {2u, 0.75f, 0.25f, 32,  "V"},
        {3u, 0.50f, 0.25f, 8,   "V2"},
        {4u, 0.25f, 0.75f, 64,  "Add"},
        {5u, 0.25f, 0.75f, 40,  "Add2"},
        {6u, 0.25f, 0.75f, 100, "SqrtAdd2"},
        {7u, 0.25f, 0.75f, 32,  "Min"},
        {8u, 0.25f, 0.75f, 95,  "Max"},
        {9u, 0.25f, 0.75f, 81,  "RMax"},
    };
    int i;
    for (i = 0; i < (int)(sizeof(cases) / sizeof(cases[0])); i++) {
        unsigned char px[4];
        uint32_t cfg = 9u | (cases[i].comb << 6);   /* clamp ToEdge, Combiner */
        char msg[96];
        int ok = t_proctex_render(c, mem, cases[i].u, cases[i].v, cfg,
                                  (128u << 11) | 0u, 0u, 0, px);
        sprintf(msg, "Proctex-Combiner %s => Rot %d", cases[i].name, cases[i].red);
        check(ok && px[0] == (unsigned char)cases[i].red && px[3] == 255, msg);
    }
}

static void test_proctex_clamp_shift(ArmCpu *c, unsigned char *mem)
{
    static const struct { uint32_t clamp; float u, v; int red; const char *name; } cases[] = {
        {0u, 2.5f, 0.5f, 0,   "ToZero"},
        {1u, 2.5f, 0.5f, 126, "ToEdge"},
        {2u, 2.5f, 0.5f, 64,  "SymmetricalRepeat"},
        {3u, 2.5f, 0.5f, 64,  "MirroredRepeat"},
        {4u, 2.5f, 0.5f, 126, "Pulse"},
        {5u, 2.5f, 0.5f, 126, "unknown => ToEdge"},
        {0u, -2.5f, 0.5f, 0, "ToZero with abs(u)"},
    };
    int i;
    for (i = 0; i < (int)(sizeof(cases) / sizeof(cases[0])); i++) {
        unsigned char px[4];
        uint32_t cfg = cases[i].clamp | (1u << 3);   /* v_clamp ToEdge */
        char msg[96];
        int ok = t_proctex_render(c, mem, cases[i].u, cases[i].v, cfg,
                                  (128u << 11), 0u, 0, px);
        sprintf(msg, "Proctex-Clamp %s => Rot %d", cases[i].name, cases[i].red);
        check(ok && px[0] == (unsigned char)cases[i].red, msg);
    }

    /* Shift: u_shift=Odd, v=2.6 => +0.5 on u (0.25 -> 0.75 => 95).
       v_shift=Even with u=1.6 => +0.5 on v (0.25 -> 0.75 => Combiner V 95).
       u_clamp MirroredRepeat doubles the shift offset to 1.0;
       1.25 is mirrored to 0.75. */
    {
        unsigned char px[4];
        int ok;

        ok = t_proctex_render(c, mem, 0.25f, 2.6f, 9u | (1u << 16),
                              (128u << 11), 0u, 0, px);
        check(ok && px[0] == 95, "Proctex-Shift u=Odd (v=2.6) => u 0.75, Rot 95");

        ok = t_proctex_render(c, mem, 0.25f, 2.6f,
                              3u | (1u << 3) | (1u << 16), (128u << 11), 0u, 0, px);
        check(ok && px[0] == 95,
              "Proctex-Shift Odd + MirroredRepeat: Offset 1.0, 1.25 -> 0.75");

        ok = t_proctex_render(c, mem, 1.6f, 0.25f,
                              9u | (2u << 6) | (2u << 18), (128u << 11), 0u, 0, px);
        check(ok && px[0] == 95, "Proctex-Shift v=Even (u=1.6) => v 0.75, Rot 95");
    }
}

static void test_proctex_noise(ArmCpu *c, unsigned char *mem)
{
    /* u=0.3, v=0.4, frequency 0.5 each (f16 0x3800), phase 0, amplitude
       4095 (=-1.0). NoiseCoef yields -0.69 with an empty noise LUT, or
       -0.85 with LUT=4095; then abs() and combiner U => red 48 or 69. */
    unsigned char px[4];
    int ok;
    uint32_t cfg = 9u | (1u << 15);
    uint32_t lut = (128u << 11);
    uint32_t *q, size, o;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, 0.0f, 0.3f, 0.4f, 0.3f, 0.4f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x80, 1u << 10);
    q = emit(q, 0xA8, cfg);
    q = emit(q, 0xA9, 0x00000FFFu);
    q = emit(q, 0xAA, 0x00000FFFu);
    q = emit(q, 0xAB, 0x38003800u);
    q = emit(q, 0xAC, lut);
    q = emit(q, 0xAD, 0u);
    q = t_emit_proctex_ramps(q, 0);
    q = emit_tev0(q, 6u, 6u, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 49,
          "Proctex noise (empty noise LUT): -0.69, red 49");

    ok = t_proctex_render(c, mem, 0.3f, 0.4f, cfg, lut, 0u, 1, px);
    check(ok && px[0] == 69,
          "Proctex noise (noise LUT=4095): -0.85, red 69");
}

static void test_proctex_alpha_filter(ArmCpu *c, unsigned char *mem)
{
    unsigned char px[4];
    int ok;

    /* separate_alpha: alpha from alpha map with combiner V, v=0.25 =>
       value 1024/4095 * 255 = 63.76 => 63. Color stays red 64. */
    ok = t_proctex_render(c, mem, 0.5f, 0.25f, 9u | (2u << 10) | (1u << 14),
                          (128u << 11), 0u, 0, px);
    check(ok && px[0] == 64 && px[3] == 63,
          "Proctex separate_alpha: alpha map V => 63, color 64");

    /* Filter: Nearest rounds the index (64), Linear truncates (63).
       Mipmap variants behave as in Azahar (TODO mipmap). */
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 0u, 0u, 0, px);
    check(ok && px[0] == 64, "Proctex-Filter Nearest: Index 63.5 => 64");
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 1u, 0u, 0, px);
    check(ok && px[0] == 63, "Proctex-Filter Linear: 63.5 => 63");

    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 2u, 0u, 0, px);
    check(ok && px[0] == 64, "Proctex NearestMipmapNearest = Nearest (64)");
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 3u, 0u, 0, px);
    check(ok && px[0] == 63, "Proctex LinearMipmapNearest = Linear (63)");
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 4u, 0u, 0, px);
    check(ok && px[0] == 64, "Proctex NearestMipmapLinear = Nearest (64)");
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (128u << 11) | 5u, 0u, 0, px);
    check(ok && px[0] == 63, "Proctex LinearMipmapLinear = Linear (63)");

    /* lut_offset level0 = 100, width = 20: index = 100 + 0.500122*19
       = 109.502 => Nearest 110, Linear 109. */
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (20u << 11), 100u, 0, px);
    check(ok && px[0] == 110,
          "Proctex lut_offset 100 + width 20 (Nearest) => 110");
    ok = t_proctex_render(c, mem, 0.5f, 0.5f, 9u, (20u << 11) | 1u, 100u, 0, px);
    check(ok && px[0] == 109, "Proctex lut_offset 100 + width 20 (Linear) => 109");
}

/* LUT upload: index keeps counting, 128-entry tables modulo 128, 256-entry
   modulo 256 (Azahar PicaCore::ProcTex). */
static void test_proctex_lut_upload(ArmCpu *c, unsigned char *mem)
{
    uint32_t buf[256];
    uint32_t *q, size, o;
    int i, ok;

    /* Noise value table: 0xAF=127 + one word => index 0.
       Color table: start 255 + 4 words => index (255+4)&0xFF = 3. */
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0xAF, (0u << 8) | 127u);
    q = emit(q, 0xB0, 0x0FFFu);
    buf[0] = 0x00FF0000u;               /* Index 255: blue */
    buf[1] = 0xFF00FF00u;               /* Index 0: green */
    buf[2] = 0xFF0000FFu;               /* Index 1: red */
    buf[3] = 0xFF000000u;               /* Index 2: black */
    q = t_emit_proctex_lut(q, 4u, 255u, buf, 4);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0xAF) == 0x403u,
          "Proctex LUT: 0xAF index incremented (255+4 => 3)");

    /* 200 words into the 128-entry noise table: register index 200. */
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0xAF, (0u << 8) | 0u);
    for (i = 0; i < 200; i++) q = emit(q, 0xB0, (uint32_t)i);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0xAF) == 200u,
          "Proctex LUT: 200 words => index 200 (8-bit increment)");

    /* Render the color table wrap: color_map 0 => lut_coord 0,
       color index 0 was written at index 256 (after 255 from start 255). */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x80, 1u << 10);
    q = emit(q, 0xA8, 9u);
    q = emit(q, 0xAC, (1u << 11));             /* width 1 => index = 0 */
    q = emit(q, 0xAD, 0u);
    memset(buf, 0, sizeof(buf));
    q = t_emit_proctex_lut(q, 2u, 0u, buf, 128);   /* color_map all 0 */
    q = t_emit_proctex_lut(q, 4u, 0u, buf, 255);   /* color table 0..254 = 0 */
    buf[0] = 0xFF000000u;                          /* Index 255: black */
    buf[1] = 0xFF00FF00u;                          /* 256 -> 0: green */
    q = t_emit_proctex_lut(q, 4u, 255u, buf, 2);
    q = emit_tev0(q, 6u, 6u, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    ok = (mem[o + 3] == 0 && mem[o + 2] == 255 && mem[o + 1] == 0);
    check(ok, "Proctex color table: index 256 wraps to 0 (green)");
}

/* texture3_coordinates (0x80 Bits 8..9) selects among TEXCOORD0/1/2.
   Own vertex program: o1 -> TEXCOORD0 (12/13), o2 -> TEXCOORD1
   (14/15). tc0=(0.5,0.5), tc1=(2.5,2.5); Clamp ToZero turns 2.5 into 0. */
static void test_proctex_coordinates(ArmCpu *c, unsigned char *mem)
{
    int sel;
    static const int expect[2] = {64, 0};
    for (sel = 0; sel < 2; sel++) {
        uint32_t words[4];
        uint32_t *q, size, o;
        int i;

        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        for (i = 0; i < 6; i++) {
            static const float xy[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                                            {-1, -1}, {1, 1}, {-1, 1}};
            float v[7];
            v[0] = xy[i][0]; v[1] = xy[i][1]; v[2] = 0.0f;
            v[3] = 0.5f; v[4] = 0.5f;              /* TEXCOORD0 */
            v[5] = 2.5f; v[6] = 2.5f;              /* TEXCOORD1 */
            memcpy(c->mem + ((VTX + (uint32_t)i * 28u) & 0x1FFFFFFFu), v, sizeof(v));
        }
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x200, VTX >> 3);
        q = emit(q, 0x201, 0xB | (7u << 4) | (7u << 8));   /* f3, f2, f2 */
        q = emit(q, 0x202, 2u << 28);
        q = emit(q, 0x203, 0u);                 /* Loader 0: attr0/attr1 */
        q = emit(q, 0x204, 0x10u);
        q = emit(q, 0x205, (2u << 28) | (28u << 16));
        q = emit(q, 0x206, 20u);                /* Loader 1: attr2 */
        q = emit(q, 0x207, 0x2u);
        q = emit(q, 0x208, (1u << 28) | (28u << 16));
        q = emit(q, 0x4F, 3u);                  /* 3 outputs */
        q = emit(q, 0x50, 0x03020100u);         /* o0 -> POSITION */
        q = emit(q, 0x51, 0x1F1F0D0Cu);         /* o1 -> TEXCOORD0 */
        q = emit(q, 0x52, 0x1F1F0F0Eu);         /* o2 -> TEXCOORD1 */
        q = emit(q, 0x2BD, 7u);
        q = emit(q, 0x2B9, 2u);
        q = emit(q, 0x2BB, 0x210u);
        words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
        words[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);
        words[2] = ins_common(0x13u, 0u, 0x02u, 0u, 2u, 0u);
        words[3] = 0x22u << 26;
        q = emit_program(q, words, 4);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit_viewport(q, 8, 8);
        q = emit(q, 0x228, 6u);
        q = emit(q, 0x80, (1u << 10) | ((uint32_t)sel << 8));
        q = emit(q, 0xA8, 8u);
        q = emit(q, 0xAC, (128u << 11));
        q = emit(q, 0xAD, 0u);
        q = t_emit_proctex_ramps(q, 0);
        q = emit_tev0(q, 6u, 6u, 0u);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
        {
            char msg[96];
            sprintf(msg, "Proctex texture3_coordinates=%d => Rot %d", sel, expect[sel]);
            check(mem[o + 3] == (unsigned char)expect[sel], msg);
        }
    }
}

static void test_fb_formats(ArmCpu *c, unsigned char *mem)
{
    static const struct {
        uint32_t fmt; int bpp; const char *name;
        unsigned char col[4]; unsigned char bytes[4];
    } cases[] = {
        {0, 4, "RGBA8",  {0x12, 0x34, 0x56, 0x78}, {0x78, 0x56, 0x34, 0x12}},
        {1, 3, "RGB8",   {0x12, 0x34, 0x56, 0xFF}, {0x56, 0x34, 0x12, 0x00}},
        {2, 2, "RGB5A1", {0xF8, 0x08, 0x10, 0xFF}, {0x45, 0xF8, 0x00, 0x00}},
        {3, 2, "RGB565", {0xF8, 0xFC, 0x10, 0xFF}, {0xE2, 0xFF, 0x00, 0x00}},
        {4, 2, "RGBA4",  {0xFF, 0x22, 0x33, 0x44}, {0x34, 0xF2, 0x00, 0x00}},
    };
    int i;
    for (i = 0; i < 5; i++) {
        uint32_t *q, size, o;
        uint32_t cst = (uint32_t)cases[i].col[0] | ((uint32_t)cases[i].col[1] << 8) |
                       ((uint32_t)cases[i].col[2] << 16) | ((uint32_t)cases[i].col[3] << 24);
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x200);
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_fb(q, 0x40000u, 8, 8, cases[i].fmt);
        q = emit_tev0(q, 0xEu, 0xEu, cst);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 2, 8, 8, cases[i].bpp);
        {
            char msg[96];
            int k, ok = 1;
            for (k = 0; k < cases[i].bpp; k++)
                if (mem[o + k] != cases[i].bytes[k]) ok = 0;
            sprintf(msg, "Color target format %s encoded (Azahar Encode%s)", cases[i].name,
                    cases[i].name);
            check(ok, msg);
        }
    }

}

static void test_logic_ops(ArmCpu *c, unsigned char *mem)
{
    static const unsigned s = 0x3C, d = 0x0F;
    uint32_t op;
    for (op = 0; op < 16u; op++) {
        uint32_t *q, size, o;
        unsigned e, r0;
        switch (op) {
        case 0: e = 0; break;
        case 1: e = s & d; break;
        case 2: e = s & (~d & 0xFFu); break;
        case 3: e = s; break;
        case 4: e = 0xFF; break;
        case 5: e = (~s) & 0xFFu; break;
        case 6: e = d; break;
        case 7: e = (~d) & 0xFFu; break;
        case 8: e = (~(s & d)) & 0xFFu; break;
        case 9: e = (s | d) & 0xFFu; break;
        case 10: e = (~(s | d)) & 0xFFu; break;
        case 11: e = (s ^ d) & 0xFFu; break;
        case 12: e = (~(s ^ d)) & 0xFFu; break;
        case 13: e = ((~s) & d) & 0xFFu; break;
        case 14: e = (s | (~d)) & 0xFFu; break;
        default: e = ((~s) | d) & 0xFFu; break;
        }
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
        mem[o + 0] = (unsigned char)d;
        mem[o + 1] = (unsigned char)d;
        mem[o + 2] = (unsigned char)d;
        mem[o + 3] = (unsigned char)d;
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit(q, 0x102, op);                /* LogicOp instead of blending */
        q = emit_tev0(q, 0xEu, 0xEu, 0x3C3C3C3Cu);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        r0 = mem[o + 3];
        {
            char msg[80];
            sprintf(msg, "LogicOp 0x%X: src 0x3C, dest 0x0F => 0x%02X", op, e);
            check(r0 == e, msg);
        }
    }
}

static void test_alpha_test(ArmCpu *c, unsigned char *mem)
{
    int pass;
    for (pass = 0; pass < 2; pass++) {
        uint32_t *q, size, o;
        uint32_t at = 1u | (pass ? (7u << 4) : (4u << 4)) | (0x40u << 8);
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 8, 8);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit(q, 0x104, at);                /* alpha_test enable/func/ref */
        q = emit_tev0(q, 0xEu, 0xEu, 0x40000000u);   /* alpha 0x40 */
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
 
        check(mem[o + 0] == (pass ? 0x40 : 0x00),
              pass ? "Alpha test GE 0x40 with alpha 0x40 => written"
                   : "Alpha test L 0x40 with alpha 0x40 => discarded");
    }
}

static void test_depth_stencil(ArmCpu *c, unsigned char *mem)
{
    uint32_t *q, size, o, dpo;
    /* 1) Write depth: z=0.5, DepthWrite without test. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(mem + 0x44000u, 0, 0x200);
    t_quad_vertices(c, VTX, -0.5f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x116, 3u);                    /* D24S8, RGBA8 */
    q = emit(q, 0x4D, f24raw(-1.0f));           /* viewport depth range */
    q = emit(q, 0x4E, f24raw(0.0f));           /* viewport depth near */
    q = emit(q, 0x11C, 0x44000u >> 3);
    q = emit(q, 0x115, 1u);                    /* allow_depth_stencil_write */
    q = emit(q, 0x11D, 0x40000u >> 3);
    q = emit(q, 0x11E, 8u | (7u << 12));
    q = emit(q, 0x107, 0x00000F00u | (1u << 12));   /* RGBA + depth write */
    q = emit(q, 0x102, 3u);
    q = emit(q, 0x113, 1u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);     /* red */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    dpo = t_fb_off(0x44000u, 1, 2, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[dpo + 0] == 0xFF && mem[dpo + 1] == 0xFF &&
          mem[dpo + 2] == 0x7F && mem[dpo + 3] == 0,
          "Depth write: z=0.5 => 0x7FFFFF in the D24S8 buffer");

    /* 2) Further away (z=0.75) with LessThan: discarded. */
    gpu_pica_reset();
    t_quad_vertices(c, VTX, -0.75f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x116, 3u);
    q = emit(q, 0x4D, f24raw(-1.0f));
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0x11C, 0x44000u >> 3);
    q = emit(q, 0x115, 1u);
    q = emit(q, 0x11D, 0x40000u >> 3);
    q = emit(q, 0x11E, 8u | (7u << 12));
    q = emit(q, 0x107, 0x00000F00u | (4u << 4) | 1u | (1u << 12));
    q = emit(q, 0x102, 3u);
    q = emit(q, 0x113, 1u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF00FF00u);     /* green */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[dpo + 2] == 0x7F,
          "Depth test LessThan: z=0.75 discarded, color/depth unchanged");

    /* 3) Closer (z=0.25): accepted. */
    gpu_pica_reset();
    t_quad_vertices(c, VTX, -0.25f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x116, 3u);
    q = emit(q, 0x4D, f24raw(-1.0f));
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0x11C, 0x44000u >> 3);
    q = emit(q, 0x115, 1u);
    q = emit(q, 0x11D, 0x40000u >> 3);
    q = emit(q, 0x11E, 8u | (7u << 12));
    q = emit(q, 0x107, 0x00000F00u | (4u << 4) | 1u | (1u << 12));
    q = emit(q, 0x102, 3u);
    q = emit(q, 0x113, 1u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF00FF00u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 3] == 0 && mem[o + 2] == 0xFF && mem[dpo + 2] == 0x3F,
          "Depth test LessThan: z=0.25 accepted (color+depth new)");

    /* 4) Stencil: Equal ref=1 with depth_pass=Zero, then a second draw. */
    mem[dpo + 3] = 1;                          /* Pre-set stencil */
    gpu_pica_reset();
    t_quad_vertices(c, VTX, -0.1f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x116, 3u);
    q = emit(q, 0x4D, f24raw(-1.0f));
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0x11C, 0x44000u >> 3);
    q = emit(q, 0x115, 1u);
    q = emit(q, 0x11D, 0x40000u >> 3);
    q = emit(q, 0x11E, 8u | (7u << 12));
    q = emit(q, 0x107, 0x00000F00u);           /* no depth test/write */
    q = emit(q, 0x105, 1u | (2u << 4) | (0xFFu << 8) | (1u << 16) | (0xFFu << 24));
    q = emit(q, 0x106, 0u | (0u << 4) | (1u << 8));
    q = emit(q, 0x102, 3u);
    q = emit(q, 0x113, 1u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFFFF0000u);     /* blue */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[dpo + 3] == 0 && mem[o + 1] == 0xFF,
          "Stencil Equal/Replace: pass sets stencil 0 and writes");

    /* Second draw: stencil 0 != ref 1 => no write. */
    gpu_pica_reset();
    t_quad_vertices(c, VTX, -0.1f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x116, 3u);
    q = emit(q, 0x4D, f24raw(-1.0f));
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0x11C, 0x44000u >> 3);
    q = emit(q, 0x115, 1u);
    q = emit(q, 0x11D, 0x40000u >> 3);
    q = emit(q, 0x11E, 8u | (7u << 12));
    q = emit(q, 0x107, 0x00000F00u);
    q = emit(q, 0x105, 1u | (2u << 4) | (0xFFu << 8) | (1u << 16) | (0xFFu << 24));
    q = emit(q, 0x106, 0u | (0u << 4) | (1u << 8));
    q = emit(q, 0x102, 3u);
    q = emit(q, 0x113, 1u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF00FF00u);     /* green */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 1] == 0xFF && mem[o + 2] == 0 && mem[dpo + 3] == 0,
          "Stencil test fails => color/stencil unchanged");
}

static void test_texture_type_and_tc2(ArmCpu *c, unsigned char *mem)
{
    /* Azahar pica/output_vertex.cpp: TEXCOORD2 are semantic 22/23; 16 is
       TEXCOORD0_W. sw_rasterizer.cpp TextureColor: only texture unit 0
       respects the type (Bits28..30), units 1/2 ignore it. */
    static const unsigned char red[4] = {0xFF, 0x00, 0x00, 0xFF};
    static const unsigned char green[4] = {0x00, 0xFF, 0x00, 0xFF};
    unsigned char *tile = mem + TEX;
    uint32_t *q, size, o, words[3];
    int v;

    /* 1) Unit 2 samples TEXCOORD2 (22/23): vertex shader puts attr2 into
          o1 with semantic 22/23. Texture red, only texel (7,0) green. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(tile, 0, 0x100);
    for (v = 0; v < 64; v++) t_tex_encode(tile, 0, (unsigned)v, red);
    t_tex_encode(tile, 0, (unsigned)t_morton(7, 0), green);
    {
        static const float p[3][2] = {{-1.0f, -1.0f}, {3.0f, -1.0f}, {-1.0f, 3.0f}};
        for (v = 0; v < 3; v++) {
            float f[12];
            memset(f, 0, sizeof(f));
            f[0] = p[v][0]; f[1] = p[v][1]; f[2] = 0.0f; f[3] = 1.0f;
            f[4] = 0.0f; f[5] = 0.0f; f[6] = 0.0f; f[7] = 1.0f;
            f[8] = 0.5f; f[9] = 0.5f; f[10] = 0.0f; f[11] = 1.0f;
            memcpy(mem + ((VTX3 + (uint32_t)v * 48u) & 0x1FFFFFFFu), f, sizeof(f));
        }
    }
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x200, VTX3 >> 3);
    q = emit(q, 0x201, 0xFFFu);                /* attr0..2: float, 4 components */
    q = emit(q, 0x202, 2u << 28);              /* 3 attributes */
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x0210u);               /* comps: attr0, attr1, attr2 */
    q = emit(q, 0x205, (3u << 28) | (48u << 16));
    q = emit(q, 0x2B9, 2u);
    q = emit(q, 0x2BB, 0x210u);                /* attr0->v0, attr1->v1, attr2->v2 */
    q = emit(q, 0x4F, 2u);
    q = emit(q, 0x50, 0x03020100u);            /* o0 = POSITION */
    q = emit(q, 0x51, 0x1F1F1716u);            /* o1 = TEXCOORD2 (22/23) */
    q = emit(q, 0x2BD, 3u);
    words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);   /* mov o0,v0 */
    words[1] = ins_common(0x13u, 0u, 0x02u, 0u, 1u, 0u);   /* mov o1,v2 */
    words[2] = 0x22u << 26;
    q = emit_program(q, words, 3);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit(q, 0x80, 1u << 2);                /* texture2_enable */
    q = emit(q, 0x9A, (8u << 16) | 8u);
    q = emit(q, 0x9B, 0u);
    q = emit(q, 0x9D, TEX >> 3);
    q = emit(q, 0x9E, 0u);                     /* RGBA8 */
    q = emit_viewport(q, 8, 8);
    q = emit(q, 0x228, 3u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 5u, 5u, 0u);              /* source Texture2 */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0x00 && mem[o + 1] == 0x00,
          "Texture2 uses TEXCOORD2 22/23 (0.5,0.5) => red");

    /* 2) Type 5 (Disabled) on unit 1 is ignored (only unit 0). */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(tile, 0, 0x100);
    for (v = 0; v < 64; v++) t_tex_encode(tile, 0, (unsigned)v, red);
    t_quad_vertices(c, VTX, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x80, 1u << 1);                /* texture1_enable */
    q = emit(q, 0x92, (8u << 16) | 8u);
    q = emit(q, 0x93, 5u << 28);               /* type = Disabled */
    q = emit(q, 0x95, TEX >> 3);
    q = emit(q, 0x96, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 4u, 4u, 0u);              /* source Texture1 */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0x00 && mem[o + 1] == 0x00,
          "Texture1 ignores type Disabled (3dbrew: only unit 0)");

    /* 3) Unit 0 with type Disabled returns (0,0,0,0). */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = emit(q, 0x80, 1u);                     /* texture0_enable */
    q = emit(q, 0x82, (8u << 16) | 8u);
    q = emit(q, 0x83, 5u << 28);               /* type = Disabled */
    q = emit(q, 0x85, TEX >> 3);
    q = emit(q, 0x8E, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);              /* source Texture0 */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    check(mem[o + 3] == 0 && mem[o + 2] == 0 && mem[o + 1] == 0 && mem[o + 0] == 0,
          "Texture0 with type Disabled => (0,0,0,0)");
}

static void test_fog(ArmCpu *c, unsigned char *mem)
{
    uint32_t *q, size, o;
    /* Azahar sw_rasterizer.cpp WriteFog + pica_core.cpp HandleSpecialReg:
     * Fog LUT entry = Bits13..23 value/2047, Bits0..12 signed diff/2047.
     * fog_index = (flip ? 1-depth : depth) * 128; index LUT + diff*fraction.
     * Fog color 0xE1 r/g/b = (0x10,0x20,0x30); source red (255,0,0,255). */

    /* 1) Value 1024/2047 at index 64 (depth 0.5, factor ~0.5):
       0xE6=64, 0xE8 writes exactly there, afterwards the offset is at 65. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, -0.5f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x4D, f24raw(-1.0f));          /* depth = -z */
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0xE6, 64u);
    q = emit(q, 0xE8, 1024u << 13);
    q = emit(q, 0xE1, 0x00302010u);
    q = emit(q, 0xE0, 5u);                     /* fog_mode = Fog */
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    check(gpu_pica_reg(0xE6) == 65u,
          "Fog LUT: 0xE8 writes at 0xE6 and increments the offset");
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0x17 && mem[o + 2] == 0x0F &&
          mem[o + 3] == 0x87,
          "Fog factor 1024/2047 blends source with fog color (~135,15,23)");

    /* 2) fog_flip: LUT[96] = factor 1.0. Depth 0.25 without flip -> index 32
       (LUT 0 => full fog color); with flip -> index 96 (source unchanged). */
    {
        int flip;
        for (flip = 0; flip < 2; flip++) {
            gpu_pica_reset();
            memset(mem + 0x40000u, 0, 0x100);
            t_quad_vertices(c, VTX, -0.25f, 0.0f, 0.0f, 1.0f, 1.0f);
            q = (uint32_t *)(mem + LIST);
            q = t_emit_quad(q, VTX, 8, 8);
            q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
            q = emit(q, 0x4D, f24raw(-1.0f));
            q = emit(q, 0x4E, f24raw(0.0f));
            q = emit(q, 0xE6, 96u);
            q = emit(q, 0xE8, 2047u << 13);
            q = emit(q, 0xE1, 0x00302010u);
            q = emit(q, 0xE0, 5u | ((uint32_t)flip << 16));
            q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
            q = emit(q, 0x22E, 0u);
            size = (uint32_t)((unsigned char *)q - (mem + LIST));
            gpu_run_pica_list(c, LIST, size);
            o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
            check(flip ? (mem[o + 3] == 0xFF && mem[o + 2] == 0x00 &&
                         mem[o + 1] == 0x00)
                       : (mem[o + 3] == 0x10 && mem[o + 2] == 0x20 &&
                          mem[o + 1] == 0x30),
                  flip ? "fog_flip: index 96 => source stays (factor 1)"
                       : "fog_flip: index 32 without entry => full fog color");
        }
    }

    /* 3) Fraction: depth = 32.5/128, LUT[32] = value 0, diff 2047 => 0.5. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, -0.25390625f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x4D, f24raw(-1.0f));
    q = emit(q, 0x4E, f24raw(0.0f));
    q = emit(q, 0xE6, 32u);
    q = emit(q, 0xE8, 0x7FFu);                 /* value 0, diff +1.0 */
    q = emit(q, 0xE1, 0x00302010u);
    q = emit(q, 0xE0, 5u);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    check(mem[o + 3] == 0x87 && mem[o + 2] == 0x10 && mem[o + 1] == 0x18,
          "Fog fraction: LUT difference * 0.5 => (135,16,24)");
}

static void test_blend(ArmCpu *c, unsigned char *mem)
{
    /* Source (128,64,32,192), destination (16,32,48,64), Add with
       SrcAlpha / OneMinusSrcAlpha (Azahar sw_framebuffer.cpp). */
    uint32_t *q, size, o;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x100, 1u << 8);               /* alphablend_enable */
    q = emit(q, 0x101, (0u) | (0u << 8) | (6u << 16) | (7u << 20) | (6u << 24) | (7u << 28));
    q = emit(q, 0x103, 0xFFFFFFFFu);
    q = emit_tev0(q, 0xEu, 0xEu, 0xC0204080u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    o = t_fb_off(0x40000u, 1, 2, 8, 8, 4);
    mem[o + 0] = 64; mem[o + 1] = 48; mem[o + 2] = 32; mem[o + 3] = 16;
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 3] == 100 && mem[o + 2] == 56 && mem[o + 1] == 35 && mem[o + 0] == 160,
          "Blending Add SrcAlpha/1-SrcAlpha => (100,56,35,160)");
}

/* ============ Addendum: register/pipeline deviations ============ */

static void t_pos4(ArmCpu *c, uint32_t off, float x, float y, float z)
{
    float f[4];
    f[0] = x; f[1] = y; f[2] = z; f[3] = 1.0f;
    memcpy(c->mem + ((VTX + off) & 0x1FFFFFFFu), f, sizeof(f));
}

/* Position program: attr0 (float4) -> v0 -> o0 -> POSITION. */
static uint32_t *t_emit_vs_pos(uint32_t *q)
{
    uint32_t w[2];
    q = emit(q, 0x2B9, 0u);
    q = emit(q, 0x2BB, 0u);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x2BD, 1u);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);   /* mov o0,v0 */
    w[1] = 0x22u << 26;
    q = emit_program(q, w, 2);
    return emit_swizzle0(q, swz_xyzw());
}

static uint32_t *t_emit_pos_setup(uint32_t *q)
{
    q = emit(q, 0x200, VTX >> 3);
    q = emit(q, 0x201, 0x0Fu);             /* attr0 float4 */
    q = emit(q, 0x202, 0u);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0u);
    q = emit(q, 0x205, (1u << 28) | (16u << 16));
    return t_emit_vs_pos(q);
}

static void test_vs_entrypoint(ArmCpu *c, unsigned char *mem)
{
    /* GPUREG_VSH_ENTRYPOINT 0x2BA Bits0..15: Azahar starts the interpreter
       at main_offset, not at pc=0. */
    uint32_t words[3], pack[3], *q, size;
    float pos[4];

    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x2BD, 1u);
    q = emit(q, 0x2C0, 0u);
    f24_pack3(1.0f, 0.0f, 0.0f, 0.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    f24_pack3(2.0f, 2.0f, 2.0f, 2.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    words[0] = ins_common(0x13u, 0u, 0x20u, 0u, 0u, 0u);   /* mov o0,c0 */
    words[1] = ins_common(0x13u, 0u, 0x21u, 0u, 0u, 0u);   /* mov o0,c1 */
    words[2] = 0x22u << 26;
    q = emit_program(q, words, 3);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit(q, 0x2BA, 1u);                /* Entry at word 1 */
    q = emit(q, 0x228, 1u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    check(pos[0] == 2.0f && pos[1] == 2.0f && pos[2] == 2.0f && pos[3] == 2.0f,
          "VS entrypoint 0x2BA=1 skips word 0 (c1 instead of c0)");
}

static void test_vs_dphi(ArmCpu *c, unsigned char *mem)
{
    /* DPHI (Opcode 0x18) is SrcInversed (nihstro:
       TwoArguments | SrcInversed): src1i = Bits14..18 (5 bits),
       src2i = Bits7..13 (7 bits). Here src1i = v0 (0x00),
       src2i = c0 (0x20). DPH/DPHI sets src1.w = 1.
       v0=(5,6,7,8), c0=(1,2,3,4) => 5*1+6*2+7*3+1*4 = 42.
       A non-inverted decode (src1=(instr>>12)&0x7F,
       src2=(instr>>7)&0x1F) instead reads v1 (unmapped, so 0)
       and v0 and yields 1*8 = 8. */
    uint32_t words[2], pack[3], *q, size;
    float pos[4], expect;

    gpu_pica_reset();
    t_pos4(c, 0, 5.0f, 6.0f, 7.0f);
    ((float *)(mem + ((VTX & 0x1FFFFFFFu))))[3] = 8.0f;
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit(q, 0x2C0, 0u);
    f24_pack3(1.0f, 2.0f, 3.0f, 4.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    words[0] = ins_common_inv(0x18u, 0u, 0x00u, 0x20u, 0u, 0u); /* dphi o0,v0,c0 */
    words[1] = 0x22u << 26;
    q = emit_program(q, words, 2);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit(q, 0x228, 1u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    expect = 5.0f * 1.0f + 6.0f * 2.0f + 7.0f * 3.0f + 1.0f * 4.0f;
    check(pos[0] == expect && pos[1] == expect &&
          pos[2] == expect && pos[3] == expect &&
          expect == 42.0f,
          "DPHI 0x18 inverted: src1i=v0 (5 bit), src2i=c0 (7 bit) => 42");
}

static void test_vs_inverted_ops(ArmCpu *c, unsigned char *mem)
{
    /* SGEI 0x1A and SLTI 0x1B use the same SrcInversed format as
       DPHI/DSTI (src1i 5 bits, src2i 7 bits). Expected value per component
       computed independently from the source values; in the non-inverted
       format src1=v1 (0) and src2=v0, so the result would differ. */
    static const uint32_t ops[2] = {0x1Au, 0x1Bu};
    static const float cvals[2][4] = {{1.0f, 2.0f, 3.0f, 4.0f},
                                      {6.0f, 6.0f, 8.0f, 9.0f}};
    static const float v0[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    int pass, i;

    for (pass = 0; pass < 2; pass++) {
        uint32_t words[2], pack[3], *q, size;
        float pos[4], expect[4];

        gpu_pica_reset();
        t_pos4(c, 0, v0[0], v0[1], v0[2]);
        ((float *)(mem + ((VTX & 0x1FFFFFFFu))))[3] = v0[3];
        q = (uint32_t *)(mem + LIST);
        q = t_emit_pos_setup(q);
        q = emit(q, 0x2C0, 0u);
        f24_pack3(cvals[pass][0], cvals[pass][1], cvals[pass][2],
                  cvals[pass][3], pack);
        q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]);
        q = emit(q, 0x2C1, pack[2]);
        words[0] = ins_common_inv(ops[pass], 0u, 0x00u, 0x20u, 0u, 0u);
        words[1] = 0x22u << 26;
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 1u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        gpu_pica_last_vertex(pos, NULL, NULL);
        for (i = 0; i < 4; i++) {
            int r = (ops[pass] == 0x1Au) ? (v0[i] >= cvals[pass][i])
                                         : (v0[i] < cvals[pass][i]);
            expect[i] = r ? 1.0f : 0.0f;
        }
        check(pos[0] == expect[0] && pos[1] == expect[1] &&
              pos[2] == expect[2] && pos[3] == expect[3],
              pass ? "SLTI 0x1B inverted: src1i=v0, src2i=c0 => (1,0,1,1)"
                   : "SGEI 0x1A inverted: src1i=v0, src2i=c0 => (1,1,1,1)");
    }
}

static void test_cull_keep_clockwise(ArmCpu *c, unsigned char *mem)
{
    int pass;
    for (pass = 0; pass < 2; pass++) {
        uint32_t *q, size, o;
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        if (pass) {   /* screen SignedArea > 0 */
            t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
            t_pos4(c, 16, 1.0f, -1.0f, 0.0f);
            t_pos4(c, 32, -1.0f, 1.0f, 0.0f);
        } else {      /* screen SignedArea < 0 */
            t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
            t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
            t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
        }
        q = (uint32_t *)(mem + LIST);
        q = t_emit_pos_setup(q);
        q = emit_viewport(q, 8, 8);
        q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit(q, 0x40, 1u);                 /* KeepClockWise */
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
        check(pass ? (mem[o + 3] == 0 && mem[o + 2] == 0 && mem[o + 1] == 0)
                   : (mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0),
              pass ? "Culling KeepClockWise: SignedArea>0 is discarded"
                   : "Culling KeepClockWise: SignedArea<0 is drawn");
    }
}

static void test_triangle_strip(ArmCpu *c, unsigned char *mem)
{
    uint32_t *q, size, o_lo, o_hi;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
    t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
    t_pos4(c, 48, 1.0f, 1.0f, 0.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit_viewport(q, 8, 8);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x40, 1u);                     /* KeepClockWise (A<0 is drawn) */
    q = emit(q, 0x25E, 1u << 8);               /* Strip */
    q = emit(q, 0x228, 4u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o_lo = t_fb_off(0x40000u, 2, 5, 8, 8, 4);
    o_hi = t_fb_off(0x40000u, 6, 3, 8, 8, 4);
    check(mem[o_lo + 3] == 0xFF && mem[o_hi + 3] == 0xFF,
          "Strip: second triangle (v2,v1,v3) has the same winding => both visible");

    /* State across draws: first 2 vertices, then the next 2 without
       restart. Without preserved assembler state, no triangle would result. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit_viewport(q, 8, 8);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x40, 1u);
    q = emit(q, 0x25E, 1u << 8);
    q = emit(q, 0x228, 2u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x22A, 2u);                    /* vertex_offset */
    q = emit(q, 0x228, 2u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o_lo + 3] == 0xFF && mem[o_hi + 3] == 0xFF,
          "Strip state is preserved across draws");

    /* 0x25F restart_primitive discards the buffered vertex. */
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x25F, 0u);
    q = emit(q, 0x22A, 2u);
    q = emit(q, 0x228, 2u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o_lo + 3] == 0 && mem[o_hi + 3] == 0,
          "0x25F restart_primitive: two vertices make no triangle");
}

static void test_immediate_topology(ArmCpu *c, unsigned char *mem)
{
    uint32_t *q, size, o_lo, o_hi, pack[3];
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x200, VTX >> 3);
    q = emit(q, 0x201, 0x0Fu);
    q = emit(q, 0x202, 0u);
    q = t_emit_vs_pos(q);
    q = emit_viewport(q, 8, 8);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x40, 1u);
    q = emit(q, 0x25E, 1u << 8);               /* Strip */
    q = emit(q, 0x242, 0u);                    /* 1 attribute per vertex */
    q = emit(q, 0x232, 0xFu);                  /* immediate mode */
    {
        static const float p[4][4] = {
            {-1.0f, -1.0f, 0.0f, 1.0f}, {-1.0f, 1.0f, 0.0f, 1.0f},
            {1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f, 1.0f}
        };
        int i;
        for (i = 0; i < 4; i++) {
            f24_pack3(p[i][0], p[i][1], p[i][2], p[i][3], pack);
            q = emit(q, 0x233, pack[0]);
            q = emit(q, 0x233, pack[1]);
            q = emit(q, 0x233, pack[2]);
        }
    }
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o_lo = t_fb_off(0x40000u, 2, 6, 8, 8, 4);
    o_hi = t_fb_off(0x40000u, 6, 2, 8, 8, 4);
    check(mem[o_lo + 3] == 0xFF && mem[o_hi + 3] == 0xFF,
          "Immediate mode uses the configured strip topology");
}

static void test_etc1(ArmCpu *c, unsigned char *mem)
{
    /* Known ETC1 block: individual mode, r1=0xF, g/b=0,
       table_subindexes Bit6 set. ETC1 subtile = x/4+2*(y/4),
       modifier index = 4*x+y (Azahar etc1.cpp/texture_decode.cpp). */
    static const uint64_t block = 0xF000000000000040ull;
    uint32_t *q, size, o;
    int i;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(mem + TEX, 0, 32);
    for (i = 0; i < 4; i++) memcpy(mem + TEX + i * 8u, &block, 8);
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 12, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);     /* texel (1,2) */
    check(mem[o + 3] == 0xFF && mem[o + 2] == 8 && mem[o + 1] == 8,
          "ETC1 known block: texel (1,2) => (255,8,8)");
    o = t_fb_off(0x40000u, 1, 6, 8, 8, 4);     /* texel (1,1) */
    check(mem[o + 3] == 0xFF && mem[o + 2] == 2 && mem[o + 1] == 2,
          "ETC1 Modifier-Index 4*x+y: Texel (1,1) => (255,2,2)");

    /* ETC1A4: alpha nibble at shift 4*((x%4)*4+(y%4)); for (1,2) therefore
       Bits24..27 = 7 => 0x77. A Morton index would yield 0 here. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(mem + TEX, 0, 64);
    for (i = 0; i < 4; i++) {
        uint64_t alpha = (uint64_t)7u << 24;   /* local (1,2) in each subtile */
        memcpy(mem + TEX + i * 16u, &alpha, 8);
        memcpy(mem + TEX + i * 16u + 8u, &block, 8);
    }
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 13, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 8 && mem[o + 1] == 8 && mem[o + 0] == 0x77,
          "ETC1A4: Alpha-Shift 4*((x%4)*4+(y%4)) => 0x77");
}

static void test_uniform_masks(ArmCpu *c, unsigned char *mem)
{
    /* Azahar HandleSpecialReg reads the masked register value for bool/int
       register value. A raw write of 0x100 with mask 0x1 must not set b8;
       a raw value of 2 with mask 0x2 must not set i0.x. */
    uint32_t words[4], pack[3], *q, size;
    float pos[4];

    /* Bool: b8 = 0 => else branch (c1). */
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x2BD, 1u);
    q = emit(q, 0x2C0, 0u);
    f24_pack3(1.0f, 0.0f, 0.0f, 0.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    f24_pack3(2.0f, 0.0f, 0.0f, 0.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    words[0] = ins_flow(0x27u, 1u, 2u, 8u, 0u, 0u);       /* ifu b8 */
    words[1] = ins_common(0x13u, 0u, 0x20u, 0u, 0u, 0u);
    words[2] = ins_common(0x13u, 0u, 0x21u, 0u, 0u, 0u);
    words[3] = 0x22u << 26;
    q = emit_program(q, words, 4);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit_h(q, 0x100u, 0x2B0u, 0x1u);   /* raw bit 8, mask byte 0 only */
    q = emit(q, 0x228, 1u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    check(pos[0] == 2.0f, "Bool uniform 0x2B0 uses the masked register value");

    /* Int: i0.x = 0 => loop body exactly once => r0 = 1+1 = 2. */
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x2BD, 1u);
    q = emit(q, 0x2C0, 0u);
    f24_pack3(1.0f, 1.0f, 1.0f, 1.0f, pack);
    q = emit(q, 0x2C1, pack[0]); q = emit(q, 0x2C1, pack[1]); q = emit(q, 0x2C1, pack[2]);
    words[0] = ins_common(0x13u, 0u, 0x20u, 0u, 0x10u, 0u);  /* mov r0,c0 */
    words[1] = ins_flow(0x29u, 0u, 2u, 0u, 0u, 0u);          /* loop i0 */
    words[2] = ins_common(0x00u, 0u, 0x20u, 0x10u, 0x10u, 0u); /* add r0,c0,r0 */
    words[3] = ins_common(0x13u, 0u, 0x10u, 0u, 0u, 0u);    /* mov o0,r0 */
    /* END as fifth word: emit_program needs 5 words. */
    {
        uint32_t w5[5];
        int i;
        for (i = 0; i < 4; i++) w5[i] = words[i];
        w5[4] = 0x22u << 26;
        q = emit_program(q, w5, 5);
    }
    q = emit_swizzle0(q, swz_xyzw());
    q = emit_h(q, 0x00000002u, 0x2B1u, 0x2u); /* raw x=2, mask byte 1 */
    q = emit(q, 0x228, 1u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    check(pos[0] == 2.0f, "Int uniform 0x2B1 uses the masked register value");
}

static void test_no_program(ArmCpu *c, unsigned char *mem)
{
    unsigned long long before;
    uint32_t *q, size;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, 1.0f, -1.0f, 0.0f);
    t_pos4(c, 32, 0.0f, 1.0f, 0.0f);
    before = gpu_pica_draw_count();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x200, VTX >> 3);
    q = emit(q, 0x201, 0x0Fu);
    q = emit(q, 0x202, 0u);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0u);
    q = emit(q, 0x205, (1u << 28) | (16u << 16));
    q = emit_viewport(q, 8, 8);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_draw_count() == before &&
          mem[t_fb_off(0x40000u, 4, 4, 8, 8, 4) + 3] == 0,
          "Without a vertex program nothing is drawn (no attribute fallback)");
}

static void test_fb_clamp(ArmCpu *c, unsigned char *mem)
{
    uint32_t *q, size;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0xAA, 0x3000);
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 16, 16);           /* viewport larger than FB */
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);      /* color target only 8x8 */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[t_fb_off(0x40000u, 1, 1, 8, 8, 4) + 3] == 0xFF,
          "Framebuffer clamp: pixel inside the 8x8 target is written");
    check(mem[0x40100u] == 0xAA && mem[0x40200u] == 0xAA,
          "Framebuffer clamp: no writing outside the color target");
}

/* ================= Fragment lighting + texture types (Azahar) =================
 * Expected values taken directly from tools/azahar:
 *   sw_lighting.cpp ComputeFragmentsColors, regs_lighting.h (0x140..0x1D9)
 *   pica_core.cpp HandleSpecialReg (LUT 0x1C5/0x1C8..0x1CF)
 *   sw_rasterizer.cpp TextureColor + sw_clipper.cpp ConvertCubeCoord
 *   output_vertex.cpp (Semantics 4..7 QUAT, 16 TEXCOORD0_W, 18..20 VIEW)
 */

/* Half float (f16) and f20 (Float<12,7>) for test vectors. */
static uint32_t f16raw(float v)
{
    int e;
    float m;
    uint32_t sign = 0;
    if (v == 0.0f) return 0;
    if (v < 0.0f) { sign = 0x8000u; v = -v; }
    m = frexpf(v, &e);
    return sign | ((uint32_t)(e - 1 + 15) << 10) |
           ((uint32_t)((m * 2.0f - 1.0f) * 1024.0f + 0.5f) & 0x3FFu);
}

static uint32_t f20raw(float v)
{
    int e;
    float m;
    uint32_t sign = 0;
    if (v == 0.0f) return 0;
    if (v < 0.0f) { sign = 0x80000u; v = -v; }
    m = frexpf(v, &e);
    return sign | ((uint32_t)(e - 1 + 63) << 12) |
           ((uint32_t)((m * 2.0f - 1.0f) * 4096.0f + 0.5f) & 0xFFFu);
}

/* Vertex program: attr0 -> POSITION, attr1 -> TEXCOORD0, attr2.x ->
   TEXCOORD0_W, attr2.yzw -> VIEW (18..20), attr3 -> QUATERNION (4..7). */
static uint32_t *t_emit_vs_light(uint32_t *q)
{
    uint32_t w[5];
    q = emit(q, 0x2B9, 3u);                /* max input attribute */
    q = emit(q, 0x2BB, 0x3210u);           /* attr0..3 -> v0..v3 */
    q = emit(q, 0x4F, 4u);                 /* 4 output attributes */
    q = emit(q, 0x50, 0x03020100u);        /* o0 -> POSITION */
    q = emit(q, 0x51, 0x1F1F0D0Cu);        /* o1 -> TEXCOORD0 */
    q = emit(q, 0x52, 0x14131210u);        /* o2 -> tc0_w + VIEW */
    q = emit(q, 0x53, 0x07060504u);        /* o3 -> QUATERNION */
    q = emit(q, 0x2BD, 0xFu);
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
    w[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);
    w[2] = ins_common(0x13u, 0u, 0x02u, 0u, 2u, 0u);
    w[3] = ins_common(0x13u, 0u, 0x03u, 0u, 3u, 0u);
    w[4] = 0x22u << 26;
    q = emit_program(q, w, 5);
    return emit_swizzle0(q, swz_xyzw());
}

/* Six quad vertices: pos float3, uv float2, [w,viewx,viewy,viewz] float4,
   quat float4; Stride 52. */
static void t_light_vertices(ArmCpu *c, uint32_t vtx, float z,
                             float u0, float v0, float u1, float v1,
                             float tc0_w, const float view[3], const float quat[4])
{
    static const float xy[6][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
    int i;
    for (i = 0; i < 6; i++) {
        float f[13];
        f[0] = xy[i][0];
        f[1] = xy[i][1];
        f[2] = z;
        f[3] = u0 + (xy[i][0] + 1.0f) * 0.5f * (u1 - u0);
        f[4] = v0 + (xy[i][1] + 1.0f) * 0.5f * (v1 - v0);
        f[5] = tc0_w;
        f[6] = view[0]; f[7] = view[1]; f[8] = view[2];
        f[9] = quat[0]; f[10] = quat[1]; f[11] = quat[2]; f[12] = quat[3];
        memcpy(c->mem + ((vtx + (uint32_t)i * 52u) & 0x1FFFFFFFu), f, sizeof(f));
    }
}

/* Like t_light_vertices, but vertex 0 uses q0 and all others q1.
   For the FlipQuaternionIfOpposite test (Azahar AddTriangle). */
static void t_light_vertices_q2(ArmCpu *c, uint32_t vtx, float z,
                                float tc0_w, const float view[3],
                                const float q0[4], const float q1[4])
{
    static const float xy[6][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
    int i;
    for (i = 0; i < 6; i++) {
        float f[13];
        const float *qq = (i == 0) ? q0 : q1;
        f[0] = xy[i][0];
        f[1] = xy[i][1];
        f[2] = z;
        f[3] = 0.5f;
        f[4] = 0.5f;
        f[5] = tc0_w;
        f[6] = view[0]; f[7] = view[1]; f[8] = view[2];
        f[9] = qq[0]; f[10] = qq[1]; f[11] = qq[2]; f[12] = qq[3];
        memcpy(c->mem + ((vtx + (uint32_t)i * 52u) & 0x1FFFFFFFu), f, sizeof(f));
    }
}

static uint32_t *t_emit_quad_light(uint32_t *q, uint32_t vtx, int vw, int vh)
{
    q = emit(q, 0x200, vtx >> 3);
    q = emit(q, 0x201, 0xFF7Bu);           /* 0:float3, 1:float2, 2:float4, 3:float4 */
    q = emit(q, 0x202, 3u << 28);          /* max_attribute_index = 3 */
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x3210u);           /* comps: attr0..3 */
    q = emit(q, 0x205, (4u << 28) | (52u << 16));
    q = emit(q, 0x228, 6u);
    q = t_emit_vs_light(q);
    return emit_viewport(q, vw, vh);
}

static void test_texcache_etc1(ArmCpu *c, unsigned char *mem)
{
    static const uint64_t block_red = 0xF000000000000040ull;
    static const uint64_t block_zero = 0x0000000000000040ull;
    uint32_t *q, size, o;
    int i;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(mem + TEX, 0, 64);
    for (i = 0; i < 4; i++) {
        uint64_t alpha = (uint64_t)7u << 24;
        memcpy(mem + TEX + i * 16u, &alpha, 8);
        memcpy(mem + TEX + i * 16u + 8u, &block_red, 8);
    }
    t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 13, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 8 && mem[o + 1] == 8,
          "Texture cache: ETC1A4 first draw red (r1=0xF)");

    /* Change the source tile in guest game memory (like an upload): the
       tile cache must discard the decoding. r1 0xF -> 0, so
       expected (8,8,8) instead of (255,8,8) with an otherwise identical block. */
    for (i = 0; i < 4; i++) memcpy(mem + TEX + i * 16u + 8u, &block_zero, 8);
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 8 && mem[o + 2] == 8 && mem[o + 1] == 8 && mem[o + 0] == 0x77,
          "Texture cache: changed source tile is decoded again");
}

static void test_lighting(ArmCpu *c, unsigned char *mem)
{
    static const float view[3] = {0.0f, 0.0f, 1.0f};
    static const float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};   /* identity */
    uint32_t *q, size, o;
    uint32_t base;

    /* --- A) Directional light +z, diffuse red => primary fragment red.
       Config0 (0x1C3 Bits4..7 = 0): Distribution0 supported, Fresnel not.
       config1 0x1C4: Spot (Bit8) and distance (Bit24) off for light 0,
       D0 LUT (Bit16) off. --- */
    base = 0x01010100u;
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);                     /* max_light_index 0 */
    q = emit(q, 0x1C3, 0u);                     /* Config0, no shadow/bump */
    q = emit(q, 0x1C4, base);                   /* Spot/Dist/D0 off */
    q = emit(q, 0x1D9, 0u);                     /* slot 0 -> light 0 */
    q = emit(q, 0x140, 0u);                     /* specular_0 */
    q = emit(q, 0x141, 0u);                     /* specular_1 */
    q = emit(q, 0x142, 255u << 20);             /* diffuse red (10 bits/255) */
    q = emit(q, 0x143, 0u);                     /* ambient */
    q = emit(q, 0x144, f16raw(0.0f) | (f16raw(0.0f) << 16));  /* Position x/y */
    q = emit(q, 0x145, f16raw(1.0f));           /* Position z = +1 (direction) */
    q = emit(q, 0x149, 1u);                     /* config: directional */
    q = emit_tev0(q, 1u, 1u, 0u);               /* source PrimaryFragment */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 &&
          mem[o + 0] == 0xFF,
          "Lighting: directional light +z, diffuse red => primary fragment red");

    /* --- B) Secondary fragment stays 0 (no specular). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 2u, 2u, 0u);               /* source SecondaryFragment */
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0,
          "Lighting: secondary fragment without specular => (0,0,0,255)");

    /* --- C) two_sided_diffuse (Bit1) with light -z: abs(dot)=1.
       Without Bit1, dot is clamped to 0 => only ambient (0) => black. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(-1.0f));          /* toward -z */
    q = emit(q, 0x149, 3u);                     /* directional + two_sided */
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0 && mem[o + 0] == 0xFF,
          "Lighting: two_sided_diffuse takes abs(dot) => red");
    {
        /* same list without two_sided: dot=-1 -> 0 */
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad_light(q, VTX, 8, 8);
        q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
        q = emit(q, 0x1C2, 0u);
        q = emit(q, 0x1C3, 0u);
        q = emit(q, 0x1C4, base);
        q = emit(q, 0x1D9, 0u);
        q = emit(q, 0x142, 255u << 20);
        q = emit(q, 0x145, f16raw(-1.0f));
        q = emit(q, 0x149, 1u);                 /* directional, no two_sided */
        q = emit_tev0(q, 1u, 1u, 0u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
        check(mem[o + 3] == 0x00 && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 && mem[o + 0] == 0xFF,
              "Lighting: without two_sided dot<0 is clamped to 0 => black");
    }

    /* --- D) Distance attenuation: point light at origin, view +z => length 1.
       scale 0.5 + bias 0 => sample_loc 0.5 => LUT type 16 index 128.
       LUT 4095 (=1.0) => distance factor 1 (red), LUT 0 => factor 0 (black).
       This covers the LUT upload 0x1C5/0x1C8 and the index increment. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x00010100u);            /* Spot + D0 off, distance ON */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x144, 0u);                     /* Position (0,0,0) */
    q = emit(q, 0x145, 0u);
    q = emit(q, 0x149, 0u);                     /* point light */
    q = emit(q, 0x14A, 0u);                     /* dist_atten_bias = 0 */
    q = emit(q, 0x14B, f20raw(0.5f));           /* dist_atten_scale = 0.5 */
    q = emit(q, 0x1C5, (16u << 8) | 128u);      /* type DistanceAttenuation, idx 128 */
    q = emit(q, 0x1C8, 4095u);                  /* value 1.0 */
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 && mem[o + 0] == 0xFF,
          "Lighting: distance LUT 0x1C5/0x1C8 type 16 idx 128 = 1.0 => light contributes");

    /* same configuration with LUT value 0 => distance fully attenuates */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x00010100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x144, 0u);
    q = emit(q, 0x145, 0u);
    q = emit(q, 0x149, 0u);
    q = emit(q, 0x14A, 0u);
    q = emit(q, 0x14B, f20raw(0.5f));
    q = emit(q, 0x1C5, (16u << 8) | 128u);
    q = emit(q, 0x1C8, 0u);                     /* value 0.0 */
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0x00 && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 && mem[o + 0] == 0xFF,
          "Lighting: distance LUT 0 => diffuse drops to 0 (only alpha remains)");

    /* --- E) Fresnel (Config1) sets diffuse alpha (Bits2/3 in 0x1C3).
       LUT type 3 (Fresnel) index 255 = 2048/4095 = 0.5001 => alpha 127.
       NH=1 (normal +z, light +z, view +z) => index 255, fraction 1. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, (1u << 4) | (1u << 2) | (1u << 3));  /* Config1 + alpha */
    q = emit(q, 0x1C4, 0x01010100u);            /* Spot/Dist/D0 off */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);             /* diffuse red */
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (3u << 8) | 255u);       /* type Fresnel, index 255 */
    q = emit(q, 0x1C8, 2048u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 && mem[o + 0] == 127,
          "Lighting: Fresnel LUT type 3 sets diffuse alpha 127");

    /* --- F) Bump mapping (NormalMap): support texture (128,128,128) =>
       perturbation (0.00392,0.00392,0.00392). With renorm:
       z = sqrt(1 - 2*0.00392^2) = 0.999985 => dot(light +z, normal) 0.999985
       => diffuse 254. Without renorm (Bit30) z stays 0.00392 => 0. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(mem + TEX, 0, 0x100);
    {
        unsigned char bump[4] = {128, 128, 128, 0};
        t_tex_encode(mem + TEX, 0, (unsigned)t_morton(4, 3), bump);
    }
    t_light_vertices(c, VTX, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f, 1.0f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x80, 1u);                      /* texture 0 on (bump source) */
    q = emit(q, 0x82, (8u << 16) | 8u);
    q = emit(q, 0x84, 0u);
    q = emit(q, 0x85, TEX >> 3);
    q = emit(q, 0x8E, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, (1u << 28));             /* bump_mode = NormalMap */
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 254 && mem[o + 2] == 0x00 && mem[o + 1] == 0x00 && mem[o + 0] == 0xFF,
          "Lighting: bump map normal map renormalizes z => diffuse 254");

    /* same setup without renorm (Bit30): z stays 0.00392 => 0 */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x80, 1u);
    q = emit(q, 0x82, (8u << 16) | 8u);
    q = emit(q, 0x84, 0u);
    q = emit(q, 0x85, TEX >> 3);
    q = emit(q, 0x8E, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, (1u << 30) | (1u << 28));/* NormalMap without renorm */
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] <= 1 && mem[o + 2] == 0 && mem[o + 1] == 0 && mem[o + 0] == 0xFF,
          "Lighting: bump map without renorm => diffuse ~0");
}

/* Review tests for the lighting/PICA package. Expectations independently
 * derived from Azahar: sw_lighting.cpp get_lut_value (abs branch, spot, D0/D1,
 * Reflect RGB, Clamp, global_ambient), sw_clipper.cpp
 * FlipQuaternionIfOpposite / ConvertCubeCoord, regs_lighting.h BumpMode. */
static void test_lighting_review(ArmCpu *c, unsigned char *mem)
{
    static const float view_z[3] = {0.0f, 0.0f, 1.0f};
    static const float view_nz[3] = {0.0f, 0.0f, -1.0f};
    static const float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    /* -(rotation 60 degrees about x) = (-sin30,0,0,-cos30): dot with identity < 0,
       but describes the same rotation as (sin30,0,0,cos30). */
    static const float quat_opp[4] = {-0.5f, 0.0f, 0.0f, -0.8660254f};
    uint32_t *q, size, o;
    uint32_t base = 0x01010100u;

    /* --- G) Abs LUT input LN = -1: without two_sided max(result,0)=0
       (index 0), with two_sided |result|=1 (index 255). LUT 0/255
       differ so that the abs branch is clearly exercised. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);                     /* Config0 */
    q = emit(q, 0x1C4, 0x01000100u);            /* Spot/Dist off, D0 on */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 3u);                     /* D0 input LN */
    q = emit(q, 0x140, 255u << 20);             /* specular_0 red */
    q = emit(q, 0x145, f16raw(-1.0f));          /* light toward -z: LN = -1 */
    q = emit(q, 0x149, 1u);                     /* directional, no two_sided */
    q = emit(q, 0x1C5, (0u << 8) | 0u);
    q = emit(q, 0x1C8, 0u);                     /* LUT[0][0] = 0 */
    q = emit(q, 0x1C5, (0u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);                  /* LUT[0][255] = 1.0 */
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0,
          "Lighting abs: LN=-1 without two_sided => max(0,-1)=0 => index 0 => black");

    /* same setup with two_sided_diffuse (lcfg Bit1): fabs(-1)=1 => red */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x01000100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 3u);
    q = emit(q, 0x140, 255u << 20);
    q = emit(q, 0x145, f16raw(-1.0f));
    q = emit(q, 0x149, 3u);                     /* directional + two_sided */
    q = emit(q, 0x1C5, (0u << 8) | 0u);
    q = emit(q, 0x1C8, 0u);
    q = emit(q, 0x1C5, (0u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0xFF,
          "Lighting abs: LN=-1 with two_sided => fabs => Index 255 => rot");

    /* --- H) Abs LUT input NH: light (0,sqrt3/2,1/2), view -z =>
       half=(0,sqrt3/2,-1/2), normalized NH=-1/2. Without two_sided => 0,
       with two_sided => 1/2 (index 127/128 depending on f16 rounding). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_nz, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x01000100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 0u);                     /* D0 input NH */
    q = emit(q, 0x140, 255u << 20);
    q = emit(q, 0x144, (uint32_t)f16raw(0.8660254f) << 16);
    q = emit(q, 0x145, f16raw(0.5f));
    q = emit(q, 0x149, 1u);                     /* no two_sided */
    q = emit(q, 0x1C5, (0u << 8) | 127u);
    q = emit(q, 0x1C8, 4095u);
    q = emit(q, 0x1C5, (0u << 8) | 128u);
    q = emit(q, 0x1C8, 4095u);
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0,
          "Lighting abs: NH=-1/2 without two_sided => max(0,...)=0 => black");

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x01000100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 0u);
    q = emit(q, 0x140, 255u << 20);
    q = emit(q, 0x144, (uint32_t)f16raw(0.8660254f) << 16);
    q = emit(q, 0x145, f16raw(0.5f));
    q = emit(q, 0x149, 3u);                     /* two_sided */
    q = emit(q, 0x1C5, (0u << 8) | 127u);
    q = emit(q, 0x1C8, 4095u);
    q = emit(q, 0x1C5, (0u << 8) | 128u);
    q = emit(q, 0x1C8, 4095u);
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0xFF,
          "Lighting abs: NH=-1/2 with two_sided => fabs => rot");

    /* --- I) Quaternion flip: v0 = identity, v1/v2 = -rotation(60 degrees about
       x). Without flip the triangle interpolates against the opposite orientation
       (normal tilts toward -z, dot<0 => black); with flip, at pixel (3,0) it gives
       pixel (3,0) ~26 degrees about x => dot ~0.897 => red ~228. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices_q2(c, VTX, 0.0f, 1.0f, view_z, quat, quat_opp);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);             /* diffuse red */
    q = emit(q, 0x145, f16raw(1.0f));           /* light +z */
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 3, 0, 8, 8, 4);
    check(mem[o + 3] >= 220 && mem[o + 3] <= 235 &&
          mem[o + 2] == 0 && mem[o + 1] == 0 && mem[o + 0] == 0xFF,
          "Lighting: FlipQuaternionIfOpposite => interpolation around x => diffuse ~228");

    /* --- J) bump_mode 3: unknown in Azahar, normal/tangent stay 0
       (only LOG_ERROR) => no diffuse, although bump texture and light are on. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    memset(mem + TEX, 0, 0x100);
    {
        unsigned char bump[4] = {128, 128, 128, 0};
        t_tex_encode(mem + TEX, 0, (unsigned)t_morton(4, 3), bump);
    }
    t_light_vertices(c, VTX, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x80, 1u);
    q = emit(q, 0x82, (8u << 16) | 8u);
    q = emit(q, 0x84, 0u);
    q = emit(q, 0x85, TEX >> 3);
    q = emit(q, 0x8E, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 3u << 28);               /* bump_mode 3 (unknown) */
    q = emit(q, 0x1C4, base);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0,
          "Lighting: bump_mode 3 => normal/tangent 0 => no diffuse");

    /* --- K) Multiple lights: two directional lights, diffuse red + green
       => Primary (255,255,0). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 1u);                     /* max_light_index = 1 */
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x03030300u);            /* Spot/Dist/D0/D1 off for 0+1 */
    q = emit(q, 0x1D9, 1u << 4);                /* Slot0 -> light0, Slot1 -> light1 */
    q = emit(q, 0x142, 255u << 20);             /* light0 diffuse red */
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x152, 255u << 10);             /* light1 diffuse green */
    q = emit(q, 0x155, f16raw(1.0f));
    q = emit(q, 0x159, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0xFF &&
          mem[o + 3] == 0xFF,
          "Lighting: two lights red+green => primary (255,255,0)");

    /* --- L) Spot attenuation: spot direction +z, light +z => SP=1 (index 255).
       Spot LUT type 8 value 2048/4095 => factor 0.5 => diffuse 127. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x03010000u);            /* Spot on, Dist/D0/D1 off */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 4u << 8);                /* spot input SP */
    q = emit(q, 0x142, 255u << 20);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x146, 0u);                     /* spot x/y = 0 */
    q = emit(q, 0x147, 2047u);                  /* spot z = +1 */
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (8u << 8) | 255u);       /* SpotlightAttenuation light 0 */
    q = emit(q, 0x1C8, 2048u);                  /* 2048/4095 = 0.5 */
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 127 && mem[o + 2] == 0 && mem[o + 1] == 0 && mem[o + 0] == 0xFF,
          "Lighting: spot LUT 0.5 (SP=1) => diffuse 127");

    /* --- M) D0/D1 specular: Config2 (Distribution0 and 1). D0=LUT 1.0
       on specular_0 (red), D1=LUT 0.5 on specular_1 (blue), Reflect
       Red = 1.0 => Secondary (255,0,127). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 2u << 4);                /* Config2 */
    q = emit(q, 0x1C4, 0x01000100u);            /* Spot/Dist off, D0/D1/RR on */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 3u | (1u << 4));         /* D0=LN, D1=VH */
    q = emit(q, 0x140, 255u << 20);             /* specular_0 red */
    q = emit(q, 0x141, 255u);                   /* specular_1 blue */
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (0u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);                  /* D0 = 1.0 */
    q = emit(q, 0x1C5, (1u << 8) | 255u);
    q = emit(q, 0x1C8, 2048u);                  /* D1 = 0.5 */
    q = emit(q, 0x1C5, (6u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);                  /* ReflectRed = 1.0 */
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 127 &&
          mem[o + 0] == 0xFF,
          "Lighting: D0 red 1.0 + D1 blue 0.5 + ReflectRed => (255,0,127)");

    /* --- N) Reflect RGB: Config4, D1 = 1.0, ReflectRed/Green/Blue off
       LUT type 6/5/4 = 1.0 / 0.5 / 0.25 => Secondary (255,127,63). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 4u << 4);                /* Config4 */
    q = emit(q, 0x1C4, base);                   /* D0 off, D1/RR/RG/RB on */
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, (3u << 16) | (1u << 20));/* RB=LN, RG=VH, RR=NH */
    q = emit(q, 0x141, (255u << 20) | (255u << 10) | 255u);  /* specular_1 white */
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (1u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);                  /* D1 = 1.0 */
    q = emit(q, 0x1C5, (6u << 8) | 255u);
    q = emit(q, 0x1C8, 4095u);                  /* ReflectRed = 1.0 */
    q = emit(q, 0x1C5, (5u << 8) | 255u);
    q = emit(q, 0x1C8, 2048u);                  /* ReflectGreen = 0.5 */
    q = emit(q, 0x1C5, (4u << 8) | 255u);
    q = emit(q, 0x1C8, 1024u);                  /* ReflectBlue = 0.25 */
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 3] == 255 && mem[o + 2] == 127 && mem[o + 1] == 63 &&
          mem[o + 0] == 0xFF,
          "Lighting: Reflect RGB 1.0/0.5/0.25 => Secondary (255,127,63)");

    /* --- O) Clamp highlights (config0 Bit27): light +x, normal +z =>
       dot=0. D0 LUT (NH=0.7071) yields 1.0; without clamp red, with clamp 0. --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 1u << 27);               /* clamp_highlights */
    q = emit(q, 0x1C4, 0x01000100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 0u);                     /* D0 = NH */
    q = emit(q, 0x140, 255u << 20);
    q = emit(q, 0x144, f16raw(1.0f));           /* light +x */
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (0u << 8) | 181u);
    q = emit(q, 0x1C8, 4095u);                  /* NH=0.7071 => 1.0 */
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0,
          "Lighting: clamp_highlights at dot=0 => Specular 0");

    /* same setup without clamp => specular red */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x01000100u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x1D1, 0u);
    q = emit(q, 0x140, 255u << 20);
    q = emit(q, 0x144, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit(q, 0x1C5, (0u << 8) | 181u);
    q = emit(q, 0x1C8, 4095u);
    q = emit_tev0(q, 2u, 2u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0 && mem[o + 3] == 0xFF,
          "Lighting: without clamp_highlights the specular stays red");

    /* --- P) Global ambient 0x1C0: green, light without diffuse/ambient =>
       Primary (0,255,0). --- */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_light_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, view_z, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit(q, 0x1C0, 255u << 10);             /* global_ambient green */
    q = emit(q, 0x1C2, 0u);
    q = emit(q, 0x1C3, 0u);
    q = emit(q, 0x1C4, 0x03030300u);
    q = emit(q, 0x1D9, 0u);
    q = emit(q, 0x145, f16raw(1.0f));
    q = emit(q, 0x149, 1u);
    q = emit_tev0(q, 1u, 1u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0 && mem[o + 2] == 0xFF &&
          mem[o + 3] == 0,
          "Lighting: global_ambient green => primary (0,255,0)");
}

static void test_texture_projection_cube(ArmCpu *c, unsigned char *mem)
{
    static const float view[3] = {0.0f, 0.0f, 1.0f};
    static const float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const unsigned char black[4] = {0, 0, 0, 0xFF};
    const unsigned char green[4] = {0, 0xFF, 0, 0xFF};
    unsigned char *tile = mem + TEX;
    uint32_t *q, size, o;
    int i;

    /* 1) Projection2D (type 3) + TEXCOORD0_W (semantic 16): u/v /= tc0_w.
       Texture 4x4 RGBA8, texel (1,2) green (sampler inverts t), rest
       black. Quad u/v constant 0.140625, tc0_w 0.5 -> u'=0.28125,
       s=t=int(1.125)=1. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(tile, 0, 0x200);
    for (i = 0; i < 16; i++)
        t_tex_encode(tile, 0, (unsigned)t_morton(i % 4, i / 4), black);
    t_tex_encode(tile, 0, (unsigned)t_morton(1, 2), green);
    t_light_vertices(c, VTX, 0.0f, 0.140625f, 0.140625f, 0.140625f, 0.140625f,
                     0.5f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 4, 4, 0, 3u << 28);  /* type Projection2D */
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0x00 && mem[o + 2] == 0xFF && mem[o + 3] == 0x00,
          "Projection2D: u/v /= tc0_w (0.5) => texel (1,2) green");

    /* Cross-check: type Texture2D with the same tc0_w ignores the division:
       u=0.140625*4=0.5625 -> s=0, t=0 -> row 3 (black). */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    t_light_vertices(c, VTX, 0.0f, 0.140625f, 0.140625f, 0.140625f, 0.140625f,
                     0.5f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 4, 4, 0, 0u);        /* type Texture2D */
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0x00 && mem[o + 2] == 0x00 && mem[o + 3] == 0x00,
          "Texture2D ignores tc0_w => texel (0,3) black");

    /* 2) Cube (type 1): (u,v,w)=(0.6,0.2,0.3) -> +X face, y=-v, z=u,
       u'=(-0.3/0.6)*0.5+0.5=0.25, v'=(-0.2/0.6)*0.5+0.5=0.3333
       => s=2, t=int(2.666)=2 -> row 5. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(tile, 0, 0x200);
    for (i = 0; i < 64; i++)
        t_tex_encode(tile, 0, (unsigned)i, black);
    t_tex_encode(tile, 0, (unsigned)t_morton(2, 5), green);
    t_light_vertices(c, VTX, 0.0f, 0.6f, 0.2f, 0.6f, 0.2f, 0.3f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 0, 1u << 28);  /* type TextureCube */
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 2] == 0xFF && mem[o + 1] == 0x00 && mem[o + 3] == 0x00 && mem[o + 0] == 0xFF,
          "TextureCube: +X face, y=-v, z=u => texel (2,5) green");

    /* Cross-check: Texture2D with (0.6,0.2) => s=4, t=1 -> row 6 (black). */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    t_light_vertices(c, VTX, 0.0f, 0.6f, 0.2f, 0.6f, 0.2f, 0.3f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 0, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0xFF && mem[o + 1] == 0x00 && mem[o + 2] == 0x00 && mem[o + 3] == 0x00,
          "Texture2D with the same coordinates => row 6 black");

    /* 3) Shadow2D (type 2): u/v /= tc0_w (not orthographic),
       shadow_z = |tc0_w|. Texel (4,3) with red 0x5A and z_ref 0.
       tc0_w=0.5 -> z_int=0x7FFFFF > 0 => Density 0. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(tile, 0, 0x200);
    for (i = 0; i < 64; i++)
        t_tex_encode(tile, 0, (unsigned)i, black);
    {
        unsigned char ref[4] = {0x5A, 0, 0, 0};
        t_tex_encode(tile, 0, (unsigned)t_morton(4, 3), ref);
    }
    t_light_vertices(c, VTX, 0.0f, 0.25f, 0.25f, 0.25f, 0.25f, 0.5f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 0, 2u << 28);  /* type Shadow2D */
    q = emit(q, 0x8B, 0u);                      /* orthographic=0, bias=0 */
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0 && mem[o + 3] == 0,
          "Shadow2D: z_ref 0 < z_int 0x7FFFFF => Density 0");

    /* Bias 0x400001 (Bits1..23) raises z_int to -1: z_ref 0 >= -1 => red. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    t_light_vertices(c, VTX, 0.0f, 0.25f, 0.25f, 0.25f, 0.25f, 0.5f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 0, 2u << 28);
    q = emit(q, 0x8B, 0x400001u << 1);          /* bias 0x400001 */
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0x5A && mem[o + 1] == 0x5A && mem[o + 3] == 0x5A,
          "Shadow2D: bias shifts z_int below z_ref => density 0x5A");

    /* 4) ShadowCube (type 4): +X face as above, shadow_z=|z|=0.6,
       texel (2,5) with red 0x44 and z_ref 0xFFFFFF => Density 0x44. */
    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x200);
    memset(tile, 0, 0x200);
    for (i = 0; i < 64; i++)
        t_tex_encode(tile, 0, (unsigned)i, black);
    {
        unsigned char ref[4] = {0x44, 0xFF, 0xFF, 0xFF};
        t_tex_encode(tile, 0, (unsigned)t_morton(2, 5), ref);
    }
    t_light_vertices(c, VTX, 0.0f, 0.6f, 0.2f, 0.6f, 0.2f, 0.3f, view, quat);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_quad_light(q, VTX, 8, 8);
    q = t_emit_tex(q, TEX, 8, 8, 0, 4u << 28);  /* type ShadowCube */
    q = emit(q, 0x8B, 0u);
    q = t_emit_fb(q, 0x40000u, 8, 8, 0u);
    q = emit_tev0(q, 3u, 3u, 0u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 4, 4, 8, 8, 4);
    check(mem[o + 0] == 0x44 && mem[o + 1] == 0x44 && mem[o + 2] == 0x44 &&
          mem[o + 3] == 0x44,
          "ShadowCube: Face +X, shadow_z 0.6, z_ref 0xFFFFFF => Density 0x44");
}

/* ================== Geometry shader (shader unit 3) ==================
 * Azahar geometry_pipeline.cpp / shader_unit.cpp (GeometryEmitter) /
 * regs_pipeline.h / pica_core.cpp: Registers 0x280..0x2AF (program 0x29B,
 * Swizzle 0x2A5, 0x289 input_buffer_config, 0x28A main_offset, 0x28B/0x28C
 * Input-Map, 0x28D output_mask), pipeline 0x229/0x244/0x24A/0x252/0x254 and
 * EMIT 0x2A / SETEMIT 0x2B (Bits0..1 vertex_id, Bit2 prim_emit, Bit3 winding).
 * Expected values come from the Azahar semantics, not from the port:
 * the three VS outputs fill the GS input buffer; the GS emits them in
 * the order of the EMITs; primitive assembly (topology shader) forms
 * the triangle from them. */

/* SETEMIT encoding (nihstro shader_bytecode.h). */
static uint32_t ins_setemit(uint32_t vertex_id, uint32_t prim_emit, uint32_t winding)
{
    return (0x2Bu << 26) | (vertex_id & 3u) | ((prim_emit & 1u) << 2) |
           ((winding & 1u) << 3);
}

static uint32_t *emit_gs_program(uint32_t *p, const uint32_t *words, int n)
{
    int i;
    p = emit(p, 0x29B, 0);
    for (i = 0; i < n; i++) p = emit(p, 0x29C, words[i]);
    return p;
}

static uint32_t *emit_gs_swizzle0(uint32_t *p, uint32_t w)
{
    p = emit(p, 0x2A5, 0);
    return emit(p, 0x2A6, w);
}

/* GS program: mov oX, vi + EMIT for i = 0..2; the last one with prim_emit. */
static int t_gs_words_emit3(uint32_t *w, uint32_t dest, int winding)
{
    int i, n = 0;
    for (i = 0; i < 3; i++) {
        w[n++] = ins_common(0x13u, 0u, (uint32_t)i, 0u, dest, 0u);
        w[n++] = ins_setemit((uint32_t)i, (i == 2) ? 1u : 0u,
                             (i == 2) ? (uint32_t)winding : 0u);
        w[n++] = 0x2Au << 26;
    }
    w[n++] = 0x22u << 26;
    return n;
}

/* Frame: viewport 8x8, TEV constant red, RGBA8 color target 8x8. */
static uint32_t *t_emit_fb_red8(uint32_t *q)
{
    q = emit_viewport(q, 8, 8);
    q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);
    return t_emit_fb(q, 0x40000u, 8, 8, 0u);
}

static void test_gs_point(ArmCpu *c, unsigned char *mem)
{
    uint32_t w[10], *q, size, o;
    int n;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
    t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);            /* VS: attr0->v0, o0->POSITION, mask 1 */
    q = emit(q, 0x229, 2u);             /* use_gs = Yes */
    q = emit(q, 0x24A, 0u);             /* 1 VS output attribute */
    q = emit(q, 0x251, 0u);
    q = emit(q, 0x252, 0u);             /* GSMode Point */
    q = emit(q, 0x25E, 3u << 8);        /* topology shader */
    q = emit(q, 0x289, 2u);             /* 3 GS input attributes */
    q = emit(q, 0x28B, 0x210u);         /* attr0->v0, attr1->v1, attr2->v2 */
    q = emit(q, 0x28C, 0u);
    q = emit(q, 0x28A, 0u);             /* GS entry at word 0 */
    q = emit(q, 0x28D, 1u);             /* GS output_mask = o0 */
    n = t_gs_words_emit3(w, 0u, 0);
    q = emit_gs_program(q, w, n);
    q = emit_gs_swizzle0(q, swz_xyzw());
    q = t_emit_fb_red8(q);
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
          "GS Point: 3 VS outputs fill the buffer, 3 EMITs => triangle");
}

static void test_gs_fixed_primitive(ArmCpu *c, unsigned char *mem)
{
    uint32_t w[10], *q, size, o;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
    t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit(q, 0x229, 2u);
    q = emit(q, 0x24A, 0u);
    q = emit(q, 0x251, 0u);
    q = emit(q, 0x252, 2u | (2u << 8)); /* FixedPrimitive, 3 Vertices, Stride 1 */
    q = emit(q, 0x25E, 3u << 8);
    q = emit(q, 0x289, 1u << 8);        /* input_to_uniform = 1 */
    q = emit(q, 0x28A, 0u);
    q = emit(q, 0x28D, 1u);
    /* FixedPrimitive: the vertex data are in the uniforms f[0..2],
       the program reads them as c0..c2. */
    w[0] = ins_common(0x13u, 0u, 0x20u, 0u, 0u, 0u);
    w[1] = ins_setemit(0u, 0u, 0u);
    w[2] = 0x2Au << 26;
    w[3] = ins_common(0x13u, 0u, 0x21u, 0u, 0u, 0u);
    w[4] = ins_setemit(1u, 0u, 0u);
    w[5] = 0x2Au << 26;
    w[6] = ins_common(0x13u, 0u, 0x22u, 0u, 0u, 0u);
    w[7] = ins_setemit(2u, 1u, 0u);
    w[8] = 0x2Au << 26;
    w[9] = 0x22u << 26;
    q = emit_gs_program(q, w, 10);
    q = emit_gs_swizzle0(q, swz_xyzw());
    q = t_emit_fb_red8(q);
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
          "GS FixedPrimitive: vertex data in uniforms f0..f2, 3 EMITs => triangle");
}

static void test_gs_variable_primitive(ArmCpu *c, unsigned char *mem)
{
    uint32_t w[10], *q, size, o;
    uint16_t idx[4];

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
    t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
    idx[0] = 3; idx[1] = 0; idx[2] = 1; idx[3] = 2;
    memcpy(mem + ((VTX + 0x300u) & 0x1FFFFFFFu), idx, sizeof(idx));
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit(q, 0x229, 2u | (1u << 31));   /* use_gs Yes + variable_primitive */
    q = emit(q, 0x24A, 0u);
    q = emit(q, 0x251, 0u);
    q = emit(q, 0x252, 1u);                /* GSMode VariablePrimitive */
    q = emit(q, 0x254, 3u);                /* 4 main vertices (all) */
    q = emit(q, 0x25E, 3u << 8);
    q = emit(q, 0x289, 1u << 8);           /* input_to_uniform = 1 */
    q = emit(q, 0x227, 0x300u | 0x80000000u);  /* u16 index buffer from base */
    q = emit(q, 0x28A, 0u);
    q = emit(q, 0x28D, 1u);
    /* f[0] = vertex count, f[1..3] = vertex data (c1..c3). */
    w[0] = ins_common(0x13u, 0u, 0x21u, 0u, 0u, 0u);
    w[1] = ins_setemit(0u, 0u, 0u);
    w[2] = 0x2Au << 26;
    w[3] = ins_common(0x13u, 0u, 0x22u, 0u, 0u, 0u);
    w[4] = ins_setemit(1u, 0u, 0u);
    w[5] = 0x2Au << 26;
    w[6] = ins_common(0x13u, 0u, 0x23u, 0u, 0u, 0u);
    w[7] = ins_setemit(2u, 1u, 0u);
    w[8] = 0x2Au << 26;
    w[9] = 0x22u << 26;
    q = emit_gs_program(q, w, 10);
    q = emit_gs_swizzle0(q, swz_xyzw());
    q = t_emit_fb_red8(q);
    q = emit(q, 0x228, 4u);                /* index 0 = vertex count, then 3 */
    q = emit(q, 0x22F, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
          "GS VariablePrimitive: first index = vertex count, data in f1..f3 => triangle");
}

/* 0x244 gs_unit_exclusive_configuration + program mirroring: at 0/0 unit
   3 shares the VS program (Azahar pica_core.cpp); at 1 its program stays
   empty and without EMIT no triangle results. */
static void test_gs_exclusive_program_share(ArmCpu *c, unsigned char *mem)
{
    int pass;
    for (pass = 0; pass < 2; pass++) {
        uint32_t w[11], *q, size, o;

        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
        t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
        t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x200, VTX >> 3);
        q = emit(q, 0x201, 0x0Fu);
        q = emit(q, 0x202, 0u);
        q = emit(q, 0x203, 0u);
        q = emit(q, 0x204, 0u);
        q = emit(q, 0x205, (1u << 28) | (16u << 16));
        q = emit(q, 0x244, pass ? 1u : 0u);   /* exclusive configuration */
        q = emit(q, 0x229, 0u);               /* GS off on upload */
        q = emit(q, 0x2B9, 0u);
        q = emit(q, 0x2BB, 0u);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);               /* VS output only o0 (position) */
        /* Shared program: VS writes o0, the GS emits o1. */
        w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);   /* mov o0,v0 */
        w[1] = ins_common(0x13u, 0u, 0x00u, 0u, 1u, 0u);   /* mov o1,v0 */
        w[2] = ins_setemit(0u, 0u, 0u);
        w[3] = 0x2Au << 26;
        w[4] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);   /* mov o1,v1 */
        w[5] = ins_setemit(1u, 0u, 0u);
        w[6] = 0x2Au << 26;
        w[7] = ins_common(0x13u, 0u, 0x02u, 0u, 1u, 0u);   /* mov o1,v2 */
        w[8] = ins_setemit(2u, 1u, 0u);
        w[9] = 0x2Au << 26;
        w[10] = 0x22u << 26;
        q = emit_program(q, w, 11);
        q = emit_swizzle0(q, swz_xyzw());
        /* Draw with active GS (point, 3 input attributes, output o1). */
        q = emit(q, 0x229, 2u);
        q = emit(q, 0x24A, 0u);
        q = emit(q, 0x251, 0u);
        q = emit(q, 0x252, 0u);
        q = emit(q, 0x25E, 3u << 8);
        q = emit(q, 0x289, 2u);
        q = emit(q, 0x28B, 0x210u);
        q = emit(q, 0x28C, 0u);
        q = emit(q, 0x28A, 0u);
        q = emit(q, 0x28D, 2u);               /* GS output_mask = o1 */
        q = t_emit_fb_red8(q);
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
        if (pass) {
            check(mem[o + 3] == 0 && mem[o + 2] == 0,
                  "GS exclusive (0x244=1): program not mirrored => no EMIT, no triangle");
        } else {
            check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
                  "GS program mirroring (0x244=0, 0x229=0 at upload) => EMIT runs");
        }
    }
}

/* SETEMIT winding inverts the winding of the next triangle in the topology shader
   triangle (Azahar primitive_assembly.cpp). With cull mode KeepClockWise
   (0x40=1) the triangle (-1,-1),(1,-1),(-1,1) is drawn only with winding=1. */
static void test_gs_winding(ArmCpu *c, unsigned char *mem)
{
    int pass;
    for (pass = 0; pass < 2; pass++) {
        uint32_t w[10], *q, size, o;
        int n;

        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
        t_pos4(c, 16, 1.0f, -1.0f, 0.0f);
        t_pos4(c, 32, -1.0f, 1.0f, 0.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_pos_setup(q);
        q = emit(q, 0x40, 1u);              /* Cull: clockwise only */
        q = emit(q, 0x229, 2u);
        q = emit(q, 0x24A, 0u);
        q = emit(q, 0x251, 0u);
        q = emit(q, 0x252, 0u);
        q = emit(q, 0x25E, 3u << 8);        /* topology shader */
        q = emit(q, 0x289, 2u);
        q = emit(q, 0x28B, 0x210u);
        q = emit(q, 0x28C, 0u);
        q = emit(q, 0x28A, 0u);
        q = emit(q, 0x28D, 1u);
        n = t_gs_words_emit3(w, 0u, pass);
        q = emit_gs_program(q, w, n);
        q = emit_gs_swizzle0(q, swz_xyzw());
        q = t_emit_fb_red8(q);
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
        if (pass) {
            check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
                  "GS SETEMIT winding=1 inverts the winding => triangle despite culling");
        } else {
            check(mem[o + 3] == 0 && mem[o + 2] == 0,
                  "GS without winding: winding stays, KeepClockWise discards the triangle");
        }
    }
}

/* Double output bank (Azahar shader_unit.h ShaderUnit::output/output_bank):
   EMIT reads the currently written bank and switches afterwards. An EMIT without
   write access therefore yields the values from two EMITs earlier; here this
   re-sets the previously emitted vertex 1 and the triangle is complete.
   Without the bank switch, the third vertex read would be C instead of B and the triangle
   degenerate (A,C,C) => no pixel. */
static void test_gs_output_bank(ArmCpu *c, unsigned char *mem)
{
    uint32_t w[12], *q, size, o;
    int n = 0;

    gpu_pica_reset();
    memset(mem + 0x40000u, 0, 0x100);
    t_pos4(c, 0, -1.0f, -1.0f, 0.0f);
    t_pos4(c, 16, -1.0f, 1.0f, 0.0f);
    t_pos4(c, 32, 1.0f, -1.0f, 0.0f);
    q = (uint32_t *)(mem + LIST);
    q = t_emit_pos_setup(q);
    q = emit(q, 0x229, 2u);
    q = emit(q, 0x24A, 0u);
    q = emit(q, 0x251, 0u);
    q = emit(q, 0x252, 0u);
    q = emit(q, 0x25E, 3u << 8);
    q = emit(q, 0x289, 2u);
    q = emit(q, 0x28B, 0x210u);
    q = emit(q, 0x28C, 0u);
    q = emit(q, 0x28A, 0u);
    q = emit(q, 0x28D, 1u);
    w[n++] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);   /* mov o0,v0 */
    w[n++] = ins_setemit(0u, 0u, 0u);
    w[n++] = 0x2Au << 26;
    w[n++] = ins_common(0x13u, 0u, 0x01u, 0u, 0u, 0u);   /* mov o0,v1 */
    w[n++] = ins_setemit(1u, 0u, 0u);
    w[n++] = 0x2Au << 26;
    w[n++] = ins_common(0x13u, 0u, 0x02u, 0u, 0u, 0u);   /* mov o0,v2 */
    w[n++] = ins_setemit(2u, 0u, 0u);
    w[n++] = 0x2Au << 26;
    w[n++] = ins_setemit(1u, 1u, 0u);                    /* prim_emit without write */
    w[n++] = 0x2Au << 26;
    w[n++] = 0x22u << 26;
    q = emit_gs_program(q, w, n);
    q = emit_gs_swizzle0(q, swz_xyzw());
    q = t_emit_fb_red8(q);
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
    check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
          "GS output bank: EMIT without writing reads the values from two EMITs ago");
}

/* Immediate mode (0x232 = 0xF, attributes via 0x233..0x235) goes through the geometry pipeline as in
 * Azahar PicaCore::DrawImmediate: first the
 * third immediate vertex fills the point buffer and starts the GS. The
 * SETEMIT winding of the GS therefore applies here too; without pipeline support
 * the immediate output would go directly into primitive assembly and
 * the cull mode KeepClockWise would discard the triangle.
 * Azahar immediate.Reset() (writing 0x232) sets
 * reset_geometry_pipeline; the next flush reconfigures the pipeline. */
static void test_gs_immediate(ArmCpu *c, unsigned char *mem)
{
    static const float pos[3][3] = {
        { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { -1.0f, 1.0f, 0.0f }
    };
    int pass;

    for (pass = 0; pass < 2; pass++) {
        uint32_t w[10], *q, size, o, pack[3];
        int n, v, i;

        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x100);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_pos_setup(q);
        q = emit(q, 0x40, 1u);              /* Cull: clockwise only */
        q = emit(q, 0x242, 0u);             /* 1 immediate attribute per vertex */
        q = emit(q, 0x229, 2u);
        q = emit(q, 0x24A, 0u);
        q = emit(q, 0x251, 0u);
        q = emit(q, 0x252, 0u);             /* Point */
        q = emit(q, 0x25E, 3u << 8);
        q = emit(q, 0x289, 2u);             /* 3 GS input attributes */
        q = emit(q, 0x28B, 0x210u);
        q = emit(q, 0x28C, 0u);
        q = emit(q, 0x28A, 0u);
        q = emit(q, 0x28D, 1u);
        n = t_gs_words_emit3(w, 0u, (uint32_t)pass);
        q = emit_gs_program(q, w, n);
        q = emit_gs_swizzle0(q, swz_xyzw());
        q = t_emit_fb_red8(q);
        /* Immediate mode: each three f24 words form one attribute (one vertex). */
        q = emit(q, 0x232, 0xFu);
        for (v = 0; v < 3; v++) {
            f24_pack3(pos[v][0], pos[v][1], pos[v][2], 1.0f, pack);
            for (i = 0; i < 3; i++) q = emit(q, 0x233u + (uint32_t)i, pack[i]);
        }
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        o = t_fb_off(0x40000u, 1, 5, 8, 8, 4);
        if (pass) {
            check(mem[o + 3] == 0xFF && mem[o + 2] == 0 && mem[o + 1] == 0,
                  "GS Immediate: 3 immediate vertices fill the buffer, winding=1 flips");
        } else {
            check(mem[o + 3] == 0 && mem[o + 2] == 0,
                  "GS Immediate without winding: KeepClockWise discards the triangle");
        }
    }
}

/* =============== Performance benchmark (diagnostics, PICA_BENCH=1) ===============
 * 2000 textured triangles (40x25 quads) across the whole upper screen
 * (400x240) in one PICA command list, one draw over 6000 vertices.
 * Three variants with identical grid:
 *   tex        texture + TEV, lighting off, no depth test (2D UI path)
 *   tex+light  additionally fragment lighting with one diffuse light source
 *   tex+depth  additionally D16 depth test (LessThan) with depth write
 * Measured is the wall-clock time per complete list (25% warm-up).
 * The benchmark does not change guest state and runs only with PICA_BENCH=1;
 * without the variable the output of tools/test_pica_c.py is unchanged. */

#define BENCH_MEM_SIZE 0x400000u
#define BENCH_FB       0x00040000u
#define BENCH_TEX      0x000A0000u
#define BENCH_VTX      0x000E0000u
#define BENCH_DEPTH    0x00100000u
#define BENCH_LIST     0x000FE000u
#define BENCH_QUADS_X  40
#define BENCH_QUADS_Y  25
#define BENCH_TRIS     (BENCH_QUADS_X * BENCH_QUADS_Y * 2)
#define BENCH_VERTS    (BENCH_TRIS * 3)

static double bench_now_ms(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#endif
}

/* Build the grid: 6 vertices per quad (position float3, UV float2, stride 20). */
static void bench_vertices(unsigned char *mem)
{
    int cx, cy, k;
    for (cy = 0; cy < BENCH_QUADS_Y; cy++) {
        for (cx = 0; cx < BENCH_QUADS_X; cx++) {
            uint32_t q = (uint32_t)(cy * BENCH_QUADS_X + cx);
            float x0 = -1.0f + 2.0f * (float)cx / (float)BENCH_QUADS_X;
            float x1 = -1.0f + 2.0f * (float)(cx + 1) / (float)BENCH_QUADS_X;
            float y0 = -1.0f + 2.0f * (float)cy / (float)BENCH_QUADS_Y;
            float y1 = -1.0f + 2.0f * (float)(cy + 1) / (float)BENCH_QUADS_Y;
            float u0 = (float)cx / (float)BENCH_QUADS_X;
            float u1 = (float)(cx + 1) / (float)BENCH_QUADS_X;
            float v0 = (float)cy / (float)BENCH_QUADS_Y;
            float v1 = (float)(cy + 1) / (float)BENCH_QUADS_Y;
            float xy[6][2] = {{x0, y0}, {x1, y0}, {x1, y1},
                              {x0, y0}, {x1, y1}, {x0, y1}};
            for (k = 0; k < 6; k++) {
                float f[5];
                uint32_t off = BENCH_VTX + (q * 6u + (uint32_t)k) * 20u;
                f[0] = xy[k][0];
                f[1] = xy[k][1];
                f[2] = 0.0f;
                f[3] = (xy[k][0] == x0) ? u0 : u1;
                f[4] = (xy[k][1] == y0) ? v0 : v1;
                memcpy(mem + off, f, sizeof(f));
            }
        }
    }
}

static uint32_t bench_build_list(unsigned char *mem, int lighting, int depth,
                                int texture, int fmt)
{
    uint32_t *q = (uint32_t *)(mem + BENCH_LIST);
    uint32_t *end;

    q = emit(q, 0x200, BENCH_VTX >> 3);
    q = emit(q, 0x201, 0x7B);              /* attr0 float3, attr1 float2 */
    q = emit(q, 0x202, 1u << 28);
    q = emit(q, 0x203, 0u);
    q = emit(q, 0x204, 0x210u);
    q = emit(q, 0x205, (3u << 28) | (20u << 16));
    q = emit(q, 0x206, 12u);
    q = emit(q, 0x207, 1u);
    q = emit(q, 0x208, (1u << 28) | (20u << 16));
    q = emit(q, 0x228, (uint32_t)BENCH_VERTS);
    q = t_emit_vs_basic(q);
    q = emit_viewport(q, 400, 240);
    if (texture) {
        q = t_emit_tex(q, BENCH_TEX, 256, 256, fmt, 0x00001100u);  /* Repeat */
        q = emit_tev0(q, 3, 3, 0);         /* color+alpha from texture 0 */
    } else {
        q = emit(q, 0x80, 0u);             /* texture 0 off */
        q = emit_tev0(q, 0, 0, 0);         /* color+alpha = vertex color */
    }
    q = t_emit_fb(q, BENCH_FB, 400, 240, 0u);
    if (lighting) {
        q = emit(q, 0x1C6, 0u);            /* lighting.disable = 0 */
        q = emit(q, 0x142, 0x000003FFu);   /* light 0 diffuse red */
        q = emit(q, 0x1C2, 0u);            /* max_light_index */
        q = emit(q, 0x1D9, 1u);            /* light 0 on */
    } else {
        q = emit(q, 0x1C6, 1u);            /* lighting off */
    }
    if (depth) {
        q = emit(q, 0x116, 0u);            /* D16 */
        q = emit(q, 0x11C, BENCH_DEPTH >> 3);
        q = emit(q, 0x107, 0x00001F40u);   /* test LessThan, mask, write */
    }
    q = emit(q, 0x22E, 0u);                /* Draw arrays */
    end = q;
    return (uint32_t)((unsigned char *)end - (mem + BENCH_LIST));
}

static void bench_one(unsigned char *mem, int lighting, int depth, int texture,
                      int fmt, const char *name)
{
    ArmCpu c;
    uint32_t size = bench_build_list(mem, lighting, depth, texture, fmt);
    double ms, best = 0.0;
    int i, frames = 8, warm = 2;
    uint32_t px = 400u * 240u;

    memset(&c, 0, sizeof(c));
    arm_cpu_init(&c, mem, BENCH_MEM_SIZE);
    gpu_pica_reset();
    memset(mem + BENCH_FB, 0, px * 4u);
    if (depth) {
        memset(mem + BENCH_DEPTH, 0xFF, px * 2u);
    }
    for (i = 0; i < warm + frames; i++) {
        double a, b;
        if (depth && i == warm) memset(mem + BENCH_DEPTH, 0xFF, px * 2u);
        a = bench_now_ms();
        gpu_run_pica_list(&c, BENCH_LIST, size);
        b = bench_now_ms();
        if (i == warm) best = b - a;
        else if (i > warm && b - a < best) best = b - a;
    }
    ms = best;
    printf("BENCH %-10s tris=%d px=%u  %.3f ms/frame  (%5.1f fps)  draws=%llu\n",
           name, BENCH_TRIS, px, ms, ms > 0.0 ? 1000.0 / ms : 0.0,
           gpu_pica_draw_count());
}

static int pica_bench(void)
{
    unsigned char *mem = (unsigned char *)malloc(BENCH_MEM_SIZE);
    int i;
    uint32_t *t;

    if (!mem) {
        printf("BENCH: out of memory\n");
        return 1;
    }
    memset(mem, 0, BENCH_MEM_SIZE);
    bench_vertices(mem);
    /* 256x256 RGBA8 texture with a pattern (all tiles filled). */
    t = (uint32_t *)(mem + BENCH_TEX);
    for (i = 0; i < 256 * 256; i++)
        t[i] = 0xFF000000u | ((uint32_t)(i * 2654435761u) >> 8);
    printf("BENCH PICA rasterizer: %d triangles, 400x240\n", BENCH_TRIS);
    bench_one(mem, 0, 0, 1, 0, "tex");
    bench_one(mem, 0, 0, 0, 0, "solid");
    bench_one(mem, 1, 0, 1, 0, "tex+light");
    bench_one(mem, 0, 0, 1, 13, "etc1a4");
    bench_one(mem, 0, 1, 1, 0, "tex+depth");
    free(mem);
    return 0;
}

/* Special register semantics from Azahar pica_core.cpp (HandleSpecialReg,
 * WriteInternalReg, GPU::WriteReg/SubmitCmdList) and PicaCore::InitializeRegs,
 * which is not covered by the render paths above. */
static void test_special_regs(ArmCpu *c, unsigned char *mem)
{
    const uint32_t REG = 0x1EB00000u;
    uint32_t *q, size;
    uint32_t pack[3];
    unsigned long long draws;
    int nops;

    /* InitializeRegs: gs.input_buffer_config = max_input_attribute_index 1
       (Bits0..3) + shader_mode VS (0xA0 in Bits24..31). */
    gpu_pica_reset();
    check(gpu_pica_reg(0x289) == 0x000000A1u,
          "Reset: 0x289 = 0xA1 (gs max_input_attribute_index 1, shader_mode VS)");

    /* irq_autostop is a full u32: the value 2 also stops the list
       (Azahar: if (regs.internal.irq_autostop)). */
    gpu_pica_reset();
    gpu_pica_set_irq_handler(test_irq);
    irq_count = 0;
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x034, 2u);
    q = emit(q, 0x010, 0x12345678u);       /* matches irq_compare */
    q = emit(q, 0x080, 0x55u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    nops = gpu_run_pica_list(c, LIST, size);
    check(nops == 2 && gpu_pica_reg(0x080) == 0u,
          "irq_autostop != 0 ends the list (not only bit 0)");
    check(irq_count == 1, "Finalize with matching irq_compare reports P3D");

    /* vs.output_mask (0x2BD) mirrors in split configuration the
       raw value as BitField<0,16> into 0x28D (Azahar Assign(value)). */
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x2BD, 0xAABBCCDDu);
    q = emit_h(q, 0x11223344u, 0x2BD, 0x1u);   /* only byte 0 masked */
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0x28D) == 0x00003344u,
          "vs.output_mask mirrors the raw value as a 16-bit field to 0x28D");
    gpu_pica_reset();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x244, 1u);                    /* exclusive configuration */
    q = emit(q, 0x2BD, 0x1234u);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0x28D) == 0u,
          "exclusive GS configuration prevents the output_mask mirroring");

    /* 0x232 > 0xF: Azahar discards the attribute (invalid VS default attribute
       index) and leaves setup.index unchanged; the port previously masked to
       4 bits and wrote attribute 0. */
    gpu_pica_reset();
    draws = gpu_pica_draw_count();
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x232, 0x10u);
    f24_pack3(1.0f, 2.0f, 3.0f, 4.0f, pack);
    q = emit(q, 0x233, pack[0]);
    q = emit(q, 0x233, pack[1]);
    q = emit(q, 0x233, pack[2]);
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0x232) == 0x10u && gpu_pica_draw_count() == draws,
          "0x232 > 0xF: attribute discarded, index stays");

    /* Trigger 0x23C from a list always does cmd_list.Reset: the old
       list ends, even at size 0, and there is no P3D. The trigger
       remains (unlike the GSP MMIO path) in the register. */
    gpu_pica_reset();
    irq_count = 0;
    q = (uint32_t *)(mem + LIST);
    q = emit(q, 0x238, 0u);                    /* size 0 */
    q = emit(q, 0x23A, LIST2 >> 3);
    q = emit(q, 0x23C, 1u);
    q = emit(q, 0x080, 0x55u);                 /* must not run anymore */
    size = (uint32_t)((unsigned char *)q - (mem + LIST));
    gpu_run_pica_list(c, LIST, size);
    check(gpu_pica_reg(0x080) == 0u,
          "Trigger with size 0 ends the running list");
    check(irq_count == 0, "Trigger with size 0 reports no P3D");
    check(gpu_pica_reg(0x23C) == 1u,
          "Trigger from the command list stays in the register");

    /* Valid trigger: the new list runs, the old list ends. */
    gpu_pica_reset();
    {
        uint32_t *q2 = (uint32_t *)(mem + LIST2);
        uint32_t size2;
        q2 = emit(q2, 0x080, 0x77u);
        size2 = (uint32_t)((unsigned char *)q2 - (mem + LIST2));
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x238, size2 >> 3);
        q = emit(q, 0x23A, LIST2 >> 3);
        q = emit(q, 0x23C, 1u);
        q = emit(q, 0x081, 0x66u);             /* must not run anymore */
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);
        check(gpu_pica_reg(0x080) == 0x77u && gpu_pica_reg(0x081) == 0u,
              "0x23C jumps into the new list and ends the old one");
    }

    /* GSP MMIO trigger (GPU::WriteReg -> SubmitCmdList): the list runs and
       the trigger is cleared afterwards. */
    gpu_pica_reset();
    {
        uint32_t *q2 = (uint32_t *)(mem + LIST2);
        uint32_t size2;
        q2 = emit(q2, 0x080, 0x99u);
        size2 = (uint32_t)((unsigned char *)q2 - (mem + LIST2));
        gpu_gsp_write_reg(c, REG + 0x4018E0u, size2 >> 3);   /* 0x238 */
        gpu_gsp_write_reg(c, REG + 0x4018E8u, LIST2 >> 3);   /* 0x23A */
        gpu_gsp_write_reg(c, REG + 0x4018F0u, 1u);           /* 0x23C */
        check(gpu_pica_reg(0x080) == 0x99u,
              "MMIO trigger executes the command list");
        check(gpu_pica_reg(0x23C) == 0u,
              "MMIO trigger is cleared after SubmitCmdList");

        /* A write whose mask does not contain the trigger must not start the
           list (GPU::SubmitCmdList checks config.trigger). */
        gpu_pica_reset();
        q2 = (uint32_t *)(mem + LIST2);
        q2 = emit(q2, 0x080, 0xBBu);
        size2 = (uint32_t)((unsigned char *)q2 - (mem + LIST2));
        gpu_gsp_write_reg(c, REG + 0x4018E0u, size2 >> 3);
        gpu_gsp_write_reg(c, REG + 0x4018E8u, LIST2 >> 3);
        gpu_gsp_write_reg_masked(c, REG + 0x4018F0u, 0u, 0x0000FF00u);
        check(gpu_pica_reg(0x080) == 0u && gpu_pica_reg(0x23C) == 0u,
              "MMIO write without trigger bit starts no list");
    }

    /* GX command 0x01 (GPU::Execute SubmitCmdList): address/size land in
       the command buffer registers, trigger 0 afterwards. Length 0 is valid:
       no execution, no P3D. */
    gpu_pica_reset();
    irq_count = 0;
    {
        uint32_t *q2 = (uint32_t *)(mem + LIST2);
        uint32_t size2;
        q2 = emit(q2, 0x080, 0xAAu);
        size2 = (uint32_t)((unsigned char *)q2 - (mem + LIST2));
        nops = gpu_gsp_submit_cmdlist_cmd(c, LIST2, size2);
        check(nops == 1 && gpu_pica_reg(0x080) == 0xAAu,
              "GX SubmitCmdList executes the list");
        check(gpu_pica_reg(0x238) == (size2 >> 3) &&
              gpu_pica_reg(0x23A) == (LIST2 >> 3) &&
              gpu_pica_reg(0x23C) == 0u,
              "GX SubmitCmdList writes addr/size and clears the trigger");
        gpu_pica_reset();
        nops = gpu_gsp_submit_cmdlist_cmd(c, LIST2, 0u);
        check(nops == 0 && irq_count == 0,
              "GX SubmitCmdList with length 0: no execution, no P3D");
    }
}

/* ================= Scissor-Test (0x065/0x066/0x067) =================
 /* Azahar sw_rasterizer.cpp: 0x065 mode (0 off, 1 Exclude, 3 Include),
 * 0x066 x1/y1, 0x067 x2/y2 (each inclusive). Include clips the
 * triangle's bounding box to the rectangle, Exclude lets through only pixels
 * outside. The rasterizer y axis, like the framebuffer,
 * runs from the bottom (display y = height-1-raster-y). */
static void test_scissor_rect(ArmCpu *c, unsigned char *mem)
{
    static const struct {
        uint32_t mode;
        int inside, outside_x, outside_y_hi, outside_y_lo;
        const char *name;
    } cases[] = {
        {3u, 1, 0, 0, 0, "Include"},
        {1u, 0, 1, 1, 1, "Exclude"},
        {0u, 1, 1, 1, 1, "Disabled"},
    };
    int i;
    for (i = 0; i < 3; i++) {
        uint32_t *q, size;
        uint32_t o;
        int red;
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 16u * 16u * 4u);
        t_quad_vertices(c, VTX, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = t_emit_quad(q, VTX, 16, 16);
        q = t_emit_fb(q, 0x40000u, 16, 16, 0u);
        q = emit_tev0(q, 0xEu, 0xEu, 0xFF0000FFu);   /* rot, alpha 255 */
        q = emit(q, 0x65, cases[i].mode & 3u);
        q = emit(q, 0x66, 4u | (4u << 16));          /* x1=4, y1=4 */
        q = emit(q, 0x67, 7u | (7u << 16));          /* x2=7, y2=7 incl. */
        q = emit(q, 0x22E, 0u);
        size = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(c, LIST, size);

        /* Raster (5,5) lies inside the rectangle; the display reads the same
           pixel position (framebuffer y is already mirrored from the bottom). */
        o = t_fb_off(0x40000u, 5, 5, 16, 16, 4);
        red = (mem[o + 3] == 0xFF);
        {
            char msg[96];
            sprintf(msg, "Scissor %s: pixel in the rectangle %s",
                    cases[i].name, cases[i].inside ? "written" : "excluded");
            check(red == cases[i].inside, msg);
        }
        /* x=2 lies left of the rectangle. */
        o = t_fb_off(0x40000u, 2, 5, 16, 16, 4);
        red = (mem[o + 3] == 0xFF);
        check(red == cases[i].outside_x,
              i == 0 ? "Scissor include: outside left stays black"
                     : "Scissor: outside left is written");
        /* y=13 lies above y2=7, y=2 below y1=4. */
        o = t_fb_off(0x40000u, 5, 13, 16, 16, 4);
        red = (mem[o + 3] == 0xFF);
        check(red == cases[i].outside_y_hi,
              i == 0 ? "Scissor include: above y2 stays black"
                     : "Scissor: above y2 is written");
        o = t_fb_off(0x40000u, 5, 2, 16, 16, 4);
        red = (mem[o + 3] == 0xFF);
        check(red == cases[i].outside_y_lo,
              i == 0 ? "Scissor include: below y1 stays black"
                     : "Scissor: below y1 is written");
    }
}

/* ========== Attribute loader/index buffer: VRAM base + FCRAM offset ==========
 * 0x200 is a physical base; the 0x203 data offset and the 0x227 index buffer
 * offset are added before the conversion. In the game, the base lies in the
 * VRAM window (0x18000000), the offset moves the data into FCRAM
 * (0x20000000). The port must therefore map the *sum*, not base and
 * offset separately (otherwise the offset ends up in the wrong window).
 * Test with its own memory up to 0x14001FFF (FCRAM -> linear heap). */
static void test_loader_vram_base_fcram_offset(void)
{
    const size_t big = 0x14002000u;
    unsigned char *bm = (unsigned char *)malloc(big);
    ArmCpu bc;
    uint32_t *q, size, w[2];
    float pos[4];
    float vv[3][3] = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    uint16_t idx[3] = {2, 0, 1};
    int vi;

    if (bm == NULL) {
        check(0, "VRAM base/FCRAM offset: memory for test missing");
        return;
    }
    arm_cpu_init(&bc, bm, (uint32_t)big);
    gpu_pica_reset();

    /* Vertex data: physical 0x18000000 + 0x08000040 = 0x20000040,
       i.e. guest 0x14000040. */
    for (vi = 0; vi < 3; vi++)
        memcpy(bm + 0x14000040u + (size_t)vi * 16u, vv[vi], sizeof(vv[vi]));
    memcpy(bm + 0x14000140u, idx, sizeof(idx));   /* index buffer 0x20000140 */

    q = (uint32_t *)(bm + LIST);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);       /* o0 -> POSITION */
    q = emit(q, 0x2BD, 1u);               /* output_mask: o0 */
    q = emit(q, 0x2B9, 0u);
    q = emit(q, 0x2BB, 0u);
    q = emit(q, 0x200, 0x03000000u);      /* (reg>>1)*16 = 0x18000000 (VRAM) */
    q = emit(q, 0x201, 0x0Bu);            /* attribute 0: float3 */
    q = emit(q, 0x202, 0u);               /* max_attribute_index 0 */
    q = emit(q, 0x203, 0x08000040u);      /* + Offset -> FCRAM 0x20000040 */
    q = emit(q, 0x204, 0u);               /* component 0 = attribute 0 */
    q = emit(q, 0x205, (1u << 28) | (16u << 16));
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);   /* mov o0, v0 */
    w[1] = 0x22u << 26;                                 /* END */
    q = emit_program(q, w, 2);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22E, 0u);
    size = (uint32_t)((unsigned char *)q - (bm + LIST));
    gpu_run_pica_list(&bc, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    check(pos[0] == 0.0f && pos[1] == 1.0f && pos[2] == 0.0f,
          "Loader: Basis VRAM 0x18000000 + Offset 0x08000040 -> FCRAM 0x20000040");

    /* Same mechanism for the index buffer 0x227 (u16). */
    gpu_pica_reset();
    q = (uint32_t *)(bm + LIST);
    q = emit(q, 0x4F, 1u);
    q = emit(q, 0x50, 0x03020100u);
    q = emit(q, 0x2BD, 1u);
    q = emit(q, 0x2B9, 0u);
    q = emit(q, 0x2BB, 0u);
    q = emit(q, 0x200, 0x03000000u);
    q = emit(q, 0x201, 0x0Bu);
    q = emit(q, 0x202, 0u);
    q = emit(q, 0x203, 0x08000040u);
    q = emit(q, 0x204, 0u);
    q = emit(q, 0x205, (1u << 28) | (16u << 16));
    w[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
    w[1] = 0x22u << 26;
    q = emit_program(q, w, 2);
    q = emit_swizzle0(q, swz_xyzw());
    q = emit(q, 0x227, 0x08000140u | (1u << 31));   /* u16, FCRAM 0x20000140 */
    q = emit(q, 0x228, 3u);
    q = emit(q, 0x22F, 0u);
    size = (uint32_t)((unsigned char *)q - (bm + LIST));
    gpu_run_pica_list(&bc, LIST, size);
    gpu_pica_last_vertex(pos, NULL, NULL);
    check(pos[0] == 1.0f && pos[1] == -1.0f && pos[2] == 0.0f,
          "Index buffer: base VRAM + offset 0x08000140 -> FCRAM 0x20000140");

    free(bm);
}

int main(void) {
    static unsigned char mem[0x100000];
    ArmCpu c;
    uint32_t *p;
    uint32_t size;
    uint32_t px, cx, cy;
    int i;

    memset(&c, 0, sizeof(c));
    memset(mem, 0, sizeof(mem));
    arm_cpu_init(&c, mem, sizeof(mem));
    /* Parallel rasterization: the expected values are the serial
     * Azahar semantic values; the test thereby proves pixel equality. */
    gpu_pica_set_raster_threads(3);

    /* Texture: 2x2 RGB8, all texels red. */
    for (i = 0; i < 4; i++) {
        /* RGB8 is stored as b,g,r in memory, as in Azahar (common/color.h). */
        mem[TEX + i * 3 + 0] = 0;
        mem[TEX + i * 3 + 1] = 0;
        mem[TEX + i * 3 + 2] = 255;
    }
    /* 3 vertices, stride 20: position float3, UV float2. */
    set_vertex(&c, 0, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f);
    set_vertex(&c, 20, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f);
    set_vertex(&c, 40, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f);

    p = (uint32_t *)(mem + LIST);
    p = emit(p, 0x200, VTX >> 3);          /* (reg>>1)*16 = VTX */
    p = emit(p, 0x201, 0x7B);              /* attr0 float3, attr1 float2 */
    p = emit(p, 0x202, 1u << 28);          /* max_attribute_index = 1 */
    p = emit(p, 0x203, 0);                 /* Loader 0: data_offset 0 */
    p = emit(p, 0x204, 0x210);             /* comp0..2 = attr 0,1,2 */
    p = emit(p, 0x205, (3u << 28) | (20u << 16));  /* cc=3, stride=20 */
    p = emit(p, 0x206, 12);                /* Loader 1: UV at +12 */
    p = emit(p, 0x207, 1);                 /* comp0 = attr 1 */
    p = emit(p, 0x208, (1u << 28) | (20u << 16));
    p = emit(p, 0x228, 3);                 /* num_vertices */
    p = emit(p, 0x80, 1);                  /* texture on (bit 0) */
    p = emit(p, 0x82, (2u << 16) | 2u);    /* 2x2 */
    p = emit(p, 0x85, TEX >> 3);
    p = emit(p, 0x8E, 1);                  /* RGB8 */
    p = t_emit_vs_basic(p);
    p = emit_viewport(p, 400, 240);        /* 0x41/0x43/0x68 */
    p = emit_tev0(p, 3, 0, 0);             /* TEV: color Texture0, alpha vertex */
    p = t_emit_fb(p, FB, 400, 240, 0u);    /* RGBA8 color target 0x11D..0x11E */
    p = emit(p, 0x22E, 0);                 /* draw trigger (arrays) */
    size = (uint32_t)((unsigned char *)p - (mem + LIST));

    memset(mem + FB, 0, 400u * 240u * 4u);
    gpu_set_fb(FB);
    gpu_set_fb_size(FB, 400, 240);
    gpu_run_pica_list(&c, LIST, size);

    check(gpu_pica_texture_bound() == 1, "0x80 bit 0 enables texture 0");
    check(gpu_pica_list_count() == 1, "one completed list counted");
    check(gpu_pica_draw_count() == 1, "one draw counted");
    check(gpu_get_fb_width() == 400 && gpu_get_fb_height() == 240,
          "Framebuffer 400x240");

    cx = t_fb_off(FB, 200, 120, 400, 240, 4);
    check(mem[cx + 3] == 255 && mem[cx + 2] == 0 && mem[cx + 1] == 0 && mem[cx + 0] == 255,
          "Center red (texture sampled via 0x200 loader/stride 16)");
    px = t_fb_off(FB, 399, 239, 400, 240, 4);
    check(mem[px + 3] == 0 && mem[px + 2] == 0 && mem[px + 1] == 0 && mem[px + 0] == 0,
          "Corner (399,239) outside the triangle stays black");

    /* Texture off: Azahar returns for a disabled texture unit
       0,0,0,0 (no white fallback); TEV source Texture0 becomes black. */
    p = (uint32_t *)(mem + LIST);
    p = emit(p, 0x80, 0);
    p = emit(p, 0x22E, 0);
    size = (uint32_t)((unsigned char *)p - (mem + LIST));
    gpu_run_pica_list(&c, LIST, size);
    check(gpu_pica_texture_bound() == 0, "0x80=0 disables texture 0");
    check(mem[cx + 3] == 0 && mem[cx + 2] == 0 && mem[cx + 1] == 0,
          "Center black without texture (TEV source Texture0 = 0)");

    /* ---- Address conversion physical -> guest linear memory ----
     * Azahar memory.h: VRAM_PADDR 0x18000000 / VRAM_VADDR 0x1F000000,
     * FCRAM_PADDR 0x20000000; the port places the linear heap at 0x14000000. */
    check(gpu_pica_phys_to_guest(0x18000000u) == 0x1F000000u,
          "VRAM 0x18000000 -> guest 0x1F000000");
    check(gpu_pica_phys_to_guest(0x18001234u) == 0x1F001234u,
          "VRAM offset is preserved");
    check(gpu_pica_phys_to_guest(0x20000000u) == 0x14000000u,
          "FCRAM 0x20000000 -> Linear-Heap 0x14000000");
    check(gpu_pica_phys_to_guest(0x20001234u) == 0x14001234u,
          "FCRAM offset is preserved");
    check(gpu_pica_phys_to_guest(0x1F000000u) == 0x1F000000u,
          "virtual VRAM address stays unchanged");
    check(gpu_pica_virt_to_phys(0x1F001234u) == 0x18001234u,
          "GSP: 0x1F001234 -> physical 0x18001234");
    check(gpu_pica_virt_to_phys(0x14001234u) == 0x20001234u,
          "GSP: 0x14001234 -> physical 0x20001234");
    check(gpu_pica_virt_to_phys(0x00005000u) == 0x00005000u,
          "unknown address stays unchanged");

    /* ---- Header mask + consecutive writes + 8-byte alignment ---- */
    gpu_pica_reset();
    p = (uint32_t *)(mem + LIST);
    p = emit_h(p, 0x11223344u, 0x250u, 0xFu);   /* write in full */
    p = emit_h(p, 0xAABBCCDDu, 0x250u, 0x5u);   /* only bytes 0 and 2 */
    /* group=1, 2 extra words: 0x240=value, 0x241/0x242 = extra. */
    p[0] = 0x11111111u;
    p[1] = 0x240u | (0xFu << 16) | (2u << 20) | (1u << 31);
    p += 2;
    p[0] = 0x22222222u;
    p[1] = 0x33333333u;
    p += 2;
    /* group=0, 2 extra words: 0x244 is written three times. */
    p[0] = 0x00000001u;
    p[1] = 0x244u | (0xFu << 16) | (2u << 20);
    p += 2;
    p[0] = 0x00000002u;
    p[1] = 0x00000003u;
    p += 2;
    /* group=1, 1 extra word -> record is 3 words long (pad word). */
    p[0] = 0x00000064u;
    p[1] = 0x246u | (0xFu << 16) | (1u << 20) | (1u << 31);
    p += 2;
    *p++ = 0x000000C8u;   /* 0x247 */
    *p++ = 0;             /* Pad */
    p = emit_h(p, 0x0000CAFEu, 0x248u, 0xFu);
    size = (uint32_t)((unsigned char *)p - (mem + LIST));
    check(gpu_run_pica_list(&c, LIST, size) > 0, "configuration list yields ops>0");
    check(gpu_pica_reg(0x250) == 0x11BB33DDu,
          "mask 0x5 writes only bytes 0 and 2");
    check(gpu_pica_reg(0x240) == 0x11111111u &&
          gpu_pica_reg(0x241) == 0x22222222u &&
          gpu_pica_reg(0x242) == 0x33333333u,
          "group=1 writes id, id+1, id+2");
    check(gpu_pica_reg(0x244) == 0x00000003u && gpu_pica_reg(0x245) == 0x00000000u,
          "group=0 writes the same register n times");
    check(gpu_pica_reg(0x246) == 0x00000064u && gpu_pica_reg(0x247) == 0x000000C8u,
          "group=1 with 1 extra word (pad word)");
    check(gpu_pica_reg(0x248) == 0x0000CAFEu,
          "record after pad word is read correctly");

    /* ---- 0x010 Finalize: P3D + irq_autostop ----
     * Azahar default irq_compare = 0x12345678, irq_autostop = 1. */
    gpu_pica_reset();
    irq_count = 0;
    gpu_pica_set_irq_handler(test_irq);
    p = (uint32_t *)(mem + LIST);
    p = emit(p, 0x020u, 0x12345678u);
    p = emit(p, 0x010u, 0x12345678u);   /* any_byte_match -> P3D */
    p = emit(p, 0x249u, 0xAAAAAAAAu);   /* must not execute after autostop */
    size = (uint32_t)((unsigned char *)p - (mem + LIST));
    gpu_run_pica_list(&c, LIST, size);
    check(irq_count == 1, "0x010 Finalize reports P3D");
    check(gpu_pica_reg(0x010) == 0x12345678u, "0x010 contains the written value");
    check(gpu_pica_reg(0x249) == 0x00000000u,
          "0x010 with irq_autostop stops the list");

    /* No match: irq_request without a common byte with irq_compare. */
    gpu_pica_reset();
    irq_count = 0;
    p = (uint32_t *)(mem + LIST);
    p = emit(p, 0x010u, 0x00000000u);
    p = emit(p, 0x249u, 0x00000055u);
    size = (uint32_t)((unsigned char *)p - (mem + LIST));
    gpu_run_pica_list(&c, LIST, size);
    check(irq_count == 0, "0x010 without byte match reports no P3D");
    check(gpu_pica_reg(0x249) == 0x00000055u,
          "list continues without an IRQ match");

    /* ---- Command buffer jump 0x238/0x23A/0x23C ----
     * Azahar GPU::SubmitCmdList/cmd_list.Reset: the new list replaces the
     * old one, its remainder is not executed. Addresses in the register are
     * physical; the test uses an already linear guest address. */
    gpu_pica_reset();
    irq_count = 0;
    {
        uint32_t *q = (uint32_t *)(mem + LIST2);
        uint32_t size2;
        int ops;
        q = emit_h(q, 0x5A5A5A5Au, 0x24Au, 0xFu);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST2));
        check(size2 == 8u, "jump list is 8 bytes long");

        p = (uint32_t *)(mem + LIST);
        p = emit_h(p, 0x00000006u, 0x240u, 0xFu);
        p = emit_h(p, size2 / 8u, 0x238u, 0xFu);        /* CMDBUF_SIZE0 */
        p = emit_h(p, LIST2 / 8u, 0x23Au, 0xFu);        /* CMDBUF_ADDR0 */
        p = emit_h(p, 0u, 0x23Cu, 0xFu);                /* CMDBUF_JUMP0 = 0 */
        p = emit_h(p, 0x00000BADu, 0x241u, 0xFu);       /* must not run */
        size = (uint32_t)((unsigned char *)p - (mem + LIST));
        ops = gpu_run_pica_list(&c, LIST, size);
        check(ops == 5, "jump counts 4 outer + 1 inner write");
        check(gpu_pica_reg(0x24A) == 0x5A5A5A5Au, "jump with trigger value 0 is executed");
        check(gpu_pica_reg(0x23C) == 0x00000000u, "trigger register keeps the value 0");
        check(gpu_pica_reg(0x241) == 0x00000000u,
              "rest of the old list after the jump is not executed");
    }

    /* ---- Vertex shader: float24 uniforms, program, output mapping ---- */
    {
        uint32_t words[2], pack[3], *q, size2;
        float pos[4], col[4], uv[2];

        gpu_pica_reset();
        memset(mem + LIST, 0, 0x800);
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);                 /* vs_output_total = 1 */
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */        /* x..w -> POSITION_X..W */
        q = emit(q, 0x2C0, 0u);                /* uniform index 0, float24 */
        f24_pack3(1.0f, 2.0f, 3.0f, 4.0f, pack);
        q = emit(q, 0x2C1, pack[0]);
        q = emit(q, 0x2C1, pack[1]);
        q = emit(q, 0x2C1, pack[2]);
        words[0] = ins_common(0x13u, 0u, 0x20u, 0u, 0u, 0u);  /* mov o0,c0 */
        words[1] = 0x22u << 26;                                /* end */
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 1u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        check(gpu_pica_vs_active() == 1, "VS program loaded via 0x2CB/0x2CC");
        check(gpu_pica_vs_uniform(0, 0) == 1.0f && gpu_pica_vs_uniform(0, 1) == 2.0f &&
              gpu_pica_vs_uniform(0, 2) == 3.0f && gpu_pica_vs_uniform(0, 3) == 4.0f,
              "float24 uniform c0 = (1,2,3,4) unpacked");
        check(gpu_pica_last_vertex(pos, col, uv) == 1, "VS draw yields vertex");
        check(pos[0] == 1.0f && pos[1] == 2.0f && pos[2] == 3.0f && pos[3] == 4.0f,
              "MOV o0,c0 + 0x050-Mapping => Position (1,2,3,4)");
        check(col[3] == 1.0f, "unmapped COLOR component stays 1.0");
    }

    /* ---- VS: attributes -> input register (0x2BB), ADD with swizzle ---- */
    {
        uint32_t words[2], pack[3], *q, size2;
        float pos[4];

        gpu_pica_reset();
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2B9, 0u);                /* max_input_attribute_index = 0 */
        q = emit(q, 0x2BB, 0u);                /* attribute 0 -> v0 */
        q = emit_attr0(q, VTX);
        { float vv[3]; vv[0] = 0.5f; vv[1] = 0.25f; vv[2] = 0.0f;
          memcpy(mem + VTX, vv, sizeof(vv)); }
        q = emit(q, 0x2C0, 0u);
        f24_pack3(1.0f, 2.0f, 3.0f, 4.0f, pack);
        q = emit(q, 0x2C1, pack[0]);
        q = emit(q, 0x2C1, pack[1]);
        q = emit(q, 0x2C1, pack[2]);
        words[0] = ins_common(0x00u, 0u, 0x20u, 0x00u, 0u, 0u);  /* add o0,c0,v0 */
        words[1] = 0x22u << 26;
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 1u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 1.5f && pos[1] == 2.25f && pos[2] == 3.0f && pos[3] == 5.0f,
              "ADD v0+c0 with xyzw swizzle => (1.5,2.25,3,5)");
    }

    /* ---- VS: LOOP + aL addressing (c[aL]) ---- */
    {
        uint32_t words[5], pack[3], *q, size2;
        float pos[4];
        int i;

        gpu_pica_reset();
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2B1, (2u) | (0u << 8) | (1u << 16));  /* i0: x=2,y=0,z=1 */
        q = emit(q, 0x2C0, 0u);
        for (i = 0; i < 4; i++) {
            float v = (i == 0) ? 1.0f : (i == 1) ? 2.0f : (i == 2) ? 4.0f : 0.0f;
            f24_pack3(v, v, v, v, pack);
            q = emit(q, 0x2C1, pack[0]);
            q = emit(q, 0x2C1, pack[1]);
            q = emit(q, 0x2C1, pack[2]);
        }
        words[0] = ins_common(0x13u, 0u, 0x23u, 0u, 0x10u, 0u);  /* mov r0,c3 */
        words[1] = ins_flow(0x29u, 0u, 2u, 0u, 0u, 0u);          /* loop i0 */
        words[2] = ins_common(0x00u, 0u, 0x20u, 0x10u, 0x10u, 3u);/* add r0,c[aL],r0 */
        words[3] = ins_common(0x13u, 0u, 0x10u, 0u, 0u, 0u);    /* mov o0,r0 */
        words[4] = 0x22u << 26;
        q = emit_program(q, words, 5);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 1u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 7.0f && pos[1] == 7.0f && pos[2] == 7.0f,
              "LOOP 3x ADD c[aL] (aL=0,1,2) => 1+2+4 = 7");
    }

    /* ---- VS: IFU/bool uniform (0x2B0) ---- */
    {
        uint32_t words[4], pack[3], *q, size2;
        float pos[4];

        gpu_pica_reset();
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2C0, 0u);
        f24_pack3(1.0f, 0.0f, 0.0f, 0.0f, pack);
        q = emit(q, 0x2C1, pack[0]);
        q = emit(q, 0x2C1, pack[1]);
        q = emit(q, 0x2C1, pack[2]);
        f24_pack3(0.0f, 1.0f, 0.0f, 0.0f, pack);
        q = emit(q, 0x2C1, pack[0]);
        q = emit(q, 0x2C1, pack[1]);
        q = emit(q, 0x2C1, pack[2]);
        words[0] = ins_flow(0x27u, 1u, 2u, 0u, 0u, 0u);            /* ifu b0 */
        words[1] = ins_common(0x13u, 0u, 0x20u, 0u, 0u, 0u);       /* mov o0,c0 */
        words[2] = ins_common(0x13u, 0u, 0x21u, 0u, 0u, 0u);       /* mov o0,c1 */
        words[3] = 0x22u << 26;
        q = emit_program(q, words, 4);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 1u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 0.0f && pos[1] == 1.0f,
              "IFU b0=0 jumps to else (c1)");
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x2B0, 1u);                /* bool uniform b0 = 1 */
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 1.0f && pos[1] == 0.0f,
              "IFU b0=1 executes the body (c0)");
    }

    /* ---- Index buffer 0x227 + 0x22F (u16) ---- */
    {
        uint32_t words[2], *q, size2;
        float pos[4];
        uint16_t idx[3];

        gpu_pica_reset();
        idx[0] = 2; idx[1] = 0; idx[2] = 1;
        memcpy(mem + VTX3 + 0x100, idx, sizeof(idx));
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2B9, 0u);
        q = emit(q, 0x2BB, 0u);
        q = emit_attr0(q, VTX3);
        { float vv[3][3] = {{-1.0f,-1.0f,0.0f},{1.0f,-1.0f,0.0f},{0.0f,1.0f,0.0f}};
          int vi; for (vi = 0; vi < 3; vi++) memcpy(mem + VTX3 + vi * 16, vv[vi], sizeof(vv[vi])); }
        words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);  /* mov o0,v0 */
        words[1] = 0x22u << 26;
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x227, 0x100u | (1u << 31));   /* Offset 0x100, u16 */
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22F, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 1.0f && pos[1] == -1.0f,
              "0x22F/u16 index {2,0,1}: last vertex is v1 = (1,-1)");
    }

    /* ---- Default attribute via 0x232/0x233 + attribute_mask ---- */
    {
        uint32_t words[2], pack[3], *q, size2;
        float pos[4];

        gpu_pica_reset();
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2B9, 0u);
        q = emit(q, 0x2BB, 0u);
        words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);  /* mov o0,v0 */
        words[1] = 0x22u << 26;
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x232, 0u);                /* default attribute index 0 */
        f24_pack3(0.5f, 0.25f, 0.0f, 1.0f, pack);
        q = emit(q, 0x233, pack[0]);
        q = emit(q, 0x233, pack[1]);
        q = emit(q, 0x233, pack[2]);
        q = emit(q, 0x200, VTX >> 3);
        q = emit(q, 0x201, 0xBu);
        q = emit(q, 0x202, (1u << 16) | 0u);   /* attr0 = default */
        q = emit(q, 0x228, 3u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 0.5f && pos[1] == 0.25f,
              "attribute_mask/default attribute 0x232 => POSITION (0.5,0.25)");
    }

    /* ---- Immediate mode 0x232=0xF: three attributes form one vertex ---- */
    {
        uint32_t words[2], pack[3], *q, size2;
        float pos[4];

        gpu_pica_reset();
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x4F, 1u);
        q = emit(q, 0x50, 0x03020100u);
        q = emit(q, 0x2BD, 1u);                /* output_mask: o0 */
        q = emit(q, 0x2B9, 0u);
        q = emit(q, 0x2BB, 0u);
        words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);
        words[1] = 0x22u << 26;
        q = emit_program(q, words, 2);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x242, 0u);                /* 1 attribute per vertex */
        q = emit(q, 0x232, 0xFu);              /* immediate mode */
        f24_pack3(-1.0f, -1.0f, 0.0f, 1.0f, pack);
        q = emit(q, 0x233, pack[0]); q = emit(q, 0x233, pack[1]); q = emit(q, 0x233, pack[2]);
        f24_pack3(1.0f, -1.0f, 0.0f, 1.0f, pack);
        q = emit(q, 0x233, pack[0]); q = emit(q, 0x233, pack[1]); q = emit(q, 0x233, pack[2]);
        f24_pack3(0.0f, 1.0f, 0.0f, 1.0f, pack);
        q = emit(q, 0x233, pack[0]); q = emit(q, 0x233, pack[1]); q = emit(q, 0x233, pack[2]);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        gpu_pica_last_vertex(pos, NULL, NULL);
        check(pos[0] == 0.0f && pos[1] == 1.0f,
              "Immediate mode 0x232=0xF processes vertex (0,1)");
    }

    /* ---- TEV constant color (source Constant + Replace) ----
     * Azahar sw_rasterizer.cpp get_source(Source::Constant) reads
     * const_color of the stage; Replace outputs source 1 unchanged. */
    {
        uint32_t *q, size2;
        gpu_pica_reset();
        memset(mem + FB, 0, 400u * 240u * 3u);
        set_vertex(&c, 0, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f);
        set_vertex(&c, 20, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f);
        set_vertex(&c, 40, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x200, VTX >> 3);
        q = emit(q, 0x201, 0xBu);              /* attr0 float3 */
        q = emit(q, 0x202, 0u);
        q = emit(q, 0x203, 0u);
        q = emit(q, 0x204, 0u);
        q = emit(q, 0x205, (1u << 28) | (20u << 16));
        q = t_emit_vs_basic(q);
        q = emit_viewport(q, 400, 240);
        q = emit_tev0(q, 0xEu, 0xEu, 0xFF304050u);  /* Constant, (r,g,b,a)=50,40,30,255 */
        q = emit(q, 0x228, 3u);
        q = t_emit_fb(q, FB, 400, 240, 0u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        cx = t_fb_off(FB, 200, 120, 400, 240, 4);
        check(mem[cx + 3] == 0x50 && mem[cx + 2] == 0x40 && mem[cx + 1] == 0x30,
              "TEV Constant/Replace writes (0x50,0x40,0x30)");
    }

    /* ---- Interpolated vertex color (VS o1 -> COLOR_RGBA senses) ----
     * Azahar: primary_color = perspective-correct interpolated vertex color
     * (GetInterpolatedAttribute), then u8 = round(f*255). */
    {
        uint32_t words[3], *q, size2;
        float v[6][4];
        int vi;
        gpu_pica_reset();
        memset(mem + FB, 0, 400u * 240u * 3u);
        set_vertex(&c, 0, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f);
        set_vertex(&c, 20, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f);
        set_vertex(&c, 40, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f);
        /* 3 vertices, stride 32: position float4 + color float4. */
        v[0][0] = -1.0f; v[0][1] = -1.0f; v[0][2] = 0.0f; v[0][3] = 1.0f;
        v[1][0] =  1.0f; v[1][1] = -1.0f; v[1][2] =      0.0f; v[1][3] = 1.0f;
        v[2][0] =  0.0f; v[2][1] =  1.0f; v[2][2] = 0.0f; v[2][3] = 1.0f;
        v[3][0] =  1.0f; v[3][1] =  0.0f; v[3][2] = 0.0f; v[3][3] = 1.0f;
        v[4][0] =  0.0f; v[4][1] =  1.0f; v[4][2] = 0.0f; v[4][3] = 1.0f;
        v[5][0] =  0.0f; v[5][1] =  0.0f; v[5][2] = 1.0f; v[5][3] = 1.0f;
        for (vi = 0; vi < 3; vi++)
            memcpy(mem + VTX3 + vi * 32, v[vi], 16),
            memcpy(mem + VTX3 + vi * 32 + 16, v[vi + 3], 16);
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x200, VTX3 >> 3);
        q = emit(q, 0x201, 0xFFu);             /* attr0+attr1 float4 */
        q = emit(q, 0x202, 1u << 28);          /* max_attribute_index = 1 */
        q = emit(q, 0x203, 0u);                /* loader: attr0 at +0 */
        q = emit(q, 0x204, 0x0010u);           /* comp0=attr0, comp1=attr1 */
        q = emit(q, 0x205, (2u << 28) | (32u << 16));
        q = emit(q, 0x2B9, 1u);                /* max_input_attr_index */
        q = emit(q, 0x2BB, 0x10u);             /* attr0->v0, attr1->v1 */
        q = emit(q, 0x4F, 2u);                 /* 2 outputs */
        q = emit(q, 0x50, 0x03020100u);        /* o0 -> POSITION xyzw */
        q = emit(q, 0x51, 0x0B0A0908u);        /* o1 -> COLOR_RGBA */
        q = emit(q, 0x2BD, 3u);                /* o0 + o1 */
        words[0] = ins_common(0x13u, 0u, 0x00u, 0u, 0u, 0u);  /* mov o0,v0 */
        words[1] = ins_common(0x13u, 0u, 0x01u, 0u, 1u, 0u);  /* mov o1,v1 */
        words[2] = 0x22u << 26;
        q = emit_program(q, words, 3);
        q = emit_swizzle0(q, swz_xyzw());
        q = emit(q, 0x228, 3u);
        q = emit_viewport(q, 400, 240);
        q = emit_tev0(q, 0u, 0u, 0u);          /* PrimaryColor, Replace */
        q = t_emit_fb(q, FB, 400, 240, 0u);
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        cx = t_fb_off(FB, 200, 120, 400, 240, 4);
        check(abs((int)mem[cx + 3] - 63) <= 2 &&
              abs((int)mem[cx + 2] - 64) <= 2 &&
              abs((int)mem[cx + 1] - 128) <= 2,
              "interpolated vertex color at the triangle center ~(63,64,128)");
        px = t_fb_off(FB, 399, 239, 400, 240, 4);
        check(mem[px + 3] == 0 && mem[px + 2] == 0 && mem[px + 1] == 0,
              "Corner (399,239) stays outside (no full-surface fill)");
    }

    /* ---- Configured color target 0x11C..0x11E (RGBA8, Morton, bottom->top) ----
     * Azahar sw_framebuffer.cpp DrawPixel: y = height_raw - y, 8x8-Morton,
     * Offset = morton(x,y,bpp) + (y & ~7) * width * bpp. */
    {
        uint32_t *q, size2;
        uint32_t off2;
        gpu_pica_reset();
        memset(mem + 0x40000u, 0, 0x40000u);
        set_vertex(&c, 0, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f);
        set_vertex(&c, 20, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f);
        set_vertex(&c, 40, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f);
        q = (uint32_t *)(mem + LIST);
        q = emit(q, 0x200, VTX >> 3);
        q = emit(q, 0x201, 0xBu);
        q = emit(q, 0x202, 0u);
        q = emit(q, 0x203, 0u);
        q = emit(q, 0x204, 0u);
        q = emit(q, 0x205, (1u << 28) | (20u << 16));
        q = t_emit_vs_basic(q);
        q = emit_viewport(q, 400, 240);
        q = emit_tev0(q, 0xEu, 0xEu, 0x10203040u);
        q = emit(q, 0x228, 3u);
        /* Color target: RGBA8, address 0x40000, 400x240, write mask RGBA. */
        q = emit(q, 0x117, 0u);                /* color_format RGBA8 */
        q = emit(q, 0x11D, 0x40000u >> 3);     /* color_buffer_address */
        q = emit(q, 0x11E, 400u | ((240u - 1u) << 12));
        q = emit(q, 0x107, 0x00000F00u);       /* red..alpha enable */
        q = emit(q, 0x102, 3u);                /* LogicOp Copy */
        q = emit(q, 0x113, 1u);                /* allow_color_write */
        q = emit(q, 0x22E, 0u);
        size2 = (uint32_t)((unsigned char *)q - (mem + LIST));
        gpu_run_pica_list(&c, LIST, size2);
        /* Pixel (200,120) -> y'=119; Morton: y%8=7 -> 0x2A, x%8=0,
           coarse_x=200 -> +1600; *4 bytes; plus (119&~7)*400*4. */
        off2 = 0x40000u + (42u + 1600u) * 4u + 112u * 400u * 4u;
        /* Azahar EncodeRGBA8: bytes = a,b,g,r (word 0xRRGGBBAA). */
        check(mem[off2 + 3] == 0x40 && mem[off2 + 2] == 0x30 &&
              mem[off2 + 1] == 0x20 && mem[off2 + 0] == 0x10,
              "Color target 0x11D/0x11E: RGBA8 a,b,g,r + Morton pixel correct");
    }

    test_textures(&c, mem);
    test_texture_morton(&c, mem);
    test_texture_wrap(&c, mem);
    test_texture_filter(&c, mem);
    test_proctex_combiner(&c, mem);
    test_proctex_clamp_shift(&c, mem);
    test_proctex_noise(&c, mem);
    test_proctex_alpha_filter(&c, mem);
    test_proctex_lut_upload(&c, mem);
    test_proctex_coordinates(&c, mem);
    test_fb_formats(&c, mem);
    test_logic_ops(&c, mem);
    test_alpha_test(&c, mem);
    test_depth_stencil(&c, mem);
    test_texture_type_and_tc2(&c, mem);
    test_fog(&c, mem);
    test_blend(&c, mem);
    test_vs_entrypoint(&c, mem);
    test_vs_dphi(&c, mem);
    test_vs_inverted_ops(&c, mem);
    test_cull_keep_clockwise(&c, mem);
    test_triangle_strip(&c, mem);
    test_immediate_topology(&c, mem);
    test_etc1(&c, mem);
    test_texcache_etc1(&c, mem);
    test_uniform_masks(&c, mem);
    test_no_program(&c, mem);
    test_fb_clamp(&c, mem);
    test_lighting(&c, mem);
    test_lighting_review(&c, mem);
    test_texture_projection_cube(&c, mem);
    test_gs_point(&c, mem);
    test_gs_fixed_primitive(&c, mem);
    test_gs_variable_primitive(&c, mem);
    test_gs_exclusive_program_share(&c, mem);
    test_gs_winding(&c, mem);
    test_gs_output_bank(&c, mem);
    test_gs_immediate(&c, mem);
    test_gpu_mmio(&c, mem);
    test_special_regs(&c, mem);
    test_scissor_rect(&c, mem);
    test_loader_vram_base_fcram_offset();

    printf("RESULT: %s\n", fails == 0 ? "OK" : "ERROR");
    {
        const char *b = getenv("PICA_BENCH");
        if (b && *b && *b != '0') {
            if (pica_bench() != 0) fails++;
        }
    }
    return fails == 0 ? 0 : 1;
}
