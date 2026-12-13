#ifndef HW_D3D11_H
#define HW_D3D11_H

#include <stddef.h>
#include <stdint.h>

/* D3D11 rasterizer for the PICA pipeline (milestone M9).
 *
 * Architecture (binding): vertex and geometry shaders keep running on
 * the CPU (runtime/gpu/gpu.c). This module only takes over rasterization
 * and the fragment pipeline (textures + TEV + alpha test + output merger
 * incl. blending/LogicOp/color mask + stencil + fog):
 *
 *   hw_begin_draw(state)  Set target/viewport/scissor/depth/TEV and
 *                         upload textures as needed
 *   hw_triangles(v, n)    Triangles in clip space (after VS/GS, before
 *                         clipping, already clipped in gpu.c) with output attributes
 *   hw_flush_to_guest()   Write color/depth buffers back to guest VRAM
 *                         (PICA format, 8x8 Morton, bottom to top)
 *
 * The software rasterizer remains the reference. Since M17 this module is the
 * default renderer of the port (runtime/main.c, `--renderer soft` disables
 * it; without D3D11 the port falls back to the software path).
 */

typedef struct {
    float pos[4];    /* Clip space (x,y,z,w), PICA convention z in [-w,0] */
    float color[4];  /* PrimaryColor (already abs/saturated) */
    float uv[3][2];  /* TEXCOORD0..2 (D3D interpolates perspective-correct) */
    float quat[4];   /* QUATERNION (fragment lighting, unnormalized) */
    float view[3];   /* VIEW (fragment lighting) */
    float tc0_w;     /* TEXCOORD0_W */
} HwVertex;

/* Fragment lighting per light source (values exactly as LightSlot in gpu.c,
 * computed there once per draw from 0x140..0x1D9). */
typedef struct {
    float position[3];
    float spot_dir[3];
    float spec0[3], spec1[3], diffuse[3], ambient[3];
    float dist_scale, dist_bias;
    uint32_t num;               /* Light number (spot LUT 8+num, distance LUT 16+num) */
    uint32_t lcfg;              /* LightSrc::config */
    uint32_t enables;           /* HW_LIGHT_* */
} HwLight;

#define HW_LIGHT_DIST     (1u << 0)
#define HW_LIGHT_SPOT     (1u << 1)
#define HW_LIGHT_D0       (1u << 2)
#define HW_LIGHT_D1       (1u << 3)
#define HW_LIGHT_FRESNEL  (1u << 4)
#define HW_LIGHT_SHADOW_P (1u << 5)
#define HW_LIGHT_SHADOW_S (1u << 6)
#define HW_LIGHT_RR       (1u << 7)
#define HW_LIGHT_RG       (1u << 8)
#define HW_LIGHT_RB       (1u << 9)

typedef struct {
    int enabled;                /* 0x1C6 bit0 == 0 */
    uint32_t config0, config1;  /* 0x1C3/0x1C4 */
    uint32_t config;            /* config0 bits 4..7 (LightingConfig) */
    uint32_t nlights;           /* max_light_index + 1 */
    float gal[3];               /* global_ambient */
    /* Same for all lights (0x1D0..0x1D2): inputs per sampler in the
     * order Spot, D0, D1, Fresnel, RR, RG, RB (4 bits each), abs flag per
     * sampler (bit i), scale per sampler. */
    uint32_t inputs;
    uint32_t abs_bits;
    float scale[7];
    HwLight light[8];
    /* LUTs (24 x 256, value + difference as float, precomputed exactly as in the
     * software path); lut_gen changes on every write. */
    const float *lut_val;
    const float *lut_diff;
    const uint32_t *lut_rowgen; /* Change counter per LUT (24) */
    uint32_t lut_gen;
} HwLighting;

/* One addressed texture (unit 0..2). offset/bytes refer to
 * HwDrawState.guest_mem; the module decodes the tiles itself. */
typedef struct {
    int enabled;                /* main_config 0x80 bit of the unit */
    uint32_t offset;            /* Guest-linear offset of the texture image */
    uint32_t bytes;             /* Tiles * tile size (0 = invalid) */
    uint32_t format;            /* PICA texture format 0..13 */
    uint32_t width, height;
    uint32_t wrap_s, wrap_t;    /* 0..7 like p_wrap_coord */
    uint32_t border_rgba;       /* 0xAABBGGRR (0x81) */
    uint32_t filter;            /* 0 Nearest, 1 Linear */
    uint32_t type;              /* 0 Texture2D, 3 Projection2D (unit 0), 5 Disabled */
    /* Magnification filter requested by the game (0x83 bit 1: 1 = linear).
     * The native pass ignores it (reference semantics: always nearest
     * texel, see filter); only the texture filter of the internal resolution
     * (hw_set_texture_filter) reads it. */
    uint32_t mag_linear;
} HwTexture;

typedef struct {
    /* Color target (guest pointer, already converted physical->linear) */
    unsigned char *color_mem;
    uint32_t color_size;        /* usable bytes from color_mem */
    uint32_t color_width;
    uint32_t color_height;
    uint32_t color_format;      /* 0 RGBA8, 1 RGB8, 2 RGB5A1, 3 RGB565, 4 RGBA4 */

    /* Depth target (0x11C); depth_mem == NULL = no write-back */
    unsigned char *depth_mem;
    uint32_t depth_size;
    uint32_t depth_format;      /* 0 D16, 2 D24, 3 D24S8 */
    int depth_test;
    int depth_write;
    uint32_t depth_func;        /* PICA 0..7 (Never..GreaterEqual) */

    /* Viewport 0x41/0x43/0x68, depth range 0x4D/0x4E */
    float viewport_half_w;
    float viewport_half_h;
    int viewport_corner_x;
    int viewport_corner_y;
    float depth_range;
    float depth_near;

    /* Scissor 0x65/0x66/0x67 (pixel coordinates, x2/y2 exclusive) */
    uint32_t scissor_mode;      /* 3 = Include; other modes: no scissor */
    int scissor_x1, scissor_y1, scissor_x2, scissor_y2;

    /* Cull 0x40 bits 0..1 (PICA signature, checked CPU-side in gpu.c) */
    uint32_t cull;

    /* Alpha test 0x104 */
    int alpha_test;
    uint32_t alpha_func;
    uint32_t alpha_ref;

    /* Output merger 0x100..0x107/0x113. Factors/equations with the
     * PICA enumeration values from Azahar regs_framebuffer.h; the D3D
     * translation happens in hw_d3d11.c. */
    int blend_enable;
    uint32_t blend_eq_rgb, blend_eq_a;      /* 0 Add, 1 Sub, 2 RevSub, 3 Min, 4 Max */
    uint32_t blend_src_rgb, blend_dst_rgb;  /* 0..14 */
    uint32_t blend_src_a, blend_dst_a;
    uint32_t blend_const;                   /* 0xAABBGGRR */
    uint32_t logic_op;                      /* 0..15, 3 = Copy */
    uint32_t color_write_mask;              /* Bit0..3 = r,g,b,a */
    int color_write_enable;                 /* 0x113 & 0xF != 0 */

    /* Depth/stencil test 0x105/0x106 (stencil only with D24S8) */
    int stencil_enable;
    uint32_t stencil_func, stencil_ref, stencil_input_mask, stencil_write_mask;
    uint32_t stencil_fail_op, stencil_zfail_op, stencil_pass_op;

    /* Fog 0xE0/0xE1/0xE6/0xE8..0xEF (LUT snapshot) */
    int fog_mode;
    int fog_flip;
    uint32_t fog_color;
    uint32_t fog_lut[128];

    /* TEV 0xC0..0xFD: per stage sources/modifiers/ops/const_color/scales,
     * plus combiner buffer mask (0xE0) and buffer color (0xFD). Semantics
     * exactly as p_tev in the software path. */
    uint32_t tev_src[6];
    uint32_t tev_mod[6];
    uint32_t tev_ops[6];
    uint32_t tev_cst[6];
    uint32_t tev_scl[6];
    uint32_t tev_buf_in;
    uint32_t tev_buf_color;

    /* Texture state; guest_mem != NULL is a prerequisite for textures. */
    unsigned char *guest_mem;
    uint32_t guest_size;
    /* Field kept for compatibility; hw_begin_draw reads the generation
     * itself AFTER the flush of a target change (render-to-texture). */
    uint32_t tex_generation;
    HwTexture tex[3];

    /* Fragment lighting 0x140..0x1D9 */
    HwLighting light;
} HwDrawState;

/* Device: NULL = hardware driver, fallback WARP; "warp" = forced WARP. */
int hw_init(const char *driver);
void hw_shutdown(void);
int hw_available(void);

/* Adopt state; if the target changed, it is flushed beforehand and the
 * guest contents reloaded. Return 0 on error. */
int hw_begin_draw(const HwDrawState *state);

/* Call at the start of every GX command list: checks via memcmp against a
 * shadow copy whether the guest CPU changed the color/depth target between the lists.
 * If so, the target is discarded and reloaded from the guest on the next draw
 * (otherwise the flush would overwrite the CPU bytes with the old D3D
 * state). */
void hw_list_begin(void);

/* Serial of the last fully adopted state (hw_begin_draw).
 * hw_continue_draw(serial) == 1 means: the state of this serial is still bound and valid
 * (no invalidation, same texture generation);
 * gpu.c then skips rebuilding and comparing the HwDrawState for each triangle. */
unsigned hw_draw_serial(void);
int hw_continue_draw(unsigned serial);

/* n triangles (n multiple of 3). Return 0 on error. */
int hw_triangles(const HwVertex *v, int n);

/* Write color/depth buffers back to guest VRAM (only if GPU results are really
 * outstanding since the last write); synchronous, waits for the GPU
 * (self-tests). The port uses hw_publish. */
int hw_flush_to_guest(void);

/* Work package 10: make the results of the current target visible to the guest without
 * waiting for the GPU (end of a command list, before P3D). The guest pages
 * are protected and only read back on first access (or hw_guest_access);
 * without hw_set_guest_alias immediately (like hw_flush_to_guest).
 * Return 1 if results were pending. */
int hw_publish(void);
/* Publish and discard the HW target state (before GX write operations
 * such as MemoryFill/transfers; the caller reports the regions
 * via hw_guest_access). */
void hw_release_target(void);
/* The caller accesses the guest bytes [p, p+len) directly (host pointer into
 * guest memory): mode 0 = read (pending results that changed anything there must be
 * written back first), mode 2 = partial write (write back each overlapping result first),
 * mode 1 =
 * full overwrite (discard fully covered results). why: diagnostics only
 * (HLE_RBTRACE). Return: pointer for the access (secondary view, if
 * present): pages shared with a neighboring target stay protected without
 * the access failing (kernel mode: ReadFile/WriteFile) or requesting the neighbor result.
 * All other accesses are caught by the page protection
 * and handled. */
unsigned char *hw_guest_access(const unsigned char *p, uint64_t len, int mode,
                               const char *why);
/* Secondary view of the guest memory (same pages under alias), through which
 * the write-back writes while the pages of the main view base are
 * still protected. Only then does hw_publish publish asynchronously. */
void hw_set_guest_alias(unsigned char *base, unsigned char *alias, size_t size);
/* MemoryFill over regions with pending results: hw_guest_fill_begin
 * acts like hw_guest_access(..., mode 1), but holds hw_lock and leaves the
 * pages of discarded results protected until the caller has written via the
 * returned pointer and calls hw_guest_access_done(). */
unsigned char *hw_guest_fill_begin(const unsigned char *p, uint64_t len, const char *why);
void hw_guest_access_done(void);

/* Before a guest write operation (MemoryFill, DisplayTransfer,
 * TextureCopy, software draw): first write pending GPU results to the
 * guest VRAM and then discard the HW target state, so the
 * next HW draw reloads the target from the guest. */
void hw_sync_guest(void);

/* Signal that the guest has already changed the buffer: discard the
 * HW target state without writing it back. */
void hw_invalidate_guest(void);

/* Signal that guest texture bytes have changed. */
void hw_invalidate_textures(void);

/* Only textures overlapping the guest range [offset, offset+bytes)
 * are rechecked on the next draw (GX write operations). */
void hw_invalidate_texture_range(uint32_t offset, uint32_t bytes);

/* Diagnostics: driver in use ("hardware"/"warp"), draws, flushes,
 * texture uploads. */
const char *hw_driver_name(void);
void hw_stats(unsigned long long *draws, unsigned long long *flushes);
/* hw_list_begin: held (guest unchanged) / newly loaded targets. */
void hw_target_sync_stats(unsigned long long *kept, unsigned long long *reloads);
unsigned long long hw_texture_uploads(void);
/* Diagnostics: uploads and wall time of the decoding (HLE_GTIME/HLE_HW_STATE). */
void hw_texture_stats(unsigned long long *uploads, unsigned long long *decode_us);
unsigned long long hw_depth_writes(void);
/* Full guest->D3D loads of the target (diagnostics for HW/SW switch). */
unsigned long long hw_target_loads(void);
/* Self-test: pixel coverage of a triangle according to the D3D11 rasterization rules, as
 * the overlap check during batching computes it (mask: w*h bytes,
 * 1 = covered). Return: number of covered pixels. */
int hw_cov_tri_mask(const HwVertex t[3], float half_w, float half_h,
                    int corner_x, int corner_y, int w, int h,
                    unsigned char *mask);
/* Texture upload: tile rows [trow0, trow1) of a PICA texture image of
 * width w to RGBA8 (out = pixel row trow0*8, row stride w*4 bytes). */
void hw_tex_decode_rows(const unsigned char *src, uint32_t fmt, uint32_t w,
                        uint32_t trow0, uint32_t trow1, unsigned char *out);
/* Uploads that replaced only the changed tile rows. */
unsigned long long hw_texture_partial_uploads(void);
/* D3D draws and early hand-offs to the GPU (ID3D11DeviceContext::
 * Flush every HW_SUBMIT_BATCHES draws, so the GPU does not only start during
 * the write-back). */
void hw_submit_stats(unsigned long long *batches, unsigned long long *submits);

/* ---- M17: internal resolution and display on the GPU -------------------
 * Guest-visible results (write-back, transfers) remain native and
 * unchanged; the internal resolution only affects the display.
 * Call hw_set_scale before the first draw (1..4, default 1). */
void hw_set_scale(int s);
int hw_scale(void);
/* Diagnostics (HLE_GXSTAT): sums in us since start - waiting for hw_lock
 * (frame output holds the lock) and for the read-back from the GPU (Map). */
void hw_diag_waits(unsigned long long *lock_us, unsigned long long *readback_us);
/* Texture filter only for the pass at internal resolution (scale >= 2,
 * "Texture filter"): applies where a 2D texture is sampled magnified
 * (one texel larger than an output pixel). The native
 * pass, write-back and everything guest-visible remain unchanged. */
#define HW_TEXFILTER_NONE   0
#define HW_TEXFILTER_LINEAR 1
#define HW_TEXFILTER_XBRZ   2
void hw_set_texture_filter(int mode);
int hw_texture_filter(void);
/* The filter variant is compiled in the background (~13 s); until then
 * the internal pass shows unfiltered output. on = 1: the first filtered
 * pass waits instead (--deterministic, self-test). */
void hw_texture_filter_sync(int on);
/* "none"/"linear"/"xbrz" -> HW_TEXFILTER_* (-1 = unknown) or back. */
int hw_texture_filter_parse(const char *name);
const char *hw_texture_filter_name(int mode);
/* Self-test: surface at internal resolution to color target color_mem as
 * RGBA8 (D3D orientation, row 0 at top) to out (cap bytes). Return 1 and
 * *w/*h = size, 0 = no surface. */
int hw_surface_read(const unsigned char *color_mem, unsigned char *out, int cap,
                    int *w, int *h);
/* After the CPU DisplayTransfer (gpu.c): compute the same transfer on the GPU from
 * the source's surface (if present and valid).
 * src/dst = host pointer into guest memory, sizes/flags as
 * register 0x302..0x304, extent = bytes written from dst. */
void hw_display_transfer(const unsigned char *src, const unsigned char *dst,
                         uint32_t in_size, uint32_t out_size, uint32_t flags,
                         uint32_t extent);
/* After the CPU TextureCopy (gpu.c): at internal resolution > 1, if the source
 * lies in a color target with a valid surface, keep the scaled copy of the
 * copied rows; the pass at internal resolution then samples textures that
 * contain the destination at internal resolution, as long as the destination
 * bytes are unchanged (otherwise native as before). Display only; guest memory
 * and the native pass are not affected. Also forgets older copies into the
 * written range. src/dst = host pointer into guest memory, the other
 * parameters as register 0x308..0x30A (widths/gaps in 16-byte units). */
void hw_texture_copy(const unsigned char *src, const unsigned char *dst, uint32_t size,
                     uint32_t in_w_raw, uint32_t in_gap_raw,
                     uint32_t out_w_raw, uint32_t out_gap_raw);
/* Before the CPU TextureCopy (gpu.c), like hw_display_transfer_defer: if the
 * whole source range lies inside exactly one not yet read-back RGBA8 color
 * result, the copy itself is published (GPU copy of the source; destination
 * range protected) and only computed with gpu_pica_texture_copy_buf on the first
 * access to the destination; textures sampling it get the rows from the GPU
 * copy. Return 1 = adopted (the caller neither copies nor reports source and
 * destination), 0 = as before. Parameters as hw_texture_copy. */
int hw_texture_copy_defer(const unsigned char *src, const unsigned char *dst, uint32_t size,
                          uint32_t in_w_raw, uint32_t in_gap_raw,
                          uint32_t out_w_raw, uint32_t out_gap_raw);
/* Follow-up step of work package 10, before the CPU DisplayTransfer (gpu.c): if
 * the whole source [src, src+ni) lies within exactly one not yet read-back RGBA8
 * color result, the transfer itself is published (GPU copy of the
 * source; target range [dst, dst+no) protected) and only computed with
 * gpu_pica_display_transfer_buf on first access to the target. Return 1 =
 * adopted (the caller does not compute the transfer and does not report source and
 * target), 0 = as before. */
int hw_display_transfer_defer(const unsigned char *src, uint64_t ni, const unsigned char *dst,
                              uint64_t no, uint32_t in_size, uint32_t out_size, uint32_t flags);
/* For main.c: 1 if the display of this framebuffer comes from a
 * GPU display surface whose guest bytes are still pending (the CPU image
 * then need not be decoded; that would force the read-back).
 * Parameters as hw_display_lookup. */
int hw_display_pending(const unsigned char *ptr, uint32_t stride, uint32_t fmt,
                       int columns, int rows);
/* For runtime/gpu/hw_present.c: context lock, device/context
 * (ID3D11Device* / ID3D11DeviceContext*) and the display surface
 * (ID3D11ShaderResourceView*, guest orientation: texel (x, y) = pixel x of the
 * framebuffer row y) of a framebuffer, only as long as its guest bytes
 * match the GPU transfer. lookup only under hw_lock(). */
void hw_lock(void);
void hw_unlock(void);
void *hw_d3d_device(void);
void *hw_d3d_context(void);
void *hw_display_lookup(const unsigned char *ptr, uint32_t stride, uint32_t fmt,
                        int columns, int rows, int *tex_w, int *tex_h);
void hw_display_stats(unsigned long long *gpu, unsigned long long *cpu);
/* Compile HLSL (ID3DBlob* or NULL). */
void *hw_compile_shader(const char *src, const char *entry, const char *profile);

#endif
