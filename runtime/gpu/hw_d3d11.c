/* D3D11 rasterizer for the PICA fragment pipeline.
 *
 * Only rasterization and the fragment pipeline run on the host GPU; vertex and
 * geometry shaders remain the CPU interpreter in runtime/gpu/gpu.c. The module
 * is a narrow interface (hw_d3d11.h); runtime/main.c enables it by
 * default (M17), `--renderer soft` creates no device.
 *
 * Scope:
 *   - Clip-space triangles with POSITION + PrimaryColor + TEXCOORD0..2
 *   - Viewport, scissor (include), depth test/write, alpha test
 *   - Color targets RGBA8/RGB8/RGB5A1/RGB565/RGBA4 in PICA tiling
 *   - Depth targets D16/D24/D24S8 in PICA tiling
 *   - Textures (unit 0..2, type 2D/Disabled): all PICA formats are
 *     decoded with the software decoder (gpu_pica_decode_texel, incl. ETC1/ETC1A4)
 *     to RGBA8 and uploaded. Cache with up to 32 textures (LRU),
 *     key (address, format, width/height, size); contents checked via
 *     FNV-1a once per command list per texture and after GX write
 *     accesses to the range, or HW write-back (generation).
 *   - Wrap/border like p_wrap_coord, nearest and linear (PICA filter bits).
 *   - TEV: one all-in-one pixel shader interprets the 6 stages from a
 *     constant buffer (sources, modifiers, combiners incl. Dot3, scaling,
 *     combiner buffer) with the same integer semantics as p_tev.
 *   - Output merger 0x100..0x107: blending (all factors/equations),
 *     LogicOp, alpha test, write masks. Blending runs natively via
 *     D3D11 blend states; blend cases (constant color + constant alpha in one
 *     draw, min/max with factors) and LogicOp are computed in the pixel shader against
 *     a copy of the target (exactly as sw_framebuffer.cpp).
 *   - Stencil 0x105/0x106 via D3D11 depth-stencil state (D24S8).
 *   - Fog 0xE0/0xE1/0xE8..0xEF as in WriteFog in the software path.
 *   - Fragment lighting 0x140..0x1D9 in the pixel shader (light_frag), step
 *     by step as p_compute_fragments (Azahar sw_lighting.cpp
 *     ComputeFragmentsColors): up to 8 lights, all 24 LUTs (value + difference
 *     as Buffer<float2>, only changed rows are uploaded),
 *     abs/scaling/inputs 0x1D0..0x1D2, bump/tangent modes,
 *     clamp highlights, geometry factors, shadow, Fresnel.
 *     Quaternion/View/tc0_w are interpolated perspective-correct by D3D.
 * Depth/stencil target is loaded from the guest buffer and written back on flush
 * (D16/D24/D24S8).
 * Not included yet: W-buffer, procedural texture,
 * cube/shadow textures. gpu.c uses the hardware path only if
 * the draw state matches, otherwise the software path stays active.
 */
#define COBJMACROS
#include "hw_d3d11.h"

#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu.h"

/* d3d11.dll/d3dcompiler_47.dll are only loaded together with the HW renderer, so that
   the software path starts without these DLLs. */
typedef HRESULT (WINAPI *HwD3D11CreateDeviceFn)(
    IDXGIAdapter *, D3D_DRIVER_TYPE, HMODULE, UINT,
    const D3D_FEATURE_LEVEL *, UINT, UINT,
    ID3D11Device **, D3D_FEATURE_LEVEL *, ID3D11DeviceContext **);
typedef HRESULT (WINAPI *HwD3DCompileFn)(
    LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *,
    LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

static HMODULE g_d3d11_dll, g_d3dcompiler_dll;
static HwD3D11CreateDeviceFn g_pfn_d3d11_create;
static HwD3DCompileFn g_pfn_d3d_compile;

static void hw_release_dlls(void)
{
    if (g_d3dcompiler_dll) { FreeLibrary(g_d3dcompiler_dll); g_d3dcompiler_dll = NULL; }
    if (g_d3d11_dll) { FreeLibrary(g_d3d11_dll); g_d3d11_dll = NULL; }
    g_pfn_d3d11_create = NULL;
    g_pfn_d3d_compile = NULL;
}

static int hw_load_dlls(void)
{
    if (g_pfn_d3d11_create && g_pfn_d3d_compile) return 1;
    g_d3d11_dll = LoadLibraryA("d3d11.dll");
    g_d3dcompiler_dll = LoadLibraryA("d3dcompiler_47.dll");
    if (g_d3d11_dll)
        g_pfn_d3d11_create = (HwD3D11CreateDeviceFn)(void *)
            GetProcAddress(g_d3d11_dll, "D3D11CreateDevice");
    if (g_d3dcompiler_dll)
        g_pfn_d3d_compile = (HwD3DCompileFn)(void *)
            GetProcAddress(g_d3dcompiler_dll, "D3DCompile");
    if (!g_pfn_d3d11_create || !g_pfn_d3d_compile) {
        fprintf(stderr, "[hw] d3d11.dll/d3dcompiler_47.dll not available\n");
        hw_release_dlls();
        return 0;
    }
    return 1;
}

static ID3D11Device *g_dev;
static ID3D11DeviceContext *g_ctx;
static ID3D11VertexShader *g_vs;
static ID3D11PixelShader *g_ps;
static ID3D11InputLayout *g_layout;
static ID3D11Buffer *g_cb;
static ID3D11Buffer *g_lcb;                 /* Lighting constant buffer (b1) */
static ID3D11Buffer *g_lut_buf;             /* 24 x 256 float2 (t4) */
static ID3D11ShaderResourceView *g_lut_srv;
static float g_lut_cpu[24][256][2];         /* State of the GPU buffer */
static uint32_t g_lut_gen_seen;
static uint32_t g_lut_rowgen_seen[24];
static int g_lut_valid;

/* Layout exactly as cbuffer LightCB in k_hlsl (69 x 16 bytes). */
typedef struct {
    uint32_t cfg[4];
    float gal[4];
    uint32_t in[4];
    float scl[8];
    float pos[8][4];
    float spot[8][4];
    float spec0[8][4];
    float spec1[8][4];
    float diff[8][4];
    float amb[8][4];
    float dist[8][4];
    uint32_t flag[8][4];
} LightCbData;

static LightCbData g_lcb_last;
static int g_lcb_valid;

/* ---- Triangle batching -------------------------------------------------
 * gpu.c passes each clipped triangle individually (hw_begin_draw +
 * hw_triangles). As long as the input state stays byte-identical (memcmp
 * against g_state_in, same texture generation, no invalidation
 * in between), the triangles are only collected and later drawn with ONE
 * draw from a dynamic vertex buffer. D3D11 preserves the order of primitives within a draw
 * (depth, stencil,
 * blending); the result is the same as with individual draws.
 * LogicOp/shader blending read a snapshot of the target (g_color_shadow)
 * before the draw. The snapshot is therefore taken directly before every
 * batch draw, and a batch only accepts triangles whose pixels do not overlap
 * with an earlier triangle of the same batch (coverage
 * per pixel in g_cov according to the D3D11 rasterization rules: 16.8 fixed point,
 * pixel center, top-left rule). Overlap -> draw the batch,
 * new snapshot. This way each fragment reads exactly the target value that
 * single draws (and the software path) would see. */
#define HW_PEND_CAP 6144                 /* Vertices in the CPU buffer */
#define HW_VB_CAP   (HW_PEND_CAP * 16)   /* Vertices in the D3D ring buffer */
static ID3D11Buffer *g_vb;
static UINT g_vb_pos;
static HwVertex g_pend[HW_PEND_CAP];
static int g_pend_n;
static HwDrawState g_state_in;           /* Input state of the batch */
static int g_batch_ok;                   /* g_state_in applies to the fast path */
static unsigned long long g_batches;     /* Actual D3D draws */
#define HW_SUBMIT_BATCHES 32             /* D3D draws per early hand-off */
static unsigned g_submit_cnt;
static unsigned long long g_submits;     /* Early hand-offs (flush) */
static int g_cov_track;                  /* Batch needs snapshot */
static unsigned g_begin_serial;          /* Full hw_begin_draw calls */
static uint16_t *g_cov;                  /* Batch id per pixel */
static int g_cov_w, g_cov_h;
static uint16_t g_cov_id = 1;
static int g_cov_x0, g_cov_y0, g_cov_x1 = -1, g_cov_y1 = -1;  /* Batch rectangle */
static ID3D11RasterizerState *g_rs;
static ID3D11DepthStencilState *g_dss;
static ID3D11BlendState *g_bs;

static ID3D11Texture2D *g_color_tex;
static ID3D11RenderTargetView *g_color_rtv;
static ID3D11Texture2D *g_color_stage;
static ID3D11Texture2D *g_color_shadow;
static ID3D11ShaderResourceView *g_color_shadow_srv;
static ID3D11Texture2D *g_depth_dsv_tex;
static ID3D11DepthStencilView *g_dsv;
static ID3D11Texture2D *g_depth_stage;

static int g_ready;
static int g_warp;
static int g_target_w, g_target_h;
static HwDrawState g_state;
static int g_have_state;
static int g_guest_dirty = 1;
static int g_rendered;          /* GPU results are not yet in the guest */
static int g_depth_dirty;       /* Depth/stencil was written since the last flush */
/* Work package 10: id of the not yet read-back result (HwPub) per
 * part of the current target (0 color, 1 depth/stencil); 0 = none. As long as it
 * lives, the guest pages are protected and thus unchanged. */
static unsigned long long g_pend_id[2];
/* Work package 10: pixel rows (D3D orientation) of the current target that
 * triangles have touched since loading or the last publication
 * (conservative). Outside of them GPU contents and guest bytes
 * match; a reader there needs no read-back. */
static int g_dirty_y0 = 0x7FFFFFFF, g_dirty_y1 = -1;
static unsigned long long g_draws, g_flushes;
static unsigned long long g_depth_writes;
static unsigned long long g_tex_uploads;
static uint32_t g_dss_key = 0xFFFFFFFFu;
static uint32_t g_bs_key = 0xFFFFFFFFu;

/* Shadow copy of the last synchronized guest target. hw_list_begin()
 * compares it with the guest buffer: only if the CPU has written into it between two
 * command lists is the D3D target discarded and
 * reloaded. Cost per list: one memcmp over color and depth target (at
 * 400x240 RGBA8+D24 about 0.67 MB); a reload only costs on a real
 * guest change. */
static unsigned char *g_sh_color, *g_sh_depth;
static uint32_t g_sh_color_cap, g_sh_depth_cap;
static uint32_t g_sh_color_len, g_sh_depth_len;
static int g_sh_valid;
static unsigned long long g_sync_kept, g_sync_reloads;
static unsigned long long g_target_loads;   /* Full guest->D3D loads */

/* ---- Texture cache -------------------------------------------------------
 * Key: guest offset, format, width/height and byte count (the
 * PICA texture size 0x82 determines dimensions and thus the mip levels; the
 * port decodes only level 0, like the software path). The cache holds several
 * textures at once (the title switches between many per draw), so that
 * rebinding works without decoding/upload. The contents are checked via
 * FNV-1a over the source bytes:
 *   (a) GX write operations (MemoryFill/DisplayTransfer/TextureCopy/
 *       RequestDma/Y2R) only mark the overlapping entries as stale,
 *   (b) HW write-back/SW draws increase the texture generation; each
 *       entry remembers the last checked generation (gen_seen).
 *       A global "already seen" mark is not enough: a draw that only binds
 *       texture B would consume the new generation for A as well,
 *   (c) CPU write accesses are detected by the hash once per command list per
 *       texture (hw_list_begin increments g_list_serial). */
typedef struct {
    uint32_t offset, bytes, fmt, w, h;
    uint64_t hash;
    uint32_t list_seen;         /* Command-list serial of the last check */
    uint32_t gen_seen;          /* Texture generation of the last check */
    uint32_t last_use;          /* LRU */
    int stale;                  /* Write access in range -> recheck */
    int valid;                  /* Hash matches the uploaded image */
    unsigned char *src;         /* Source bytes of the uploaded image */
    uint32_t src_len;           /* (tile range, for partial uploads) */
    ID3D11Texture2D *tex;
    ID3D11ShaderResourceView *srv;
    /* Follow-up step of work package 10 (tex_overlay): tile rows that overlap a
     * target not yet read back come from its GPU copy
     * (HwPub ov_id in state ov_ver); hash/src there describe the old guest bytes
     * (unchanged due to the page protection). force_full: the next
     * upload decodes everything anew (result discarded, guest bytes differ). */
    unsigned long long ov_id, ov_ver;
    int force_full;
    /* Internal resolution (tcopy_hr_srv): the same texture at w*s x h*s, the
     * native texels enlarged (nearest) and the bytes that a TextureCopy from a
     * render target wrote replaced by the scaled copy of that target. Valid
     * for content hash hr_hash and TextureCopy record state hr_serial. */
    ID3D11Texture2D *hr_tex;
    ID3D11RenderTargetView *hr_rtv;
    ID3D11ShaderResourceView *hr_srv;
    int hr_w, hr_h;
    uint64_t hr_hash;
    uint32_t hr_serial;
    unsigned long long hr_ov_id, hr_ov_ver;     /* overlay state it was built for */
    unsigned hr_mask;                           /* records (bit = index) in it */
} HwTexSlot;

#define HW_TEX_CACHE_N 32
#define HW_TEX_CACHE_BYTES (64ull * 1024ull * 1024ull)

static HwTexSlot g_texcache[HW_TEX_CACHE_N];
static int g_texbind[3] = { -1, -1, -1 };   /* Cache index per unit */
static unsigned long long g_tex_cache_bytes;
static uint32_t g_tex_clock;                /* LRU timestamp */
static ID3D11ShaderResourceView *g_tex_dummy;
static uint32_t g_list_serial;      /* hw_list_begin() */
static unsigned long long g_tex_upload_us;
static unsigned long long g_tex_partial;      /* Partial uploads (diagnostics) */
static unsigned long long g_tex_upload_key, g_tex_upload_hash;  /* Diagnostics */
static int g_tex_diag = -1;         /* HLE_GTIME/HLE_HW_STATE (diagnostics only) */

/* ---- M17: internal resolution and display on the GPU --------------------
 *
 * Everything guest-visible stays as before: rendering continues into the native
 * target (g_color_tex, guest size), and hw_flush_to_guest writes its contents
 * into the guest VRAM. In addition, each target has a
 * "surface" (HwSurf) at internal resolution (factor g_scale): at
 * g_scale > 1, pend_flush draws each batch a second time into it
 * (viewport/scissor/depth scaled); at g_scale == 1 it is a
 * GPU copy of the native target after the write-back. The surface is
 * never read back; it only serves the display.
 *
 * Validity: each surface remembers a hash of the guest bytes of the color and
 * depth buffer at the point in time when GPU contents and guest matched
 * (after the load or write-back). On the next load of the same target, rendering
 * continues only if the hash matches; otherwise (CPU/MemoryFill/transfer/software
 * write access) the new
 * guest contents are enlarged to the internal resolution.
 *
 * DisplayTransfer (hw_display_transfer): if the source exists as a valid
 * surface (hash of the source bytes matches), the GPU computes the same
 * transfer (flip, 2x1/2x2 averaging, format quantization) at internal
 * resolution into a display surface (HwDisp) for the target framebuffer. The
 * CPU transfer into the guest memory runs unchanged. The display
 * (runtime/gpu/hw_present.c) only takes the display surface if the hash of
 * the current framebuffer bytes still matches the state after the transfer;
 * otherwise it shows the CPU image from guest memory.
 *
 * Lock: the immediate context belongs to the GX worker; the display runs in the
 * window thread. All public entry points that use the context
 * take g_hw_cs (hw_lock). */
static CRITICAL_SECTION g_hw_cs;
static volatile LONG g_hw_cs_init;
/* Diagnostics (HLE_HW_STATE): wait time for the lock, only if it was held. */
static volatile LONG64 g_lock_wait_us;
static unsigned long long hw_now_us(void);
static void hw_lock_enter(void)
{
    if (!g_hw_cs_init) return;
    if (!TryEnterCriticalSection(&g_hw_cs)) {
        unsigned long long t0 = hw_now_us();
        EnterCriticalSection(&g_hw_cs);
        InterlockedExchangeAdd64(&g_lock_wait_us, (LONG64)(hw_now_us() - t0));
    }
}
static void hw_lock_leave(void) { if (g_hw_cs_init) LeaveCriticalSection(&g_hw_cs); }

static int g_scale = 1;

/* Texture filter of the internal resolution: second variant of the pixel shader
 * (macro HW_TEXFILTER) plus geometry shader for the texel rectangle per
 * triangle; compiled during the first internal pass and bound only there.
 * g_filt_state: 0 not yet tried, 1 ready, -1 failed. */
static int g_texfilter = HW_TEXFILTER_NONE;
static int g_filt_state;
static int g_filt_cb_mode = -1;
static ID3D11PixelShader *g_ps_filt;
static ID3D11GeometryShader *g_gs_filt;
static ID3D11Buffer *g_filt_cb;

typedef struct {
    int valid;
    unsigned char *color_mem, *depth_mem;
    uint32_t color_fmt, depth_fmt;
    int w, h;                                   /* native size */
    ID3D11Texture2D *ctex;                      /* w*s x h*s RGBA8 */
    ID3D11RenderTargetView *crtv;
    ID3D11ShaderResourceView *csrv;
    ID3D11Texture2D *dtex;                      /* only when s > 1 */
    ID3D11DepthStencilView *dsv;
    uint64_t chash, dhash;
    uint32_t clen, dlen;
    int cvalid, dvalid;
    /* Only targets that were already the source of a DisplayTransfer
     * are also rendered at internal resolution (shown). Intermediate targets
     * (render-to-texture, e.g. the 3D figures in the dialog) are sampled natively by the
     * renderer anyway; the second pass would only be a cost there.
     * hr_skipped: drawn without the second pass since loading ->
     * internal copy outdated. */
    int shown, hr_skipped;
    unsigned long long last_use;
    /* Work package 10: chash/dhash are only formed once the
     * published result (HwPub id) is in the guest. */
    unsigned long long cpend, dpend;
} HwSurf;
#define HW_SURF_N 8
static HwSurf g_surf[HW_SURF_N];
static HwSurf *g_cur_surf;
static unsigned long long g_surf_clock;
/* Snapshot for shader blending at internal resolution */
static ID3D11Texture2D *g_hr_shadow;
static ID3D11ShaderResourceView *g_hr_shadow_srv;
static int g_hr_shadow_w, g_hr_shadow_h;
/* Native target as SRV (only s > 1: enlarge after loading) */
static ID3D11ShaderResourceView *g_color_srv, *g_depth_srv, *g_stencil_srv;
/* Native bindings of the running draw (pend_flush switches when s > 1) */
static D3D11_VIEWPORT g_vp_nat;
static D3D11_RECT g_rc_nat;
static int g_shadow_on;

typedef struct {
    int valid;
    const unsigned char *dst;                   /* Guest framebuffer */
    uint32_t len, fmt, ow, oh;                  /* Bytes, format, row length/rows */
    ID3D11Texture2D *tex;                       /* ow*s x oh*s, guest orientation */
    ID3D11RenderTargetView *rtv;
    ID3D11ShaderResourceView *srv;
    int tw, th;
    uint64_t hash;
    unsigned long long last_use;
    /* Follow-up step of work package 10: id of the delayed DisplayTransfer
     * (HwPub); as long as it lives, the surface counts as valid without a hash (the guest bytes
     * only come into existence on access); afterwards pub_post forms the hash. */
    unsigned long long pub;
} HwDisp;
#define HW_DISP_N 6
static HwDisp g_disp[HW_DISP_N];
static unsigned long long g_disp_gpu, g_disp_cpu;   /* Diagnostics: GPU transfers / without surface */

/* TextureCopy out of a render target at internal resolution (s > 1).
 *
 * Render-to-texture via TextureCopy (e.g. a scene transition: the game copies
 * the finished frame from the color buffer into a texture and draws it
 * cross-faded with the next one): the CPU copy into the guest memory runs
 * unchanged, the texture cache decodes it natively. In addition, the
 * renderer keeps the copied rows of the scaled surface (HwTCopy) and
 * hw_texture_copy records where they went. When a texture overlapping that
 * destination is drawn, the pass at internal resolution samples a scaled
 * version of the texture (tcopy_hr_srv) instead of the native one; the native
 * pass is unchanged. Like Azahar's rasterizer cache, a scaled copy is used only
 * while the destination bytes are still exactly what the copy wrote (hash of
 * the written range): any later write by the CPU, a MemoryFill, a transfer or a
 * software draw falls back to the guest-memory texture.
 *
 * Covered layout: RGBA8 color buffer -> RGBA8 texture, whole source tile rows
 * (contiguous input, output rows of one source tile row each with an optional
 * gap), destination tile aligned inside the texture (any tile column offset,
 * e.g. a 240x400 buffer into a 256x512 texture). Everything else stays native. */
typedef struct {
    int valid;
    const unsigned char *dst;                   /* first written byte */
    uint32_t extent;                            /* to the last written byte (gaps in between) */
    uint32_t pitch;                             /* destination distance of two tile rows */
    int w, rows;                                /* copied pixels: w x rows (memory order) */
    ID3D11Texture2D *tex;                       /* w*s x rows*s, texture orientation */
    ID3D11RenderTargetView *rtv;
    ID3D11ShaderResourceView *srv;
    int s;                                      /* scale of tex */
    uint64_t hash;                              /* hash of [dst, dst + extent) after the copy */
    unsigned long long pub;                     /* deferred copy (HwPub kind 2) still pending:
                                                   bytes protected, hash formed by pub_post */
    unsigned long long seq;                     /* copy order (later copies win) */
} HwTCopy;
#define HW_TCOPY_N 4
static HwTCopy g_tcopy[HW_TCOPY_N];
static int g_tcopy_n;                           /* valid records */
static uint32_t g_tcopy_serial = 1;             /* changes with every record change */
static unsigned long long g_tcopy_seq;
static unsigned long long g_tcopy_used, g_tcopy_made;   /* diagnostics */
/* Per draw: scaled texture per unit for the pass at internal resolution (NULL =
 * native), the native views, and the constant buffer with scaled texture
 * sizes (g_cb_hr, only bound while g_hr_tex_any). */
static ID3D11ShaderResourceView *g_hr_srv[3], *g_nat_srv[3];
static int g_hr_tex_any;
static ID3D11Buffer *g_cb_hr;
static void texslot_hr_release(HwTexSlot *s);
static void tcopy_release_all(void);
static int hr_possible(void);
static ID3D11ShaderResourceView *tcopy_hr_srv(HwTexSlot *s, const HwDrawState *st,
                                              const HwTexture *t);
static unsigned long long pub_tcopy_at(const unsigned char *dst);
static int pub_other_in(const unsigned char *lo, const unsigned char *hi,
                        unsigned long long own);

/* Auxiliary pipeline (enlarge, transfer) */
static ID3D11VertexShader *g_fs_vs;
static ID3D11PixelShader *g_up_ps, *g_upd_ps, *g_ups_ps, *g_dt_ps;
static ID3D11Buffer *g_util_cb;
static ID3D11DepthStencilState *g_dss_upd, *g_dss_ups[8];
static ID3D11BlendState *g_bs_util;
static ID3D11RasterizerState *g_rs_util;

static uint64_t fnv1a(const unsigned char *p, uint32_t n);
static void surf_attach(const HwDrawState *st);
static void surf_after_publish(unsigned long long cid, unsigned long long did);
/* Work package 10: read back on demand (see "publish"). */
static int pub_live(unsigned long long id);
static void pub_access_l(const unsigned char *p, uint64_t len, int mode, const char *why);
static void pub_resolve_all_l(const char *why);
static int hw_publish_l(void);
static void pub_release_all(void);
static int g_pub_used;               /* live HwPub entries */
static int tex_pub_probe(const HwDrawState *st, const HwTexture *t, unsigned long long *id,
                         unsigned long long *ver);
static int tex_overlay(HwTexSlot *s, const HwDrawState *st, const HwTexture *t,
                       unsigned long long id);
static ID3D11PixelShader *g_ov_ps;   /* OvPS (tex_overlay) */
static void pool_release_all(void);
static void ov_release(void);
static unsigned long long pub_transfer_at(const unsigned char *dst);
/* Guest memory (main view) and secondary view (hw_set_guest_alias). */
static unsigned char *g_gm_base, *g_gm_alias;
static size_t g_gm_size;
/* The renderer's own accesses (loading, hashes, shadow copies) read through
 * the secondary view: protected pages that a target shares with a neighboring buffer
 * therefore cause no error. Before that, pub_access_l must have
 * reported the range (otherwise the old state would still be there). */
static unsigned char *gv(const unsigned char *p)
{
    if (g_gm_alias != NULL && p >= g_gm_base && p < g_gm_base + g_gm_size)
        return g_gm_alias + (p - g_gm_base);
    return (unsigned char *)p;
}
static void surf_release_all(void);
static void hr_bind(int hires);
static int hr_active(void);
static int util_init(void);
static void util_release(void);
static void filt_release(void);
static void pend_flush(void);
/* Diagnostics (HLE_GTIME): wall time per section of the HW path. */
static unsigned long long g_dg_flush_us, g_dg_wait_us, g_dg_begin_us, g_dg_tri_us;
static unsigned long long g_dg_hash_us, g_dg_lists, g_dg_ovl, g_dg_trk;
static unsigned long long g_dg_load_us, g_dg_loads;   /* create_targets */

static unsigned long long hw_now_us(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (unsigned long long)((double)now.QuadPart * 1000000.0 /
                                (double)freq.QuadPart);
}

static int tex_diag_on(void)
{
    if (g_tex_diag < 0) {
        const char *a = getenv("HLE_GTIME"), *b = getenv("HLE_HW_STATE");
        g_tex_diag = ((a && *a) || (b && *b)) ? 1 : 0;
    }
    return g_tex_diag;
}

const char *hw_driver_name(void) { return g_warp ? "warp" : "hardware"; }
void hw_stats(unsigned long long *draws, unsigned long long *flushes) {
    if (draws) *draws = g_draws;
    if (flushes) *flushes = g_flushes;
}
void hw_target_sync_stats(unsigned long long *kept, unsigned long long *reloads) {
    if (kept) *kept = g_sync_kept;
    if (reloads) *reloads = g_sync_reloads;
}
unsigned long long hw_texture_uploads(void) { return g_tex_uploads; }
void hw_texture_stats(unsigned long long *uploads, unsigned long long *decode_us) {
    if (uploads) *uploads = g_tex_uploads;
    if (decode_us) *decode_us = g_tex_upload_us;
}
unsigned long long hw_depth_writes(void) { return g_depth_writes; }
unsigned long long hw_texture_partial_uploads(void) { return g_tex_partial; }
void hw_submit_stats(unsigned long long *batches, unsigned long long *submits) {
    if (batches) *batches = g_batches;
    if (submits) *submits = g_submits;
}
unsigned long long hw_target_loads(void) { return g_target_loads; }
int hw_available(void) { return g_ready; }
static void hw_invalidate_guest_l(void) {
    g_guest_dirty = 1; g_rendered = 0; g_pend_n = 0; g_batch_ok = 0;
}
static void hw_invalidate_textures_l(void)
{
    int i;
    g_batch_ok = 0;
    for (i = 0; i < HW_TEX_CACHE_N; i++) g_texcache[i].stale = 1;
}
/* Only slots whose source bytes overlap the range must be rechecked
 * (GX write operations). Offset/bytes refer, as
 * HwTexture.offset does, to the guest buffer. */
static void hw_invalidate_texture_range_l(uint32_t offset, uint32_t bytes)
{
    int i;
    if (bytes == 0u) return;
    g_batch_ok = 0;
    for (i = 0; i < HW_TEX_CACHE_N; i++) {
        HwTexSlot *s = &g_texcache[i];
        if (!s->valid) continue;
        if ((uint64_t)offset < (uint64_t)s->offset + s->bytes &&
            (uint64_t)s->offset < (uint64_t)offset + bytes)
            s->stale = 1;
    }
}
/* Publish the target and discard the HW target state (the next
 * HW draw reloads from the guest or the target cache). */
static void hw_release_target_l(void)
{
    if (g_have_state && g_rendered && !g_guest_dirty) hw_publish_l();
    g_pend_n = 0;
    g_batch_ok = 0;
    g_have_state = 0;
    g_rendered = 0;
    g_guest_dirty = 0;
}
static void hw_sync_guest_l(void)
{
    if (g_have_state && g_rendered && !g_guest_dirty) hw_publish_l();
    /* Software path: reads/writes targets and textures directly in guest memory. */
    pub_resolve_all_l("sw_path");
    /* Discard target state: the next HW draw reloads from the guest. */
    g_pend_n = 0;
    g_batch_ok = 0;
    g_have_state = 0;
    g_rendered = 0;
    g_guest_dirty = 0;
}

/* ---- HLSL --------------------------------------------------------------
 * pica_cmp/PSOut as in the basic skeleton; texture and TEV semantics follow
 * runtime/gpu/gpu.c (p_wrap_coord, p_sample_tex, p_tev). */
static const char *k_hlsl =
    "cbuffer PicaCB : register(b0) {\n"
    "  float4 k_const;\n"
    "  float4 k_param;\n"
    "  float4 k_param2;\n"
    "  uint4  k_src[6];\n"
    "  uint4  k_mod[6];\n"
    "  uint4  k_ops[6];\n"
    "  uint4  k_cst[6];\n"
    "  uint4  k_scl[6];\n"
    "  uint4  k_buf;\n"
    "  uint4  k_tex0[3];\n"
    "  uint4  k_tex1[3];\n"
    "  uint4  k_tex2[3];\n"
    "  uint4  k_uint;\n"
    "  uint4  k_om;\n"
    "  uint4  k_blend;\n"
    "  uint4  k_fog;\n"
    "  uint4  k_fog_lut[128];\n"
    "};\n"
    "cbuffer LightCB : register(b1) {\n"
    "  uint4  l_cfg;\n"
    "  float4 l_gal;\n"
    "  uint4  l_in;\n"
    "  float4 l_scl[2];\n"
    "  float4 l_pos[8];\n"
    "  float4 l_spot[8];\n"
    "  float4 l_spec0[8];\n"
    "  float4 l_spec1[8];\n"
    "  float4 l_diff[8];\n"
    "  float4 l_amb[8];\n"
    "  float4 l_dist[8];\n"
    "  uint4  l_flag[8];\n"
    "};\n"
    "Texture2D tex0 : register(t0);\n"
    "Texture2D tex1 : register(t1);\n"
    "Texture2D tex2 : register(t2);\n"
    "Texture2D tshadow : register(t3);\n"
    "Buffer<float2> g_lut : register(t4);\n"
    "struct VSIn { float4 pos : POSITION; float4 col : COLOR0;\n"
    "              float2 uv0 : TEXCOORD0; float2 uv1 : TEXCOORD1; float2 uv2 : TEXCOORD2;\n"
    "              float4 quat : TEXCOORD3; float4 vt : TEXCOORD4; };\n"
    "struct VSOut { float4 pos : SV_Position; float4 col : COLOR0;\n"
    "               float2 uv0 : TEXCOORD0; float2 uv1 : TEXCOORD1; float2 uv2 : TEXCOORD2;\n"
    "               float4 quat : TEXCOORD3; float4 vt : TEXCOORD4; };\n"
    "struct PSOut { float4 col : SV_Target0; float4 dep : SV_Target1; float d : SV_Depth; };\n"
    "VSOut VSMain(VSIn i) {\n"
    "  VSOut o;\n"
    "  o.pos = float4(i.pos.x, -i.pos.y, -i.pos.z, i.pos.w);\n"
    "  o.col = i.col;\n"
    "  o.uv0 = i.uv0; o.uv1 = i.uv1; o.uv2 = i.uv2;\n"
    "  o.quat = i.quat; o.vt = i.vt;\n"
    "  return o;\n"
    "}\n"
    "bool pica_cmp(uint fn, uint a, uint b) {\n"
    "  if (fn == 0) return false;\n"
    "  if (fn == 1) return true;\n"
    "  if (fn == 2) return a == b;\n"
    "  if (fn == 3) return a != b;\n"
    "  if (fn == 4) return a < b;\n"
    "  if (fn == 5) return a <= b;\n"
    "  if (fn == 6) return a > b;\n"
    "  return a >= b;\n"
    "}\n"
    "int wrap_coord(uint mode, int v, int size) {\n"
    "  if (mode == 4) {\n"
    "    if (v < 0) v = (int)((uint)v % (uint)size);\n"
    "    if (v < 0) v = 0;\n"
    "    if (v > size - 1) v = size - 1;\n"
    "    return v;\n"
    "  }\n"
    "  if (mode == 0) {\n"
    "    if (v < 0) v = 0;\n"
    "    if (v > size - 1) v = size - 1;\n"
    "    return v;\n"
    "  }\n"
    "  if (mode == 1) return v;\n"
    "  if (mode == 3) {\n"
    "    uint c = (uint)v % (uint)(2 * size);\n"
    "    if (c >= (uint)size) c = (uint)(2 * size) - 1u - c;\n"
    "    return (int)c;\n"
    "  }\n"
    "  return (int)((uint)v % (uint)size);\n"
    "}\n"
    "uint4 fetch_tex(uint unit, int x, int y) {\n"
    "  float4 c;\n"
    "  int3 p = int3(x, y, 0);\n"
    "  if (unit == 0) c = tex0.Load(p);\n"
    "  else if (unit == 1) c = tex1.Load(p);\n"
    "  else c = tex2.Load(p);\n"
    "  return (uint4)round(c * 255.0);\n"
    "}\n"
    "uint4 sample_unit(uint unit, float2 uv) {\n"
    "  uint4 c0 = k_tex0[unit];\n"
    "  uint4 c1 = k_tex1[unit];\n"
    "  uint4 c2 = k_tex2[unit];\n"
    "  if (c1.y == 0 || c1.w == 5) return uint4(0, 0, 0, 0);\n"
    "  if (c2.x == 0) return uint4(0, 0, 0, 255);\n"
    "  int w = (int)c0.x, h = (int)c0.y;\n"
    "  if (w <= 0 || h <= 0) return uint4(0, 0, 0, 0);\n"
    "  uint border = c1.x;\n"
    "  uint ws = c0.z, wt = c0.w;\n"
    /* Texel selection (nearest, like p_sample_tex: (int)(u * w)) on a grid
       of 1/4096 texel: if a pixel center lies exactly on a texel boundary
       (2:1 reduction of the 3D intermediate images in the dialog), the
       D3D interpolation of the graphics card yields just under k - eps and thus everywhere the
       neighboring texel (M9 image comparison: the whole 3D plane offset by one texel
       shifted, mouth/eye lines were missing; tests/hw_selftest.c scene X2,
       WARP interpolates there exactly). The software path mostly hits k, at
       individual pixels with float32 barycentrics also k - ulp.
       The grid is finer than the PICA texture coordinates (f24, 16-bit
       mantissa; Azahar interpolates attributes in f24) and coarser than the
       D3D interpolation error; 1/16384 was measured to be too fine. */
    "  int s = (int)trunc(round(uv.x * (float)w * 4096.0) / 4096.0);\n"
    "  int t = (int)trunc(round(uv.y * (float)h * 4096.0) / 4096.0);\n"
    "  bool bs = (ws == 1) ? (s < 0 || s >= w) : (ws == 5 && s >= w);\n"
    "  bool bt = (wt == 1) ? (t < 0 || t >= h) : (wt == 5 && t >= h);\n"
    "  if (bs || bt)\n"
    "    return uint4(border & 0xFFu, (border >> 8) & 0xFFu,\n"
    "                 (border >> 16) & 0xFFu, (border >> 24) & 0xFFu);\n"
    "  s = wrap_coord(ws, s, w);\n"
    "  t = wrap_coord(wt, t, h);\n"
    "  if (s < 0 || s >= w || t < 0 || t >= h) return uint4(0, 0, 0, 0);\n"
    "  if (c1.z != 0) {\n"
    "    float fx = uv.x * (float)w - 0.5;\n"
    "    float fy = uv.y * (float)h - 0.5;\n"
    "    int x0 = (int)floor(fx), y0 = (int)floor(fy);\n"
    "    float ax = fx - floor(fx), ay = fy - floor(fy);\n"
    "    float4 acc = 0.0;\n"
    "    [unroll] for (int j = 0; j < 2; j++) {\n"
    "      [unroll] for (int i = 0; i < 2; i++) {\n"
    "        float wx = i ? ax : 1.0 - ax;\n"
    "        float wy = j ? ay : 1.0 - ay;\n"
    "        int sx = wrap_coord(ws, x0 + i, w);\n"
    "        int ty = wrap_coord(wt, y0 + j, h);\n"
    "        acc += (float4)fetch_tex(unit, sx, h - 1 - ty) * (wx * wy);\n"
    "      }\n"
    "    }\n"
    "    return (uint4)round(acc);\n"
    "  }\n"
    "  return fetch_tex(unit, s, h - 1 - t);\n"
    "}\n"
    /* Texture filter for the pass at internal resolution (display only,
       ). Everything between #ifdef HW_TEXFILTER
       and #endif exists only in the second shader variant; without that
       macro the preprocessor yields exactly the previous source text, so the
       native pass stays bit-identical (same bytecode). */
    "#ifdef HW_TEXFILTER\n"
    "cbuffer FiltCB : register(b2) { uint4 f_cfg; };\n"
    "struct PSIn { float4 pos : SV_Position; float4 col : COLOR0;\n"
    "              float2 uv0 : TEXCOORD0; float2 uv1 : TEXCOORD1; float2 uv2 : TEXCOORD2;\n"
    "              float4 quat : TEXCOORD3; float4 vt : TEXCOORD4;\n"
    "              nointerpolation int4 rc0 : TEXCOORD5; nointerpolation int4 rc1 : TEXCOORD6;\n"
    "              nointerpolation int4 rc2 : TEXCOORD7; nointerpolation uint rfl : TEXCOORD8; };\n"
    "float2 uv_of(VSOut v, uint u) { return (u == 0u) ? v.uv0 : ((u == 1u) ? v.uv1 : v.uv2); }\n"
    /* Per triangle and unit, the sampled texel rectangle (atlas: neighboring
       glyphs/sprites lie outside). If the triangle in texture space is
       a right-angled triangle with axis-parallel legs (half of a
       sprite quad: area = half the bounding box), the filter clamps its
       neighbor texels to this rectangle (rfl bit 2u: s, bit 2u+1: t);
       otherwise (3D meshes, tiles across the whole texture) the wrap mode applies. */
    "[maxvertexcount(3)]\n"
    "void GSMain(triangle VSOut v[3], inout TriangleStream<PSIn> os) {\n"
    "  int4 rc[3];\n"
    "  uint fl = 0u;\n"
    "  [unroll] for (uint u = 0u; u < 3u; u++) {\n"
    "    float2 sz = float2((float)k_tex0[u].x, (float)k_tex0[u].y);\n"
    "    float2 a = uv_of(v[0], u) * sz, b = uv_of(v[1], u) * sz, c = uv_of(v[2], u) * sz;\n"
    "    float2 mn = min(a, min(b, c)), mx = max(a, max(b, c));\n"
    "    float2 ex = mx - mn;\n"
    "    float ar = abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));\n"
    "    bool rect = ex.x > 0.0 && ex.y > 0.0 && abs(ar - ex.x * ex.y) <= 0.01 * ex.x * ex.y;\n"
    "    int2 lo = (int2)floor(mn + 1.0 / 256.0);\n"
    "    int2 hi = max((int2)ceil(mx - 1.0 / 256.0) - 1, lo);\n"
    "    rc[u] = int4(lo, hi);\n"
    "    if (rect && ex.x < sz.x) fl |= 1u << (2u * u);\n"
    "    if (rect && ex.y < sz.y) fl |= 2u << (2u * u);\n"
    "  }\n"
    "  [unroll] for (uint j = 0u; j < 3u; j++) {\n"
    "    PSIn o;\n"
    "    o.pos = v[j].pos; o.col = v[j].col;\n"
    "    o.uv0 = v[j].uv0; o.uv1 = v[j].uv1; o.uv2 = v[j].uv2;\n"
    "    o.quat = v[j].quat; o.vt = v[j].vt;\n"
    "    o.rc0 = rc[0]; o.rc1 = rc[1]; o.rc2 = rc[2]; o.rfl = fl;\n"
    "    os.Append(o);\n"
    "  }\n"
    "}\n"
    /* Texel (s, t) in PICA texture space, premultiplied (rgb * a): so
       transparent texels with arbitrary RGB do not introduce a color fringe.
       Packed as RGBA8 in one uint: the xBRZ kernel holds 25 texels; as
       float4 that would be 100 registers for the whole shader (measured:
       fewer waves per compute unit, also where the filter does not apply). */
    "uint ft_texp(uint unit, int s, int t, int w, int h, int4 rc, uint fl) {\n"
    "  if ((fl & 1u) != 0u) s = clamp(s, rc.x, rc.z);\n"
    "  if ((fl & 2u) != 0u) t = clamp(t, rc.y, rc.w);\n"
    "  s = clamp(wrap_coord(k_tex0[unit].z, s, w), 0, w - 1);\n"
    "  t = clamp(wrap_coord(k_tex0[unit].w, t, h), 0, h - 1);\n"
    "  uint4 c = fetch_tex(unit, s, h - 1 - t);\n"
    "  c.rgb = (c.rgb * c.a + 127u) / 255u;\n"
    "  return c.r | (c.g << 8) | (c.b << 16) | (c.a << 24);\n"
    "}\n"
    "float4 ft_un(uint v) {\n"
    "  return float4(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u, v >> 24) / 255.0;\n"
    "}\n"
    "float4 ft_linear(uint unit, float2 p, int w, int h, int4 rc, uint fl) {\n"
    "  float2 f = p - 0.5;\n"
    "  float2 f0 = floor(f);\n"
    "  int2 i0 = (int2)f0;\n"
    "  float2 a = f - f0;\n"
    "  float4 c00 = ft_un(ft_texp(unit, i0.x, i0.y, w, h, rc, fl));\n"
    "  float4 c10 = ft_un(ft_texp(unit, i0.x + 1, i0.y, w, h, rc, fl));\n"
    "  float4 c01 = ft_un(ft_texp(unit, i0.x, i0.y + 1, w, h, rc, fl));\n"
    "  float4 c11 = ft_un(ft_texp(unit, i0.x + 1, i0.y + 1, w, h, rc, fl));\n"
    "  return lerp(lerp(c00, c10, a.x), lerp(c01, c11, a.x), a.y);\n"
    "}\n"
    /* xBRZ-like edge filter with free scaling (own implementation after
       the published description of xBRZ): color distance in YCbCr
       (+ alpha), corner type per 2x2 block from the gradients of the two
       diagonals (none/normal/dominant, threshold 3.6), then for each corner of the
       texel a blend region: diagonal (x+y > 1.5), flat/steep line
       (slope 1:2 through the edge center, threshold 2.2) or rounded corner.
       The region is checked analytically against the position in the texel and
       smoothed over one output pixel width (rho texels). */
    "float ft_dist(uint pa, uint pb) {\n"
    "  float4 a = ft_un(pa), b = ft_un(pb);\n"
    "  float3 d = a.rgb - b.rgb;\n"
    "  float y = dot(d, float3(0.2627, 0.6780, 0.0593));\n"
    "  float cb = 0.5 / (1.0 - 0.0593) * (d.b - y);\n"
    "  float cr = 0.5 / (1.0 - 0.2627) * (d.r - y);\n"
    "  return sqrt(y * y + cb * cb + cr * cr) + abs(a.a - b.a);\n"
    "}\n"
    "bool ft_eq(uint a, uint b) { return ft_dist(a, b) < 30.0 / 255.0; }\n"
    "bool ft_same(uint a, uint b) { return a == b; }\n"
    /* 2x2 block f g / j k in the 4x4 kernel a..p; result (f, g, j, k):
       0 none, 1 normal, 2 dominant blend at the shared corner. */
    "uint4 ft_pre(uint b, uint c, uint e, uint f, uint g, uint h,\n"
    "             uint i, uint j, uint k, uint l, uint n, uint o) {\n"
    "  uint4 r = uint4(0u, 0u, 0u, 0u);\n"
    "  if ((ft_same(f, g) && ft_same(j, k)) || (ft_same(f, j) && ft_same(g, k))) return r;\n"
    "  float jg = ft_dist(i, f) + ft_dist(f, c) + ft_dist(n, k) + ft_dist(k, h) + 4.0 * ft_dist(j, g);\n"
    "  float fk = ft_dist(e, j) + ft_dist(j, o) + ft_dist(b, g) + ft_dist(g, l) + 4.0 * ft_dist(f, k);\n"
    "  if (jg < fk) {\n"
    "    uint t = (3.6 * jg < fk) ? 2u : 1u;\n"
    "    if (!ft_same(f, g) && !ft_same(f, j)) r.x = t;\n"
    "    if (!ft_same(k, j) && !ft_same(k, g)) r.w = t;\n"
    "  } else if (fk < jg) {\n"
    "    uint t = (3.6 * fk < jg) ? 2u : 1u;\n"
    "    if (!ft_same(j, f) && !ft_same(j, k)) r.z = t;\n"
    "    if (!ft_same(g, f) && !ft_same(g, k)) r.y = t;\n"
    "  }\n"
    "  return r;\n"
    "}\n"
    "#define FK(X, Y) K[((Y) + 2) * 5 + (X) + 2]\n"
    "#define FT_BLOCK(X, Y) ft_pre(FK(X + 1, Y), FK(X + 2, Y), FK(X, Y + 1), FK(X + 1, Y + 1),\\\n"
    "  FK(X + 2, Y + 1), FK(X + 3, Y + 1), FK(X, Y + 2), FK(X + 1, Y + 2), FK(X + 2, Y + 2),\\\n"
    "  FK(X + 3, Y + 2), FK(X + 1, Y + 3), FK(X + 2, Y + 3))\n"
    /* Rotation r (0..3, 90 degrees each) of an offset from the rotated frame
       into the original frame; corner (1,1) of the rotated frame is the
       processed corner. */
    "int2 ft_rot(uint r, int2 p) {\n"
    "  if (r == 1u) return int2(-p.y, p.x);\n"
    "  if (r == 2u) return int2(-p.x, -p.y);\n"
    "  if (r == 3u) return int2(p.y, -p.x);\n"
    "  return p;\n"
    "}\n"
    "float2 ft_unrot(uint r, float2 q) {\n"
    "  if (r == 1u) return float2(q.y, -q.x);\n"
    "  if (r == 2u) return float2(-q.x, -q.y);\n"
    "  if (r == 3u) return float2(-q.y, q.x);\n"
    "  return q;\n"
    "}\n"
    /* ct = corner types of the center texel (x: +s+t, y: -s+t, z: +s-t, w: -s-t) */
    "uint ft_ct(int2 c, uint4 ct) {\n"
    "  if (c.x > 0) return (c.y > 0) ? ct.x : ct.z;\n"
    "  return (c.y > 0) ? ct.y : ct.w;\n"
    "}\n"
    /* Kernel index of the rotated offset (x, y); as a macro, so that no
       array is copied (a function parameter float4 K[25] cost one copy in local memory per
       call, measured: title 75 -> 27
       host fps in the deterministic run). */
    "#define FKR(R, X, Y) K[ft_ki(R, X, Y)]\n"
    "int ft_ki(uint r, int x, int y) {\n"
    "  int2 o = ft_rot(r, int2(x, y));\n"
    "  return (o.y + 2) * 5 + o.x + 2;\n"
    "}\n"
    "float4 ft_xbrz(uint unit, float2 p, float rho, int w, int h, int4 rc, uint fl) {\n"
    "  float2 p0 = floor(p);\n"
    "  int2 c0 = (int2)p0;\n"
    "  float2 fr = p - p0;\n"
    "  uint K[25];\n"
    /* First the 3x3 neighborhood: if it is single-colored, there is no
       corner of the center texel with a blend (every 2x2 block consists of
       identical texels) -> texel unchanged, without the outer texels. */
    "  bool flat = true;\n"
    "  [unroll] for (int y3 = -1; y3 <= 1; y3++)\n"
    "    [unroll] for (int x3 = -1; x3 <= 1; x3++)\n"
    "      FK(x3, y3) = ft_texp(unit, c0.x + x3, c0.y + y3, w, h, rc, fl);\n"
    "  [unroll] for (int k3 = 0; k3 < 9; k3++)\n"
    "    flat = flat && ft_same(K[(k3 / 3 + 1) * 5 + k3 % 3 + 1], FK(0, 0));\n"
    "  [branch] if (flat) return ft_un(FK(0, 0));\n"
    "  [unroll] for (int k = 0; k < 25; k++) {\n"
    "    int x = k % 5 - 2, y = k / 5 - 2;\n"
    "    if (abs(x) == 2 || abs(y) == 2)\n"
    "      K[k] = (abs(x) == 2 && abs(y) == 2) ? 0u\n"
    "             : ft_texp(unit, c0.x + x, c0.y + y, w, h, rc, fl);\n"
    "  }\n"
    "  uint4 ct = uint4(FT_BLOCK(-1, -1).x, FT_BLOCK(-2, -1).y,\n"
    "                   FT_BLOCK(-1, -2).z, FT_BLOCK(-2, -2).w);\n"
    "  uint e = FK(0, 0);\n"
    "  float4 res = ft_un(e);\n"
    "  [branch] if (all(ct == 0u)) return res;\n"
    "  float aa = 1.0 / max(rho, 1.0 / 64.0);\n"
    "  [unroll] for (uint r = 0u; r < 4u; r++) {\n"
    "    uint br = ft_ct(ft_rot(r, int2(1, 1)), ct);\n"
    "    if (br == 0u) continue;\n"
    "    uint tr = ft_ct(ft_rot(r, int2(1, -1)), ct);\n"
    "    uint bl = ft_ct(ft_rot(r, int2(-1, 1)), ct);\n"
    "    uint b = FKR(r, 0, -1), c = FKR(r, 1, -1), d = FKR(r, -1, 0);\n"
    "    uint f = FKR(r, 1, 0), g = FKR(r, -1, 1), hh = FKR(r, 0, 1);\n"
    "    uint i = FKR(r, 1, 1);\n"
    "    bool lb = true;\n"
    "    if (br >= 2u) lb = true;\n"
    "    else if (tr != 0u && !ft_eq(e, g)) lb = false;\n"
    "    else if (bl != 0u && !ft_eq(e, c)) lb = false;\n"
    "    else if (!ft_eq(e, i) && ft_eq(g, hh) && ft_eq(hh, i) && ft_eq(i, f) && ft_eq(f, c)) lb = false;\n"
    "    uint px = (ft_dist(e, f) <= ft_dist(e, hh)) ? f : hh;\n"
    "    float2 q = ft_unrot(r, fr - 0.5) + 0.5;\n"
    "    float sd;\n"
    "    if (lb) {\n"
    "      float fg = ft_dist(f, g), hc = ft_dist(hh, c);\n"
    "      bool shallow = 2.2 * fg <= hc && !ft_same(e, g) && !ft_same(d, g);\n"
    "      bool steep = 2.2 * hc <= fg && !ft_same(e, c) && !ft_same(b, c);\n"
    "      float s1 = (0.5 * q.x + q.y - 1.0) * 0.8944272;\n"
    "      float s2 = (q.x + 0.5 * q.y - 1.0) * 0.8944272;\n"
    "      if (shallow && steep) sd = max(s1, s2);\n"
    "      else if (shallow) sd = s1;\n"
    "      else if (steep) sd = s2;\n"
    "      else sd = (q.x + q.y - 1.5) * 0.7071068;\n"
    "    } else {\n"
    "      sd = min(length(q - 0.5) - 0.5, min(q.x, q.y) - 0.5);\n"
    "    }\n"
    "    res = lerp(res, ft_un(px), saturate(0.5 + sd * aa));\n"
    "  }\n"
    "  return res;\n"
    "}\n"
    /* Filtered sampling: only 2D textures, only if a texel is larger
       than an output pixel (magnification, rho < 1). Filter according to
       f_cfg.x (1 linear, 2 xbrz). Exception: if the game already magnifies the
       texture at native resolution (rho * scale < 1) and requests
       linear filtering for it (0x83 bit 1), it is filtered bilinearly as
       on the console; what appears 1:1 natively (text, 2D graphics) gets
       the chosen filter. Border color (ClampToBorder outside) stays
       as native. f_cfg.y = scale. */
    "uint4 sample_filt(uint unit, float2 uv, float2 dx, float2 dy, int4 rc, uint rfl) {\n"
    "  uint4 c0 = k_tex0[unit];\n"
    "  uint4 c1 = k_tex1[unit];\n"
    "  uint4 c2 = k_tex2[unit];\n"
    "  int w = (int)c0.x, h = (int)c0.y;\n"
    "  float2 sz = float2((float)max(w, 1), (float)max(h, 1));\n"
    "  float rho = max(length(dx * sz), length(dy * sz));\n"
    "  float2 p = uv * sz;\n"
    "  bool bs = (c0.z == 1u) ? (p.x < 0.0 || p.x >= sz.x) : (c0.z == 5u && p.x >= sz.x);\n"
    "  bool bt = (c0.w == 1u) ? (p.y < 0.0 || p.y >= sz.y) : (c0.w == 5u && p.y >= sz.y);\n"
    "  bool use = f_cfg.x != 0u && c1.y != 0u && c1.w == 0u && c2.x != 0u &&\n"
    "             w > 0 && h > 0 && rho < 1.0 && !bs && !bt;\n"
    /* [branch] instead of ?: or a flattened branch: HLSL evaluates both
       sides at ?: (linear otherwise cost as much as xbrz). */
    "  [branch] if (!use) return sample_unit(unit, uv);\n"
    "  uint fl = (rfl >> (2u * unit)) & 3u;\n"
    "  float4 r;\n"
    "  [branch] if ((c2.y != 0u && rho * (float)f_cfg.y < 0.99) || f_cfg.x == 1u)\n"
    "    r = ft_linear(unit, p, w, h, rc, fl);\n"
    "  else r = ft_xbrz(unit, p, rho, w, h, rc, fl);\n"
    "  float3 rgb = (r.a > 0.0) ? r.rgb / r.a : float3(0.0, 0.0, 0.0);\n"
    "  return (uint4)round(saturate(float4(rgb, r.a)) * 255.0);\n"
    "}\n"
    /* All three units in one loop (the filter is thus only contained once
       in the bytecode; embedded three times it took twice as long to
       compile). Derivatives beforehand, outside every branch. */
    "void ft_all(PSIn i, out uint4 r[3]) {\n"
    "  float2 uv[3] = { i.uv0, i.uv1, i.uv2 };\n"
    "  float2 dx[3] = { ddx(i.uv0), ddx(i.uv1), ddx(i.uv2) };\n"
    "  float2 dy[3] = { ddy(i.uv0), ddy(i.uv1), ddy(i.uv2) };\n"
    "  int4 rc[3] = { i.rc0, i.rc1, i.rc2 };\n"
    "  [loop] for (uint u = 0u; u < 3u; u++)\n"
    "    r[u] = sample_filt(u, uv[u], dx[u], dy[u], rc[u], i.rfl);\n"
    "}\n"
    "#define PS_IN PSIn\n"
    "#define FT_PREPARE uint4 ftr[3]; ft_all(i, ftr);\n"
    "#define SAMPLE_UNIT(U, UV, RC) ftr[U]\n"
    "#else\n"
    "#define PS_IN VSOut\n"
    "#define FT_PREPARE\n"
    "#define SAMPLE_UNIT(U, UV, RC) sample_unit(U, UV)\n"
    "#endif\n"
    "uint3 cmod(uint m, uint4 s) {\n"
    "  if (m == 0) return s.rgb;\n"
    "  if (m == 1) return 255u - s.rgb;\n"
    "  if (m == 2) return s.aaa;\n"
    "  if (m == 3) return 255u - s.aaa;\n"
    "  if (m == 4) return s.rrr;\n"
    "  if (m == 5) return 255u - s.rrr;\n"
    "  if (m == 8) return s.ggg;\n"
    "  if (m == 9) return 255u - s.ggg;\n"
    "  if (m == 12) return s.bbb;\n"
    "  if (m == 13) return 255u - s.bbb;\n"
    "  return uint3(0, 0, 0);\n"
    "}\n"
    "uint amod(uint m, uint4 s) {\n"
    "  if (m == 0) return s.a;\n"
    "  if (m == 1) return 255u - s.a;\n"
    "  if (m == 2) return s.r;\n"
    "  if (m == 3) return 255u - s.r;\n"
    "  if (m == 4) return s.g;\n"
    "  if (m == 5) return 255u - s.g;\n"
    "  if (m == 6) return s.b;\n"
    "  if (m == 7) return 255u - s.b;\n"
    "  return 0u;\n"
    "}\n"
    "uint3 ccomb(uint op, uint3 a, uint3 b, uint3 c) {\n"
    "  if (op == 0) return a;\n"
    "  if (op == 1) return a * b / 255u;\n"
    "  if (op == 2) return min(a + b, 255u);\n"
    "  if (op == 3) { int3 v = (int3)(a + b) - 128; return (uint3)clamp(v, 0, 255); }\n"
    "  if (op == 4) return (a * c + b * (255u - c)) / 255u;\n"
    "  if (op == 5) return (a > b) ? (a - b) : uint3(0, 0, 0);\n"
    "  if (op == 6 || op == 7) {\n"
    "    int3 d = ((int3)a * 2 - 255) * ((int3)b * 2 - 255);\n"
    "    int r = (d.x + 128) / 256 + (d.y + 128) / 256 + (d.z + 128) / 256;\n"
    "    r = clamp(r, 0, 255);\n"
    "    return uint3((uint)r, (uint)r, (uint)r);\n"
    "  }\n"
    "  if (op == 8) return min((a * b + 255u * c) / 255u, 255u);\n"
    "  if (op == 9) return min(a + b, 255u) * c / 255u;\n"
    "  return uint3(0, 0, 0);\n"
    "}\n"
    "uint acomb(uint op, uint a, uint b, uint c) {\n"
    "  if (op == 0) return a;\n"
    "  if (op == 1) return a * b / 255u;\n"
    "  if (op == 2) return min(a + b, 255u);\n"
    "  if (op == 3) { int v = (int)a + (int)b - 128; return (uint)clamp(v, 0, 255); }\n"
    "  if (op == 4) return (a * c + b * (255u - c)) / 255u;\n"
    "  if (op == 5) return (a > b) ? (a - b) : 0u;\n"
    "  if (op == 8) return min((a * b + 255u * c) / 255u, 255u);\n"
    "  if (op == 9) return min(a + b, 255u) * c / 255u;\n"
    "  return 0u;\n"
    "}\n"
    "uint4 tev_src(uint src, uint4 prim, uint4 pfc, uint4 sfc,\n"
    "              uint4 t0, uint4 t1, uint4 t2, uint4 prevbuf,\n"
    "              uint4 cst, uint4 prev) {\n"
    "  if (src == 0) return prim;\n"
    "  if (src == 1) return pfc;\n"
    "  if (src == 2) return sfc;\n"
    "  if (src == 3) return t0;\n"
    "  if (src == 4) return t1;\n"
    "  if (src == 5) return t2;\n"
    "  if (src == 13) return prevbuf;\n"
    "  if (src == 14) return cst;\n"
    "  if (src == 15) return prev;\n"
    "  return uint4(0, 0, 0, 0);\n"
    "}\n"
    "uint logic_op(uint s, uint d, uint op) {\n"
    "  if (op == 0u) return 0u;\n"
    "  if (op == 1u) return s & d;\n"
    "  if (op == 2u) return s & (~d & 0xFFu);\n"
    "  if (op == 3u) return s;\n"
    "  if (op == 4u) return 255u;\n"
    "  if (op == 5u) return (~s) & 0xFFu;\n"
    "  if (op == 6u) return d;\n"
    "  if (op == 7u) return (~d) & 0xFFu;\n"
    "  if (op == 8u) return (~(s & d)) & 0xFFu;\n"
    "  if (op == 9u) return (s | d) & 0xFFu;\n"
    "  if (op == 10u) return (~(s | d)) & 0xFFu;\n"
    "  if (op == 11u) return (s ^ d) & 0xFFu;\n"
    "  if (op == 12u) return (~(s ^ d)) & 0xFFu;\n"
    "  if (op == 13u) return ((~s) & d) & 0xFFu;\n"
    "  if (op == 14u) return (s | (~d)) & 0xFFu;\n"
    "  return ((~s) | d) & 0xFFu;\n"
    "}\n"
    "uint blend_factor(uint f, uint ch, uint4 src, uint4 dst, uint4 cst) {\n"
    "  uint cc = (cst >> (8u * ch)) & 0xFFu;\n"
    "  uint ca = (cst >> 24) & 0xFFu;\n"
    "  if (f == 0u) return 0u;\n"
    "  if (f == 1u) return 255u;\n"
    "  if (f == 2u) return src[ch];\n"
    "  if (f == 3u) return 255u - src[ch];\n"
    "  if (f == 4u) return dst[ch];\n"
    "  if (f == 5u) return 255u - dst[ch];\n"
    "  if (f == 6u) return src.a;\n"
    "  if (f == 7u) return 255u - src.a;\n"
    "  if (f == 8u) return dst.a;\n"
    "  if (f == 9u) return 255u - dst.a;\n"
    "  if (f == 10u) return cc;\n"
    "  if (f == 11u) return 255u - cc;\n"
    "  if (f == 12u) return ca;\n"
    "  if (f == 13u) return 255u - ca;\n"
    "  if (f == 14u) return (ch == 3u) ? 255u : min(src.a, 255u - dst.a);\n"
    "  return src[ch];\n"
    "}\n"
    "int blend_eq(uint eq, int s, int d) {\n"
    "  if (eq == 1u) return (s - d) / 255;\n"
    "  if (eq == 2u) return (d - s) / 255;\n"
    "  if (eq == 3u) return (min(s, d)) / 255;\n"
    "  if (eq == 4u) return (max(s, d)) / 255;\n"
    "  return (s + d) / 255;\n"
    "}\n"
    "/* ---- Fragment-Lighting: p_compute_fragments (gpu.c) step by step */\n"
    "float lut_get(uint l, uint idx, float delta) {\n"
    "  float2 e = g_lut.Load((int)(l * 256u + (idx & 255u)));\n"
    "  return e.x + e.y * delta;\n"
    "}\n"
    "float3 safe_norm(float3 v) {\n"
    "  float l = sqrt(dot(v, v));\n"
    "  return (l != 0.0) ? v / l : v;\n"
    "}\n"
    "float3 qrot(float4 q, float3 v) {\n"
    "  float3 t = cross(q.xyz, v) + v * q.w;\n"
    "  return v + 2.0 * cross(q.xyz, t);\n"
    "}\n"
    "uint4 pick_tex(uint s, uint4 t0, uint4 t1, uint4 t2) {\n"
    "  if (s == 0u) return t0;\n"
    "  if (s == 1u) return t1;\n"
    "  if (s == 2u) return t2;\n"
    "  return uint4(0, 0, 0, 0);\n"
    "}\n"
    "float lut_sample(uint slot, uint lut, uint lcfg, float3 N, float3 H, float3 V,\n"
    "                 float3 L, float3 S, float3 T) {\n"
    "  uint inp = (l_in.x >> (4u * slot)) & 7u;\n"
    "  float r = 0.0;\n"
    "  if (inp == 0u) r = dot(N, safe_norm(H));\n"
    "  else if (inp == 1u) r = dot(V, safe_norm(H));\n"
    "  else if (inp == 2u) r = dot(N, V);\n"
    "  else if (inp == 3u) r = dot(L, N);\n"
    "  else if (inp == 4u) r = dot(L, S);\n"
    "  else if (inp == 5u && l_cfg.z == 8u) {\n"
    "    float3 nh = safe_norm(H);\n"
    "    float3 pr = nh - N * dot(N, nh);\n"
    "    r = dot(pr, T);\n"
    "  }\n"
    "  uint idx;\n"
    "  float delta;\n"
    "  if (((l_in.y >> slot) & 1u) != 0u) {\n"
    "    if ((lcfg & 2u) != 0u) r = abs(r);\n"
    "    else if (r < 0.0) r = 0.0;\n"
    "    float f = clamp(floor(r * 256.0), 0.0, 255.0);\n"
    "    idx = (uint)f;\n"
    "    delta = r * 256.0 - f;\n"
    "  } else {\n"
    "    float f = clamp(floor(r * 128.0), -128.0, 127.0);\n"
    "    int si = (int)f;\n"
    "    delta = r * 128.0 - f;\n"
    "    idx = ((uint)si) & 255u;\n"
    "  }\n"
    "  return l_scl[slot >> 2][slot & 3u] * lut_get(lut, idx, delta);\n"
    "}\n"
    "void light_frag(float4 quat_in, float3 view, uint4 t0, uint4 t1, uint4 t2,\n"
    "                out uint4 pfc, out uint4 sfc) {\n"
    "  uint c0 = l_cfg.x;\n"
    "  float4 q = quat_in;\n"
    "  float ql = sqrt(dot(q, q));\n"
    "  if (ql != 0.0) q = q / ql;\n"
    "  float4 shadow = float4(1.0, 1.0, 1.0, 1.0);\n"
    "  if ((c0 & 1u) != 0u) {\n"
    "    shadow = (float4)pick_tex((c0 >> 24) & 3u, t0, t1, t2) / 255.0;\n"
    "    if ((c0 & (1u << 18)) != 0u) shadow = 1.0 - shadow;\n"
    "  }\n"
    "  float3 sn = float3(0.0, 0.0, 0.0), st = float3(0.0, 0.0, 0.0);\n"
    "  uint bump = (c0 >> 28) & 3u;\n"
    "  if (bump != 0u) {\n"
    "    float3 pert = (float3)pick_tex((c0 >> 22) & 3u, t0, t1, t2).rgb / 127.5 - 1.0;\n"
    "    if (bump == 1u) {\n"
    "      if ((c0 & (1u << 30)) == 0u) {\n"
    "        float z2 = 1.0 - (pert.x * pert.x + pert.y * pert.y);\n"
    "        pert.z = sqrt(z2 > 0.0 ? z2 : 0.0);\n"
    "      }\n"
    "      sn = pert;\n"
    "      st = float3(1.0, 0.0, 0.0);\n"
    "    } else if (bump == 2u) {\n"
    "      sn = float3(0.0, 0.0, 1.0);\n"
    "      st = pert;\n"
    "    }\n"
    "  } else {\n"
    "    sn = float3(0.0, 0.0, 1.0);\n"
    "    st = float3(1.0, 0.0, 0.0);\n"
    "  }\n"
    "  float3 N = qrot(q, sn);\n"
    "  float3 T = qrot(q, st);\n"
    "  float3 V = safe_norm(view);\n"
    "  float4 dsum = float4(0.0, 0.0, 0.0, 1.0);\n"
    "  float4 ssum = float4(0.0, 0.0, 0.0, 1.0);\n"
    "  [loop] for (uint li = 0u; li < l_cfg.w; li++) {\n"
    "    uint lcfg = l_flag[li].x, num = l_flag[li].y, en = l_flag[li].z;\n"
    "    float3 lv = ((lcfg & 1u) != 0u) ? l_pos[li].xyz : l_pos[li].xyz + view;\n"
    "    float len = sqrt(dot(lv, lv));\n"
    "    if (len != 0.0) lv = lv / len;\n"
    "    float3 hv = V + lv;\n"
    "    float3 S = l_spot[li].xyz;\n"
    "    float dist = 1.0, spot = 1.0, d0 = 1.0, d1 = 1.0;\n"
    "    if ((en & 1u) != 0u) {\n"
    "      float sl = saturate(l_dist[li].x * len + l_dist[li].y);\n"
    "      float f = clamp(floor(sl * 256.0), 0.0, 255.0);\n"
    "      dist = lut_get(16u + num, (uint)f, sl * 256.0 - f);\n"
    "    }\n"
    "    if ((en & 2u) != 0u) spot = lut_sample(0u, 8u + num, lcfg, N, hv, V, lv, S, T);\n"
    "    if ((en & 4u) != 0u) d0 = lut_sample(1u, 0u, lcfg, N, hv, V, lv, S, T);\n"
    "    float3 s0 = d0 * l_spec0[li].rgb;\n"
    "    float3 refl;\n"
    "    refl.r = ((en & 128u) != 0u) ? lut_sample(4u, 6u, lcfg, N, hv, V, lv, S, T) : 1.0;\n"
    "    refl.g = ((en & 256u) != 0u) ? lut_sample(5u, 5u, lcfg, N, hv, V, lv, S, T) : refl.r;\n"
    "    refl.b = ((en & 512u) != 0u) ? lut_sample(6u, 4u, lcfg, N, hv, V, lv, S, T) : refl.r;\n"
    "    if ((en & 8u) != 0u) d1 = lut_sample(2u, 1u, lcfg, N, hv, V, lv, S, T);\n"
    "    float3 s1 = d1 * refl * l_spec1[li].rgb;\n"
    "    if ((en & 16u) != 0u) {\n"
    "      float fr = lut_sample(3u, 3u, lcfg, N, hv, V, lv, S, T);\n"
    "      if ((c0 & 4u) != 0u) dsum.a = fr;\n"
    "      if ((c0 & 8u) != 0u) ssum.a = fr;\n"
    "    }\n"
    "    float dp = dot(lv, N);\n"
    "    if ((lcfg & 2u) != 0u) dp = abs(dp);\n"
    "    else if (dp < 0.0) dp = 0.0;\n"
    "    float clampf = 1.0;\n"
    "    if ((c0 & (1u << 27)) != 0u) clampf = (dp == 0.0) ? 0.0 : 1.0;\n"
    "    if ((lcfg & 0xCu) != 0u) {\n"
    "      float g = dot(hv, hv);\n"
    "      g = (g == 0.0) ? 0.0 : min(dp / g, 1.0);\n"
    "      if ((lcfg & 4u) != 0u) s0 = s0 * g;\n"
    "      if ((lcfg & 8u) != 0u) s1 = s1 * g;\n"
    "    }\n"
    "    float3 sp = ((en & 32u) != 0u) ? shadow.rgb : float3(1.0, 1.0, 1.0);\n"
    "    float3 ss = ((en & 64u) != 0u) ? shadow.rgb : float3(1.0, 1.0, 1.0);\n"
    "    dsum.rgb += (l_diff[li].rgb * dp * sp + l_amb[li].rgb) * dist * spot;\n"
    "    ssum.rgb += (s0 + s1) * clampf * dist * spot * ss;\n"
    "  }\n"
    "  if ((c0 & (1u << 19)) != 0u) {\n"
    "    if ((c0 & 4u) != 0u) dsum.a *= shadow.a;\n"
    "    if ((c0 & 8u) != 0u) ssum.a *= shadow.a;\n"
    "  }\n"
    "  dsum.rgb += l_gal.rgb;\n"
    "  pfc = (uint4)(saturate(dsum) * 255.0);\n"
    "  sfc = (uint4)(saturate(ssum) * 255.0);\n"
    "}\n"
    "PSOut PSMain(PS_IN i) {\n"
    "  PSOut o;\n"
    "  uint4 prim = (uint4)round(saturate(i.col) * 255.0);\n"
    "  uint4 zero = uint4(0, 0, 0, 0);\n"
    "  uint4 pfc = zero, sfc = zero;\n"
    /* Projection2D (unit 0, type 3): u/v /= tc0_w (p_sample_tex, Azahar
       sw_rasterizer.cpp); tc0_w is interpolated perspective-correct in vt.w.
       A zero w leaves the coordinates unchanged, as in the software path. */
    "  if (k_tex1[0].w == 3u && i.vt.w != 0.0) i.uv0 = i.uv0 / i.vt.w;\n"
    "  FT_PREPARE\n"
    "  uint4 t0 = SAMPLE_UNIT(0, i.uv0, rc0);\n"
    "  uint4 t1 = SAMPLE_UNIT(1, i.uv1, rc1);\n"
    "  uint4 t2 = SAMPLE_UNIT(2, i.uv2, rc2);\n"
    "  if (l_cfg.w != 0u) light_frag(i.quat, i.vt.xyz, t0, t1, t2, pfc, sfc);\n"
    "  uint4 res = zero;\n"
    "  uint bcol = k_buf.y;\n"
    "  uint4 nxt = uint4(bcol & 0xFFu, (bcol >> 8) & 0xFFu, (bcol >> 16) & 0xFFu, (bcol >> 24) & 0xFFu);\n"
    "  uint4 buffer = zero;\n"
    "  uint buf_in = k_buf.x;\n"
    "  [unroll] for (uint s = 0; s < 6; s++) {\n"
    "    uint4 srcw = k_src[s];\n"
    "    uint4 modw = k_mod[s];\n"
    "    uint4 opsw = k_ops[s];\n"
    "    uint cst = k_cst[s].x;\n"
    "    uint4 cstc = uint4(cst & 0xFFu, (cst >> 8) & 0xFFu, (cst >> 16) & 0xFFu, (cst >> 24) & 0xFFu);\n"
    "    uint scl = k_scl[s].x;\n"
    "    uint cs1 = srcw.x & 15u, cs2 = (srcw.x >> 4) & 15u, cs3 = (srcw.x >> 8) & 15u;\n"
    "    uint as1 = (srcw.x >> 16) & 15u, as2 = (srcw.x >> 20) & 15u, as3 = (srcw.x >> 24) & 15u;\n"
    "    uint cm1 = modw.x & 15u, cm2 = (modw.x >> 4) & 15u, cm3 = (modw.x >> 8) & 15u;\n"
    "    uint am1 = (modw.x >> 12) & 7u, am2 = (modw.x >> 16) & 7u, am3 = (modw.x >> 20) & 7u;\n"
    "    uint cop = opsw.x & 15u, aop = (opsw.x >> 16) & 15u;\n"
    "    uint cshift = scl & 3u, ashift = (scl >> 16) & 3u;\n"
    "    uint cmul = (cshift < 3u) ? (1u << cshift) : 1u;\n"
    "    uint amul = (ashift < 3u) ? (1u << ashift) : 1u;\n"
    "    if (s != 0u && cop == 0u && aop == 0u && cm1 == 0u && am1 == 0u &&\n"
    "        cs1 == 15u && as1 == 15u && cshift == 0u && ashift == 0u &&\n"
    "        ((buf_in & ((1u << (8u + s)) | (1u << (12u + s)))) == 0u))\n"
    "      continue;\n"
    "    if (s == 0u) {\n"
    "      if (cs1 == 15u) cs1 = cs3;\n"
    "      if (cs2 == 15u) cs2 = cs3;\n"
    "    }\n"
    "    uint4 s1 = tev_src(cs1, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "    uint4 s2 = tev_src(cs2, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "    uint4 s3 = tev_src(cs3, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "    uint3 ci = ccomb(cop, cmod(cm1, s1), cmod(cm2, s2), cmod(cm3, s3));\n"
    "    uint ao;\n"
    "    if (cop == 7u) ao = ci.x;\n"
    "    else {\n"
    "      uint4 a1 = tev_src(as1, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "      uint4 a2 = tev_src(as2, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "      uint4 a3 = tev_src(as3, prim, pfc, sfc, t0, t1, t2, buffer, cstc, res);\n"
    "      ao = acomb(aop, amod(am1, a1), amod(am2, a2), amod(am3, a3));\n"
    "    }\n"
    "    res = uint4(min(ci * cmul, 255u), min(ao * amul, 255u));\n"
    "    buffer = nxt;\n"
    "    if (s < 4u) {\n"
    "      if (buf_in & (1u << (8u + s))) nxt.rgb = res.rgb;\n"
    "      if (buf_in & (1u << (12u + s))) nxt.a = res.a;\n"
    "    }\n"
    "  }\n"
    "  if (k_param.w > 0.5) {\n"
    "    uint r = (uint)floor(saturate(k_param2.y) * 255.0 + 0.5);\n"
    "    if (!pica_cmp((uint)k_param2.x, res.a, r)) discard;\n"
    "  }\n"
    "  float d = (0.0 - i.pos.z) * k_param.x + k_param.y;\n"
    "  d = saturate(d);\n"
    "  float dq = (k_param.z > 0.0) ? floor(d * k_param.z) / k_param2.z : d;\n"
    "  if (k_fog.x == 5u) {\n"
    "    float fog_index = ((k_fog.y != 0u) ? (1.0 - d) : d) * 128.0;\n"
    "    float fi = clamp(floor(fog_index), 0.0, 127.0);\n"
    "    float ff = fog_index - fi;\n"
    "    uint e = k_fog_lut[(uint)fi].x;\n"
    "    int rawdiff = (int)(e & 0x1FFFu);\n"
    "    if ((rawdiff & 0x1000) != 0) rawdiff -= 0x2000;\n"
    "    float fact = saturate((float)((e >> 13) & 0x7FFu) / 2047.0 +\n"
    "                          (float)rawdiff / 2047.0 * ff);\n"
    "    uint3 fc = uint3(k_fog.z & 0xFFu, (k_fog.z >> 8) & 0xFFu, (k_fog.z >> 16) & 0xFFu);\n"
    "    res.rgb = (uint3)floor((float3)res.rgb * fact +\n"
    "                           (1.0 - fact) * (float3)fc);\n"
    "  }\n"
    "  if (k_om.x != 0u || k_om.y != 0u) {\n"
    "    uint4 dst = (uint4)round(tshadow.Load(int3((int2)i.pos.xy, 0)) * 255.0);\n"
    "    if (k_om.x != 0u) {\n"
    "      uint srgb = k_blend.z & 15u, drgb = (k_blend.z >> 8) & 15u;\n"
    "      uint sa = k_blend.w & 15u, da = (k_blend.w >> 8) & 15u;\n"
    "      uint4 cst = uint4(k_om.z & 0xFFu, (k_om.z >> 8) & 0xFFu,\n"
    "                        (k_om.z >> 16) & 0xFFu, (k_om.z >> 24) & 0xFFu);\n"
    "      uint4 outb = res;\n"
    "      [unroll] for (uint k = 0; k < 4u; k++) {\n"
    "        uint sf = (k == 3u) ? sa : srgb;\n"
    "        uint df = (k == 3u) ? da : drgb;\n"
    "        uint eq = (k == 3u) ? k_blend.y : k_blend.x;\n"
    "        int sv = (int)res[k] * (int)blend_factor(sf, k, res, dst, cst);\n"
    "        int dv = (int)dst[k] * (int)blend_factor(df, k, res, dst, cst);\n"
    "        outb[k] = (uint)clamp(blend_eq(eq, sv, dv), 0, 255);\n"
    "      }\n"
    "      res = outb;\n"
    "    }\n"
    "    if (k_om.y != 0u) {\n"
    "      res = uint4(logic_op(res.r, dst.r, k_om.y),\n"
    "                      logic_op(res.g, dst.g, k_om.y),\n"
    "                      logic_op(res.b, dst.b, k_om.y),\n"
    "                      logic_op(res.a, dst.a, k_om.y));\n"
    "    }\n"
    "  }\n"
    "  o.col = float4(res.rgb, res.a) / 255.0;\n"
    "  o.dep = float4(dq, dq, dq, 1.0);\n"
    "  o.d = dq;\n"
    "  return o;\n"
    "}\n";



static uint32_t p_morton_offset(uint32_t x, uint32_t y, uint32_t bpp) {
    static const uint32_t xlut[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static const uint32_t ylut[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
    uint32_t i = xlut[x & 7u] + ylut[y & 7u];
    return (i + (x & ~7u) * 8u) * bpp;
}

static uint32_t fmt_bpp(uint32_t fmt) {
    switch (fmt) {
    case 1: return 3;
    case 2: case 3: case 4: return 2;
    default: return 4;
    }
}

static uint32_t depth_bpp(uint32_t fmt) {
    switch (fmt) {
    case 0: return 2;
    case 2: return 3;
    default: return 4;
    }
}

static uint32_t depth_bits(uint32_t fmt) { return (fmt == 0) ? 16u : 24u; }

static DXGI_FORMAT depth_dxgi(uint32_t fmt) {
    if (fmt == 3) return DXGI_FORMAT_D24_UNORM_S8_UINT;
    if (fmt == 0) return DXGI_FORMAT_D16_UNORM;
    return DXGI_FORMAT_D32_FLOAT;
}

/* Decode the guest depth/stencil buffer (PICA tiling) into the staging surface of the
 D3D depth target (or back). Byte order as p_depth_get/
 p_depth_set: D16=2 bytes, D24=3 bytes, D24S8=4 bytes (stencil in the 4th byte). */
/* Fast path (work package 8) for fully addressable buffers with
 8-pixel edge lengths: per 8-pixel tile row, the pixels lie at fixed
 Morton offsets (tile_xlut). Result bit-identical to the general loop
 with p_morton_offset; formats that are only reordered (RGBA8 with
 byte swap, D16, D24S8) run through it. */
static const uint32_t tile_xlut[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
static const uint32_t tile_ylut[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
static int tile_fast_ok(const unsigned char *mem, int w, int h, uint32_t bpp, uint32_t size)
{
    return mem != NULL && w > 0 && h > 0 && (w & 7) == 0 && (h & 7) == 0 &&
           (uint64_t)w * (uint64_t)h * bpp <= size;
}
/* Guest address of the pixel row yp (row y' = h-1-y), tile column 0. */
static size_t tile_row_off(uint32_t yp, uint32_t w, uint32_t bpp)
{
    return ((size_t)(yp & ~7u) * w + tile_ylut[yp & 7u]) * bpp;
}

static void depth_from_guest(const HwDrawState *st, unsigned char *base,
                             uint32_t pitch, int w, int h) {
    uint32_t bpp = depth_bpp(st->depth_format);
    uint32_t maxv = (1u << depth_bits(st->depth_format)) - 1u;
    int x, y;
    if ((st->depth_format == 3u || st->depth_format == 0u) &&
        tile_fast_ok(st->depth_mem, w, h, bpp, st->depth_size)) {
        /* D24S8: guest word z | s << 24 == D24_UNORM_S8_UINT; D16 1:1. */
        for (y = 0; y < h; y++) {
            uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
            const unsigned char *src = st->depth_mem + tile_row_off(yp, (uint32_t)w, bpp);
            unsigned char *row = base + (size_t)y * pitch;
            int tx, k;
            for (tx = 0; tx < w; tx += 8) {
                const unsigned char *tile = src + (size_t)tx * 8u * bpp;
                for (k = 0; k < 8; k++)
                    memcpy(row + (size_t)(tx + k) * bpp, tile + tile_xlut[k] * bpp, bpp);
            }
        }
        return;
    }
    for (y = 0; y < h; y++) {
        uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
        unsigned char *row = base + (size_t)y * pitch;
        for (x = 0; x < w; x++) {
            uint32_t off = p_morton_offset((uint32_t)x, yp, bpp) +
                           (yp & ~7u) * (uint32_t)w * bpp;
            uint32_t z = maxv, s = 0;
            if (st->depth_mem != NULL && (size_t)off + bpp <= st->depth_size) {
                const unsigned char *p = st->depth_mem + off;
                z = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
                if (st->depth_format != 0u)
                    z |= (uint32_t)p[2] << 16;
                if (st->depth_format == 3u) s = p[3];
            }
            if (st->depth_format == 0u) {
                ((uint16_t *)row)[x] = (uint16_t)z;
            } else if (st->depth_format == 3u) {
                ((uint32_t *)row)[x] = (z & 0xFFFFFFu) | (s << 24);
            } else {
                /* D24 is D32_FLOAT in D3D. Scaling is done with 2^24
                 (power of two = exact in float): z/2^24 is exactly representable for every
                 z < 2^24, and the back-calculation
                 f*2^24 in depth_to_guest recovers z constructively, bit-identical,
                 (no 1-LSB drift for untouched pixels). */
                ((float *)row)[x] = (float)z / 16777216.0f;
            }
        }
    }
}

static void depth_to_guest(const HwDrawState *st, const unsigned char *base,
                           uint32_t pitch, int w, int h) {
    uint32_t bpp = depth_bpp(st->depth_format);
    int x, y;
    if (st->depth_mem == NULL) return;
    if ((st->depth_format == 3u || st->depth_format == 0u) &&
        tile_fast_ok(st->depth_mem, w, h, bpp, st->depth_size)) {
        /* Inverse of the fast path in depth_from_guest (bit-identical to the
           loop below: z and s land byte-wise at the same positions). */
        for (y = 0; y < h; y++) {
            uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
            unsigned char *dst = st->depth_mem + tile_row_off(yp, (uint32_t)w, bpp);
            const unsigned char *row = base + (size_t)y * pitch;
            int tx, k;
            for (tx = 0; tx < w; tx += 8) {
                unsigned char *tile = dst + (size_t)tx * 8u * bpp;
                for (k = 0; k < 8; k++)
                    memcpy(tile + tile_xlut[k] * bpp, row + (size_t)(tx + k) * bpp, bpp);
            }
        }
        return;
    }
    for (y = 0; y < h; y++) {
        uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
        const unsigned char *row = base + (size_t)y * pitch;
        for (x = 0; x < w; x++) {
            uint32_t off = p_morton_offset((uint32_t)x, yp, bpp) +
                           (yp & ~7u) * (uint32_t)w * bpp;
            uint32_t z, s = 0;
            if ((size_t)off + bpp > st->depth_size) continue;
            if (st->depth_format == 0u) {
                z = ((const uint16_t *)row)[x];
            } else if (st->depth_format == 3u) {
                uint32_t v = ((const uint32_t *)row)[x];
                z = v & 0xFFFFFFu;
                s = (v >> 24) & 0xFFu;
            } else {
                float f = ((const float *)row)[x];
                /* Exact inverse of depth_from_guest (scale 2^24). */
                if (!(f == f)) f = 0.0f;          /* NaN */
                if (f < 0.0f) f = 0.0f;
                if (f > 1.0f) f = 1.0f;
                z = (uint32_t)(f * 16777216.0f);
                if (z > 0xFFFFFFu) z = 0xFFFFFFu;
            }
            /* As p_depth_set: D16 = 2 bytes, D24/D24S8 = 3 bytes. */
            st->depth_mem[off] = (unsigned char)(z & 0xFFu);
            st->depth_mem[off + 1u] = (unsigned char)((z >> 8) & 0xFFu);
            if (st->depth_format != 0u)
                st->depth_mem[off + 2u] = (unsigned char)((z >> 16) & 0xFFu);
            if (st->depth_format == 3u)
                st->depth_mem[off + 3u] = (unsigned char)(s & 0xFFu);
        }
    }
}

/* ---- Shadow copy of the guest target (hw_list_begin) ---------------------- */

static void shadow_invalidate(void) {
    g_sh_valid = 0;
    g_sh_color_len = 0;
    g_sh_depth_len = 0;
}

static int shadow_reserve(unsigned char **buf, uint32_t *cap, uint32_t need) {
    unsigned char *p;
    if (*cap >= need) return 1;
    p = (unsigned char *)realloc(*buf, need);
    if (!p) return 0;
    *buf = p;
    *cap = need;
    return 1;
}

/* Records the guest bytes of the current target. Called after each flush and
 * after each reload: this makes the copy exactly the state D3D knows. */
static void shadow_capture(void) {
    uint32_t clen = 0, dlen = 0;
    if (!g_have_state || g_target_w <= 0 || g_target_h <= 0) {
        shadow_invalidate();
        return;
    }
    if (g_state.color_mem != NULL) {
        uint64_t n = (uint64_t)g_target_w * (uint64_t)g_target_h *
                     fmt_bpp(g_state.color_format);
        if (n > g_state.color_size) { shadow_invalidate(); return; }
        clen = (uint32_t)n;
    }
    if (g_state.depth_mem != NULL) {
        uint64_t n = (uint64_t)g_target_w * (uint64_t)g_target_h *
                     depth_bpp(g_state.depth_format);
        if (n > g_state.depth_size) { shadow_invalidate(); return; }
        dlen = (uint32_t)n;
    }
    if (!shadow_reserve(&g_sh_color, &g_sh_color_cap, clen) ||
        !shadow_reserve(&g_sh_depth, &g_sh_depth_cap, dlen)) {
        shadow_invalidate();
        return;
    }
    if (clen) memcpy(g_sh_color, gv(g_state.color_mem), clen);
    if (dlen) memcpy(g_sh_depth, gv(g_state.depth_mem), dlen);
    g_sh_color_len = clen;
    g_sh_depth_len = dlen;
    g_sh_valid = 1;
}

static void color_decode(const unsigned char *m, uint32_t fmt,
                         unsigned char out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    switch (fmt) {
    case 1:
        out[2] = m[0]; out[1] = m[1]; out[0] = m[2]; out[3] = 255;
        break;
    case 2: {
        uint32_t v = m[0] | ((uint32_t)m[1] << 8);
        out[0] = (unsigned char)(((v >> 11) & 0x1Fu) * 255u / 31u);
        out[1] = (unsigned char)(((v >> 6) & 0x1Fu) * 255u / 31u);
        out[2] = (unsigned char)(((v >> 1) & 0x1Fu) * 255u / 31u);
        out[3] = (unsigned char)((v & 1u) ? 255u : 0u);
        break;
    }
    case 3: {
        uint32_t v = m[0] | ((uint32_t)m[1] << 8);
        out[0] = (unsigned char)(((v >> 11) & 0x1Fu) * 255u / 31u);
        out[1] = (unsigned char)(((v >> 5) & 0x3Fu) * 255u / 63u);
        out[2] = (unsigned char)((v & 0x1Fu) * 255u / 31u);
        out[3] = 255;
        break;
    }
    case 4: {
        uint32_t v = m[0] | ((uint32_t)m[1] << 8);
        out[0] = (unsigned char)(((v >> 12) & 0xFu) * 17u);
        out[1] = (unsigned char)(((v >> 8) & 0xFu) * 17u);
        out[2] = (unsigned char)(((v >> 4) & 0xFu) * 17u);
        out[3] = (unsigned char)((v & 0xFu) * 17u);
        break;
    }
    default:
        out[3] = m[0]; out[2] = m[1]; out[1] = m[2]; out[0] = m[3];
        break;
    }
}

static void color_encode(unsigned char *m, uint32_t fmt,
                         const unsigned char in[4]) {
    unsigned r = in[0], g = in[1], b = in[2], a = in[3];
    switch (fmt) {
    case 1:
        m[0] = (unsigned char)b; m[1] = (unsigned char)g; m[2] = (unsigned char)r;
        break;
    case 2: {
        uint32_t v = ((r >> 3) << 11) | ((g >> 3) << 6) | ((b >> 3) << 1) | (a >> 7);
        m[0] = (unsigned char)(v & 0xFFu); m[1] = (unsigned char)(v >> 8);
        break;
    }
    case 3: {
        uint32_t v = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
        m[0] = (unsigned char)(v & 0xFFu); m[1] = (unsigned char)(v >> 8);
        break;
    }
    case 4: {
        uint32_t v = ((r >> 4) << 12) | ((g >> 4) << 8) | ((b >> 4) << 4) | (a >> 4);
        m[0] = (unsigned char)(v & 0xFFu); m[1] = (unsigned char)(v >> 8);
        break;
    }
    default:
        m[0] = (unsigned char)a; m[1] = (unsigned char)b;
        m[2] = (unsigned char)g; m[3] = (unsigned char)r;
        break;
    }
}

static int same_target(const HwDrawState *a, const HwDrawState *b) {
    return a->color_mem == b->color_mem && a->color_size == b->color_size &&
           a->color_width == b->color_width && a->color_height == b->color_height &&
           a->color_format == b->color_format && a->depth_mem == b->depth_mem &&
           a->depth_size == b->depth_size && a->depth_format == b->depth_format;
}

/* Loading a depth/stencil target from the guest without a CPU wait. The old path
 * wrote through g_depth_stage (Map WRITE), the same staging texture into which
 * hw_publish_l copies the depth result: if that copy is still queued (result
 * published, then discarded by a MemoryFill without being read), Map waits for
 * the GPU to finish all rendering before it, a full stall (scene transition:
 * clear, reload, per eye and frame). Instead: decode into a CPU buffer,
 * UpdateSubresource into a typeless DEFAULT texture of the same format group
 * and CopyResource to the depth target; same bytes, no Map. Every pixel of the
 * buffer is written by depth_from_guest, so the result equals the old path. */
#define HW_DUP_N 4
static ID3D11Texture2D *g_dup_tex[HW_DUP_N];
static int g_dup_w[HW_DUP_N], g_dup_h[HW_DUP_N];
static uint32_t g_dup_fmt[HW_DUP_N];
static unsigned g_dup_use[HW_DUP_N], g_dup_clock;
static unsigned char *g_dup_buf;
static size_t g_dup_cap;

static void depth_upload_release(void)
{
    int i;
    for (i = 0; i < HW_DUP_N; i++) {
        if (g_dup_tex[i]) ID3D11Texture2D_Release(g_dup_tex[i]);
        g_dup_tex[i] = NULL;
        g_dup_w[i] = g_dup_h[i] = 0;
    }
    free(g_dup_buf);
    g_dup_buf = NULL;
    g_dup_cap = 0;
}

static int depth_upload(const HwDrawState *st, int w, int h)
{
    const uint32_t px = st->depth_format == 0u ? 2u : 4u, pitch = (uint32_t)w * px;
    const size_t need = (size_t)pitch * (size_t)h;
    D3D11_TEXTURE2D_DESC td;
    int i, k = -1;
    if (g_depth_dsv_tex == NULL || w <= 0 || h <= 0) return 0;
    for (i = 0; i < HW_DUP_N; i++)
        if (g_dup_tex[i] && g_dup_w[i] == w && g_dup_h[i] == h &&
            g_dup_fmt[i] == st->depth_format) { k = i; break; }
    if (k < 0) {
        k = 0;
        for (i = 0; i < HW_DUP_N; i++) {
            if (!g_dup_tex[i]) { k = i; break; }
            if (g_dup_use[i] < g_dup_use[k]) k = i;
        }
        if (g_dup_tex[k]) { ID3D11Texture2D_Release(g_dup_tex[k]); g_dup_tex[k] = NULL; }
        memset(&td, 0, sizeof(td));
        td.Width = (UINT)w; td.Height = (UINT)h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = (st->depth_format == 0u) ? DXGI_FORMAT_R16_TYPELESS :
                    (st->depth_format == 3u) ? DXGI_FORMAT_R24G8_TYPELESS :
                                               DXGI_FORMAT_R32_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_dup_tex[k]))) {
            g_dup_tex[k] = NULL;
            return 0;
        }
        g_dup_w[k] = w;
        g_dup_h[k] = h;
        g_dup_fmt[k] = st->depth_format;
    }
    if (g_dup_cap < need) {
        unsigned char *b = (unsigned char *)realloc(g_dup_buf, need);
        if (b == NULL) return 0;
        g_dup_buf = b;
        g_dup_cap = need;
    }
    g_dup_use[k] = ++g_dup_clock;
    depth_from_guest(st, g_dup_buf, pitch, w, h);
    ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_dup_tex[k], 0, NULL,
                                          g_dup_buf, pitch, 0);
    ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)g_depth_dsv_tex,
                                     (ID3D11Resource *)g_dup_tex[k]);
    return 1;
}

static void release_targets(void) {
    if (g_color_srv) { ID3D11ShaderResourceView_Release(g_color_srv); g_color_srv = NULL; }
    if (g_depth_srv) { ID3D11ShaderResourceView_Release(g_depth_srv); g_depth_srv = NULL; }
    if (g_stencil_srv) { ID3D11ShaderResourceView_Release(g_stencil_srv); g_stencil_srv = NULL; }
    g_cur_surf = NULL;
    if (g_color_stage) { ID3D11Texture2D_Release(g_color_stage); g_color_stage = NULL; }
    if (g_color_shadow_srv) { ID3D11ShaderResourceView_Release(g_color_shadow_srv); g_color_shadow_srv = NULL; }
    if (g_color_shadow) { ID3D11Texture2D_Release(g_color_shadow); g_color_shadow = NULL; }
    if (g_color_rtv) { ID3D11RenderTargetView_Release(g_color_rtv); g_color_rtv = NULL; }
    if (g_color_tex) { ID3D11Texture2D_Release(g_color_tex); g_color_tex = NULL; }
    if (g_depth_stage) { ID3D11Texture2D_Release(g_depth_stage); g_depth_stage = NULL; }
    if (g_dsv) { ID3D11DepthStencilView_Release(g_dsv); g_dsv = NULL; }
    if (g_depth_dsv_tex) { ID3D11Texture2D_Release(g_depth_dsv_tex); g_depth_dsv_tex = NULL; }
    g_target_w = g_target_h = 0;
    g_pend_id[0] = g_pend_id[1] = 0;
}

/* ---- Target cache (work package 8) ----------------------------------------
 * If the game switches between targets (in the 3D dialog, per field: figure
 * intermediate target 512x800 <-> screen), create_targets previously recreated all
 * D3D resources anew and fully decoded color and depth from the
 * guest. Now the most recently used targets stay together with a shadow copy of the
 * guest bytes (as for hw_list_begin). When switching back:
 *   - guest bytes equal to the shadow copy and GPU contents == guest (after the
 *     write-back, nothing discarded): continue rendering without reloading;
 *   - otherwise refill the existing textures from the guest.
 * Continuing to render is bit-identical to reloading, because the return path
 * is lossless: color only RGBA8 (UNORM8 <-> guest bytes 1:1), depth D16/D24S8 as
 * UNORM, or D24 as D32_FLOAT with z/2^24 (the shader writes exactly these
 * quantized values, depth_to_guest/depth_from_guest are inverses). Other
 * color formats and targets without a depth buffer are always reloaded.
 * In the 3D dialog keeping does not apply (the game clears both targets before
 * each draw via MemoryFill); there the cache saves creating the
 * D3D resources on every switch. */
typedef struct {
    int used;
    HwDrawState st;                 /* Target fields (same_target) */
    int scale;
    int content_ok;                 /* GPU contents == shadow copy */
    unsigned long long last_use;
    ID3D11Texture2D *color_tex, *color_shadow, *color_stage, *depth_tex, *depth_stage;
    ID3D11RenderTargetView *color_rtv;
    ID3D11ShaderResourceView *color_srv, *color_shadow_srv, *depth_srv, *stencil_srv;
    ID3D11DepthStencilView *dsv;
    unsigned char *sh_color, *sh_depth;
    uint32_t sh_color_cap, sh_depth_cap, sh_color_len, sh_depth_len;
    int sh_valid;
    unsigned long long pend[2];     /* like g_pend_id */
} HwTgt;
#define HW_TGT_N 4
static HwTgt g_tgt[HW_TGT_N];
static unsigned long long g_tgt_clock;
static int g_tgt_reused;                    /* last create_targets without reload */
static unsigned long long g_tgt_kept;       /* Diagnostics: switches without reload */

static void tgt_release(HwTgt *t)
{
#define TREL(p, T) if (t->p) { T##_Release(t->p); t->p = NULL; }
    TREL(color_srv, ID3D11ShaderResourceView);
    TREL(depth_srv, ID3D11ShaderResourceView);
    TREL(stencil_srv, ID3D11ShaderResourceView);
    TREL(color_stage, ID3D11Texture2D);
    TREL(color_shadow_srv, ID3D11ShaderResourceView);
    TREL(color_shadow, ID3D11Texture2D);
    TREL(color_rtv, ID3D11RenderTargetView);
    TREL(color_tex, ID3D11Texture2D);
    TREL(depth_stage, ID3D11Texture2D);
    TREL(dsv, ID3D11DepthStencilView);
    TREL(depth_tex, ID3D11Texture2D);
#undef TREL
    free(t->sh_color);
    free(t->sh_depth);
    memset(t, 0, sizeof(*t));
}

static void tgt_release_all(void)
{
    int i;
    for (i = 0; i < HW_TGT_N; i++) tgt_release(&g_tgt[i]);
}

/* Put the current target (globals) into a cache slot. */
static void tgt_park(void)
{
    HwTgt *t = NULL;
    int i;
    if (g_color_tex == NULL || g_target_w <= 0) {
        release_targets();
        return;
    }
    for (i = 0; i < HW_TGT_N; i++)
        if (!g_tgt[i].used) { t = &g_tgt[i]; break; }
    if (t == NULL) {
        t = &g_tgt[0];
        for (i = 1; i < HW_TGT_N; i++)
            if (g_tgt[i].last_use < t->last_use) t = &g_tgt[i];
        tgt_release(t);
    }
    t->used = 1;
    t->st = g_state;
    t->scale = g_scale;
    t->content_ok = g_sh_valid && !g_rendered && !g_guest_dirty &&
                    g_state.color_format == 0u && g_state.color_mem != NULL &&
                    g_state.depth_mem != NULL && g_sh_color_len != 0u && g_sh_depth_len != 0u;
    t->last_use = ++g_tgt_clock;
    t->color_tex = g_color_tex; t->color_rtv = g_color_rtv; t->color_srv = g_color_srv;
    t->color_shadow = g_color_shadow; t->color_shadow_srv = g_color_shadow_srv;
    t->color_stage = g_color_stage;
    t->depth_tex = g_depth_dsv_tex; t->dsv = g_dsv; t->depth_srv = g_depth_srv;
    t->stencil_srv = g_stencil_srv; t->depth_stage = g_depth_stage;
    t->sh_color = g_sh_color; t->sh_depth = g_sh_depth;
    t->sh_color_cap = g_sh_color_cap; t->sh_depth_cap = g_sh_depth_cap;
    t->sh_color_len = g_sh_color_len; t->sh_depth_len = g_sh_depth_len;
    t->sh_valid = g_sh_valid;
    t->pend[0] = g_pend_id[0]; t->pend[1] = g_pend_id[1];
    g_pend_id[0] = g_pend_id[1] = 0;
    g_color_tex = NULL; g_color_rtv = NULL; g_color_srv = NULL;
    g_color_shadow = NULL; g_color_shadow_srv = NULL; g_color_stage = NULL;
    g_depth_dsv_tex = NULL; g_dsv = NULL; g_depth_srv = NULL; g_stencil_srv = NULL;
    g_depth_stage = NULL;
    g_sh_color = NULL; g_sh_depth = NULL;
    g_sh_color_cap = g_sh_depth_cap = 0;
    shadow_invalidate();
    g_cur_surf = NULL;
    g_target_w = g_target_h = 0;
}

/* Fetch the cache slot for st into the globals; return 1 = continue rendering
 * without reloading (guest bytes unchanged since the write-back). */
static int tgt_take(const HwDrawState *st, int *found)
{
    HwTgt *t = NULL;
    int i, same;
    *found = 0;
    for (i = 0; i < HW_TGT_N; i++)
        if (g_tgt[i].used && g_tgt[i].scale == g_scale && same_target(&g_tgt[i].st, st)) {
            t = &g_tgt[i];
            break;
        }
    if (t == NULL) return 0;
    *found = 1;
    /* A part not yet read back (HwPub alive) is protected and
       thus unchanged; only check the remaining parts against the shadow copy. */
    if (t->content_ok && t->sh_valid) {
        if (!pub_live(t->pend[0])) pub_access_l(st->color_mem, t->sh_color_len, 0, "target_check");
        if (!pub_live(t->pend[1])) pub_access_l(st->depth_mem, t->sh_depth_len, 0, "target_check");
    }
    same = t->content_ok && t->sh_valid &&
           (pub_live(t->pend[0]) ||
            memcmp(gv(st->color_mem), t->sh_color, t->sh_color_len) == 0) &&
           (pub_live(t->pend[1]) ||
            memcmp(gv(st->depth_mem), t->sh_depth, t->sh_depth_len) == 0);
    g_pend_id[0] = same ? t->pend[0] : 0;
    g_pend_id[1] = same ? t->pend[1] : 0;
    g_color_tex = t->color_tex; g_color_rtv = t->color_rtv; g_color_srv = t->color_srv;
    g_color_shadow = t->color_shadow; g_color_shadow_srv = t->color_shadow_srv;
    g_color_stage = t->color_stage;
    g_depth_dsv_tex = t->depth_tex; g_dsv = t->dsv; g_depth_srv = t->depth_srv;
    g_stencil_srv = t->stencil_srv; g_depth_stage = t->depth_stage;
    g_sh_color = t->sh_color; g_sh_depth = t->sh_depth;
    g_sh_color_cap = t->sh_color_cap; g_sh_depth_cap = t->sh_depth_cap;
    if (same) {
        g_sh_color_len = t->sh_color_len;
        g_sh_depth_len = t->sh_depth_len;
        g_sh_valid = 1;
    } else {
        shadow_invalidate();
    }
    memset(t, 0, sizeof(*t));       /* Resources now belong to the globals */
    return same;
}

static int create_targets(const HwDrawState *st) {
    D3D11_TEXTURE2D_DESC td;
    D3D11_RENDER_TARGET_VIEW_DESC rd;
    D3D11_DEPTH_STENCIL_VIEW_DESC dd;
    D3D11_MAPPED_SUBRESOURCE map;
    int w = (int)st->color_width, h = (int)st->color_height;
    unsigned char *stage;
    uint32_t bpp = fmt_bpp(st->color_format);
    int x, y, found = 0, keep;
    DXGI_FORMAT dfmt = depth_dxgi(st->depth_format);
    HwDrawState sv;                 /* st with secondary view (load) */
    const HwDrawState *st0 = st;    /* Guest pointer (main view) */

    g_tgt_reused = 0;
    tgt_park();
    if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return 0;
    keep = tgt_take(st, &found);
    if (found) goto upload;

    memset(&td, 0, sizeof(td));
    td.Width = (UINT)w;
    td.Height = (UINT)h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    /* M17: at internal resolution > 1 the native target is
       enlarged after loading (surf_attach) and needs an SRV for this. */
    if (g_scale > 1) td.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_color_tex))) return 0;
    memset(&rd, 0, sizeof(rd));
    rd.Format = td.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    if (FAILED(ID3D11Device_CreateRenderTargetView(g_dev, (ID3D11Resource *)g_color_tex,
                                                   &rd, &g_color_rtv))) return 0;
    if (g_scale > 1 && FAILED(ID3D11Device_CreateShaderResourceView(
            g_dev, (ID3D11Resource *)g_color_tex, NULL, &g_color_srv))) return 0;

    /* Shadow copy of the color target for LogicOp and shader blending. */
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_color_shadow))) return 0;
    {
        D3D11_SHADER_RESOURCE_VIEW_DESC sv;
        memset(&sv, 0, sizeof(sv));
        sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        if (FAILED(ID3D11Device_CreateShaderResourceView(
                g_dev, (ID3D11Resource *)g_color_shadow, &sv, &g_color_shadow_srv)))
            return 0;
    }

    /* Depth/stencil target in guest format (D16/D24/D24S8) plus staging for
       loading and write-back. */
    memset(&td, 0, sizeof(td));
    td.Width = (UINT)w; td.Height = (UINT)h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = dfmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (g_scale > 1) {
        /* typeless, so that surf_upscale_depth can read depth/stencil */
        td.Format = (st->depth_format == 0u) ? DXGI_FORMAT_R16_TYPELESS :
                    (st->depth_format == 3u) ? DXGI_FORMAT_R24G8_TYPELESS :
                                               DXGI_FORMAT_R32_TYPELESS;
        td.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
    }
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_depth_dsv_tex))) return 0;
    td.Format = dfmt;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (g_scale > 1) {
        D3D11_SHADER_RESOURCE_VIEW_DESC sv;
        memset(&sv, 0, sizeof(sv));
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        sv.Format = (st->depth_format == 0u) ? DXGI_FORMAT_R16_UNORM :
                    (st->depth_format == 3u) ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS :
                                               DXGI_FORMAT_R32_FLOAT;
        if (FAILED(ID3D11Device_CreateShaderResourceView(
                g_dev, (ID3D11Resource *)g_depth_dsv_tex, &sv, &g_depth_srv))) return 0;
        if (st->depth_format == 3u) {
            sv.Format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
            if (FAILED(ID3D11Device_CreateShaderResourceView(
                    g_dev, (ID3D11Resource *)g_depth_dsv_tex, &sv, &g_stencil_srv))) return 0;
        }
    }
    memset(&dd, 0, sizeof(dd));
    dd.Format = dfmt;
    dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    if (FAILED(ID3D11Device_CreateDepthStencilView(g_dev, (ID3D11Resource *)g_depth_dsv_tex,
                                                    &dd, &g_dsv))) return 0;

    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_depth_stage))) return 0;

    /* Staging texture for the color write-back path. */
    memset(&td, 0, sizeof(td));
    td.Width = (UINT)w; td.Height = (UINT)h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &g_color_stage))) return 0;

upload:
    if (keep) {
        g_tgt_kept++;
    } else {
        /* Reloading reads the guest bytes: pending results in this
           range (also of the target itself) are first written to the guest. */
        g_pend_id[0] = g_pend_id[1] = 0;
        if (st->color_mem)
            pub_access_l(st->color_mem, (uint64_t)w * h * bpp, 0, "target_load");
        if (st->depth_mem)
            pub_access_l(st->depth_mem, (uint64_t)w * h * depth_bpp(st->depth_format), 0,
                         "target_load");
        sv = *st;
        sv.color_mem = gv(st->color_mem);
        sv.depth_mem = gv(st->depth_mem);
        st = &sv;
        /* Decode guest contents into a linear RGBA8 surface (PICA tiling). */
        stage = (unsigned char *)calloc((size_t)w * h * 4u, 1);
        if (!stage) return 0;
        if (st->color_format == 0u && tile_fast_ok(st->color_mem, w, h, 4u, st->color_size)) {
            /* RGBA8 (guest A,B,G,R): byte swap like color_decode format 0 */
            for (y = 0; y < h; y++) {
                uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
                const unsigned char *src = st->color_mem + tile_row_off(yp, (uint32_t)w, 4u);
                uint32_t *row = (uint32_t *)(stage + (size_t)y * (size_t)w * 4u);
                int tx, k;
                for (tx = 0; tx < w; tx += 8) {
                    const unsigned char *tile = src + (size_t)tx * 32u;
                    for (k = 0; k < 8; k++) {
                        uint32_t v;
                        memcpy(&v, tile + tile_xlut[k] * 4u, 4);
                        row[tx + k] = (v >> 24) | ((v >> 8) & 0xFF00u) |
                                      ((v << 8) & 0xFF0000u) | (v << 24);
                    }
                }
            }
        } else if (st->color_mem != NULL) {
            for (y = 0; y < h; y++) {
                uint32_t yp = (uint32_t)h - 1u - (uint32_t)y;
                unsigned char *row = stage + (size_t)y * (size_t)w * 4u;
                for (x = 0; x < w; x++) {
                    uint32_t off = p_morton_offset((uint32_t)x, yp, bpp) +
                                   (yp & ~7u) * (uint32_t)w * bpp;
                    unsigned char px[4];
                    if ((size_t)off + bpp > st->color_size) continue;
                    color_decode(st->color_mem + off, st->color_format, px);
                    memcpy(row + x * 4, px, 4);
                }
            }
        }
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_color_tex, 0, NULL,
                                              stage, (UINT)w * 4u, 0);
        free(stage);
        if (!depth_upload(st, w, h)) {
            if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_depth_stage, 0,
                                               D3D11_MAP_WRITE, 0, &map))) return 0;
            depth_from_guest(st, (unsigned char *)map.pData, map.RowPitch, w, h);
            ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_depth_stage, 0);
            ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)g_depth_dsv_tex,
                                             (ID3D11Resource *)g_depth_stage);
        }
        g_target_loads++;
    }
    g_tgt_reused = keep;
    g_target_w = w;
    g_target_h = h;
    g_dirty_y0 = 0x7FFFFFFF;
    g_dirty_y1 = -1;
    g_guest_dirty = 0;
    g_rendered = 0;
    g_depth_dirty = 0;
    surf_attach(st0);
    return 1;
}

static int init_pipeline(void) {
    D3D11_INPUT_ELEMENT_DESC elems[7];
    ID3DBlob *vsb = NULL, *psb = NULL, *err = NULL;
    D3D11_BUFFER_DESC bd;
    D3D11_RASTERIZER_DESC rd;
    D3D11_DEPTH_STENCIL_DESC ds;
    D3D11_BLEND_DESC bl;
    D3D11_TEXTURE2D_DESC td;
    D3D11_SUBRESOURCE_DATA sd;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv;
    unsigned char white[4] = {255, 255, 255, 255};
    ID3D11Texture2D *dummy = NULL;
    HRESULT hr;

    hr = g_pfn_d3d_compile(k_hlsl, strlen(k_hlsl), "pica_hw", NULL, NULL, "VSMain",
                    "vs_5_0", 0, 0, &vsb, &err);
    if (FAILED(hr)) {
        if (err) { fprintf(stderr, "[hw] VS error: %s\n", (char *)ID3D10Blob_GetBufferPointer(err)); }
        if (err) ID3D10Blob_Release(err);
        return 0;
    }
    hr = g_pfn_d3d_compile(k_hlsl, strlen(k_hlsl), "pica_hw", NULL, NULL, "PSMain",
                    "ps_5_0", 0, 0, &psb, &err);
    if (FAILED(hr)) {
        if (err) { fprintf(stderr, "[hw] PS error: %s\n", (char *)ID3D10Blob_GetBufferPointer(err)); }
        if (err) ID3D10Blob_Release(err);
        ID3D10Blob_Release(vsb);
        return 0;
    }
    memset(elems, 0, sizeof(elems));
    elems[0].SemanticName = "POSITION"; elems[0].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    elems[0].InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA;
    elems[1].SemanticName = "COLOR"; elems[1].SemanticIndex = 0;
    elems[1].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    elems[1].AlignedByteOffset = 16;
    elems[1].InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA;
    elems[2].SemanticName = "TEXCOORD"; elems[2].SemanticIndex = 0;
    elems[2].Format = DXGI_FORMAT_R32G32_FLOAT;
    elems[2].AlignedByteOffset = 32;
    elems[3].SemanticName = "TEXCOORD"; elems[3].SemanticIndex = 1;
    elems[3].Format = DXGI_FORMAT_R32G32_FLOAT;
    elems[3].AlignedByteOffset = 40;
    elems[4].SemanticName = "TEXCOORD"; elems[4].SemanticIndex = 2;
    elems[4].Format = DXGI_FORMAT_R32G32_FLOAT;
    elems[4].AlignedByteOffset = 48;
    elems[5].SemanticName = "TEXCOORD"; elems[5].SemanticIndex = 3;
    elems[5].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    elems[5].AlignedByteOffset = 56;           /* quat */
    elems[6].SemanticName = "TEXCOORD"; elems[6].SemanticIndex = 4;
    elems[6].Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    elems[6].AlignedByteOffset = 72;           /* view.xyz, tc0_w */
    elems[2].InputSlotClass = elems[3].InputSlotClass = elems[4].InputSlotClass =
        elems[5].InputSlotClass = elems[6].InputSlotClass =
        D3D11_INPUT_PER_VERTEX_DATA;
    if (FAILED(ID3D11Device_CreateVertexShader(g_dev, ID3D10Blob_GetBufferPointer(vsb),
                                               ID3D10Blob_GetBufferSize(vsb), NULL, &g_vs))) {
        ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb); return 0;
    }
    if (FAILED(ID3D11Device_CreatePixelShader(g_dev, ID3D10Blob_GetBufferPointer(psb),
                                              ID3D10Blob_GetBufferSize(psb), NULL, &g_ps))) {
        ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb); return 0;
    }
    if (FAILED(ID3D11Device_CreateInputLayout(g_dev, elems, 7,
                                              ID3D10Blob_GetBufferPointer(vsb),
                                              ID3D10Blob_GetBufferSize(vsb), &g_layout))) {
        ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb); return 0;
    }
    ID3D10Blob_Release(vsb);
    ID3D10Blob_Release(psb);

    /* TEV constant buffer: 176 words + k_om/k_blend/k_fog + fog LUT
       (128 x uint4) = 700 words. */
    memset(&bd, 0, sizeof(bd));
    bd.ByteWidth = 700u * 4u;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_cb))) return 0;

    /* Dynamic vertex ring buffer for the batched triangles. */
    {
        D3D11_BUFFER_DESC vd;
        memset(&vd, 0, sizeof(vd));
        vd.ByteWidth = (UINT)(sizeof(HwVertex) * (size_t)HW_VB_CAP);
        vd.Usage = D3D11_USAGE_DYNAMIC;
        vd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        vd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(ID3D11Device_CreateBuffer(g_dev, &vd, NULL, &g_vb))) return 0;
        g_vb_pos = 0;
    }

    /* Lighting-Constant-Buffer (LightCB, b1) */
    bd.ByteWidth = (UINT)sizeof(LightCbData);
    if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_lcb))) return 0;

    /* Lighting LUTs: 24 x 256 float2 (value, difference) */
    {
        D3D11_BUFFER_DESC lb;
        D3D11_SHADER_RESOURCE_VIEW_DESC lv;
        memset(&lb, 0, sizeof(lb));
        lb.ByteWidth = (UINT)sizeof(g_lut_cpu);
        lb.Usage = D3D11_USAGE_DEFAULT;
        lb.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(ID3D11Device_CreateBuffer(g_dev, &lb, NULL, &g_lut_buf))) return 0;
        memset(&lv, 0, sizeof(lv));
        lv.Format = DXGI_FORMAT_R32G32_FLOAT;
        lv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        lv.Buffer.FirstElement = 0;
        lv.Buffer.NumElements = 24u * 256u;
        if (FAILED(ID3D11Device_CreateShaderResourceView(
                g_dev, (ID3D11Resource *)g_lut_buf, &lv, &g_lut_srv)))
            return 0;
        g_lut_valid = 0;
    }

    memset(&rd, 0, sizeof(rd));
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    if (FAILED(ID3D11Device_CreateRasterizerState(g_dev, &rd, &g_rs))) return 0;

    memset(&ds, 0, sizeof(ds));
    ds.DepthEnable = FALSE;
    ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    ds.DepthFunc = D3D11_COMPARISON_ALWAYS;
    if (FAILED(ID3D11Device_CreateDepthStencilState(g_dev, &ds, &g_dss))) return 0;

    memset(&bl, 0, sizeof(bl));
    bl.RenderTarget[0].BlendEnable = FALSE;
    bl.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    bl.RenderTarget[1].BlendEnable = FALSE;
    bl.RenderTarget[1].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(ID3D11Device_CreateBlendState(g_dev, &bl, &g_bs))) return 0;

    /* 1x1 placeholder texture so that Load() is valid on unused units. */
    memset(&td, 0, sizeof(td));
    td.Width = 1; td.Height = 1; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    memset(&sd, 0, sizeof(sd));
    sd.pSysMem = white;
    sd.SysMemPitch = 4;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, &sd, &dummy))) return 0;
    memset(&sv, 0, sizeof(sv));
    sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    if (FAILED(ID3D11Device_CreateShaderResourceView(g_dev, (ID3D11Resource *)dummy,
                                                     &sv, &g_tex_dummy))) {
        ID3D11Texture2D_Release(dummy);
        return 0;
    }
    ID3D11Texture2D_Release(dummy);
    /* M17: auxiliary pipeline (enlarge, GPU DisplayTransfer). Without it
       the renderer runs as before (display via the CPU image). */
    if (!util_init()) {
        printf("[hw] helper pipeline not available, internal resolution 1\n");
        util_release();
        g_scale = 1;
    }
    return 1;
}

int hw_init(const char *driver) {
    D3D11_FEATURE_DATA_THREADING dummy;
    D3D_FEATURE_LEVEL fl;
    HRESULT hr;
    (void)dummy;
    if (InterlockedCompareExchange(&g_hw_cs_init, 2, 0) == 0) {
        InitializeCriticalSection(&g_hw_cs);
        g_hw_cs_init = 1;
    }
    if (g_ready) return 1;
    if (!hw_load_dlls()) {
        fprintf(stderr, "[hw] D3D11 cannot be loaded, software path stays active\n");
        return 0;
    }
    g_warp = (driver != NULL && strcmp(driver, "warp") == 0);
    hr = g_pfn_d3d11_create(NULL, g_warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE,
                           NULL, 0, NULL, 0, D3D11_SDK_VERSION, &g_dev, &fl, &g_ctx);
    if (FAILED(hr) && !g_warp) {
        printf("[hw] hardware driver not available (hr=%08lX), falling back to WARP\n",
               (unsigned long)hr);
        g_warp = 1;
        hr = g_pfn_d3d11_create(NULL, D3D_DRIVER_TYPE_WARP, NULL, 0, NULL, 0,
                               D3D11_SDK_VERSION, &g_dev, &fl, &g_ctx);
    }
    if (FAILED(hr)) {
        fprintf(stderr, "[hw] D3D11 device failed (hr=%08lX)\n", (unsigned long)hr);
        return 0;
    }
    if (!init_pipeline()) {
        hw_shutdown();
        return 0;
    }
    g_ready = 1;
    printf("[hw] D3D11 active (%s, feature level 0x%X)\n", hw_driver_name(), (unsigned)fl);
    return 1;
}

void hw_shutdown(void) {
    int i;
    for (i = 0; i < HW_TEX_CACHE_N; i++) {
        texslot_hr_release(&g_texcache[i]);
        if (g_texcache[i].srv) { ID3D11ShaderResourceView_Release(g_texcache[i].srv); g_texcache[i].srv = NULL; }
        if (g_texcache[i].tex) { ID3D11Texture2D_Release(g_texcache[i].tex); g_texcache[i].tex = NULL; }
        memset(&g_texcache[i], 0, sizeof(g_texcache[i]));
    }
    g_tex_cache_bytes = 0;
    g_texbind[0] = g_texbind[1] = g_texbind[2] = -1;
    pub_release_all();
    pool_release_all();
    ov_release();
    if (g_tex_dummy) { ID3D11ShaderResourceView_Release(g_tex_dummy); g_tex_dummy = NULL; }
    release_targets();
    tgt_release_all();
    depth_upload_release();
    surf_release_all();
    util_release();
    filt_release();
    if (g_bs) { ID3D11BlendState_Release(g_bs); g_bs = NULL; }
    if (g_dss) { ID3D11DepthStencilState_Release(g_dss); g_dss = NULL; }
    if (g_rs) { ID3D11RasterizerState_Release(g_rs); g_rs = NULL; }
    if (g_cb) { ID3D11Buffer_Release(g_cb); g_cb = NULL; }
    if (g_cb_hr) { ID3D11Buffer_Release(g_cb_hr); g_cb_hr = NULL; }
    g_hr_tex_any = 0;
    if (g_lcb) { ID3D11Buffer_Release(g_lcb); g_lcb = NULL; }
    if (g_vb) { ID3D11Buffer_Release(g_vb); g_vb = NULL; }
    free(g_cov); g_cov = NULL; g_cov_w = g_cov_h = 0;
    g_pend_n = 0;
    g_batch_ok = 0;
    if (g_lut_srv) { ID3D11ShaderResourceView_Release(g_lut_srv); g_lut_srv = NULL; }
    if (g_lut_buf) { ID3D11Buffer_Release(g_lut_buf); g_lut_buf = NULL; }
    g_lut_valid = 0;
    g_lcb_valid = 0;
    if (g_layout) { ID3D11InputLayout_Release(g_layout); g_layout = NULL; }
    if (g_ps) { ID3D11PixelShader_Release(g_ps); g_ps = NULL; }
    if (g_vs) { ID3D11VertexShader_Release(g_vs); g_vs = NULL; }
    if (g_ctx) { ID3D11DeviceContext_Release(g_ctx); g_ctx = NULL; }
    if (g_dev) { ID3D11Device_Release(g_dev); g_dev = NULL; }
    g_ready = 0;
    g_have_state = 0;
    g_guest_dirty = 1;
    g_rendered = 0;
    g_depth_dirty = 0;
    free(g_sh_color); g_sh_color = NULL;
    free(g_sh_depth); g_sh_depth = NULL;
    g_sh_color_cap = g_sh_depth_cap = 0;
    shadow_invalidate();
    g_sync_kept = g_sync_reloads = 0;
    g_target_loads = 0;
    hw_release_dlls();
}

/* ---- Constant buffer ---------------------------------------------------
 * Layout exactly as cbuffer PicaCB in k_hlsl (700 words / 2800 bytes). */
typedef union {
    float f[700];
    uint32_t u[700];
} CbData;

/* Check LUT rows only on a changed generation and upload only changed
 * rows (2 KB): the title often reloads LUTs per material. */
static void light_upload_luts(const HwLighting *hl)
{
    static float row[256][2];
    uint32_t l, i;
    if (hl->lut_val == NULL || hl->lut_diff == NULL) return;
    if (g_lut_valid && hl->lut_gen == g_lut_gen_seen) return;
    for (l = 0; l < 24u; l++) {
        /* Only check LUTs with new write accesses (the title reloads
           LUTs per material, usually with the same content). */
        if (g_lut_valid && hl->lut_rowgen != NULL &&
            hl->lut_rowgen[l] == g_lut_rowgen_seen[l])
            continue;
        if (hl->lut_rowgen != NULL) g_lut_rowgen_seen[l] = hl->lut_rowgen[l];
        for (i = 0; i < 256u; i++) {
            row[i][0] = hl->lut_val[l * 256u + i];
            row[i][1] = hl->lut_diff[l * 256u + i];
        }
        if (!g_lut_valid || memcmp(row, g_lut_cpu[l], sizeof(row)) != 0) {
            D3D11_BOX box;
            memcpy(g_lut_cpu[l], row, sizeof(row));
            box.left = (UINT)(l * sizeof(row));
            box.right = (UINT)((l + 1u) * sizeof(row));
            box.top = 0; box.bottom = 1; box.front = 0; box.back = 1;
            ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_lut_buf,
                                                  0, &box, row, 0, 0);
        }
    }
    g_lut_valid = 1;
    g_lut_gen_seen = hl->lut_gen;
}

static void set_light_constants(const HwDrawState *st)
{
    LightCbData cb;
    D3D11_MAPPED_SUBRESOURCE map;
    const HwLighting *hl = &st->light;
    uint32_t i;

    memset(&cb, 0, sizeof(cb));
    if (hl->enabled) {
        light_upload_luts(hl);
        cb.cfg[0] = hl->config0;
        cb.cfg[1] = hl->config1;
        cb.cfg[2] = hl->config;
        cb.cfg[3] = hl->nlights > 8u ? 8u : hl->nlights;
        cb.gal[0] = hl->gal[0]; cb.gal[1] = hl->gal[1]; cb.gal[2] = hl->gal[2];
        cb.in[0] = hl->inputs;
        cb.in[1] = hl->abs_bits;
        for (i = 0; i < 7u; i++) cb.scl[i] = hl->scale[i];
        for (i = 0; i < cb.cfg[3]; i++) {
            const HwLight *h = &hl->light[i];
            memcpy(cb.pos[i], h->position, 3 * sizeof(float));
            memcpy(cb.spot[i], h->spot_dir, 3 * sizeof(float));
            memcpy(cb.spec0[i], h->spec0, 3 * sizeof(float));
            memcpy(cb.spec1[i], h->spec1, 3 * sizeof(float));
            memcpy(cb.diff[i], h->diffuse, 3 * sizeof(float));
            memcpy(cb.amb[i], h->ambient, 3 * sizeof(float));
            cb.dist[i][0] = h->dist_scale;
            cb.dist[i][1] = h->dist_bias;
            cb.flag[i][0] = h->lcfg;
            cb.flag[i][1] = h->num & 7u;
            cb.flag[i][2] = h->enables;
        }
    }
    if (!g_lcb_valid || memcmp(&cb, &g_lcb_last, sizeof(cb)) != 0) {
        if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_lcb, 0,
                                           D3D11_MAP_WRITE_DISCARD, 0, &map)))
            return;
        memcpy(map.pData, &cb, sizeof(cb));
        ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_lcb, 0);
        g_lcb_last = cb;
        g_lcb_valid = 1;
    }
    ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 1, 1, &g_lcb);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 4, 1, &g_lut_srv);
}

/* Shader blending is needed when D3D does not natively map the PICA semantics
 * (in the following cases):
 *  - Min/Max do not evaluate the factors,
 *  - every factor except Zero/One: the PICA (Azahar sw_framebuffer.cpp
 *    EvaluateBlendEquation, p_blend_eq) computes in integers
 *    (s*sf + d*df) / 255 and truncates, whereas D3D fixed-function blending
 *    computes in floating point and rounds to nearest. Per blend layer this gives
 *    up to +1 LSB; with stacked layers (title: fog layers)
 *    measured up to +5 (M9 image comparison).
 *  Constant color + constant alpha in one draw (different D3D blend
 *  constants) falls under the second point. */
static int pica_shader_blend(const HwDrawState *st) {
    uint32_t f[4];
    int i;
    if (!st->blend_enable) return 0;
    if (st->blend_eq_rgb >= 3u || st->blend_eq_a >= 3u) return 1;
    f[0] = st->blend_src_rgb; f[1] = st->blend_dst_rgb;
    f[2] = st->blend_src_a; f[3] = st->blend_dst_a;
    for (i = 0; i < 4; i++)
        if ((f[i] & 0xFu) > 1u) return 1;       /* not Zero/One */
    return 0;
}

static int pica_logic_active(const HwDrawState *st) {
    return !st->blend_enable && (st->logic_op & 0xFu) != 3u;
}

static void set_constants(const HwDrawState *st, const ID3D11ShaderResourceView *srv[3]) {
    D3D11_MAPPED_SUBRESOURCE map;
    CbData cb;
    int i;
    (void)srv;

    memset(&cb, 0, sizeof(cb));
    cb.f[4] = st->depth_range;
    cb.f[5] = st->depth_near;
    /* Depth as in p_depth_stencil_test: z = (uint)(depth * (2^bits - 1)).
       D16/D24S8 (UNORM) round to exactly this integer on write,
       D24 is present as D32_FLOAT with scale 2^24 (depth_from_guest). */
    if (st->depth_format == 0u) {
        cb.f[6] = 65535.0f;
        cb.f[10] = 65535.0f;
    } else if (st->depth_format == 3u) {
        cb.f[6] = 16777215.0f;
        cb.f[10] = 16777215.0f;
    } else {
        cb.f[6] = 16777215.0f;
        cb.f[10] = 16777216.0f;
    }
    cb.f[7] = st->alpha_test ? 1.0f : 0.0f;
    cb.f[8] = (float)st->alpha_func;
    cb.f[9] = (float)st->alpha_ref / 255.0f;
    for (i = 0; i < 6; i++) {
        cb.u[12 + i * 4 + 0] = st->tev_src[i];
        cb.u[36 + i * 4 + 0] = st->tev_mod[i];
        cb.u[60 + i * 4 + 0] = st->tev_ops[i];
        cb.u[84 + i * 4 + 0] = st->tev_cst[i];
        cb.u[108 + i * 4 + 0] = st->tev_scl[i];
    }
    cb.u[132] = st->tev_buf_in;
    cb.u[133] = st->tev_buf_color;
    for (i = 0; i < 3; i++) {
        cb.u[136 + i * 4 + 0] = st->tex[i].width;
        cb.u[136 + i * 4 + 1] = st->tex[i].height;
        cb.u[136 + i * 4 + 2] = st->tex[i].wrap_s;
        cb.u[136 + i * 4 + 3] = st->tex[i].wrap_t;
        cb.u[148 + i * 4 + 0] = st->tex[i].border_rgba;
        cb.u[148 + i * 4 + 1] = st->tex[i].enabled ? 1u : 0u;
        cb.u[148 + i * 4 + 2] = st->tex[i].filter;
        cb.u[148 + i * 4 + 3] = st->tex[i].type;
        cb.u[160 + i * 4 + 0] = (g_texbind[i] >= 0) ? 1u : 0u;
        /* k_tex2[i].y: only the texture filter variant reads it */
        cb.u[160 + i * 4 + 1] = st->tex[i].mag_linear ? 1u : 0u;
    }
    cb.u[176] = (uint32_t)pica_shader_blend(st);
    cb.u[177] = pica_logic_active(st) ? (st->logic_op & 0xFu) : 0u;
    cb.u[178] = st->blend_const;
    cb.u[180] = st->blend_eq_rgb & 7u;
    cb.u[181] = st->blend_eq_a & 7u;
    cb.u[182] = (st->blend_src_rgb & 0xFu) | ((st->blend_dst_rgb & 0xFu) << 8);
    cb.u[183] = (st->blend_src_a & 0xFu) | ((st->blend_dst_a & 0xFu) << 8);
    cb.u[184] = (uint32_t)(st->fog_mode & 7);
    cb.u[185] = (uint32_t)(st->fog_flip ? 1 : 0);
    cb.u[186] = st->fog_color;
    for (i = 0; i < 128; i++) cb.u[188 + i * 4] = st->fog_lut[i];
    if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_cb, 0,
                                       D3D11_MAP_WRITE_DISCARD, 0, &map)))
        return;
    memcpy(map.pData, &cb, sizeof(cb));
    ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_cb, 0);
    ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 0, 1, &g_cb);
    /* Pass at internal resolution with scaled textures (bind_textures): the same
       constants, only their texture sizes scaled (texel selection, wrap and
       filter then work on the scaled texture with the same coordinates). */
    if (g_hr_tex_any) {
        if (g_cb_hr == NULL) {
            D3D11_BUFFER_DESC bd;
            memset(&bd, 0, sizeof(bd));
            bd.ByteWidth = (UINT)sizeof(CbData);
            bd.Usage = D3D11_USAGE_DYNAMIC;
            bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_cb_hr))) g_cb_hr = NULL;
        }
        if (g_cb_hr == NULL ||
            FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_cb_hr, 0,
                                           D3D11_MAP_WRITE_DISCARD, 0, &map))) {
            g_hr_tex_any = 0;
            return;
        }
        for (i = 0; i < 3; i++) {
            if (g_hr_srv[i] == NULL) continue;
            cb.u[136 + i * 4 + 0] *= (uint32_t)g_scale;
            cb.u[136 + i * 4 + 1] *= (uint32_t)g_scale;
        }
        memcpy(map.pData, &cb, sizeof(cb));
        ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_cb_hr, 0);
    }
}

/* ---- Texture upload / cache -------------------------------------------- */
/* Content hash of the texture bytes: four independent 64-bit lanes (word-wise
 * multiply + xorshift), remainder byte-wise FNV-1a. About 8x faster
 * than pure FNV-1a; the textures are rechecked per command list and after each
 * write-back. */
static uint64_t fnv1a(const unsigned char *p, uint32_t n)
{
    const uint64_t m = 0xFF51AFD7ED558CCDULL;
    uint64_t h0 = 1469598103934665603ULL, h1 = 0x9E3779B97F4A7C15ULL;
    uint64_t h2 = 0xC2B2AE3D27D4EB4FULL, h3 = 0x165667B19E3779F9ULL;
    uint32_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, p + i, 8);
        memcpy(&w1, p + i + 8u, 8);
        memcpy(&w2, p + i + 16u, 8);
        memcpy(&w3, p + i + 24u, 8);
        h0 = (h0 ^ w0) * m; h0 ^= h0 >> 29;
        h1 = (h1 ^ w1) * m; h1 ^= h1 >> 29;
        h2 = (h2 ^ w2) * m; h2 ^= h2 >> 29;
        h3 = (h3 ^ w3) * m; h3 ^= h3 >> 29;
    }
    h0 ^= (h1 * 31u) ^ (h2 * 961u) ^ (h3 * 29791u) ^ (uint64_t)n;
    for (; i < n; i++) {
        h0 ^= (uint64_t)p[i];
        h0 *= 1099511628211ULL;
    }
    return h0;
}

/* Scaled version of a cache entry (tcopy_hr_srv). */
static void texslot_hr_release(HwTexSlot *s)
{
    if (s->hr_srv) { ID3D11ShaderResourceView_Release(s->hr_srv); s->hr_srv = NULL; }
    if (s->hr_rtv) { ID3D11RenderTargetView_Release(s->hr_rtv); s->hr_rtv = NULL; }
    if (s->hr_tex) { ID3D11Texture2D_Release(s->hr_tex); s->hr_tex = NULL; }
    s->hr_w = s->hr_h = 0;
}

/* Releases the D3D resources of a cache entry. */
static void texslot_release(HwTexSlot *s)
{
    texslot_hr_release(s);
    free(s->src);
    if (s->srv) { ID3D11ShaderResourceView_Release(s->srv); s->srv = NULL; }
    if (s->tex) {
        ID3D11Texture2D_Release(s->tex);
        s->tex = NULL;
        g_tex_cache_bytes -= (unsigned long long)s->w * s->h * 4u;
    }
    memset(s, 0, sizeof(*s));
}

/* Decodes the tile rows [trow0, trow1) of a PICA texture image to
 * RGBA8; out points to pixel row trow0*8 of an image of width w.
 * Tile order as p_lookup_texel: ti = (y/8)*(w/8) + x/8, inside
 * the tile gpu_pica_decode_texel decodes (all formats incl. ETC1).
 * RGBA8 (format 0, guest bytes A,B,G,R) directly: per Morton index a
 * byte swap, bit-identical to gpu_pica_decode_texel (self-test). */
void hw_tex_decode_rows(const unsigned char *src, uint32_t fmt, uint32_t w,
                        uint32_t trow0, uint32_t trow1, unsigned char *out)
{
    uint32_t ts = gpu_pica_tex_tile_size(fmt);
    uint32_t tw = w / 8u, tx, ty, k;
    if (fmt == 0u) {
        /* Morton index -> (x, y) inside the 8x8 tile */
        static const uint8_t mx[64] = {
            0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7,
            0,1,0,1,2,3,2,3, 0,1,0,1,2,3,2,3, 4,5,4,5,6,7,6,7, 4,5,4,5,6,7,6,7 };
        static const uint8_t my[64] = {
            0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3, 0,0,1,1,0,0,1,1, 2,2,3,3,2,2,3,3,
            4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7, 4,4,5,5,4,4,5,5, 6,6,7,7,6,6,7,7 };
        for (ty = trow0; ty < trow1; ty++) {
            unsigned char *orow = out + (size_t)(ty - trow0) * 8u * w * 4u;
            for (tx = 0; tx < tw; tx++) {
                const unsigned char *tile = src + ((size_t)ty * tw + tx) * 256u;
                unsigned char *o = orow + (size_t)tx * 32u;
                for (k = 0; k < 64u; k++) {
                    uint32_t v;
                    memcpy(&v, tile + k * 4u, 4);
                    v = (v >> 24) | ((v >> 8) & 0xFF00u) |
                        ((v << 8) & 0xFF0000u) | (v << 24);
                    memcpy(o + ((size_t)my[k] * w + mx[k]) * 4u, &v, 4);
                }
            }
        }
        return;
    }
    for (ty = trow0; ty < trow1; ty++) {
        for (tx = 0; tx < tw; tx++) {
            const unsigned char *tile = src + ((size_t)ty * tw + tx) * ts;
            for (k = 0; k < 64u; k++) {
                uint32_t px_x = k & 7u, px_y = k >> 3;
                unsigned char px[4];
                gpu_pica_decode_texel(tile, fmt, px_x, px_y, px);
                memcpy(out + ((((size_t)(ty - trow0) * 8u + px_y) * w +
                               tx * 8u + px_x) * 4u), px, 4);
            }
        }
    }
}

/* Decodes the texture image to RGBA8 and uploads it. If the same
 * entry (address/format/size) was already uploaded, only the
 * tile rows from the first to the last changed one are decoded again and
 * uploaded via a box (comparison with the remembered source bytes): the title
 * samples in the 3D dialog a 512x1024 RGBA8 texture that contains the
 * 240x400 target just rendered; per guest frame only this part changes.
 * Unchanged source bytes give unchanged texels: bit-identical to the
 * full upload. */
static int texslot_upload(HwTexSlot *s, const HwDrawState *st, const HwTexture *t)
{
    D3D11_TEXTURE2D_DESC td;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv;
    unsigned char *stage;
    const unsigned char *src;
    uint32_t ts, tiles, strip, th, r0, r1;
    unsigned long long t0 = 0;

    ts = gpu_pica_tex_tile_size(t->format);
    tiles = (t->width / 8u) * (t->height / 8u);
    if (ts == 0u || tiles == 0u) return 0;
    if (t->width == 0u || t->height == 0u || (uint64_t)tiles * ts > t->bytes)
        return 0;
    src = gv(st->guest_mem + t->offset);
    th = t->height / 8u;
    strip = (t->width / 8u) * ts;             /* Bytes per tile row */

    if (!s->tex || s->w != t->width || s->h != t->height) {
        if (s->tex) {
            texslot_release(s);
        }
        memset(&td, 0, sizeof(td));
        td.Width = t->width;
        td.Height = t->height;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &s->tex)))
            return 0;
        memset(&sv, 0, sizeof(sv));
        sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        if (FAILED(ID3D11Device_CreateShaderResourceView(
                g_dev, (ID3D11Resource *)s->tex, &sv, &s->srv)))
            return 0;
        s->w = t->width;
        s->h = t->height;
        g_tex_cache_bytes += (unsigned long long)t->width * t->height * 4u;
    }

    if (tex_diag_on()) t0 = hw_now_us();
    r0 = 0u;
    r1 = th;
    if (s->src != NULL && s->src_len == tiles * ts && s->fmt == t->format &&
        s->offset == t->offset) {
        /* Partial upload: first and last changed tile row. */
        while (r0 < th && memcmp(s->src + (size_t)r0 * strip,
                                 src + (size_t)r0 * strip, strip) == 0)
            r0++;
        if (r0 == th) {                       /* Image unchanged */
            s->bytes = t->bytes;
            if (t0 != 0ull) g_tex_upload_us += hw_now_us() - t0;
            return 1;
        }
        while (r1 > r0 + 1u && memcmp(s->src + (size_t)(r1 - 1u) * strip,
                                      src + (size_t)(r1 - 1u) * strip, strip) == 0)
            r1--;
    } else {
        free(s->src);
        s->src = (unsigned char *)malloc((size_t)tiles * ts);
        s->src_len = s->src ? tiles * ts : 0u;
    }
    stage = (unsigned char *)malloc((size_t)t->width * (r1 - r0) * 8u * 4u);
    if (!stage) return 0;
    hw_tex_decode_rows(src, t->format, t->width, r0, r1, stage);
    if (r0 == 0u && r1 == th) {
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)s->tex, 0,
                                              NULL, stage, t->width * 4u, 0);
    } else {
        D3D11_BOX box;
        box.left = 0; box.right = t->width;
        box.top = r0 * 8u; box.bottom = r1 * 8u;
        box.front = 0; box.back = 1;
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)s->tex, 0,
                                              &box, stage, t->width * 4u, 0);
        g_tex_partial++;
    }
    free(stage);
    if (s->src != NULL)
        memcpy(s->src + (size_t)r0 * strip, src + (size_t)r0 * strip,
               (size_t)(r1 - r0) * strip);
    s->offset = t->offset;
    s->fmt = t->format;
    s->bytes = t->bytes;
    g_tex_uploads++;
    if (t0 != 0ull) g_tex_upload_us += hw_now_us() - t0;
    return 1;
}

/* Looks up a valid entry with exactly this key. */
static int texslot_find(const HwTexture *t)
{
    int i;
    for (i = 0; i < HW_TEX_CACHE_N; i++) {
        HwTexSlot *s = &g_texcache[i];
        if (s->valid && s->offset == t->offset && s->fmt == t->format &&
            s->w == t->width && s->h == t->height && s->bytes == t->bytes)
            return i;
    }
    return -1;
}

/* Make room (empty entry, otherwise LRU). Entries that are
 * already bound to an earlier unit in this draw remain. */
static int texslot_alloc(const HwTexture *t, int unit)
{
    unsigned long long need = (unsigned long long)t->width * t->height * 4u;
    int i, j, victim = -1;
    uint32_t oldest = 0xFFFFFFFFu;

    for (i = 0; i < HW_TEX_CACHE_N; i++)
        if (!g_texcache[i].valid && g_texcache[i].tex == NULL) { victim = i; break; }
    if (victim < 0) {
        for (i = 0; i < HW_TEX_CACHE_N; i++) {
            int bound = 0;
            for (j = 0; j < unit; j++) if (g_texbind[j] == i) bound = 1;
            if (bound) continue;
            if (g_texcache[i].last_use <= oldest) {
                oldest = g_texcache[i].last_use;
                victim = i;
            }
        }
    }
    if (victim < 0) victim = 0;
    texslot_release(&g_texcache[victim]);
    /* Byte budget: free further LRU entries until the upload fits. */
    while (need <= HW_TEX_CACHE_BYTES &&
           g_tex_cache_bytes + need > HW_TEX_CACHE_BYTES) {
        int drop = -1;
        uint32_t o = 0xFFFFFFFFu;
        for (i = 0; i < HW_TEX_CACHE_N; i++) {
            int bound = (i == victim);
            for (j = 0; j < unit; j++) if (g_texbind[j] == i) bound = 1;
            if (bound || !g_texcache[i].valid) continue;
            if (g_texcache[i].last_use <= o) { o = g_texcache[i].last_use; drop = i; }
        }
        if (drop < 0) break;
        texslot_release(&g_texcache[drop]);
    }
    return victim;
}

static void bind_textures(const HwDrawState *st)
{
    ID3D11ShaderResourceView *srv[3];
    int i, hr_ok = g_tcopy_n != 0 && hr_possible();

    g_hr_tex_any = 0;
    for (i = 0; i < 3; i++) {
        const HwTexture *t = &st->tex[i];
        HwTexSlot *s;
        int idx;

        g_texbind[i] = -1;
        g_hr_srv[i] = NULL;
        srv[i] = g_tex_dummy;
        if ((t->type != 0u && t->type != 3u) || !t->enabled || t->bytes == 0u ||
            st->guest_mem == NULL ||
            (uint64_t)t->offset + t->bytes > st->guest_size)
            continue;
        /* Key (address, format, width/height, byte count) may change
           within the same command list: search on every draw.
           The byte hash runs at most once per command list per
           texture, on a new texture generation or after a
           GX write access into the range. */
        /* If the texture (wholly or partly) lies on a target not yet read back,
           its hash and upload need that target's bytes (render-to-texture).
           Follow-up step of work package 10: if it is exactly one RGBA8 color result
           and the texture is RGBA8/RGB8, the affected tile rows instead come
           from the GPU copy of that result (tex_overlay, bit-identical to
           decoding the read-back bytes); otherwise they are read first, as before.
           */
        {
            unsigned long long oid = 0, over = 0;
            int pr = g_pub_used ? tex_pub_probe(st, t, &oid, &over) : 0;
            int up = 0;
            if (pr < 0) {
                pub_access_l(st->guest_mem + t->offset, t->bytes, 0, "texture");
                pr = 0;
            }
            idx = texslot_find(t);
            if (idx < 0) {
                idx = texslot_alloc(t, i);
                s = &g_texcache[idx];
                if (!texslot_upload(s, st, t)) {
                    texslot_release(s);
                    continue;
                }
                s->valid = 1;
                s->hash = fnv1a(gv(st->guest_mem + t->offset), t->bytes);
                s->list_seen = g_list_serial;
                s->gen_seen = st->tex_generation;
                s->stale = 0;
                s->ov_id = s->ov_ver = 0;
                s->force_full = 0;
                g_tex_upload_key++;
                up = 1;
            } else {
                s = &g_texcache[idx];
                /* Overlay of a result that is no longer pending (pub_post
                   did not deregister it, e.g. pub_release_all): everything anew. */
                if (pr == 0 && s->ov_id != 0ull && !pub_live(s->ov_id)) {
                    s->ov_id = 0;
                    s->force_full = 1;
                }
                if (s->gen_seen != st->tex_generation || s->stale ||
                    s->list_seen != g_list_serial || s->force_full ||
                    (pr > 0 && (s->ov_id != oid || s->ov_ver != over))) {
                    unsigned long long th = tex_diag_on() ? hw_now_us() : 0ull;
                    uint64_t h = fnv1a(gv(st->guest_mem + t->offset), t->bytes);
                    if (th) g_dg_hash_us += hw_now_us() - th;
                    if (s->force_full) {
                        free(s->src);
                        s->src = NULL;
                        s->src_len = 0;
                        s->force_full = 0;
                        s->hash = ~h;
                    }
                    if (s->hash != h) {
                        if (!texslot_upload(s, st, t)) {
                            texslot_release(s);
                            continue;
                        }
                        s->hash = h;
                        g_tex_upload_hash++;
                        up = 1;
                    }
                    s->list_seen = g_list_serial;
                    s->gen_seen = st->tex_generation;
                    s->stale = 0;
                }
            }
            if (pr > 0 && (up || s->ov_id != oid || s->ov_ver != over)) {
                if (tex_overlay(s, st, t, oid)) {
                    s->ov_id = oid;
                    s->ov_ver = over;
                } else {
                    /* GPU path not possible: read as before, decode again. */
                    pub_access_l(st->guest_mem + t->offset, t->bytes, 0, "texture");
                    free(s->src);
                    s->src = NULL;
                    s->src_len = 0;
                    s->ov_id = 0;
                    if (!texslot_upload(s, st, t)) {
                        texslot_release(s);
                        continue;
                    }
                    s->hash = fnv1a(gv(st->guest_mem + t->offset), t->bytes);
                }
            }
        }
        s->last_use = ++g_tex_clock;
        g_texbind[i] = idx;
        srv[i] = s->srv;
        /* Internal resolution: scaled TextureCopy result in this texture (also
           while the copy itself is still pending and served by tex_overlay). */
        if (hr_ok) {
            g_hr_srv[i] = tcopy_hr_srv(s, st, t);
            if (g_hr_srv[i] != NULL) g_hr_tex_any = 1;
        }
    }
    for (i = 0; i < 3; i++) g_nat_srv[i] = srv[i];
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 3, srv);
}

/* ---- M17: auxiliary pipeline, surfaces, display surfaces ----------------- */

/* Fullscreen triangle; u0.x = factor s. UpPS/UpDPS/UpSPS enlarge the
 * native target (nearest neighbor), DtPS computes a DisplayTransfer like
 * p_display_transfer_run (gpu.c) at internal resolution:
 *   u0 = (s, hs, vs, flip), u1 = (input format, output format,
 *   output rows internal, source rows internal), formats in DisplayTransfer
 *   numbering (0 RGBA8, 1 RGB8, 2 RGB565, 3 RGB5A1, 4 RGBA4).
 * The output is in guest orientation: texel (x, y) = pixel x of the
 * framebuffer row y (one row = one screen column). */
static const char *k_hlsl_util =
    "cbuffer UtilCB : register(b0) { uint4 u0; uint4 u1; uint4 u2; };\n"
    "Texture2D<float4> usrc : register(t0);\n"
    "Texture2D<float> udep : register(t1);\n"
    "Texture2D<uint2> usten : register(t2);\n"
    "float4 FsVS(uint id : SV_VertexID) : SV_Position {\n"
    "  float2 t = float2((id << 1) & 2, id & 2);\n"
    "  return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);\n"
    "}\n"
    "float4 UpPS(float4 p : SV_Position) : SV_Target {\n"
    "  int2 q = int2(p.xy) / (int)u0.x;\n"
    "  return usrc.Load(int3(q, 0));\n"
    "}\n"
    "float UpDPS(float4 p : SV_Position) : SV_Depth {\n"
    "  int2 q = int2(p.xy) / (int)u0.x;\n"
    "  return udep.Load(int3(q, 0));\n"
    "}\n"
    "void UpSPS(float4 p : SV_Position) {\n"
    "  int2 q = int2(p.xy) / (int)u0.x;\n"
    "  uint v = usten.Load(int3(q, 0)).g;\n"
    "  if (((v >> u0.y) & 1u) == 0u) discard;\n"
    "}\n"
    /* Encode into the format and decode like p_decode_pixel/fb_decode_pixel
       (bit replication). */
    "uint4 q_fb(uint f, uint4 c) {\n"
    "  if (f == 1u) return uint4(c.rgb, 255u);\n"
    "  if (f == 2u) {\n"
    "    uint3 v = uint3(c.r >> 3, c.g >> 2, c.b >> 3);\n"
    "    return uint4((v.r << 3) | (v.r >> 2), (v.g << 2) | (v.g >> 4), (v.b << 3) | (v.b >> 2), 255u);\n"
    "  }\n"
    "  if (f == 3u) {\n"
    "    uint3 v = c.rgb >> 3;\n"
    "    return uint4((v << 3) | (v >> 2), (c.a >> 7) * 255u);\n"
    "  }\n"
    "  if (f == 4u) { uint4 v = c >> 4; return (v << 4) | v; }\n"
    "  return c;\n"
    "}\n"
    "uint4 dt_fetch(int ix, int iy) {\n"
    "  uint4 c = (uint4)round(usrc.Load(int3(ix, (int)u1.w - 1 - iy, 0)) * 255.0);\n"
    "  return q_fb(u1.x, c);\n"
    "}\n"
    "float4 DtPS(float4 p : SV_Position) : SV_Target {\n"
    "  int X = (int)p.x, Y = (int)p.y;\n"
    "  int yy = (u0.w != 0u) ? ((int)u1.z - 1 - Y) : Y;\n"
    "  int ix = X << u0.y, iy = yy << u0.z;\n"
    "  uint4 c = dt_fetch(ix, iy);\n"
    "  if (u0.y != 0u) {\n"
    "    uint4 c1 = dt_fetch(ix + 1, iy);\n"
    "    if (u0.z != 0u) {\n"
    "      uint4 c2 = dt_fetch(ix, iy + 1);\n"
    "      uint4 c3 = dt_fetch(ix + 1, iy + 1);\n"
    "      c = (c + c1 + c2 + c3) / 4u;\n"
    "    } else {\n"
    "      c = (c + c1) / 2u;\n"
    "    }\n"
    "  }\n"
    "  c = q_fb(u1.y, c);\n"
    "  return float4(c) / 255.0;\n"
    "}\n"
    /* OvPS (tex_overlay): tile rows of an RGBA8/RGB8 texture whose bytes
       partly lie in a pending RGBA8 target. u0 = (texture width,
       format, bytes per texel, byte distance row start - target start),
       u1 = (window end, target width, target height, window start), window from
       target start (pub_trim). Target byte relative in the window: pixel rel/4
       in Morton tiles (inverse of color_to_guest), channel rel%4 in the
       guest order A, B, G, R; row yp lies in D3D at h-1-yp. Otherwise
       the guest byte from uraw. Decode as gpu_pica_decode_texel.
       Deferred TextureCopy (u2 = (pitch, row, source offset), u2.x != 0): the
       window is the copy destination; byte rel there is gap (guest byte) if
       rel % pitch >= row, else source byte offset + (rel / pitch) * row +
       rel % pitch of the pending source target (usrc, u1.y/u1.z its size). */
    "ByteAddressBuffer uraw : register(t3);\n"
    "uint ov_byte(int b) {\n"
    "  int rel = b + asint(u0.w);\n"
    "  if (rel >= (int)u1.w && rel < (int)u1.x) {\n"
    "    if (u2.x != 0u) {\n"
    "      uint col = (uint)rel % u2.x;\n"
    "      if (col >= u2.y) return (uraw.Load((uint)b & ~3u) >> (((uint)b & 3u) * 8u)) & 0xFFu;\n"
    "      rel = (int)(u2.z + ((uint)rel / u2.x) * u2.y + col);\n"
    "    }\n"
    "    uint P = (uint)rel >> 2, ch = (uint)rel & 3u, m = P & 63u, tl = P >> 6;\n"
    "    uint tpr = u1.y >> 3;\n"
    "    uint x = (tl % tpr) * 8u + ((m & 1u) | ((m >> 1) & 2u) | ((m >> 2) & 4u));\n"
    "    uint yp = (tl / tpr) * 8u + (((m >> 1) & 1u) | ((m >> 2) & 2u) | ((m >> 3) & 4u));\n"
    "    uint4 px = (uint4)round(usrc.Load(int3((int)x, (int)u1.z - 1 - (int)yp, 0)) * 255.0);\n"
    "    return ch == 0u ? px.a : (ch == 1u ? px.b : (ch == 2u ? px.g : px.r));\n"
    "  }\n"
    "  return (uraw.Load((uint)b & ~3u) >> (((uint)b & 3u) * 8u)) & 0xFFu;\n"
    "}\n"
    "float4 OvPS(float4 p : SV_Position) : SV_Target {\n"
    "  uint X = (uint)p.x, Y = (uint)p.y;\n"
    "  uint tl = (Y >> 3) * (u0.x >> 3) + (X >> 3);\n"
    "  uint mo = (X & 1u) | ((X & 2u) << 1) | ((X & 4u) << 2) |\n"
    "            ((Y & 1u) << 1) | ((Y & 2u) << 2) | ((Y & 4u) << 3);\n"
    "  int b = (int)((tl * 64u + mo) * u0.z);\n"
    "  uint4 c;\n"
    "  if (u0.y == 0u) c = uint4(ov_byte(b + 3), ov_byte(b + 2), ov_byte(b + 1), ov_byte(b));\n"
    "  else c = uint4(ov_byte(b + 2), ov_byte(b + 1), ov_byte(b), 255u);\n"
    "  return float4(c) / 255.0;\n"
    "}\n";

static ID3D11PixelShader *util_ps(const char *entry)
{
    ID3DBlob *b = NULL, *err = NULL;
    ID3D11PixelShader *ps = NULL;
    if (FAILED(g_pfn_d3d_compile(k_hlsl_util, strlen(k_hlsl_util), "hw_util", NULL, NULL,
                                 entry, "ps_5_0", 0, 0, &b, &err))) {
        if (err) {
            fprintf(stderr, "[hw] %s: %s\n", entry, (char *)ID3D10Blob_GetBufferPointer(err));
            ID3D10Blob_Release(err);
        }
        return NULL;
    }
    if (FAILED(ID3D11Device_CreatePixelShader(g_dev, ID3D10Blob_GetBufferPointer(b),
                                              ID3D10Blob_GetBufferSize(b), NULL, &ps)))
        ps = NULL;
    ID3D10Blob_Release(b);
    return ps;
}

static int util_init(void)
{
    ID3DBlob *b = NULL, *err = NULL;
    D3D11_BUFFER_DESC bd;
    D3D11_DEPTH_STENCIL_DESC ds;
    D3D11_RASTERIZER_DESC rd;
    D3D11_BLEND_DESC bl;
    int i;
    if (FAILED(g_pfn_d3d_compile(k_hlsl_util, strlen(k_hlsl_util), "hw_util", NULL, NULL,
                                 "FsVS", "vs_5_0", 0, 0, &b, &err))) {
        if (err) ID3D10Blob_Release(err);
        return 0;
    }
    if (FAILED(ID3D11Device_CreateVertexShader(g_dev, ID3D10Blob_GetBufferPointer(b),
                                               ID3D10Blob_GetBufferSize(b), NULL, &g_fs_vs))) {
        ID3D10Blob_Release(b);
        return 0;
    }
    ID3D10Blob_Release(b);
    g_up_ps = util_ps("UpPS");
    g_upd_ps = util_ps("UpDPS");
    g_ups_ps = util_ps("UpSPS");
    g_dt_ps = util_ps("DtPS");
    if (!g_up_ps || !g_upd_ps || !g_ups_ps || !g_dt_ps) return 0;
    /* Optional (without it: textures over pending targets are read). */
    g_ov_ps = util_ps("OvPS");
    memset(&bd, 0, sizeof(bd));
    bd.ByteWidth = 48;                  /* u0, u1, u2 */
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_util_cb))) return 0;
    memset(&ds, 0, sizeof(ds));
    ds.DepthEnable = TRUE;
    ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    ds.DepthFunc = D3D11_COMPARISON_ALWAYS;
    if (FAILED(ID3D11Device_CreateDepthStencilState(g_dev, &ds, &g_dss_upd))) return 0;
    for (i = 0; i < 8; i++) {
        memset(&ds, 0, sizeof(ds));
        ds.DepthEnable = FALSE;
        ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        ds.DepthFunc = D3D11_COMPARISON_ALWAYS;
        ds.StencilEnable = TRUE;
        ds.StencilReadMask = 0xFF;
        ds.StencilWriteMask = (UINT8)(1u << i);
        ds.FrontFace.StencilFunc = D3D11_COMPARISON_ALWAYS;
        ds.FrontFace.StencilFailOp = D3D11_STENCIL_OP_KEEP;
        ds.FrontFace.StencilDepthFailOp = D3D11_STENCIL_OP_KEEP;
        ds.FrontFace.StencilPassOp = D3D11_STENCIL_OP_REPLACE;
        ds.BackFace = ds.FrontFace;
        if (FAILED(ID3D11Device_CreateDepthStencilState(g_dev, &ds, &g_dss_ups[i]))) return 0;
    }
    memset(&rd, 0, sizeof(rd));
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    if (FAILED(ID3D11Device_CreateRasterizerState(g_dev, &rd, &g_rs_util))) return 0;
    memset(&bl, 0, sizeof(bl));
    bl.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(ID3D11Device_CreateBlendState(g_dev, &bl, &g_bs_util))) return 0;
    return 1;
}

static void util_release(void)
{
    int i;
    if (g_fs_vs) { ID3D11VertexShader_Release(g_fs_vs); g_fs_vs = NULL; }
    if (g_up_ps) { ID3D11PixelShader_Release(g_up_ps); g_up_ps = NULL; }
    if (g_upd_ps) { ID3D11PixelShader_Release(g_upd_ps); g_upd_ps = NULL; }
    if (g_ups_ps) { ID3D11PixelShader_Release(g_ups_ps); g_ups_ps = NULL; }
    if (g_dt_ps) { ID3D11PixelShader_Release(g_dt_ps); g_dt_ps = NULL; }
    if (g_ov_ps) { ID3D11PixelShader_Release(g_ov_ps); g_ov_ps = NULL; }
    if (g_util_cb) { ID3D11Buffer_Release(g_util_cb); g_util_cb = NULL; }
    if (g_dss_upd) { ID3D11DepthStencilState_Release(g_dss_upd); g_dss_upd = NULL; }
    for (i = 0; i < 8; i++)
        if (g_dss_ups[i]) { ID3D11DepthStencilState_Release(g_dss_ups[i]); g_dss_ups[i] = NULL; }
    if (g_rs_util) { ID3D11RasterizerState_Release(g_rs_util); g_rs_util = NULL; }
    if (g_bs_util) { ID3D11BlendState_Release(g_bs_util); g_bs_util = NULL; }
}

/* Shared state for a fullscreen pass (the next HW draw
 * rebinds its state completely anyway: hw_begin_draw_impl). */
static void util_pass_n(int w, int h, ID3D11PixelShader *ps, const uint32_t *u, int n)
{
    D3D11_VIEWPORT vp;
    D3D11_MAPPED_SUBRESOURCE map;
    if (SUCCEEDED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_util_cb, 0,
                                          D3D11_MAP_WRITE_DISCARD, 0, &map))) {
        uint32_t all[12];
        memset(all, 0, sizeof(all));
        memcpy(all, u, (size_t)(n < 12 ? n : 12) * 4u);
        memcpy(map.pData, all, sizeof(all));
        ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_util_cb, 0);
    }
    memset(&vp, 0, sizeof(vp));
    vp.Width = (float)w;
    vp.Height = (float)h;
    vp.MaxDepth = 1.0f;
    ID3D11DeviceContext_RSSetViewports(g_ctx, 1, &vp);
    ID3D11DeviceContext_RSSetState(g_ctx, g_rs_util);
    ID3D11DeviceContext_IASetInputLayout(g_ctx, NULL);
    ID3D11DeviceContext_IASetPrimitiveTopology(g_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(g_ctx, g_fs_vs, NULL, 0);
    ID3D11DeviceContext_PSSetShader(g_ctx, ps, NULL, 0);
    ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 0, 1, &g_util_cb);
    ID3D11DeviceContext_OMSetBlendState(g_ctx, g_bs_util, NULL, 0xFFFFFFFFu);
    ID3D11DeviceContext_Draw(g_ctx, 3, 0);
}

/* Constants u0, u1 (u2 = 0). */
static void util_pass(int w, int h, ID3D11PixelShader *ps, const uint32_t u[8])
{
    util_pass_n(w, h, ps, u, 8);
}

static void util_unbind(void)
{
    ID3D11ShaderResourceView *null3[3] = { NULL, NULL, NULL };
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 3, null3);
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 0, NULL, NULL);
    g_batch_ok = 0;
}

static void surf_free(HwSurf *s)
{
    if (s->csrv) { ID3D11ShaderResourceView_Release(s->csrv); s->csrv = NULL; }
    if (s->crtv) { ID3D11RenderTargetView_Release(s->crtv); s->crtv = NULL; }
    if (s->ctex) { ID3D11Texture2D_Release(s->ctex); s->ctex = NULL; }
    if (s->dsv) { ID3D11DepthStencilView_Release(s->dsv); s->dsv = NULL; }
    if (s->dtex) { ID3D11Texture2D_Release(s->dtex); s->dtex = NULL; }
    if (g_cur_surf == s) g_cur_surf = NULL;
    memset(s, 0, sizeof(*s));
}

static void disp_free(HwDisp *d)
{
    if (d->srv) { ID3D11ShaderResourceView_Release(d->srv); d->srv = NULL; }
    if (d->rtv) { ID3D11RenderTargetView_Release(d->rtv); d->rtv = NULL; }
    if (d->tex) { ID3D11Texture2D_Release(d->tex); d->tex = NULL; }
    memset(d, 0, sizeof(*d));
}

static void surf_release_all(void)
{
    int i;
    for (i = 0; i < HW_SURF_N; i++) surf_free(&g_surf[i]);
    for (i = 0; i < HW_DISP_N; i++) disp_free(&g_disp[i]);
    tcopy_release_all();
    if (g_hr_shadow_srv) { ID3D11ShaderResourceView_Release(g_hr_shadow_srv); g_hr_shadow_srv = NULL; }
    if (g_hr_shadow) { ID3D11Texture2D_Release(g_hr_shadow); g_hr_shadow = NULL; }
    g_hr_shadow_w = g_hr_shadow_h = 0;
    g_cur_surf = NULL;
}

static int tex_rt_srv(int w, int h, ID3D11Texture2D **tex, ID3D11RenderTargetView **rtv,
                      ID3D11ShaderResourceView **srv)
{
    D3D11_TEXTURE2D_DESC td;
    memset(&td, 0, sizeof(td));
    td.Width = (UINT)w;
    td.Height = (UINT)h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (rtv ? D3D11_BIND_RENDER_TARGET : 0);
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, tex))) { *tex = NULL; return 0; }
    if (rtv && FAILED(ID3D11Device_CreateRenderTargetView(g_dev, (ID3D11Resource *)*tex,
                                                          NULL, rtv))) { *rtv = NULL; return 0; }
    if (srv && FAILED(ID3D11Device_CreateShaderResourceView(g_dev, (ID3D11Resource *)*tex,
                                                            NULL, srv))) { *srv = NULL; return 0; }
    return 1;
}

/* Length of the color/depth buffer in the guest (0 = not fully addressable). */
static uint32_t surf_color_len(const HwDrawState *st, int w, int h)
{
    uint64_t n = (uint64_t)w * (uint64_t)h * fmt_bpp(st->color_format);
    return (st->color_mem != NULL && n <= st->color_size) ? (uint32_t)n : 0u;
}
static uint32_t surf_depth_len(const HwDrawState *st, int w, int h)
{
    uint64_t n = (uint64_t)w * (uint64_t)h * depth_bpp(st->depth_format);
    return (st->depth_mem != NULL && n <= st->depth_size) ? (uint32_t)n : 0u;
}

/* Upscaled depth/stencil from the native target (s > 1). */
static void surf_upscale_depth(HwSurf *sf)
{
    uint32_t u[8] = {0};
    int s = g_scale, b;
    u[0] = (uint32_t)s;
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 0, NULL, sf->dsv);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 1, 1, &g_depth_srv);
    ID3D11DeviceContext_OMSetDepthStencilState(g_ctx, g_dss_upd, 0);
    util_pass(sf->w * s, sf->h * s, g_upd_ps, u);
    if (sf->depth_fmt == 3u && g_stencil_srv) {
        ID3D11DeviceContext_ClearDepthStencilView(g_ctx, sf->dsv, D3D11_CLEAR_STENCIL, 0.0f, 0);
        ID3D11DeviceContext_PSSetShaderResources(g_ctx, 2, 1, &g_stencil_srv);
        for (b = 0; b < 8; b++) {
            u[1] = (uint32_t)b;
            ID3D11DeviceContext_OMSetDepthStencilState(g_ctx, g_dss_ups[b], 0xFF);
            util_pass(sf->w * s, sf->h * s, g_ups_ps, u);
        }
    }
    util_unbind();
}

/* Call at the end of create_targets (native target freshly from the guest). */
static void surf_attach(const HwDrawState *st)
{
    HwSurf *sf = NULL;
    int i, w = g_target_w, h = g_target_h, s = g_scale;
    uint32_t clen, dlen;
    uint64_t ch = 0, dh = 0;

    g_cur_surf = NULL;
    if (!g_fs_vs || w <= 0 || h <= 0) return;
    for (i = 0; i < HW_SURF_N; i++) {
        HwSurf *t = &g_surf[i];
        if (t->valid && t->color_mem == st->color_mem && t->depth_mem == st->depth_mem &&
            t->color_fmt == st->color_format && t->depth_fmt == st->depth_format &&
            t->w == w && t->h == h) { sf = t; break; }
    }
    if (sf == NULL) {
        HwSurf *lru = &g_surf[0];
        for (i = 0; i < HW_SURF_N; i++) {
            if (!g_surf[i].valid) { lru = &g_surf[i]; break; }
            if (g_surf[i].last_use < lru->last_use) lru = &g_surf[i];
        }
        sf = lru;
        surf_free(sf);
        sf->color_mem = st->color_mem;
        sf->depth_mem = st->depth_mem;
        sf->color_fmt = st->color_format;
        sf->depth_fmt = st->depth_format;
        sf->w = w;
        sf->h = h;
        if (!tex_rt_srv(w * s, h * s, &sf->ctex, &sf->crtv, &sf->csrv)) { surf_free(sf); return; }
        if (s > 1) {
            D3D11_TEXTURE2D_DESC td;
            memset(&td, 0, sizeof(td));
            td.Width = (UINT)(w * s); td.Height = (UINT)(h * s);
            td.MipLevels = 1; td.ArraySize = 1;
            td.Format = depth_dxgi(st->depth_format);
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &sf->dtex)) ||
                FAILED(ID3D11Device_CreateDepthStencilView(g_dev, (ID3D11Resource *)sf->dtex,
                                                           NULL, &sf->dsv))) {
                surf_free(sf);
                return;
            }
        }
        sf->valid = 1;
    }
    if (!sf->shown) {
        /* Intermediate target that has never been the source of a DisplayTransfer
           (e.g. the 3D figures in the dialog): the surface is neither
           drawn (hr_active) nor read (hw_display_transfer takes
           the CPU path the first time and sets shown). No hash, no
           enlarging or copying (work package 8: at scale 3, color, depth and 8 stencil
           passes in 1536x2400 cost on every load). */
        sf->cvalid = 0;
        sf->dvalid = 0;
        sf->last_use = ++g_surf_clock;
        g_cur_surf = sf;
        return;
    }
    clen = surf_color_len(st, w, h);
    dlen = surf_depth_len(st, w, h);
    /* Hashes only where they are needed (work package 8): if the
       target cache took the target over without loading (g_tgt_reused),
       the guest bytes are the same as at the last write-back, and exactly through
       these surf_after_flush formed chash/dhash. Depth compares only
       the internal resolution (s > 1). */
    if (g_tgt_reused && sf->cvalid && clen != 0u && clen == sf->clen) {
        ch = sf->chash;
    } else if (clen) {
        ch = fnv1a(gv(st->color_mem), clen);
    }
    if (s > 1) {
        if (g_tgt_reused && sf->dvalid && dlen != 0u && dlen == sf->dlen)
            dh = sf->dhash;
        else if (dlen)
            dh = fnv1a(gv(st->depth_mem), dlen);
    }
    if (!(sf->cvalid && clen != 0u && clen == sf->clen && ch == sf->chash)) {
        if (s > 1) {
            uint32_t u[8] = {0};
            u[0] = (uint32_t)s;
            ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &sf->crtv, NULL);
            ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &g_color_srv);
            util_pass(w * s, h * s, g_up_ps, u);
            util_unbind();
        } else {
            ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)sf->ctex,
                                             (ID3D11Resource *)g_color_tex);
        }
        sf->chash = ch;
        sf->clen = clen;
        sf->cvalid = (clen != 0u);
    }
    if (s > 1 && !(sf->dvalid && dlen != 0u && dlen == sf->dlen && dh == sf->dhash)) {
        surf_upscale_depth(sf);
        sf->dhash = dh;
        sf->dlen = dlen;
        sf->dvalid = (dlen != 0u);
    }
    sf->last_use = ++g_surf_clock;
    g_cur_surf = sf;
    if (s > 1 && (g_hr_shadow_w != w * s || g_hr_shadow_h != h * s)) {
        if (g_hr_shadow_srv) { ID3D11ShaderResourceView_Release(g_hr_shadow_srv); g_hr_shadow_srv = NULL; }
        if (g_hr_shadow) { ID3D11Texture2D_Release(g_hr_shadow); g_hr_shadow = NULL; }
        g_hr_shadow_w = g_hr_shadow_h = 0;
        if (tex_rt_srv(w * s, h * s, &g_hr_shadow, NULL, &g_hr_shadow_srv)) {
            g_hr_shadow_w = w * s;
            g_hr_shadow_h = h * s;
        }
    }
}

/* After publishing (hw_publish_l): surface and guest match
 * as soon as results cid (color) or did (depth, 0 = not
 * written) are in the guest. The hashes chash/dhash are formed by pub_post only
 * then from the guest bytes (until then the pages are protected, so
 * unchanged). */
static void surf_after_publish(unsigned long long cid, unsigned long long did)
{
    HwSurf *sf = g_cur_surf;
    if (sf == NULL || !sf->valid) return;
    if (!sf->shown) {               /* see surf_attach */
        sf->hr_skipped = 0;
        sf->cvalid = 0;
        sf->dvalid = 0;
        sf->cpend = sf->dpend = 0;
        sf->last_use = ++g_surf_clock;
        return;
    }
    if (g_scale == 1)
        ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)sf->ctex,
                                         (ID3D11Resource *)g_color_tex);
    if (g_scale > 1 && sf->hr_skipped) {
        /* internal copy not rendered along: enlarge the copy anew on the next load,
           until then no GPU transfer may be made from it. */
        sf->hr_skipped = 0;
        sf->cvalid = 0;
        sf->dvalid = 0;
        sf->cpend = sf->dpend = 0;
        sf->last_use = ++g_surf_clock;
        return;
    }
    sf->clen = surf_color_len(&g_state, g_target_w, g_target_h);
    sf->cvalid = (sf->clen != 0u);
    sf->cpend = cid;
    if (did != 0ull && g_scale > 1) {
        sf->dlen = surf_depth_len(&g_state, g_target_w, g_target_h);
        sf->dvalid = (sf->dlen != 0u);
        sf->dpend = did;
    }
    sf->last_use = ++g_surf_clock;
}

/* ---- Texture filter of the internal resolution ------------------------------ */
/* Compilation takes a few seconds (the pixel shader is large): it runs
 * from hw_set_texture_filter in its own thread while the port starts the
 * game; until it ends the internal pass shows unfiltered output. With
 * hw_texture_filter_sync(1) (--deterministic, self-test) the first
 * filtered pass waits instead: frame sequence independent of the compiler. */
static HANDLE g_filt_thread;
static int g_filt_sync;              /* hw_texture_filter_sync: wait instead of unfiltered */
static ID3DBlob *g_filt_blob[2], *g_filt_err;
static HRESULT g_filt_hr;
/* Bytecode of the filter variant (PS, GS): taken from the disk cache or
 * copied from g_filt_blob. */
static unsigned char *g_filt_code[2];
static size_t g_filt_size[2];

/* Disk cache: <exe folder>\shadercache\texfilter-<hash>-{ps,gs}.bin. The
 * key depends on the HLSL source, the macros and the shader model; a
 * changed shader creates new files. Host data only (our own
 * shader), no guest state; the bytecodes are the same as freshly
 * compiled. Saves the ~13 s of compilation on every start. */
static void filt_cache_path(char *out, size_t n, const char *kind)
{
    char exe[MAX_PATH];
    char *slash;
    uint64_t h = fnv1a((const unsigned char *)k_hlsl, (uint32_t)strlen(k_hlsl));
    h ^= 0x54455846494C5431ULL;          /* "TEXFILT1": macros/model ps_5_0/gs_5_0 */
    DWORD len = GetModuleFileNameA(NULL, exe, sizeof(exe));
    if (len == 0 || len >= sizeof(exe) || (slash = strrchr(exe, '\\')) == NULL) {
        snprintf(out, n, "shadercache\\texfilter-%016llx-%s.bin", (unsigned long long)h, kind);
        return;
    }
    *slash = '\0';
    snprintf(out, n, "%s\\shadercache\\texfilter-%016llx-%s.bin", exe,
             (unsigned long long)h, kind);
}

static int filt_cache_load(int i, const char *kind)
{
    char p[MAX_PATH + 96];
    FILE *f;
    long sz;
    filt_cache_path(p, sizeof(p), kind);
    f = fopen(p, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }
    g_filt_code[i] = (unsigned char *)malloc((size_t)sz);
    if (!g_filt_code[i] || fread(g_filt_code[i], 1, (size_t)sz, f) != (size_t)sz) {
        free(g_filt_code[i]);
        g_filt_code[i] = NULL;
        fclose(f);
        return 0;
    }
    fclose(f);
    g_filt_size[i] = (size_t)sz;
    return 1;
}

static void filt_cache_store(int i, const char *kind)
{
    char p[MAX_PATH + 96], tmp[MAX_PATH + 112], *slash;
    FILE *f;
    filt_cache_path(p, sizeof(p), kind);
    snprintf(tmp, sizeof(tmp), "%s", p);
    slash = strrchr(tmp, '\\');
    if (slash) { *slash = '\0'; CreateDirectoryA(tmp, NULL); }
    /* first into a temp file, then rename: no half-written cache */
    snprintf(tmp, sizeof(tmp), "%s.%lu.tmp", p, (unsigned long)GetCurrentProcessId());
    f = fopen(tmp, "wb");
    if (!f) return;
    if (fwrite(g_filt_code[i], 1, g_filt_size[i], f) != g_filt_size[i]) {
        fclose(f);
        DeleteFileA(tmp);
        return;
    }
    fclose(f);
    if (!MoveFileExA(tmp, p, MOVEFILE_REPLACE_EXISTING)) DeleteFileA(tmp);
}

static void filt_code_from_blob(int i)
{
    size_t n = ID3D10Blob_GetBufferSize(g_filt_blob[i]);
    g_filt_code[i] = (unsigned char *)malloc(n);
    if (!g_filt_code[i]) return;
    memcpy(g_filt_code[i], ID3D10Blob_GetBufferPointer(g_filt_blob[i]), n);
    g_filt_size[i] = n;
}

static DWORD WINAPI filt_compile_thread(LPVOID arg)
{
    static const D3D_SHADER_MACRO defs[2] = { { "HW_TEXFILTER", "1" }, { NULL, NULL } };
    (void)arg;
    if (filt_cache_load(0, "ps") && filt_cache_load(1, "gs")) {
        g_filt_hr = S_OK;
        return 0;
    }
    free(g_filt_code[0]); g_filt_code[0] = NULL;
    free(g_filt_code[1]); g_filt_code[1] = NULL;
    if (!g_pfn_d3d_compile) { g_filt_hr = E_FAIL; return 0; }
    g_filt_hr = g_pfn_d3d_compile(k_hlsl, strlen(k_hlsl), "pica_hw_filt", defs, NULL,
                                  "PSMain", "ps_5_0", 0, 0, &g_filt_blob[0], &g_filt_err);
    if (SUCCEEDED(g_filt_hr))
        g_filt_hr = g_pfn_d3d_compile(k_hlsl, strlen(k_hlsl), "pica_hw_filt", defs, NULL,
                                      "GSMain", "gs_5_0", 0, 0, &g_filt_blob[1], &g_filt_err);
    if (SUCCEEDED(g_filt_hr) && g_filt_blob[0] && g_filt_blob[1]) {
        filt_code_from_blob(0);
        filt_code_from_blob(1);
        if (g_filt_code[0] && g_filt_code[1]) {
            filt_cache_store(0, "ps");
            filt_cache_store(1, "gs");
        }
    }
    return 0;
}

static void filt_start_compile(void)
{
    if (g_filt_thread || g_filt_state != 0) return;
    g_filt_thread = CreateThread(NULL, 0, filt_compile_thread, NULL, 0, NULL);
}

static void filt_join(void)
{
    if (!g_filt_thread) return;
    WaitForSingleObject(g_filt_thread, INFINITE);
    CloseHandle(g_filt_thread);
    g_filt_thread = NULL;
}

static void filt_release(void)
{
    int i;
    filt_join();
    for (i = 0; i < 2; i++) {
        if (g_filt_blob[i]) { ID3D10Blob_Release(g_filt_blob[i]); g_filt_blob[i] = NULL; }
        free(g_filt_code[i]);
        g_filt_code[i] = NULL;
        g_filt_size[i] = 0;
    }
    if (g_filt_err) { ID3D10Blob_Release(g_filt_err); g_filt_err = NULL; }
    if (g_ps_filt) { ID3D11PixelShader_Release(g_ps_filt); g_ps_filt = NULL; }
    if (g_gs_filt) { ID3D11GeometryShader_Release(g_gs_filt); g_gs_filt = NULL; }
    if (g_filt_cb) { ID3D11Buffer_Release(g_filt_cb); g_filt_cb = NULL; }
    g_filt_state = 0;
    g_filt_cb_mode = -1;
}

/* Creates the filter variant on first need. Return 1 if the
 * internal pass is to be filtered. */
static int filt_active(void)
{
    D3D11_BUFFER_DESC bd;
    unsigned long long tw;
    if (g_texfilter == HW_TEXFILTER_NONE || g_filt_state < 0) return 0;
    if (g_filt_state == 0) {
        g_filt_state = -1;
        tw = hw_now_us();
        if (!g_filt_thread && !g_filt_code[0]) filt_compile_thread(NULL);
        /* Compilation still running: until then display unfiltered instead of
           halting the game (measured ~13 s after the start). */
        if (g_filt_thread && !g_filt_sync &&
            WaitForSingleObject(g_filt_thread, 0) == WAIT_TIMEOUT) {
            g_filt_state = 0;
            return 0;
        }
        filt_join();
        if (FAILED(g_filt_hr) || !g_filt_code[0] || !g_filt_code[1]) {
            fprintf(stderr, "[hw] texture filter shader: %s\n",
                    g_filt_err ? (char *)ID3D10Blob_GetBufferPointer(g_filt_err) : "?");
            goto fail;
        }
        if (FAILED(ID3D11Device_CreatePixelShader(
                g_dev, g_filt_code[0], g_filt_size[0], NULL, &g_ps_filt)) ||
            FAILED(ID3D11Device_CreateGeometryShader(
                g_dev, g_filt_code[1], g_filt_size[1], NULL, &g_gs_filt)))
            goto fail;
        memset(&bd, 0, sizeof(bd));
        bd.ByteWidth = 16;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_filt_cb))) goto fail;
        g_filt_state = 1;
        printf("[hw] texture filter %s ready for the internal resolution (waited %llu ms)\n",
               hw_texture_filter_name(g_texfilter), (hw_now_us() - tw) / 1000ull);
    }
    if (g_filt_cb_mode != g_texfilter * 16 + g_scale) {
        uint32_t u[4] = { (uint32_t)g_texfilter, (uint32_t)g_scale, 0u, 0u };
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_filt_cb, 0, NULL,
                                              u, 0, 0);
        g_filt_cb_mode = g_texfilter * 16 + g_scale;
    }
    return 1;
fail:
    filt_release();
    g_filt_state = -1;
    printf("[hw] texture filter not available, display unfiltered\n");
    return 0;
}

/* Bindings for the native (0) or internal (1) pass in pend_flush. */
static void hr_bind(int hires)
{
    if (!hires) {
        ID3D11RenderTargetView *rtv[1] = { g_color_rtv };
        ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, rtv, g_dsv);
        ID3D11DeviceContext_RSSetViewports(g_ctx, 1, &g_vp_nat);
        ID3D11DeviceContext_RSSetScissorRects(g_ctx, 1, &g_rc_nat);
        ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1,
            g_shadow_on ? &g_color_shadow_srv : &g_tex_dummy);
        if (g_hr_tex_any) {
            ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 3, g_nat_srv);
            ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 0, 1, &g_cb);
        }
    } else {
        int s = g_scale;
        D3D11_VIEWPORT vp = g_vp_nat;
        D3D11_RECT rc = g_rc_nat;
        ID3D11RenderTargetView *rtv[1] = { g_cur_surf->crtv };
        vp.TopLeftX *= (float)s; vp.TopLeftY *= (float)s;
        vp.Width *= (float)s; vp.Height *= (float)s;
        rc.left *= s; rc.top *= s; rc.right *= s; rc.bottom *= s;
        ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, rtv, g_cur_surf->dsv);
        ID3D11DeviceContext_RSSetViewports(g_ctx, 1, &vp);
        ID3D11DeviceContext_RSSetScissorRects(g_ctx, 1, &rc);
        ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1,
            g_shadow_on ? &g_hr_shadow_srv : &g_tex_dummy);
        if (g_hr_tex_any) {
            ID3D11ShaderResourceView *srv[3];
            int i;
            for (i = 0; i < 3; i++) srv[i] = g_hr_srv[i] ? g_hr_srv[i] : g_nat_srv[i];
            ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 3, srv);
            ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 0, 1, &g_cb_hr);
        }
    }
}

/* Texture filter: switches the shader of the internal pass to the (1) or back to the
 * unchanged native pixel shader without geometry shader (0). */
static void filt_bind(int on)
{
    if (on) {
        ID3D11DeviceContext_GSSetShader(g_ctx, g_gs_filt, NULL, 0);
        ID3D11DeviceContext_GSSetConstantBuffers(g_ctx, 0, 1, g_hr_tex_any ? &g_cb_hr : &g_cb);
        ID3D11DeviceContext_PSSetShader(g_ctx, g_ps_filt, NULL, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 2, 1, &g_filt_cb);
    } else {
        ID3D11DeviceContext_GSSetShader(g_ctx, NULL, NULL, 0);
        ID3D11DeviceContext_PSSetShader(g_ctx, g_ps, NULL, 0);
    }
}

static int hr_active(void)
{
    if (g_scale > 1 && g_cur_surf != NULL && !g_cur_surf->shown) {
        g_cur_surf->hr_skipped = 1;
        return 0;
    }
    return g_scale > 1 && g_cur_surf != NULL && g_cur_surf->crtv != NULL &&
           g_cur_surf->dsv != NULL && g_hr_shadow != NULL;
}

/* PICA color target format (0x117) -> DisplayTransfer/framebuffer format. */
static uint32_t cb_to_fb_fmt(uint32_t f)
{
    static const uint32_t m[5] = { 0u, 1u, 3u, 2u, 4u };
    return f < 5u ? m[f] : 0xFFu;
}

static uint32_t fb_fmt_bpp(uint32_t f)
{
    switch (f & 7u) {
    case 0: return 4u;
    case 1: return 3u;
    case 2: case 3: case 4: return 2u;
    default: return 0u;
    }
}

static void disp_invalidate_range(const unsigned char *dst, uint32_t extent)
{
    int i;
    for (i = 0; i < HW_DISP_N; i++) {
        HwDisp *d = &g_disp[i];
        if (!d->valid) continue;
        if (dst < d->dst + d->len && d->dst < dst + extent) d->valid = 0;
    }
}

void hw_display_transfer(const unsigned char *src, const unsigned char *dst,
                         uint32_t in_size, uint32_t out_size, uint32_t flags,
                         uint32_t extent)
{
    const uint32_t in_w = in_size & 0xFFFFu, in_h = (in_size >> 16) & 0xFFFFu;
    const uint32_t out_w = out_size & 0xFFFFu, out_h = (out_size >> 16) & 0xFFFFu;
    const uint32_t in_fmt = (flags >> 8) & 7u, out_fmt = (flags >> 12) & 7u;
    const uint32_t scaling = (flags >> 24) & 3u;
    uint32_t hs, vs, ow, oh, len, u[8];
    HwSurf *sf = NULL;
    HwDisp *d = NULL;
    int i, s = g_scale;

    hw_lock_enter();
    if (!g_ready || !g_dt_ps) goto out;
    disp_invalidate_range(dst, extent ? extent : 1u);
    /* Only the tiled -> linear standard case (screen output). */
    if ((flags & 2u) || (flags & 0x20u) || ((flags & 1u) && (flags & 4u)) ||
        scaling > 2u || fb_fmt_bpp(out_fmt) == 0u || in_w == 0u || in_h == 0u)
        goto cpu;
    hs = scaling != 0u ? 1u : 0u;
    vs = scaling == 2u ? 1u : 0u;
    ow = out_w >> hs;
    oh = out_h >> vs;
    if (ow == 0u || oh == 0u || out_w > in_w || out_h > in_h) goto cpu;
    for (i = 0; i < HW_SURF_N; i++) {
        HwSurf *t = &g_surf[i];
        if (!t->valid || t->color_mem != src) continue;
        if (t->w != (int)in_w || t->h != (int)in_h || cb_to_fb_fmt(t->color_fmt) != in_fmt)
            continue;
        if (sf == NULL || t->last_use > sf->last_use) sf = t;
    }
    if (sf == NULL) goto cpu;
    if (!sf->shown) {
        /* First time a screen source: from now on maintain the surface (at
           scale > 1 render it along internally) */
        sf->shown = 1;
        goto cpu;
    }
    if (!sf->cvalid) goto cpu;
    /* If the surface result is still outstanding (cpend alive), the
       guest bytes are protected and unchanged, surface and result are equal:
       no hash (it would request the bytes). */
    if (!(sf->cpend != 0ull && pub_live(sf->cpend))) {
        pub_access_l(src, sf->clen, 0, "transfer");
        if (fnv1a(gv(src), sf->clen) != sf->chash) goto cpu;
    }
    len = ow * oh * fb_fmt_bpp(out_fmt);
    for (i = 0; i < HW_DISP_N; i++)
        if (g_disp[i].tex && g_disp[i].dst == dst) { d = &g_disp[i]; break; }
    if (d == NULL) {
        d = &g_disp[0];
        for (i = 0; i < HW_DISP_N; i++) {
            if (!g_disp[i].tex) { d = &g_disp[i]; break; }
            if (g_disp[i].last_use < d->last_use) d = &g_disp[i];
        }
    }
    if (!d->tex || d->tw != (int)ow * s || d->th != (int)oh * s) {
        disp_free(d);
        if (!tex_rt_srv((int)ow * s, (int)oh * s, &d->tex, &d->rtv, &d->srv)) {
            disp_free(d);
            goto cpu;
        }
        d->tw = (int)ow * s;
        d->th = (int)oh * s;
    }
    pend_flush();
    u[0] = (uint32_t)s; u[1] = hs; u[2] = vs; u[3] = flags & 1u;
    u[4] = in_fmt; u[5] = out_fmt; u[6] = oh * (uint32_t)s; u[7] = in_h * (uint32_t)s;
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &d->rtv, NULL);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &sf->csrv);
    util_pass(d->tw, d->th, g_dt_ps, u);
    util_unbind();
    d->dst = dst;
    d->len = len;
    d->fmt = out_fmt;
    d->ow = ow;
    d->oh = oh;
    d->pub = 0;
    /* Deferred transfer (hw_display_transfer_defer) into this target: the
       surface applies as long as it is pending; pub_post forms the hash. */
    d->pub = pub_transfer_at(dst);
    if (d->pub == 0ull) {
        pub_access_l(dst, len, 2, "transfer_dest");
        d->hash = fnv1a(gv(dst), len);
    }
    d->valid = 1;
    d->last_use = ++g_surf_clock;
    g_disp_gpu++;
    goto out;
cpu:
    g_disp_cpu++;
out:
    hw_lock_leave();
}

/* Display surface for the framebuffer ptr (column stride stride, GSP format),
 * only if the guest bytes still match the state after the GPU transfer.
 * Caller holds hw_lock(). */
void *hw_display_lookup(const unsigned char *ptr, uint32_t stride, uint32_t fmt,
                        int columns, int rows, int *tex_w, int *tex_h)
{
    int i;
    uint32_t bpp = fb_fmt_bpp(fmt);
    if (!g_ready || bpp == 0u || ptr == NULL) return NULL;
    if (stride != 0u && stride != (uint32_t)rows * bpp) return NULL;
    for (i = 0; i < HW_DISP_N; i++) {
        HwDisp *d = &g_disp[i];
        if (!d->valid || d->dst != ptr || d->fmt != (fmt & 7u)) continue;
        if (d->ow != (uint32_t)rows || d->oh < (uint32_t)columns) continue;
        /* Deferred transfer still pending: guest bytes unchanged
           (protected); the surface belongs to it. */
        if (!(d->pub != 0ull && pub_live(d->pub))) {
            pub_access_l(ptr, d->len, 0, "display");
            if (fnv1a(gv(ptr), d->len) != d->hash) return NULL;
        }
        if (tex_w) *tex_w = d->tw;
        if (tex_h) *tex_h = d->th;
        return d->srv;
    }
    return NULL;
}

int hw_display_pending(const unsigned char *ptr, uint32_t stride, uint32_t fmt,
                       int columns, int rows)
{
    int i, r = 0;
    uint32_t bpp = fb_fmt_bpp(fmt);
    if (!g_hw_cs_init || bpp == 0u || ptr == NULL) return 0;
    if (stride != 0u && stride != (uint32_t)rows * bpp) return 0;
    hw_lock_enter();
    for (i = 0; g_ready && i < HW_DISP_N; i++) {
        HwDisp *d = &g_disp[i];
        if (!d->valid || d->dst != ptr || d->fmt != (fmt & 7u)) continue;
        if (d->ow != (uint32_t)rows || d->oh < (uint32_t)columns) continue;
        r = d->pub != 0ull && pub_live(d->pub);
        break;
    }
    hw_lock_leave();
    return r;
}

void hw_display_stats(unsigned long long *gpu, unsigned long long *cpu)
{
    if (gpu) *gpu = g_disp_gpu;
    if (cpu) *cpu = g_disp_cpu;
}

/* ---- TextureCopy out of a render target (see HwTCopy) ------------------ */
static void tcopy_drop(HwTCopy *r)
{
    if (!r->valid) return;
    r->valid = 0;
    g_tcopy_n--;
    g_tcopy_serial++;
}

static void tcopy_free(HwTCopy *r)
{
    tcopy_drop(r);
    if (r->srv) { ID3D11ShaderResourceView_Release(r->srv); r->srv = NULL; }
    if (r->rtv) { ID3D11RenderTargetView_Release(r->rtv); r->rtv = NULL; }
    if (r->tex) { ID3D11Texture2D_Release(r->tex); r->tex = NULL; }
    memset(r, 0, sizeof(*r));
}

static void tcopy_release_all(void)
{
    int i;
    for (i = 0; i < HW_TCOPY_N; i++) tcopy_free(&g_tcopy[i]);
    g_tcopy_n = 0;
    g_tcopy_serial++;
}

void hw_texture_copy(const unsigned char *src, const unsigned char *dst, uint32_t size,
                     uint32_t in_w_raw, uint32_t in_gap_raw,
                     uint32_t out_w_raw, uint32_t out_gap_raw)
{
    const uint32_t rem = size & ~0xFu, in_gap = in_gap_raw * 16u, out_gap = out_gap_raw * 16u;
    const uint32_t out_width = (out_gap == 0u) ? rem : out_w_raw * 16u;
    uint64_t ext;
    uint32_t sr, so, n, u[8];
    HwSurf *sf = NULL;
    HwTCopy *r = NULL;
    int i, s = g_scale;

    (void)in_w_raw;
    if (!g_hw_cs_init) return;
    hw_lock_enter();
    if (!g_ready || rem == 0u || out_width == 0u) goto out;
    /* Bytes p_texture_copy_run writes: from dst to the last written byte (output
       gaps in between, no trailing gap: a 240-pixel buffer copied into the
       bottom rows of a 256-pixel texture ends exactly at the texture end). */
    ext = (rem % out_width != 0u)
        ? (uint64_t)(rem / out_width) * (out_width + out_gap) + rem % out_width
        : (uint64_t)(rem / out_width - 1u) * (out_width + out_gap) + out_width;
    if (ext > 0xFFFFFFFFull) goto out;
    /* Older copies into these bytes are overwritten. */
    for (i = 0; g_tcopy_n != 0 && i < HW_TCOPY_N; i++) {
        HwTCopy *o = &g_tcopy[i];
        if (o->valid && dst < o->dst + o->extent && o->dst < dst + ext) tcopy_drop(o);
    }
    /* Contiguous input only (a gap would mean a source wider than the
       copied rows). */
    if (s <= 1 || !g_dt_ps || !g_up_ps || in_gap != 0u) goto out;
    /* Source: the most recently used RGBA8 surface whose color buffer contains src. */
    for (i = 0; i < HW_SURF_N; i++) {
        HwSurf *t = &g_surf[i];
        if (!t->valid || t->color_fmt != 0u || t->color_mem == NULL || t->w <= 0 || t->h <= 0)
            continue;
        if (src < t->color_mem || src >= t->color_mem + (size_t)t->w * (size_t)t->h * 4u)
            continue;
        if (sf == NULL || t->last_use > sf->last_use) sf = t;
    }
    if (sf == NULL || (sf->w & 7) != 0 || (sf->h & 7) != 0) goto out;
    if (!sf->shown) {
        /* As with a DisplayTransfer: from now on render this target at internal
           resolution as well; this copy stays native. */
        sf->shown = 1;
        goto out;
    }
    if (!sf->cvalid || sf->clen != (uint32_t)sf->w * (uint32_t)sf->h * 4u) goto out;
    /* Whole source tile rows; each output row is one source tile row. */
    sr = (uint32_t)sf->w * 8u * 4u;
    so = (uint32_t)(src - sf->color_mem);
    if (so % sr != 0u || rem % sr != 0u || so + rem > sf->clen) goto out;
    if (out_gap != 0u && out_width != sr) goto out;
    if (dst < sf->color_mem + sf->clen && sf->color_mem < dst + ext) goto out;
    n = rem / sr;
    /* The surface must still show exactly the guest bytes of the source. */
    if (!(sf->cpend != 0ull && pub_live(sf->cpend))) {
        pub_access_l(sf->color_mem, sf->clen, 0, "transfer");
        if (fnv1a(gv(sf->color_mem), sf->clen) != sf->chash) goto out;
    }
    /* Record: a free one (keeping its texture if the size fits), else the oldest. */
    for (i = 0; i < HW_TCOPY_N; i++) {
        HwTCopy *o = &g_tcopy[i];
        if (o->valid) continue;
        if (r == NULL || (o->tex && o->s == s && o->w == sf->w && o->rows == (int)n * 8)) r = o;
    }
    if (r == NULL) {
        r = &g_tcopy[0];
        for (i = 1; i < HW_TCOPY_N; i++)
            if (g_tcopy[i].seq < r->seq) r = &g_tcopy[i];
        tcopy_drop(r);
    }
    if (!r->tex || r->s != s || r->w != sf->w || r->rows != (int)n * 8) {
        tcopy_free(r);
        if (!tex_rt_srv(sf->w * s, (int)n * 8 * s, &r->tex, &r->rtv, &r->srv)) {
            tcopy_free(r);
            goto out;
        }
        r->s = s;
        r->w = sf->w;
        r->rows = (int)n * 8;
    }
    pend_flush();
    /* DtPS without scaling/flip, RGBA8 -> RGBA8: output row Y is guest memory row
       so/sr*8 + Y/s of the source (texture orientation: D3D row = memory row,
       the target lies upside down in D3D). */
    memset(u, 0, sizeof(u));
    u[0] = (uint32_t)s;
    u[6] = n * 8u * (uint32_t)s;
    u[7] = ((uint32_t)sf->h - so / sr * 8u) * (uint32_t)s;
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &r->rtv, NULL);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &sf->csrv);
    util_pass(r->w * s, r->rows * s, g_dt_ps, u);
    util_unbind();
    r->dst = dst;
    r->extent = (uint32_t)ext;
    r->pitch = sr + out_gap;
    /* Deferred copy (hw_texture_copy_defer): the destination bytes only come
       into existence on access; pub_post forms the hash then. */
    r->pub = pub_tcopy_at(dst);
    r->hash = r->pub != 0ull ? 0u : fnv1a(gv(dst), (uint32_t)ext);
    r->seq = ++g_tcopy_seq;
    r->valid = 1;
    g_tcopy_n++;
    g_tcopy_serial++;
    g_tcopy_made++;
out:
    hw_lock_leave();
}

/* Pass at internal resolution possible for the current target (as hr_active,
 * without its side effect). */
static int hr_possible(void)
{
    return g_scale > 1 && g_cur_surf != NULL && g_cur_surf->shown &&
           g_cur_surf->crtv != NULL && g_cur_surf->dsv != NULL && g_hr_shadow != NULL;
}

/* Scaled view of texture t (cache slot s, native contents current incl.
 * tex_overlay rows) for the pass at internal resolution, or NULL (native):
 * only if a recorded TextureCopy wrote into it and its bytes are unchanged
 * (copy still pending, or hash of the guest bytes; no other pending result
 * over them). */
static ID3D11ShaderResourceView *tcopy_hr_srv(HwTexSlot *s, const HwDrawState *st,
                                              const HwTexture *t)
{
    const unsigned char *tb = st->guest_mem + t->offset, *te;
    uint32_t tr, u[8];
    int i, k, n = 0, sc = g_scale, idx[HW_TCOPY_N];
    unsigned mask = 0u;

    if (t->format != 0u || t->width == 0u || t->height == 0u || (t->width & 7u) != 0u ||
        (t->height & 7u) != 0u || t->width > 4096u || t->height > 4096u ||
        s->tex == NULL || s->srv == NULL ||
        (uint64_t)t->width * t->height * 4u > t->bytes)
        return NULL;
    te = tb + (size_t)t->width * t->height * 4u;
    tr = t->width * 8u * 4u;
    for (i = 0; i < HW_TCOPY_N; i++) {
        HwTCopy *r = &g_tcopy[i];
        size_t d;
        if (!r->valid || r->s != sc || r->dst < tb || r->dst + r->extent > te) continue;
        d = (size_t)(r->dst - tb);
        if (d % 256u != 0u || (r->pitch != tr && r->rows > 8)) continue;
        if ((d % tr) / 256u * 8u + (uint32_t)r->w > t->width ||
            d / tr * 8u + (uint32_t)r->rows > t->height)
            continue;
        if (pub_other_in(r->dst, r->dst + r->extent, r->pub)) continue;
        idx[n++] = i;
        mask |= 1u << i;
    }
    if (n == 0) return NULL;
    if (s->hr_srv != NULL && s->hr_hash == s->hash && s->hr_serial == g_tcopy_serial &&
        s->hr_ov_id == s->ov_id && s->hr_ov_ver == s->ov_ver && s->hr_mask == mask &&
        s->hr_w == (int)t->width * sc && s->hr_h == (int)t->height * sc) {
        g_tcopy_used++;
        return s->hr_srv;
    }
    /* Only copies still pending (bytes protected) or whose bytes are still in
       the guest unchanged. */
    for (k = 0; k < n;) {
        HwTCopy *r = &g_tcopy[idx[k]];
        if (!(r->pub != 0ull && pub_live(r->pub)) &&
            fnv1a(gv(r->dst), r->extent) != r->hash) {
            mask &= ~(1u << idx[k]);
            tcopy_drop(r);
            idx[k] = idx[--n];
        } else {
            k++;
        }
    }
    if (n == 0) return NULL;
    for (i = 1; i < n; i++)                     /* older copies first */
        for (k = i; k > 0 && g_tcopy[idx[k]].seq < g_tcopy[idx[k - 1]].seq; k--) {
            int x = idx[k]; idx[k] = idx[k - 1]; idx[k - 1] = x;
        }
    if (s->hr_tex == NULL || s->hr_w != (int)t->width * sc || s->hr_h != (int)t->height * sc) {
        texslot_hr_release(s);
        if (!tex_rt_srv((int)t->width * sc, (int)t->height * sc, &s->hr_tex, &s->hr_rtv,
                        &s->hr_srv)) {
            texslot_hr_release(s);
            return NULL;
        }
        s->hr_w = (int)t->width * sc;
        s->hr_h = (int)t->height * sc;
    }
    /* Native texels enlarged (nearest), then the scaled copies on top. */
    memset(u, 0, sizeof(u));
    u[0] = (uint32_t)sc;
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &s->hr_rtv, NULL);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &s->srv);
    util_pass(s->hr_w, s->hr_h, g_up_ps, u);
    util_unbind();
    for (k = 0; k < n; k++) {
        HwTCopy *r = &g_tcopy[idx[k]];
        size_t d = (size_t)(r->dst - tb);
        D3D11_BOX box;
        box.left = 0; box.right = (UINT)(r->w * sc);
        box.top = 0; box.bottom = (UINT)(r->rows * sc);
        box.front = 0; box.back = 1;
        ID3D11DeviceContext_CopySubresourceRegion(
            g_ctx, (ID3D11Resource *)s->hr_tex, 0,
            (UINT)((d % tr) / 256u * 8u * (uint32_t)sc), (UINT)(d / tr * 8u * (uint32_t)sc), 0,
            (ID3D11Resource *)r->tex, 0, &box);
    }
    s->hr_hash = s->hash;
    s->hr_serial = g_tcopy_serial;
    s->hr_ov_id = s->ov_id;
    s->hr_ov_ver = s->ov_ver;
    s->hr_mask = mask;
    g_tcopy_used++;
    return s->hr_srv;
}

void hw_lock(void) { hw_lock_enter(); }
void hw_unlock(void) { hw_lock_leave(); }
void *hw_d3d_device(void) { return g_dev; }
void *hw_d3d_context(void) { return g_ctx; }
int hw_scale(void) { return g_scale; }

void hw_diag_waits(unsigned long long *lock_us, unsigned long long *readback_us)
{
    *lock_us = (unsigned long long)g_lock_wait_us;
    *readback_us = g_dg_wait_us;
}

void hw_set_scale(int s)
{
    if (s < 1) s = 1;
    if (s > 4) s = 4;
    hw_lock_enter();
    if (s != g_scale) {
        if (g_ready) {
            hw_sync_guest();
            surf_release_all();
            /* Binding flags of the targets depend on the scale */
            release_targets();
            shadow_invalidate();
            tgt_release_all();
        }
        g_scale = s;
    }
    hw_lock_leave();
}

void hw_set_texture_filter(int mode)
{
    if (mode < HW_TEXFILTER_NONE || mode > HW_TEXFILTER_XBRZ) mode = HW_TEXFILTER_NONE;
    hw_lock_enter();
    if (mode != g_texfilter) {
        /* still draw the running batch with the old filter */
        if (g_ready) pend_flush();
        g_texfilter = mode;
    }
    /* only needed at internal resolution: then start compiling right away
       in the background. */
    if (mode != HW_TEXFILTER_NONE && g_scale > 1 && g_ready) filt_start_compile();
    hw_lock_leave();
}

int hw_texture_filter(void) { return g_texfilter; }

void hw_texture_filter_sync(int on) { g_filt_sync = on != 0; }

int hw_texture_filter_parse(const char *name)
{
    if (name == NULL) return -1;
    if (_stricmp(name, "none") == 0) return HW_TEXFILTER_NONE;
    if (_stricmp(name, "linear") == 0) return HW_TEXFILTER_LINEAR;
    if (_stricmp(name, "xbrz") == 0) return HW_TEXFILTER_XBRZ;
    return -1;
}

const char *hw_texture_filter_name(int mode)
{
    switch (mode) {
    case HW_TEXFILTER_LINEAR: return "linear";
    case HW_TEXFILTER_XBRZ: return "xbrz";
    default: return "none";
    }
}

int hw_surface_read(const unsigned char *color_mem, unsigned char *out, int cap,
                    int *w, int *h)
{
    D3D11_TEXTURE2D_DESC td;
    D3D11_MAPPED_SUBRESOURCE map;
    ID3D11Texture2D *st = NULL;
    HwSurf *sf = NULL;
    int i, y, ok = 0;
    hw_lock_enter();
    if (!g_ready) goto out;
    pend_flush();
    for (i = 0; i < HW_SURF_N; i++)
        if (g_surf[i].valid && g_surf[i].color_mem == color_mem && g_surf[i].ctex &&
            (sf == NULL || g_surf[i].last_use > sf->last_use))
            sf = &g_surf[i];
    if (sf == NULL) goto out;
    ID3D11Texture2D_GetDesc(sf->ctex, &td);
    if ((long long)td.Width * td.Height * 4 > cap) goto out;
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    td.MiscFlags = 0;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &st))) goto out;
    ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)st, (ID3D11Resource *)sf->ctex);
    if (SUCCEEDED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)st, 0, D3D11_MAP_READ,
                                          0, &map))) {
        for (y = 0; y < (int)td.Height; y++)
            memcpy(out + (size_t)y * td.Width * 4u,
                   (const unsigned char *)map.pData + (size_t)y * map.RowPitch,
                   (size_t)td.Width * 4u);
        ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)st, 0);
        if (w) *w = (int)td.Width;
        if (h) *h = (int)td.Height;
        ok = 1;
    }
    ID3D11Texture2D_Release(st);
out:
    hw_lock_leave();
    return ok;
}

/* Draw the collected triangles with one draw (ring buffer: append with
 * NO_OVERWRITE, on a full buffer DISCARD and from the start). */
static void pend_flush(void)
{
    D3D11_MAPPED_SUBRESOURCE map;
    D3D11_MAP mode = D3D11_MAP_WRITE_NO_OVERWRITE;
    UINT stride = sizeof(HwVertex), offset = 0;
    UINT n = (UINT)g_pend_n;
    D3D11_BOX box;
    int hires, have_box = 0;

    if (n == 0u) return;
    g_pend_n = 0;
    if (!g_ready || g_vb == NULL) return;
    if (g_vb_pos + n > (UINT)HW_VB_CAP) {
        mode = D3D11_MAP_WRITE_DISCARD;
        g_vb_pos = 0;
    }
    if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)g_vb, 0, mode, 0, &map)))
        return;
    memcpy((HwVertex *)map.pData + g_vb_pos, g_pend, sizeof(HwVertex) * (size_t)n);
    ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_vb, 0);
    ID3D11DeviceContext_IASetVertexBuffers(g_ctx, 0, 1, &g_vb, &stride, &offset);
    ID3D11DeviceContext_IASetPrimitiveTopology(g_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    hires = hr_active();
    if (hires) hr_bind(0);
    /* Snapshot of only the rectangle that the batch covers (the shader
       reads tshadow exclusively at its own pixel position). */
    if (g_cov_track && g_color_shadow && g_color_tex && g_cov_x1 >= g_cov_x0 &&
        g_cov_y1 >= g_cov_y0) {
        box.left = (UINT)g_cov_x0; box.right = (UINT)g_cov_x1 + 1u;
        box.top = (UINT)g_cov_y0; box.bottom = (UINT)g_cov_y1 + 1u;
        box.front = 0; box.back = 1;
        have_box = 1;
        ID3D11DeviceContext_CopySubresourceRegion(g_ctx, (ID3D11Resource *)g_color_shadow,
                                                  0, box.left, box.top, 0,
                                                  (ID3D11Resource *)g_color_tex, 0, &box);
    }
    g_cov_x0 = g_cov_y0 = 0x7FFFFFFF;
    g_cov_x1 = g_cov_y1 = -1;
    ID3D11DeviceContext_Draw(g_ctx, n, g_vb_pos);
    /* M17: the same batch at internal resolution (display only). The
       overlap check runs natively; the snapshot of the
       scaled rectangle follows the same batch boundaries. */
    if (hires) {
        UINT s = (UINT)g_scale;
        int filt = filt_active();
        hr_bind(1);
        if (have_box) {
            box.left *= s; box.right *= s; box.top *= s; box.bottom *= s;
            ID3D11DeviceContext_CopySubresourceRegion(g_ctx, (ID3D11Resource *)g_hr_shadow,
                                                      0, box.left, box.top, 0,
                                                      (ID3D11Resource *)g_cur_surf->ctex, 0, &box);
        }
        if (filt) filt_bind(1);
        ID3D11DeviceContext_Draw(g_ctx, n, g_vb_pos);
        if (filt) filt_bind(0);
    }
    g_vb_pos += n;
    g_batches++;
    /* Hand commands to the GPU early: otherwise the driver collects the
       draws of the whole command list and the GPU only starts at the Map of the
       write-back (hw_flush_to_guest would then wait for the full GPU time
       of the list). Pure hand-off, no change in the results. */
    if (++g_submit_cnt >= HW_SUBMIT_BATCHES) {
        g_submit_cnt = 0;
        ID3D11DeviceContext_Flush(g_ctx);
        g_submits++;
    }
    /* New batch: reset coverage (count the id up). */
    if (++g_cov_id == 0u) {
        if (g_cov) memset(g_cov, 0, sizeof(uint16_t) * (size_t)g_cov_w * (size_t)g_cov_h);
        g_cov_id = 1;
    }
}

/* Triangle per D3D11 rasterization rules: perspective division and viewport in
   float32, snapping to 1/256 pixel (16.8 fixed point, round-to-nearest-
   even), sampling at the pixel center, top-left rule (Y downward).
   A pixel (px,py) is covered if for all three edges
   e = ex*(sy-y) - ey*(sx-x) > 0 holds (= 0 only on top-left edges), with
   sx = 256*px+128, sy = 256*py+128. */
typedef struct {
    long long x[3], y[3], ex[3], ey[3];
    int tl[3];
    int x0, x1, y0, y1;     /* pixel rectangle, clipped to the target */
} CovTri;

static long long cov_fdiv(long long a, long long b)   /* floor(a/b), b > 0 */
{
    long long q = a / b;
    if ((a % b) != 0 && a < 0) q--;
    return q;
}

static int cov_setup(CovTri *c, const HwVertex *t, float half_w, float half_h,
                     int corner_x, int corner_y, int w, int h)
{
    long long area, minx, maxx, miny, maxy;
    int i;
    for (i = 0; i < 3; i++) {
        float iw = 1.0f / t[i].pos[3];
        float fx = (t[i].pos[0] * iw + 1.0f) * half_w + (float)corner_x;
        float fy = (t[i].pos[1] * iw + 1.0f) * half_h + (float)corner_y;
        c->x[i] = llrint((double)fx * 256.0);
        c->y[i] = llrint((double)fy * 256.0);
    }
    area = (c->x[1] - c->x[0]) * (c->y[2] - c->y[0]) -
           (c->x[2] - c->x[0]) * (c->y[1] - c->y[0]);
    if (area == 0) return 0;                    /* D3D draws nothing */
    if (area < 0) {                             /* inner side: E > 0 */
        long long tx = c->x[1], ty = c->y[1];
        c->x[1] = c->x[2]; c->y[1] = c->y[2];
        c->x[2] = tx; c->y[2] = ty;
    }
    for (i = 0; i < 3; i++) {
        int j = (i + 1) % 3;
        c->ex[i] = c->x[j] - c->x[i];
        c->ey[i] = c->y[j] - c->y[i];
        c->tl[i] = (c->ey[i] < 0) || (c->ey[i] == 0 && c->ex[i] > 0);
    }
    minx = maxx = c->x[0];
    miny = maxy = c->y[0];
    for (i = 1; i < 3; i++) {
        if (c->x[i] < minx) minx = c->x[i];
        if (c->x[i] > maxx) maxx = c->x[i];
        if (c->y[i] < miny) miny = c->y[i];
        if (c->y[i] > maxy) maxy = c->y[i];
    }
    c->x0 = (int)ceil((double)(minx - 128) / 256.0);
    c->x1 = (int)floor((double)(maxx - 128) / 256.0);
    c->y0 = (int)ceil((double)(miny - 128) / 256.0);
    c->y1 = (int)floor((double)(maxy - 128) / 256.0);
    if (c->x0 < 0) c->x0 = 0;
    if (c->y0 < 0) c->y0 = 0;
    if (c->x1 > w - 1) c->x1 = w - 1;
    if (c->y1 > h - 1) c->y1 = h - 1;
    return c->x0 <= c->x1 && c->y0 <= c->y1;
}

/* Covered pixels of row py as an interval [lo, hi] (the triangle is
   convex and e per edge is linear in px: e(px) = C - D*px with D = 256*ey).
   Condition e >= thr (thr = 0 on top-left edges, otherwise 1) yields per
   edge a half-line, exact via integer division instead of a pixel test. */
static int cov_row_span(const CovTri *c, int py, int *lo_out, int *hi_out)
{
    long long sy = (long long)py * 256 + 128;
    long long lo = c->x0, hi = c->x1;
    int k;
    for (k = 0; k < 3; k++) {
        long long C = c->ex[k] * (sy - c->y[k]) - c->ey[k] * (128 - c->x[k]);
        long long D = 256 * c->ey[k];
        long long thr = c->tl[k] ? 0 : 1;
        if (D == 0) {
            if (C < thr) return 0;
        } else if (D > 0) {             /* px <= floor((C-thr)/D) */
            long long b = cov_fdiv(C - thr, D);
            if (b < hi) hi = b;
        } else {                        /* px >= ceil((thr-C)/-D) */
            long long b = -cov_fdiv(C - thr, -D);
            if (b > lo) lo = b;
        }
        if (lo > hi) return 0;
    }
    *lo_out = (int)lo;
    *hi_out = (int)hi;
    return 1;
}

/* Marks the pixels of a triangle in the current batch. Return 1 if
 * a pixel is already occupied by an earlier triangle of this batch.
 * Per row only the covered span is visited (cov_row_span). */
static int cov_mark(const HwVertex *t)
{
    const HwDrawState *st = &g_state;
    CovTri c;
    int px, py, hit = 0;

    if (g_cov == NULL || g_cov_w != g_target_w || g_cov_h != g_target_h) {
        free(g_cov);
        g_cov_w = g_target_w;
        g_cov_h = g_target_h;
        g_cov = (uint16_t *)calloc((size_t)g_cov_w * (size_t)g_cov_h, sizeof(uint16_t));
        g_cov_id = 1;
        if (g_cov == NULL) {
            /* Without a coverage field: each triangle individually, full copy. */
            g_cov_w = g_cov_h = 0;
            g_cov_x0 = 0; g_cov_y0 = 0;
            g_cov_x1 = g_target_w - 1; g_cov_y1 = g_target_h - 1;
            return 1;
        }
    }
    if (!cov_setup(&c, t, st->viewport_half_w, st->viewport_half_h,
                   st->viewport_corner_x, st->viewport_corner_y,
                   g_cov_w, g_cov_h))
        return 0;
    if (c.x0 < g_cov_x0) g_cov_x0 = c.x0;
    if (c.y0 < g_cov_y0) g_cov_y0 = c.y0;
    if (c.x1 > g_cov_x1) g_cov_x1 = c.x1;
    if (c.y1 > g_cov_y1) g_cov_y1 = c.y1;
    for (py = c.y0; py <= c.y1; py++) {
        uint16_t *row = g_cov + (size_t)py * (size_t)g_cov_w;
        int lo, hi;
        if (!cov_row_span(&c, py, &lo, &hi)) continue;
        for (px = lo; px <= hi; px++) {
            hit |= (row[px] == g_cov_id);
            row[px] = g_cov_id;
        }
    }
    return hit;
}

/* Test access (tests/hw_selftest.c): coverage of a triangle as a mask. */
int hw_cov_tri_mask(const HwVertex t[3], float half_w, float half_h,
                    int corner_x, int corner_y, int w, int h,
                    unsigned char *mask)
{
    CovTri c;
    int py, px, n = 0;
    memset(mask, 0, (size_t)w * (size_t)h);
    if (!cov_setup(&c, t, half_w, half_h, corner_x, corner_y, w, h)) return 0;
    for (py = c.y0; py <= c.y1; py++) {
        int lo, hi;
        if (!cov_row_span(&c, py, &lo, &hi)) continue;
        for (px = lo; px <= hi; px++) { mask[(size_t)py * w + px] = 1; n++; }
    }
    return n;
}

unsigned hw_draw_serial(void) { return g_begin_serial; }

int hw_continue_draw(unsigned serial) {
    return g_ready && g_have_state && g_batch_ok && !g_guest_dirty &&
           serial == g_begin_serial &&
           g_state.tex_generation == gpu_pica_tex_generation();
}

static int hw_begin_draw_impl(const HwDrawState *st);
static int hw_begin_draw_l(const HwDrawState *st) {
    unsigned long long t0;
    int r;
    /* Fast path: same state as the running batch. */
    if (g_ready && g_have_state && g_batch_ok && !g_guest_dirty &&
        g_state.tex_generation == gpu_pica_tex_generation() &&
        memcmp(st, &g_state_in, sizeof(*st)) == 0)
        return 1;
    t0 = tex_diag_on() ? hw_now_us() : 0ull;
    pend_flush();
    g_batch_ok = 0;
    r = hw_begin_draw_impl(st);
    if (r) {
        g_state_in = *st;
        g_begin_serial++;
        g_batch_ok = 1;
        g_cov_track = pica_shader_blend(st) || pica_logic_active(st);
    }
    if (t0) g_dg_begin_us += hw_now_us() - t0;
    return r;
}

static int hw_begin_draw_impl(const HwDrawState *st) {
    D3D11_VIEWPORT vp;
    D3D11_RECT rc;
    D3D11_DEPTH_STENCIL_DESC ds;
    float w = 2.0f * st->viewport_half_w;
    float h = 2.0f * st->viewport_half_h;
    uint32_t dkey;
    int new_target = 0;

    if (!g_ready) return 0;
    if (!g_have_state || !same_target(&g_state, st) || g_guest_dirty) {
        /* If dirty, the software path (or the test) has changed the guest buffer
           so the old GPU state must not be written back; it is
           discarded and reloaded from the guest instead. */
        if (g_have_state && !g_guest_dirty && g_rendered) hw_publish_l();
        {
            unsigned long long tl = tex_diag_on() ? hw_now_us() : 0ull;
            int ok = create_targets(st);
            if (tl) { g_dg_load_us += hw_now_us() - tl; g_dg_loads++; }
            if (!ok) {
                g_have_state = 0;
                g_rendered = 0;
                return 0;
            }
        }
        new_target = 1;
    }
    g_state = *st;
    /* The flush of a target change (above) writes the just-rendered
       target to the guest and thereby increments the texture generation. Only afterwards
       read: otherwise the first draw after the target change samples a texture
       that is exactly this target, with the old cache state. */
    g_state.tex_generation = gpu_pica_tex_generation();
    g_have_state = 1;
    if (new_target && !g_tgt_reused) shadow_capture();

    bind_textures(&g_state);

    /* Shadow copy for LogicOp/shader blending: a snapshot of the
       target before this draw (as fb.GetPixel in sw_rasterizer.cpp). */
    {
        int shadow = pica_shader_blend(st) || pica_logic_active(st);
        g_shadow_on = shadow;
        if (shadow) {
            /* The copy itself is made in pend_flush directly before the draw. */
            ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1, &g_color_shadow_srv);
        } else {
            ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1, &g_tex_dummy);
        }
    }

    if (w <= 0.0f) w = 1.0f;
    if (h <= 0.0f) h = 1.0f;
    memset(&vp, 0, sizeof(vp));
    vp.TopLeftX = (float)st->viewport_corner_x;
    vp.TopLeftY = (float)st->viewport_corner_y;
    vp.Width = w;
    vp.Height = h;
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    ID3D11DeviceContext_RSSetViewports(g_ctx, 1, &vp);
    g_vp_nat = vp;

    if (st->scissor_mode == 3u) {
        rc.left = st->scissor_x1; rc.top = st->scissor_y1;
        rc.right = st->scissor_x2; rc.bottom = st->scissor_y2;
    } else {
        rc.left = 0; rc.top = 0; rc.right = g_target_w; rc.bottom = g_target_h;
    }
    ID3D11DeviceContext_RSSetScissorRects(g_ctx, 1, &rc);
    g_rc_nat = rc;

    dkey = (uint32_t)(st->depth_test | (st->depth_write << 1) |
                      (st->depth_func << 2));
    dkey = dkey * 33u + (uint32_t)(st->stencil_enable |
                                   (st->stencil_func << 1) |
                                   (st->stencil_input_mask << 4) |
                                   (st->stencil_write_mask << 12) |
                                   (st->stencil_fail_op << 20) |
                                   (st->stencil_zfail_op << 23) |
                                   (st->stencil_pass_op << 26));
    if (dkey != g_dss_key) {
        static const D3D11_COMPARISON_FUNC cmpf[8] = {
            D3D11_COMPARISON_NEVER, D3D11_COMPARISON_ALWAYS,
            D3D11_COMPARISON_EQUAL, D3D11_COMPARISON_NOT_EQUAL,
            D3D11_COMPARISON_LESS, D3D11_COMPARISON_LESS_EQUAL,
            D3D11_COMPARISON_GREATER, D3D11_COMPARISON_GREATER_EQUAL,
        };
        static const D3D11_STENCIL_OP stop[8] = {
            D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_ZERO,
            D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_INCR_SAT,
            D3D11_STENCIL_OP_DECR_SAT, D3D11_STENCIL_OP_INVERT,
            D3D11_STENCIL_OP_INCR, D3D11_STENCIL_OP_DECR,
        };
        memset(&ds, 0, sizeof(ds));
        ds.DepthEnable = (st->depth_test || st->depth_write) ? TRUE : FALSE;
        ds.DepthWriteMask = st->depth_write ? D3D11_DEPTH_WRITE_MASK_ALL
                                            : D3D11_DEPTH_WRITE_MASK_ZERO;
        ds.DepthFunc = st->depth_test ? cmpf[st->depth_func & 7u]
                                      : D3D11_COMPARISON_ALWAYS;
        ds.StencilEnable = st->stencil_enable ? TRUE : FALSE;
        ds.StencilReadMask = (UINT8)(st->stencil_input_mask & 0xFFu);
        ds.StencilWriteMask = (UINT8)(st->stencil_write_mask & 0xFFu);
        ds.FrontFace.StencilFunc = cmpf[st->stencil_func & 7u];
        ds.FrontFace.StencilFailOp = stop[st->stencil_fail_op & 7u];
        ds.FrontFace.StencilDepthFailOp = stop[st->stencil_zfail_op & 7u];
        ds.FrontFace.StencilPassOp = stop[st->stencil_pass_op & 7u];
        ds.BackFace = ds.FrontFace;
        if (g_dss) { ID3D11DepthStencilState_Release(g_dss); g_dss = NULL; }
        if (FAILED(ID3D11Device_CreateDepthStencilState(g_dev, &ds, &g_dss))) {
            g_dss_key = 0xFFFFFFFFu;
            return 0;
        }
        g_dss_key = dkey;
    }

    /* Blend/write-mask state 0x100..0x107/0x113. */
    {
        uint32_t bkey, mask;
        int shader_blend = pica_shader_blend(st);
        int ca_only = 0;
        float bf[4];
        bkey = (uint32_t)(st->blend_enable | (shader_blend << 1) |
                          ((st->logic_op & 0xFu) << 2) |
                          ((st->blend_eq_rgb & 7u) << 6) |
                          ((st->blend_eq_a & 7u) << 9) |
                          ((st->blend_src_rgb & 0xFu) << 12) |
                          ((st->blend_dst_rgb & 0xFu) << 16) |
                          ((st->blend_src_a & 0xFu) << 20) |
                          ((st->blend_dst_a & 0xFu) << 24) |
                          ((st->color_write_mask & 0xFu) << 28));
        bkey = bkey * 33u + (uint32_t)(st->color_write_enable | (st->blend_const << 1));
        if (bkey != g_bs_key) {
            static const D3D11_BLEND blendmap[16] = {
                D3D11_BLEND_ZERO, D3D11_BLEND_ONE,
                D3D11_BLEND_SRC_COLOR, D3D11_BLEND_INV_SRC_COLOR,
                D3D11_BLEND_DEST_COLOR, D3D11_BLEND_INV_DEST_COLOR,
                D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_INV_SRC_ALPHA,
                D3D11_BLEND_DEST_ALPHA, D3D11_BLEND_INV_DEST_ALPHA,
                D3D11_BLEND_BLEND_FACTOR, D3D11_BLEND_INV_BLEND_FACTOR,
                D3D11_BLEND_BLEND_FACTOR, D3D11_BLEND_INV_BLEND_FACTOR,
                D3D11_BLEND_SRC_ALPHA_SAT, D3D11_BLEND_ONE,
            };
            static const D3D11_BLEND_OP eqmap[5] = {
                D3D11_BLEND_OP_ADD, D3D11_BLEND_OP_SUBTRACT,
                D3D11_BLEND_OP_REV_SUBTRACT, D3D11_BLEND_OP_MIN,
                D3D11_BLEND_OP_MAX,
            };
            D3D11_BLEND_DESC bl;
            memset(&bl, 0, sizeof(bl));
            bl.AlphaToCoverageEnable = FALSE;
            bl.IndependentBlendEnable = FALSE;
            bl.RenderTarget[0].BlendEnable = (st->blend_enable && !shader_blend) ? TRUE : FALSE;
            bl.RenderTarget[0].SrcBlend = blendmap[st->blend_src_rgb & 0xFu];
            bl.RenderTarget[0].DestBlend = blendmap[st->blend_dst_rgb & 0xFu];
            bl.RenderTarget[0].BlendOp = eqmap[st->blend_eq_rgb < 5u ? st->blend_eq_rgb : 0u];
            bl.RenderTarget[0].SrcBlendAlpha = blendmap[st->blend_src_a & 0xFu];
            bl.RenderTarget[0].DestBlendAlpha = blendmap[st->blend_dst_a & 0xFu];
            bl.RenderTarget[0].BlendOpAlpha = eqmap[st->blend_eq_a < 5u ? st->blend_eq_a : 0u];
            mask = st->color_write_enable ? (st->color_write_mask & 0xFu) : 0u;
            bl.RenderTarget[0].RenderTargetWriteMask =
                (UINT8)(((mask & 1u) ? D3D11_COLOR_WRITE_ENABLE_RED : 0) |
                        ((mask & 2u) ? D3D11_COLOR_WRITE_ENABLE_GREEN : 0) |
                        ((mask & 4u) ? D3D11_COLOR_WRITE_ENABLE_BLUE : 0) |
                        ((mask & 8u) ? D3D11_COLOR_WRITE_ENABLE_ALPHA : 0));
            if (g_bs) { ID3D11BlendState_Release(g_bs); g_bs = NULL; }
            if (FAILED(ID3D11Device_CreateBlendState(g_dev, &bl, &g_bs))) {
                g_bs_key = 0xFFFFFFFFu;
                return 0;
            }
            g_bs_key = bkey;
        }
        /* PICA constants: 10/11 = color (r,g,b,a), 12/13 = alpha. Only
           if both families occur does the shader take over. */
        {
            uint32_t f[4];
            int i, has_ca = 0, has_cc = 0;
            f[0] = st->blend_src_rgb; f[1] = st->blend_dst_rgb;
            f[2] = st->blend_src_a; f[3] = st->blend_dst_a;
            for (i = 0; i < 4; i++) {
                if ((f[i] & 0xFu) == 12u || (f[i] & 0xFu) == 13u) has_ca = 1;
                if ((f[i] & 0xFu) == 10u || (f[i] & 0xFu) == 11u) has_cc = 1;
            }
            ca_only = has_ca && !has_cc;
        }
        for (bkey = 0; bkey < 4u; bkey++) {
            uint32_t v = ca_only ? ((st->blend_const >> 24) & 0xFFu)
                                 : ((st->blend_const >> (8u * bkey)) & 0xFFu);
            bf[bkey] = (float)v / 255.0f;
        }        ID3D11DeviceContext_OMSetBlendState(g_ctx, g_bs, bf, 0xFFFFFFFFu);
    }

    {
        ID3D11RenderTargetView *rtv[1] = { g_color_rtv };
        ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, rtv, g_dsv);
    }
    ID3D11DeviceContext_OMSetDepthStencilState(g_ctx, g_dss,
                                               (UINT)(st->stencil_ref & 0xFFu));
    ID3D11DeviceContext_RSSetState(g_ctx, g_rs);
    ID3D11DeviceContext_IASetInputLayout(g_ctx, g_layout);
    ID3D11DeviceContext_VSSetShader(g_ctx, g_vs, NULL, 0);
    ID3D11DeviceContext_PSSetShader(g_ctx, g_ps, NULL, 0);
    set_constants(st, NULL);
    set_light_constants(st);
    return 1;
}

static int hw_triangles_impl(const HwVertex *v, int n);
static int hw_triangles_l(const HwVertex *v, int n) {
    unsigned long long t0 = tex_diag_on() ? hw_now_us() : 0ull;
    int r = hw_triangles_impl(v, n);
    if (t0) g_dg_tri_us += hw_now_us() - t0;
    return r;
}

static int hw_triangles_impl(const HwVertex *v, int n) {
    int i;

    if (!g_ready || !g_have_state || v == NULL || n < 3) return 0;
    if (n % 3) n -= n % 3;
    for (i = 0; i < n; i++) {
        if (v[i].pos[3] == 0.0f) return 0;
    }
    {
        /* Touched rows as in cov_setup (viewport mapping), with one
           row margin; non-finite values -> whole target. */
        const HwDrawState *st = &g_state;
        float lo = 1e30f, hi = -1e30f;
        for (i = 0; i < n; i++) {
            float fy = (v[i].pos[1] / v[i].pos[3] + 1.0f) * st->viewport_half_h +
                       (float)st->viewport_corner_y;
            if (fy < lo) lo = fy;
            if (fy > hi) hi = fy;
        }
        if (lo == lo && hi == hi && lo > -1e7f && hi < 1e7f) {
            int y0 = (int)floorf(lo) - 1, y1 = (int)ceilf(hi) + 1;
            if (y0 < g_dirty_y0) g_dirty_y0 = y0;
            if (y1 > g_dirty_y1) g_dirty_y1 = y1;
        } else {
            g_dirty_y0 = 0;
            g_dirty_y1 = g_target_h - 1;
        }
    }
    if (g_cov_track) {
        /* Triangle by triangle: on overlap with the running
           batch, draw it first (new snapshot), then append. */
        for (i = 0; i + 3 <= n; i += 3) {
            if (g_pend_n + 3 > HW_PEND_CAP) pend_flush();
            g_dg_trk++;
            if (cov_mark(v + i)) {
                g_dg_ovl++;
                pend_flush();
                cov_mark(v + i);
            }
            memcpy(g_pend + g_pend_n, v + i, sizeof(HwVertex) * 3u);
            g_pend_n += 3;
        }
    } else {
        while (n > 0) {
            int k = n;
            if (k > HW_PEND_CAP) k = HW_PEND_CAP - HW_PEND_CAP % 3;
            if (g_pend_n + k > HW_PEND_CAP) pend_flush();
            memcpy(g_pend + g_pend_n, v, sizeof(HwVertex) * (size_t)k);
            g_pend_n += k;
            v += k;
            n -= k;
        }
    }
    if (!g_batch_ok) pend_flush();
    g_draws++;
    g_rendered = 1;
    if (g_state.depth_write ||
        (g_state.stencil_enable && g_state.stencil_write_mask != 0u &&
         (g_state.stencil_fail_op != 0u || g_state.stencil_zfail_op != 0u ||
          g_state.stencil_pass_op != 0u)))
        g_depth_dirty = 1;
    return 1;
}

/* ---- Publishing and read-back on demand (work package 10) ------
 * Previously, hw_flush_to_guest read the target back synchronously after each command list:
 * CopyResource into the staging texture and Map(READ), which waits for the GPU.
 * Every GPU stall (change of power level) thus hit the game directly.
 * Now hw_publish_l only publishes the results:
 *   - copy into the staging texture of the target (GPU command, no waiting),
 *   - one HwPub entry per part (color, depth/stencil),
 *   - page protection PAGE_NOACCESS on the guest bytes of the part.
 * Reading back (Map, bytes into the guest) only happens when someone needs the bytes,
 * like Azahar's rasterizer cache, which marks pages with GPU contents as
 * RasterizerCachedMemory and on every CPU access runs
 * FlushRegion:
 *   - known readers/writers announce themselves beforehand (hw_guest_access):
 *     transfers, DMA, file accesses, reloading of a target, textures,
 *     software draws, display;
 *   - every other access (guest code, services) triggers an access violation;
 *     pub_veh reads the affected entries back and resumes the
 *     execution (reads and writes: a write access must not be
 *     later overwritten by the write-back);
 *   - a MemoryFill that completely overwrites a part discards it
 *     without reading (the bytes would be gone anyway).
 * Writing goes through a second view of the same guest memory
 * (hw_set_guest_alias): the pages stay protected until all bytes are in place,
 * so no other thread sees a half-finished state. Without a second view (e.g.
 * self-tests) the read-back happens immediately on publish (old
 * flow). Another publish of the same target before the read-back
 * replaces the contents of the staging texture (nobody has seen the old state:
 * every access would have read it).
 * P3D (gpu.c): publishing happens before the interrupt is signaled; every
 * access afterwards sees the finished result.
 * Bit-identical: the same guest bytes result as with the synchronous
 * write-back, just later. */
/* Follow-up step (2026-11-30, branch readback2): the two remaining
 * waiting points per field in the 3D dialog are served without read-back:
 *   - GPU DisplayTransfer (hw_display_transfer_defer): if the source of a
 *     DisplayTransfer lies entirely in a pending RGBA8 color result, the GPU copies
 *     its contents into its own staging texture, and the transfer
 *     itself becomes an entry (kind 1) over the target bytes. On reading,
 *     the source bytes are produced from the copy (color_to_guest) and the transfer
 *     runs with the same kernel as before (gpu_pica_display_transfer_buf):
 *     bit-identical for all formats/flags. Modeled on Azahar's
 *     AccelerateDisplayTransfer/BlitSurfaces (target stays on the GPU), but
 *     without its own GPU format conversion.
 *   - texture over a pending target (tex_overlay): the affected
 *     tile rows of an RGBA8/RGB8 texture are computed by a pixel shader, byte by
 *     byte, from the GPU copy of the target (inverse of color_to_guest) or the
 *     remaining guest bytes. In this case Azahar reads back (formats with
 *     differing byte counts, no reinterpretation possible).
 * To support this, each RGBA8 color result (width/height multiples of 8) keeps a
 * GPU copy (gp, from a pool) that is copied along on every publish
 * (ver counts the states).
 * The same for a GX TextureCopy out of a pending result (kind 2, tc_defer_l
 * below; textures over its destination via tex_overlay with byte remapping). */
typedef struct {
    ID3D11Texture2D *tex;
    ID3D11ShaderResourceView *srv;  /* only GPU copies */
    int w, h, staging, used;
} HwPoolTex;
#define HW_POOL_N 24
static HwPoolTex g_pool[HW_POOL_N];

typedef struct {
    int used;
    int part;                       /* 0 color, 1 depth/stencil */
    int kind;                       /* 0 target, 1 deferred DisplayTransfer,
                                       2 deferred TextureCopy */
    unsigned long long id, ver;
    HwDrawState st;                 /* formats/sizes of the target */
    int w, h;                       /* kind 1/2: size of the source */
    unsigned char *mem;             /* guest bytes of the part (main view) */
    uint32_t len;
    ID3D11Texture2D *stage;         /* AddRef (kind 1/2: from the pool, sp) */
    HwPoolTex *gp, *sp;             /* GPU copy (kind 0 color, kind 2), staging (kind 1/2) */
    uint32_t dt_in, dt_out, dt_flags, dt_soff;  /* kind 1/2: registers, source offset */
    /* kind 2: size and input/output width/gap (registers 0x308..0x30A, 16-byte
     * units); ov_pitch/ov_row: destination byte d (from mem) is source byte
     * dt_soff + (d / ov_pitch) * ov_row + d % ov_pitch if d % ov_pitch < ov_row,
     * otherwise a gap byte (ov_pitch 0: tex_overlay not possible). */
    uint32_t tc_size, tc_in_w, tc_in_gap, tc_out_w, tc_out_gap;
    uint32_t ov_pitch, ov_row;
    uintptr_t plo, phi;             /* protected pages (async only) */
    uint32_t dlo, dhi;              /* changed bytes [dlo, dhi) from mem */
    /* Bytes [wlo, whi) from mem belong to the entry (otherwise 0..len). trim: a
     * MemoryFill has overwritten the start or end; owners are
     * deregistered (pub_post as discarded), only the window is read. */
    uint32_t wlo, whi;
    int trim;
    unsigned long long t_pub;
} HwPub;
static uint64_t g_rb_trim;          /* Diagnostics: truncated entries */
#define HW_PUB_N 16
static HwPub g_pub[HW_PUB_N];
static unsigned long long g_pub_next = 1;
static PVOID g_pub_veh;
static uintptr_t g_page = 4096;
/* Diagnostics (HLE_RBTRACE): publications, reads per reason, waiting. */
static int g_rbt = -1;
static unsigned long long g_rb_pub, g_rb_drop, g_rb_t0, g_rb_dt, g_rb_ov, g_rb_tc;
typedef struct { char why[64]; unsigned long long n, wait_us, delay_us; } HwRbStat;
static HwRbStat g_rbs[32];
typedef BOOL (WINAPI *HwSymInitFn)(HANDLE, PCSTR, BOOL);
typedef BOOL (WINAPI *HwSymFromAddrFn)(HANDLE, DWORD64, PDWORD64, void *);
static HwSymFromAddrFn g_sym_from;

static int rbt_on(void)
{
    if (g_rbt < 0) {
        const char *e = getenv("HLE_RBTRACE");
        g_rbt = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_rbt;
}

static void rbt_stat(const char *why, unsigned long long wait_us, unsigned long long delay_us)
{
    int k;
    for (k = 0; k < 32; k++)
        if (g_rbs[k].n == 0 || strcmp(g_rbs[k].why, why) == 0) break;
    if (k == 32) return;
    if (g_rbs[k].n == 0) snprintf(g_rbs[k].why, sizeof(g_rbs[k].why), "%s", why);
    g_rbs[k].n++;
    g_rbs[k].wait_us += wait_us;
    g_rbs[k].delay_us += delay_us;
}

/* Every 5 s: publications, discarded and read entries (reason,
 * count, waiting on the GPU, mean distance to the publication). */
static void rbt_report(void)
{
    unsigned long long now = hw_now_us();
    int k;
    if (g_rb_t0 == 0ull) g_rb_t0 = now;
    if (now - g_rb_t0 < 5000000ull) return;
    g_rb_t0 = now;
    printf("[rbtrace] published=%llu discarded=%llu open=%d gpu_transfer=%llu "
           "gpu_texcopy=%llu gpu_texture=%llu clipped=%llu\n", g_rb_pub, g_rb_drop, g_pub_used,
           g_rb_dt, g_rb_tc, g_rb_ov, (unsigned long long)g_rb_trim);
    for (k = 0; k < 32 && g_rbs[k].n; k++)
        printf("[rbtrace]   read %s n=%llu wait_ms=%llu gap_us=%llu\n", g_rbs[k].why,
               g_rbs[k].n, g_rbs[k].wait_us / 1000ull, g_rbs[k].delay_us / g_rbs[k].n);
    fflush(stdout);
    memset(g_rbs, 0, sizeof(g_rbs));
    g_rb_pub = g_rb_drop = g_rb_dt = g_rb_ov = g_rb_tc = 0;
    g_rb_trim = 0;
}

static int pub_live(unsigned long long id)
{
    int i;
    if (id == 0ull || g_pub_used == 0) return 0;
    for (i = 0; i < HW_PUB_N; i++)
        if (g_pub[i].used && g_pub[i].id == id) return 1;
    return 0;
}

static void pub_prot(uintptr_t lo, uintptr_t hi, DWORD prot)
{
    DWORD old;
    if (hi > lo) VirtualProtect((void *)lo, (SIZE_T)(hi - lo), prot, &old);
}

/* Pool for GPU copies (RGBA8 with SRV) and staging textures of the deferred
 * transfers: the same sizes recur each field. NULL = no space
 * (the caller then takes the previous path). */
static HwPoolTex *pool_get(int w, int h, int staging)
{
    D3D11_TEXTURE2D_DESC td;
    HwPoolTex *p = NULL;
    int i;
    for (i = 0; i < HW_POOL_N; i++)
        if (g_pool[i].tex && !g_pool[i].used && g_pool[i].w == w && g_pool[i].h == h &&
            g_pool[i].staging == staging) { g_pool[i].used = 1; return &g_pool[i]; }
    for (i = 0; i < HW_POOL_N && p == NULL; i++)
        if (!g_pool[i].tex) p = &g_pool[i];
    for (i = 0; i < HW_POOL_N && p == NULL; i++)
        if (!g_pool[i].used) p = &g_pool[i];
    if (p == NULL) return NULL;
    if (p->srv) ID3D11ShaderResourceView_Release(p->srv);
    if (p->tex) ID3D11Texture2D_Release(p->tex);
    memset(p, 0, sizeof(*p));
    memset(&td, 0, sizeof(td));
    td.Width = (UINT)w;
    td.Height = (UINT)h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = staging ? D3D11_USAGE_STAGING : D3D11_USAGE_DEFAULT;
    td.BindFlags = staging ? 0 : D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = staging ? D3D11_CPU_ACCESS_READ : 0;
    if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL, &p->tex))) { p->tex = NULL; return NULL; }
    if (!staging && FAILED(ID3D11Device_CreateShaderResourceView(g_dev, (ID3D11Resource *)p->tex,
                                                                 NULL, &p->srv))) {
        ID3D11Texture2D_Release(p->tex);
        memset(p, 0, sizeof(*p));
        return NULL;
    }
    p->w = w;
    p->h = h;
    p->staging = staging;
    p->used = 1;
    return p;
}

static void pool_release_all(void)
{
    int i;
    for (i = 0; i < HW_POOL_N; i++) {
        if (g_pool[i].srv) ID3D11ShaderResourceView_Release(g_pool[i].srv);
        if (g_pool[i].tex) ID3D11Texture2D_Release(g_pool[i].tex);
    }
    memset(g_pool, 0, sizeof(g_pool));
}

/* Source bytes of a deferred transfer (pub_write, under hw_lock). */
static unsigned char *g_dt_buf;
static size_t g_dt_cap;
/* Scratch buffer for truncated entries (pub_write). */
static unsigned char *g_trim_buf;
static uint32_t g_trim_cap;

/* MemoryFill (mode 1): discarded entries remain protected until the fill
 * is written (hw_guest_access_done); until then their pages count like
 * live entries. The caller holds hw_lock throughout the whole process. */
#define HW_DEFER_N HW_PUB_N
static uintptr_t g_defer_lo[HW_DEFER_N], g_defer_hi[HW_DEFER_N];
static int g_defer_n, g_defer_on;

/* Page pg (start address) protected by a live entry other than e or a
 * deferred range? */
static int pub_page_covered(uintptr_t pg, const HwPub *e)
{
    int i;
    for (i = 0; i < HW_PUB_N; i++) {
        const HwPub *f = &g_pub[i];
        if (f->used && f != e && f->phi > f->plo && pg >= f->plo && pg < f->phi) return 1;
    }
    for (i = 0; i < g_defer_n; i++)
        if (pg >= g_defer_lo[i] && pg < g_defer_hi[i]) return 1;
    return 0;
}

/* Lift the protection of [lo, hi), but only for pages that no other
 * live entry (or deferred range) needs: there is no
 * moment in which a foreign pending page is readable. */
static void pub_unprotect_range(uintptr_t lo, uintptr_t hi, const HwPub *e)
{
    uintptr_t pg = lo, run = 0;
    int in_run = 0;
    for (; pg < hi; pg += g_page) {
        int cov = pub_page_covered(pg, e);
        if (!cov && !in_run) { run = pg; in_run = 1; }
        if (cov && in_run) { pub_prot(run, pg, PAGE_READWRITE); in_run = 0; }
    }
    if (in_run) pub_prot(run, hi, PAGE_READWRITE);
}

static void pub_unprotect(HwPub *e)
{
    if (e->phi <= e->plo) return;
    pub_unprotect_range(e->plo, e->phi, e);
    e->plo = e->phi = 0;
}

/* Color target (RGBA8 rows, D3D orientation) into the PICA format at st->color_mem:
 * 8x8 Morton tiles, rows from bottom to top (like p_fb_write). */
static void color_to_guest(const HwDrawState *st, uint32_t w, uint32_t h,
                           const unsigned char *cbase, uint32_t pitch)
{
    uint32_t cbpp = fmt_bpp(st->color_format);
    int x, y;
    if (st->color_mem == NULL) return;
    if (st->color_format == 0u && (w & 7u) == 0u && (h & 7u) == 0u &&
        (uint64_t)w * h * 4u <= st->color_size) {
        /* RGBA8 (guest: A,B,G,R per pixel) without range check per pixel:
           the whole target lies in the guest buffer. For each 8-tile row the
           Morton offsets xlut[x&7] are fixed; result bit-identical to the
           general loop below (color_encode format 0). */
        static const uint32_t xlut[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
        static const uint32_t ylut[8] = {0x00, 0x02, 0x08, 0x0A, 0x20, 0x22, 0x28, 0x2A};
        for (y = 0; y < (int)h; y++) {
            uint32_t yp = h - 1u - (uint32_t)y;
            const uint32_t *row = (const uint32_t *)(cbase + (size_t)y * pitch);
            unsigned char *dst = st->color_mem +
                                 ((size_t)(yp & ~7u) * w + ylut[yp & 7u]) * 4u;
            uint32_t tx;
            for (tx = 0; tx < w; tx += 8u) {
                unsigned char *tile = dst + (size_t)tx * 8u * 4u;
                int k;
                for (k = 0; k < 8; k++) {
                    uint32_t v = row[tx + (uint32_t)k];   /* R,G,B,A (LE) */
                    v = (v >> 24) | ((v >> 8) & 0xFF00u) |
                        ((v << 8) & 0xFF0000u) | (v << 24);
                    memcpy(tile + xlut[k] * 4u, &v, 4);
                }
            }
        }
        return;
    }
    for (y = 0; y < (int)h; y++) {
        uint32_t yp = h - 1u - (uint32_t)y;
        const unsigned char *row = cbase + (size_t)y * pitch;
        for (x = 0; x < (int)w; x++) {
            uint32_t off = p_morton_offset((uint32_t)x, yp, cbpp) +
                           (yp & ~7u) * w * cbpp;
            unsigned char px[4];
            if ((size_t)off + cbpp > st->color_size) continue;
            px[0] = row[x * 4 + 0]; px[1] = row[x * 4 + 1];
            px[2] = row[x * 4 + 2]; px[3] = row[x * 4 + 3];
            color_encode(st->color_mem + off, st->color_format, px);
        }
    }
}

/* Write staging contents of e into the guest (Map waits for the GPU). */
static int pub_write(HwPub *e, unsigned long long *wait_us)
{
    D3D11_MAPPED_SUBRESOURCE m;
    HwDrawState st = e->st;
    unsigned char *dst = e->mem, *win = NULL;
    unsigned long long t0 = hw_now_us(), dt;
    if (g_gm_alias != NULL) dst = g_gm_alias + (e->mem - g_gm_base);
    /* No part writes beyond mem + len (len = min(w*h*bpp, buffer size)). */
    if (e->part == 0) { if (st.color_size > e->len) st.color_size = e->len; }
    else if (st.depth_size > e->len) st.depth_size = e->len;
    if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)e->stage, 0,
                                       D3D11_MAP_READ, 0, &m)))
        return 0;
    dt = hw_now_us() - t0;
    g_dg_wait_us += dt;
    if (wait_us) *wait_us = dt;
    if (e->trim) {
        /* Truncated entry (pub_access_l, MemoryFill over a part):
           only [wlo, whi) still belongs to it. Compute entirely into a buffer with the
           current guest bytes, then take over only the window. */
        if (g_trim_cap < e->len) {
            unsigned char *b = (unsigned char *)realloc(g_trim_buf, e->len);
            if (b != NULL) { g_trim_buf = b; g_trim_cap = e->len; }
        }
        if (g_trim_cap >= e->len) {
            win = dst;
            dst = g_trim_buf;
            memcpy(dst, win, e->len);
        }
    }
    if (e->kind == 1) {
        /* Deferred DisplayTransfer: source bytes as in the read-back of the
           source (RGBA8, whole 8x8 tiles: every byte written), then
           the transfer itself with the kernel of the CPU transfer. */
        size_t n = (size_t)e->w * (size_t)e->h * 4u;
        if (g_dt_buf != NULL && g_dt_cap >= n) {
            HwDrawState ts;
            memset(&ts, 0, sizeof(ts));
            ts.color_format = 0u;
            ts.color_mem = g_dt_buf;
            ts.color_size = (uint32_t)n;
            color_to_guest(&ts, (uint32_t)e->w, (uint32_t)e->h,
                           (const unsigned char *)m.pData, m.RowPitch);
            gpu_pica_display_transfer_buf(g_dt_buf + e->dt_soff, n - e->dt_soff, dst, e->len,
                                          e->dt_in, e->dt_out, e->dt_flags);
        }
    } else if (e->kind == 2) {
        /* Deferred TextureCopy: source bytes as above, then the copy with the
           kernel of the CPU TextureCopy (gap bytes of the destination stay). */
        size_t n = (size_t)e->w * (size_t)e->h * 4u;
        if (g_dt_buf != NULL && g_dt_cap >= n) {
            HwDrawState ts;
            memset(&ts, 0, sizeof(ts));
            ts.color_format = 0u;
            ts.color_mem = g_dt_buf;
            ts.color_size = (uint32_t)n;
            color_to_guest(&ts, (uint32_t)e->w, (uint32_t)e->h,
                           (const unsigned char *)m.pData, m.RowPitch);
            gpu_pica_texture_copy_buf(g_dt_buf + e->dt_soff, n - e->dt_soff, dst, e->len,
                                      e->tc_size, e->tc_in_w, e->tc_in_gap, e->tc_out_w,
                                      e->tc_out_gap);
        }
    } else if (e->part == 0) {
        st.color_mem = dst;
        color_to_guest(&st, (uint32_t)e->w, (uint32_t)e->h, (const unsigned char *)m.pData,
                       m.RowPitch);
    } else {
        st.depth_mem = dst;
        depth_to_guest(&st, (const unsigned char *)m.pData, m.RowPitch, e->w, e->h);
    }
    ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)e->stage, 0);
    if (win != NULL && e->whi > e->wlo) memcpy(win + e->wlo, dst + e->wlo, e->whi - e->wlo);
    return 1;
}

/* After reading (resolved = 1) or discarding (0): update the owners.
 * Current target and target cache: shadow copy of the part = current guest bytes
 * (as shadow_capture after the earlier write-back); on discard the
 * GPU contents are outdated -> reload the target. Surfaces: form the hash or
 * invalidate. */
/* Textures whose rows come from the GPU copy of result id are fully re-decoded
 * on their next binding. */
static void tex_forget_overlay(unsigned long long id)
{
    int i;
    for (i = 0; i < HW_TEX_CACHE_N; i++) {
        HwTexSlot *s = &g_texcache[i];
        if (!s->valid || s->ov_id != id) continue;
        s->ov_id = 0;
        s->force_full = 1;
        s->stale = 1;
    }
}

static void pub_post(HwPub *e, int resolved)
{
    int i, p = e->part;
    if (e->kind == 1) {
        /* Display surface of the deferred transfer: from now on check via the hash of the
           guest bytes, or (discarded) invalid. */
        for (i = 0; i < HW_DISP_N; i++) {
            HwDisp *d = &g_disp[i];
            if (d->pub != e->id) continue;
            d->pub = 0;
            if (resolved && d->valid) d->hash = fnv1a(gv(d->dst), d->len);
            else d->valid = 0;
        }
        return;
    }
    if (e->kind == 2) {
        /* Textures with rows from this copy (tex_overlay) are decoded anew;
           scaled TextureCopy records over it: from now on checked via the hash
           of the guest bytes, or (discarded/truncated) invalid. */
        tex_forget_overlay(e->id);
        for (i = 0; i < HW_TCOPY_N; i++) {
            HwTCopy *r = &g_tcopy[i];
            if (!r->valid || r->pub != e->id) continue;
            r->pub = 0;
            if (resolved) r->hash = fnv1a(gv(r->dst), r->extent);
            else tcopy_drop(r);
        }
        return;
    }
    if (p == 0) {
        /* Textures with tile rows from the GPU copy (tex_overlay): hash and
           src still describe the old guest bytes, the texture the result.
           If it was read back or discarded, exactly the old bytes can later be back in the guest
           (e.g. MemoryFill to the old value) without the hash/partial upload noticing,
           so everything is redone at the next binding. */
        tex_forget_overlay(e->id);
    }
    if (g_pend_id[p] == e->id) {
        g_pend_id[p] = 0;
        if (!resolved) {
            g_sh_valid = 0;
        } else if (g_have_state && !g_sh_valid && !pub_live(g_pend_id[1 - p])) {
            shadow_capture();
        } else if (g_sh_valid) {
            if (p == 0 && g_sh_color_len != 0u && g_sh_color_len <= e->len)
                memcpy(g_sh_color, gv(e->mem), g_sh_color_len);
            if (p == 1 && g_sh_depth_len != 0u && g_sh_depth_len <= e->len)
                memcpy(g_sh_depth, gv(e->mem), g_sh_depth_len);
        }
    }
    for (i = 0; i < HW_TGT_N; i++) {
        HwTgt *t = &g_tgt[i];
        if (!t->used || t->pend[p] != e->id) continue;
        t->pend[p] = 0;
        if (!resolved) {
            t->sh_valid = 0;
            t->content_ok = 0;
        } else if (t->sh_valid) {
            if (p == 0 && t->sh_color_len != 0u && t->sh_color_len <= e->len)
                memcpy(t->sh_color, gv(e->mem), t->sh_color_len);
            if (p == 1 && t->sh_depth_len != 0u && t->sh_depth_len <= e->len)
                memcpy(t->sh_depth, gv(e->mem), t->sh_depth_len);
        }
    }
    for (i = 0; i < HW_SURF_N; i++) {
        HwSurf *sf = &g_surf[i];
        if (!sf->valid) continue;
        if (p == 0 && sf->cpend == e->id) {
            sf->cpend = 0;
            if (resolved && sf->clen != 0u && sf->clen <= e->len) sf->chash = fnv1a(gv(e->mem), sf->clen);
            else sf->cvalid = 0;
        }
        if (p == 1 && sf->dpend == e->id) {
            sf->dpend = 0;
            if (resolved && sf->dlen != 0u && sf->dlen <= e->len) sf->dhash = fnv1a(gv(e->mem), sf->dlen);
            else sf->dvalid = 0;
        }
    }
}

static void pub_free(HwPub *e)
{
    if (e->sp) e->sp->used = 0;
    else if (e->stage) ID3D11Texture2D_Release(e->stage);
    if (e->gp) e->gp->used = 0;
    memset(e, 0, sizeof(*e));
    g_pub_used--;
}

static void pub_resolve(HwPub *e, const char *why)
{
    unsigned long long wt = 0;
    unsigned long long delay = hw_now_us() - e->t_pub;
    pub_write(e, &wt);
    pub_unprotect(e);
    pub_post(e, 1);
    if (rbt_on()) rbt_stat(why, wt, delay);
    pub_free(e);
}

static void pub_drop(HwPub *e)
{
    if (g_defer_on && e->phi > e->plo && g_defer_n < HW_DEFER_N) {
        /* Release pages only after the fill (hw_guest_access_done). */
        g_defer_lo[g_defer_n] = e->plo;
        g_defer_hi[g_defer_n] = e->phi;
        g_defer_n++;
        e->plo = e->phi = 0;
    }
    pub_unprotect(e);
    pub_post(e, 0);
    g_rb_drop++;
    pub_free(e);
}

/* Release pages [a, b) after truncation (during a MemoryFill only after
 * the fill, as pub_drop). Pages of other entries remain protected. */
static void pub_release_pages(uintptr_t a, uintptr_t b, const HwPub *e)
{
    if (b <= a) return;
    if (g_defer_on && g_defer_n < HW_DEFER_N) {
        g_defer_lo[g_defer_n] = a;
        g_defer_hi[g_defer_n] = b;
        g_defer_n++;
        return;
    }
    pub_unprotect_range(a, b, e);
}

/* MemoryFill [lo, hi) over the start or end of the window of e (game:
 * screen target 240x400 above, then 240x320 below at the same address
 * cleared): instead of reading back, the entry only owns the rest.
 * The owners are deregistered as on discard (GPU contents != guest),
 * on reading pub_write writes only the window. 0 = not possible (middle
 * or no secondary view). */
static int pub_trim(HwPub *e, uintptr_t lo, uintptr_t hi)
{
    uintptr_t base = (uintptr_t)e->mem, wl = base + e->wlo, wh = base + e->whi;
    uintptr_t plo, phi, olo = e->plo, ohi = e->phi;
    uint32_t nlo = e->wlo, nhi = e->whi;
    if (g_gm_alias == NULL || e->phi <= e->plo) return 0;
    if (lo <= wl && hi > wl && hi < wh) nlo = (uint32_t)(hi - base);
    else if (lo > wl && lo < wh && hi >= wh) nhi = (uint32_t)(lo - base);
    else return 0;
    if (!e->trim) {
        pub_post(e, 0);
        e->trim = 1;
    } else if ((e->kind == 0 && e->part == 0) || e->kind == 2) {
        /* Each further truncation: texture rows outside the new window
           still come from the GPU copy. */
        tex_forget_overlay(e->id);
    }
    e->ver++;                       /* new window = new state for tex_overlay */
    e->wlo = nlo;
    e->whi = nhi;
    if (e->dlo < nlo) e->dlo = nlo;
    if (e->dhi > nhi) e->dhi = nhi;
    if (e->dhi < e->dlo) e->dhi = e->dlo;          /* nothing changed any more */
    plo = (base + nlo) & ~(g_page - 1);
    phi = (base + nhi + g_page - 1) & ~(g_page - 1);
    e->plo = plo;
    e->phi = phi;
    pub_release_pages(olo, plo, e);
    pub_release_pages(phi, ohi, e);
    g_rb_trim++;
    return 1;
}

/* Access to [p, p+len): mode 0 = read (write back only entries whose changed
 * bytes [dlo, dhi) overlap the range: outside, the guest already holds
 * the same bytes), mode 2 = partial write (each overlapping entry first
 * back, otherwise the later write-back would overwrite it), mode 1 = full
 * overwrite (fully covered parts discarded, cut-into parts written back).
 * Byte-exact: the caller then accesses the guest bytes via the second view
 * (gv, hw_guest_access); pages that only a neighboring target shares
 * stay protected,
 * and its result stays pending. */
static void pub_access_l(const unsigned char *p, uint64_t len, int mode, const char *why)
{
    uintptr_t lo, hi;
    int i;
    if (g_pub_used == 0 || p == NULL || len == 0u) return;
    lo = (uintptr_t)p;
    hi = (uintptr_t)p + (uintptr_t)len;
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *e = &g_pub[i];
        uintptr_t elo, ehi;
        if (!e->used) continue;
        elo = (uintptr_t)e->mem + e->wlo;
        ehi = (uintptr_t)e->mem + e->whi;
        /* Reading outside the line band needs no read-back: there GPU
           contents and guest bytes are equal, and the later write-back
           writes the same bytes there. A writer that changes something there is
           either announced (mode 1/2 -> written back first, resp. discarded) or
           triggers the handler on the protected page range (write back first, then write).
           If the CPU writes to the target before publishing (during the list), the
           write-back overwrites this, as the earlier synchronous write-back did
           at the end of the list
           - regardless of the line band. */
        if (mode == 0) {
            if (e->dhi <= e->dlo) continue;     /* nothing changed */
            elo = (uintptr_t)e->mem + e->dlo;
            ehi = (uintptr_t)e->mem + e->dhi;
        }
        if (!(lo < ehi && elo < hi)) continue;
        if (mode == 1 && lo <= (uintptr_t)e->mem + e->wlo && (uintptr_t)e->mem + e->whi <= hi)
            pub_drop(e);
        else if (mode == 1 && pub_trim(e, lo, hi))
            continue;
        else
            pub_resolve(e, why);
    }
}

static void pub_resolve_all_l(const char *why)
{
    int i;
    for (i = 0; i < HW_PUB_N && g_pub_used; i++)
        if (g_pub[i].used) pub_resolve(&g_pub[i], why);
}

/* Diagnostics: function name of the access (dbghelp only with HLE_RBTRACE). */
static void rbt_sym(DWORD64 rip, char *out, size_t n)
{
    struct { ULONG SizeOfStruct, TypeIndex; ULONG64 Reserved[2]; ULONG Index, Size;
             ULONG64 ModBase; ULONG Flags; ULONG64 Value, Address; ULONG Register, Scope,
             Tag, NameLen, MaxNameLen; char Name[128]; } si;
    DWORD64 d = 0;
    static int init;
    if (!init) {
        HMODULE h = LoadLibraryA("dbghelp.dll");
        init = 1;
        if (h) {
            HwSymInitFn fi = (HwSymInitFn)(void *)GetProcAddress(h, "SymInitialize");
            char dir[MAX_PATH], *sl;
            g_sym_from = (HwSymFromAddrFn)(void *)GetProcAddress(h, "SymFromAddr");
            GetModuleFileNameA(NULL, dir, MAX_PATH);
            sl = strrchr(dir, 0x5C);
            if (sl) *sl = 0;
            if (fi) fi(GetCurrentProcess(), dir, TRUE);
        }
    }
    memset(&si, 0, sizeof(si));
    si.SizeOfStruct = 88;
    si.MaxNameLen = 127;
    if (g_sym_from && g_sym_from(GetCurrentProcess(), rip, &d, &si))
        snprintf(out, n, "access:%s", si.Name);
    else
        snprintf(out, n, "access:?%llX", (unsigned long long)rip);
}

/* Access violation on a protected page: write back the affected entries,
 * repeat the instruction. Every thread (guest, GX worker,
 * window); hw_lock is recursive. */
static LONG CALLBACK pub_veh(EXCEPTION_POINTERS *ep)
{
    uintptr_t a;
    int i, hit = 0;
    char why[64];
    MEMORY_BASIC_INFORMATION mbi;
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        ep->ExceptionRecord->NumberParameters < 2 || g_gm_base == NULL)
        return EXCEPTION_CONTINUE_SEARCH;
    a = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
    if (a < (uintptr_t)g_gm_base || a >= (uintptr_t)g_gm_base + g_gm_size)
        return EXCEPTION_CONTINUE_SEARCH;
    snprintf(why, sizeof(why), "access");
    hw_lock_enter();
    if (rbt_on()) rbt_sym((DWORD64)ep->ContextRecord->Rip, why, sizeof(why));
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *e = &g_pub[i];
        if (e->used && a >= e->plo && a < e->phi) {
            pub_resolve(e, why);
            hit = 1;
        }
    }
    /* Decision under the lock (nobody publishes anew in between):
       is the page now accessible (another thread has written back the entry
       in the meantime), repeat the instruction; a new
       publication of the same page would then end up here again.
       Otherwise it is no error of our page protection. */
    if (!hit && VirtualQuery((void *)a, &mbi, sizeof(mbi)) == sizeof(mbi) &&
        (mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)) != 0)
        hit = 1;
    hw_lock_leave();
    return hit ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

/* Publish a part of the current target; return the entry id. */
static unsigned long long pub_add(int part, ID3D11Texture2D *stage, ID3D11Texture2D *src)
{
    HwPub *e = NULL;
    int i;
    uint64_t len;
    unsigned char *mem = part ? g_state.depth_mem : g_state.color_mem;
    uint32_t cap = part ? g_state.depth_size : g_state.color_size;
    len = (uint64_t)g_target_w * (uint64_t)g_target_h *
          (part ? depth_bpp(g_state.depth_format) : fmt_bpp(g_state.color_format));
    if (len > cap) len = cap;
    ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)stage, (ID3D11Resource *)src);
    for (i = 0; i < HW_PUB_N; i++)
        if (g_pub[i].used && g_pub[i].kind == 0 && !g_pub[i].trim && g_pub[i].stage == stage &&
            g_pub[i].mem == mem && g_pub[i].part == part) { e = &g_pub[i]; break; }
    if (e == NULL) {
        uintptr_t nplo = (uintptr_t)mem & ~(g_page - 1);
        uintptr_t nphi = ((uintptr_t)mem + (uintptr_t)len + g_page - 1) & ~(g_page - 1);
        int defer0 = g_defer_n, held = 0;
        /* Protect new pages first and count them as occupied for the release below
           (as with MemoryFill): no page becomes readable while
           its new contents are still pending. */
        if (g_gm_alias != NULL && len != 0u && g_defer_n < HW_DEFER_N) {
            pub_prot(nplo, nphi, PAGE_NOACCESS);
            g_defer_lo[g_defer_n] = nplo;
            g_defer_hi[g_defer_n] = nphi;
            g_defer_n++;
            held = 1;
        }
        /* Older entries for the same bytes (other D3D target, e.g. after eviction
           from the target cache): fully covered ones are superseded (nobody has seen them)
           and dropped, cut-into ones are written back first
           - otherwise the table order would decide
           which state ends up last in the guest. */
        for (i = 0; i < HW_PUB_N; i++) {
            HwPub *o = &g_pub[i];
            unsigned char *olo, *ohi;
            if (!o->used) continue;
            olo = o->mem + o->wlo;
            ohi = o->mem + o->whi;
            if (!(olo < mem + len && mem < ohi)) continue;
            if (mem <= olo && ohi <= mem + len) pub_drop(o);
            else pub_resolve(o, "superseded");
        }
        for (i = 0; i < HW_PUB_N; i++)
            if (!g_pub[i].used) { e = &g_pub[i]; break; }
        if (e == NULL) {
            HwPub *old = &g_pub[0];
            for (i = 1; i < HW_PUB_N; i++)
                if (g_pub[i].t_pub < old->t_pub) old = &g_pub[i];
            pub_resolve(old, "table_full");
            e = old;
        }
        if (held) g_defer_n = defer0;
        memset(e, 0, sizeof(*e));
        e->used = 1;
        e->part = part;
        e->id = g_pub_next++;
        e->stage = stage;
        ID3D11Texture2D_AddRef(stage);
        g_pub_used++;
        e->mem = mem;
        e->len = (uint32_t)len;
        e->wlo = 0;
        e->whi = (uint32_t)len;
        if (g_gm_alias != NULL && len != 0u) {
            e->plo = (uintptr_t)mem & ~(g_page - 1);
            e->phi = ((uintptr_t)mem + (uintptr_t)len + g_page - 1) & ~(g_page - 1);
            pub_prot(e->plo, e->phi, PAGE_NOACCESS);
        }
    }
    e->st = g_state;
    e->w = g_target_w;
    e->h = g_target_h;
    e->t_pub = hw_now_us();
    e->ver++;
    /* GPU copy for GPU DisplayTransfer and textures from the target (see
       above): only RGBA8 in whole 8x8 tiles, then color_to_guest writes
       every byte of the part, and the inverse is unique. */
    if (part == 0 && g_state.color_format == 0u && (g_target_w & 7) == 0 &&
        (g_target_h & 7) == 0 && len == (uint64_t)g_target_w * (uint64_t)g_target_h * 4u) {
        if (e->gp != NULL && (e->gp->w != g_target_w || e->gp->h != g_target_h)) {
            e->gp->used = 0;
            e->gp = NULL;
        }
        if (e->gp == NULL) e->gp = pool_get(g_target_w, g_target_h, 0);
        if (e->gp != NULL)
            ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)e->gp->tex,
                                             (ID3D11Resource *)src);
    } else if (e->gp != NULL) {
        e->gp->used = 0;
        e->gp = NULL;
    }
    {
        /* Changed rows -> bytes: row y lies at y' = h-1-y in the
           8-row band (y'/8), bands lie one after another. */
        int y0 = g_dirty_y0 < 0 ? 0 : g_dirty_y0;
        int y1 = g_dirty_y1 > g_target_h - 1 ? g_target_h - 1 : g_dirty_y1;
        if (y0 <= y1) {
            uint64_t band = (uint64_t)g_target_w * 8u *
                            (part ? depth_bpp(g_state.depth_format) : fmt_bpp(g_state.color_format));
            uint64_t b0 = (uint64_t)(g_target_h - 1 - y1) / 8u;
            uint64_t b1 = (uint64_t)(g_target_h - 1 - y0) / 8u;
            uint64_t lo = b0 * band, hi = (b1 + 1u) * band;
            if (hi > e->len) hi = e->len;
            if (lo < hi) {
                if (e->dhi <= e->dlo) { e->dlo = (uint32_t)lo; e->dhi = (uint32_t)hi; }
                else {
                    if (lo < e->dlo) e->dlo = (uint32_t)lo;
                    if (hi > e->dhi) e->dhi = (uint32_t)hi;
                }
            }
        }
    }
    g_pend_id[part] = e->id;
    return e->id;
}

/* ---- GPU DisplayTransfer (follow-up step, see "Publishing") ------ */
static int dt_defer_l(const unsigned char *src, uint64_t ni, const unsigned char *dst,
                      uint64_t no, uint32_t in_size, uint32_t out_size, uint32_t flags)
{
    const uint32_t in_w = in_size & 0xFFFFu, in_h = (in_size >> 16) & 0xFFFFu;
    const uint32_t out_w = out_size & 0xFFFFu, out_h = (out_size >> 16) & 0xFFFFu;
    const uint32_t ib = fb_fmt_bpp((flags >> 8) & 7u), ob = fb_fmt_bpp((flags >> 12) & 7u);
    const uint32_t scaling = (flags >> 24) & 3u;
    HwPub *q = NULL, *e = NULL;
    HwPoolTex *sp;
    const unsigned char *slo = src, *shi = src + ni, *dlo = dst, *dhi = dst + no;
    size_t need;
    int i, n = 0;

    if (!g_ready || g_gm_alias == NULL || g_pub_used == 0) return 0;
    /* Only the tiled -> linear standard case without flip+crop; then the kernel reads
       only [src, src + in_w*in_h*ib) and writes exactly
       [dst, dst + (out_w>>hs)*(out_h>>vs)*ob) (whole tiles, out <= in). */
    if ((flags & (8u | 2u | 0x20u)) != 0u || ((flags & 1u) && (flags & 4u)) || scaling > 2u ||
        ib == 0u || ob == 0u || in_w == 0u || in_h == 0u || out_w == 0u || out_h == 0u ||
        (in_w & 7u) != 0u || (in_h & 7u) != 0u || out_w > in_w || out_h > in_h)
        return 0;
    if (ni != (uint64_t)in_w * in_h * ib || no != (uint64_t)out_w * out_h * ob) return 0;
    /* Source: exactly one live entry overlaps it, and it has changed something there
       (otherwise the guest bytes already match: old path). */
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || !(f->mem + f->wlo < shi && slo < f->mem + f->whi)) continue;
        n++;
        q = f;
    }
    if (n != 1 || q->kind != 0 || q->part != 0 || q->gp == NULL || q->dhi <= q->dlo ||
        !(q->mem + q->dlo < shi && slo < q->mem + q->dhi))
        return 0;
    /* Whole source inside the window (truncated entries: outside it there are
       other bytes than in the GPU copy). */
    if (slo < q->mem + q->wlo || shi > q->mem + q->whi) return 0;
    if (dlo < q->mem + q->len && q->mem < dhi) return 0;          /* target != source */
    need = (size_t)q->w * (size_t)q->h * 4u;
    if (g_dt_cap < need) {
        unsigned char *b = (unsigned char *)realloc(g_dt_buf, need);
        if (b == NULL) return 0;
        g_dt_buf = b;
        g_dt_cap = need;
    }
    /* Target: earlier results there. An identical deferred transfer
       (same target, same registers) is completely overwritten and
       is dropped (only after the protection of the new one, see below); everything else
       first into the guest (as "transfer_dest"). */
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || f == q || !(f->mem + f->wlo < dhi && dlo < f->mem + f->whi)) continue;
        if (f->kind == 1 && !f->trim && f->mem == dst && f->len == no && f->dt_in == in_size &&
            f->dt_out == out_size && f->dt_flags == flags)
            continue;
        pub_resolve(f, "transfer_dest");
    }
    for (i = 0; i < HW_PUB_N; i++)
        if (!g_pub[i].used) { e = &g_pub[i]; break; }
    if (e == NULL) return 0;
    sp = pool_get(q->w, q->h, 1);
    if (sp == NULL) return 0;
    pend_flush();
    ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)sp->tex,
                                     (ID3D11Resource *)q->gp->tex);
    memset(e, 0, sizeof(*e));
    e->used = 1;
    e->kind = 1;
    e->part = 0;
    e->id = g_pub_next++;
    e->ver = 1;
    e->w = q->w;
    e->h = q->h;
    e->mem = (unsigned char *)dst;
    e->len = (uint32_t)no;
    e->wlo = 0;
    e->whi = (uint32_t)no;
    e->stage = sp->tex;
    e->sp = sp;
    e->dt_in = in_size;
    e->dt_out = out_size;
    e->dt_flags = flags;
    e->dt_soff = (uint32_t)(src - q->mem);
    e->dlo = 0;
    e->dhi = (uint32_t)no;
    e->t_pub = hw_now_us();
    g_pub_used++;
    e->plo = (uintptr_t)dst & ~(g_page - 1);
    e->phi = ((uintptr_t)dst + (uintptr_t)no + g_page - 1) & ~(g_page - 1);
    pub_prot(e->plo, e->phi, PAGE_NOACCESS);
    /* Now discard the overtaken identical transfer: its pages are
       covered by the new entry and remain protected (pub_page_covered). */
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (f->used && f != e && f->kind == 1 && !f->trim && f->mem == dst && f->len == no)
            pub_drop(f);
    }
    ID3D11DeviceContext_Flush(g_ctx);
    if (rbt_on()) { g_rb_pub++; g_rb_dt++; rbt_report(); }
    return 1;
}

/* Id of the live deferred transfer with target dst (0 = none). */
static unsigned long long pub_transfer_at(const unsigned char *dst)
{
    int i;
    for (i = 0; i < HW_PUB_N && g_pub_used; i++)
        if (g_pub[i].used && g_pub[i].kind == 1 && !g_pub[i].trim && g_pub[i].mem == dst)
            return g_pub[i].id;
    return 0ull;
}

int hw_display_transfer_defer(const unsigned char *src, uint64_t ni, const unsigned char *dst,
                              uint64_t no, uint32_t in_size, uint32_t out_size, uint32_t flags)
{
    int r;
    if (!g_hw_cs_init) return 0;
    hw_lock_enter();
    r = dt_defer_l(src, ni, dst, no, in_size, out_size, flags);
    hw_lock_leave();
    return r;
}

/* ---- GPU TextureCopy (deferred like the DisplayTransfer above) ----------
 * A TextureCopy out of a pending RGBA8 color result (scene transition: frame
 * copied into a texture, drawn right after) used to read the source back
 * synchronously, i.e. wait for the GPU to finish the frame. Now, as with the
 * DisplayTransfer, the GPU copies the result into the entry's own staging
 * texture (plus a GPU copy for tex_overlay), the destination pages are
 * protected, and the copy itself (gpu_pica_texture_copy_buf on the bytes
 * color_to_guest produces) only runs on the first access to the destination.
 * Textures that sample the destination get the rows from the GPU copy
 * (tex_overlay with the byte remapping ov_pitch/ov_row), without read-back.
 * Bit-identical: the same source bytes and the same kernel as the CPU copy.
 * Exact layouts only: the whole source range (rows and input gaps) lies
 * inside the window of exactly one pending RGBA8 color result in whole 8x8
 * tiles, the destination outside of it. Everything else: synchronous as before. */

/* Bytes a TextureCopy touches from its start on one side: rows of `width`
 * bytes, `gap` bytes in between, no trailing gap. */
static uint64_t tc_span(uint32_t rem, uint32_t width, uint32_t gap)
{
    if (rem == 0u || width == 0u) return 0u;
    if (rem % width != 0u) return (uint64_t)(rem / width) * (width + gap) + rem % width;
    return (uint64_t)(rem / width - 1u) * (width + gap) + width;
}

static int tc_defer_l(const unsigned char *src, const unsigned char *dst, uint32_t size,
                      uint32_t in_w_raw, uint32_t in_gap_raw,
                      uint32_t out_w_raw, uint32_t out_gap_raw)
{
    const uint32_t rem = size & ~0xFu, in_gap = in_gap_raw * 16u, out_gap = out_gap_raw * 16u;
    const uint32_t in_width = (in_gap == 0u) ? rem : in_w_raw * 16u;
    const uint32_t out_width = (out_gap == 0u) ? rem : out_w_raw * 16u;
    uint64_t ni, no;
    const unsigned char *slo, *shi, *dlo, *dhi;
    HwPub *q = NULL, *e = NULL;
    HwPoolTex *sp, *gp;
    size_t need;
    int i, n = 0;

    if (!g_ready || g_gm_alias == NULL || g_pub_used == 0 || rem == 0u || in_width == 0u ||
        out_width == 0u)
        return 0;
    ni = tc_span(rem, in_width, in_gap);
    no = tc_span(rem, out_width, out_gap);
    if (ni > 0xFFFFFFFFull || no > 0xFFFFFFFFull) return 0;
    slo = src; shi = src + ni; dlo = dst; dhi = dst + no;
    /* Source: exactly one live entry overlaps it and has changed something there
       (otherwise the guest bytes already match: old path, no waiting). */
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || !(f->mem + f->wlo < shi && slo < f->mem + f->whi)) continue;
        n++;
        q = f;
    }
    if (n != 1 || q->kind != 0 || q->part != 0 || q->gp == NULL || q->dhi <= q->dlo ||
        !(q->mem + q->dlo < shi && slo < q->mem + q->dhi))
        return 0;
    /* Whole source inside the window (in the GPU copy every byte of the target
       is defined: RGBA8, whole tiles, len = w*h*4), destination outside the target. */
    if (slo < q->mem + q->wlo || shi > q->mem + q->whi) return 0;
    if (dlo < q->mem + q->len && q->mem < dhi) return 0;
    need = (size_t)q->w * (size_t)q->h * 4u;
    if (g_dt_cap < need) {
        unsigned char *b = (unsigned char *)realloc(g_dt_buf, need);
        if (b == NULL) return 0;
        g_dt_buf = b;
        g_dt_cap = need;
    }
    /* Destination: an identical deferred copy (same destination and registers)
       is completely overwritten and dropped after the new one is protected;
       every other earlier result there goes to the guest first. */
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || f == q || !(f->mem + f->wlo < dhi && dlo < f->mem + f->whi)) continue;
        if (f->kind == 2 && !f->trim && f->mem == dst && f->len == (uint32_t)no &&
            f->tc_size == size && f->tc_in_w == in_w_raw && f->tc_in_gap == in_gap_raw &&
            f->tc_out_w == out_w_raw && f->tc_out_gap == out_gap_raw)
            continue;
        pub_resolve(f, "transfer_dest");
    }
    for (i = 0; i < HW_PUB_N; i++)
        if (!g_pub[i].used) { e = &g_pub[i]; break; }
    if (e == NULL) return 0;
    sp = pool_get(q->w, q->h, 1);
    if (sp == NULL) return 0;
    gp = pool_get(q->w, q->h, 0);           /* optional: without it textures read back */
    pend_flush();
    ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)sp->tex,
                                     (ID3D11Resource *)q->gp->tex);
    if (gp != NULL)
        ID3D11DeviceContext_CopyResource(g_ctx, (ID3D11Resource *)gp->tex,
                                         (ID3D11Resource *)q->gp->tex);
    memset(e, 0, sizeof(*e));
    e->used = 1;
    e->kind = 2;
    e->part = 0;
    e->id = g_pub_next++;
    e->ver = 1;
    e->w = q->w;
    e->h = q->h;
    e->mem = (unsigned char *)dst;
    e->len = (uint32_t)no;
    e->wlo = 0;
    e->whi = (uint32_t)no;
    e->stage = sp->tex;
    e->sp = sp;
    e->gp = gp;
    e->dt_soff = (uint32_t)(src - q->mem);
    e->tc_size = size;
    e->tc_in_w = in_w_raw;
    e->tc_in_gap = in_gap_raw;
    e->tc_out_w = out_w_raw;
    e->tc_out_gap = out_gap_raw;
    if (in_gap == 0u) {                     /* contiguous input: linear remapping */
        e->ov_pitch = out_width + out_gap;
        e->ov_row = out_width;
    }
    e->dlo = 0;
    e->dhi = (uint32_t)no;
    e->t_pub = hw_now_us();
    g_pub_used++;
    e->plo = (uintptr_t)dst & ~(g_page - 1);
    e->phi = ((uintptr_t)dst + (uintptr_t)no + g_page - 1) & ~(g_page - 1);
    pub_prot(e->plo, e->phi, PAGE_NOACCESS);
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        int k;
        if (!(f->used && f != e && f->kind == 2 && !f->trim && f->mem == dst &&
              f->len == (uint32_t)no))
            continue;
        /* Textures with rows from the overtaken copy: the guest bytes under
           both are the same (never written), the new copy writes exactly the
           same bytes. So only the rows are recomputed from the new GPU copy
           (overlay state 0 != ver), no full re-decoding as on a discard. */
        for (k = 0; k < HW_TEX_CACHE_N; k++) {
            HwTexSlot *s = &g_texcache[k];
            if (s->valid && s->ov_id == f->id) { s->ov_id = e->id; s->ov_ver = 0; }
        }
        pub_drop(f);
    }
    ID3D11DeviceContext_Flush(g_ctx);
    if (rbt_on()) { g_rb_pub++; g_rb_tc++; rbt_report(); }
    return 1;
}

/* Id of the live deferred TextureCopy with destination dst (0 = none). */
static unsigned long long pub_tcopy_at(const unsigned char *dst)
{
    int i;
    for (i = 0; i < HW_PUB_N && g_pub_used; i++)
        if (g_pub[i].used && g_pub[i].kind == 2 && !g_pub[i].trim && g_pub[i].mem == dst)
            return g_pub[i].id;
    return 0ull;
}

/* Another live result than `own` in [lo, hi)? Its bytes are not in the guest
 * yet (the hash of a record would still see the old ones). */
static int pub_other_in(const unsigned char *lo, const unsigned char *hi,
                        unsigned long long own)
{
    int i;
    for (i = 0; i < HW_PUB_N && g_pub_used; i++) {
        const HwPub *f = &g_pub[i];
        if (f->used && f->id != own && f->mem + f->wlo < hi && lo < f->mem + f->whi) return 1;
    }
    return 0;
}

int hw_texture_copy_defer(const unsigned char *src, const unsigned char *dst, uint32_t size,
                          uint32_t in_w_raw, uint32_t in_gap_raw,
                          uint32_t out_w_raw, uint32_t out_gap_raw)
{
    int r;
    if (!g_hw_cs_init) return 0;
    hw_lock_enter();
    r = tc_defer_l(src, dst, size, in_w_raw, in_gap_raw, out_w_raw, out_gap_raw);
    hw_lock_leave();
    return r;
}

/* ---- Textures from pending targets (follow-up step) -------------------- */
/* Which pending results affect texture t? 0 = none with
 * changed bytes in the range (guest bytes match), 1 = exactly one that
 * tex_overlay can serve (*id/*ver), -1 = read back first. */
static int tex_pub_probe(const HwDrawState *st, const HwTexture *t, unsigned long long *id,
                         unsigned long long *ver)
{
    const unsigned char *lo = st->guest_mem + t->offset, *hi = lo + t->bytes;
    HwPub *q = NULL;
    int i, nc = 0, nx = 0;
    int fmt_ok = g_ov_ps != NULL && t->format <= 1u && t->width != 0u && t->height != 0u &&
                 (t->width & 7u) == 0u && (t->height & 7u) == 0u && t->width <= 4096u;
    for (i = 0; i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || f->dhi <= f->dlo) continue;
        if (!(f->mem + f->dlo < hi && lo < f->mem + f->dhi)) continue;
        if (fmt_ok && f->gp != NULL &&
            ((f->kind == 0 && f->part == 0) || (f->kind == 2 && f->ov_pitch != 0u))) {
            nc++;
            q = f;
        } else {
            nx++;
        }
    }
    if (nc == 0 && nx == 0) return 0;
    if (nc != 1) return -1;
    /* Further results in the range that the GPU cannot deliver (e.g. a
       deferred transfer behind the figure target that the game samples as a
       512x1024 texture): only these go to the guest first. */
    for (i = 0; nx != 0 && i < HW_PUB_N; i++) {
        HwPub *f = &g_pub[i];
        if (!f->used || f == q || f->dhi <= f->dlo) continue;
        if (f->mem + f->dlo < hi && lo < f->mem + f->dhi) pub_resolve(f, "texture");
    }
    *id = q->id;
    *ver = q->ver;
    return 1;
}

static ID3D11Buffer *g_ov_raw;
static ID3D11ShaderResourceView *g_ov_raw_srv;
static uint32_t g_ov_raw_cap;
static ID3D11Texture2D *g_ov_tmp;
static ID3D11RenderTargetView *g_ov_tmp_rtv;
static int g_ov_tmp_w, g_ov_tmp_h;

static void ov_release(void)
{
    if (g_ov_raw_srv) { ID3D11ShaderResourceView_Release(g_ov_raw_srv); g_ov_raw_srv = NULL; }
    if (g_ov_raw) { ID3D11Buffer_Release(g_ov_raw); g_ov_raw = NULL; }
    if (g_ov_tmp_rtv) { ID3D11RenderTargetView_Release(g_ov_tmp_rtv); g_ov_tmp_rtv = NULL; }
    if (g_ov_tmp) { ID3D11Texture2D_Release(g_ov_tmp); g_ov_tmp = NULL; }
    g_ov_raw_cap = 0;
    g_ov_tmp_w = g_ov_tmp_h = 0;
}

/* Tile rows of texture t that overlap result id, recomputed on the GPU
 * (OvPS): per texel byte from the GPU copy of the target or from the
 * guest bytes (uraw), decoded like hw_tex_decode_rows. Before that,
 * texslot_upload loaded the whole image from the (old) guest bytes. */
static int tex_overlay(HwTexSlot *s, const HwDrawState *st, const HwTexture *t,
                       unsigned long long id)
{
    HwPub *q = NULL;
    const unsigned char *tex = st->guest_mem + t->offset, *a, *b;
    uint32_t bpp = t->format == 0u ? 4u : 3u;
    uint32_t th = t->height / 8u, strip = (t->width / 8u) * 64u * bpp, r0, r1, rows, nbytes;
    uint32_t u[12];
    D3D11_BOX box;
    int i;
    for (i = 0; i < HW_PUB_N; i++)
        if (g_pub[i].used && g_pub[i].id == id) { q = &g_pub[i]; break; }
    if (q == NULL || q->gp == NULL || g_ov_ps == NULL || s->tex == NULL) return 0;
    if (q->kind == 2 && q->ov_pitch == 0u) return 0;
    a = q->mem + q->wlo > tex ? q->mem + q->wlo : tex;
    b = q->mem + q->whi < tex + (size_t)th * strip ? q->mem + q->whi : tex + (size_t)th * strip;
    if (b <= a) return 1;                         /* nothing in the image */
    r0 = (uint32_t)((size_t)(a - tex) / strip);
    r1 = (uint32_t)(((size_t)(b - tex) + strip - 1u) / strip);
    if (r1 > th) r1 = th;
    rows = r1 - r0;
    nbytes = rows * strip;
    if (g_ov_raw_cap < ((nbytes + 3u) & ~3u)) {
        D3D11_BUFFER_DESC bd;
        D3D11_SHADER_RESOURCE_VIEW_DESC sv;
        uint32_t cap = ((nbytes + 3u) & ~3u) + 65536u;
        if (g_ov_raw_srv) { ID3D11ShaderResourceView_Release(g_ov_raw_srv); g_ov_raw_srv = NULL; }
        if (g_ov_raw) { ID3D11Buffer_Release(g_ov_raw); g_ov_raw = NULL; }
        g_ov_raw_cap = 0;
        memset(&bd, 0, sizeof(bd));
        bd.ByteWidth = cap;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        if (FAILED(ID3D11Device_CreateBuffer(g_dev, &bd, NULL, &g_ov_raw))) { g_ov_raw = NULL; return 0; }
        memset(&sv, 0, sizeof(sv));
        sv.Format = DXGI_FORMAT_R32_TYPELESS;
        sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        sv.BufferEx.FirstElement = 0;
        sv.BufferEx.NumElements = cap / 4u;
        sv.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        if (FAILED(ID3D11Device_CreateShaderResourceView(g_dev, (ID3D11Resource *)g_ov_raw, &sv,
                                                         &g_ov_raw_srv))) {
            g_ov_raw_srv = NULL;
            return 0;
        }
        g_ov_raw_cap = cap;
    }
    if (g_ov_tmp_w < (int)t->width || g_ov_tmp_h < (int)(rows * 8u)) {
        int w = g_ov_tmp_w > (int)t->width ? g_ov_tmp_w : (int)t->width;
        int h = g_ov_tmp_h > (int)(rows * 8u) ? g_ov_tmp_h : (int)(rows * 8u);
        if (g_ov_tmp_rtv) { ID3D11RenderTargetView_Release(g_ov_tmp_rtv); g_ov_tmp_rtv = NULL; }
        if (g_ov_tmp) { ID3D11Texture2D_Release(g_ov_tmp); g_ov_tmp = NULL; }
        g_ov_tmp_w = g_ov_tmp_h = 0;
        if (!tex_rt_srv(w, h, &g_ov_tmp, &g_ov_tmp_rtv, NULL)) return 0;
        g_ov_tmp_w = w;
        g_ov_tmp_h = h;
    }
    /* Guest bytes of the rows (in the result range old, there the shader
       reads from the copy); length to whole words: remainder stays unused. */
    box.left = 0; box.right = nbytes & ~3u; box.top = 0; box.bottom = 1; box.front = 0; box.back = 1;
    if (box.right != 0u)
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_ov_raw, 0, &box,
                                              gv(tex + (size_t)r0 * strip), 0, 0);
    if ((nbytes & 3u) != 0u) {
        unsigned char tail[4] = {0, 0, 0, 0};
        memcpy(tail, gv(tex + (size_t)r0 * strip + (nbytes & ~3u)), nbytes & 3u);
        box.left = nbytes & ~3u; box.right = box.left + 4u;
        ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)g_ov_raw, 0, &box,
                                              tail, 0, 0);
    }
    memset(u, 0, sizeof(u));
    u[0] = t->width;
    u[1] = t->format;
    u[2] = bpp;
    u[3] = (uint32_t)(int32_t)((tex + (size_t)r0 * strip) - q->mem);
    u[4] = q->whi;                       /* window [wlo, whi) from mem */
    u[5] = (uint32_t)q->w;               /* kind 2: the source target */
    u[6] = (uint32_t)q->h;
    u[7] = q->wlo;
    if (q->kind == 2) {                  /* destination byte -> source byte (u2) */
        u[8] = q->ov_pitch;
        u[9] = q->ov_row;
        u[10] = q->dt_soff;
    }
    ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &g_ov_tmp_rtv, NULL);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &q->gp->srv);
    ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1, &g_ov_raw_srv);
    util_pass_n((int)t->width, (int)(rows * 8u), g_ov_ps, u, 12);
    {
        ID3D11ShaderResourceView *null1 = NULL;
        ID3D11DeviceContext_PSSetShaderResources(g_ctx, 3, 1, &null1);
    }
    util_unbind();
    box.left = 0; box.right = t->width; box.top = 0; box.bottom = rows * 8u;
    box.front = 0; box.back = 1;
    ID3D11DeviceContext_CopySubresourceRegion(g_ctx, (ID3D11Resource *)s->tex, 0, 0, r0 * 8u, 0,
                                              (ID3D11Resource *)g_ov_tmp, 0, &box);
    if (rbt_on()) g_rb_ov++;
    return 1;
}

/* Make results of the current target visible to the guest (see above). Without
 * secondary view: write back immediately. Return 1 if something was pending. */
static int hw_publish_l(void)
{
    unsigned long long cid = 0, did = 0;
    int i;
    if (!g_ready || !g_have_state) return 0;
    if (!g_rendered) return 0;
    if (!g_color_tex || !g_color_stage || g_target_w <= 0 || g_target_h <= 0)
        return 0;
    pend_flush();
    if (g_state.color_mem != NULL) cid = pub_add(0, g_color_stage, g_color_tex);
    /* Depth/stencil only if in this target since the last
       publication depth or stencil was actually written. This
       avoids lossy D24 detours via D32_FLOAT. */
    if (g_depth_dirty && g_state.depth_mem != NULL &&
        g_depth_dsv_tex != NULL && g_depth_stage != NULL) {
        did = pub_add(1, g_depth_stage, g_depth_dsv_tex);
        g_depth_writes++;
    }
    surf_after_publish(cid, did);
    g_dirty_y0 = 0x7FFFFFFF;
    g_dirty_y1 = -1;
    g_flushes++;
    g_rendered = 0;
    g_depth_dirty = 0;
    g_guest_dirty = 0;
    /* Render-to-texture: the guest buffer is (on read) new texture content. */
    gpu_pica_bump_tex_generation();
    if (rbt_on()) { g_rb_pub++; rbt_report(); }
    if (g_gm_alias == NULL) {
        for (i = 0; i < HW_PUB_N; i++)
            if (g_pub[i].used && (g_pub[i].id == cid || g_pub[i].id == did))
                pub_resolve(&g_pub[i], "immediate");
    } else {
        /* Hand copies to the GPU immediately. */
        ID3D11DeviceContext_Flush(g_ctx);
    }
    return 1;
}

/* Earlier synchronous sequence (self-tests, gpu_pica_flush_guest):
 * publish and immediately write back the current target. */
static int hw_flush_to_guest_l(void)
{
    int r = hw_publish_l(), i;
    for (i = 0; i < HW_PUB_N; i++)
        if (g_pub[i].used && (g_pub[i].id == g_pend_id[0] || g_pub[i].id == g_pend_id[1]))
            pub_resolve(&g_pub[i], "flush");
    return r;
}

static void pub_release_all(void)
{
    int i;
    for (i = 0; i < HW_PUB_N; i++) {
        if (!g_pub[i].used) continue;
        pub_unprotect(&g_pub[i]);
        pub_free(&g_pub[i]);
    }
    g_pend_id[0] = g_pend_id[1] = 0;
}

static void hw_list_begin_l(void) {
    /* New command list: each bound texture is checked at most once via
       a byte hash against the guest memory (CPU write accesses). */
    g_list_serial++;
    g_batch_ok = 0;
    g_dg_lists++;
    /* Diagnostics (HLE_HW_STATE/HLE_GTIME): upload and decode rate. */
    if (tex_diag_on()) {
        static unsigned long long t0, up0, dec0, start;
        static unsigned long long d0, f0, l0, fl0, wt0, bg0, tr0, hs0, b0, ov0, tk0, lw0;
        unsigned long long now = hw_now_us();
        if (start == 0ull) start = now;
        if (t0 == 0ull) { t0 = now; up0 = 0ull; dec0 = 0ull; }
        if (now - t0 >= 5000000ull && now > t0) {
            double sec = (double)(now - t0) / 1000000.0;
            printf("[texcache] t=%.1fs uploads=%llu (%.1f/s) key=%llu hash=%llu partial=%llu "
                   "decode_ms=%llu (%.1f%%) tcopy=%llu/%llu\n", (double)(now - start) / 1000000.0,
                   g_tex_uploads - up0, (double)(g_tex_uploads - up0) / sec,
                   g_tex_upload_key, g_tex_upload_hash, g_tex_partial,
                   (g_tex_upload_us - dec0) / 1000ull,
                   100.0 * (double)(g_tex_upload_us - dec0) / 1000000.0 / sec,
                   g_tcopy_made, g_tcopy_used);
            fflush(stdout);
            printf("[hwtime] lists=%llu draws=%llu batches=%llu flushes=%llu flush_ms=%llu "
                   "(waits %llu) begin_ms=%llu tri_ms=%llu hash_ms=%llu ovl=%llu/%llu "
                   "lock_ms=%llu target_load=%llu/%llums kept=%llu\n",
                   g_dg_lists - l0, g_draws - d0, g_batches - b0, g_flushes - f0,
                   (g_dg_flush_us - fl0) / 1000ull, (g_dg_wait_us - wt0) / 1000ull,
                   (g_dg_begin_us - bg0) / 1000ull, (g_dg_tri_us - tr0) / 1000ull,
                   (g_dg_hash_us - hs0) / 1000ull, g_dg_ovl - ov0, g_dg_trk - tk0,
                   ((unsigned long long)g_lock_wait_us - lw0) / 1000ull,
                   g_dg_loads, g_dg_load_us / 1000ull, g_tgt_kept);
            g_dg_loads = 0; g_dg_load_us = 0; g_tgt_kept = 0;
            lw0 = (unsigned long long)g_lock_wait_us;
            fflush(stdout);
            l0 = g_dg_lists; d0 = g_draws; f0 = g_flushes; fl0 = g_dg_flush_us;
            wt0 = g_dg_wait_us; bg0 = g_dg_begin_us; tr0 = g_dg_tri_us;
            hs0 = g_dg_hash_us; b0 = g_batches; ov0 = g_dg_ovl; tk0 = g_dg_trk;
            t0 = now; up0 = g_tex_uploads; dec0 = g_tex_upload_us;
        }
    }
    if (!g_ready || !g_have_state) return;
    /* Publish pending results first (if a caller reached the
     * start of a list without its end); afterwards the guest (resp.
     * the published result) is the valid state. A part not yet read
     * back is protected and thus unchanged: no
     * comparison (it would request the bytes first). */
    if (g_rendered && !g_guest_dirty) hw_publish_l();
    if (rbt_on()) rbt_report();
    if (g_sh_valid) {
        if (!pub_live(g_pend_id[0])) pub_access_l(g_state.color_mem, g_sh_color_len, 0, "list");
        if (!pub_live(g_pend_id[1])) pub_access_l(g_state.depth_mem, g_sh_depth_len, 0, "list");
    }
    if (!g_sh_valid ||
        (!pub_live(g_pend_id[0]) && g_sh_color_len != 0u && g_state.color_mem != NULL &&
         memcmp(gv(g_state.color_mem), g_sh_color, g_sh_color_len) != 0) ||
        (!pub_live(g_pend_id[1]) && g_sh_depth_len != 0u && g_state.depth_mem != NULL &&
         memcmp(gv(g_state.depth_mem), g_sh_depth, g_sh_depth_len) != 0)) {
        /* The guest CPU changed the target between two lists (or there is
         * no valid shadow copy): discard the target conservatively,
         * the next draw reloads it from the guest. */
        g_have_state = 0;
        g_rendered = 0;
        g_guest_dirty = 0;
        shadow_invalidate();
        g_pend_id[0] = g_pend_id[1] = 0;
        g_sync_reloads++;
    } else {
        g_sync_kept++;
    }
}

/* ---- Public entry points under the context lock (M17) ------------- */
int hw_begin_draw(const HwDrawState *st)
{ int r; hw_lock_enter(); r = hw_begin_draw_l(st); hw_lock_leave(); return r; }
int hw_triangles(const HwVertex *v, int n)
{ int r; hw_lock_enter(); r = hw_triangles_l(v, n); hw_lock_leave(); return r; }
int hw_flush_to_guest(void)
{ int r; hw_lock_enter(); r = hw_flush_to_guest_l(); hw_lock_leave(); return r; }
void hw_list_begin(void) { hw_lock_enter(); hw_list_begin_l(); hw_lock_leave(); }
void hw_invalidate_guest(void) { hw_lock_enter(); hw_invalidate_guest_l(); hw_lock_leave(); }
void hw_invalidate_textures(void) { hw_lock_enter(); hw_invalidate_textures_l(); hw_lock_leave(); }
void hw_invalidate_texture_range(uint32_t offset, uint32_t bytes)
{ hw_lock_enter(); hw_invalidate_texture_range_l(offset, bytes); hw_lock_leave(); }
void hw_sync_guest(void) { hw_lock_enter(); hw_sync_guest_l(); hw_lock_leave(); }
int hw_publish(void) { int r; hw_lock_enter(); r = hw_publish_l(); hw_lock_leave(); return r; }
/* MemoryFill: like hw_guest_access(p, len, 1, why), but the lock stays
 * held and discarded pages remain protected until the caller has written the
 * fill via the returned pointer and
 * hw_guest_access_done() call. Guest accesses in the meantime wait in the
 * handler for the lock and afterwards see the fill bytes, never the state
 * from before the rendering. */
unsigned char *hw_guest_fill_begin(const unsigned char *p, uint64_t len, const char *why)
{
    if (!g_hw_cs_init) return (unsigned char *)p;
    hw_lock_enter();
    g_defer_on = 1;
    pub_access_l(p, len, 1, why ? why : "fill");
    g_defer_on = 0;
    return gv(p);
}
void hw_guest_access_done(void)
{
    int i, n;
    if (!g_hw_cs_init) return;
    n = g_defer_n;
    g_defer_n = 0;          /* no longer count own ranges as occupied */
    for (i = 0; i < n; i++) pub_unprotect_range(g_defer_lo[i], g_defer_hi[i], NULL);
    hw_lock_leave();
}
void hw_release_target(void) { hw_lock_enter(); hw_release_target_l(); hw_lock_leave(); }
unsigned char *hw_guest_access(const unsigned char *p, uint64_t len, int mode, const char *why)
{
    unsigned char *r;
    if (!g_hw_cs_init) return (unsigned char *)p;
    hw_lock_enter();
    pub_access_l(p, len, mode, why ? why : "extern");
    r = gv(p);
    hw_lock_leave();
    return r;
}
/* Secondary view of the guest memory (main.c): base and alias point to
 * the same pages. Only then is publishing asynchronous. */
void hw_set_guest_alias(unsigned char *base, unsigned char *alias, size_t size)
{
    SYSTEM_INFO si;
    if (InterlockedCompareExchange(&g_hw_cs_init, 2, 0) == 0) {
        InitializeCriticalSection(&g_hw_cs);
        g_hw_cs_init = 1;
    }
    hw_lock_enter();
    GetSystemInfo(&si);
    if (si.dwPageSize != 0u) g_page = si.dwPageSize;
    g_gm_base = base;
    g_gm_alias = alias;
    g_gm_size = size;
    if (alias != NULL && g_pub_veh == NULL)
        g_pub_veh = AddVectoredExceptionHandler(1, pub_veh);
    hw_lock_leave();
}

/* Compile HLSL source (d3dcompiler is only loaded with the HW renderer);
 * return ID3DBlob* or NULL. For runtime/gpu/hw_present.c. */
void *hw_compile_shader(const char *src, const char *entry, const char *profile)
{
    ID3DBlob *b = NULL, *err = NULL;
    if (!g_pfn_d3d_compile) return NULL;
    if (FAILED(g_pfn_d3d_compile(src, strlen(src), "hw", NULL, NULL, entry, profile, 0, 0,
                                 &b, &err))) {
        if (err) {
            fprintf(stderr, "[hw] %s: %s\n", entry, (char *)ID3D10Blob_GetBufferPointer(err));
            ID3D10Blob_Release(err);
        }
        return NULL;
    }
    return b;
}
