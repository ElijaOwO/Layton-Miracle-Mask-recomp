#ifndef GPU_H
#define GPU_H

#include <stddef.h>
#include <stdint.h>
#include "arm_cpu.h"

void gpu_set_fb(uint32_t addr);
uint32_t gpu_get_fb(void);
void gpu_set_fb_size(uint32_t addr, int w, int h);
int gpu_get_fb_width(void);
int gpu_get_fb_height(void);

/* The engine's real PICA200 command list: pairs (value, header) with
   cmd_id/mask/extra/group as in Azahar pica_core.cpp. addr is a
   physical PICA address (GSP submits converted beforehand with gpu_pica_virt_to_phys
   ); return value = number of register writes processed. */
int gpu_run_pica_list(ArmCpu *c, uint32_t addr, uint32_t size);
void gpu_pica_reset(void);

/* Renderer selection (command line --renderer hw|soft, default since M17 hw):
 * 1 = rasterization and fragment pipeline on D3D11, 0 = software-
 * rasterizer (reference; active without gpu_pica_set_render_hw(1), e.g. in the
 * self-tests). */
int gpu_pica_set_render_hw(int on);
int gpu_pica_render_hw(void);

/* Physical -> guest linear memory (Azahar MemorySystem):
   VRAM 0x18000000..0x185FFFFF -> 0x1F000000.., FCRAM 0x20000000.. ->
   linear heap 0x14000000... Addresses that are already virtual/linear remain
   unchanged (the port has no MMU/page table). */
uint32_t gpu_pica_phys_to_guest(uint32_t paddr);
/* Inverse for GSP submits: linear heap/VRAM virtual address -> physical. */
uint32_t gpu_pica_virt_to_phys(uint32_t vaddr);

/* P3D interrupt from the command stream (register 0x010 Finalize). */
void gpu_pica_set_irq_handler(void (*fn)(int id));

/* For diagnostics/tests only: most recently written register content. */
uint32_t gpu_pica_reg(uint32_t id);

/* GPU MMIO register field for gsp::Gpu WriteHWRegs/WriteHWRegsWithMask/
 * WriteHWRegRepeat/ReadHWRegs (Azahar VideoCore::GPU ReadReg/WriteReg).
 * addr is the GPU virtual address (0x1EF00000 range); writing stores
 * the value, trigger bits start MemoryFill/DisplayTransfer/command list. */
void gpu_gsp_write_reg(ArmCpu *c, uint32_t addr, uint32_t value);
void gpu_gsp_write_reg_masked(ArmCpu *c, uint32_t addr, uint32_t value,
                              uint32_t mask);
uint32_t gpu_gsp_read_reg(ArmCpu *c, uint32_t addr);
/* GSP 0x000B SetLcdForceBlack -> Azahar GPU::SetColorFill:
 * color_fill_top/bottom of both screens (is_enabled = bit 24). */
void gpu_gsp_set_lcd_color_fill(ArmCpu *c, int enable_black);

/* GX commands 0x01..0x04 from the GSP shared-memory command buffer
 * (Azahar GPU::Execute): write registers, execute the operation and
 * report the interrupts PSC0/PSC1/PPF/P3D via the IRQ handler. */
int gpu_gsp_submit_cmdlist_cmd(ArmCpu *c, uint32_t paddr, uint32_t size);
void gpu_gsp_memory_fill_cmd(ArmCpu *c, const uint32_t *w);
void gpu_gsp_display_transfer_cmd(ArmCpu *c, const uint32_t *w);
void gpu_gsp_texture_copy_cmd(ArmCpu *c, const uint32_t *w);
/* DisplayTransfer (Azahar SwBlitter::DisplayTransfer) from buffer s (s_avail
 * bytes from the source start) to d (d_avail bytes from the destination start,
 * already shifted for Flip+Crop). Same core as the GX transfer; the HW renderer
 * uses it to resolve deferred transfers from the GPU copy of the source. */
void gpu_pica_display_transfer_buf(const uint8_t *s, uint64_t s_avail, uint8_t *d,
                                   uint64_t d_avail, uint32_t in_size, uint32_t out_size,
                                   uint32_t flags);
/* TextureCopy (Azahar SwBlitter::TextureCopy) from buffer s to d (s_avail/d_avail
 * bytes available from the starts); size and widths/gaps as registers
 * 0x308..0x30A (16-byte units). Same core as the GX TextureCopy; the HW renderer
 * uses it to resolve deferred copies from the GPU copy of the source. */
void gpu_pica_texture_copy_buf(const uint8_t *s, uint64_t s_avail, uint8_t *d, uint64_t d_avail,
                               uint32_t size, uint32_t in_w_raw, uint32_t in_gap_raw,
                               uint32_t out_w_raw, uint32_t out_gap_raw);

/* Vertex shader state (tests/diagnostics): float uniform idx/comp, whether a
   program is uploaded, and the last processed vertex after
   output mapping (POSITION/COLOR/TEXCOORD0). */
float gpu_pica_vs_uniform(int index, int comp);
int gpu_pica_vs_active(void);
int gpu_pica_last_vertex(float *pos, float *color, float *uv);

/* Set the texture state for texture unit 0 from the engine texture object. */
int gpu_pica_texture_bound(void);

/* Guest memory was written outside the PICA list (Y2R,
 * DisplayTransfer, TextureCopy, MemoryFill): reload the hardware target. */
void gpu_pica_invalidate_guest(void);
void gpu_pica_invalidate_tex_range(uint32_t offset, uint32_t bytes);
void gpu_pica_texture_stats(unsigned long long *uploads, unsigned long long *decode_us);
/* Write pending hardware results into guest VRAM (before a
 * guest write operation, or at the end of a command list). */
void gpu_pica_flush_guest(void);
/* Work package 10 (runtime/gpu/hw_d3d11.c "Publish"): the
 * caller immediately accesses guest bytes [p, p+len) (host pointer into the
 * guest memory). GPU results there that have not been read back yet are written
 * first (mode 0 read, mode 2 partial write), or discarded on a full overwrite
 * (mode 1). Required for kernel-mode accesses (ReadFile/WriteFile into the
 * guest memory) that do not trigger a page-protection fault. why: diagnostics.
 * Return value: pointer through which the caller accesses it (secondary view). */
unsigned char *gpu_pica_guest_access(const unsigned char *p, uint32_t len, int mode,
                                     const char *why);
/* Secondary view of guest memory (the same pages under alias). */
void gpu_pica_set_guest_alias(unsigned char *base, unsigned char *alias, size_t size);
/* Increase the texture generation (render-to-texture: an HW or SW draw has
 * changed the color target in guest memory). */
void gpu_pica_bump_tex_generation(void);

/* Software texel decoder (all PICA formats incl. ETC1/ETC1A4) for the
   hardware path: size of an 8x8 tile in bytes and one texel of a
   tile (x,y = 0..7 within the tile, output RGBA8). */
uint32_t gpu_pica_tex_tile_size(uint32_t fmt);
void gpu_pica_decode_texel(const uint8_t *tile, uint32_t fmt, uint32_t x,
                           uint32_t y, uint8_t out[4]);

/* Generation of the guest texture memory: increased with every new
   command list and on MemoryFill/DisplayTransfer/TextureCopy. A texture
   cache may only keep reusing its contents while the generation is unchanged. */
uint32_t gpu_pica_tex_generation(void);

/* Counters for completed PICA command lists (engine submits) and
   actually executed draws. The screenshot waits for this instead of
   relying on a frame timing (determinism). */
unsigned long long gpu_pica_list_count(void);
unsigned long long gpu_pica_draw_count(void);
/* Diagnostics (HLE_GTIME): work volume of the software rasterizer. */
void gpu_pica_work_stats(unsigned long long *frag, unsigned long long *tex,
                         unsigned long long *lit, unsigned long long *fb);

/* Parallel rasterization of large triangles: create n worker threads or
 * disable them (0 = serial, for comparison measurements). The result is
 * pixel-identical; only the runtime changes. */
void gpu_pica_set_raster_threads(int n);
/* Diagnostics: number of parallel/serial triangles and pixel rows. */
void gpu_pica_par_stats(unsigned long long *pc, unsigned long long *sc,
                        unsigned long long *pr, unsigned long long *sr);

#endif
