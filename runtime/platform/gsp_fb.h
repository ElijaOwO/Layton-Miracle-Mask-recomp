/* GSP framebuffer registers according to Azahar.
 *
 * Reference: tools/azahar/src/video_core/gpu.cpp (GPU::SetBufferSwap),
 * tools/azahar/src/video_core/pica/regs_external.h (FramebufferConfig),
 * tools/azahar/src/core/hle/service/gsp/gsp_gpu.h (FrameBufferInfo).
 *
 * SetBufferSwap writes only register state: address_left1/2 are filled separately
 * according to info.active_fb, active_fb takes over info.shown_fb, plus
 * stride and the lower 16 bits of the format word. What the display reads is
 * address_left1 or address_left2 depending on active_fb. The switch takes effect
 * only at the next VBlank, when the display adopts the state.
 *
 * This file is pure state logic without runtime dependencies, so that
 * tests/framebuffer_selftest.c can check it without HLE/CPU.
 */
#ifndef GSP_FB_H
#define GSP_FB_H

#include <stdint.h>

/* GSP-FrameBufferInfo (3dbrew "Framebuffer Info"):
 *   +0x00 active_fb   (0 = ...1, 1 = ...2)
 *   +0x04 address_left
 *   +0x08 address_right
 *   +0x0C stride       (bytes between two columns)
 *   +0x10 format       (bits 0..2 pixel format, 0x70/0x20 = 3D top)
 *   +0x14 shown_fb     (becomes GPU register active_fb)
 */
#define GSP_FB_FORMAT_PIXEL_MASK  0x7u
#define GSP_FB_FORMAT_STEREO_MASK 0x70u
#define GSP_FB_FORMAT_STEREO_3D   0x20u

typedef struct {
    uint32_t address_left1;   /* buffer "...1" (info.active_fb == 0) */
    uint32_t address_left2;   /* buffer "...2" (info.active_fb == 1) */
    uint32_t address_right1;  /* right eye, top screen/3D only */
    uint32_t address_right2;
    uint32_t stride;          /* bytes between two columns */
    uint32_t format;          /* lower 16 bits of the GSP format word */
    uint32_t active_fb;       /* 0 = ...1, 1 = ...2 (GPU register) */
} GspFbRegs;

/* Start values as in Azahar PicaCore::InitializeRegs (nn::gx::Initialize),
 * only with the VRAM addresses of this port (Azahar uses 0x181Exxxx). */
static inline void gsp_fb_regs_reset(GspFbRegs *r, uint32_t left1, uint32_t left2,
                                     uint32_t stride, uint32_t format) {
    r->address_left1 = left1;
    r->address_left2 = left2;
    r->address_right1 = left1;
    r->address_right2 = left2;
    r->stride = stride;
    r->format = format & 0xFFFFu;
    r->active_fb = 0;
}

/* Applies a FrameBufferInfo to the registers (GPU::SetBufferSwap).
 * screen 0 = top: in 3D mode ((format & 0x70) == 0x20) and with
 * address_right != 0 the right eye is tracked separately, otherwise it points
 * to the same buffer as the left one. screen 1 (bottom) has no right eye.
 * An address of 0 means "not set" and is ignored. */
static inline void gsp_fb_regs_apply(GspFbRegs *r, int screen,
                                     uint32_t info_active_fb,
                                     uint32_t address_left, uint32_t address_right,
                                     uint32_t stride, uint32_t format,
                                     uint32_t shown_fb) {
    if (address_left == 0u) {
        return;
    }
    if (screen == 0) {
        uint32_t right = address_left;
        if ((format & GSP_FB_FORMAT_STEREO_MASK) == GSP_FB_FORMAT_STEREO_3D &&
            address_right != 0u) {
            right = address_right;
        }
        if (info_active_fb == 0u) {
            r->address_right1 = right;
        } else {
            r->address_right2 = right;
        }
    }
    if (info_active_fb == 0u) {
        r->address_left1 = address_left;
    } else {
        r->address_left2 = address_left;
    }
    r->stride = stride;
    r->format = format & 0xFFFFu;
    r->active_fb = shown_fb & 0xFFu;
}

static inline uint32_t gsp_fb_regs_visible_left(const GspFbRegs *r) {
    return (r->active_fb == 0u) ? r->address_left1 : r->address_left2;
}

static inline uint32_t gsp_fb_regs_visible_right(const GspFbRegs *r) {
    return (r->active_fb == 0u) ? r->address_right1 : r->address_right2;
}

/* State adopted by the display at VBlank. The display reads it,
 * while the game makes further SetBufferSwap calls; this way the image switches
 * exactly at VBlank. */
typedef struct {
    int valid;          /* 0 = no buffer set */
    uint32_t address;   /* visible buffer (active_fb) */
    uint32_t stride;    /* bytes between two columns */
    uint32_t format;    /* GSP format word, bits 0..2 pixel format */
} GspFbLatched;

static inline void gsp_fb_latch(const GspFbRegs *r, GspFbLatched *out) {
    uint32_t addr = gsp_fb_regs_visible_left(r);
    if (addr == 0u) {
        out->valid = 0;
        return;
    }
    out->valid = 1;
    out->address = addr;
    out->stride = r->stride;
    out->format = r->format;
}

#endif
