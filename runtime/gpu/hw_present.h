#ifndef HW_PRESENT_H
#define HW_PRESENT_H

#include <stddef.h>
#include <stdint.h>

/* Image output of the hardware renderer (M17): DXGI swapchain per window.
 *
 * Per host frame, hwp_frame builds a canvas at internal resolution
 * (canvas size x hw_scale()) on the GPU: screens whose
 * framebuffer comes from a GPU DisplayTransfer (hw_display_lookup),
 * come directly from the display surface; all others from the CPU image,
 * which main.c decodes from guest memory anyway (identical to the
 * software path). hwp_present draws a section of the canvas
 * aspect-ratio-correct into the window.
 *
 * If the content of a framebuffer is still pending on the GPU (deferred
 * DisplayTransfer, hw_display_transfer_defer), main.c does not decode it
 * (that would force a readback); it then comes only from the
 * display surface.
 *
 * Display only: reads guest memory, never writes it. Screenshots
 * (--shot) remain the native CPU image; hwp_save_bmp additionally writes
 * the canvas at internal resolution (diagnostics --shot-scaled). */

typedef struct {
    int valid;
    uint32_t address;   /* Guest address (offset in mem) */
    uint32_t stride;    /* Bytes per column, 0 = rows * bpp */
    uint32_t format;    /* GSP format word */
    int dx, dy;         /* Position in the canvas (native pixels) */
    int columns, rows;  /* Width x height of the screen */
} HwpScreen;

int hwp_init(int canvas_w, int canvas_h);   /* after hw_init; 1 = active */
int hwp_active(void);
void hwp_shutdown(void);

/* Build the canvas for this frame; rgb = native CPU image (RGB24,
 * canvas_w x canvas_h), mem = guest memory. need_gpu (bit i = screen i):
 * Screens that are missing from the CPU image because they come from a GPU surface with
 * pending guest bytes (hw_display_pending). If no surface remains for
 * one of them, hwp_frame draws nothing and returns
 * its bit (the caller decodes it and calls again); otherwise 0. */
int hwp_frame(const unsigned char *mem, size_t mem_size, const HwpScreen scr[2],
              const uint8_t *rgb, int need_gpu);

/* Section (src_*, native canvas pixels) drawn into the rectangle dst_* of the
 * window hwnd (client size cw x ch), rest black, optionally
 * status lines (GDI), then Present. Return 0 = not possible (the
 * caller then draws via GDI). */
int hwp_present(void *hwnd, int cw, int ch, int dst_x, int dst_y, int dst_w, int dst_h,
                int src_x, int src_y, int src_w, int src_h,
                const char *const *lines, int nlines);

/* Release a window's swapchain (before DestroyWindow). */
void hwp_detach(void *hwnd);

/* Canvas at internal resolution as 24-bit BMP. */
int hwp_save_bmp(const char *path);

/* Diagnostics: screens from the GPU display surface / from the CPU image. */
void hwp_stats(unsigned long long *gpu_screens, unsigned long long *cpu_screens);

#endif
