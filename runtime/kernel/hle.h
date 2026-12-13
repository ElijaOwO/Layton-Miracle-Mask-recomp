/* HLE layer: SVCs, IPC and 3DS services for the recompiled code. */
#ifndef HLE_H
#define HLE_H

#include <stdint.h>

#include "arm_cpu.h"
#include "gsp_fb.h"
#include "hid_ring.h"

void hle_init(ArmCpu *c, const char *romfs_dir);
/* Host directory of the save data (default "out/savedata"); call before hle_init
   Host path only, no guest state (main.c: --savedata). */
void hle_set_savedata_dir(const char *dir);
/* Mods on/off and root directory; before hle_init. */
void hle_set_mods(int enabled, const char *dir);
/* The guest lock belongs to the host thread that runs the guest code (for us the
   game_thread in runtime/main.c), not to the thread that calls hle_init.
   Only the owner may execute guest blocks or cooperatively release the lock
   (hle_pump/guest_yield). */
void hle_guest_enter(void);
void hle_guest_leave(void);
uint32_t hle_svc(ArmCpu *c, uint32_t imm);
void hle_report(void);
void hle_tick_stats(int *calls, unsigned long long *tick);

/* Framebuffer of one screen taken over from the GSP at VBlank
 * (0 = top 400x240, 1 = bottom 320x240). The address is the active buffer from
 * the FrameBufferInfo (active_fb/shown_fb), stride in bytes per column,
 * format = GSP format word (bits 0..2 pixel format).
 * 3DS framebuffers are column-major: pixel (x,y) lies at
 * address + x*stride + (239-y)*bpp. Returns 1 if a buffer is set.
 * Type and VBlank latch are in runtime/platform/gsp_fb.h. */
typedef GspFbLatched HleGspFrame;

int hle_gsp_frame(int screen, HleGspFrame *out);

/* Number of VBlanks in which the guest published a new FrameBufferInfo (thus a
 * frame of its own). Display diagnostic only for the title bar;
 * the counter is never written back into guest state. */
unsigned hle_gsp_guest_frames(void);

/* Called by the GPU part */
void hle_gpu_write_reg(uint32_t addr, uint32_t value);
void hle_gpu_command_list(const uint8_t *data, uint32_t size, uint32_t flags);

/* Host input for hid:USER/hid:SPVR (runtime/main.c sets it per frame from
 * runtime/platform/window.c). Bit fields: 1 = pressed. Circle pad values in
 * raw coordinates -0x9A..0x9A (Azahar MAX_CIRCLEPAD_POS), touch in pixels of the
 * lower screen (0..319 / 0..239). Layout in runtime/platform/
 * hid_ring.h (HidRingInput). */
typedef HidRingInput HleHidInput;

void hle_hid_set_input(const HleHidInput *in);

/* Reproducible runs (port.exe --deterministic, runtime/kernel/vclock.h).
 * hle_set_deterministic before hle_init: all guest-visible clocks then run
 * on virtual time (guest progress instead of wall clock), and the guest halts
 * after each VBlank until the host releases it:
 *   hle_det_wait_vblank(ms) - 1 if the guest stands at a VBlank (frame
 *                             and input then belong to exactly this VBlank)
 *   hle_det_release()       - let it keep running
 *   hle_det_quit()          - end lockstep (program exit)
 * Pure timing mode of the host; guest memory and game code remain untouched. */
void hle_set_deterministic(int on);
int hle_deterministic(void);
int hle_det_wait_vblank(unsigned timeout_ms);
void hle_det_release(void);
void hle_det_quit(void);
#endif
