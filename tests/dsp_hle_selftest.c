/* Self-test for runtime/audio/dsp_hle.c (DSP HLE frame processing).
 *
 * Expectations come from Azahar audio_core/hle/{hle,shared_memory,source}.cpp:
 *  - ReadRegion = region with the higher frame counter (+0x7FFE of each region),
 *    WriteRegion = the other one (wraparound 0xFFFF vs. 0xFFFE).
 *  - SourceConfiguration.dirty is cleared after processing; status
 *    goes to the write region (is_enabled, current_buffer_id_dirty,
 *    sync_count, buffer_position).
 *  - u32_dsp is mid-endian: value 160 = 0x000000A0 is stored as
 *    00 00 A0 00 in memory (shared_memory.h u32_dsp).
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

#include "dsp_hle.h"

#define REGION0 (0x1FF50000u)
#define REGION1 (0x1FF70000u)
#define SM_SOURCE_STATUS 0x0D00u
#define SM_SOURCE_CONFIG 0x3D24u
#define SM_FINAL_SAMPLES 0x0A80u
#define SM_FRAME_COUNTER 0x7FFEu
#define CFG_DIRTY 0u
#define CFG_ENABLE 160u
#define CFG_SYNC_COUNT 162u
#define CFG_EMB_PHYS 172u
#define CFG_EMB_LEN 176u
#define CFG_EMB_FLAGS1 180u
#define CFG_EMB_FLAGS2 188u
#define ST_ENABLED 0u
#define ST_DIRTY 1u
#define ST_SYNC 2u
#define ST_POS 4u

static unsigned char *g_mem;
static int g_fail;

static void check(int cond, const char *what) {
    if (!cond) {
        g_fail++;
        printf("FAIL %s\n", what);
    }
}

static void wr16(unsigned char *p, unsigned v) {
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
}
static void wr32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16);
    p[3] = (unsigned char)(v >> 24);
}
/* u32_dsp middle-endian (shared_memory.h). */
static void wr_dsp32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v >> 16);
    p[1] = (unsigned char)(v >> 24);
    p[2] = (unsigned char)v;
    p[3] = (unsigned char)(v >> 8);
}

static int g_int_zero, g_int_pipe;

static void irq(int type, int pipe) {
    if (type == AUDIO_DSP_INT_ZERO) g_int_zero++;
    if (type == AUDIO_DSP_INT_PIPE && pipe == 2) g_int_pipe++;
}

static unsigned char *region(int i) {
    return g_mem + (i == 0 ? REGION0 : REGION1);
}

static void set_counter(int i, unsigned fc) {
    wr16(region(i) + SM_FRAME_COUNTER, fc);
}

/* --- Clock model: frames only between guest blocks ----------------------
 * Hang 2 (2026-11-25, finding commit a949191): the DSP thread processed
 * frames in parallel with the guest. The game's sound thread reads the status
 * of all sources one after another; if a frame ran in between, source 0 came from
 * frame N and source 1 from N+1 (current_buffer_id_dirty only holds one
 * frame), one channel missed the buffer switch, the game re-appended a wave
 * buffer that was still queued (self-reference, endless loop).
 * Azahar ticks the DSP in core_timing between guest instructions. In the port
 * the clock thread only reports "frame due"; the frame is executed by the
 * guest scheduler (audio_dsp_run_due). As long as nobody calls run_due, no
 * frame and no byte of the regions may change. Afterwards the following
 * frame is coupled to the game's reply (new frame counter). */
static volatile LONG g_notified;
static void dsp_notify_test(void) { InterlockedIncrement(&g_notified); }

static void thread_frames_only_via_scheduler(void) {
    static unsigned char snap[2][0x8000];
    unsigned char buf[4] = {0, 0, 0, 0};
    unsigned long long f0, f1;
    unsigned char *cfg;
    int ran;

    audio_dsp_set_notify(dsp_notify_test);
    audio_dsp_set_host_output(0);
    audio_dsp_pipe_write(buf, 4);     /* Initialize */
    set_counter(0, 30);
    set_counter(1, 29);

    /* Two looping PCM16 sources (channel L/R of one stream): their status
     * (buffer_position) changes with every frame. */
    for (int i = 0; i < 4000; i++) wr16(g_mem + 0x14000000u + (unsigned)i * 2, (unsigned)i);
    for (int s = 0; s < 2; s++) {
        cfg = region(0) + SM_SOURCE_CONFIG + (unsigned)s * 192u;
        memset(cfg, 0, 192);
        wr32(cfg + CFG_DIRTY, (1u << 30) | (1u << 16));
        wr16(cfg + CFG_ENABLE, 1);
        wr16(cfg + CFG_EMB_FLAGS1, 1u | (1u << 2));  /* Mono, PCM16 */
        wr_dsp32(cfg + CFG_EMB_PHYS, 0x20000000u);
        wr_dsp32(cfg + CFG_EMB_LEN, 4000u);
        wr16(cfg + CFG_EMB_FLAGS2, 2u);              /* is_looping */
    }

    /* The clock runs over several periods (4,9 ms), nobody executes them. */
    f0 = audio_dsp_frames();
    memcpy(snap[0], region(0), 0x8000);
    memcpy(snap[1], region(1), 0x8000);
    audio_dsp_start();
    Sleep(40);
    f1 = audio_dsp_frames();
    check(g_notified >= 3, "tick_reports_due_frames");
    check(audio_dsp_due(), "frame_due");
    check(f1 == f0, "no_frame_without_scheduler");
    check(memcmp(snap[0], region(0), 0x8000) == 0 && memcmp(snap[1], region(1), 0x8000) == 0,
          "regions_unchanged_without_scheduler");

    /* Scheduler runs one frame: status written, pipe interrupt. */
    g_int_pipe = 0;
    audio_dsp_run_due();
    check(audio_dsp_frames() == f1 + 1, "run_due_one_frame");
    check(g_int_pipe == 1, "run_due_reports_interrupt");
    /* Game has not responded yet: the following frame waits (coupling). */
    ran = 0;
    if (audio_dsp_due()) {
        audio_dsp_run_due();
        ran = audio_dsp_frames() != f1 + 1;
    }
    check(!ran, "next_frame_waits_for_game_reply");
    /* Game releases the next region -> following frame runs immediately. */
    set_counter(1, 31);
    for (int i = 0; i < 100 && !audio_dsp_due(); i++) Sleep(2);
    audio_dsp_run_due();
    check(audio_dsp_frames() == f1 + 2, "next_frame_after_game_reply");
    /* Without a reply it runs at the latest one period after delivery. */
    Sleep(8);
    audio_dsp_run_due();
    check(audio_dsp_frames() == f1 + 3, "next_frame_after_one_period");

    audio_dsp_stop();
    audio_dsp_set_notify(NULL);
}

int main(void) {
    const uint32_t mem_size = 0x20000000u;
    unsigned char buf[4] = {0, 0, 0, 0};
    unsigned char *cfg, *st;

    g_mem = (unsigned char *)VirtualAlloc(NULL, mem_size, MEM_RESERVE | MEM_COMMIT,
                                          PAGE_READWRITE);
    if (g_mem == NULL) {
        printf("VirtualAlloc failed\n");
        return 1;
    }
    audio_dsp_init(g_mem, mem_size);
    audio_dsp_set_interrupt(irq);

    /* Initialize: zero the entire DSP RAM (0x80000 from 0x1FF00000). */
    g_mem[0x1FF00000u] = 0xAA;
    g_mem[0x1FF60000u] = 0xAA;
    audio_dsp_pipe_write(buf, 4);
    check(g_mem[0x1FF00000u] == 0 && g_mem[0x1FF60000u] == 0, "initialize_zero_ram");

    /* --- Region selection via the frame counter --------------------- */
    set_counter(0, 5);
    set_counter(1, 3);
    cfg = region(0) + SM_SOURCE_CONFIG;
    st = region(1) + SM_SOURCE_STATUS;
    /* Sentinel in both status areas; only the write region is replaced. */
    region(0)[SM_SOURCE_STATUS + ST_ENABLED] = 0xEE;
    region(1)[SM_SOURCE_STATUS + ST_ENABLED] = 0xEE;
    wr32(cfg + CFG_DIRTY, (1u << 28) | (1u << 16));
    wr16(cfg + CFG_ENABLE, 1);
    wr16(cfg + CFG_SYNC_COUNT, 0x1234);
    audio_dsp_tick();
    check(region(0)[SM_SOURCE_STATUS + ST_ENABLED] == 0xEE, "read_region_untouched");
    check(region(1)[SM_SOURCE_STATUS + ST_ENABLED] == 0x00, "write_region_status");
    /* Source without buffers is switched off after the dequeue idle. */
    check(st[ST_SYNC] == 0x34 && st[ST_SYNC + 1] == 0x12, "status_sync_count");
    check(st[ST_DIRTY] == 1, "status_buffer_id_dirty");
    /* Dirty bits of the read configuration are cleared. */
    {
        uint32_t d = (uint32_t)cfg[CFG_DIRTY] | ((uint32_t)cfg[CFG_DIRTY + 1] << 8) |
                     ((uint32_t)cfg[CFG_DIRTY + 2] << 16) |
                     ((uint32_t)cfg[CFG_DIRTY + 3] << 24);
        check(d == 0, "source_dirty_cleared");
    }

    /* Wraparound: fc0=0xFFFF, fc1=0x0001 -> region 1 is the read region. */
    set_counter(0, 0xFFFF);
    set_counter(1, 0x0001);
    region(0)[SM_SOURCE_STATUS + ST_ENABLED] = 0xEE;
    region(1)[SM_SOURCE_STATUS + ST_ENABLED] = 0xEE;
    audio_dsp_tick();
    check(region(1)[SM_SOURCE_STATUS + ST_ENABLED] == 0xEE, "wrap_read_region_untouched");
    check(region(0)[SM_SOURCE_STATUS + ST_ENABLED] == 0x00, "wrap_write_region");

    /* --- PCM16 buffer + u32_dsp status ------------------------------ */
    set_counter(0, 10);
    set_counter(1, 9);
    memset(region(1) + SM_SOURCE_STATUS, 0, 24 * 12);
    /* FCRAM phys 0x20000000+x is at virtual 0x14000000+x in the port
     * (linear heap), not at x (code lives there). */
    check(audio_phys_to_guest(0x20000000u) == 0x14000000u, "phys_fcram_basis");
    check(audio_phys_to_guest(0x20123456u) == 0x14123456u, "phys_fcram_offset");
    check(audio_phys_to_guest(0x1FF50000u) == 0x1FF50000u, "phys_dsp_ram_identical");
    check(audio_phys_to_guest_aligned(0x20000002u) == 0x14000000u, "phys_dma_aligned");
    /* Guest buffer at physical 0x20000000 -> virtual 0x14000000; 1000 stereo frames. */
    for (int i = 0; i < 2000; i++) wr16(g_mem + 0x14000000u + i * 2, (unsigned)(i & 0x7FFF));
    cfg = region(0) + SM_SOURCE_CONFIG;
    memset(cfg, 0, 192);
    wr32(cfg + CFG_DIRTY, (1u << 30) | (1u << 16));
    wr16(cfg + CFG_ENABLE, 1);
    wr16(cfg + CFG_EMB_FLAGS1, 2u | (1u << 2)); /* Stereo, format PCM16 */
    wr_dsp32(cfg + CFG_EMB_PHYS, 0x20000000u + 2u); /* unaligned: DMA masks it */
    wr_dsp32(cfg + CFG_EMB_LEN, 1000u);
    wr16(cfg + CFG_EMB_FLAGS2, 0);
    wr_dsp32(cfg + CFG_EMB_LEN, 1000u);
    audio_dsp_tick();   /* Frame 1: dequeue (Azahar delivers no samples here) */
    audio_dsp_tick();   /* Frame 2: consume 160 samples */
    st = region(1) + SM_SOURCE_STATUS;
    check(st[ST_ENABLED] == 1, "pcm16_enabled");
    /* Azahar StepOverSamples: 160 outputs consume 159 inputs
     * (inputi = input.size()-2 ends at 159). u32_dsp 159 = 00 00 9F 00. */
    check(st[ST_POS] == 0x00 && st[ST_POS + 1] == 0x00 && st[ST_POS + 2] == 0x9F &&
              st[ST_POS + 3] == 0x00,
          "status_buffer_position_u32_dsp");
    /* First decoded sample (address masked): sample 0 = 0, sample 1 = 1. */
    check(st[ST_DIRTY] == 0, "embedded_buffer_not_from_queue");

    /* --- Looping PCM16: game updates the remainder live --------------
     * Azahar 5a1c580d6 (Source::GenerateFrame): for looping PCM16 the
     * not yet consumed remainder is decoded anew from guest memory each frame.
     * Without this update the DSP kept playing the old bytes
     * (here 1160 instead of the 3000 written by the game). */
    buf[0] = 0;                       /* Initialize: RAM zero, sources reset */
    audio_dsp_pipe_write(buf, 4);
    set_counter(0, 20);
    set_counter(1, 19);               /* read = Region 0, write = Region 1 */

    /* Master volume 1.0, output stereo (otherwise the final mix stays 0). */
    {
        unsigned char *dcfg = region(0) + 0x2860u;
        union { float f; uint32_t u; } mv;
        mv.f = 1.0f;
        wr32(dcfg + 4u, mv.u);
        wr16(dcfg + 22u, 1);             /* OutputFormat::Stereo */
        wr32(dcfg + 0u, (1u << 16) | (1u << 26));
    }

    /* 500 stereo frames, L = 1000+i, R = 2000+i. */
    for (int i = 0; i < 500; i++) {
        wr16(g_mem + 0x14000000u + (unsigned)i * 4 + 0, (unsigned)(1000 + i));
        wr16(g_mem + 0x14000000u + (unsigned)i * 4 + 2, (unsigned)(2000 + i));
    }
    cfg = region(0) + SM_SOURCE_CONFIG;
    memset(cfg, 0, 192);
    wr32(cfg + CFG_DIRTY, (1u << 30) | (1u << 16) | (1u << 25));
    wr16(cfg + CFG_ENABLE, 1);
    wr16(cfg + CFG_EMB_FLAGS1, 2u | (1u << 2));  /* Stereo, PCM16 */
    wr_dsp32(cfg + CFG_EMB_PHYS, 0x20000000u);
    wr_dsp32(cfg + CFG_EMB_LEN, 500u);
    wr16(cfg + CFG_EMB_FLAGS2, 2u);              /* is_looping */
    {
        union { float f; uint32_t u; } g;
        g.f = 1.0f;
        wr32(cfg + 4u, g.u);                     /* gain0 left */
        wr32(cfg + 8u, g.u);                     /* gain0 right */
    }
    audio_dsp_tick();   /* Frame 1: dequeue, no samples output yet */
    audio_dsp_tick();   /* Frame 2: 159 samples consumed */
    st = region(1) + SM_SOURCE_STATUS;
    /* u32_dsp 159 = 00 00 9F 00. */
    check(st[ST_POS] == 0x00 && st[ST_POS + 1] == 0x00 && st[ST_POS + 2] == 0x9F &&
              st[ST_POS + 3] == 0x00,
          "loop_refresh_lead_in");
    /* The "game" overwrites the remainder from sample 160. */
    for (int i = 160; i < 500; i++) {
        wr16(g_mem + 0x14000000u + (unsigned)i * 4 + 0, 3000);
        wr16(g_mem + 0x14000000u + (unsigned)i * 4 + 2, 6000);
    }
    audio_dsp_tick();   /* Frame 3: remainder decoded anew */
    {
        const unsigned char *fs = region(1) + SM_FINAL_SAMPLES;
        int l0 = (int16_t)(unsigned)(fs[0] | (fs[1] << 8));
        int r0 = (int16_t)(unsigned)(fs[2] | (fs[3] << 8));
        int l2 = (int16_t)(unsigned)(fs[8] | (fs[9] << 8));
        int r2 = (int16_t)(unsigned)(fs[10] | (fs[11] << 8));
        /* Outputs 0/1 are the two last old samples (interpolation
         * lead-in), output 2 is sample 160 from the new remainder. */
        check(l0 != l2, "loop_refresh_old_sample");
        check(l2 == 3000 && r2 == 6000, "loop_refresh_new_samples");
        check(r0 != r2, "loop_refresh_right_channel");
    }

    /* --- Sleep: FinishPendingSleep in the next frame, reply +2 ----- */
    g_int_zero = 0;
    buf[0] = 3;
    audio_dsp_pipe_write(buf, 4);
    audio_dsp_tick();                 /* FinishPendingSleep, reply_frames=2 */
    check(audio_dsp_recv_data() == 1, "sleep_recv_data");
    audio_dsp_tick();                 /* 2 -> 1 */
    audio_dsp_tick();                 /* 1 -> 0, Interrupt Zero */
    check(g_int_zero == 1, "sleep_reply_two_frames");

    /* PipeWrite during an open sleep completes it immediately. */
    buf[0] = 3;
    audio_dsp_pipe_write(buf, 4);
    buf[0] = 2;                       /* Wakeup */
    audio_dsp_pipe_write(buf, 4);
    check(audio_dsp_recv_data() == 0, "wakeup_after_pending_sleep");

    thread_frames_only_via_scheduler();

    VirtualFree(g_mem, 0, MEM_RELEASE);
    if (g_fail) {
        printf("%d ERRORS\n", g_fail);
        return 1;
    }
    printf("dsp_hle_selftest: OK\n");
    return 0;
}
