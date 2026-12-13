/* HLE: SVC dispatch, IPC and 3DS services for the recompiled code.
 *
 * IPC header (verified against Azahar src/core/hle/ipc.h):
 *   bits 0-5   : translate_params_size (words)
 *   bits 6-11  : normal_params_size   (words)
 *   bits 16-31 : command_id
 */
#include "hle.h"
#include "fs_archive.h"
#include "romfs_overlay.h"
#include "lua_host.h"
#include "mod_hooks.h"
#include "gpu.h"
#include "hw_d3d11.h"
#include "gsp_fb.h"
#include "frame_clock.h"
#include "dsp_hle.h"
#include "host_output.h"
#include "hid_ring.h"
#include "y2r.h"

static uint32_t g_hle_gsp_handle;
/* GSP handle readable by the generated code (gen_part*.c). */
uint32_t g_hle_gsp_export;
/* Interrupt event that the client passes to RegisterInterruptRelayQueue. */
static uint32_t g_gsp_irq_handle;
static uint32_t g_apt_param_ev = 0;
/* Azahar's AppletManager holds lock(), notification_event and parameter_event
 * as members: GetLockHandle/Initialize return the same
 * kernel objects on every call (applet_manager.cpp). */
static uint32_t g_apt_lock_handle = 0;
static uint32_t g_apt_notif_handle = 0;
static int g_apt_initialized = 0;
static void dispatch_ipc(uint32_t handle);
static int gsp_process_cmdqueue(ArmCpu *c);
static void gsp_pica_irq(int id);
#include "arm_trace.h"

void arm_call_guest_pub(ArmCpu *c, uint32_t addr);   /* gen_tables.c */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <direct.h>

#include "kernel_sched.h"
#include "vclock.h"

#define TLS_CMD_BUF 0x80u

/* ---- Guest scheduler: exactly one guest thread always runs ---- */
static ArmCpu *g_main_cpu = NULL;

/* GSP framebuffer state. The registers (GspFbRegs) are set by
 * SetBufferSwap (gsp 0x0005) and the dirty FrameBufferInfo in the GSP shared
 * memory; the display reads the state taken over at VBlank
 * (g_gsp_display). This way the image switches exactly at VBlank and not in the middle
 * of a frame (Azahar GPU::SetBufferSwap + renderer latch, see gsp_fb.h).
 * Screen 0 = top (400x240), Screen 1 = bottom (320x240). */
static GspFbRegs g_gsp_fb_regs[2];
static HleGspFrame g_gsp_display[2];
static volatile unsigned g_gsp_guest_frames = 0;
static SRWLOCK g_gsp_fb_srw = SRWLOCK_INIT;
static int g_gsp_fb_init_done = 0;

static void gsp_fb_init(void) {
    if (g_gsp_fb_init_done) return;
    /* Initial values as in Azahar PicaCore::InitializeRegs, addresses in port VRAM. */
    gsp_fb_regs_reset(&g_gsp_fb_regs[0], 0x1F000000u, 0x1F060000u, 3u * 240u, 1u);
    gsp_fb_regs_reset(&g_gsp_fb_regs[1], 0x1F0C0000u, 0x1F120000u, 3u * 240u, 1u);
    memset(g_gsp_display, 0, sizeof(g_gsp_display));
    g_gsp_fb_init_done = 1;
}

int hle_gsp_frame(int screen, HleGspFrame *out) {
    int ok;
    if (screen < 0 || screen > 1 || out == NULL) return 0;
    AcquireSRWLockShared(&g_gsp_fb_srw);
    *out = g_gsp_display[screen];
    ok = out->valid;
    ReleaseSRWLockShared(&g_gsp_fb_srw);
    return ok;
}

unsigned hle_gsp_guest_frames(void) {
    return g_gsp_guest_frames;
}

/* Takes the visible register state over into the display (VBlank latch). */
static void gsp_fb_latch_locked(int screen) {
    gsp_fb_latch(&g_gsp_fb_regs[screen], &g_gsp_display[screen]);
}

/* Diagnostics (HLE_YSTAT): thread switches and idle time of the scheduler.
 * Pure counters, not guest state. */
static int g_ystat = 0;
/* Diagnostics (HLE_WSTAT): DSP enqueue and wake-up delays > 10 ms. */
static int g_wstat = 0;
/* Diagnostics (HLE_GTIME): wall-clock time of PICA command-list execution
 * (software rasterizer) compared with total run time. Pure counters. */
static int g_gtime = 0;
static int g_gxstat = 0;   /* Diagnostics (HLE_GXSTAT): GX worker, every 5 s */
static unsigned long long g_gtime_us, g_gtime_lists;
static unsigned long long g_sw_n, g_idle_us;
static unsigned g_vblank_tick = 0;
static uint64_t host_us(void);

/* ---- Baton-passing scheduler (after Azahar kernel/thread.cpp ThreadManager) ----
 *
 * Each guest thread is a host thread (the recompiled code needs its
 * own stack), but only runs while it holds the baton. Each
 * thread waits on its OWN event; at scheduling points (SVC return,
 * waiting, sleeping, time slice in hle_pump) the baton holder selects the
 * highest-priority ready thread and hands over directly (set its event,
 * then wait itself). Readiness is explicit (sched_ready): waiting threads
 * are only ready once their object is signaled (kwait), the deadline
 * has been reached or the arbiter has woken them.
 *
 * Selection rule as in Azahar PopNextReadyThread: the smallest priority value wins,
 * ties go FIFO (qseq). A running thread is only preempted by a strictly
 * better one; a preempted thread goes to the front of its priority class
 * (push_front), a waiting/sleeping one to the back.
 *
 * If nobody is ready, the idle thread gets the baton: it waits for the next
 * deadline (high-resolution wait timer) or an external event. External
 * sources (VBlank clock, DSP frames, GPU end) do not
 * change kernel state themselves; they only set bits in g_ext_pending and
 * wake the idle thread; the baton holder processes them in sched_service()
 * (running guest code checks the bit on every block in hle_pump). This
 * means there is no lock around the kernel state: only the
 * baton holder touches it. Both 3DS cores share one baton at this stage; the
 * processor_id remains informational. */
enum {
    ST_FREE = 0,
    ST_READY,       /* ready, waiting for the baton */
    ST_RUNNING,     /* holds the baton */
    ST_WAIT_SYNC,   /* WaitSynchronization: kw_slot, deadline_ns */
    ST_WAIT_ARB,    /* ArbitrateAddress: arb_slot, deadline_ns */
    ST_SLEEP,       /* SleepThread: deadline_ns */
    ST_DEAD
};
typedef struct {
    int used;
    volatile LONG state;
    int prio;               /* guest priority, smaller = higher */
    long long qseq;         /* FIFO rank within the priority */
    uint64_t deadline_ns;   /* 0 = none (WAIT_*), otherwise a host_ns time point */
    int kw_slot;
    int arb_slot;
    HANDLE ev;              /* own wake-up event (auto-reset) */
    uint64_t st_since;      /* Diagnostics (HLE_YSTAT): time per state */
    uint64_t st_acc[8];
    uint32_t tid;
} SchedThread;
#define SCHED_MAX 33        /* 0 = main thread, 1..32 = g_threads[i - 1] */
static SchedThread g_sched[SCHED_MAX];
static SchedThread g_idle;
static SchedThread *volatile g_run = NULL;
static volatile LONGLONG g_qseq = 0;
static volatile LONGLONG g_qfront = 0;
static _Thread_local SchedThread *t_self = NULL;
static _Thread_local int t_has_baton = 0;
static int g_sched_init = 0;
#define EXT_VBLANK  1L
#define EXT_DSP     2L
#define EXT_GPU     8L
static volatile LONG g_ext_pending = 0;
static volatile LONG g_vblank_req = 0;
static HANDLE g_ext_event = NULL;
static HANDLE g_idle_timer = NULL;

/* Deterministic mode (port.exe --deterministic, runtime/kernel/vclock.h):
 * one virtual time instead of the wall clock for all guest-visible clocks;
 * VBlank and DSP clock are events on this time axis, triggered by the
 * baton holder. On each VBlank the guest halts until the host main thread has
 * picked up the image and set the input for the next frame
 * (hle_det_wait_vblank/hle_det_release). Only the baton holder changes g_vc. */
static int g_det = 0;
static VClock g_vc;
static HANDLE g_det_frame_ev = NULL;   /* guest -> host: VBlank reached */
static HANDLE g_det_ack_ev = NULL;     /* host -> guest: continue */
static volatile LONG g_det_quit = 0;
static uint64_t guest_ns(void);
static void det_collect(void);

/* Diagnostics (HLE_FTRACE=<file>): timeline of guest thread states,
 * GX commands, interrupts and VBlanks for performance analysis
 * (work package 8). Ring buffer in memory, output on exit. Pure
 * recording, not guest state. */
typedef struct { uint64_t t; uint32_t kind, arg; } FtEv;
#define FT_N (1u << 21)
static FtEv *g_ft;
static volatile LONG g_ft_n;
static const char *g_ft_path;
enum { FT_ST = 1, FT_ENQ, FT_GXS, FT_GXE, FT_IRQ, FT_VBL };
static void ft_ev(uint32_t kind, uint32_t arg) {
    LONG i;
    LARGE_INTEGER q;
    if (g_ft == NULL) return;
    i = (LONG)((uint32_t)(InterlockedIncrement(&g_ft_n) - 1) & (FT_N - 1u));
    QueryPerformanceCounter(&q);
    g_ft[i].t = (uint64_t)q.QuadPart;
    g_ft[i].kind = kind;
    g_ft[i].arg = arg;
}
static void ft_dump(void) {
    FILE *f;
    LARGE_INTEGER fq;
    uint32_t i, n;
    if (g_ft == NULL || g_ft_path == NULL) return;
    f = fopen(g_ft_path, "w");
    if (f == NULL) return;
    QueryPerformanceFrequency(&fq);
    n = (uint32_t)g_ft_n < FT_N ? (uint32_t)g_ft_n : FT_N;   /* Ring: ordered by time */
    fprintf(f, "freq %lld\n", (long long)fq.QuadPart);
    for (i = 0; i < n; i++)
        fprintf(f, "%llu %u %u\n", (unsigned long long)g_ft[i].t, g_ft[i].kind, g_ft[i].arg);
    fclose(f);
}

/* State change; with HLE_YSTAT the time per state is summed. */
static void sched_set(SchedThread *s, LONG st) {
    if (g_ft) ft_ev(FT_ST, (uint32_t)((s - g_sched) << 8) | (uint32_t)st);
    if (g_ystat) {
        uint64_t now = host_us();
        LONG old = s->state;
        if (s->st_since != 0 && old >= 0 && old < 8) s->st_acc[old] += now - s->st_since;
        s->st_since = now;
    }
    InterlockedExchange(&s->state, st);
}

static void sched_notify(LONG bits) {
    InterlockedOr(&g_ext_pending, bits);
    if (g_ext_event != NULL) SetEvent(g_ext_event);
}
static void sched_service(uint64_t now);
static void sched_preempt_check(void);
static void sched_block(void);
static void sched_exit(void);
static SchedThread *sched_pick(SchedThread *excl, uint64_t now);
static void sched_handover(SchedThread *self, SchedThread *next, int wait);
static uint64_t host_ns(void);
static void dsp_notify(void) { sched_notify(EXT_DSP); }

/* GPU sections: GSP GX commands (RequestDma, SubmitCmdList, MemoryFill,
 * DisplayTransfer, TextureCopy) run in the GX worker (gx_worker) under
 * g_gpu_cs, which serializes all GPU accesses. Interrupts from the worker
 * are queued in order (gpu_irq_push, wakes the scheduler) and delivered by the
 * baton holder (gsp_flush_pending_irqs). Whoever holds g_gpu_cs never
 * waits for the baton. */
static CRITICAL_SECTION g_gpu_cs;
static int g_gpu_cs_init = 0;
/* Pending GPU interrupts as an ordered FIFO (count and order
 * matter: the game expects e.g. one PPF per DisplayTransfer). */
#define GPU_IRQ_Q 1024u
static uint8_t g_gpu_irq_q[GPU_IRQ_Q];
static unsigned g_gpu_irq_head = 0, g_gpu_irq_tail = 0;
static volatile LONG g_gpu_irq_pending = 0;   /* count in the FIFO */
static SRWLOCK g_gpu_irq_srw = SRWLOCK_INIT;
static void gpu_irq_push(int id) {
    AcquireSRWLockExclusive(&g_gpu_irq_srw);
    if (g_gpu_irq_head - g_gpu_irq_tail < GPU_IRQ_Q) {
        g_gpu_irq_q[g_gpu_irq_head % GPU_IRQ_Q] = (uint8_t)id;
        g_gpu_irq_head++;
        InterlockedIncrement(&g_gpu_irq_pending);
    }
    ReleaseSRWLockExclusive(&g_gpu_irq_srw);
    sched_notify(EXT_GPU);
}
static _Thread_local int t_gpu_section = 0;
static void gsp_signal_interrupt(int id);

static void gpu_cs_enter(void) { if (g_gpu_cs_init) EnterCriticalSection(&g_gpu_cs); }
static void gpu_cs_leave(void) { if (g_gpu_cs_init) LeaveCriticalSection(&g_gpu_cs); }

/* Caller holds the baton. */
static void gsp_flush_pending_irqs(void) {
    if (g_gpu_irq_pending == 0) return;
    for (;;) {
        int id;
        AcquireSRWLockExclusive(&g_gpu_irq_srw);
        if (g_gpu_irq_head == g_gpu_irq_tail) {
            ReleaseSRWLockExclusive(&g_gpu_irq_srw);
            break;
        }
        id = g_gpu_irq_q[g_gpu_irq_tail % GPU_IRQ_Q];
        g_gpu_irq_tail++;
        InterlockedDecrement(&g_gpu_irq_pending);
        ReleaseSRWLockExclusive(&g_gpu_irq_srw);
        gsp_signal_interrupt(id);
    }
}

typedef struct { uint32_t w[8]; } GxOp;
static void gx_exec(const GxOp *op);

/* GX commands run asynchronously in ONE GPU worker, in input order,
 * as on real hardware: TriggerCmdReqQueue only enqueues them; the
 * core is free again immediately; the game learns of completion via the
 * interrupts (P3D/PSC0/PSC1/PPF/DMA; counted and ordered). Azahar executes
 * them synchronously in emulated zero time; in the port, execution costs
 * real host time (vertex shaders, readbacks) that would otherwise, without a worker, block
 * the calling render thread. With the baton, the guest code runs
 * (next frame) in parallel with GPU work. Read accesses to
 * GPU registers (ReadHWRegs) and cache invalidations take g_gpu_cs and
 * therefore wait for a running operation. */
#define GXQ_N 256u
static GxOp g_gxq[GXQ_N];
static unsigned g_gxq_head = 0, g_gxq_tail = 0;
static SRWLOCK g_gxq_srw = SRWLOCK_INIT;
static CONDITION_VARIABLE g_gxq_cv = CONDITION_VARIABLE_INIT;
static CONDITION_VARIABLE g_gxq_space = CONDITION_VARIABLE_INIT;

static DWORD WINAPI gx_worker(LPVOID p) {
    (void)p;
    t_gpu_section = 1;          /* Interrupts: only queue them */
    for (;;) {
        GxOp op;
        AcquireSRWLockExclusive(&g_gxq_srw);
        while (g_gxq_head == g_gxq_tail)
            SleepConditionVariableSRW(&g_gxq_cv, &g_gxq_srw, INFINITE, 0);
        op = g_gxq[g_gxq_tail % GXQ_N];
        ReleaseSRWLockExclusive(&g_gxq_srw);
        {
            /* Diagnostics (HLE_GXSTAT): utilization of the GX worker every 5 s and
             * its CPU cycles per guest frame (QueryThreadCycleTime: barely affected by
             * foreign load, unlike wall-clock time). Measured only per GX command,
             * so the measurement itself costs nothing. */
            static uint64_t t_win, busy, idle_t0, idle, cyc_acc;
            static unsigned long long lk0, rb0;
            static unsigned g_win0;
            uint64_t t0 = 0;
            ULONG64 c0 = 0;
            if (g_gxstat) {
                t0 = host_us();
                QueryThreadCycleTime(GetCurrentThread(), &c0);
                if (idle_t0) idle += t0 - idle_t0;
            }
            ft_ev(FT_GXS, op.w[0] & 0xFFu);
            gpu_cs_enter();
            gx_exec(&op);
            gpu_cs_leave();
            ft_ev(FT_GXE, op.w[0] & 0xFFu);
            if (g_gxstat) {
                uint64_t t1 = host_us();
                ULONG64 c1 = 0;
                QueryThreadCycleTime(GetCurrentThread(), &c1);
                cyc_acc += c1 - c0;
                busy += t1 - t0;
                idle_t0 = t1;
                if (t_win == 0) { t_win = t1; g_win0 = g_gsp_guest_frames; }
                if (t1 - t_win >= 5000000u) {
                    unsigned nf = g_gsp_guest_frames - g_win0;
                    unsigned long long lk = 0, rb = 0;
                    hw_diag_waits(&lk, &rb);
                    printf("[gxstat] guest=%u frames=%u busy_ms=%llu idle_ms=%llu of %llu "
                           "busy_ms/frame=%.2f mcycles/frame=%.2f lock_ms=%llu back_ms=%llu\n",
                           g_gsp_guest_frames, nf,
                           (unsigned long long)(busy / 1000u),
                           (unsigned long long)(idle / 1000u),
                           (unsigned long long)((t1 - t_win) / 1000u),
                           nf ? (double)busy / 1000.0 / nf : 0.0,
                           nf ? (double)cyc_acc / 1e6 / nf : 0.0,
                           (lk - lk0) / 1000ull, (rb - rb0) / 1000ull);
                    lk0 = lk;
                    rb0 = rb;
                    fflush(stdout);
                    busy = idle = 0;
                    cyc_acc = 0;
                    t_win = t1;
                    g_win0 = g_gsp_guest_frames;
                }
            }
        }
        AcquireSRWLockExclusive(&g_gxq_srw);
        g_gxq_tail++;
        WakeAllConditionVariable(&g_gxq_space);
        ReleaseSRWLockExclusive(&g_gxq_srw);
    }
    return 0;
}

/* Waits until all enqueued GX commands have been executed. GPU register
 * accesses by the guest (WriteHWRegs/ReadHWRegs) thus see, as in Azahar, the
 * state after all previously issued commands. */
static void gx_drain(void) {
    AcquireSRWLockExclusive(&g_gxq_srw);
    while (g_gxq_head != g_gxq_tail)
        SleepConditionVariableSRW(&g_gxq_space, &g_gxq_srw, INFINITE, 0);
    ReleaseSRWLockExclusive(&g_gxq_srw);
}

static uint32_t cur_tid(ArmCpu *c);
static int cur_prio(ArmCpu *c);
static void gx_run_inline(ArmCpu *c, const uint32_t w[8]) {
    GxOp op;
    (void)c;
    memcpy(op.w, w, sizeof(op.w));
    AcquireSRWLockExclusive(&g_gxq_srw);
    /* Queue full (256 commands): wait until the worker catches up. */
    while (g_gxq_head - g_gxq_tail >= GXQ_N)
        SleepConditionVariableSRW(&g_gxq_space, &g_gxq_srw, INFINITE, 0);
    g_gxq[g_gxq_head % GXQ_N] = op;
    g_gxq_head++;
    ft_ev(FT_ENQ, op.w[0] & 0xFFu);
    WakeConditionVariable(&g_gxq_cv);
    ReleaseSRWLockExclusive(&g_gxq_srw);
    /* Deterministic: the command is finished before the guest continues
     * (Azahar also executes GX commands synchronously); its interrupts
     * are thereby delivered at a fixed point in the guest execution sequence. */
    if (g_det) gx_drain();
}

static volatile unsigned g_pump_count = 0;
static int gsp_process_cmdqueue(ArmCpu *c);
static void hid_poll(void);
/* Y2R completion message (StartConversion -> TransferEnd event) due? */
static void y2r_poll(void);

/* Per guest block (arm_trace_block): process external events immediately
 * (DSP interrupt, VBlank, GPU end); every 0x400 blocks check the time slice
 * (expired deadlines/timers can make a better thread ready; Azahar checks
 * after every time slice); every 0x4000 blocks the time-driven
 * HID/Y2R updates. */
static volatile unsigned long long g_guest_blocks = 0;   /* Diagnostics: progress */
void hle_pump(void) {
    unsigned n;
    if (!t_has_baton) return;
    g_guest_blocks++;
    if (g_det) {
        g_vc.now_ns += VCLOCK_NS_PER_BLOCK;
        if (g_vc.now_ns >= g_vc.next_ns) det_collect();
    }
    if (g_ext_pending) {
        sched_service(guest_ns());
        sched_preempt_check();
        return;
    }
    n = ++g_pump_count;
    if ((n & 0x3FFu) != 0) return;
    if ((n & 0x3FFFu) == 0) { hid_poll(); y2r_poll(); }
    sched_preempt_check();
}

typedef struct {
    int used;
    ArmCpu *cpu;
    uint32_t entry;
    int id;
    int prio;          /* guest priority from svcCreateThread (smaller = higher) */
    int proc_id;       /* svcCreateThread processor_id (0 AppCore, 1 SysCore) */
    uint32_t handle;   /* handle from svcCreateThread */
} GuestThread;
static GuestThread g_threads[32];

static int g_thread_count = 0;

static void thread_signal_exit(ArmCpu *c);

static DWORD WINAPI guest_thread_main(LPVOID p) {
    GuestThread *t = (GuestThread *)p;
    SchedThread *s = &g_sched[(t - g_threads) + 1];
    t_self = s;
    if (getenv("HLE_THR_LOG"))
        printf("[thrstart] id=%d entry=%08X\n", t->id, t->entry);
    /* Only run once the scheduler selects this thread. */
    WaitForSingleObject(s->ev, INFINITE);
    t_has_baton = 1;
    arm_call_guest_pub(t->cpu, t->entry);
    thread_signal_exit(t->cpu);
    sched_exit();
    return 0;
}

#define MAX_HANDLES 4096
#define MAX_SERVICES 64

enum ServiceId {
    SVC_SRV = 1,
    SVC_FS_USER,
    SVC_FS_LDR,
    SVC_GSP_GPU,
    SVC_GSP_LCD,
    SVC_HID_USER,
    SVC_APT_U,
    SVC_CFG_U,
    SVC_PTM_U,
    SVC_DSP,
    SVC_Y2R,
    SVC_NDSP,
    SVC_SOC,
    SVC_IR,
    SVC_MIC,
    SVC_CAM,
    SVC_AC,
    SVC_BOSS,
    SVC_CECD,
    SVC_NEWS,
    SVC_NDM,
    SVC_NWM,
    SVC_FRD,
    SVC_AM,
    SVC_LDR_RO,
    SVC_MVD,
    SVC_NFC,
    SVC_PXI,
    SVC_DLP,
    SVC_SSL,
    SVC_HTTP,
    SVC_OTHER,
    SVC_FILE,
    SVC_ERRF,        /* Port "err:f" (svcConnectToPort, no srv service) */
    SVC_COUNT
};

#define MAX_FILES 64
typedef struct {
    int used;
    char path[FS_ARCHIVE_PATH_MAX];  /* host path, also under --savedata */
    FILE *fp;
    uint32_t size;
    int fixed_size;  /* ExtSaveData: size stays fixed (Azahar FixSizeDiskFile) */
    int virt;        /* 1 = virtual RomFS image with mods (romfs_overlay.c) */
    int exefs;       /* 1 = SelfNCCH ExeFS section: only fully readable (Azahar ExeFSSectionFile) */
} FileSlot;

static FileSlot g_files[MAX_FILES];

/* Kernel synchronization objects (3dbrew/Azahar kernel/{mutex,semaphore,
 * event,timer,address_arbiter}.cpp). The "signaled" state is retained for
 * simple HLE event handles (GSP/HID/DSP/Y2R); own objects
 * additionally carry the real semantics. */
typedef enum {
    HK_NONE = 0,     /* HLE event (service handle), OneShot-like */
    HK_MUTEX,
    HK_SEMAPHORE,
    HK_EVENT,
    HK_TIMER,
    HK_THREAD,
    HK_ARBITER,
    HK_PROCESS
} HandleKind;

typedef struct {
    int used;
    int service;     /* ServiceId */
    int file;        /* index in g_files or -1 */
    int dir;         /* Directory stream (fs_archive.c) or -1 */
    int alias;       /* >0: slot refers to this canonical object */
    int refs;        /* canonical: live handle slots (Azahar HandleTable) */
    volatile int signaled;   /* Event/Timer/Thread: signal state */
    int kind;                /* HandleKind */
    uint32_t owner;          /* Mutex: thread id of the owner */
    int lock_count;          /* Mutex: recursive locks */
    int avail;               /* Semaphore: free slots */
    int max_count;           /* Semaphore: maximum */
    int reset_type;          /* Event/Timer: 0 OneShot, 1 Sticky, 2 Pulse */
    uint64_t timer_due;      /* Timer: due (host ns) */
    uint64_t sig_us;         /* Diagnostics HLE_WSTAT: time of DSP signaling */
    uint64_t timer_interval; /* Timer: repeat interval (host ns), 0 = one-shot */
    int timer_active;        /* Timer: running */
    char name[12];
} Handle;

typedef struct {
    uint32_t header;
    uint32_t cmd;
    int normal;
    int translate;
    uint32_t *buf;
    int written;     /* number of words written (incl. header) */
} Ipc;

static ArmCpu *g_cpu = NULL;
static char g_romfs[512];
static int g_mods_enabled = 0;
static char g_mods_dir[512] = "mods";
/* Save-game root (host); main.c sets it via --savedata. */
static char g_savedir[400] = "out/savedata";
static int g_log = 0;
static uint64_t g_tick = 0x1000;
static uint64_t g_boot_ns = 0;   /* zero point for svcGetSystemTick */
static int g_tick_calls = 0;
static int g_ticklog_n = 0;
static int g_sleeplog_n = 0;
static int g_waittmo_n = 0;
static Handle g_handles[MAX_HANDLES];
static int g_next_handle = 1;
static uint32_t g_srv_handle = 0;
static FILE *g_trace_file = NULL;
static uint32_t g_cur_handle = 0;
static uint8_t *g_cur_mem = NULL;
/* svc_mutex_hack */

static void svc_trace(uint32_t imm, ArmCpu *c) {
    if (g_trace_file) {
        fprintf(g_trace_file, "svc %02X r0=%08X r1=%08X r2=%08X r3=%08X lr=%08X blk=%08X\n",
                imm, c->r[0], c->r[1], c->r[2], c->r[3], c->r[14], arm_last_block);
        fflush(g_trace_file);
    }
}
static uint32_t g_heap_cursor = 0x08000000u;   /* app heap: 0x08000000..0x10000000 */
static uint32_t g_lin_cursor  = 0x14000000u;   /* linear heap: 0x14000000..0x1C000000 */
static int g_ipc_count = 0;
static int g_ipc_log_limit = 60;
static unsigned g_cmd_seen[64][64];

/* Ring buffer of the last events (for crash diagnostics) */
#define HLE_EV_RING 64
static struct { int kind; uint32_t a, b, c; } g_ev_ring[HLE_EV_RING];
static int g_ev_pos = 0;

static void ev(int kind, uint32_t a, uint32_t b, uint32_t c) {
    g_ev_ring[g_ev_pos].kind = kind;
    g_ev_ring[g_ev_pos].a = a;
    g_ev_ring[g_ev_pos].b = b;
    g_ev_ring[g_ev_pos].c = c;
    g_ev_pos = (g_ev_pos + 1) % HLE_EV_RING;
}   /* service x command */

static const char *SERVICE_NAMES[] = {
    "", "srv:", "fs:USER", "fs:LDR", "gsp::Gpu", "gsp::Lcd", "hid:USER",
    "APT:U", "cfg:u", "ptm:u", "dsp::DSP", "y2r:u", "ndsp:", "soc:U",
    "ir:USER", "mic:u", "cam:u", "ac:u", "boss:U", "cecd:u", "news:u",
    "ndm:u", "nwm::UDS", "frd:u", "am:u", "ldr:ro", "mvd:std", "nfc:u",
    "pxi:dev", "dlp:FKCL", "ssl:C", "http:C", "?", "file", "err:f",
};

static int service_from_name(const char *name) {
    if (strcmp(name, "srv:") == 0) return SVC_SRV;
    if (strcmp(name, "fs:USER") == 0) return SVC_FS_USER;
    if (strcmp(name, "fs:LDR") == 0) return SVC_FS_LDR;
    if (strcmp(name, "gsp::Gpu") == 0) return SVC_GSP_GPU;
    if (strcmp(name, "gsp::Lcd") == 0) return SVC_GSP_LCD;
    if (strcmp(name, "hid:USER") == 0) return SVC_HID_USER;
    if (strcmp(name, "hid:SPVR") == 0) return SVC_HID_USER;   /* same module */
    if (strcmp(name, "APT:U") == 0) return SVC_APT_U;
    if (strcmp(name, "cfg:u") == 0) return SVC_CFG_U;
    if (strcmp(name, "ptm:u") == 0) return SVC_PTM_U;
    if (strcmp(name, "dsp::DSP") == 0) return SVC_DSP;
    if (strcmp(name, "y2r:u") == 0) return SVC_Y2R;
    if (strcmp(name, "ndsp:") == 0) return SVC_NDSP;
    if (strcmp(name, "soc:U") == 0) return SVC_SOC;
    if (strcmp(name, "ir:USER") == 0) return SVC_IR;
    if (strcmp(name, "mic:u") == 0) return SVC_MIC;
    if (strcmp(name, "cam:u") == 0) return SVC_CAM;
    if (strcmp(name, "ac:u") == 0) return SVC_AC;
    if (strcmp(name, "boss:U") == 0) return SVC_BOSS;
    if (strcmp(name, "boss:u") == 0) return SVC_BOSS;
    if (strcmp(name, "cecd:u") == 0) return SVC_CECD;
    if (strcmp(name, "news:u") == 0) return SVC_NEWS;
    if (strcmp(name, "ndm:u") == 0) return SVC_NDM;
    if (strcmp(name, "nwm::UDS") == 0) return SVC_NWM;
    if (strcmp(name, "frd:u") == 0) return SVC_FRD;
    if (strcmp(name, "am:u") == 0) return SVC_AM;
    if (strcmp(name, "ldr:ro") == 0) return SVC_LDR_RO;
    if (strcmp(name, "mvd:std") == 0) return SVC_MVD;
    if (strcmp(name, "nfc:u") == 0) return SVC_NFC;
    if (strcmp(name, "pxi:dev") == 0) return SVC_PXI;
    if (strcmp(name, "dlp:FKCL") == 0) return SVC_DLP;
    if (strcmp(name, "ssl:C") == 0) return SVC_SSL;
    if (strcmp(name, "http:C") == 0) return SVC_HTTP;
    return SVC_OTHER;
}

static int alloc_handle(int service, const char *name) {
    for (int i = 1; i < MAX_HANDLES; i++) {
        if (!g_handles[i].used) {
            memset(&g_handles[i], 0, sizeof(g_handles[i]));
            g_handles[i].used = 1;
            g_handles[i].service = service;
            g_handles[i].file = -1;
            g_handles[i].dir = -1;
            g_handles[i].alias = 0;
            g_handles[i].refs = 1;
            snprintf(g_handles[i].name, sizeof(g_handles[i].name), "%s", name ? name : "?");
            if (getenv("HLE_HDL_LOG")) printf("[hdl] %d = %s\n", i, g_handles[i].name);
            return i;
        }
    }
    return 0;
}

/* Kernel pseudo handles (Azahar kernel/handle_table.h):
 * 0xFFFF8000 = current thread, 0xFFFF8001 = current process. They are
 * mapped as permanent slots so that DuplicateHandle can share them. */
static uint32_t g_pseudo_thread = 0;
static uint32_t g_pseudo_process = 0;

static Handle *get_handle(uint32_t h) {
    if (h == 0xFFFF8000u || h == 0xFFFF8001u) {
        uint32_t *slot = (h == 0xFFFF8000u) ? &g_pseudo_thread : &g_pseudo_process;
        if (*slot == 0) {
            *slot = (uint32_t)alloc_handle(SVC_OTHER,
                                           (h == 0xFFFF8000u) ? "cur-thread" : "cur-proc");
            if (*slot == 0) return NULL;
            g_handles[*slot].kind = (h == 0xFFFF8000u) ? HK_THREAD : HK_PROCESS;
            g_handles[*slot].signaled = 1;
        }
        return &g_handles[*slot];
    }
    if (h == 0 || h >= (uint32_t)MAX_HANDLES) return NULL;
    if (!g_handles[h].used) return NULL;
    /* DuplicateHandle in Azahar (kernel/handle_table.cpp Duplicate) creates a
       second slot for the same kernel object. The alias therefore forwards
       to the canonical slot. */
    if (g_handles[h].alias != 0) {
        uint32_t canon = (uint32_t)g_handles[h].alias;
        if (canon >= (uint32_t)MAX_HANDLES || !g_handles[canon].used) return NULL;
        return &g_handles[canon];
    }
    return &g_handles[h];
}

/* Return the canonical slot of a handle value (without alias resolution). */
static int canonical_slot(uint32_t h) {
    if (h == 0xFFFF8000u || h == 0xFFFF8001u) {
        Handle *ph = get_handle(h);
        return ph ? (int)(ph - g_handles) : -1;
    }
    if (h == 0 || h >= (uint32_t)MAX_HANDLES) return -1;
    if (!g_handles[h].used) return -1;
    if (g_handles[h].alias != 0) return g_handles[h].alias;
    return (int)h;
}

/* Frees a handle slot. The object (file, event state, mutex ...)
   is destroyed only once no other slot refers to it
   (Azahar HandleTable::Close). */
static void boss_session_rekey(uint32_t from, uint32_t to);
static void close_handle_slot(uint32_t h) {
    Handle *s;
    if (h == 0 || h >= (uint32_t)MAX_HANDLES) return;
    s = &g_handles[h];
    if (!s->used) return;
    if (s->alias != 0) {
        int canon = s->alias;
        memset(s, 0, sizeof(*s));
        s->file = -1;
        s->dir = -1;
        if (canon > 0 && canon < MAX_HANDLES && g_handles[canon].used &&
            g_handles[canon].refs > 1)
            g_handles[canon].refs--;
        return;
    }
    if (s->refs > 1) {
        /* One alias becomes the new canonical slot; the remaining aliases
           are redirected (Azahar: the object stays alive). */
        int p = -1;
        for (int i = 1; i < MAX_HANDLES; i++) {
            if (g_handles[i].used && g_handles[i].alias == (int)h) { p = i; break; }
        }
        if (p > 0) {
            int refs = s->refs - 1;
            if (s->service == SVC_BOSS) boss_session_rekey(h, (uint32_t)p);
            g_handles[p] = *s;
            g_handles[p].alias = 0;
            g_handles[p].refs = refs;
            for (int i = 1; i < MAX_HANDLES; i++) {
                if (i != p && g_handles[i].used && g_handles[i].alias == (int)h)
                    g_handles[i].alias = p;
            }
            memset(s, 0, sizeof(*s));
            s->file = -1;
            s->dir = -1;
            return;
        }
    }
    /* A service's session state ends with its last handle. */
    if (s->service == SVC_BOSS) boss_session_rekey(h, 0);
    if (s->file >= 0 && s->file < MAX_FILES) {
        if (g_files[s->file].fp != NULL) fclose(g_files[s->file].fp);
        g_files[s->file].used = 0;
        g_files[s->file].fp = NULL;
    }
    if (s->dir >= 0) {
        fs_archive_dir_close(s->dir);
        s->dir = -1;
    }
    memset(s, 0, sizeof(*s));
    s->file = -1;
    s->dir = -1;
}

/* Typed kernel objects for HLE services (Azahar also creates them as
 * Mutex/Semaphore/Event, e.g. APT_U:Lock, APT:Notification). */
static uint32_t new_event_handle(const char *name, int reset_type) {
    uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, name);
    Handle *hh = get_handle(h);
    if (hh != NULL) { hh->kind = HK_EVENT; hh->reset_type = reset_type; }
    return h;
}

static uint32_t new_mutex_handle(const char *name, int initial_locked) {
    uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, name);
    Handle *hh = get_handle(h);
    if (hh != NULL) {
        hh->kind = HK_MUTEX;
        if (initial_locked) { hh->owner = 0xFFFFFFFFu; hh->lock_count = 1; }
    }
    return h;
}

static uint32_t new_semaphore_handle(const char *name, int initial, int maxc) {
    uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, name);
    Handle *hh = get_handle(h);
    if (hh != NULL) { hh->kind = HK_SEMAPHORE; hh->avail = initial; hh->max_count = maxc; }
    return h;
}

/* ---------- Kernel synchronization ---------- */

/* Result codes per Azahar core/hle/result.h */
#define RESULT_INVALID_HANDLE 0xD8E007F7u
#define RESULT_TIMEOUT        0x09401BFEu
#define RESULT_WRONG_THREAD   0xD8E0041Fu
#define RESULT_OUT_OF_RANGE   0xD8E007FDu
#define RESULT_NOT_AUTHORIZED 0xD9001BEAu

static uint64_t host_ns(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    /* Split so that t * 1e9 does not overflow (QPC clock ~10 MHz). */
    return (uint64_t)(t.QuadPart / freq.QuadPart) * 1000000000ull +
           (uint64_t)(t.QuadPart % freq.QuadPart) * 1000000000ull /
               (uint64_t)freq.QuadPart;
}

static uint64_t host_us(void) {
    return host_ns() / 1000ull;
}

/* Time base of all guest-visible clocks: wall clock, or in deterministic mode
 * the virtual time (vclock.h). The zero point is g_boot_ns in both cases. */
static uint64_t guest_ns(void) {
    return g_det ? g_vc.now_ns : host_ns();
}

/* Deterministic, baton holder only: queue the due VBlanks/DSP frames of the
 * virtual time as the clock threads do in normal operation. */
static void det_collect(void) {
    unsigned vbl, dsp;
    vclock_collect(&g_vc, &vbl, &dsp);
    if (vbl != 0) {
        InterlockedExchangeAdd(&g_vblank_req, (LONG)vbl);
        InterlockedOr(&g_ext_pending, EXT_VBLANK);
    }
    if (dsp != 0) {
        while (dsp-- != 0) audio_dsp_add_due();
        InterlockedOr(&g_ext_pending, EXT_DSP);
    }
}

/* Deterministic: the VBlank is taken over (display latched, PDC
 * signaled). The guest stands still until the host has picked up the image and
 * set the input for the next frames. The baton holder waits here;
 * GX commands are finished at this point (gx_drain). */
static void det_host_sync(void) {
    if (g_det_quit) return;
    SetEvent(g_det_frame_ev);
    while (!g_det_quit && WaitForSingleObject(g_det_ack_ev, 100) == WAIT_TIMEOUT) {
    }
}

/* System ticks as svcGetSystemTick: ARM11 core 268.111856 MHz
 * (Azahar core_timing.h BASE_CLOCK_RATE_ARM11). QPC provides the needed
 * resolution; GetTickCount64 (~15.6 ms) is too coarse for HID timestamps. */
#define SYSCLOCK_ARM11 268111856ull
/* Common time base with svcGetSystemTick (zero point g_boot_ns). */
static uint64_t host_system_ticks(void) {
    return ks_tick_from_ns(guest_ns() - g_boot_ns);
}

/* Thread id of the currently running guest thread (0 = main thread). */
static uint32_t cur_tid(ArmCpu *c) {
    if (c == g_main_cpu) return 0;
    for (int i = 0; i < 32; i++) {
        if (g_threads[i].used && g_threads[i].cpu == c) return (uint32_t)g_threads[i].id;
    }
    return 0;
}

/* Main thread: priority from the ExHeader (ARM11 SystemLocalCaps.priority,
 * ExHeader+0x20F of this title = 0x30; Azahar ThreadPrioDefault = 48, which is
 * also the value Azahar uses for missing ExHeaders). Ideal-
 * processor per ExHeader flags0 bits 0..1 = core 0 (AppCore). */
static int g_main_prio = (int)KS_PRIO_DEFAULT;
static int g_main_proc = 0;

/* Guest priority of the currently running thread. Main thread and unknown
 * CPUs run with the priority of the main thread. */
static int cur_prio(ArmCpu *c) {
    if (c == g_main_cpu) return g_main_prio;
    for (int i = 0; i < 32; i++) {
        if (g_threads[i].used && g_threads[i].cpu == c) return g_threads[i].prio;
    }
    return g_main_prio;
}

/* Processor id (0 = AppCore, 1 = SysCore) of the currently running thread.
 * The port runs all guest threads on one host thread; the id is
 * therefore informational only (svcGetCurrentProcessorNumber/GetThreadIdealProcessor)
 * and is not used to select a second core. */
static int cur_proc(ArmCpu *c) {
    if (c == g_main_cpu) return g_main_proc;
    for (int i = 0; i < 32; i++) {
        if (g_threads[i].used && g_threads[i].cpu == c) return g_threads[i].proc_id;
    }
    return g_main_proc;
}

static const char *handle_kind_name(const Handle *h) {
    switch (h->kind) {
    case HK_MUTEX: return "mutex";
    case HK_SEMAPHORE: return "semaphore";
    case HK_EVENT: return "event";
    case HK_TIMER: return "timer";
    case HK_THREAD: return "thread";
    case HK_ARBITER: return "arbiter";
    default: return "event(hle)";
    }
}

/* ShouldWait/Acquire as in Azahar kernel/{mutex,semaphore,event,timer}.cpp */
static int hs_should_wait(const Handle *h, uint32_t tid) {
    switch (h->kind) {
    case HK_MUTEX:
        return h->lock_count > 0 && h->owner != tid;
    case HK_SEMAPHORE:
        return h->avail <= 0;
    default:
        return !h->signaled;
    }
}

static void hs_acquire(Handle *h, uint32_t tid) {
    switch (h->kind) {
    case HK_MUTEX:
        if (h->lock_count == 0) {
            h->owner = tid;
            h->lock_count = 1;
        } else {
            h->lock_count++;
        }
        break;
    case HK_SEMAPHORE:
        if (h->avail > 0) h->avail--;
        break;
    case HK_EVENT:
    case HK_TIMER:
        if (h->reset_type != 1) h->signaled = 0;   /* OneShot/Pulse */
        break;
    case HK_THREAD:
        break;                                     /* stays signaled */
    default:
        h->signaled = 0;                           /* HLE event: OneShot */
        break;
    }
}

static void hs_signal(Handle *h) {
    h->signaled = 1;
}

/* Wait list for WaitSynchronization (Azahar kernel/wait_object.cpp
 * AddWaitingThread/GetHighestPriorityReadyThread). Each waiting thread
 * registers its handle list. A released object goes to the
 * highest-priority ready waiter (smallest priority value);
 * on a tie, the one registered first wins, i.e. the one that has been
 * waiting longer. This replaces the earlier "whoever checks first wins"
 * of the cooperative port. */
#define KWAIT_MAX 64
#define KWAIT_MAX_OBJS 32
typedef struct {
    volatile int used;
    int tid;
    int prio;
    int wait_all;
    int nobj;
    uint32_t seq;            /* entry order */
    int objs[KWAIT_MAX_OBJS];  /* canonical handle slots */
} KernelWaiter;
static KernelWaiter g_kwait[KWAIT_MAX];
static uint32_t g_kwait_seq = 0;
static unsigned long long g_kwait_lost = 0;   /* diagnostics */

static int kwait_register(uint32_t tid, int prio, int wait_all, const Handle **objs, int cnt) {
    for (int i = 0; i < KWAIT_MAX; i++) {
        if (!g_kwait[i].used) {
            g_kwait[i].tid = (int)tid;
            g_kwait[i].prio = prio;
            g_kwait[i].wait_all = wait_all;
            g_kwait[i].nobj = cnt > KWAIT_MAX_OBJS ? KWAIT_MAX_OBJS : cnt;
            g_kwait[i].seq = ++g_kwait_seq;
            for (int k = 0; k < g_kwait[i].nobj; k++)
                g_kwait[i].objs[k] = (int)(objs[k] - g_handles);
            g_kwait[i].used = 1;   /* publish last */
            return i;
        }
    }
    return -1;
}

static void kwait_unregister(int slot) {
    if (slot >= 0 && slot < KWAIT_MAX) g_kwait[slot].used = 0;
}

/* Is entry `slot` (still) owned by thread `tid`? */
static int kwait_owned(int slot, uint32_t tid) {
    return slot >= 0 && slot < KWAIT_MAX && g_kwait[slot].used &&
           (uint32_t)g_kwait[slot].tid == tid;
}

static void kwait_unregister_tid(uint32_t tid) {
    for (int i = 0; i < KWAIT_MAX; i++)
        if (g_kwait[i].used && (uint32_t)g_kwait[i].tid == tid) g_kwait[i].used = 0;
}

/* Can this waiter's request be fulfilled now? (Azahar ShouldWait for
 * each object; with wait_all, all must be ready.) */
static int kwait_ready(const KernelWaiter *w) {
    if (w->wait_all) {
        for (int k = 0; k < w->nobj; k++)
            if (hs_should_wait(&g_handles[w->objs[k]], (uint32_t)w->tid)) return 0;
        return 1;
    }
    for (int k = 0; k < w->nobj; k++)
        if (!hs_should_wait(&g_handles[w->objs[k]], (uint32_t)w->tid)) return 1;
    return 0;
}

static int kwait_shares(const KernelWaiter *w, const int *slots, int n) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < w->nobj; k++)
            if (w->objs[k] == slots[i]) return 1;
    return 0;
}

/* 1 = this thread may take the object; 0 = another registered
 * waiter has priority. */
static int kwait_self_wins(uint32_t tid, const int *slots, int n) {
    int best = -1;
    for (int i = 0; i < KWAIT_MAX; i++) {
        KernelWaiter *w = &g_kwait[i];
        if (!w->used) continue;
        if (!kwait_shares(w, slots, n)) continue;
        if (!kwait_ready(w)) continue;
        if (best < 0 || w->prio < g_kwait[best].prio ||
            (w->prio == g_kwait[best].prio && w->seq < g_kwait[best].seq))
            best = i;
    }
    return best < 0 || (uint32_t)g_kwait[best].tid == tid;
}

/* Core (processor_id) of a guest thread: 0 AppCore, 1 SysCore. */
static int proc_of_tid(uint32_t tid) {
    if (tid == 0) return g_main_proc;
    for (int i = 0; i < 32; i++)
        if (g_threads[i].used && (uint32_t)g_threads[i].id == tid) return g_threads[i].proc_id;
    return 0;
}

/* Signal expired timers (Azahar Timer::Signal). Polled by the
 * baton holder at scheduling points. g_timer_next_ns is the next
 * due time (deadline for idle); SetTimer lowers it. */
static uint64_t g_timer_next_ns = 0;   /* 0 = no timer active */
static void kernel_poll_timers(void) {
    uint64_t now = guest_ns();
    uint64_t next = 0;
    if (g_timer_next_ns == 0 || now < g_timer_next_ns) return;
    for (int i = 1; i < MAX_HANDLES; i++) {
        Handle *h = &g_handles[i];
        if (!h->used || h->kind != HK_TIMER || !h->timer_active) continue;
        if (now >= h->timer_due) {
            h->signaled = 1;
            if (h->timer_interval != 0) h->timer_due = now + h->timer_interval;
            else { h->timer_active = 0; continue; }
        }
        if (next == 0 || h->timer_due < next) next = h->timer_due;
    }
    g_timer_next_ns = next;
}

/* Waits for one or more objects. Return: 1 = success,
 * 0 = timeout/error (result set). If the request cannot be fulfilled
 * immediately, the thread enters ST_WAIT_SYNC and gives up the baton; the
 * scheduler selects it again only when its waiter is ready and wins
 * (sched_ready) or the deadline has been reached. */
static int hs_wait(ArmCpu *c, Handle **objs, int cnt, int wait_all,
                   uint64_t timeout_ns, int *out_idx, uint32_t *result) {
    uint32_t tid = cur_tid(c);
    int prio = cur_prio(c);
    int infinite = (timeout_ns == UINT64_MAX);
    uint64_t timeout_ns_eff = infinite ? 0 : timeout_ns;
    uint64_t start = guest_ns();
    int yielded = 0;
    int slots[KWAIT_MAX_OBJS];
    int wslot;
    int n = cnt > KWAIT_MAX_OBJS ? KWAIT_MAX_OBJS : cnt;

    for (int k = 0; k < n; k++) slots[k] = (int)(objs[k] - g_handles);
    /* Azahar AddWaitingThread: the thread is now in the wait list
       of every object; a later signaler wakes the highest-priority
       ready waiter, not the one that happens to poll first. */
    wslot = kwait_register(tid, prio, wait_all, (const Handle **)objs, n);

    for (;;) {
        int hit = -1;
        kernel_poll_timers();
        hid_poll();
        y2r_poll();
        if (wait_all) {
            int ok = 1;
            for (int k = 0; k < n; k++) {
                if (hs_should_wait(objs[k], tid)) { ok = 0; break; }
            }
            if (ok && kwait_self_wins(tid, slots, n)) {
                for (int k = 0; k < n; k++) hs_acquire(objs[k], tid);
                if (kwait_owned(wslot, tid)) kwait_unregister(wslot);
                *out_idx = -1;
                *result = 0;
                return 1;
            }
        } else {
            for (int k = 0; k < n; k++) {
                if (!hs_should_wait(objs[k], tid)) { hit = k; break; }
            }
            if (hit >= 0 && kwait_self_wins(tid, slots, n)) {
                if (g_wstat && objs[hit]->sig_us != 0) {
                    uint64_t lat = host_us() - objs[hit]->sig_us;
                    objs[hit]->sig_us = 0;
                    if (lat > 10000)
                        printf("[wstat] t=%llu tid=%u proc=%d wakeup %llu ms after DSP signal\n",
                               (unsigned long long)((host_ns() - g_boot_ns) / 1000000ull),
                               tid, proc_of_tid(tid), (unsigned long long)(lat / 1000));
                }
                hs_acquire(objs[hit], tid);
                if (kwait_owned(wslot, tid)) kwait_unregister(wslot);
                /* Azahar: an immediate hit reports the first index
                   (find_if), a wake-up from waiting reports the last index
                   of the same object (GetWaitObjectIndex via rbegin). */
                *out_idx = yielded ? ks_wait_index_last((const void *const *)objs, n, hit)
                                   : hit;
                *result = 0;
                return 1;
            }
        }
        if (!infinite && timeout_ns_eff == 0) {
            if (kwait_owned(wslot, tid)) kwait_unregister(wslot);
            *out_idx = -1;
            *result = RESULT_TIMEOUT;
            return 0;
        }
        if (!infinite && (guest_ns() - start) >= timeout_ns_eff) {
            if (kwait_owned(wslot, tid)) kwait_unregister(wslot);
            *out_idx = -1;
            *result = RESULT_TIMEOUT;
            if (getenv("HLE_WAITTMO_LOG") && g_waittmo_n < 200) {
                g_waittmo_n++;
                printf("[wtmo] t=%llu tid=%u blk=%08X lr=%08X ns=%llu elapsed_us=%llu\n",
                       (unsigned long long)((host_ns() - g_boot_ns) / 1000000ull),
                       tid, arm_last_block, c->r[14],
                       (unsigned long long)timeout_ns_eff,
                       (unsigned long long)((host_ns() - start) / 1000ull));
            }
            return 0;
        }
        yielded = 1;
        {
            SchedThread *self = t_self;
            if (self == NULL || !t_has_baton) { Sleep(0); continue; }
            /* Without a valid own entry, the thread would be "always ready" for the
               scheduler, or else follow a foreign waiter:
               re-register (finding 2026-11-26, see sched_ready). */
            if (!kwait_owned(wslot, tid)) {
                g_kwait_lost++;
                wslot = kwait_register(tid, prio, wait_all, (const Handle **)objs, n);
            }
            self->kw_slot = wslot;
            self->deadline_ns = infinite ? 0 : start + timeout_ns_eff;
            sched_set(self, ST_WAIT_SYNC);
            sched_block();
            self->kw_slot = -1;
            self->deadline_ns = 0;
        }
    }
}

/* ---------- IPC write accesses ---------- */

static void write_u32(ArmCpu *c, uint32_t addr, uint32_t value);
static void ipc_put(Ipc *r, uint32_t v) {
    r->buf[r->written++] = v;
}

static void ipc_put_handle(Ipc *r, uint32_t handle) {
    ipc_put(r, 0x10u);      /* MoveHandle descriptor */
    ipc_put(r, handle);
}

/* CopyHandle: the receiver gets its OWN handle to the same
 * kernel object (Azahar kernel/hle_ipc.cpp, CopyHandle -> HandleTable::
 * Create; the object lives as long as the service or client holds it). Previously
 * the port itself handed out the number of the service handle: when the guest closed
 * its copy (e.g. the DSP semaphore event when unloading the component before
 * a Library Applet), the service's object was destroyed, and a later
 * Get...Handle returned an orphaned, since reissued number
 * (err:f 0xD8E007F7 InvalidHandle). */
static void ipc_put_handle_copy(Ipc *r, uint32_t handle) {
    uint32_t out = handle;
    int canon = canonical_slot(handle);
    if (handle != 0 && canon > 0) {
        Handle *src = &g_handles[canon];
        int nh = alloc_handle(src->service, src->name);
        if (nh > 0) {
            Handle *n = &g_handles[nh];
            memset(n, 0, sizeof(*n));
            n->used = 1;
            n->file = -1;
            n->dir = -1;
            n->alias = canon;
            n->refs = 0;
            g_handles[canon].refs++;
            out = (uint32_t)nh;
        }
    }
    ipc_put(r, 0x00u);      /* CopyHandle descriptor */
    ipc_put(r, out);
}

/* Begins a reply. Layout as in Azahar IPC::RequestBuilder:
 * Word 0 : header (written only in ipc_finish)
 * Word 1 : result
 * then   : normal parameters
 * last   : translate parameters (buffer/handle descriptors)
 * ipc_begin() reserves only the header word; the first ipc_put() is
 * therefore already the result slot.  `normal`/`translate` are target values
 * (normal incl. result, translate incl. descriptor words). */
static void ipc_begin(Ipc *r, uint32_t cmd, int normal, int translate) {
    r->cmd = cmd;
    r->normal = normal;
    r->translate = translate;
    r->written = 1;
    r->buf[0] = 0;
}

static void ipc_finish(Ipc *r) {
    /* Derive the header from the words actually written, so that
       header and payload can never diverge. */
    int normal = r->written - 1 - r->translate;
    if (normal < 0) normal = 0;
    if (normal != r->normal && g_log) {
        static unsigned char warned[4096];
        unsigned key = (uint32_t)((r->cmd & 0xFFu) << 4) ^ (uint32_t)((r->cmd >> 8) & 0xFu);
        if (key < sizeof(warned) && !warned[key]) {
            warned[key] = 1;
            printf("[ipc] LAYOUT cmd=0x%04X: header normal=%d, written=%d (translate=%d)\n",
                   r->cmd, normal, r->normal, r->translate);
            fflush(stdout);
        }
    }
    r->buf[0] = ((r->cmd & 0xFFFFu) << 16) | ((uint32_t)(normal & 0x3F) << 6)
                | (uint32_t)(r->translate & 0x3F);
}

static void put_result(Ipc *r) {
    ipc_put(r, 0);      /* ResultSuccess */
}

static void generic_command(Ipc *r, int service);

/* ---------- Services ---------- */

static void srv_command(Ipc *r, uint32_t *p) {
    switch (r->cmd) {
        case 1: { /* RegisterClient: Result (Azahar MakeBuilder(1,0)) */
            ipc_begin(r, 1, 1, 0);
            put_result(r);
            break;
        }
        case 2: { /* EnableNotification: Result, CopyHandle(Semaphore)
                     Azahar sm/srv.cpp: MAX_PENDING_NOTIFICATIONS = 16. */
            uint32_t h = new_semaphore_handle("srv:notif", 0, 16);
            if (g_log) printf("[srv] EnableNotification -> %u\n", h);
            ipc_begin(r, 2, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, h);
            break;
        }
        case 3: { /* RegisterService(name[8], name_len, max_sessions): Result, MoveHandle */
            char name[9];
            memcpy(name, (const char *)p, 8);
            name[8] = 0;
            int h = alloc_handle(SVC_OTHER, name);
            if (g_log) printf("[srv] RegisterService \"%s\"\n", name);
            ipc_begin(r, 3, 1, 2);
            put_result(r);
            ipc_put_handle(r, (uint32_t)h);
            break;
        }
        case 4: { /* UnregisterService: Result */
            ipc_begin(r, 4, 1, 0);
            put_result(r);
            break;
        }
        case 5: { /* GetServiceHandle(name[8], name_len, flags): Result, MoveHandle */
            char name[9];
            memcpy(name, (const char *)p, 8);
            name[8] = 0;
            uint32_t name_len = p[2];
            if (name_len < 8) name[name_len] = 0;
            /* Azahar sm/srv.cpp: kMaxPortSize = 8 -> ResultInvalidNameSize
               (0xD9006405). */
            if (name_len > 8) {
                if (g_log) printf("[srv] GetServiceHandle name_len=%u -> 0xD9006405\n", name_len);
                ipc_begin(r, 5, 1, 0);
                ipc_put(r, 0xD9006405u);
                break;
            }
            {
                int svc = service_from_name(name);
                int h;
                if (svc == SVC_OTHER) {
                    /* Azahar sm/sm.cpp GetServicePort: ResultServiceNotRegistered
                       (0xD0406401). Azahar only waits with flags bit 0 for a
                       later registration; the port does not model a
                       registration service and reports the error immediately. */
                    if (g_log || getenv("HLE_SRV_NAMES")) {
                        printf("[srvname] \"%s\" unknown -> 0xD0406401\n", name);
                    }
                    ipc_begin(r, 5, 1, 0);
                    ipc_put(r, 0xD0406401u);
                    break;
                }
                h = alloc_handle(svc, name);
                if (svc == SVC_GSP_GPU) g_hle_gsp_handle = h;
                if (g_log || getenv("HLE_SRV_NAMES")) {
                    printf("[srvname] \"%s\" len=%u name8=%08X%08X blk=%08X lr=%08X -> %d (%s)\n",
                           name, name_len, p[1], p[0],
                           arm_last_block, g_cpu ? g_cpu->r[14] : 0u,
                           h, SERVICE_NAMES[svc]);
                }
                ipc_begin(r, 5, 1, 2);
                put_result(r);
                ipc_put_handle(r, (uint32_t)h);
            }
            break;
        }
        default:
            generic_command(r, SVC_SRV);
            break;
    }
}

static void generic_command(Ipc *r, int service);
static void hid_command(Ipc *r, uint32_t *p);
static void fs_command(Ipc *r, uint32_t *p);
static void file_command(Ipc *r, uint32_t *p);
static void cfg_command(Ipc *r, uint32_t *p);
static void dsp_command(Ipc *r, uint32_t *p);
static void gsp_command(Ipc *r, uint32_t *p);
static uint32_t g_cmdlist_addr = 0;
static uint32_t g_cmdlist_size = 0;

static void y2r_command(Ipc *r, uint32_t *p);


/* APT parameter queue (Azahar AppletManager::CancelAndSendParameter):
 * APT::Initialize creates, for the first registered applet, a
 * wakeup parameter (sender 0, signal 1) and signals the
 * parameter event. ReceiveParameter consumes it, GlanceParameter does not
 * (except DspSleep/DspWakeup). A parameter carries an object handle and
 * a buffer (StaticBuffer, e.g. CaptureBufferInfo or applet parameters). */
static uint32_t ipc_resp_static_buffer_addr(uint32_t *buf, int id);
#define APT_PARAM_MAX 0x1000
typedef struct {
    int used;
    uint32_t sender;
    uint32_t dest;
    uint32_t signal;
    uint32_t size;
    uint32_t object;              /* Handle (MoveHandle in the reply), 0 = none */
    uint8_t data[APT_PARAM_MAX];
} AptParam;
static AptParam g_apt_next_param;
static uint32_t g_apt_app_id = 0x300u;   /* app registered in APT::Initialize */

/* APT result codes (Azahar apt/errors.h, result.h; module Applet = 51). */
#define APT_RESULT_NO_DATA           0xC8A0CFEFu  /* 1007, InvalidState, Status */
#define APT_RESULT_NOT_FOUND         0xC880CFFAu  /* 1018, NotFound, Status */
#define APT_RESULT_PARAMETER_PRESENT 0xC8A0CC02u  /* 2, InvalidState, Status */
#define APT_RESULT_ALREADY_EXISTS    0xC8A0CFFCu  /* 1020, InvalidState, Status */
#define APT_RESULT_INVALID_SLOT      0xC8A0CC04u  /* 4, InvalidState, Status */
#define APT_RESULT_APPLET_NOT_SUPP   0xD8C0CFFAu  /* 1018, NotSupported, Permanent */
#define APT_SIGNAL_WAKEUP            0x1u
#define APT_SIGNAL_REQUEST           0x2u
#define APT_SIGNAL_RESPONSE          0x3u
#define APT_SIGNAL_DSP_SLEEP         0x8u
#define APT_SIGNAL_DSP_WAKEUP        0x9u
#define APT_SIGNAL_WAKEUP_BY_EXIT    0xAu
#define APT_SIGNAL_WAKEUP_BY_CANCEL  0xCu

/* Library applet slot (Azahar AppletSlot::LibraryApplet). The port models
 * library applets as HLE, like Azahar, without LLE applets: only the
 * error/EULA applet (ErrEula, IDs 0x206/0x406) that Azahar immediately
 * closes again (applets/erreula.cpp). Other IDs -> error, as in Azahar
 * CreateHLEApplet. */
#define APT_ERREULA_PARAM_SIZE 0xF80u    /* Azahar ErrEulaParam */
static struct {
    int registered;
    uint32_t applet_id;
    uint32_t parent;               /* last_library_launcher_slot */
    uint32_t fb_memory;            /* framebuffer shared memory of the applet */
    uint8_t param[APT_ERREULA_PARAM_SIZE];
} g_apt_lib;

static void apt_signal_param_event(uint32_t dest) {
    /* Azahar: parameter event of the destination slot; the port only knows the app's. */
    if (dest == g_apt_app_id && g_apt_param_ev != 0) {
        Handle *ph = get_handle(g_apt_param_ev);
        if (ph != NULL) ph->signaled = 1;
    }
}

static void apt_cancel_and_send(const AptParam *par);

/* ErrEula closes itself (Applet::CloseApplet -> PrepareToCloseLibraryApplet
 * (not_pause) -> CloseLibraryApplet): WakeupByExit with the parameter buffer
 * to the launcher, slot freed. */
static void apt_erreula_close(void) {
    static AptParam out;
    memset(&out, 0, sizeof(out));
    out.sender = g_apt_lib.applet_id;
    out.dest = g_apt_lib.parent;
    out.signal = APT_SIGNAL_WAKEUP_BY_EXIT;
    out.size = APT_ERREULA_PARAM_SIZE;
    memcpy(out.data, g_apt_lib.param, APT_ERREULA_PARAM_SIZE);
    g_apt_lib.registered = 0;
    apt_cancel_and_send(&out);
}

/* HLE applet receives a parameter (Azahar Applet::ReceiveParameter). */
static void apt_hle_applet_receive(const AptParam *par) {
    if (par->signal == APT_SIGNAL_WAKEUP) {
        /* ErrEula::Start: take over the parameter, confirm the Agree dialog,
           close immediately (no display). */
        uint32_t n = par->size < APT_ERREULA_PARAM_SIZE ? par->size : APT_ERREULA_PARAM_SIZE;
        int32_t code = 0;
        memset(g_apt_lib.param, 0, sizeof(g_apt_lib.param));
        memcpy(g_apt_lib.param, par->data, n);
        memcpy(&code, g_apt_lib.param + 4, 4);
        if (g_apt_lib.param[0] == 5u) {   /* DisplayType::Agree -> result = 1 */
            uint32_t one = 1;
            memcpy(g_apt_lib.param + 0xF70, &one, 4);
        }
        printf("[apt] error applet 0x%03X: display type=%u error_code=%d (0x%08X) - "
               "HLE closes immediately (like Azahar)\n",
               g_apt_lib.applet_id, g_apt_lib.param[0], code, (uint32_t)code);
        fflush(stdout);
        apt_erreula_close();
        return;
    }
    if (par->signal == APT_SIGNAL_WAKEUP_BY_CANCEL) {
        apt_erreula_close();
        return;
    }
    if (par->signal != APT_SIGNAL_REQUEST) {
        printf("[apt] HLE applet 0x%03X: signal %u not supported\n",
               g_apt_lib.applet_id, par->signal);
        return;
    }
    /* ReceiveParameterImpl: Request (CaptureBufferInfo) -> Response with
       a SharedMemory object for the applet's framebuffer. */
    {
        static AptParam out;
        /* Azahar creates a new SharedMemory block per request; the
           launcher receives it via MoveHandle and closes it itself. */
        g_apt_lib.fb_memory = (uint32_t)alloc_handle(SVC_OTHER, "memoryblock");
        memset(&out, 0, sizeof(out));
        out.sender = g_apt_lib.applet_id;
        out.dest = g_apt_lib.parent;
        out.signal = APT_SIGNAL_RESPONSE;
        out.object = g_apt_lib.fb_memory;
        apt_cancel_and_send(&out);
    }
}

static void apt_cancel_and_send(const AptParam *par) {
    if (g_log) printf("[apt] Parameter 0x%03X -> 0x%03X signal=%u size=%u obj=%u\n",
                      par->sender, par->dest, par->signal, par->size, par->object);
    if (g_apt_lib.registered && par->dest == g_apt_lib.applet_id) {
        apt_hle_applet_receive(par);
        return;
    }
    g_apt_next_param = *par;
    g_apt_next_param.used = 1;
    apt_signal_param_event(par->dest);
}

static uint32_t apt_send_parameter(const AptParam *par) {
    if (g_apt_next_param.used) return APT_RESULT_PARAMETER_PRESENT;
    apt_cancel_and_send(par);
    return 0;
}

/* Copy request StaticBuffer {descriptor, address} into a parameter. */
static void apt_param_from_static(AptParam *par, uint32_t dsc, uint32_t addr) {
    uint32_t n = dsc >> 14;
    if (n > APT_PARAM_MAX) n = APT_PARAM_MAX;
    if (addr == 0 || g_cpu == NULL || (addr & 0x1FFFFFFFu) + n > g_cpu->mem_size) n = 0;
    if (n) memcpy(par->data, g_cur_mem + (addr & 0x1FFFFFFFu), n);
    par->size = n;
}

static void apt_command(Ipc *r, uint32_t *p) {
    switch (r->cmd) {
        case 1: { /* GetLockHandle: Result, AppletAttributes, State, CopyHandle(Lock) */
            uint32_t attrs = (r->normal >= 1) ? p[0] : 0u;
            if (g_apt_lock_handle == 0)
                g_apt_lock_handle = new_mutex_handle("apt-lock", 0);
            /* Azahar (apt.cpp): MakeBuilder(3,2), Push(ResultSuccess,
               corrected_attributes, state), PushCopyObjects(lock). */
            ipc_begin(r, 1, 3, 2);
            put_result(r);
            ipc_put(r, attrs);      /* corrected AppletAttributes */
            ipc_put(r, 0u);         /* state */
            ipc_put_handle_copy(r, g_apt_lock_handle);
            break;
        }
        case 2: { /* Initialize: Result, CopyHandle(Notification), CopyHandle(Parameter) */
            uint32_t app_id = (r->normal >= 1) ? p[0] : 0x300u;
            if (!g_apt_initialized) {
                g_apt_app_id = app_id;
                g_apt_notif_handle = new_event_handle("apt-notif", 0);
                g_apt_param_ev = new_event_handle("apt-param", 0);
                /* Azahar AppletManager::Initialize -> SendParameter(Wakeup):
                   the first registered applet immediately receives a
                   wakeup parameter (sender 0, signal 1, size 0), and the
                   parameter event is signaled. */
                memset(&g_apt_next_param, 0, sizeof(g_apt_next_param));
                g_apt_next_param.used = 1;
                g_apt_next_param.sender = 0;
                g_apt_next_param.dest = app_id;
                g_apt_next_param.signal = 1;   /* SignalType::Wakeup */
                g_apt_next_param.size = 0;
                {
                    Handle *ph = get_handle(g_apt_param_ev);
                    if (ph != NULL) ph->signaled = 1;
                }
                g_apt_initialized = 1;
            }
            /* Azahar: MakeBuilder(1,3), PushCopyObjects(notif, param). */
            ipc_begin(r, 2, 1, 3);
            put_result(r);
            ipc_put(r, (1u << 26));   /* CopyHandle descriptor, 2 handles */
            ipc_put(r, g_apt_notif_handle);
            ipc_put(r, g_apt_param_ev);
            break;
        }
        case 3: case 4: case 0x28: { /* Enable / Finalize / CloseLibraryApplet */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 5: { /* GetAppletManInfo: Result + 4 AppletIDs */
            ipc_begin(r, 5, 5, 0);
            put_result(r);
            ipc_put(r, 1);         /* active applet position */
            ipc_put(r, 0x101);     /* requested applet id */
            ipc_put(r, 0x101);     /* home menu applet id */
            ipc_put(r, 0x100);     /* active applet id */
            break;
        }
        case 9: { /* IsRegistered: Result + bool */
            /* Library applets (0x2xx/0x4xx): only the occupied HLE slot is
               registered (Azahar AppletManager::IsRegistered). Other IDs, as
               before, count as registered. */
            uint32_t id = (r->normal >= 1) ? p[0] : 0u;
            uint32_t reg = 1;
            if ((id & 0xF00u) == 0x200u || (id & 0xF00u) == 0x400u)
                reg = (g_apt_lib.registered && g_apt_lib.applet_id == id) ? 1u : 0u;
            ipc_begin(r, 9, 2, 0);
            put_result(r);
            ipc_put(r, reg);
            break;
        }
        case 0x0C: { /* SendParameter(src, dst, signal, size, Handle, StaticBuffer) */
            static AptParam par;
            uint32_t res;
            memset(&par, 0, sizeof(par));
            par.sender = p[0];
            par.dest = p[1];
            par.signal = p[2];
            if (r->translate >= 4) {
                par.object = p[r->normal + 1];
                apt_param_from_static(&par, p[r->normal + 2], p[r->normal + 3]);
            }
            res = apt_send_parameter(&par);
            ipc_begin(r, 0x0C, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x18: { /* PrepareToStartLibraryApplet(applet_id) */
            uint32_t id = p[0];
            uint32_t res = 0;
            if (g_apt_next_param.used) {
                res = APT_RESULT_PARAMETER_PRESENT;
            } else if (g_apt_lib.registered) {
                res = APT_RESULT_ALREADY_EXISTS;
            } else if (id == 0x206u || id == 0x406u) {
                memset(&g_apt_lib.param, 0, sizeof(g_apt_lib.param));
                g_apt_lib.registered = 1;
                g_apt_lib.applet_id = id;
                g_apt_lib.parent = g_apt_app_id;
            } else {
                res = APT_RESULT_APPLET_NOT_SUPP;
                printf("[apt] library applet 0x%03X is not emulated -> %08X\n", id, res);
            }
            if (g_log) printf("[apt] PrepareToStartLibraryApplet 0x%03X -> %08X\n", id, res);
            ipc_begin(r, 0x18, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x1E: { /* StartLibraryApplet(applet_id, size, Handle, StaticBuffer) */
            static AptParam par;
            uint32_t res;
            memset(&par, 0, sizeof(par));
            par.sender = g_apt_lib.registered ? g_apt_lib.parent : g_apt_app_id;
            par.dest = p[0];
            par.signal = APT_SIGNAL_WAKEUP;
            if (r->translate >= 4) {
                par.object = p[r->normal + 1];
                apt_param_from_static(&par, p[r->normal + 2], p[r->normal + 3]);
            }
            res = apt_send_parameter(&par);
            if (g_log) printf("[apt] StartLibraryApplet 0x%03X size=%u -> %08X\n", p[0], par.size, res);
            ipc_begin(r, 0x1E, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x3B: { /* CancelLibraryApplet(app_exiting) */
            uint32_t res;
            if (g_apt_next_param.used) {
                res = APT_RESULT_PARAMETER_PRESENT;
            } else if (!g_apt_lib.registered) {
                res = APT_RESULT_INVALID_SLOT;
            } else {
                static AptParam par;
                memset(&par, 0, sizeof(par));
                par.sender = g_apt_lib.parent;
                par.dest = g_apt_lib.applet_id;
                par.signal = APT_SIGNAL_WAKEUP_BY_CANCEL;
                res = apt_send_parameter(&par);
            }
            ipc_begin(r, 0x3B, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x3E:     /* ReplySleepQuery(app_id, reply): Azahar acknowledges */
        case 0x40: {   /* SendCaptureBufferInfo(size, StaticBuffer) */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0B: { /* InquireNotification: Result + SignalType */
            ipc_begin(r, 0x0B, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x0D: case 0x0E: { /* ReceiveParameter / GlanceParameter */
            /* Azahar (apt.cpp): MakeBuilder(4,4)
               Push(ResultSuccess, sender_id, signal, size),
               PushMoveObjects(object), PushStaticBuffer(buffer, 0); the
               buffer is always sent with the requested size.
               Without a parameter NoData, wrong destination NotFound (MakeBuilder(1,0)).
               GlanceParameter (0x000E) consumes only DspSleep/DspWakeup,
               ReceiveParameter (0x000D) always. */
            uint32_t app_id = (r->normal >= 1) ? p[0] : 0u;
            uint32_t buffer_size = (r->normal >= 2) ? p[1] : 0u;
            uint32_t res_addr = ipc_resp_static_buffer_addr(r->buf, 0);
            uint32_t res_cap = r->buf[0x40] >> 14;
            if (!g_apt_next_param.used || g_apt_next_param.dest != app_id) {
                ipc_begin(r, r->cmd, 1, 0);
                ipc_put(r, g_apt_next_param.used ? APT_RESULT_NOT_FOUND : APT_RESULT_NO_DATA);
                break;
            }
            {
                static AptParam par;
                uint32_t size, out_n = buffer_size;
                par = g_apt_next_param;
                size = (par.size < buffer_size) ? par.size : buffer_size;
                if (r->cmd == 0x000D || par.signal == APT_SIGNAL_DSP_SLEEP ||
                    par.signal == APT_SIGNAL_DSP_WAKEUP) {
                    g_apt_next_param.used = 0;
                    if (g_apt_param_ev != 0) {
                        Handle *ph = get_handle(g_apt_param_ev);
                        if (ph != NULL && ph->reset_type != 1) ph->signaled = 0;
                    }
                }
                if (out_n > res_cap) out_n = res_cap;
                if (res_addr != 0 && g_cpu != NULL &&
                    (res_addr & 0x1FFFFFFFu) + out_n <= g_cpu->mem_size) {
                    uint8_t *dst = g_cur_mem + (res_addr & 0x1FFFFFFFu);
                    memset(dst, 0, out_n);
                    memcpy(dst, par.data, size < out_n ? size : out_n);
                } else {
                    out_n = 0;
                }
                ipc_begin(r, r->cmd, 4, 4);
                put_result(r);
                ipc_put(r, par.sender);
                ipc_put(r, par.signal);
                ipc_put(r, size);
                ipc_put_handle(r, par.object);   /* MoveHandle (0 = no object) */
                ipc_put(r, (2u | ((out_n & 0x3FFFFu) << 14)));
                ipc_put(r, res_addr);
                if (g_log) printf("[apt] %s -> sender=0x%03X signal=%u size=%u obj=%u\n",
                                  r->cmd == 0x0D ? "ReceiveParameter" : "GlanceParameter",
                                  par.sender, par.signal, size, par.object);
            }
            break;
        }
        case 0x43: { /* NotifyToWait: Result */
            ipc_begin(r, 0x43, 1, 0);
            put_result(r);
            break;
        }
        case 0x4B: { /* AppletUtility: Result, UtilityResult, StaticBuffer(out) */
            uint32_t utility = (r->normal >= 1) ? p[0] : 0u;
            uint32_t out_size = (r->normal >= 3) ? p[2] : 0u;
            uint32_t dsc_flags = (r->translate >= 2) ? p[r->normal] : 2u;
            uint32_t dsc_addr = (r->translate >= 2) ? p[r->normal + 1] : 0u;
            (void)dsc_flags;
            if (dsc_addr != 0u && out_size != 0u && g_cpu != NULL) {
                uint32_t off = dsc_addr & 0x1FFFFFFFu;
                if (off + out_size <= g_cpu->mem_size) {
                    memset(g_cpu->mem + off, 0, out_size);
                    /* Azahar (apt.cpp, AppletUtility): command 0x6
                       (TryLockTransition) reports success in out[0], so that
                       the app does not run into the error path. */
                    if (utility == 0x6u)
                        g_cpu->mem[off] = 1;
                }
            }
            ipc_begin(r, 0x4B, 2, 2);
            put_result(r);
            ipc_put(r, 0);           /* Utility function result */
            ipc_put(r, dsc_flags);   /* StaticBuffer descriptor */
            ipc_put(r, dsc_addr);
            break;
        }
        case 0x4F: { /* SetAppCpuTimeLimit: Result */
            ipc_begin(r, 0x4F, 1, 0);
            put_result(r);
            break;
        }
        case 0x50: { /* GetAppCpuTimeLimit: Result + Limit */
            ipc_begin(r, 0x50, 2, 0);
            put_result(r);
            ipc_put(r, 0x1Eu);      /* 30 % */
            break;
        }
        default:
            generic_command(r, SVC_APT_U);
            break;
    }
}

/* ---------- HID (hid:USER / hid:SPVR) ----------
 * Layout and pure ring-buffer logic live in runtime/platform/hid_ring.h
 * (Azahar core/hle/service/hid/hid.h resp. hid.cpp). The ring buffers are kept in
 * a host shadow buffer. As soon as the guest maps the shared-memory block
 * via svcMapMemoryBlock, after each update only the ring regions written by
 * Azahar (HID_RING_RANGES) are copied there. */
/* Azahar hid.h: BASE_CLOCK_RATE_ARM11 / 234, /104, /101 (empirically). */
#define HID_PAD_TICKS_PERIOD   (SYSCLOCK_ARM11 / 234u)
#define HID_ACC_TICKS_PERIOD   (SYSCLOCK_ARM11 / 104u)
#define HID_GYRO_TICKS_PERIOD  (SYSCLOCK_ARM11 / 101u)

/* Rest position of the motion emulator (Azahar input_common/motion_emu.cpp: gravity
 * (0,-1,0) in 3DS coordinates, hid.cpp multiplies by accelerometer_coef
 * 512). Without motion input the device lies flat, so y = -512. */
#define HID_ACCEL_REST_X  (0)
#define HID_ACCEL_REST_Y  (-512)
#define HID_ACCEL_REST_Z  (0)

typedef struct {
    int initialized;
    uint32_t shmem;                 /* handle of the shared-memory block */
    uint32_t events[5];             /* Pad0, Pad1, Accel, Gyro, DebugPad */
    HidRing ring;                   /* indices/ticks/averaging (hid_ring.h) */
    uint64_t pad_due, acc_due, gyro_due;
    int enable_acc, enable_gyro;
    int guest_mapped;
    uint32_t guest_addr;
    uint64_t pad_updates;
    uint8_t shadow[HID_SHMEM_SIZE];
} HidState;

static HidState g_hid;
static SRWLOCK g_hid_srw = SRWLOCK_INIT;
/* Own mutex only for the host input buffer: window/main thread
 * write here, hid_poll reads it as baton holder. */
static SRWLOCK g_hid_in_srw = SRWLOCK_INIT;
static HleHidInput g_hid_input;
/* Lua mods (input.set): override of individual fields until
 * the next VBlank, set at a safe point (mods_frame), protected
 * like g_hid_input. Without mods always empty. */
static MluaInputOverride g_hid_mod_ov;
static int g_hid_log = -1;

static uint32_t hid_rd32(const HidState *s, uint32_t off) {
    uint32_t v = 0;
    memcpy(&v, s->shadow + off, 4);
    return v;
}

static void hid_signal_event(int which) {
    Handle *hh = get_handle(g_hid.events[which]);
    if (hh != NULL) hh->signaled = 1;
}

/* Signals the events that a ring update reported. */
static void hid_signal_events(uint32_t ev) {
    if (ev & HID_RING_EV_PAD0) hid_signal_event(0);
    if (ev & HID_RING_EV_PAD1) hid_signal_event(1);
    if (ev & HID_RING_EV_ACCEL) hid_signal_event(2);
    if (ev & HID_RING_EV_GYRO) hid_signal_event(3);
}

static void hid_update_pad_locked(uint64_t tick) {
    HidRingInput in;
    AcquireSRWLockShared(&g_hid_in_srw);
    in = g_hid_input;
    mlua_apply_override(&in, &g_hid_mod_ov);
    ReleaseSRWLockShared(&g_hid_in_srw);
    g_hid.pad_updates++;
    hid_signal_events(hid_ring_write_pad(&g_hid.ring, g_hid.shadow,
                                        &in, (int64_t)tick));
}

static void hid_update_acc_locked(uint64_t tick) {
    /* Without motion input: gravitational acceleration at rest (Azahar). */
    hid_signal_events(hid_ring_write_accel(&g_hid.ring, g_hid.shadow,
                                           HID_ACCEL_REST_X, HID_ACCEL_REST_Y,
                                           HID_ACCEL_REST_Z, (int64_t)tick));
}

static void hid_update_gyro_locked(uint64_t tick) {
    hid_signal_events(hid_ring_write_gyro(&g_hid.ring, g_hid.shadow,
                                          0, 0, 0, (int64_t)tick));
}

/* Copies exactly the ring regions that Azahar updates in the shared memory.
 * The caller holds the baton and g_hid_srw: guest memory is only
 * written by the baton holder. */
static void hid_copy_to_guest_locked(void) {
    uint32_t off;
    if (!g_hid.guest_mapped || g_cpu == NULL) return;
    off = g_hid.guest_addr & 0x1FFFFFFFu;
    if ((uint64_t)off + HID_SHMEM_SIZE > g_cpu->mem_size) return;
    for (size_t i = 0; i < HID_RING_RANGE_COUNT; i++) {
        uint32_t o = HID_RING_RANGES[i].offset;
        memcpy(g_cpu->mem + off + o, g_hid.shadow + o, HID_RING_RANGES[i].length);
    }
}

/* Handles the update times (Azahar CoreTiming: pad_update_ticks etc.).
 * Called by the baton holder from hle_pump, hs_wait, the idle loop and the
 * VBlank processing; missed periods are caught up. Only
 * the baton holder may copy the shadow into guest shared memory. */
static void hid_poll(void) {
    uint64_t now;
    int guard;
    if (!g_hid.initialized) return;
    /* Writes guest shared memory: baton holder only. */
    if (!t_has_baton) return;
    now = host_system_ticks();

    AcquireSRWLockExclusive(&g_hid_srw);
    guard = 0;
    while (now >= g_hid.pad_due && guard++ < 64) {
        hid_update_pad_locked(g_hid.pad_due);
        g_hid.pad_due += HID_PAD_TICKS_PERIOD;
    }
    if (g_hid.pad_due < now) g_hid.pad_due = now + HID_PAD_TICKS_PERIOD;

    guard = 0;
    while (g_hid.enable_acc > 0 && now >= g_hid.acc_due && guard++ < 64) {
        hid_update_acc_locked(g_hid.acc_due);
        g_hid.acc_due += HID_ACC_TICKS_PERIOD;
    }
    if (g_hid.acc_due < now) g_hid.acc_due = now + HID_ACC_TICKS_PERIOD;

    guard = 0;
    while (g_hid.enable_gyro > 0 && now >= g_hid.gyro_due && guard++ < 64) {
        hid_update_gyro_locked(g_hid.gyro_due);
        g_hid.gyro_due += HID_GYRO_TICKS_PERIOD;
    }
    if (g_hid.gyro_due < now) g_hid.gyro_due = now + HID_GYRO_TICKS_PERIOD;

    hid_copy_to_guest_locked();
    if (g_hid_log < 0) g_hid_log = getenv("HLE_HID_LOG") ? 1 : 0;
    if (g_hid_log && g_hid.pad_updates != 0u && (g_hid.pad_updates % 234u) == 0u) {
        static uint64_t last_logged = 0;
        if (g_hid.pad_updates != last_logged) {
            uint32_t ti = hid_rd32(&g_hid, HID_TOUCH_INDEX) % HID_TOUCH_ENTRIES;
            uint32_t te = HID_TOUCH_ENTRIES_OFF + ti * 8u;
            uint32_t vx = hid_rd32(&g_hid, te + 4u);
            uint16_t tx = 0, ty = 0;
            last_logged = g_hid.pad_updates;
            memcpy(&tx, g_hid.shadow + te, 2);
            memcpy(&ty, g_hid.shadow + te + 2, 2);
            printf("[hid] pads=%llu pad_idx=%u state=%08X pad_ticks=%lld touch_idx=%u "
                   "valid=%u pos=(%u,%u) acc_idx=%u gyro_idx=%u\n",
                   (unsigned long long)g_hid.pad_updates,
                   hid_rd32(&g_hid, HID_PAD_INDEX), hid_rd32(&g_hid, HID_PAD_CURRENT),
                   (long long)g_hid.ring.pad_ticks, ti, vx & 1u, tx, ty,
                   hid_rd32(&g_hid, HID_ACC_INDEX), hid_rd32(&g_hid, HID_GYRO_INDEX));
            fflush(stdout);
        }
    }
    ReleaseSRWLockExclusive(&g_hid_srw);
}

/* Host threads (window/main thread) write only into this host buffer,
 * never into guest memory. It is applied exclusively in hid_poll, under
 * control of the baton holder. */
void hle_hid_set_input(const HleHidInput *in) {
    if (in == NULL) return;
    AcquireSRWLockExclusive(&g_hid_in_srw);
    g_hid_input = *in;
    ReleaseSRWLockExclusive(&g_hid_in_srw);
}

/* Lua mods: guest memory via the checked accesses (arm_mem_read/
 * arm_mem_write, bus alias as there). Outside guest memory: 0, the
 * mod gets a Lua error. Only called at a safe point. */
static int mods_mem_read(void *ctx, uint32_t addr, int size, uint32_t *out) {
    uint32_t a = addr >= 0x20000000u ? (addr & 0x1FFFFFFFu) : addr;
    (void)ctx;
    if (g_main_cpu == NULL || (uint64_t)a + (uint64_t)size > g_main_cpu->mem_size) return 0;
    *out = arm_mem_read(g_main_cpu, addr, size);
    return 1;
}

static int mods_mem_write(void *ctx, uint32_t addr, int size, uint32_t val) {
    uint32_t a = addr >= 0x20000000u ? (addr & 0x1FFFFFFFu) : addr;
    (void)ctx;
    if (g_main_cpu == NULL || (uint64_t)a + (uint64_t)size > g_main_cpu->mem_size) return 0;
    arm_mem_write(g_main_cpu, addr, size, val);
    return 1;
}

static const MluaMemOps g_mods_mem = {NULL, mods_mem_read, mods_mem_write};

/* Lua on_frame at a safe point (VBlank branch of sched_service, all
 * other guest threads parked, deterministic after det_host_sync): the
 * input the game would see without mods goes to the scripts; their
 * override applies until the next VBlank to every pad update. Lua
 * does not run any guest blocks; the virtual time remains untouched. */
static void mods_frame(void) {
    HidRingInput base;
    MluaInputOverride ov;
    AcquireSRWLockShared(&g_hid_in_srw);
    base = g_hid_input;
    ReleaseSRWLockShared(&g_hid_in_srw);
    mlua_frame(g_gsp_guest_frames, guest_ns() - g_boot_ns, &base, &ov);
    AcquireSRWLockExclusive(&g_hid_in_srw);
    g_hid_mod_ov = ov;
    ReleaseSRWLockExclusive(&g_hid_in_srw);
}

static void hid_map_guest(uint32_t addr) {
    AcquireSRWLockExclusive(&g_hid_srw);
    g_hid.guest_addr = addr;
    g_hid.guest_mapped = 1;
    hid_copy_to_guest_locked();
    ReleaseSRWLockExclusive(&g_hid_srw);
    if (getenv("HLE_MAP_LOG"))
        printf("[hid] shared memory mapped at 0x%08X\n", addr);
}

static void hid_unmap_guest(uint32_t addr) {
    AcquireSRWLockExclusive(&g_hid_srw);
    if (g_hid.guest_mapped && (g_hid.guest_addr & 0x1FFFFFFFu) == (addr & 0x1FFFFFFFu))
        g_hid.guest_mapped = 0;
    ReleaseSRWLockExclusive(&g_hid_srw);
}

/* Azahar creates the shared memory and the five events when the module is set up; all
 * hid sessions (hid:USER and hid:SPVR) share them. */
static void hid_init_once(void) {
    static const char *names[5] = {
        "hid-pad0", "hid-pad1", "hid-accel", "hid-gyro", "hid-debugpad"
    };
    uint64_t now;
    if (g_hid.initialized) return;
    memset(&g_hid, 0, sizeof(g_hid));
    g_hid.shmem = (uint32_t)alloc_handle(SVC_OTHER, "hid-shmem");
    for (int i = 0; i < 5; i++) g_hid.events[i] = new_event_handle(names[i], 0);
    now = host_system_ticks();
    g_hid.pad_due = now + HID_PAD_TICKS_PERIOD;
    g_hid.acc_due = now + HID_ACC_TICKS_PERIOD;
    g_hid.gyro_due = now + HID_GYRO_TICKS_PERIOD;
    g_hid.initialized = 1;
}

static void hid_command(Ipc *rp, uint32_t *p) {
    (void)p;
    switch (rp->cmd) {
        case 0x000A: { /* GetIPCHandles: Result, CopyHandle(SharedMem + 5 Events) */
            /* Azahar (hid.cpp): MakeBuilder(1,7), PushCopyObjects(shared_mem,
               event_pad_or_touch_1, event_pad_or_touch_2, event_accelerometer,
               event_gyroscope, event_debug_pad). The objects exist
               once per HID module; every session gets the same handles. */
            hid_init_once();
            ipc_begin(rp, 0x000A, 1, 7);
            put_result(rp);
            ipc_put(rp, (5u << 26));       /* CopyHandle descriptor, 6 handles */
            ipc_put(rp, g_hid.shmem);
            for (int i = 0; i < 5; i++) ipc_put(rp, g_hid.events[i]);
            if (g_log) printf("[hid] GetIPCHandles -> shm=%u ev=%u/%u/%u/%u/%u\n",
                              g_hid.shmem, g_hid.events[0], g_hid.events[1],
                              g_hid.events[2], g_hid.events[3], g_hid.events[4]);
            break;
        }
        case 0x0011: { /* EnableAccelerometer (Azahar: counter, planned from 1) */
            hid_init_once();
            ipc_begin(rp, rp->cmd, 1, 0);
            put_result(rp);
            AcquireSRWLockExclusive(&g_hid_srw);
            if (g_hid.enable_acc++ == 0)
                g_hid.acc_due = host_system_ticks() + HID_ACC_TICKS_PERIOD;
            ReleaseSRWLockExclusive(&g_hid_srw);
            break;
        }
        case 0x0012: { /* DisableAccelerometer */
            ipc_begin(rp, rp->cmd, 1, 0);
            put_result(rp);
            AcquireSRWLockExclusive(&g_hid_srw);
            if (g_hid.enable_acc > 0) g_hid.enable_acc--;
            ReleaseSRWLockExclusive(&g_hid_srw);
            break;
        }
        case 0x0013: { /* EnableGyroscopeLow */
            hid_init_once();
            ipc_begin(rp, rp->cmd, 1, 0);
            put_result(rp);
            AcquireSRWLockExclusive(&g_hid_srw);
            if (g_hid.enable_gyro++ == 0)
                g_hid.gyro_due = host_system_ticks() + HID_GYRO_TICKS_PERIOD;
            ReleaseSRWLockExclusive(&g_hid_srw);
            break;
        }
        case 0x0014: { /* DisableGyroscopeLow */
            ipc_begin(rp, rp->cmd, 1, 0);
            put_result(rp);
            AcquireSRWLockExclusive(&g_hid_srw);
            if (g_hid.enable_gyro > 0) g_hid.enable_gyro--;
            ReleaseSRWLockExclusive(&g_hid_srw);
            break;
        }
        case 0x0015: { /* GetGyroscopeLowRawToDpsCoefficient: Result + f32 */
            float coef = 14.375f;   /* Azahar hid.cpp gyroscope_coef */
            uint32_t bits;
            memcpy(&bits, &coef, 4);
            ipc_begin(rp, 0x0015, 2, 0);
            put_result(rp);
            ipc_put(rp, bits);
            break;
        }
        case 0x0016: { /* GetGyroscopeLowCalibrateParam: 3x {0,+6700,-6700} */
            /* Azahar hid.h GyroscopeCalibrateParam, param_unit = 6700. */
            uint16_t pos = (uint16_t)6700, neg = (uint16_t)(int16_t)-6700;
            ipc_begin(rp, 0x0016, 6, 0);
            put_result(rp);
            ipc_put(rp, ((uint32_t)pos << 16) | 0u);   /* x.zero, x.pos */
            ipc_put(rp, ((uint32_t)0u << 16) | neg);   /* x.neg, y.zero */
            ipc_put(rp, ((uint32_t)neg << 16) | pos);  /* y.pos, y.neg */
            ipc_put(rp, ((uint32_t)pos << 16) | 0u);   /* z.zero, z.pos */
            ipc_put(rp, (uint32_t)neg);                /* z.neg + Padding */
            break;
        }
        case 0x0017: { /* GetSoundVolume: Result + u8 */
            /* Azahar: (u8)(0x3F * Settings::volume) = 0x3F at full volume. */
            ipc_begin(rp, 0x0017, 2, 0);
            put_result(rp);
            ipc_put(rp, 0x3F);
            break;
        }
        default:
            generic_command(rp, SVC_HID_USER);
            break;
    }
}

/* Searches the command buffer for a path string (ASCII or UTF-16LE). */
static int find_path(const uint32_t *buf, char *out, int out_size) {
    const uint8_t *base = (const uint8_t *)buf;
    int best_len = 0;
    for (int mode = 0; mode < 2; mode++) {
        for (int off = 0; off + 8 < 0x100; off += (mode == 0 ? 1 : 2)) {
            char tmp[256];
            int n = 0;
            if (mode == 0) {
                for (int i = 0; i < 250; i++) {
                    uint8_t c = base[off + i];
                    if (c == 0) break;
                    if (c < 0x20 || c > 0x7E) { n = -1; break; }
                    tmp[n++] = (char)c;
                }
            } else {
                for (int i = 0; i < 120; i++) {
                    uint8_t lo = base[off + i * 2];
                    uint8_t hi = base[off + i * 2 + 1];
                    if (lo == 0 && hi == 0) break;
                    if (hi != 0 || lo < 0x20 || lo > 0x7E) { n = -1; break; }
                    tmp[n++] = (char)lo;
                }
            }
            if (n < 3) continue;
            tmp[n] = 0;
            int score = 0;
            for (int i = 0; i < n; i++) {
                if (tmp[i] == '/') score += 2;
                if (tmp[i] == '.') score += 1;
                if (tmp[i] == ':') score += 1;
            }
            if (score < 2) continue;
            if (n > best_len) {
                best_len = n;
                snprintf(out, out_size, "%s", tmp);
            }
        }
    }
    return best_len;
}

static void ensure_savedata(void) {
#ifdef _WIN32
    _mkdir(g_savedir);
#else
    mkdir(g_savedir, 0755);
#endif
}

void hle_set_mods(int enabled, const char *dir) {
    g_mods_enabled = enabled != 0;
    if (dir != NULL && dir[0] != 0) snprintf(g_mods_dir, sizeof(g_mods_dir), "%s", dir);
}

void hle_set_savedata_dir(const char *dir) {
    if (dir != NULL && dir[0] != 0) snprintf(g_savedir, sizeof(g_savedir), "%s", dir);
}

/* Searches for a file first in the save-game root (default out/savedata),
   then in out/romfs. */
static int open_guest_file(const char *guest_path, FileSlot **slot_out) {
    char q[256];
    char sd[720];
    const char *src = guest_path;
    if (strncmp(src, "romfs:", 6) == 0) src += 6;
    /* The game addresses RomFS files with the prefix "rom:"
       (literal 0x1023AC), not "romfs:". */
    else if (strncmp(src, "rom:", 4) == 0) src += 4;
    while (*src == '/') src++;
    snprintf(q, sizeof(q), "%s", src);
    for (char *c = q; *c; c++) if (*c == '/') *c = '\\';
    snprintf(sd, sizeof(sd), "%s/%s", g_savedir, q);

    FILE *fp = fopen(sd, "r+b");
    const char *used_path = sd;
    if (!fp) {
        char rom[320];
        snprintf(rom, sizeof(rom), "%s\\%s", g_romfs, q);
        FILE *rf = fopen(rom, "rb");
        if (rf) {
            fseek(rf, 0, SEEK_END);
            long rsz = ftell(rf);
            fseek(rf, 0, SEEK_SET);
            if (rsz <= 0x40000) {
                /* Small file (save/settings): mirror it into out/savedata,
                   so that writes and re-opening persist. */
                FILE *wf = fopen(sd, "wb");
                if (wf) {
                    char buf[4096];
                    size_t got;
                    while ((got = fread(buf, 1, sizeof(buf), rf)) > 0)
                        fwrite(buf, 1, got, wf);
                    fclose(wf);
                }
                fclose(rf);
                fp = fopen(sd, "r+b");
            } else {
                fp = rf;
                used_path = rom;
            }
        } else {
            /* Unknown path: create as a new, empty file. */
            fp = fopen(sd, "w+b");
        }
    }
    if (!fp) return 0;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    for (int i = 0; i < MAX_FILES; i++) {
        if (!g_files[i].used) {
            g_files[i].used = 1;
            snprintf(g_files[i].path, sizeof(g_files[i].path), "%s", used_path);
            g_files[i].fp = fp;
            g_files[i].size = (uint32_t)sz;
            g_files[i].virt = 0;
            g_files[i].exefs = 0;
            g_files[i].fixed_size = 0;
            *slot_out = &g_files[i];
            return 1;
        }
    }
    fclose(fp);
    return 0;
}

/* Path buffer in fs:USER requests. This game's SDK puts FS_Path in the
 * translate area (two words {flags, address}); Azahar reads the same
 * bytes via PopStaticBuffer. Fallback: StaticBuffer descriptor at 0x40. */
static uint32_t fs_req_buffer_addr(uint32_t *p, int normal, int translate, int index) {
    int off = normal + index * 2 + 1;
    if (index * 2 + 1 < translate) {
        uint32_t a = p[off];
        if (a >= 0x00100000u && a < 0x20000000u) return a;
    }
    {
        uint32_t a = p[0x10 + index * 2];
        if (a >= 0x00100000u && a < 0x20000000u) return a;
    }
    return 0;
}

static int fs_req_path(uint32_t *p, int normal, int translate, int index, uint32_t type,
                       uint32_t size, uint8_t *out, size_t cap) {
    uint32_t addr = fs_req_buffer_addr(p, normal, translate, index);
    if (addr == 0) {
        if (cap) out[0] = 0;
        return 0;
    }
    return fs_archive_decode_path(g_cur_mem, g_cpu ? g_cpu->mem_size : 0, type, size, addr,
                                  out, cap);
}

static int fs_open_host_file(const char *host, const char *label, FileSlot **slot_out) {
    FILE *fp = fopen(host, "r+b");
    long sz;
    if (fp == NULL) fp = fopen(host, "rb");
    if (fp == NULL) return 0;
    fseek(fp, 0, SEEK_END);
    sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    for (int i = 0; i < MAX_FILES; i++) {
        if (!g_files[i].used) {
            g_files[i].used = 1;
            snprintf(g_files[i].path, sizeof(g_files[i].path), "%s", label);
            g_files[i].fp = fp;
            g_files[i].size = (uint32_t)sz;
            g_files[i].virt = 0;
            g_files[i].exefs = 0;
            g_files[i].fixed_size = 0;
            *slot_out = &g_files[i];
            return 1;
        }
    }
    fclose(fp);
    return 0;
}

/* SelfNCCH archive (ID 3): open a file via the binary 12-byte path
 * {u32 type, char exefs_name[8]} (Azahar archive_selfncch.cpp
 * SelfNCCHArchive::OpenFile). Type 0/5 = RomFS (image with 0x1000-byte
 * IVFC prefix, virtual with mods), 1 = code (not allowed), 2 = ExeFS-
 * section icon/logo/banner (from out/exefs/<name>.bin). Used by
 * OpenFileDirectly and by OpenFile on a file of an archive opened via
 * OpenArchive(3). */
#define FS_RESULT_EXEFS_SECTION_NOT_FOUND 0xC8804637u  /* 567, NotFound, Status */
#define FS_RESULT_COMMAND_NOT_ALLOWED     0xD9004676u  /* 630, WrongArgument, Permanent */
#define FS_RESULT_ROMFS_NOT_FOUND         0xC8804464u  /* 100, NotFound, Status */
static uint32_t selfncch_open_file(uint32_t path_type, const uint8_t *raw, int len,
                                   FileSlot **slot_out) {
    uint32_t kind = 0;
    *slot_out = NULL;
    /* Azahar: path must be binary (2) and exactly 12 bytes long. OpenFileDirectly
       of the port previously also accepted shorter RomFS paths; therefore only the
       type check is strict, and the length tolerant for type 0 as before. */
    if (path_type != 2u || len < 4) return FS_RESULT_INVALID_PATH;
    memcpy(&kind, raw, 4);
    if (kind == 0 || kind == 5) {
        if (rfo_active()) {
            /* Mods active: virtual image (same 0x1000 prefix). */
            for (int i = 0; i < MAX_FILES; i++) {
                if (!g_files[i].used) {
                    memset(&g_files[i], 0, sizeof(g_files[i]));
                    g_files[i].used = 1;
                    g_files[i].virt = 1;
                    g_files[i].size = (uint32_t)(0x1000 + rfo_size());
                    snprintf(g_files[i].path, sizeof(g_files[i].path), "%s",
                             "out/romfs_image.bin (mods)");
                    *slot_out = &g_files[i];
                    return FS_RESULT_SUCCESS;
                }
            }
            return FS_RESULT_ROMFS_NOT_FOUND;
        }
        if (fs_open_host_file("out/romfs_image.bin", "out/romfs_image.bin", slot_out))
            return FS_RESULT_SUCCESS;
        return FS_RESULT_ROMFS_NOT_FOUND;
    }
    if (kind == 1) return FS_RESULT_COMMAND_NOT_ALLOWED;
    if (kind == 2) {
        char nm[9];
        char host[64];
        if (len < 12) return FS_RESULT_INVALID_PATH;
        memcpy(nm, raw + 4, 8);
        nm[8] = 0;
        if (strcmp(nm, "icon") != 0 && strcmp(nm, "logo") != 0 && strcmp(nm, "banner") != 0)
            return FS_RESULT_INVALID_PATH;
        snprintf(host, sizeof(host), "out/exefs/%s.bin", nm);
        if (fs_open_host_file(host, host, slot_out)) {
            (*slot_out)->exefs = 1;
            return FS_RESULT_SUCCESS;
        }
        return FS_RESULT_EXEFS_SECTION_NOT_FOUND;
    }
    return FS_RESULT_INVALID_PATH;
}

static void fs_reply_result(Ipc *r, uint32_t cmd, uint32_t res) {
    ipc_begin(r, cmd, 1, 0);
    ipc_put(r, res);
}

static void fs_command(Ipc *r, uint32_t *p) {
    if (getenv("HLE_FS_PATHS")) {
        printf("[fscmd] cmd=0x%04X n=%d t=%d", r->cmd, r->normal, r->translate);
        for (int i = 0; i < r->normal && i < 10; i++) printf(" p%d=%08X", i, p[i]);
        printf("\n");
    }
    switch (r->cmd) {
        case 0x0801: { /* Initialize */
            ipc_begin(r, 0x0801, 1, 0);
            ipc_put(r, 0);
            break;
        }
        case 0x0802: { /* OpenFile */
            uint64_t archive = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint32_t type = p[3], size = p[4], mode = p[5], attrs = p[6];
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            char host[FS_ARCHIVE_PATH_MAX];
            FileSlot *slot = NULL;
            uint32_t h = 0;
            int fixed = 0;
            uint32_t res = FS_RESULT_INVALID_PATH;
            int len = fs_req_path(p, r->normal, r->translate, 0, type, size, raw, sizeof(raw));

            path[0] = 0;
            if (len > 0 && (type == 3 || type == 4)) snprintf(path, sizeof(path), "%s", raw);
            if (archive != 0 && fs_archive_id(archive) == 3u) {
                /* SelfNCCH: binary path (e.g. ExeFS "icon" for the SMDH). */
                res = selfncch_open_file(type, raw, len, &slot);
                if (res == FS_RESULT_SUCCESS && slot != NULL) {
                    h = (uint32_t)alloc_handle(SVC_FILE, "file");
                    if (h && h < MAX_HANDLES) g_handles[h].file = (int)(slot - g_files);
                }
                if (len >= 12 && type == 2) {
                    char nm[9];
                    memcpy(nm, raw + 4, 8);
                    nm[8] = 0;
                    snprintf(path, sizeof(path), "selfncch:%u:%s", (unsigned)raw[0], nm);
                }
            } else if (archive != 0 && path[0]) {
                res = fs_archive_open_file(archive, path, mode, attrs, host, sizeof(host), &fixed);
                if (res == FS_RESULT_SUCCESS) {
                    if (fs_open_host_file(host, host, &slot)) {
                        slot->fixed_size = fixed;
                        h = (uint32_t)alloc_handle(SVC_FILE, "file");
                        if (h && h < MAX_HANDLES) g_handles[h].file = (int)(slot - g_files);
                    } else {
                        res = FS_RESULT_FILE_NOT_FOUND;
                    }
                }
            } else if (archive == 0) {
                if (path[0] && open_guest_file(path, &slot)) {
                    res = FS_RESULT_SUCCESS;
                    h = (uint32_t)alloc_handle(SVC_FILE, "file");
                    if (h && h < MAX_HANDLES) g_handles[h].file = (int)(slot - g_files);
                }
            }
            if (g_log) {
                printf("[fs] OpenFile \"%s\" archive=%llu result=%08X handle=%u\n",
                       path, (unsigned long long)archive, res, h);
            }
            ipc_begin(r, 0x0802, 1, 2);
            ipc_put(r, res);
            ipc_put_handle(r, h);
            break;
        }
        case 0x0803: { /* OpenFileDirectly */
            uint32_t aid = p[1];
            uint32_t atype = p[2], asize = p[3], ftype = p[4], fsize = p[5];
            uint32_t mode = p[6], attrs = p[7];
            uint8_t araw[FS_ARCHIVE_PATH_MAX];
            uint8_t fraw[FS_ARCHIVE_PATH_MAX];
            char fpath[FS_ARCHIVE_PATH_MAX];
            char host[FS_ARCHIVE_PATH_MAX];
            FileSlot *slot = NULL;
            uint32_t h = 0;
            int fixed = 0;
            uint32_t res = FS_RESULT_INVALID_PATH;
            int alen = fs_req_path(p, r->normal, r->translate, 0, atype, asize, araw, sizeof(araw));
            int flen = fs_req_path(p, r->normal, r->translate, 1, ftype, fsize, fraw, sizeof(fraw));

            fpath[0] = 0;
            if (aid == 3) {
                res = selfncch_open_file(ftype, fraw, flen, &slot);
            } else {
                int64_t ah = fs_archive_open(aid, araw, (uint32_t)(alen > 0 ? alen : 0),
                                             fs_archive_program_id(), &res);
                if (ah > 0) {
                    if (flen > 0 && (ftype == 3 || ftype == 4))
                        snprintf(fpath, sizeof(fpath), "%s", fraw);
                    res = fs_archive_open_file((uint64_t)ah, fpath, mode, attrs, host, sizeof(host),
                                               &fixed);
                    fs_archive_close((uint64_t)ah);
                    if (res == FS_RESULT_SUCCESS && !fs_open_host_file(host, host, &slot))
                        res = FS_RESULT_FILE_NOT_FOUND;
                    if (res == FS_RESULT_SUCCESS && slot != NULL) slot->fixed_size = fixed;
                }
            }
            if (res == FS_RESULT_SUCCESS && slot != NULL) {
                h = (uint32_t)alloc_handle(SVC_FILE, "file");
                if (h && h < MAX_HANDLES) g_handles[h].file = (int)(slot - g_files);
            }
            if (g_log) {
                printf("[fs] OpenFileDirectly id=%u result=%08X handle=%u\n", aid, res, h);
            }
            ipc_begin(r, 0x0803, 1, 2);
            ipc_put(r, res);
            ipc_put_handle(r, h);
            break;
        }
        case 0x0804: { /* DeleteFile */
            uint64_t a = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            int len = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], raw, sizeof(raw));
            uint32_t res = FS_RESULT_INVALID_PATH;
            path[0] = 0;
            if (len > 0 && (p[3] == 3 || p[3] == 4)) snprintf(path, sizeof(path), "%s", raw);
            if (path[0]) res = fs_archive_delete_file(a, path);
            if (g_log) printf("[fs] DeleteFile \"%s\" -> %08X\n", path, res);
            fs_reply_result(r, 0x0804, res);
            break;
        }
        case 0x0805: { /* RenameFile */
            uint64_t src = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint64_t dst = (uint64_t)p[5] | ((uint64_t)p[6] << 32);
            uint8_t sraw[FS_ARCHIVE_PATH_MAX], draw[FS_ARCHIVE_PATH_MAX];
            char sp[FS_ARCHIVE_PATH_MAX], dp[FS_ARCHIVE_PATH_MAX];
            uint32_t res = FS_RESULT_INVALID_PATH;
            int slen = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], sraw, sizeof(sraw));
            int dlen = fs_req_path(p, r->normal, r->translate, 1, p[7], p[8], draw, sizeof(draw));
            sp[0] = dp[0] = 0;
            if (slen > 0 && (p[3] == 3 || p[3] == 4)) snprintf(sp, sizeof(sp), "%s", sraw);
            if (dlen > 0 && (p[7] == 3 || p[7] == 4)) snprintf(dp, sizeof(dp), "%s", draw);
            if (sp[0] && dp[0]) res = fs_archive_rename_file(src, sp, dst, dp);
            if (g_log) printf("[fs] RenameFile \"%s\" -> \"%s\" : %08X\n", sp, dp, res);
            fs_reply_result(r, 0x0805, res);
            break;
        }
        case 0x0806: case 0x0807: { /* DeleteDirectory */
            uint64_t a = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            int len = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], raw, sizeof(raw));
            uint32_t res = FS_RESULT_INVALID_PATH;
            path[0] = 0;
            if (len > 0 && (p[3] == 3 || p[3] == 4)) snprintf(path, sizeof(path), "%s", raw);
            if (path[0]) res = fs_archive_delete_directory(a, path, r->cmd == 0x0807);
            if (g_log) printf("[fs] DeleteDirectory \"%s\" rec=%d -> %08X\n", path,
                              r->cmd == 0x0807, res);
            fs_reply_result(r, r->cmd, res);
            break;
        }
        case 0x0808: { /* CreateFile */
            uint64_t a = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint64_t fsize = (uint64_t)p[6] | ((uint64_t)p[7] << 32);
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            int len = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], raw, sizeof(raw));
            uint32_t res = FS_RESULT_INVALID_PATH;
            path[0] = 0;
            if (len > 0 && (p[3] == 3 || p[3] == 4)) snprintf(path, sizeof(path), "%s", raw);
            if (path[0]) res = fs_archive_create_file(a, path, fsize, p[5]);
            if (g_log) printf("[fs] CreateFile \"%s\" size=%llu -> %08X\n", path,
                              (unsigned long long)fsize, res);
            fs_reply_result(r, 0x0808, res);
            break;
        }
        case 0x0809: { /* CreateDirectory */
            uint64_t a = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            int len = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], raw, sizeof(raw));
            uint32_t res = FS_RESULT_INVALID_PATH;
            path[0] = 0;
            if (len > 0 && (p[3] == 3 || p[3] == 4)) snprintf(path, sizeof(path), "%s", raw);
            if (path[0]) res = fs_archive_create_directory(a, path, p[5]);
            if (g_log) printf("[fs] CreateDirectory \"%s\" -> %08X\n", path, res);
            fs_reply_result(r, 0x0809, res);
            break;
        }
        case 0x080A: { /* RenameDirectory */
            uint64_t src = (uint64_t)p[1] | ((uint64_t)p[2] << 32);
            uint64_t dst = (uint64_t)p[5] | ((uint64_t)p[6] << 32);
            uint8_t sraw[FS_ARCHIVE_PATH_MAX], draw[FS_ARCHIVE_PATH_MAX];
            char sp[FS_ARCHIVE_PATH_MAX], dp[FS_ARCHIVE_PATH_MAX];
            uint32_t res = FS_RESULT_INVALID_PATH;
            int slen = fs_req_path(p, r->normal, r->translate, 0, p[3], p[4], sraw, sizeof(sraw));
            int dlen = fs_req_path(p, r->normal, r->translate, 1, p[7], p[8], draw, sizeof(draw));
            sp[0] = dp[0] = 0;
            if (slen > 0 && (p[3] == 3 || p[3] == 4)) snprintf(sp, sizeof(sp), "%s", sraw);
            if (dlen > 0 && (p[7] == 3 || p[7] == 4)) snprintf(dp, sizeof(dp), "%s", draw);
            if (sp[0] && dp[0]) res = fs_archive_rename_directory(src, sp, dst, dp);
            if (g_log) printf("[fs] RenameDirectory \"%s\" -> \"%s\" : %08X\n", sp, dp, res);
            fs_reply_result(r, 0x080A, res);
            break;
        }
        case 0x080B: { /* OpenDirectory */
            uint64_t a = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            char path[FS_ARCHIVE_PATH_MAX];
            char host[FS_ARCHIVE_PATH_MAX];
            uint32_t h = 0;
            uint32_t res;
            int slot = -1;
            int len = fs_req_path(p, r->normal, r->translate, 0, p[2], p[3], raw, sizeof(raw));
            path[0] = 0;
            if (len > 0 && (p[2] == 3 || p[2] == 4)) snprintf(path, sizeof(path), "%s", raw);
            res = path[0] ? fs_archive_open_directory(a, path, host, sizeof(host))
                          : FS_RESULT_INVALID_PATH;
            if (res == FS_RESULT_SUCCESS) slot = fs_archive_dir_open(host, &res);
            if (slot >= 0) {
                h = (uint32_t)alloc_handle(SVC_FILE, "dir");
                if (h && h < MAX_HANDLES) {
                    g_handles[h].dir = slot;
                    g_handles[h].file = -1;
                }
                res = FS_RESULT_SUCCESS;
            }
            if (g_log) printf("[fs] OpenDirectory \"%s\" -> %08X handle=%u\n", path, res, h);
            ipc_begin(r, 0x080B, 1, 2);
            ipc_put(r, res);
            ipc_put_handle(r, h);
            break;
        }
        case 0x080C: { /* OpenArchive */
            uint32_t id = p[0];
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            uint32_t res = FS_RESULT_SUCCESS;
            int64_t ah;
            int len = fs_req_path(p, r->normal, r->translate, 0, p[1], p[2], raw, sizeof(raw));
            ah = fs_archive_open(id, raw, (uint32_t)(len > 0 ? len : 0), fs_archive_program_id(),
                                 &res);
            if (g_log) {
                printf("[fs] OpenArchive id=0x%08X type=%u size=%u len=%d -> %08X handle=%lld\n",
                       id, p[1], p[2], len, res, (long long)ah);
            }
            ipc_begin(r, 0x080C, 3, 0);
            ipc_put(r, res);
            ipc_put(r, ah > 0 ? (uint32_t)(uint64_t)ah : 0u);
            ipc_put(r, ah > 0 ? (uint32_t)((uint64_t)ah >> 32) : 0u);
            break;
        }
        case 0x080D: { /* ControlArchive */
            uint64_t a = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint32_t res = fs_archive_control(a, p[2], p[3], p[4]);
            if (g_log) printf("[fs] ControlArchive h=%llu action=%u -> %08X\n",
                              (unsigned long long)a, p[2], res);
            fs_reply_result(r, 0x080D, res);
            break;
        }
        case 0x080E: { /* CloseArchive */
            uint64_t a = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint32_t res = fs_archive_close(a);
            if (g_log) printf("[fs] CloseArchive h=%llu -> %08X\n", (unsigned long long)a, res);
            fs_reply_result(r, 0x080E, res);
            break;
        }
        case 0x080F: { /* FormatThisUserSaveData */
            FsFormatInfo info;
            info.total_size = p[0] * 512u;
            info.number_directories = p[1];
            info.number_files = p[2];
            info.duplicate_data = (uint8_t)p[5];
            if (g_log) printf("[fs] FormatThisUserSaveData\n");
            fs_reply_result(r, 0x080F,
                            fs_archive_format(4, NULL, 0, fs_archive_program_id(), &info));
            break;
        }
        case 0x0812: { /* GetFreeBytes */
            uint64_t a = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint64_t bytes = 0;
            uint32_t res = fs_archive_get_free_bytes(a, &bytes);
            ipc_begin(r, 0x0812, 3, 0);
            ipc_put(r, res);
            ipc_put(r, (uint32_t)bytes);
            ipc_put(r, (uint32_t)(bytes >> 32));
            break;
        }
        case 0x0813: case 0x0821: {
            ipc_begin(r, r->cmd, 2, 0);
            ipc_put(r, 0);
            ipc_put(r, 0);
            break;
        }
        case 0x0817: case 0x0818: {
            ipc_begin(r, r->cmd, 2, 0);
            ipc_put(r, 0);
            ipc_put(r, 1);
            break;
        }
        case 0x0814: {
            ipc_begin(r, 0x0814, 5, 0);
            ipc_put(r, 0);
            ipc_put(r, 512);
            ipc_put(r, 0x8000);
            ipc_put(r, 0x100000);
            ipc_put(r, 0x080000);
            break;
        }
        case 0x0831: { /* CreateSharedExtSaveData: no handler in Azahar
                         (fs_user.cpp CommandInfo 0x0831 = nullptr). */
            generic_command(r, SVC_FS_USER);
            break;
        }
        case 0x0851: { /* CreateExtSaveData: Info, dirs, files, size u64, icon */
            uint32_t media = p[0] & 0xFFu;
            uint8_t bin[12];
            FsFormatInfo info;
            uint32_t res;
            memcpy(bin + 0, &p[0], 4);
            memcpy(bin + 4, &p[1], 4);
            memcpy(bin + 8, &p[2], 4);
            info.number_directories = p[3];
            info.number_files = p[4];
            info.total_size = p[5];
            info.duplicate_data = 0;
            if (g_log) printf("[fs] CreateExtSaveData cmd=%04X low=%08X high=%08X media=%u\n",
                              r->cmd, p[1], p[2], media);
            res = fs_archive_create_ext(6u, bin, sizeof(bin), &info, fs_archive_program_id());
            ipc_begin(r, r->cmd, 1, 2);
            ipc_put(r, res);
            ipc_put(r, (r->translate >= 2) ? p[r->normal] : 0u);
            ipc_put(r, (r->translate >= 2) ? p[r->normal + 1] : 0u);
            break;
        }
        case 0x0845: { /* GetFormatInfo */
            FsFormatInfo info;
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            uint32_t res;
            int len = fs_req_path(p, r->normal, r->translate, 0, p[1], p[2], raw, sizeof(raw));
            memset(&info, 0, sizeof(info));
            res = fs_archive_get_format_info(p[0], raw, (uint32_t)(len > 0 ? len : 0),
                                             fs_archive_program_id(), &info);
            if (g_log) printf("[fs] GetFormatInfo id=%u -> %08X\n", p[0], res);
            ipc_begin(r, 0x0845, 5, 0);
            ipc_put(r, res);
            ipc_put(r, res == FS_RESULT_SUCCESS ? info.total_size : 0u);
            ipc_put(r, res == FS_RESULT_SUCCESS ? info.number_directories : 0u);
            ipc_put(r, res == FS_RESULT_SUCCESS ? info.number_files : 0u);
            ipc_put(r, res == FS_RESULT_SUCCESS ? (uint32_t)info.duplicate_data : 0u);
            break;
        }
        case 0x084C: { /* FormatSaveData */
            FsFormatInfo info;
            uint8_t raw[FS_ARCHIVE_PATH_MAX];
            uint32_t res;
            int len = fs_req_path(p, r->normal, r->translate, 0, p[1], p[2], raw, sizeof(raw));
            (void) len;
            info.total_size = p[3] * 512u;
            info.number_directories = p[4];
            info.number_files = p[5];
            info.duplicate_data = (uint8_t)p[8];
            if (p[0] != 4 || p[1] != 1) {
                res = FS_RESULT_INVALID_PATH;
            } else {
                res = fs_archive_format(4, NULL, 0, fs_archive_program_id(), &info);
            }
            if (g_log) printf("[fs] FormatSaveData id=%u type=%u -> %08X\n", p[0], p[1], res);
            fs_reply_result(r, 0x084C, res);
            break;
        }
        case 0x0856: { /* CreateSystemSaveData */
            FsFormatInfo info;
            info.total_size = p[2];
            info.number_directories = p[4];
            info.number_files = p[5];
            info.duplicate_data = (uint8_t)p[8];
            if (g_log) printf("[fs] CreateSystemSaveData high=%08X low=%08X\n", p[0], p[1]);
            fs_reply_result(r, 0x0856, fs_archive_create_system(p[0], p[1], &info));
            break;
        }
        case 0x0861: case 0x0862: {
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0863: {
            ipc_begin(r, 0x0863, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        default:
            generic_command(r, SVC_FS_USER);
            break;
    }
}

/* Target address of a reply StaticBuffer. The kernel translation
   (Azahar kernel/hle_ipc.cpp, DescriptorType::StaticBuffer) reads it from the
   static buffer area behind the command buffer:
   buf[0x40 + 2*id + 1]. Not from the translate parameters of the request. */
static uint32_t ipc_resp_static_buffer_addr(uint32_t *buf, int id) {
    uint32_t off = 0x40u + 2u * (uint32_t)id;
    return buf[off + 1u];
}

static uint32_t ipc_out_buffer(uint32_t *p, int normal, int translate) {
    for (int i = 0; i < translate; i++) {
        uint32_t w = p[normal + i];
        if (w >= 0x08000000u && w < 0x20000000u) return w;
    }
    return 0;
}

static void file_command(Ipc *r, uint32_t *p) {
    Handle *h = get_handle(g_cur_handle);
    if (h != NULL && h->dir >= 0) {
        /* Directory object (Azahar service/fs/directory.cpp): 0x0801 Read,
         * 0x0802 Close.  The buffer is a MappedBuffer in the translate part. */
        switch (r->cmd) {
            case 0x0801: {
                uint32_t count = p[0];
                uint32_t addr = (r->translate >= 2) ? p[r->normal + 1] : 0u;
                uint32_t got = 0;
                uint32_t res;
                int in_range = count == 0 ||
                    (addr != 0 && g_cpu != NULL &&
                     (uint64_t)(addr & 0x1FFFFFFFu) + (uint64_t)count * 0x228u <=
                         (uint64_t)g_cpu->mem_size);
                res = in_range ? fs_archive_dir_read(h->dir,
                                                     addr ? g_cur_mem + (addr & 0x1FFFFFFFu) : NULL,
                                                     count, &got)
                               : FS_RESULT_INVALID_PATH;
                if (g_log) printf("[fs] DirRead count=%u -> %08X got=%u\n", count, res, got);
                ipc_begin(r, 0x0801, 2, 2);
                ipc_put(r, res);
                ipc_put(r, got);
                ipc_put(r, (r->translate >= 2) ? p[r->normal] : 0u);
                ipc_put(r, (r->translate >= 2) ? p[r->normal + 1] : 0u);
                break;
            }
            case 0x0802: {
                fs_archive_dir_close(h->dir);
                h->dir = -1;
                ipc_begin(r, 0x0802, 1, 0);
                ipc_put(r, 0);
                break;
            }
            default:
                generic_command(r, SVC_FILE);
                break;
        }
        return;
    }
    if (h == NULL || h->file < 0) {
        /* Correct reply form even without a file; otherwise the SDK
           "0 bytes read" is treated as an error (F96047A2). */
        if (r->cmd == 0x0802 || r->cmd == 0x0803) {
            /* Azahar: MakeBuilder(2,2), Result + size + MappedBuffer echo */
            ipc_begin(r, r->cmd, 2, 2);
            put_result(r);
            ipc_put(r, 0);          /* bytes read/written */
            for (int i = 0; i < 2; i++) ipc_put(r, (r->translate >= 2) ? p[r->normal + i] : 0u);
        } else if (r->cmd == 0x0804) {
            ipc_begin(r, r->cmd, 3, 0);
            put_result(r);
            ipc_put(r, 0);
            ipc_put(r, 0);
        } else {
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
        }
        return;
    }
    FileSlot *f = &g_files[h->file];
    switch (r->cmd) {
        case 0x0802: { /* Read: (offset u64, size) + MappedBuffer */
            uint64_t offset = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint32_t length = p[2];
            /* Azahar file.cpp (File::Read) parses (u64 offset, u32 length)
               unambiguously; there is no heuristic branch there for large
               lengths. The fallback that used to be here
               (length > 16 MiB -> offset=0, length=p[0]) would have read every real
               read over 16 MiB (e.g. one 19.7 MB Moflex in one piece) silently
               from offset 0. */
            uint32_t addr = 0;
            /* Translate descriptor: {size|flags, address} -> the address is the SECOND word. */
            if (r->translate >= 2) addr = p[r->normal + 1];
            uint32_t done = 0;
            uint32_t rres = 0;
            /* Azahar ExeFSSectionFile::Read: only offset 0 and exactly the
               file size. */
            if (f->exefs && offset != 0) rres = FS_RESULT_UNSUPPORTED_OPEN_FLAGS;
            else if (f->exefs && length != f->size) rres = 0xE0C046F9u; /* IncorrectExeFSReadSize */
            if (rres == 0 && addr && length) {
                /* Work package 10: fread writes in kernel mode; GPU results not yet read back
                   (protected pages) are written there
                   into the guest first. */
                uint8_t *dp = gpu_pica_guest_access(g_cur_mem + (addr & 0x1FFFFFFFu), length, 2,
                                                    "file_read");
                if (f->virt) {
                    /* Virtual RomFS (mods): stream offset = level-3 offset. */
                    done = (uint32_t)rfo_read(offset, dp, length);
                } else if (f->fp) {
                    /* The SelfNCCH image contains a 0x1000-byte IVFC prefix.
                       The engine, however, parses the RomFS metadata from offset 0
                       (header @0, hash tables @0x28/0x160, metadata @0x4C/
                       0xAF4, file data @0xDD80). */
                    long foff = (long)offset;
                    if (f->path != NULL && strstr(f->path, "romfs_image.bin") != NULL) {
                        foff += 0x1000;
                    }
                    fseek(f->fp, foff, SEEK_SET);
                    done = (uint32_t)fread(dp, 1, length, f->fp);
                } else {
                    /* Synthetic file: return zeros (SDK checks for >0 bytes) */
                    uint32_t avail = (offset < f->size) ? (uint32_t)(f->size - offset) : 0;
                    done = length < avail ? length : avail;
                    if (done) memset(dp, 0, done);
                }
            }
            if (g_log) printf("[file] Read %s off=0x%llX len=0x%X p0=%08X addr=%08X -> %u\n",
                              f->path, (unsigned long long)offset, length, p[0], addr, done);
            /* Azahar: MakeBuilder(2,2) + PushMappedBuffer -> descriptor echo */
            ipc_begin(r, 0x0802, 2, 2);
            ipc_put(r, rres);
            ipc_put(r, done);
            ipc_put(r, p[r->normal]);
            ipc_put(r, p[r->normal + 1]);
            break;
        }
        case 0x0803: { /* Write: (offset u64, size) + MappedBuffer */
            uint64_t offset = (uint64_t)p[0] | ((uint64_t)p[1] << 32);
            uint32_t length = p[2];
            /* Azahar file.cpp (File::Write): (u64 offset, u32 length) without
               heuristic, see Read. */
            uint32_t addr = 0;
            /* Translate descriptor: {size|flags, address} -> the address is the SECOND word. */
            if (r->translate >= 2) addr = p[r->normal + 1];
            uint32_t done = 0;
            if (f->exefs) {
                /* Azahar ExeFSSectionFile::Write: write-protected. */
                ipc_begin(r, 0x0803, 2, 2);
                ipc_put(r, FS_RESULT_UNSUPPORTED_OPEN_FLAGS);
                ipc_put(r, 0);
                ipc_put(r, p[r->normal]);
                ipc_put(r, p[r->normal + 1]);
                break;
            }
            if (addr && length && f->fixed_size) {
                /* Azahar FixSizeDiskFile::Write: offset > size -> WriteBeyondEnd,
                 * offset == size -> 0 bytes, otherwise clamp to the size. */
                if (offset > f->size) {
                    ipc_begin(r, 0x0803, 2, 2);
                    ipc_put(r, FS_RESULT_WRITE_BEYOND_END);
                    ipc_put(r, 0);
                    ipc_put(r, p[r->normal]);
                    ipc_put(r, p[r->normal + 1]);
                    break;
                }
                if (offset == f->size) {
                    ipc_begin(r, 0x0803, 2, 2);
                    ipc_put(r, 0);
                    ipc_put(r, 0);
                    ipc_put(r, p[r->normal]);
                    ipc_put(r, p[r->normal + 1]);
                    break;
                }
                if (offset + length > f->size) length = (uint32_t)(f->size - offset);
            }
            if (addr && length) {
                if (f->fp == NULL) f->fp = fopen(f->path, "w+b");
                if (f->fp) {
                    uint8_t *sp = gpu_pica_guest_access(g_cur_mem + (addr & 0x1FFFFFFFu), length,
                                                        0, "file_write");
                    fseek(f->fp, (long)offset, SEEK_SET);
                    done = (uint32_t)fwrite(sp, 1, length, f->fp);
                    fflush(f->fp);
                    if (offset + done > f->size) f->size = (uint32_t)(offset + done);
                }
            }
            if (g_log) printf("[file] Write off=0x%llX len=0x%X addr=%08X -> %u\n",
                              (unsigned long long)offset, length, addr, done);
            /* Azahar: MakeBuilder(2,2) + PushMappedBuffer -> descriptor echo */
            ipc_begin(r, 0x0803, 2, 2);
            ipc_put(r, 0);
            ipc_put(r, done);
            ipc_put(r, p[r->normal]);
            ipc_put(r, p[r->normal + 1]);
            break;
        }
        case 0x0804: { /* GetSize -> Result + u64 */
            ipc_begin(r, 0x0804, 3, 0);
            ipc_put(r, 0);
            ipc_put(r, f->size);
            ipc_put(r, 0);
            break;
        }
        case 0x0805: { /* SetSize(size u64) */
            uint32_t lo = p[0], hi = p[1];
            f->size = lo;
            (void)hi;
            ipc_begin(r, 0x0805, 1, 0);
            ipc_put(r, 0);
            break;
        }
        case 0x080C: { /* OpenLinkFile: new file session on the same backend */
            /* Azahar file.cpp: MakeBuilder(1,2), Push(Result), PushMoveObjects.
               The new session has its own position/size, but shares the
               file (here: its own host handle to the same path). */
            FileSlot *ns = NULL;
            for (int i = 0; i < MAX_FILES; i++) {
                if (!g_files[i].used) { ns = &g_files[i]; break; }
            }
            uint32_t nh = 0;
            if (ns != NULL) {
                memset(ns, 0, sizeof(*ns));
                ns->used = 1;
                ns->size = f->size;
                ns->virt = f->virt;
                snprintf(ns->path, sizeof(ns->path), "%s", f->path);
                if (!f->virt && f->fp != NULL && f->path[0] != 0) {
                    ns->fp = fopen(f->path, "r+b");
                    if (ns->fp == NULL) ns->fp = fopen(f->path, "rb");
                }
                nh = (uint32_t)alloc_handle(SVC_FILE, "file-link");
                if (nh != 0 && nh < MAX_HANDLES) g_handles[nh].file = (int)(ns - g_files);
            }
            if (g_log) printf("[file] OpenLinkFile %s -> handle %u\n", f->path, nh);
            ipc_begin(r, 0x080C, 1, 2);
            put_result(r);
            ipc_put_handle(r, nh);
            break;
        }
        case 0x0808: { /* Close */
            if (f->fp) fclose(f->fp);
            f->used = 0;
            f->fp = NULL;
            h->file = -1;
            ipc_begin(r, 0x0808, 1, 0);
            ipc_put(r, 0);
            break;
        }
        case 0x0809: { /* Flush */
            if (f->fp) fflush(f->fp);
            ipc_begin(r, 0x0809, 1, 0);
            ipc_put(r, 0);
            break;
        }
        default:
            if (g_log) printf("[file] cmd 0x%04X -> 0\n", r->cmd);
            if (r->cmd == 0x080A) { /* SetPriority: Result */
                ipc_begin(r, 0x080A, 1, 0);
                put_result(r);
                break;
            }
            if (r->cmd == 0x080B) { /* GetPriority: Result + Priority */
                ipc_begin(r, 0x080B, 2, 0);
                put_result(r);
                ipc_put(r, 0);
                break;
            }
            generic_command(r, SVC_FILE);
            break;
    }
}


/* ---- cfg:u: real config blocks of an EUR console ---------------------- *
 * Reference: Azahar core/hle/service/cfg/cfg.{h,cpp} and cfg_defaults.cpp.
 * Console: Old3DS, region EUR, language English, country GB (code 110).      */
enum {
    CFG_REGION_EUR = 2,
    CFG_LANGUAGE_EN = 1,
    CFG_COUNTRY_GB = 110,
};

static int cfg_write_block(uint32_t block, uint8_t *dst, uint32_t size) {
    memset(dst, 0, size);
    switch (block) {
        case 0x00030001:  /* UserTimeOffsetBlock */
        case 0x000B0003:  /* LatitudeLongitudeBlock */
        case 0x00130000:  /* DebugModeBlock */
        case 0x00150000:  /* ClockSequenceBlock */
            break;
        case 0x00050001:  /* BacklightControls { power_saving, brightness } */
            if (size >= 2) dst[1] = 2;
            break;
        case 0x00050005: { /* StereoCameraSettings, 8 floats (Azahar default) */
            static const float cam[8] = {
                62.0f, 289.0f, 76.80000305175781f, 46.08000183105469f,
                10.0f, 5.0f, 55.58000183105469f, 21.56999969482422f,
            };
            uint32_t n = (size < sizeof(cam)) ? size : (uint32_t)sizeof(cam);
            memcpy(dst, cam, n);
            break;
        }
        case 0x00070001:  /* SoundOutputModeBlock: stereo */
            if (size >= 1) dst[0] = 1;
            break;
        case 0x00090000:  /* ConsoleUniqueID1 */
        case 0x00090001: { /* ConsoleUniqueID2: fixed, deterministic value */
            static const uint8_t id[8] = {1, 0, 0, 0, 1, 0, 0, 0};
            uint32_t n = (size < sizeof(id)) ? size : (uint32_t)sizeof(id);
            memcpy(dst, id, n);
            break;
        }
        case 0x000A0000: { /* UsernameBlock: 10 UTF-16 characters, zero, ng_word */
            static const char name[] = "LAYTON";
            uint32_t i;
            for (i = 0; name[i] && i < 10 && (i + 1) * 2 <= size; i++)
                dst[i * 2] = (uint8_t)name[i];
            break;
        }
        case 0x000A0001:  /* BirthdayBlock { month, day } */
            if (size >= 2) { dst[0] = 11; dst[1] = 7; }
            break;
        case 0x000A0002:  /* LanguageBlock: English */
            if (size >= 1) dst[0] = (uint8_t)CFG_LANGUAGE_EN;
            break;
        case 0x000B0000:  /* CountryInfoBlock { unknown[2], state, country } */
            if (size >= 4) { dst[2] = 2; dst[3] = (uint8_t)CFG_COUNTRY_GB; }
            break;
        case 0x000B0001:  /* CountryNameBlock: 16 slots of 0x40 bytes UTF-16 */
        case 0x000B0002: { /* StateNameBlock */
            static const char country[] = "United Kingdom";
            static const char state[] = "England";
            const char *text = (block == 0x000B0001) ? country : state;
            uint32_t slot, i;
            for (slot = 0; slot < 16; slot++) {
                uint32_t base = slot * 0x40;
                if (base >= size) break;
                for (i = 0; text[i] && i < 0x1F; i++) {
                    if (base + i * 2 + 1 >= size) break;
                    dst[base + i * 2] = (uint8_t)text[i];
                }
            }
            break;
        }
        case 0x000D0000:  /* EULAVersionBlock { minor, major } */
            if (size >= 2) { dst[0] = 0x7F; dst[1] = 0x7F; }
            break;
        case 0x000F0004:  /* ConsoleModelBlock: Old3DS */
            if (size >= 1) dst[0] = 0;
            break;
        case 0x00110000:  /* SystemSetupRequiredBlock: setup done */
            if (size >= 1) dst[0] = 1;
            break;
        default:
            /* Unknown block: Azahar cfg.cpp GetConfigBlockPointer ->
               ResultNotFound (0xD9010004), not a success with zeros. */
            return 0;
    }
    return 1;
}

static void cfg_command(Ipc *r, uint32_t *p) {
    switch (r->cmd) {
        case 0x0001: { /* GetConfig(size, block_id) + buffer descriptor */
            uint32_t size = p[0];
            uint32_t block = p[1];
            uint32_t addr = ipc_out_buffer(p, r->normal, r->translate);
            uint32_t limit = size;

            /* Read the protected buffer size from the translate descriptor,
               so that nothing is ever written past the guest buffer. */
            if (r->translate >= 2) {
                uint32_t d0 = p[r->normal];
                uint32_t type = d0 & 0xFu;
                uint32_t cap = 0;
                if (type == 0x2u) cap = d0 >> 14;        /* StaticBuffer */
                else if (d0 & 0x8u) cap = d0 >> 4;       /* MappedBuffer */
                if (cap != 0 && limit > cap) limit = cap;
            }
            if (addr == 0) limit = 0;
            if (limit > 0x1000) limit = 0x1000;
            {
                uint32_t result = 0;
                if (limit != 0 &&
                    !cfg_write_block(block, g_cur_mem + (addr & 0x1FFFFFFFu), limit)) {
                    /* Azahar GetConfigBlockPointer: unknown block without
                       default -> ResultNotFound (0xD9010004). */
                    printf("[cfg] GetConfig unknown block 0x%08X size=%u -> 0xD9010004\n",
                           block, size);
                    fflush(stdout);
                    result = 0xD9010004u;
                }

                if (g_log) printf("[cfg] GetConfig block=0x%08X size=%u buf=0x%08X\n", block, size, addr);
                /* Azahar (cfg.cpp): MakeBuilder(1,2), Push(result), PushMappedBuffer. */
                ipc_begin(r, 0x0001, 1, 2);
                ipc_put(r, result);
                for (int i = 0; i < 2; i++) ipc_put(r, (r->translate >= 2) ? p[r->normal + i] : 0u);
            }
            break;
        }
        case 0x0002:   /* GetRegion */
        case 0x0406:   /* cfg:s GetRegion */
        case 0x0816: { /* cfg:i GetRegion (SecureInfo) */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, CFG_REGION_EUR);   /* EUR, also stored this way in SecureInfo */
            break;
        }
        case 0x0003: { /* GetTransferableId(salt): Result + u64 */
            /* Azahar: MakeBuilder(3,0), Push(result, low, high).
             * Buffer p[0] before the reply: ipc_put() writes into the same
             * command buffer that p points to (diagnostics otherwise read 0). */
            uint32_t salt = (r->normal >= 1) ? p[0] : 0u;
            ipc_begin(r, 0x0003, 3, 0);
            put_result(r);
            ipc_put(r, 0x12345678u);    /* low  */
            ipc_put(r, 0x00000000u);    /* high */
            if (g_log) printf("[cfg] GetTransferableId salt=0x%X -> ok\n", salt);
            break;
        }
        case 0x0005: { /* GetSystemModel: Result + Model */
            ipc_begin(r, 0x0005, 2, 0);
            put_result(r);
            ipc_put(r, 0);      /* CTR (Old3DS) */
            break;
        }
        default:
            generic_command(r, SVC_CFG_U);
            break;
    }
}

static void ndm_command(Ipc *r, uint32_t *p) {
    (void)p;
    switch (r->cmd) {
        case 0x0001:   /* EnterExclusiveState: Result */
        case 0x0002:   /* LeaveExclusiveState */
        case 0x0004:   /* LockState */
        case 0x0005:   /* UnlockState */
        case 0x0006:   /* SuspendDaemons */
        case 0x0007:   /* ResumeDaemons */
        case 0x0008:   /* SuspendScheduler */
        case 0x0009:   /* ResumeScheduler */
        case 0x0010:   /* SetScanInterval */
        case 0x0012:   /* SetRetryInterval */
        case 0x0014:   /* OverrideDefaultDaemons */
        case 0x0015:   /* ResetDefaultDaemons */
        case 0x0017: { /* ClearHalfAwakeMacFilter */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0003:   /* QueryExclusiveMode: Result + State */
        case 0x000D:   /* QueryStatus: Result + Status */
        case 0x0011:   /* GetScanInterval: Result + Interval */
        case 0x0013:   /* GetRetryInterval: Result + Interval */
        case 0x0016: { /* GetDefaultDaemons: Result + Mask */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x000E:   /* GetDaemonDisableCount: Result + 2 Counts */
        case 0x000F: { /* GetSchedulerDisableCount: Result + 2 Counts */
            ipc_begin(r, r->cmd, 3, 0);
            put_result(r);
            ipc_put(r, 0);
            ipc_put(r, 0);
            break;
        }
        default:
            generic_command(r, SVC_NDM);
            break;
    }
}

/* boss:U (SpotPass). Replica of Azahar boss/boss.cpp and
 * boss/online_service.cpp, the way a console behaves without network or without the
 * switched-off Nintendo servers: there are no downloaded
 * data (NsData), registered tasks never start successfully; queries
 * return Azahar's idle values (status/result 0).
 *
 * State per session (Azahar Module::SessionData / OnlineService):
 *   - only InitializeSession (0x0001) creates the OnlineService; commands that
 *     need it return ResultUnknown (0xFFFFFFFF) beforehand, layout (1,0).
 *   - current_props: property set for the next RegisterTask
 *     (SendProperty writes, ReceiveProperty reads; unknown ID ->
 *     UnknownPropertyID). Sizes as in BossTaskProperties in
 *     online_service.h.
 *   - task_id_list: task IDs registered via RegisterTask (max. 8 characters);
 *     GetTaskIdList writes count (0x35, u16) and list (0x36, 0x400 bytes)
 *     in current_props. At startup Azahar reads BOSS_SV.db from the
 *     system save data 0x00010034; without this file (as here) the
 *     list is empty.
 *   - NsData comes in Azahar from the BOSS ExtData archive of the application; the
 *     port has none, so empty lists and NsDataNotFound. */
#define BOSS_RESULT_UNKNOWN          0xFFFFFFFFu  /* Azahar ResultUnknown */
#define BOSS_RESULT_TASK_NOT_FOUND   0xC8A0F833u  /* 51, BOSS, InvalidState, Status */
#define BOSS_RESULT_NSDATA_NOT_FOUND 0xC8A0F840u  /* 64, BOSS, InvalidState, Status */
#define BOSS_RESULT_UNKNOWN_PROPERTY 0xC960F84Du  /* 77, BOSS, Internal, Status */
#define BOSS_TASK_ID_SIZE    8
#define BOSS_TASKIDLIST_SIZE 0x400
#define BOSS_MAX_TASKS       (BOSS_TASKIDLIST_SIZE / BOSS_TASK_ID_SIZE)
#define BOSS_MAX_SESSIONS    8

/* Azahar BossTaskProperties::properties: ID and size in bytes. */
static const struct { uint16_t id, size; } BOSS_PROPS[] = {
    {0x00, 1}, {0x01, 1}, {0x02, 4}, {0x03, 4}, {0x04, 4}, {0x05, 1}, {0x06, 1},
    {0x07, 0x200}, {0x08, 4}, {0x09, 1}, {0x0A, 0x100}, {0x0B, 0x200}, {0x0C, 4},
    {0x0D, 0x360}, {0x0E, 4}, {0x0F, 12}, {0x10, 1}, {0x11, 1}, {0x12, 1}, {0x13, 4},
    {0x14, 4}, {0x15, 0x40}, {0x16, 4}, {0x18, 1}, {0x19, 1}, {0x1A, 1}, {0x1B, 4},
    {0x1C, 4}, {0x1D, 1}, {0x1E, 1}, {0x1F, 1}, {0x20, 1}, {0x21, 1}, {0x22, 1},
    {0x23, 4}, {0x24, 1}, {0x25, 4}, {0x26, 4}, {0x27, 4}, {0x28, 8}, {0x29, 8},
    {0x2A, 4}, {0x2B, 4}, {0x2C, 1}, {0x2D, 2}, {0x2E, 2}, {0x2F, 0x40},
    {0x35, 2}, {0x36, BOSS_TASKIDLIST_SIZE}, {0x3B, 4}, {0x3E, 0x200}, {0x3F, 1},
};
#define BOSS_NPROPS ((int)(sizeof(BOSS_PROPS) / sizeof(BOSS_PROPS[0])))
#define BOSS_PROP_BYTES 0x1000   /* sum of the sizes above: 0xF5E */

typedef struct {
    int used;
    uint32_t handle;                   /* canonical session slot */
    uint8_t props[BOSS_PROP_BYTES];    /* current_props, values stored one after another */
    int ntasks;
    char tasks[BOSS_MAX_TASKS][BOSS_TASK_ID_SIZE + 1];
} BossSession;

static BossSession g_boss_sessions[BOSS_MAX_SESSIONS];
static uint8_t g_boss_optout_flag = 0;          /* Module::output_flag */
static uint8_t g_boss_ns_data_new_flag = 0;     /* Module::ns_data_new_flag */
static uint32_t g_boss_task_finish_event = 0;   /* Module::task_finish_event (OneShot) */

/* Session slot changes (alias becomes canonical) or ends (to == 0). */
static void boss_session_rekey(uint32_t from, uint32_t to) {
    for (int i = 0; i < BOSS_MAX_SESSIONS; i++) {
        if (g_boss_sessions[i].used && g_boss_sessions[i].handle == from) {
            if (to == 0) g_boss_sessions[i].used = 0;
            else g_boss_sessions[i].handle = to;
        }
    }
}

static int boss_prop_offset(uint16_t id, uint32_t *size) {
    int off = 0;
    for (int i = 0; i < BOSS_NPROPS; i++) {
        if (BOSS_PROPS[i].id == id) {
            if (size) *size = BOSS_PROPS[i].size;
            return off;
        }
        off += BOSS_PROPS[i].size;
    }
    return -1;
}

static BossSession *boss_session(int create) {
    int canon = canonical_slot(g_cur_handle);
    BossSession *free_slot = NULL;
    for (int i = 0; i < BOSS_MAX_SESSIONS; i++) {
        if (g_boss_sessions[i].used && g_boss_sessions[i].handle == (uint32_t)canon)
            return &g_boss_sessions[i];
        if (!g_boss_sessions[i].used && free_slot == NULL) free_slot = &g_boss_sessions[i];
    }
    if (!create || free_slot == NULL || canon < 0) return NULL;
    memset(free_slot, 0, sizeof(*free_slot));
    free_slot->used = 1;
    free_slot->handle = (uint32_t)canon;
    return free_slot;
}

/* Mapped buffer descriptor (size in bits 4..31) + address -> host pointer. */
static uint8_t *boss_mapped(uint32_t desc, uint32_t addr, uint32_t *len) {
    uint32_t n = desc >> 4;
    uint32_t a = addr & 0x1FFFFFFFu;
    if (len) *len = 0;
    if (g_cur_mem == NULL || g_cpu == NULL || (desc & 0x8u) == 0) return NULL;
    if (a >= g_cpu->mem_size || n > g_cpu->mem_size - a) return NULL;
    if (len) *len = n;
    return g_cur_mem + a;
}

static void boss_task_id(const uint8_t *buf, uint32_t buflen, uint32_t size, char *out) {
    uint32_t n = size < BOSS_TASK_ID_SIZE ? size : BOSS_TASK_ID_SIZE;
    if (buf == NULL) n = 0;
    if (n > buflen) n = buflen;
    memcpy(out, buf, n);
    out[n] = 0;
}

static void boss_command(Ipc *r, uint32_t *p) {
    uint32_t q[32];   /* save the request: the reply overwrites the buffer */
    int nq = r->normal + r->translate;
    int normal = r->normal;
    BossSession *s;
    if (nq > 32) nq = 32;
    memset(q, 0, sizeof(q));
    memcpy(q, p, (size_t)nq * 4u);
#define BOSS_TR(i) ((normal + (i) < 32) ? q[normal + (i)] : 0u)
#define BOSS_ECHO(nbuf) do { for (int i_ = 0; i_ < 2 * (nbuf); i_++) ipc_put(r, BOSS_TR(i_)); } while (0)
#define BOSS_NEED_SESSION() do { \
        s = boss_session(0); \
        if (s == NULL) { \
            if (g_log) printf("[boss] cmd 0x%04X without InitializeSession -> ResultUnknown\n", r->cmd); \
            ipc_begin(r, r->cmd, 1, 0); \
            ipc_put(r, BOSS_RESULT_UNKNOWN); \
            return; \
        } \
    } while (0)

    switch (r->cmd) {
        case 0x0001: { /* InitializeSession(program_id u64, PID): Result */
            s = boss_session(1);
            if (s != NULL) {
                /* Azahar OnlineService::InitializeSession: current_props reset,
                   task list from BOSS_SV.db (not present here). */
                memset(s->props, 0, sizeof(s->props));
            }
            if (g_log) printf("[boss] InitializeSession program_id=%08X%08X\n", q[1], q[0]);
            ipc_begin(r, 0x0001, 1, 0);
            ipc_put(r, s != NULL ? 0u : BOSS_RESULT_UNKNOWN);
            break;
        }
        case 0x0002:   /* SetStorageInfo */
        case 0x0003:   /* UnregisterStorage */
        case 0x0008:   /* RegisterNewArrivalEvent */
        case 0x0015:   /* SendPropertyHandle */
        case 0x0026:   /* DeleteNsData */
        case 0x0029:   /* SetNsDataAdditionalInfo */
        case 0x002F:   /* RegisterStorageEntry */
        case 0x0031: { /* SetStorageOption */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0004:   /* GetStorageInfo: u32 0 */
        case 0x002A:   /* GetNsDataAdditionalInfo: u32 0 */
        case 0x002E: { /* GetErrorCode: u32 0 */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x0005:   /* RegisterPrivateRootCa */
        case 0x000D:   /* ReconfigureTask */
        case 0x000F:   /* GetStepIdList */
        case 0x0017:   /* UpdateTaskInterval */
        case 0x0018:   /* UpdateTaskCount */
        case 0x001C:   /* StartTask */
        case 0x001D:   /* StartTaskImmediate */
        case 0x001E:   /* CancelTask */
        case 0x0025:   /* GetTaskInfo */
        case 0x0033:   /* StartBgImmediate */
        case 0x0035: { /* RegisterImmediateTask */
            /* Azahar: MakeBuilder(1,2), Result + echo of the mapped buffer.
               StartTask* triggers nothing without network. */
            if (g_log) printf("[boss] cmd 0x%04X size=%u (no network: no effect)\n",
                              r->cmd, q[0]);
            ipc_begin(r, r->cmd, 1, 2);
            put_result(r);
            BOSS_ECHO(1);
            break;
        }
        case 0x0006:   /* RegisterPrivateClientCert: 2 Buffer */
        case 0x0036:   /* SetTaskQuery */
        case 0x0037: { /* GetTaskQuery */
            ipc_begin(r, r->cmd, 1, 4);
            put_result(r);
            BOSS_ECHO(2);
            break;
        }
        case 0x0007: { /* GetNewArrivalFlag: u8 */
            ipc_begin(r, 0x0007, 2, 0);
            put_result(r);
            ipc_put(r, 0);   /* Azahar new_arrival_flag (never set) */
            break;
        }
        case 0x0009: { /* SetOptoutFlag(u8) */
            g_boss_optout_flag = (uint8_t)(q[0] & 0xFFu);
            ipc_begin(r, 0x0009, 1, 0);
            put_result(r);
            break;
        }
        case 0x000A: { /* GetOptoutFlag: u8 */
            ipc_begin(r, 0x000A, 2, 0);
            put_result(r);
            ipc_put(r, g_boss_optout_flag);
            break;
        }
        case 0x000B: { /* RegisterTask(size, u8, u8, MappedBuffer task_id) */
            uint32_t blen = 0;
            uint8_t *b = boss_mapped(BOSS_TR(0), BOSS_TR(1), &blen);
            char id[BOSS_TASK_ID_SIZE + 1];
            BOSS_NEED_SESSION();
            boss_task_id(b, blen, q[0], id);
            {
                int i, found = -1;
                for (i = 0; i < s->ntasks; i++)
                    if (strcmp(s->tasks[i], id) == 0) found = i;
                if (found < 0 && s->ntasks < BOSS_MAX_TASKS) found = s->ntasks++;
                if (found >= 0) memcpy(s->tasks[found], id, sizeof(s->tasks[found]));
            }
            /* current_props are handed over to the task and reset. */
            memset(s->props, 0, sizeof(s->props));
            if (g_log) printf("[boss] RegisterTask \"%s\" -> %d Tasks\n", id, s->ntasks);
            ipc_begin(r, 0x000B, 1, 2);
            put_result(r);
            BOSS_ECHO(1);
            break;
        }
        case 0x000C: { /* UnregisterTask(size, u8, MappedBuffer task_id) */
            uint32_t blen = 0, res = 0;
            uint8_t *b = boss_mapped(BOSS_TR(0), BOSS_TR(1), &blen);
            char id[BOSS_TASK_ID_SIZE + 1];
            BOSS_NEED_SESSION();
            if (q[0] > BOSS_TASK_ID_SIZE) {
                res = BOSS_RESULT_UNKNOWN;
            } else {
                int i, found = -1;
                boss_task_id(b, blen, q[0], id);
                for (i = 0; i < s->ntasks; i++)
                    if (strcmp(s->tasks[i], id) == 0) found = i;
                if (found < 0) {
                    res = BOSS_RESULT_TASK_NOT_FOUND;
                } else {
                    for (i = found; i + 1 < s->ntasks; i++)
                        memcpy(s->tasks[i], s->tasks[i + 1], sizeof(s->tasks[i]));
                    s->ntasks--;
                }
                if (g_log) printf("[boss] UnregisterTask \"%s\" -> %08X\n", id, res);
            }
            ipc_begin(r, 0x000C, 1, 2);
            ipc_put(r, res);
            BOSS_ECHO(1);
            break;
        }
        case 0x000E: { /* GetTaskIdList: fills current_props 0x35/0x36 */
            uint32_t sz = 0;
            int off_n, off_l;
            BOSS_NEED_SESSION();
            off_n = boss_prop_offset(0x35, NULL);
            off_l = boss_prop_offset(0x36, &sz);
            {
                uint16_t n = (uint16_t)s->ntasks;
                memcpy(s->props + off_n, &n, 2);
                memset(s->props + off_l, 0, sz);
                for (int i = 0; i < s->ntasks; i++)
                    memcpy(s->props + off_l + i * BOSS_TASK_ID_SIZE, s->tasks[i],
                           BOSS_TASK_ID_SIZE);
            }
            if (g_log) printf("[boss] GetTaskIdList -> %d Tasks\n", s->ntasks);
            ipc_begin(r, 0x000E, 1, 0);
            put_result(r);
            break;
        }
        case 0x0010: case 0x0011: case 0x0012:
        case 0x0013: { /* GetNsDataIdList*(filter, max, start_idx, start_id, Buffer) */
            BOSS_NEED_SESSION();
            if (g_log) printf("[boss] GetNsDataIdList%s filter=%08X max=%u -> 0 entries\n",
                              r->cmd == 0x0010 ? "" : "N", q[0], q[1]);
            ipc_begin(r, r->cmd, 3, 2);
            put_result(r);
            ipc_put(r, 0);   /* number of entries returned (u16) */
            ipc_put(r, 0);   /* last word index (u16) */
            BOSS_ECHO(1);
            break;
        }
        case 0x0014: { /* SendProperty(u16 id, size, MappedBuffer) */
            uint32_t psize = 0, blen = 0, res = 0;
            uint8_t *b = boss_mapped(BOSS_TR(0), BOSS_TR(1), &blen);
            int off;
            BOSS_NEED_SESSION();
            off = boss_prop_offset((uint16_t)(q[0] & 0xFFFFu), &psize);
            if (off < 0) {
                res = BOSS_RESULT_UNKNOWN_PROPERTY;
            } else if (b != NULL) {
                uint32_t n = q[1] < psize ? q[1] : psize;
                if (n > blen) n = blen;
                memset(s->props + off, 0, psize);
                memcpy(s->props + off, b, n);
            }
            if (g_log) printf("[boss] SendProperty id=0x%02X size=%u -> %08X\n",
                              q[0] & 0xFFFFu, q[1], res);
            ipc_begin(r, 0x0014, 1, 2);
            ipc_put(r, res);
            BOSS_ECHO(1);
            break;
        }
        case 0x0016: { /* ReceiveProperty(u16 id, size, MappedBuffer): Result, size */
            uint32_t psize = 0, blen = 0, res = 0;
            uint8_t *b = boss_mapped(BOSS_TR(0), BOSS_TR(1), &blen);
            int off;
            BOSS_NEED_SESSION();
            off = boss_prop_offset((uint16_t)(q[0] & 0xFFFFu), &psize);
            if (off < 0) {
                /* Azahar: also in the error case MakeBuilder(2,2). */
                res = BOSS_RESULT_UNKNOWN_PROPERTY;
            } else if (b != NULL) {
                uint32_t n = q[1] < psize ? q[1] : psize;
                if (n > blen) n = blen;
                memcpy(b, s->props + off, n);
            }
            if (g_log) printf("[boss] ReceiveProperty id=0x%02X size=%u -> %08X\n",
                              q[0] & 0xFFFFu, q[1], res);
            ipc_begin(r, 0x0016, 2, 2);
            ipc_put(r, res);
            ipc_put(r, q[1]);
            BOSS_ECHO(1);
            break;
        }
        case 0x0019:   /* GetTaskInterval: u32 0 */
        case 0x001A:   /* GetTaskCount: u32 0 */
        case 0x0023:   /* GetTaskStatus: u8 0 */
        case 0x0024:   /* GetTaskError: u8 0 */
        case 0x0034: { /* GetTaskProperty0: u8 0 */
            ipc_begin(r, r->cmd, 2, 2);
            put_result(r);
            ipc_put(r, 0);
            BOSS_ECHO(1);
            break;
        }
        case 0x001B: { /* GetTaskServiceStatus: u8 1 (Azahar constant) */
            ipc_begin(r, 0x001B, 2, 2);
            put_result(r);
            ipc_put(r, 1);
            BOSS_ECHO(1);
            break;
        }
        case 0x001F: { /* GetTaskFinishHandle: CopyHandle(Event) */
            if (g_boss_task_finish_event == 0)
                g_boss_task_finish_event = new_event_handle("boss-taskfin", 0);
            ipc_begin(r, 0x001F, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, g_boss_task_finish_event);
            break;
        }
        case 0x0020:   /* GetTaskState: u8 status, u32 value, u8 */
        case 0x0021:   /* GetTaskResult: u8, u32, u8 */
        case 0x0022: { /* GetTaskCommErrorCode: u32, u32, u8 */
            if (g_log) printf("[boss] cmd 0x%04X -> Status 0\n", r->cmd);
            ipc_begin(r, r->cmd, 4, 2);
            put_result(r);
            ipc_put(r, 0);
            ipc_put(r, 0);
            ipc_put(r, 0);
            BOSS_ECHO(1);
            break;
        }
        case 0x0027: { /* GetNsDataHeaderInfo: no NsData */
            BOSS_NEED_SESSION();
            if (g_log) printf("[boss] GetNsDataHeaderInfo id=%08X -> NsDataNotFound\n", q[0]);
            ipc_begin(r, 0x0027, 1, 2);
            ipc_put(r, BOSS_RESULT_NSDATA_NOT_FOUND);
            BOSS_ECHO(1);
            break;
        }
        case 0x0028: { /* ReadNsData: no NsData -> (1,0) */
            BOSS_NEED_SESSION();
            if (g_log) printf("[boss] ReadNsData id=%08X -> NsDataNotFound\n", q[0]);
            ipc_begin(r, 0x0028, 1, 0);
            ipc_put(r, BOSS_RESULT_NSDATA_NOT_FOUND);
            break;
        }
        case 0x002B: { /* SetNsDataNewFlag(id, u8) */
            g_boss_ns_data_new_flag = (uint8_t)(q[1] & 0xFFu);
            ipc_begin(r, 0x002B, 1, 0);
            put_result(r);
            break;
        }
        case 0x002C: { /* GetNsDataNewFlag(id): u8 */
            ipc_begin(r, 0x002C, 2, 0);
            put_result(r);
            ipc_put(r, g_boss_ns_data_new_flag);
            break;
        }
        case 0x002D: { /* GetNsDataLastUpdate(id): entry missing -> ResultUnknown */
            BOSS_NEED_SESSION();
            ipc_begin(r, 0x002D, 1, 0);
            ipc_put(r, BOSS_RESULT_UNKNOWN);
            break;
        }
        case 0x0030: { /* GetStorageEntryInfo: u32 0, u16 0 */
            ipc_begin(r, 0x0030, 3, 0);
            put_result(r);
            ipc_put(r, 0);
            ipc_put(r, 0);
            break;
        }
        case 0x0032: { /* GetStorageOption: u32, u8, u16, u16 (all 0) */
            ipc_begin(r, 0x0032, 5, 0);
            put_result(r);
            for (int i = 0; i < 4; i++) ipc_put(r, 0);
            break;
        }
        default:
            generic_command(r, SVC_BOSS);
            break;
    }
#undef BOSS_TR
#undef BOSS_ECHO
#undef BOSS_NEED_SESSION
}

/* ac:u (connection management). Command set and reply layouts as in Azahar
 * ac/ac.cpp. Deviation: on ConnectAsync, Azahar reports an existing
 * Internet connection (ac_connected = true, GetStatus STATUS_INTERNET). The
 * port has no network and models a console without a reachable access point as follows:
 * ConnectAsync completes at once (event signaled), the connection
 * does not come about. GetConnectResult then returns 0xE0A09D2E (AC 302,
 * InvalidState, Usage) - the code that Azahar uses for "not connected"
 * (CancelConnectAsync); the real error code of a console without
 * an access point is not set by Azahar. */
#define AC_RESULT_NOT_CONNECTED 0xE0A09D2Eu   /* 302, AC(39), InvalidState, Usage */
#define AC_RESULT_ALREADY_CONNECTED 0xE0A09D2Du /* 301 */
#define AC_CONFIG_SIZE 0x200                 /* Azahar ACConfig */
static int g_ac_connected = 0;
static uint32_t g_ac_disconnect_event = 0;

/* Fill reply StaticBuffer 0 with n bytes from src (NULL = zeros). */
static void ac_put_static_config(Ipc *r, const uint8_t *src, uint32_t n) {
    uint32_t dsc = r->buf[0x40];
    uint32_t addr = ipc_resp_static_buffer_addr(r->buf, 0);
    uint32_t cap = dsc >> 14;
    if (n > cap) n = cap;
    if (addr != 0 && g_cpu != NULL && (addr & 0x1FFFFFFFu) + n <= g_cpu->mem_size) {
        uint8_t *dst = g_cur_mem + (addr & 0x1FFFFFFFu);
        if (src != NULL) memmove(dst, src, n);
        else memset(dst, 0, n);
    } else {
        n = 0;
    }
    ipc_put(r, 0x2u | (n << 14));
    ipc_put(r, addr);
}

static void ac_signal(uint32_t handle) {
    Handle *hh = get_handle(handle);
    if (hh != NULL) hs_signal(hh);
}

static void ac_command(Ipc *r, uint32_t *p) {
    uint32_t q[16];
    int nq = r->normal + r->translate;
    if (nq > 16) nq = 16;
    memset(q, 0, sizeof(q));
    memcpy(q, p, (size_t)nq * 4u);
    switch (r->cmd) {
        case 0x0001: { /* CreateDefaultConfig: Result + StaticBuffer(ACConfig) */
            ipc_begin(r, 0x0001, 1, 2);
            put_result(r);
            ac_put_static_config(r, NULL, AC_CONFIG_SIZE);   /* default_config{} */
            break;
        }
        case 0x0004: { /* ConnectAsync(PID, CopyHandle event, StaticBuffer config) */
            /* Translate: [0..1] PID descriptor, [2..3] handle, [4..5] buffer. */
            uint32_t ev_h = (r->translate >= 4) ? q[r->normal + 3] : 0u;
            ac_signal(ev_h);              /* connection attempt finished ... */
            g_ac_connected = 0;           /* ... without connection */
            if (g_log) printf("[ac] ConnectAsync event=%u -> no network\n", ev_h);
            ipc_begin(r, 0x0004, 1, 0);
            put_result(r);
            break;
        }
        case 0x0005: { /* GetConnectResult */
            uint32_t res = g_ac_connected ? 0u : AC_RESULT_NOT_CONNECTED;
            if (g_log) printf("[ac] GetConnectResult -> %08X\n", res);
            ipc_begin(r, 0x0005, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x0007: { /* CancelConnectAsync */
            ipc_begin(r, 0x0007, 1, 0);
            ipc_put(r, g_ac_connected ? AC_RESULT_ALREADY_CONNECTED : AC_RESULT_NOT_CONNECTED);
            break;
        }
        case 0x0008: { /* CloseAsync(PID, CopyHandle event) */
            uint32_t ev_h = (r->translate >= 4) ? q[r->normal + 3] : 0u;
            if (g_ac_connected && g_ac_disconnect_event != 0) ac_signal(g_ac_disconnect_event);
            ac_signal(ev_h);
            g_ac_connected = 0;
            ipc_begin(r, 0x0008, 1, 0);
            put_result(r);
            break;
        }
        case 0x0009:   /* GetCloseResult */
        case 0x002F:   /* GetNZoneBeaconNotFoundEvent (event: see below) */
        case 0x0040: { /* SetClientVersion */
            if (r->cmd == 0x002F && r->translate >= 4) ac_signal(q[r->normal + 3]);
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0030: { /* RegisterDisconnectEvent(PID, CopyHandle event) */
            g_ac_disconnect_event = (r->translate >= 4) ? q[r->normal + 3] : 0u;
            ipc_begin(r, 0x0030, 1, 0);
            put_result(r);
            break;
        }
        case 0x000C: { /* GetStatus: without connection STATUS_DISCONNECTED (0) */
            ipc_begin(r, 0x000C, 2, 0);
            put_result(r);
            ipc_put(r, g_ac_connected ? 3u : 0u);
            break;
        }
        case 0x000D: { /* GetWifiStatus: 0 = not connected */
            ipc_begin(r, 0x000D, 2, 0);
            put_result(r);
            ipc_put(r, g_ac_connected ? 1u : 0u);
            break;
        }
        case 0x0027: { /* GetInfraPriority(StaticBuffer config): u32 0 */
            ipc_begin(r, 0x0027, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x002D: { /* SetRequestEulaVersion(u8, u8, StaticBuffer config) */
            /* Azahar: input config returned unchanged as StaticBuffer 0. */
            uint32_t in_dsc = (r->translate >= 2) ? q[r->normal] : 0u;
            uint32_t in_addr = (r->translate >= 2) ? q[r->normal + 1] : 0u;
            uint32_t n = in_dsc >> 14;
            const uint8_t *src = NULL;
            if (in_addr != 0 && g_cpu != NULL && (in_addr & 0x1FFFFFFFu) + n <= g_cpu->mem_size)
                src = g_cur_mem + (in_addr & 0x1FFFFFFFu);
            else
                n = 0;
            ipc_begin(r, 0x002D, 1, 2);
            put_result(r);
            ac_put_static_config(r, src, n);
            break;
        }
        case 0x0036: { /* GetConnectingProxyEnable: false */
            ipc_begin(r, 0x0036, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x003E: { /* IsConnected(u32, descriptor, u32): bool */
            ipc_begin(r, 0x003E, 2, 0);
            put_result(r);
            ipc_put(r, (uint32_t)g_ac_connected);
            break;
        }
        default:
            generic_command(r, SVC_AC);
            break;
    }
}

/* err:f (port, svcConnectToPort). Azahar err_f.cpp ThrowFatalError (0x0001):
 * 32 words ErrInfo = ErrInfoCommon (specifier u8, rev_high u8, rev_low u16,
 * result_code, pc_address, pid, title_id lo/hi, app_title_id lo/hi) + 0x60
 * bytes, type-dependent (Exception: ExceptionInfo + 16 registers + CPSR;
 * ResultFailure: message text). On the console the system shows the
 * error screen and the application halts; Azahar stops the emulation.
 * The port reports the error clearly in the log ([errf]) and replies like
 * Azahar with result 0. Afterwards the calling guest thread typically
 * puts itself to sleep (guest frames stop). */
static int g_errf_count = 0;
static void errf_command(Ipc *r, uint32_t *p) {
    if (r->cmd == 0x0001 && r->normal >= 8) {
        static const char *types[] = {"Generic", "Corrupted", "CardRemoved", "Exception",
                                      "ResultFailure", "Logged"};
        uint32_t spec = p[0] & 0xFFu;
        uint32_t res = p[1];
        uint32_t pc = p[2];
        g_errf_count++;
        printf("[errf] ThrowFatalError #%d typ=%u (%s) result=%08X pc=%08X pid=%u "
               "title=%08X%08X rev=%02X/%04X\n",
               g_errf_count, spec, spec < 6 ? types[spec] : "?", res, pc, p[3], p[5], p[4],
               (p[0] >> 8) & 0xFFu, p[0] >> 16);
        printf("[errf]   result: level=%u summary=%u module=%u desc=%u\n",
               res >> 27, (res >> 21) & 0x3Fu, (res >> 10) & 0xFFu, res & 0x3FFu);
        if (spec == 3 && r->normal >= 31) {
            /* ExceptionData from word 8: type, sr, ar, fpexc, fpinst, fpinst2,
               then r0..r15 (words 14..29) and CPSR (word 30). */
            printf("[errf]   exception typ=%u sr=%08X ar=%08X sp=%08X lr=%08X pc=%08X cpsr=%08X\n",
                   p[8] & 0xFFu, p[9], p[10], p[27], p[28], p[29], p[30]);
        } else if (spec == 4 && r->normal >= 32) {
            char msg[0x61];
            memcpy(msg, &p[8], 0x60);
            msg[0x60] = 0;
            for (int i = 0; msg[i]; i++)
                if ((unsigned char)msg[i] < 0x20 || (unsigned char)msg[i] > 0x7E) msg[i] = '.';
            printf("[errf]   message: \"%s\"\n", msg);
        }
        printf("[errf]   guest thread th=%03X blk=%08X lr=%08X: game reports a fatal "
               "error (on the console: error screen, application halted)\n",
               (uint32_t)((g_cpu ? g_cpu->tpidruro : 0) >> 12) & 0xFFFu, arm_last_block,
               g_cpu ? g_cpu->r[14] : 0u);
        fflush(stdout);
        ipc_begin(r, 0x0001, 1, 0);
        put_result(r);
        return;
    }
    generic_command(r, SVC_ERRF);
}

/* cecd:u (StreetPass). Azahar cecd.cpp: Stop, GetCecdState (NdmStatusIdle),
 * GetCecInfoEventHandle and GetChangeStateEventHandle (each its own event
 * as copy handle). If these replies were missing, the game read after saving
 * leftover bytes of the command buffer as state or handle and hung in a
 * wait loop (guest frames kept running). */
static uint32_t g_cecd_info_ev = 0, g_cecd_state_ev = 0;
static uint32_t cecd_event(uint32_t *slot, const char *name) {
    if (*slot == 0u) {
        uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, name);
        Handle *hh = get_handle(h);
        if (hh != NULL) {
            hh->kind = HK_EVENT;
            hh->reset_type = 0;   /* OneShot */
            hh->signaled = 0;
        }
        *slot = h;
    }
    return *slot;
}

static void cecd_command(Ipc *r, uint32_t *p) {
    (void)p;
    switch (r->cmd) {
        case 0x000C: /* Stop(command): Result */
            ipc_begin(r, 0x000C, 1, 0);
            put_result(r);
            break;
        case 0x000E: /* GetCecdState: Result + CecdState */
            ipc_begin(r, 0x000E, 2, 0);
            put_result(r);
            ipc_put(r, 1u);   /* NdmStatusIdle */
            break;
        case 0x000F: /* GetCecInfoEventHandle: Result + Copy-Handle */
            ipc_begin(r, 0x000F, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, cecd_event(&g_cecd_info_ev, "cecd-info"));
            break;
        case 0x0010: /* GetChangeStateEventHandle: Result + Copy-Handle */
            ipc_begin(r, 0x0010, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, cecd_event(&g_cecd_state_ev, "cecd-state"));
            break;
        default:
            generic_command(r, SVC_CECD);
            break;
    }
}

static void ptm_command(Ipc *r, uint32_t *p) {
    switch (r->cmd) {
        case 0x0005:   /* GetAdapterState: Result + bool */
        case 0x0006:   /* GetShellState: Result + bool */
        case 0x0007:   /* GetBatteryLevel: Result + Level */
        case 0x0008:   /* GetBatteryChargeState: Result + bool */
        case 0x0009: { /* GetPedometerState: Result + bool */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x000B: { /* GetStepHistory: Result + StaticBuffer-Echo */
            /* Azahar (ptm.cpp): MakeBuilder(1,2), PushStaticBuffer. */
            ipc_begin(r, 0x000B, 1, 2);
            put_result(r);
            for (int i = 0; i < 2; i++) ipc_put(r, (r->translate >= 2) ? p[r->normal + i] : 0u);
            break;
        }
        case 0x000C: { /* GetTotalStepCount: Result + StepCount */
            ipc_begin(r, 0x000C, 2, 0);
            put_result(r);
            ipc_put(r, 0);      /* StepCount */
            break;
        }
        default:
            generic_command(r, SVC_PTM_U);
            break;
    }
}

/* DSP interrupt events: RegisterInterruptEvents (cmd 0x0015) binds per
 * (InterruptType, Pipe) one guest event (Azahar dsp_dsp.cpp GetInterruptEvent). */
#define DSP_INT_TYPES 3
#define DSP_NUM_PIPES 8
static uint32_t g_dsp_events[DSP_INT_TYPES][DSP_NUM_PIPES];

/* DSP pipe data and semaphore event. Azahar keeps a buffer per pipe
 * (audio_core/hle/hle.cpp PipeRead/PipeWrite) and a OneShot semaphore event
 * (service/dsp/dsp_dsp.cpp), which is not signaled in advance. */
#define DSP_PIPE_CAP 0x10000
static uint8_t g_dsp_pipe[DSP_NUM_PIPES][DSP_PIPE_CAP];
static uint32_t g_dsp_pipe_len[DSP_NUM_PIPES];
static uint32_t g_dsp_semaphore_ev = 0;

static void dsp_signal_events(int type, int pipe) {
    if (type < 0 || type >= DSP_INT_TYPES || pipe < 0 || pipe >= DSP_NUM_PIPES)
        return;
    {
        uint32_t ev = g_dsp_events[type][pipe];
        Handle *hh = get_handle(ev);
        if (hh != NULL) {
            hh->signaled = 1;
            if (g_wstat) {
                long long fd = audio_dsp_last_flush_delay_us();
                hh->sig_us = host_us();
                if (fd > 10000)
                    printf("[wstat] t=%llu dsp delivery %lld ms late\n",
                           (unsigned long long)((host_ns() - g_boot_ns) / 1000000ull), fd / 1000);
            }
        }
    }
}

static void dsp_interrupt_cb(int type, int pipe) {
    dsp_signal_events(type, pipe);
}

static void dsp_pipe_append(int ch, const void *src, uint32_t n) {
    if (ch < 0 || ch >= DSP_NUM_PIPES) return;
    if (n > DSP_PIPE_CAP - g_dsp_pipe_len[ch]) n = DSP_PIPE_CAP - g_dsp_pipe_len[ch];
    if (n == 0) return;
    memcpy(g_dsp_pipe[ch] + g_dsp_pipe_len[ch], src, n);
    g_dsp_pipe_len[ch] += n;
}

static uint32_t dsp_pipe_read(int ch, uint8_t *dst, uint32_t n) {
    if (ch < 0 || ch >= DSP_NUM_PIPES) return 0;
    if (n > g_dsp_pipe_len[ch]) n = g_dsp_pipe_len[ch];
    if (n == 0) return 0;
    memcpy(dst, g_dsp_pipe[ch], n);
    memmove(g_dsp_pipe[ch], g_dsp_pipe[ch] + n, g_dsp_pipe_len[ch] - n);
    g_dsp_pipe_len[ch] -= n;
    return n;
}

/* Azahar audio_core/hle/hle.cpp AudioPipeWriteStructAddresses: 15 DSP-DRAM-
 * addresses (shared_memory.h), base 0x8000, then pipe interrupt. */
static void dsp_audio_struct_addresses(void) {
    static const uint16_t addrs[15] = {
        0xBFFF, 0x9E92, 0x8680, 0xA792, 0x9430, 0x8400, 0x8540, 0x9492,
        0x8710, 0x8410, 0xA912, 0xAA12, 0xAAD2, 0xAC52, 0xAC5C,
    };
    uint8_t buf[2 + 15 * 2];
    buf[0] = 15; buf[1] = 0;
    for (int i = 0; i < 15; i++) {
        buf[2 + i * 2] = (uint8_t)(addrs[i] & 0xFF);
        buf[2 + i * 2 + 1] = (uint8_t)(addrs[i] >> 8);
    }
    /* Azahar AudioPipeWriteStructAddresses appends to the pipe; it is cleared
     * only on Initialize/Wakeup (ResetPipes), which WriteProcessPipe does. */
    dsp_pipe_append(2, buf, sizeof(buf));   /* DspPipe::Audio */
    dsp_signal_events(2, 2);                /* InterruptType::Pipe, Audio */}

static void dsp_command(Ipc *r, uint32_t *p) {
    /* Reply layouts as in Azahar src/core/hle/service/dsp/dsp_dsp.cpp. */
    switch (r->cmd) {
        case 0x0001: { /* RecvData: Result + value (Azahar DspHle::RecvData) */
            ipc_begin(r, 0x0001, 2, 0);
            put_result(r);
            ipc_put(r, audio_dsp_recv_data());
            break;
        }
        case 0x0002: { /* RecvDataIsReady: Result + bool */
            ipc_begin(r, 0x0002, 2, 0);
            put_result(r);
            ipc_put(r, (uint32_t)audio_dsp_recv_data_ready());
            break;
        }
        case 0x0007: { /* SetSemaphore: Result
                          Azahar DspHle::SetSemaphore is a no-op; the
                          pipe interrupts come per audio frame from
                          runtime/audio/dsp_hle.c. */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0017: { /* SetSemaphoreMask: Result */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x000C: { /* ConvertProcessAddressFromDspDram: Result + ARM address */
            uint32_t dsp_addr = p[0];
            /* Azahar dsp_dsp.cpp: (addr << 1) + DSP_RAM_VADDR (0x1FF00000) + 0x40000 */
            uint32_t arm = (dsp_addr << 1) + 0x1FF00000u + 0x40000u;
            ipc_begin(r, 0x000C, 2, 0);
            put_result(r);
            ipc_put(r, arm);
            if (g_log) printf("[dsp] ConvertProcessAddress 0x%X -> 0x%X\n", dsp_addr, arm);
            break;
        }
        case 0x000D: { /* WriteProcessPipe: Result
                          data into the pipe buffer (Azahar PipeWrite). */
            uint32_t ch = p[0];
            uint32_t size = p[1];
            uint32_t addr = 0;
            if (r->translate >= 2) addr = p[r->normal + 1];
            if (addr != 0 && size != 0 && g_cpu != NULL &&
                (addr & 0x1FFFFFFFu) + size <= g_cpu->mem_size) {
                const uint8_t *src = g_cur_mem + (addr & 0x1FFFFFFFu);
                if (ch == 2) {
                    /* Audio pipe: StateChange (Initialize/Shutdown/Wakeup/
                       Sleep) to the DSP HLE module; the struct addresses
                       are written by the callback (Azahar PipeWrite).  Initialize
                       and Wakeup clear all pipe buffers (ResetPipes). */
                    if (size == 4 && (src[0] == 0 || src[0] == 2)) {
                        for (int i = 0; i < DSP_NUM_PIPES; i++) g_dsp_pipe_len[i] = 0;
                    }
                    audio_dsp_pipe_write(src, size);
                } else {
                    dsp_pipe_append((int)ch, src, size);
                    dsp_signal_events(2, (int)ch);
                }
            }
            ipc_begin(r, 0x000D, 1, 0);
            put_result(r);
            if (g_log) printf("[dsp] WriteProcessPipe ch=%u size=%u addr=%08X\n",
                              ch, size, addr);
            break;
        }
        case 0x000E: { /* ReadPipe: Result + StaticBuffer (real pipe data) */
            uint32_t ch = p[0];
            uint32_t size = p[1];
            uint32_t dsc_addr = ipc_resp_static_buffer_addr(r->buf, 0);
            uint32_t n = 0;
            if (size != 0 && dsc_addr != 0 && g_cpu != NULL &&
                (dsc_addr & 0x1FFFFFFFu) + size <= g_cpu->mem_size) {
                n = dsp_pipe_read((int)ch, g_cur_mem + (dsc_addr & 0x1FFFFFFFu), size);
            }
            ipc_begin(r, 0x000E, 1, 2);
            put_result(r);
            ipc_put(r, 0x2u | ((n & 0x3FFFFu) << 14));
            ipc_put(r, dsc_addr);
            if (g_log) printf("[dsp] ReadPipe ch=%u size=%u -> %u\n", ch, size, n);
            break;
        }
        case 0x000F: { /* GetPipeReadableSize: Result + u16 */
            uint32_t ch = p[0];
            uint32_t avail = (ch < DSP_NUM_PIPES) ? g_dsp_pipe_len[ch] : 0;
            ipc_begin(r, 0x000F, 2, 0);
            put_result(r);
            ipc_put(r, avail > 0xFFFFu ? 0xFFFFu : avail);
            break;
        }
        case 0x0010: { /* ReadPipeIfPossible: Result + size + StaticBuffer */
            uint32_t ch = p[0];
            uint32_t size = p[2];
            uint32_t dsc_addr = ipc_resp_static_buffer_addr(r->buf, 0);
            uint32_t n = 0;
            /* Azahar: read only if enough data is available. */
            if (ch < DSP_NUM_PIPES && size != 0 && dsc_addr != 0 &&
                g_dsp_pipe_len[ch] >= size && g_cpu != NULL &&
                (dsc_addr & 0x1FFFFFFFu) + size <= g_cpu->mem_size) {
                n = dsp_pipe_read((int)ch, g_cur_mem + (dsc_addr & 0x1FFFFFFFu), size);
            }
            ipc_begin(r, 0x0010, 2, 2);
            put_result(r);
            ipc_put(r, n);
            ipc_put(r, 0x2u | ((n & 0x3FFFFu) << 14));
            ipc_put(r, dsc_addr);
            if (g_log) printf("[dsp] ReadPipeIfPossible ch=%u size=%u -> %u\n", ch, size, n);
            break;
        }
        case 0x0011: { /* LoadComponent: Result + bool + MappedBuffer echo */
            uint32_t dsc_flags = 0, dsc_addr = 0;
            /* Buffer the parameters before the reply (ipc_put() overwrites p). */
            uint32_t size = (r->normal >= 1) ? p[0] : 0u;
            if (r->translate >= 2) {
                dsc_flags = p[r->normal];
                dsc_addr = p[r->normal + 1];
            }
            ipc_begin(r, 0x0011, 2, 2);
            put_result(r);
            ipc_put(r, 1);          /* true = loaded */
            ipc_put(r, dsc_flags);
            ipc_put(r, dsc_addr);
            if (g_log) printf("[dsp] LoadComponent size=0x%X -> ok\n", size);
            break;
        }
        case 0x0012: { /* UnloadComponent: Result */
            ipc_begin(r, 0x0012, 1, 0);
            put_result(r);
            break;
        }
        case 0x0013:   /* FlushDataCache */
        case 0x0014:   /* InvalidateDataCache */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        case 0x0015: { /* RegisterInterruptEvents: Result
                          Params (Azahar): interrupt(type), channel(pipe),
                          CopyHandle(event). */
            uint32_t type = p[0];
            uint32_t chan = p[1];
            uint32_t ev = (r->translate >= 2) ? p[r->normal + 1] : 0u;
            if (type < DSP_INT_TYPES && chan < DSP_NUM_PIPES) {
                g_dsp_events[type][chan] = ev;
                if (g_log) printf("[dsp] RegisterInterruptEvents type=%u pipe=%u ev=%u\n",
                                  type, chan, ev);
            }
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0016: { /* GetSemaphoreEventHandle: Result + CopyHandle(Event)
                          Azahar: OneShot event, not signaled in advance here.
                          signaled. */
            if (g_dsp_semaphore_ev == 0)
                g_dsp_semaphore_ev = new_event_handle("dsp-sem", 0);
            ipc_begin(r, 0x0016, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, g_dsp_semaphore_ev);
            if (g_log) printf("[dsp] GetSemaphoreEventHandle -> %u\n", g_dsp_semaphore_ev);
            break;
        }
        case 0x001F: { /* GetHeadphoneStatus: Result + bool */
            ipc_begin(r, 0x001F, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x0020: { /* ForceHeadphoneOut: Result */
            ipc_begin(r, 0x0020, 1, 0);
            put_result(r);
            break;
        }
        default:
            generic_command(r, SVC_DSP);
            break;
    }
}

/* GSP service: command numbers as on real hardware / in Azahar
 * (gsp_gpu.cpp): 0x0001-0x0003 WriteHWRegs*, 0x0004 ReadHWRegs,
 * 0x0005 SetBufferSwap, 0x0006 SetCommandList, 0x0007 RequestDma,
 * 0x000C TriggerCmdReqQueue, 0x0013 RegisterInterruptRelayQueue,
 * 0x0018 ImportDisplayCaptureInfo. */

/* ---------- GSP interrupts and GX commands ----------
 * Layout after 3dbrew "GSP Shared Memory" and Azahar (gsp_gpu.cpp,
 * gsp_command.h, gsp_interrupt.h). The GSP shared memory is mapped by the game
 * via svcMapMemoryBlock to 0x10002000 (size 0x1000):
 *   +0x000 + tid*0x40  InterruptRelayQueue (max. 4 threads)
 *   +0x200 + tid*0x80  FrameBufferUpdate per screen (0x40 per screen)
 *   +0x800 + tid*0x200 CommandBuffer (header + 15 commands)
 * Interrupt-IDs: PSC0=0, PSC1=1, PDC0=2, PDC1=3, PPF=4, P3D=5, DMA=6. */
#define GSP_SHMEM_BASE      0x10002000u
#define GSP_RELAY_SLOTS     0x34
#define GSP_RELAY_PDC_LIMIT 0x20

enum {
    GSP_IRQ_PSC0 = 0,
    GSP_IRQ_PSC1 = 1,
    GSP_IRQ_PDC0 = 2,
    GSP_IRQ_PDC1 = 3,
    GSP_IRQ_PPF  = 4,
    GSP_IRQ_P3D  = 5,
    GSP_IRQ_DMA  = 6,
};

/* Protects the InterruptRelayQueue against concurrent access by the
 * VBlank thread and GSP IPC. Statically initialized, no init needed. */
static SRWLOCK g_gsp_srw = SRWLOCK_INIT;
static volatile int g_gsp_registered = 0;
static volatile int g_gsp_thread_id = 0;
static volatile int g_gsp_right_thread = -1;

static uint32_t gsp_rd32(ArmCpu *c, uint32_t off) {
    uint32_t v = 0;
    off &= 0x1FFFFFFFu;
    if (off + 4u <= c->mem_size) memcpy(&v, c->mem + off, 4);
    return v;
}

static void gsp_wr32(ArmCpu *c, uint32_t off, uint32_t v) {
    off &= 0x1FFFFFFFu;
    if (off + 4u <= c->mem_size) memcpy(c->mem + off, &v, 4);
}

/* Enqueues an interrupt into the RelayQueue of the registered thread and
 * signals its event (Azahar SignalInterruptForThread /
 * ProcessPendingInterruptImpl). PDC0/PDC1 are no longer enqueued from 0x20 entries
 * on, but counted as "missed"; other interrupts set
 * the error code from 0x34 on. */
static void gsp_signal_interrupt(int id) {
    ft_ev(FT_IRQ, (uint32_t)id);
    ArmCpu *c = g_cpu;
    int tid = g_gsp_thread_id;
    uint32_t base;
    uint8_t *q;
    Handle *evh;

    if (!g_gsp_registered || c == NULL) return;
    base = (GSP_SHMEM_BASE + (uint32_t)tid * 0x40u) & 0x1FFFFFFFu;
    if (base + 0x40u > c->mem_size) return;
    q = c->mem + base;

    AcquireSRWLockExclusive(&g_gsp_srw);
    if (id == GSP_IRQ_PDC0 || id == GSP_IRQ_PDC1) {
        if ((q[3] & 1u) != 0u) {  /* Client ignores PDC */
            ReleaseSRWLockExclusive(&g_gsp_srw);
            return;
        }
        if (q[1] >= GSP_RELAY_PDC_LIMIT) {
            uint32_t mo = base + (id == GSP_IRQ_PDC0 ? 4u : 8u);
            gsp_wr32(c, mo, gsp_rd32(c, mo) + 1u);
            ReleaseSRWLockExclusive(&g_gsp_srw);
            return;
        }
    } else if (q[1] >= GSP_RELAY_SLOTS) {
        q[2] = 1u;  /* queue_full_error */
        ReleaseSRWLockExclusive(&g_gsp_srw);
        return;
    }
    q[0xC + ((q[0] + q[1]) % GSP_RELAY_SLOTS)] = (uint8_t)id;
    q[1] = (uint8_t)(q[1] + 1u);
    ReleaseSRWLockExclusive(&g_gsp_srw);
    MemoryBarrier();

    evh = get_handle(g_gsp_irq_handle);
    if (evh != NULL) evh->signaled = 1;
}

/* GPU hardware interrupts (PSC0/PSC1 from MemoryFill, PPF from
 * DisplayTransfer/TextureCopy, P3D from the command stream) come with the
 * GSP interrupt ID from runtime/gpu (Azahar GPU::SetInterruptHandler ->
 * GSP_GPU::SignalInterrupt). */
static void gsp_pica_irq(int id) {
    if (id < 0 || id > GSP_IRQ_DMA) return;
    if (t_gpu_section) {
        gpu_irq_push(id);
        return;
    }
    gsp_signal_interrupt(id);
}


/* At VBlank, GSP applies the framebuffer info set by the game
 * in shared memory (3dbrew "Framebuffer Info", Azahar
 * GSP_GPU::SignalInterrupt -> GetFrameBufferInfo + GPU::SetBufferSwap).
 * dirty flag in the update header: bit0; info entry = index & 1. */
static void gsp_vblank_fb_update(ArmCpu *c, int tid) {
    int screen;
    int guest_updated = 0;
    if (c == NULL) return;
    gsp_fb_init();
    for (screen = 0; screen < 2; screen++) {
        uint32_t base = (GSP_SHMEM_BASE + 0x200u +
                         (uint32_t)(2 * tid + screen) * 0x40u) & 0x1FFFFFFFu;
        uint32_t info, idx, active = 0, left = 0, right = 0, st = 0, fmt = 0, shown = 0;
        uint8_t *fbu;
        if (base + 0x40u > c->mem_size) continue;
        fbu = c->mem + base;
        if ((fbu[1] & 1u) == 0u) continue;   /* not updated */
        guest_updated = 1;
        idx = fbu[0] & 1u;
        /* Azahar gsp_gpu.h: FrameBufferUpdate = {u8 index, u8 dirty, u16 pad,
           FrameBufferInfo[2] (0x1C bytes each) from +4} -> [1] at +0x20. */
        info = base + 4u + idx * 0x1Cu;
        memcpy(&active, c->mem + info + 0u, 4);
        memcpy(&left, c->mem + info + 4u, 4);
        memcpy(&right, c->mem + info + 8u, 4);
        memcpy(&st, c->mem + info + 0xCu, 4);
        memcpy(&fmt, c->mem + info + 0x10u, 4);
        memcpy(&shown, c->mem + info + 0x14u, 4);
        fbu[1] = 0;
        AcquireSRWLockExclusive(&g_gsp_fb_srw);
        gsp_fb_regs_apply(&g_gsp_fb_regs[screen], screen, active, left, right,
                          st, fmt, shown);
        ReleaseSRWLockExclusive(&g_gsp_fb_srw);
        if (left != 0u) {
            gpu_cs_enter();
            gpu_set_fb_size(left, (screen == 1) ? 320 : 400, 240);
            gpu_cs_leave();
            if (g_log)
                printf("[gsp] SetBufferSwap screen=%d fb=0x%08X stride=0x%X fmt=%X (VBlank)\n",
                       screen, left, st, fmt);
        }
    }
    /* Display switch exactly at VBlank: the visible buffer (active_fb from
     * shown_fb) is now taken over. */
    AcquireSRWLockExclusive(&g_gsp_fb_srw);
    gsp_fb_latch_locked(0);
    gsp_fb_latch_locked(1);
    ReleaseSRWLockExclusive(&g_gsp_fb_srw);
    if (guest_updated) g_gsp_guest_frames++;
    ft_ev(FT_VBL, (uint32_t)guest_updated);
}


/* Processes the GSP shared-memory command buffer (Azahar layout) and
   executes ProcessCommandList entries (id 0x01) as PICA list. */



/* ---------- Full-screen quad as real PICA vertex data ----------
 * Prepended to the engine stream (HLE_PICA_VERTEX=1), so that the 0x22F draw
 * reads real attributes instead of the HLE_PICA_QUAD fallback.
 * Register layout (Azahar regs_pipeline.h):
 *   0x200 base_address (bits1..28, value*16 = guest address)
 *   0x201/0x202 format (2 bits) + size (2 bits, elements-1) per attribute,
 *           max_attribute_index in 0x202 bits28..31
 *   0x203+3*i Loader i: data_offset, comp0..11, byte_count, component_count
 */
#define PICA_VB_ADDR 0x0CFE8000u
#define PICA_ATTR_BYTES 0x48u

static void pica_pair_put(ArmCpu *c, uint32_t a, uint32_t n, uint32_t value,
                          uint32_t id, uint32_t mask)
{
    uint32_t hdr = (id & 0xFFFFu) | ((mask & 0xFu) << 16);
    memcpy(c->mem + ((a + n * 4u) & 0x1FFFFFFFu), &value, 4);
    memcpy(c->mem + ((a + (n + 1u) * 4u) & 0x1FFFFFFFu), &hdr, 4);
}





/* Color/memory transfers (DisplayTransfer, TextureCopy, MemoryFill) and
 * the GPU MMIO register field lives in runtime/gpu/gpu.c (Azahar
 * SwBlitter/GPU::ReadReg/WriteReg). */

/* Processes the GX command buffer of the thread with GPU rights
 * (Azahar GSP_GPU::TriggerCmdReqQueue). Header: index u8, count u8,
 * status u8, ShouldStop u8; commands from +0x20, 0x20 bytes each. */
/* GPU worker: execute one GX command (without the baton, under g_gpu_cs).
 * Only queue interrupts (t_gpu_section / gpu_irq_push). */
static void gx_exec(const GxOp *op) {
    ArmCpu *c = g_cpu;
    uint32_t w[8];
    uint32_t id;
    memcpy(w, op->w, sizeof(w));
    id = w[0] & 0xFFu;
    if (c == NULL) return;
    switch (id) {
            case 0x00: { /* RequestDma: source -> destination, then DMA interrupt */
                uint32_t s0 = w[1] & 0x1FFFFFFFu;
                uint32_t s1 = w[2] & 0x1FFFFFFFu;
                uint32_t sz = w[3];
                if (sz != 0u && sz <= 0x08000000u &&
                    (uint64_t)s0 + sz <= c->mem_size &&
                    (uint64_t)s1 + sz <= c->mem_size) {
                    /* Azahar: FlushRegion(source), Invalidate(destination). */
                    uint8_t *ps = gpu_pica_guest_access(c->mem + s0, sz, 0, "dma_source");
                    uint8_t *pd = gpu_pica_guest_access(c->mem + s1, sz, 2, "dma_dest");
                    memmove(pd, ps, sz);
                    /* DMA writes guest bytes: textures in the destination range must
                       be re-checked at the next draw. */
                    gpu_pica_invalidate_tex_range(s1, sz);
                    printf("[gspq] RequestDma %08X -> %08X (%u)\n", w[1], w[2], sz);
                } else {
                    printf("[gspq] RequestDma invalid %08X -> %08X (%u)\n", w[1], w[2], sz);
                }
                gpu_irq_push(GSP_IRQ_DMA);
                break;
            }
            case 0x01: { /* SubmitCmdList (Azahar GPU::Execute) */
                uint32_t addr = w[1], size = w[2];
                /* GSP passes a virtual address; PICA registers hold, like real hardware,
                   physical addresses (Azahar
                   GPU::Execute -> VirtualToPhysicalAddress). */
                uint32_t paddr = gpu_pica_virt_to_phys(addr);
                /* Azahar: a length of 0 is allowed (it writes the
                   registers and executes nothing); only an unmappable
                   range reports P3D. */
                if (addr != 0u &&
                    (size == 0u ||
                     (uint64_t)gpu_pica_phys_to_guest(paddr) + size <= c->mem_size)) {
                    unsigned long long d0 = gpu_pica_draw_count();
                    uint64_t gt0 = g_gtime ? host_us() : 0;
                    int nops = gpu_gsp_submit_cmdlist_cmd(c, paddr, size);
                    if (g_gtime) {
                        g_gtime_us += host_us() - gt0;
                        g_gtime_lists++;
                    }
                    /* Frontier-M3: list with draws ([gpu] list ... draws=N). */
                    if (g_log) printf("[gpu] list addr=%08X paddr=%08X size=%X ops=%d draws=%llu\n",
                           addr, paddr, size, nops, gpu_pica_draw_count() - d0);
                } else {
                    /* Azahar GPU::SubmitCmdList: invalid list -> P3D. */
                    printf("[gspq] ProcessCommandList invalid %08X/%X\n", addr, size);
                    gpu_irq_push(GSP_IRQ_P3D);
                }
                break;
            }
            case 0x02: { /* MemoryFill */
                gpu_gsp_memory_fill_cmd(c, w);
                break;
            }
            case 0x03: { /* DisplayTransfer */
                gpu_gsp_display_transfer_cmd(c, w);
                break;
            }
            case 0x04: { /* TextureCopy */
                gpu_gsp_texture_copy_cmd(c, w);
                break;
            }
            default:
                break;
    }
}

static int gsp_process_cmdqueue(ArmCpu *c) {
    int qops = 0;
    int tid = g_gsp_right_thread >= 0 ? g_gsp_right_thread : g_gsp_thread_id;
    uint32_t base = (GSP_SHMEM_BASE + 0x800u + (uint32_t)tid * 0x200u) & 0x1FFFFFFFu;
    uint32_t guard;

    if (c == NULL || base + 0x200u > c->mem_size) return 0;

    for (guard = 0; guard < 0x40u; guard++) {
        uint32_t hdr = gsp_rd32(c, base);
        uint32_t n = (hdr >> 8) & 0xFFu;
        uint32_t idx = hdr & 0xFFu;
        uint32_t status = (hdr >> 16) & 0xFFu;
        uint32_t stop_req = (hdr >> 24) & 0xFFu;
        uint32_t cb, w[8], id, i;
        uint32_t newhdr;
        int failed = 0;
        int stop_cmd = 0;

        if (n == 0u) break;
        if (status == 1u) break;                 /* STATUS_STOPPED */
        if (stop_req != 0u) {                    /* should_stop */
            hdr = (hdr & 0xFF00FFFFu) | (1u << 16);
            gsp_wr32(c, base, hdr);
            break;
        }

        cb = base + 0x20u + idx * 0x20u;
        if (cb + 0x20u > c->mem_size) break;
        for (i = 0; i < 8u; i++) w[i] = gsp_rd32(c, cb + i * 4u);

        newhdr = (((idx + 1u) % 0xFu) & 0xFFu) |
                 (((n - 1u) & 0xFFu) << 8) |
                 (status << 16) | (stop_req << 24);
        gsp_wr32(c, base, newhdr);

        id = w[0] & 0xFFu;
        stop_cmd = ((w[0] >> 16) & 0xFFu) != 0u;
        switch (id) {
            case 0x00: /* RequestDma */
            case 0x01: /* SubmitCmdList */
            case 0x02: /* MemoryFill */
            case 0x03: /* DisplayTransfer */
            case 0x04: /* TextureCopy */
                gx_run_inline(c, w);
                qops++;
                break;
            case 0x05: /* FlushCacheRegions: no CPU cache in the port */
                if (g_log) printf("[gspq] FlushCacheRegions %08X/%X %08X/%X %08X/%X\n",
                       w[1], w[2], w[3], w[4], w[5], w[6]);
                break;
            default:
                printf("[gspq] GX command 0x%02X unknown\n", id);
                failed = 1;
                break;
        }

        /* Azahar GSP_GPU::TriggerCmdReqQueue: a failed command
         * stores its result code in unk[0] (header+4) and sets
         * STATUS_CMD_FAILED (0x80); the command's stop bit sets
         * STATUS_STOPPED (0x1) and takes precedence afterwards. */
        if (failed) {
            gsp_wr32(c, base + 4u, 0xE0C02BF4u);   /* ResultUnknownGxCommand */
            hdr = gsp_rd32(c, base) & 0xFF00FFFFu;
            gsp_wr32(c, base, hdr | (0x80u << 16));
        }
        if (stop_cmd) {
            hdr = gsp_rd32(c, base) & 0xFF00FFFFu;
            gsp_wr32(c, base, hdr | (1u << 16));
        }
    }
    return qops;
}

/* Request StaticBuffer from the translate part: descriptor
 * (0x2 | id<<10 | size<<14, guest address). Azahar gsp_gpu.cpp reads the
 * buffer via rp.PopStaticBuffer(); the size comes from the descriptor
 * (the commands' size parameter is ignored by real hardware). */
static uint32_t gsp_req_buf_flags(const Ipc *r, const uint32_t *p, int id) {
    int off = r->normal + id * 2;
    if (r->translate < id * 2 + 2) return 0u;
    return p[off];
}

static uint32_t gsp_req_buf_addr(const Ipc *r, const uint32_t *p, int id) {
    int off = r->normal + id * 2;
    if (r->translate < id * 2 + 2) return 0u;
    return p[off + 1];
}

static void gsp_command(Ipc *r, uint32_t *p) {
    /* Command numbers as on real hardware / in Azahar (gsp_gpu.cpp),
     * NOT the old Citra numbering. */
    switch (r->cmd) {
        case 0x0001: case 0x0002: case 0x0003: { /* WriteHWRegs* */
            /* Azahar GSP::WriteHWRegs/WriteHWRegsWithMask/WriteHWRegRepeat:
               reg_addr = p[0], size = p[1] (ignored by hardware; the
               StaticBuffer size applies), data as the first translate buffer,
               mask as the second. Writes go through the GPU register field
               (runtime/gpu/gpu.c); trigger bits start the operation. */
            uint32_t addr = (r->normal >= 1) ? p[0] : 0u;
            uint32_t size = gsp_req_buf_flags(r, p, 0) >> 14;
            uint32_t src = gsp_req_buf_addr(r, p, 0);
            uint32_t result = 0;
            uint32_t i;

            if (g_gsp_right_thread < 0) {
                result = 0xD8202A06u;               /* NoGpuRight */
            } else if ((addr & 3u) != 0u || addr >= 0x420000u) {
                result = 0xE0E02A01u;               /* OutOfRangeOrMisaligned */
            } else if (size > 0x80u) {
                result = 0xE0E02BECu;               /* InvalidSize */
            } else if ((size & 3u) != 0u) {
                result = 0xE0E02BF2u;               /* MisalignedSize */
            } else if (size != 0u &&
                       (src == 0u || g_cpu == NULL ||
                        (uint64_t)(src & 0x1FFFFFFFu) + size > g_cpu->mem_size)) {
                result = 0xE0E02BF5u;               /* InvalidBuffer */
            }

            if (g_log) {
                uint32_t v0 = 0u, m0 = 0xFFFFFFFFu;
                if (result == 0u && size >= 4u) {
                    memcpy(&v0, g_cpu->mem + ((src + 0u) & 0x1FFFFFFFu), 4);
                    if (r->cmd == 0x0002) {
                        uint32_t ma = gsp_req_buf_addr(r, p, 1);
                        uint32_t ms = gsp_req_buf_flags(r, p, 1) >> 14;
                        if (ma != 0u && ms >= 4u)
                            memcpy(&m0, g_cpu->mem + ((ma + 0u) & 0x1FFFFFFFu), 4);
                    }
                }
                printf("[gsp] WriteHWRegs cmd=0x%04X addr=0x%X size=%u value=0x%08X mask=0x%08X res=0x%08X\n",
                       r->cmd, addr, size, v0, m0, result);
            }

            if (result == 0u && g_cpu != NULL) {
                gx_drain();
                gpu_cs_enter();
                for (i = 0u; i + 4u <= size; i += 4u) {
                    uint32_t val = 0u;
                    memcpy(&val, g_cpu->mem + ((src + i) & 0x1FFFFFFFu), 4);
                    if (r->cmd == 0x0003) {
                        /* WriteHWRegRepeat (Azahar): every value goes to
                         * the same register address. */
                        gpu_gsp_write_reg(g_cpu, 0x1EB00000u + addr, val);
                    } else {
                        uint32_t mask = 0xFFFFFFFFu;
                        if (r->cmd == 0x0002) {
                            uint32_t ma = gsp_req_buf_addr(r, p, 1);
                            uint32_t ms = gsp_req_buf_flags(r, p, 1) >> 14;
                            mask = 0u;
                            if (ma != 0u && ms >= i + 4u)
                                memcpy(&mask, g_cpu->mem + ((ma + i) & 0x1FFFFFFFu), 4);
                        }
                        gpu_gsp_write_reg_masked(g_cpu, 0x1EB00000u + addr + i,
                                                 val, mask);
                    }
                }
                gpu_cs_leave();
            }
            ipc_begin(r, r->cmd, 1, 0);
            ipc_put(r, result);
            break;
        }
        case 0x0004: { /* ReadHWRegs: Result + StaticBuffer */
            /* Azahar (gsp_gpu.cpp): MakeBuilder(1,2), Push(result),
               PushStaticBuffer(buffer, 0). The target address is the static buffer
               area of the command buffer (kernel translation). */
            uint32_t addr = (r->normal >= 1) ? p[0] : 0u;
            uint32_t in_size = (r->normal >= 2) ? p[1] : 0u;
            uint32_t size = in_size > 0x80u ? 0x80u : in_size;
            uint32_t dsc_addr = ipc_resp_static_buffer_addr(r->buf, 0);
            uint32_t dsc_flags;
            uint32_t result = 0;
            uint32_t i;

            if (dsc_addr == 0u && r->translate >= 2 &&
                p[r->normal + 1] != 0u) {
                dsc_addr = p[r->normal + 1];
            }
            dsc_flags = 0x2u | ((size & 0x3FFFFu) << 14);
            if (g_gsp_right_thread < 0) {
                result = 0xD8202A06u;
            } else if ((addr & 3u) != 0u || addr >= 0x420000u) {
                result = 0xE0E02A01u;
            } else if ((size & 3u) != 0u) {
                result = 0xE0E02BF2u;
            }
            if (result == 0u && dsc_addr >= 0x08000000u && g_cpu != NULL &&
                (uint64_t)(dsc_addr & 0x1FFFFFFFu) + size <= g_cpu->mem_size) {
                for (i = 0u; i < size; i += 4u) {
                    uint32_t v;
                    gx_drain();       /* all issued GX commands first */
                    gpu_cs_enter();
                    v = gpu_gsp_read_reg(g_cpu, 0x1EB00000u + addr + i);
                    gpu_cs_leave();
                    memcpy(g_cpu->mem + ((dsc_addr + i) & 0x1FFFFFFFu), &v, 4);
                }
            }
            ipc_begin(r, 0x0004, 1, 2);
            ipc_put(r, result);
            ipc_put(r, dsc_flags);
            ipc_put(r, dsc_addr);
            break;
        }
        case 0x0005: { /* SetBufferSwap(screen_id, FrameBufferInfo) */
            /* Azahar (gsp_gpu.cpp SetBufferSwap -> GPU::SetBufferSwap):
               FrameBufferInfo = {active_fb, address_left, address_right,
               stride, format, shown_fb, unknown}. The registers are set
               immediately; the buffer becomes visible (active_fb from shown_fb) only
               at the next VBlank (gsp_fb_latch_locked). For screen_id >= 2
               a result is returned anyway (real hardware ignores it). */
            uint32_t screen = p[0];
            uint32_t active = (r->normal >= 2) ? p[1] : 0u;
            uint32_t left = (r->normal >= 3) ? p[2] : 0u;
            uint32_t right = (r->normal >= 4) ? p[3] : 0u;
            uint32_t st = (r->normal >= 5) ? p[4] : 0u;
            uint32_t fmt = (r->normal >= 6) ? p[5] : 0u;
            uint32_t shown = (r->normal >= 7) ? p[6] : 0u;
            if (screen < 2u) {
                gsp_fb_init();
                if (left != 0u) {
                    AcquireSRWLockExclusive(&g_gsp_fb_srw);
                    gsp_fb_regs_apply(&g_gsp_fb_regs[screen], (int)screen, active,
                                      left, right, st, fmt, shown);
                    ReleaseSRWLockExclusive(&g_gsp_fb_srw);
                    gpu_cs_enter();
                    gpu_set_fb_size(gsp_fb_regs_visible_left(&g_gsp_fb_regs[screen]),
                                    (screen == 1u) ? 320 : 400, 240);
                    gpu_cs_leave();
                }
                if (g_log) printf("[gsp] SetBufferSwap screen=%u fb=0x%08X stride=0x%X fmt=%X active=%u shown=%u\n",
                                  screen, left, st, fmt, active, shown);
            } else if (g_log) {
                printf("[gsp] SetBufferSwap screen=%u invalid (ignored)\n", screen);
            }
            ipc_begin(r, 0x0005, 1, 0);
            put_result(r);
            break;
        }
        case 0x0006: { /* SetCommandList: in this firmware, result only */
            g_cmdlist_addr = p[0];
            g_cmdlist_size = p[1];
            if (g_log) printf("[gsp] SetCommandList addr=0x%08X size=0x%X lr=%08X\n",
                              g_cmdlist_addr, g_cmdlist_size,
                              g_cpu ? g_cpu->r[14] : 0);
            ipc_begin(r, 0x0006, 1, 0);
            put_result(r);
            break;
        }
        case 0x0007: { /* RequestDma(src, dst, size, flags): Result */
            uint32_t s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
            if (g_log) printf("[gsp] RequestDma p0=%08X p1=%08X p2=%08X p3=%08X\n",
                              s0, s1, s2, s3);
            /* Actually perform the DMA if the parameters are plausible. */
            if (g_cpu != NULL && s2 != 0u && s2 <= 0x00100000u &&
                s0 + s2 <= g_cpu->mem_size && s1 + s2 <= g_cpu->mem_size) {
                memmove(g_cpu->mem + s1, g_cpu->mem + s0, s2);
                if (g_log) printf("[gsp] DMA copy %08X -> %08X (%u)\n", s0, s1, s2);
            }
            ipc_begin(r, 0x0007, 1, 0);
            put_result(r);
            break;
        }
        case 0x0008: case 0x0009: case 0x000A: { /* Cache / Events */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x000B: { /* SetLcdForceBlack -> Azahar GPU::SetColorFill */
            uint32_t enable = (r->normal >= 1) ? p[0] : 0u;
            gpu_gsp_set_lcd_color_fill(g_cpu, enable != 0u);
            ipc_begin(r, 0x000B, 1, 0);
            put_result(r);
            break;
        }
        case 0x000C: { /* TriggerCmdReqQueue -> shared-memory command buffer */
            /* Azahar (gsp_gpu.cpp): base = shmem + 0x800 + thread_id*0x200,
               Header {index:8, number_commands:8, status:8, should_stop:8},
               Command[15] from +0x20 (0x20 B each). id 0x01 = SubmitCmdList
               (address +0x04, length +0x08). */
            /* SetCommandList is a stub in Azahar; the list set last
               is not played back again here. */
            (void)gsp_process_cmdqueue(g_cpu);
            ipc_begin(r, 0x000C, 1, 0);
            put_result(r);
            break;
        }
        case 0x000D: case 0x000E: case 0x000F: case 0x0010:
        case 0x0011:
        case 0x0019: case 0x001A: case 0x001B: case 0x001C:
        case 0x001D: case 0x001E: case 0x001F: { /* Transfer / Vram / Cache */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0014: { /* UnregisterInterruptRelayQueue */
            g_gsp_registered = 0;
            ipc_begin(r, 0x0014, 1, 0);
            put_result(r);
            break;
        }
        case 0x0015: { /* TryAcquireRight: grant the right if free */
            if (g_gsp_right_thread < 0) g_gsp_right_thread = g_gsp_thread_id;
            ipc_begin(r, 0x0015, 1, 0);
            put_result(r);
            break;
        }
        case 0x0016: { /* AcquireRight */
            g_gsp_right_thread = g_gsp_thread_id;
            ipc_begin(r, 0x0016, 1, 0);
            put_result(r);
            break;
        }
        case 0x0017: { /* ReleaseRight */
            g_gsp_right_thread = -1;
            ipc_begin(r, 0x0017, 1, 0);
            put_result(r);
            break;
        }
        case 0x0012: { /* GetPerfLog: Result + 14 words */
            ipc_begin(r, 0x0012, 15, 0);
            put_result(r);
            for (int i = 0; i < 14; i++) ipc_put(r, 0);
            break;
        }
        case 0x0013: { /* RegisterInterruptRelayQueue: Result, ThreadID, CopyHandle(ShMem) */
            static int gsp_relay_first = 1;
            /* The client passes its interrupt event as a CopyHandle in the
               translate area; this handle is signaled on interrupts. */
            uint32_t ev = (r->translate >= 2) ? p[r->normal + 1] : 0u;
            uint32_t relay_off;
            if (get_handle(ev) == NULL) {
                ev = new_event_handle("gsp-ev", 0);
            }
            g_gsp_irq_handle = ev;
            g_gsp_thread_id = 0;
            /* Azahar resets the thread's RelayQueue. */
            relay_off = (GSP_SHMEM_BASE + (uint32_t)g_gsp_thread_id * 0x40u) & 0x1FFFFFFFu;
            if (g_cpu != NULL && relay_off + 0x40u <= g_cpu->mem_size)
                memset(g_cpu->mem + relay_off, 0, 0x40);
            g_gsp_registered = 1;

            uint32_t shm = (uint32_t)alloc_handle(SVC_OTHER, "gsp-shmem");
            /* Azahar: MakeBuilder(2,2); Push(FirstInitialization/ResultSuccess),
               Push(thread_id), PushCopyObjects(shared_memory).
               ResultFirstInitialization = GX module(10), Desc 519 -> 0x00002A07. */
            ipc_begin(r, 0x0013, 2, 2);
            ipc_put(r, gsp_relay_first ? 0x00002A07u : 0u);
            gsp_relay_first = 0;
            ipc_put(r, (uint32_t)g_gsp_thread_id);   /* thread index in shmem */
            ipc_put_handle_copy(r, shm);
            if (g_log) printf("[gsp] RegisterInterruptRelayQueue -> ev=%u shm=%u tid=%d\n",
                                    ev, shm, g_gsp_thread_id);
            break;
        }
        case 0x0018: { /* ImportDisplayCaptureInfo: Result + 2 x 4 words */
            /* Azahar: MakeBuilder(9,0), PushRaw(top_entry), PushRaw(bottom_entry). */
            ipc_begin(r, 0x0018, 9, 0);
            put_result(r);
            ipc_put(r, gsp_fb_regs_visible_left(&g_gsp_fb_regs[0]));
            ipc_put(r, 0); ipc_put(r, 0); ipc_put(r, 0);
            ipc_put(r, gsp_fb_regs_visible_left(&g_gsp_fb_regs[1]));
            ipc_put(r, 0); ipc_put(r, 0); ipc_put(r, 0);
            break;
        }
        default:
            generic_command(r, SVC_GSP_GPU);
            break;
    }
}

/* Y2R: full configuration as in Azahar src/core/hle/service/cam/y2r_u.*,
 * conversion in runtime/platform/y2r.h (Azahar core/hw/y2r.cpp).
 *  - DriverInitialize sets the Azahar start values (YUV422_Indiv8, RGBA8,
 *    no rotation, Linear, coefficients 0, 1024 rows/columns, alpha 0)
 *    and clears the completion_event (OneShot).
 *  - StartConversion computes synchronously into the guest buffers set via SetSendingY/U/V/YUYV and
 *    SetReceiving, then schedules the completion message
 *    (Azahar MinY2RDelay = 50000 cycles ≈ 186 us at 268 MHz).
 *  - IsFinished* are set to 1 as in Azahar (stub).
 *  - GetPackageParameter returns the 12-byte ConversionParameters
 *    (MakeBuilder(4,0)); Azahar itself mistakenly pushes the whole
 *    structure into the command buffer. */
static Y2rConversion g_y2r;
static uint32_t g_y2r_event = 0;
static int g_y2r_interrupt_enabled = 0;
static int g_y2r_spacial_dithering = 0;
static int g_y2r_temporal_dithering = 0;
static uint16_t g_y2r_dither[16];
static uint8_t g_y2r_std_coefficient = 0;
static int g_y2r_busy = 0;
static uint64_t g_y2r_due_us = 0;
/* Pure diagnostics (HLE_Y2R_DUMP=<dir>): on each StartConversion, writes the
 * complete Y/U/V input planes as the CDMA input reads them
 * (transfer_unit/gap respected) and the configuration. Reads only. */
static char g_y2r_dump_dir[240];
static int g_y2r_dump_count = 0;

static void y2r_poll(void) {
    if (g_y2r_busy && guest_ns() / 1000ull >= g_y2r_due_us) {
        g_y2r_busy = 0;
        {
            Handle *hh = get_handle(g_y2r_event);
            if (hh != NULL) hh->signaled = 1;
        }
    }
}

static void y2r_put_coefficients(Ipc *r) {
    int i;
    for (i = 0; i < 8; i += 2)
        ipc_put(r, (uint32_t)(uint16_t)g_y2r.coefficients[i] |
                    ((uint32_t)(uint16_t)g_y2r.coefficients[i + 1] << 16));
}

static void y2r_set_sending(Y2rBuffer *buf, const uint32_t *p) {
    buf->address = p[0];
    buf->image_size = p[1];
    buf->transfer_unit = (uint16_t)p[2];
    buf->gap = (uint16_t)p[3];
}

static void y2r_dump_plane(const char *dir, int index, const char *name,
                           const uint8_t *data, uint32_t size) {
    char path[320];
    FILE *f;
    snprintf(path, sizeof(path), "%s/y2r_%04d_%s.bin", dir, index, name);
    f = fopen(path, "wb");
    if (f == NULL) return;
    if (size != 0) fwrite(data, 1, size, f);
    fclose(f);
}

/* Reads the currently configured Y/U/V input planes with exactly the
 * CDMA units of the conversion (transfer_unit/gap) into linear buffers and
 * writes them as raw files. It does not trigger any state change:
 * ReceiveData works on copies of the buffers. */
static void y2r_dump_inputs(const Y2rMemory *mem, const Y2rConversion *cvt) {
    unsigned width = cvt->input_line_width;
    unsigned lines = cvt->input_lines;
    unsigned y;
    uint8_t *y_plane, *u_plane, *v_plane;
    uint32_t y_size, c_size;
    int format = cvt->input_format;
    int is420 = (format == Y2R_IN_YUV420_INDIV8 || format == Y2R_IN_YUV420_INDIV16);
    int count = g_y2r_dump_count;

    if (width == 0 || lines == 0) return;

    if (format == Y2R_IN_YUYV422_INTERLEAVED) y_size = width * lines * 2u;
    else y_size = width * lines;
    c_size = (width / 2u) * (is420 ? (lines + 1u) / 2u : lines);
    y_plane = (uint8_t *)calloc(y_size ? y_size : 1u, 1);
    u_plane = (uint8_t *)calloc(c_size ? c_size : 1u, 1);
    v_plane = (uint8_t *)calloc(c_size ? c_size : 1u, 1);
    if (y_plane == NULL || u_plane == NULL || v_plane == NULL) {
        free(y_plane); free(u_plane); free(v_plane);
        return;
    }

    {
    Y2rBuffer byuv = cvt->src_yuyv;
    Y2rBuffer by = cvt->src_y, bu = cvt->src_u, bv = cvt->src_v;
    for (y = 0; y < lines; y += 8u) {
        unsigned row_height = lines - y < 8u ? lines - y : 8u;
        uint32_t row_data_size = row_height * width;
        if (format == Y2R_IN_YUYV422_INTERLEAVED) {
            y2r_receive_data(mem, y_plane + y * width * 2u, &byuv,
                             row_data_size * 2u, 1);
        } else if (format == Y2R_IN_YUV420_INDIV8) {
            y2r_receive_data(mem, y_plane + y * width, &by, row_data_size, 1);
            y2r_receive_data(mem, u_plane + (y / 2u) * (width / 2u), &bu,
                             row_data_size / 4u, 1);
            y2r_receive_data(mem, v_plane + (y / 2u) * (width / 2u), &bv,
                             row_data_size / 4u, 1);
        } else if (format == Y2R_IN_YUV422_INDIV8) {
            y2r_receive_data(mem, y_plane + y * width, &by, row_data_size, 1);
            y2r_receive_data(mem, u_plane + y * (width / 2u), &bu,
                             row_data_size / 2u, 1);
            y2r_receive_data(mem, v_plane + y * (width / 2u), &bv,
                             row_data_size / 2u, 1);
        } else if (format == Y2R_IN_YUV420_INDIV16) {
            y2r_receive_data(mem, y_plane + y * width, &by, row_data_size, 2);
            y2r_receive_data(mem, u_plane + (y / 2u) * (width / 2u), &bu,
                             row_data_size / 4u, 2);
            y2r_receive_data(mem, v_plane + (y / 2u) * (width / 2u), &bv,
                             row_data_size / 4u, 2);
        } else if (format == Y2R_IN_YUV422_INDIV16) {
            y2r_receive_data(mem, y_plane + y * width, &by, row_data_size, 2);
            y2r_receive_data(mem, u_plane + y * (width / 2u), &bu,
                             row_data_size / 2u, 2);
            y2r_receive_data(mem, v_plane + y * (width / 2u), &bv,
                             row_data_size / 2u, 2);
        }
    }
    }

    y2r_dump_plane(g_y2r_dump_dir, count, "Y", y_plane, y_size);
    if (format != Y2R_IN_YUYV422_INTERLEAVED) {
        y2r_dump_plane(g_y2r_dump_dir, count, "U", u_plane, c_size);
        y2r_dump_plane(g_y2r_dump_dir, count, "V", v_plane, c_size);
    }
    free(y_plane);
    free(u_plane);
    free(v_plane);

    {
        char path[320];
        FILE *f;
        snprintf(path, sizeof(path), "%s/meta.txt", g_y2r_dump_dir);
        f = fopen(path, "a");
        if (f != NULL) {
            fprintf(f,
                    "%d fmt=%d out=%d rot=%d align=%d %ux%u "
                    "Y=%08X/%u%+u U=%08X/%u%+u V=%08X/%u%+u YUYV=%08X/%u%+u "
                    "dst=%08X/%u%+u alpha=%u c=%d,%d,%d,%d,%d,%d,%d,%d\n",
                    count, cvt->input_format, cvt->output_format, cvt->rotation,
                    cvt->block_alignment, width, lines,
                    cvt->src_y.address, (unsigned)cvt->src_y.transfer_unit,
                    (unsigned)cvt->src_y.gap,
                    cvt->src_u.address, (unsigned)cvt->src_u.transfer_unit,
                    (unsigned)cvt->src_u.gap,
                    cvt->src_v.address, (unsigned)cvt->src_v.transfer_unit,
                    (unsigned)cvt->src_v.gap,
                    cvt->src_yuyv.address, (unsigned)cvt->src_yuyv.transfer_unit,
                    (unsigned)cvt->src_yuyv.gap,
                    cvt->dst.address, (unsigned)cvt->dst.transfer_unit,
                    (unsigned)cvt->dst.gap, (unsigned)cvt->alpha,
                    cvt->coefficients[0], cvt->coefficients[1],
                    cvt->coefficients[2], cvt->coefficients[3],
                    cvt->coefficients[4], cvt->coefficients[5],
                    cvt->coefficients[6], cvt->coefficients[7]);
            fclose(f);
        }
    }
    g_y2r_dump_count++;
}

static uint32_t y2r_set_line_width(uint32_t width) {
    if (width == 0 || width > 1024u || (width % 8u) != 0)
        return 0xE0E053FD;      /* OutOfRange/CAM/InvalidArgument/Usage */
    g_y2r.input_line_width = (uint16_t)width;
    return 0;
}

static uint32_t y2r_set_lines(uint32_t lines) {
    if (lines == 0 || lines > 1024u)
        return 0xE0E053FD;
    /* Azahar bug in the camera module: 1024 does not set the register. */
    if (lines != 1024u) g_y2r.input_lines = (uint16_t)lines;
    return 0;
}

static uint32_t y2r_set_standard_coefficient(uint32_t index) {
    if (index >= (uint32_t)Y2R_STD_COUNT)
        return 0xE0E053ED;      /* InvalidEnumValue/CAM/InvalidArgument/Usage */
    memcpy(g_y2r.coefficients, y2r_standard_coefficients[index],
           sizeof(g_y2r.coefficients));
    g_y2r_std_coefficient = (uint8_t)index;
    return 0;
}

static void y2r_command(Ipc *r, uint32_t *p) {
    y2r_poll();
    switch (r->cmd) {
        case 0x0001: g_y2r.input_format = (int)(p[0] & 0xFFu); goto result1;
        case 0x0003: g_y2r.output_format = (int)(p[0] & 0xFFu); goto result1;
        case 0x0005: g_y2r.rotation = (int)(p[0] & 0xFFu); goto result1;
        case 0x0007: g_y2r.block_alignment = (int)(p[0] & 0xFFu); goto result1;
        case 0x0009: g_y2r_spacial_dithering = (r->normal >= 1 && p[0] != 0); goto result1;
        case 0x000B: g_y2r_temporal_dithering = (r->normal >= 1 && p[0] != 0); goto result1;
        case 0x000D:
            g_y2r_interrupt_enabled = (r->normal >= 1 && p[0] != 0);
            goto result1;
        case 0x0010: case 0x0011: case 0x0012: case 0x0013: case 0x0018: {
            Y2rBuffer *b = r->cmd == 0x0010 ? &g_y2r.src_y
                         : r->cmd == 0x0011 ? &g_y2r.src_u
                         : r->cmd == 0x0012 ? &g_y2r.src_v
                         : r->cmd == 0x0013 ? &g_y2r.src_yuyv : &g_y2r.dst;
            y2r_set_sending(b, p);
            if (g_log) {
                printf("[y2r] cmd 0x%04X addr=%08X size=%08X unit=%u gap=%u\n",
                       r->cmd, b->address, b->image_size,
                       (unsigned)b->transfer_unit, (unsigned)b->gap);
                fflush(stdout);
            }
            goto result1;
        }
        case 0x001E: { /* SetCoefficient: 8 x s16 in 4 words */
            int i;
            for (i = 0; i < 8; i += 2) {
                g_y2r.coefficients[i] = (int16_t)(p[i / 2] & 0xFFFFu);
                g_y2r.coefficients[i + 1] = (int16_t)(p[i / 2] >> 16);
            }
            goto result1;
        }
        case 0x0020: {
            uint32_t res = y2r_set_standard_coefficient(p[0]);
            ipc_begin(r, r->cmd, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x0021: { /* GetStandardCoefficient: valid index -> 4 words */
            uint32_t index = p[0];
            if (index >= (uint32_t)Y2R_STD_COUNT) {
                ipc_begin(r, r->cmd, 1, 0);
                ipc_put(r, 0xE0E053ED);
            } else {
                ipc_begin(r, r->cmd, 5, 0);
                put_result(r);
                ipc_put(r, (uint32_t)(uint16_t)y2r_standard_coefficients[index][0] |
                            ((uint32_t)(uint16_t)y2r_standard_coefficients[index][1] << 16));
                ipc_put(r, (uint32_t)(uint16_t)y2r_standard_coefficients[index][2] |
                            ((uint32_t)(uint16_t)y2r_standard_coefficients[index][3] << 16));
                ipc_put(r, (uint32_t)(uint16_t)y2r_standard_coefficients[index][4] |
                            ((uint32_t)(uint16_t)y2r_standard_coefficients[index][5] << 16));
                ipc_put(r, (uint32_t)(uint16_t)y2r_standard_coefficients[index][6] |
                            ((uint32_t)(uint16_t)y2r_standard_coefficients[index][7] << 16));
            }
            break;
        }
        case 0x0022: g_y2r.alpha = (uint16_t)p[0]; goto result1;
        case 0x0024: { /* SetDitheringWeightParams: 16 x u16 */
            int i;
            for (i = 0; i < 16; ++i)
                g_y2r_dither[i] = (uint16_t)(i & 1 ? (p[i / 2] >> 16) : (p[i / 2] & 0xFFFFu));
            goto result1;
        }
        case 0x001A: { /* SetInputLineWidth */
            uint32_t res = y2r_set_line_width(p[0]);
            ipc_begin(r, r->cmd, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x001C: { /* SetInputLines */
            uint32_t res = y2r_set_lines(p[0]);
            ipc_begin(r, r->cmd, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x0029: { /* SetPackageParameter: 12 bytes = 3 words */
            uint32_t res;
            g_y2r.input_format = (int)(p[0] & 0xFFu);
            g_y2r.output_format = (int)((p[0] >> 8) & 0xFFu);
            g_y2r.rotation = (int)((p[0] >> 16) & 0xFFu);
            g_y2r.block_alignment = (int)((p[0] >> 24) & 0xFFu);
            res = y2r_set_line_width(p[1] & 0xFFFFu);
            if (res == 0) res = y2r_set_lines(p[1] >> 16);
            if (res == 0) res = y2r_set_standard_coefficient(p[2] & 0xFFu);
            if (res == 0) {
                g_y2r.padding = (uint8_t)((p[2] >> 8) & 0xFFu);
                g_y2r.alpha = (uint16_t)(p[2] >> 16);
            }
            ipc_begin(r, r->cmd, 1, 0);
            ipc_put(r, res);
            break;
        }
        case 0x0026: { /* StartConversion */
            Y2rMemory mem;
            mem.mem = g_cpu != NULL ? g_cpu->mem : NULL;
            mem.size = g_cpu != NULL ? g_cpu->mem_size : 0;
            if (mem.mem == NULL) {
                ipc_begin(r, r->cmd, 1, 0);
                put_result(r);
                break;
            }
            {
                int conv;
                /* Remember the start addresses before the conversion: PerformConversion
                 * advances the buffer states (Azahar behavior). */
                uint32_t a_y = g_y2r.src_y.address;
                uint32_t a_u = g_y2r.src_u.address;
                uint32_t a_v = g_y2r.src_v.address;
                uint32_t a_dst = g_y2r.dst.address;
                if (g_y2r_dump_dir[0] != '\0') y2r_dump_inputs(&mem, &g_y2r);
                /* Work package 10: report the output range before writing
                   (pending GPU results there go to the guest first). */
                gpu_pica_guest_access(g_cur_mem + (a_dst & 0x1FFFFFFFu),
                                      g_y2r.dst.image_size, 2, "y2r_dest");
                conv = y2r_perform_conversion(&mem, &g_y2r);
                if (getenv("HLE_Y2R_LOG")) {
                    /* Read-only: averages of the first 4096 Y bytes, the
                     * corresponding U/V bytes and the output (color diagnostics). */
                    double my = 0, mu = 0, mv = 0, mo = 0;
                    uint32_t k, n = 4096u;
                    for (k = 0; k < n; k++) {
                        uint32_t ay = (a_y & 0x1FFFFFFFu) + k;
                        uint32_t au = (a_u & 0x1FFFFFFFu) + k / 4u;
                        uint32_t av = (a_v & 0x1FFFFFFFu) + k / 4u;
                        uint32_t ao = (a_dst & 0x1FFFFFFFu) + k;
                        if (ay < mem.size) my += mem.mem[ay];
                        if (au < mem.size) mu += mem.mem[au];
                        if (av < mem.size) mv += mem.mem[av];
                        if (ao < mem.size) mo += mem.mem[ao];
                    }
                    fprintf(stderr, "[y2rsc] t=%llu conv=%d fmt=%d/%d %ux%u Y=%.0f U=%.0f V=%.0f "
                            "out=%.0f c=%d,%d,%d,%d,%d,%d,%d,%d alpha=%u\n",
                            (unsigned long long)((host_ns() - g_boot_ns) / 1000000ull),
                            conv, g_y2r.input_format, g_y2r.output_format,
                            (unsigned)g_y2r.input_line_width,
                            (unsigned)g_y2r.input_lines, my / n, mu / n, mv / n, mo / n,
                            g_y2r.coefficients[0], g_y2r.coefficients[1],
                            g_y2r.coefficients[2], g_y2r.coefficients[3],
                            g_y2r.coefficients[4], g_y2r.coefficients[5],
                            g_y2r.coefficients[6], g_y2r.coefficients[7],
                            (unsigned)g_y2r.alpha);
                }
                if (conv != 0) {
                    /* Azahar ASSERT cases; the hardware reports no
                     * completion interrupt there. */
                    printf("[y2r] invalid configuration (%d): fmt=%d/%d rot=%d "
                           "align=%d %ux%u\n", conv, g_y2r.input_format,
                           g_y2r.output_format, g_y2r.rotation, g_y2r.block_alignment,
                           (unsigned)g_y2r.input_line_width, (unsigned)g_y2r.input_lines);
                    fflush(stdout);
                    g_y2r_busy = 0;
                } else {
                    g_y2r_busy = 1;
                    g_y2r_due_us = guest_ns() / 1000ull + 186;
                    /* Y2R writes directly into the guest buffer: the hardware
                       renderer must reload its target/textures from the guest
                       (otherwise a buffer written by Y2R stays
                       at the old D3D state). */
                    gpu_cs_enter();   /* not in parallel with a running list */
                    gpu_pica_invalidate_guest();
                    gpu_pica_invalidate_tex_range(a_dst & 0x1FFFFFFFu,
                                                  g_y2r.dst.image_size);
                    gpu_cs_leave();
                }
            }
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x0027: { /* StopConversion */
            if (g_y2r_busy) g_y2r_busy = 0;
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x002A: { /* PingProcess: Result + u8 0 */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, 0);
            break;
        }
        case 0x002B: { /* DriverInitialize: Azahar MakeBuilder(1,0) + Result */
            Handle *hh = get_handle(g_y2r_event);
            g_y2r.input_format = Y2R_IN_YUV422_INDIV8;
            g_y2r.output_format = Y2R_OUT_RGBA8;
            g_y2r.rotation = Y2R_ROT_NONE;
            g_y2r.block_alignment = Y2R_ALIGN_LINEAR;
            memset(g_y2r.coefficients, 0, sizeof(g_y2r.coefficients));
            y2r_set_line_width(1024);
            y2r_set_lines(1024);
            g_y2r.alpha = 0;
            memset(&g_y2r.src_y, 0, sizeof(g_y2r.src_y));
            memset(&g_y2r.src_u, 0, sizeof(g_y2r.src_u));
            memset(&g_y2r.src_v, 0, sizeof(g_y2r.src_v));
            memset(&g_y2r.dst, 0, sizeof(g_y2r.dst));
            if (hh != NULL) hh->signaled = 0;
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x002C: { /* DriverFinalize */
            g_y2r_busy = 0;
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            break;
        }
        case 0x002D: { /* GetPackageParameter: Result + 12 bytes */
            ipc_begin(r, r->cmd, 4, 0);
            put_result(r);
            ipc_put(r, (uint32_t)g_y2r.input_format |
                        ((uint32_t)g_y2r.output_format << 8) |
                        ((uint32_t)g_y2r.rotation << 16) |
                        ((uint32_t)g_y2r.block_alignment << 24));
            ipc_put(r, (uint32_t)g_y2r.input_line_width |
                        ((uint32_t)g_y2r.input_lines << 16));
            ipc_put(r, (uint32_t)g_y2r_std_coefficient |
                        ((uint32_t)g_y2r.padding << 8) |
                        ((uint32_t)g_y2r.alpha << 16));
            break;
        }
        case 0x0002: case 0x0004: case 0x0006: case 0x0008:
        case 0x000A: case 0x000C: case 0x000E: case 0x001B: case 0x001D:
        case 0x0023: { /* Get*: Result + value */
            uint32_t v = 0;
            switch (r->cmd) {
                case 0x0002: v = (uint32_t)g_y2r.input_format; break;
                case 0x0004: v = (uint32_t)g_y2r.output_format; break;
                case 0x0006: v = (uint32_t)g_y2r.rotation; break;
                case 0x0008: v = (uint32_t)g_y2r.block_alignment; break;
                case 0x000A: v = (uint32_t)g_y2r_spacial_dithering; break;
                case 0x000C: v = (uint32_t)g_y2r_temporal_dithering; break;
                case 0x000E: v = (uint32_t)g_y2r_interrupt_enabled; break;
                case 0x001B: v = (uint32_t)g_y2r.input_line_width; break;
                case 0x001D: v = (uint32_t)g_y2r.input_lines; break;
                default: v = (uint32_t)g_y2r.alpha; break;
            }
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, v);
            break;
        }
        case 0x001F: { /* GetCoefficient */
            ipc_begin(r, r->cmd, 5, 0);
            put_result(r);
            y2r_put_coefficients(r);
            break;
        }
        case 0x0025: { /* GetDitheringWeightParams */
            int i;
            ipc_begin(r, r->cmd, 9, 0);
            put_result(r);
            for (i = 0; i < 16; i += 2)
                ipc_put(r, (uint32_t)g_y2r_dither[i] |
                            ((uint32_t)g_y2r_dither[i + 1] << 16));
            break;
        }
        case 0x000F: { /* GetTransferEndEvent: Result + CopyHandle(Event) */
            if (g_y2r_event == 0)
                g_y2r_event = new_event_handle("y2r-ev", 0);
            ipc_begin(r, 0x000F, 1, 2);
            put_result(r);
            ipc_put_handle_copy(r, g_y2r_event);
            if (g_log) printf("[y2r] GetTransferEndEvent -> %u\n", g_y2r_event);
            break;
        }
        case 0x0014: case 0x0015: case 0x0016: case 0x0017:
        case 0x0019: { /* IsFinished*: Azahar stub always returns 1 */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, 1);
            break;
        }
        case 0x0028: { /* IsBusyConversion */
            ipc_begin(r, r->cmd, 2, 0);
            put_result(r);
            ipc_put(r, (uint32_t)g_y2r_busy);
            break;
        }
        default: {
            /* Report unknown command loudly (Azahar
             * ReportUnimplementedFunction); the reply stays Result 0. */
            ipc_begin(r, r->cmd, 1, 0);
            put_result(r);
            if (g_log) printf("[y2r] UNIMPLEMENTED cmd 0x%04X\n", r->cmd);
            break;
        }
    }
    return;
result1:
    ipc_begin(r, r->cmd, 1, 0);
    put_result(r);
}

static void generic_command(Ipc *r, int service) {
    /* Azahar ServiceFrameworkBase::ReportUnimplementedFunction reports the
       command loudly and returns a header (normal=1, translate=0) with Result 0. */
    static int logged = 0;
    if (logged < 200) {
        logged++;
        printf("[ipc] UNIMPLEMENTED %s cmd=0x%04X n=%d t=%d",
               SERVICE_NAMES[service], r->cmd, r->normal, r->translate);
        for (int i = 0; i < r->normal && i < 12; i++)
            printf(" p%d=%08X", i, r->buf[1 + i]);
        printf("\n");
        fflush(stdout);
    }
    ipc_begin(r, r->cmd, 1, 0);
    put_result(r);
}

static void dispatch_ipc(uint32_t handle) {
    Handle *h = get_handle(handle);
    ArmCpu *c = g_cpu;
    uint32_t *buf = (uint32_t *)(c->mem + c->tpidruro + TLS_CMD_BUF);
    uint32_t header = buf[0];
    Ipc r;
    r.buf = buf;

    uint32_t cmd = (header >> 16) & 0xFFFFu;
    int normal = (int)((header >> 6) & 0x3Fu);
    int translate = (int)(header & 0x3Fu);
    uint32_t *params = buf + 1;

    r.cmd = cmd;
    r.normal = normal;
    r.translate = translate;
    r.written = 0;

    int service = h ? h->service : SVC_OTHER;
    if (service < 0 || service >= SVC_COUNT) service = SVC_OTHER;
    /* Fallback: some SDK wrappers send over the srv session even though the
       command belongs to APT/cfg (observed in the trace). */
    if (service == SVC_SRV) {
        if (cmd == 0x0050 || cmd == 0x004F || cmd == 0x000D || cmd == 0x000E)
            service = SVC_APT_U;
        else if ((cmd == 0x0001 || cmd == 0x0003) && normal == 2)
            service = SVC_CFG_U;
    }
    /* Fallback: also route file/FS commands correctly when the
       handle in the HLE is assigned to a different category (in the trace
       the game sends 0x0802/0x0803/0x0808 on handle 4 = "sync"). */
    /* 0x08xx: with a known file/directory/FS handle, the handle decides
       (Azahar: the service behind the session selects the handler;
       0x080C is OpenLinkFile on a file, OpenArchive on fs:USER).
       only for an unknown handle, route by command form. */
    if ((cmd & 0xFF00u) == 0x0800u) {
        int handle_is_fs = (service == SVC_FS_USER || service == SVC_FS_LDR);
        int handle_is_file = (h != NULL && h->file >= 0);
        int handle_is_dir = (h != NULL && h->dir >= 0);
        if (handle_is_dir || handle_is_file) {
            service = SVC_FILE;
        } else if (handle_is_fs) {
            /* Real fs:USER session: 0x0802/0x0803/0x0808 here are
             * OpenFile/OpenFileDirectly/CreateFile, not file commands. */
        } else if (cmd == 0x080Cu || cmd == 0x080Du || cmd == 0x080Eu || cmd == 0x0812u)
            service = SVC_FS_USER;
        /* 0x0803 is ambiguous: as an fs:USER command it is
           OpenFileDirectly (8 parameters + 2 buffers), as a file
           command GetSize (4 parameters). */
        else if (normal >= 6)
            service = SVC_FS_USER;
        else if (cmd == 0x0801u && normal >= 5)
            service = SVC_FS_USER;
        else
            service = SVC_FILE;
    }
    g_cur_handle = handle;
    g_cur_mem = c->mem;
    ev(2, (uint32_t)service, cmd, normal);
    g_ipc_count++;
    if (cmd == 0x0001 && normal >= 32 && getenv("HLE_ERRCTX")) {
        static int ec = 0;
        if (ec < 10) {
            ec++;
            printf("[errctx] fatal code=%08X site=%08X th=%u blk=%08X lr=%08X\n",
                   params[1], params[2],
                   (uint32_t)((c->tpidruro >> 12) & 0xFu), arm_last_block, c->r[14]);
            arm_trace_thread_dump((int)((c->tpidruro >> 12) & 0xFu), 24);
            /* Previously a dump of a fixed game object followed here; a
               game address does not belong in the generic kernel. */
            fflush(stdout);
        }
    }
    if (cmd < 64 && service >= 0 && service < 64) g_cmd_seen[service][cmd]++;
    if ((h != NULL || g_log) && (g_ipc_count <= g_ipc_log_limit || g_log)) {
        printf("[ipc] th=%03X blk=%08X %-9s cmd=0x%04X n=%d t=%d h=%u%s",
               (uint32_t)((g_cpu ? g_cpu->tpidruro : 0) >> 12) & 0xFFFu, arm_last_block,
               SERVICE_NAMES[service], cmd, normal, translate, handle,
               h ? "" : " (unknown)");
        for (int i = 0; i < normal && i < 8; i++) printf(" p%d=%08X", i, params[i]);
        printf("\n");
    }

    switch (service) {
        case SVC_SRV:
            srv_command(&r, params);
            break;
        case SVC_APT_U:
            apt_command(&r, params);
            break;
        case SVC_HID_USER:
            hid_command(&r, params);
            break;
        case SVC_FS_USER: case SVC_FS_LDR:
            fs_command(&r, params);
            break;
        case SVC_FILE:
            file_command(&r, params);
            break;
        case SVC_CFG_U:
            cfg_command(&r, params);
            break;
        case SVC_DSP:
            dsp_command(&r, params);
            break;
        case SVC_PTM_U:
            ptm_command(&r, params);
            break;
        case SVC_NDM:
            ndm_command(&r, params);
            break;
        case SVC_BOSS:
            boss_command(&r, params);
            break;
        case SVC_CECD:
            cecd_command(&r, params);
            break;
        case SVC_ERRF:
            errf_command(&r, params);
            break;
        case SVC_AC:
            ac_command(&r, params);
            break;
        case SVC_GSP_GPU:
            gsp_command(&r, params);
            break;
        case SVC_Y2R:
            y2r_command(&r, params);
            break;
        default:
            generic_command(&r, service);
            break;
    }
    ipc_finish(&r);
    /* Zero the rest of the buffer */
    for (int i = r.written; i < 0x40; i++) buf[i] = 0;
}

/* ---------- SVC ---------- */

static void write_u32(ArmCpu *c, uint32_t addr, uint32_t value) {
    if ((addr & 0x1FFFFFFFu) + 4 <= c->mem_size) {
        memcpy(c->mem + (addr & 0x1FFFFFFFu), &value, 4);
    }
}

static void write_u64(ArmCpu *c, uint32_t addr, uint64_t value) {
    write_u32(c, addr, (uint32_t)value);
    write_u32(c, addr + 4, (uint32_t)(value >> 32));
}

static void w32(ArmCpu *c, uint32_t addr, uint32_t v) {
    memcpy(c->mem + addr, &v, 4);
}

static void setup_config_mem(ArmCpu *c) {
    uint8_t *p = c->mem + 0x1FF80000u;
    memset(p, 0, 0x1000);
    p[0x01] = 0x3A;                 /* kernel version rev  */
    p[0x02] = 0x02;                 /* kernel version min  */
    p[0x03] = 0x02;                 /* kernel version maj  */
    w32(c, 0x1FF80008u, 0x00008002u);  /* ns_tid low  */
    w32(c, 0x1FF8000Cu, 0x00040130u);  /* ns_tid high */
    w32(c, 0x1FF80010u, 2u);           /* sys_core_ver */
    p[0x14] = 1;                 /* unit_info (retail) */
    p[0x16] = 1;                    /* prev_firm */
    w32(c, 0x1FF80018u, 0x0000F450u);  /* ctr_sdk_ver */
    w32(c, 0x1FF80030u, 0u);           /* app_mem_type */
    w32(c, 0x1FF80040u, 0x08000000u);  /* app_mem_alloc = 128 MiB */
    w32(c, 0x1FF80044u, 0x04000000u);  /* app/sys_mem_alloc: 64 MiB (Port) */
    w32(c, 0x1FF80048u, 0x00800000u);  /* base_mem_alloc */
    p[0x61] = 0x3A;
    p[0x62] = 0x02;
    p[0x63] = 0x02;
    w32(c, 0x1FF80064u, 2u);
    w32(c, 0x1FF80068u, 0x0000F450u);
    printf("[hle] config memory initialized (app_mem_alloc=128MiB)\n");
}

static volatile int g_vblank_run = 0;
/* Queue for svcArbitrateAddress after Azahar
 * AddressArbiter::WaitThread/ResumeAllThreads/ResumeHighestPriorityThread.
 * Signals do NOT accumulate: only threads that are actually waiting get woken. */
#define ARBQ_MAX 64
typedef struct {
    int used;
    uint32_t addr;
    uint32_t tid;
    int prio;            /* guest priority, smaller = higher */
    int woken;
} ArbWaiter;
static ArbWaiter g_arbq[ARBQ_MAX];

/* Signal: value < 0 wakes all, otherwise value threads in priority order
 * (Azahar AddressArbiter::ResumeHighestPriorityThread: smallest
 * priority value first, on a tie the thread registered first). */
static int arb_resume(uint32_t addr, int32_t value) {
    int woken = 0;
    int32_t remaining = (value < 0) ? 0x7FFFFFFF : value;
    while (remaining > 0) {
        int best = -1;
        for (int i = 0; i < ARBQ_MAX; i++) {
            if (!g_arbq[i].used || g_arbq[i].addr != addr) continue;
            if (g_arbq[i].woken) continue;
            if (best < 0 || g_arbq[i].prio < g_arbq[best].prio) best = i;
        }
        if (best < 0) break;
        g_arbq[best].woken = 1;
        remaining--;
        woken++;
    }
    return woken;
}

static int arb_register(uint32_t addr, uint32_t tid, int prio) {
    for (int i = 0; i < ARBQ_MAX; i++) {
        if (!g_arbq[i].used) {
            g_arbq[i].used = 1;
            g_arbq[i].addr = addr;
            g_arbq[i].tid = tid;
            g_arbq[i].prio = prio;
            g_arbq[i].woken = 0;
            return i;
        }
    }
    return -1;
}

static void arb_unregister(int slot) {
    if (slot >= 0 && slot < ARBQ_MAX) {
        g_arbq[slot].used = 0;
        g_arbq[slot].woken = 0;
    }
}


/* Simulated VBlank at host clock (~60 Hz). The clock thread changes no
 * guest or kernel state: it only reports the VBlank to the scheduler
 * (EXT_VBLANK); the work (taking over FrameBufferInfo, PDC0/PDC1 via the
 * InterruptRelayQueue, Azahar GPU::VBlankCallback) is done by the baton holder in
 * sched_service(). */
static DWORD WINAPI vblank_thread(LPVOID p) {
    FrameClock clock;
    (void)p;
    frame_clock_start(&clock);
    while (g_vblank_run) {
        frame_clock_wait(&clock);
        InterlockedIncrement(&g_vblank_req);
        sched_notify(EXT_VBLANK);
    }
    frame_clock_stop(&clock);
    return 0;
}

/* ---- Scheduler core (only the baton holder calls these functions) ---- */

/* Is s now runnable? Mirror of the conditions under which hs_wait,
 * ArbitrateAddress and SleepThread return. For WaitSynchronization
 * additionally counts whether this waiter would get the object (Azahar wakes the
 * highest-priority waiter, kwait_self_wins); otherwise the loser would start up and
 * go straight back to sleep. */
static int sched_ready(SchedThread *s, uint64_t now) {
    switch (s->state) {
    case ST_READY:
        return 1;
    case ST_WAIT_SYNC:
        if (s->deadline_ns != 0 && now >= s->deadline_ns) return 1;
        if (kwait_owned(s->kw_slot, s->tid)) {
            KernelWaiter *w = &g_kwait[s->kw_slot];
            return kwait_ready(w) && kwait_self_wins((uint32_t)w->tid, w->objs, w->nobj);
        }
        return 1;          /* without wait-list entry: check again */
    case ST_WAIT_ARB:
        if (s->deadline_ns != 0 && now >= s->deadline_ns) return 1;
        return s->arb_slot < 0 || g_arbq[s->arb_slot].woken;
    case ST_SLEEP:
        return now >= s->deadline_ns;
    default:
        return 0;
    }
}

/* Best ready thread except `excl` (Azahar ready_queue.pop_first),
 * rule ks_better in kernel_sched.h (tested in tests/sched_selftest.c). */
static SchedThread *sched_pick(SchedThread *excl, uint64_t now) {
    SchedThread *best = NULL;
    kernel_poll_timers();
    for (int i = 0; i < SCHED_MAX; i++) {
        SchedThread *s = &g_sched[i];
        if (!s->used || s == excl) continue;
        if (!sched_ready(s, now)) continue;
        if (best == NULL || ks_better(s->prio, s->qseq, best->prio, best->qseq))
            best = s;
    }
    return best;
}

/* Hand the baton to `next`. wait=1: then wait on the own event until
 * the scheduler selects this thread again. A thread switch clears the
 * exclusive monitor (Azahar SwitchContext -> ClearExclusiveState). */
static void sched_handover(SchedThread *self, SchedThread *next, int wait) {
    if (g_ystat) g_sw_n++;
    sched_set(next, ST_RUNNING);
    g_run = next;
    t_has_baton = 0;
    arm_excl_clear_all();
    SetEvent(next->ev);
    if (wait && self != NULL) {
        WaitForSingleObject(self->ev, INFINITE);
        t_has_baton = 1;
    }
}

/* The caller has set its wait/sleep state. It goes to the back of its
 * priority class; if it is itself the best again (e.g. deadline
 * passed), it continues immediately. If nobody is ready, the
 * idle thread gets the baton. */
static void sched_block(void) {
    SchedThread *self = t_self;
    SchedThread *next;
    uint64_t now = guest_ns();
    self->qseq = InterlockedIncrement64(&g_qseq);
    sched_service(now);
    next = sched_pick(NULL, now);
    if (next == self) {
        sched_set(self, ST_RUNNING);
        return;
    }
    sched_handover(self, next != NULL ? next : &g_idle, 1);
}

/* Preemption point (SVC return, time slice): only a strictly better
 * ready thread preempts the running one (Azahar pop_first_better); the
 * preempted one goes to the front of its class (push_front). */
static void sched_preempt_check(void) {
    SchedThread *self = t_self;
    SchedThread *next;
    if (self == NULL || !t_has_baton || self == &g_idle) return;
    next = sched_pick(self, guest_ns());
    if (next == NULL || !ks_preempts(next->prio, self->prio)) return;
    self->qseq = InterlockedDecrement64(&g_qfront);
    sched_set(self, ST_READY);
    sched_handover(self, next, 1);
}

/* Thread exit: hand over the baton, no longer wait. */
static void sched_exit(void) {
    SchedThread *self = t_self;
    SchedThread *next;
    if (self == NULL || !t_has_baton) return;
    sched_set(self, ST_DEAD);
    self->used = 0;
    next = sched_pick(NULL, guest_ns());
    sched_handover(self, next != NULL ? next : &g_idle, 0);
    t_self = NULL;
}

/* Process external events (baton holder only). */
static void sched_service(uint64_t now) {
    LONG p;
    (void)now;
    if (g_ext_pending == 0) {
        /* A DSP frame waiting for the game's response is retried at every
         * scheduling point. */
        if (audio_dsp_due()) audio_dsp_run_due();
        return;
    }
    p = InterlockedExchange(&g_ext_pending, 0);
    if (p & EXT_VBLANK) {
        LONG n = InterlockedExchange(&g_vblank_req, 0);
        if (n > 3) n = 3;   /* do not catch up on missed VBlanks endlessly */
        for (LONG k = 0; k < n; k++) {
            gsp_vblank_fb_update(g_cpu, g_gsp_thread_id);
            gsp_signal_interrupt(GSP_IRQ_PDC0);
            gsp_signal_interrupt(GSP_IRQ_PDC1);
            if (g_det) det_host_sync();
            if (mlua_active()) mods_frame();
            if (g_ystat && (++g_vblank_tick % 62u) == 0u) {
                printf("[ystat] vbl=%u t=%llus switches=%llu idle_ms=%llu\n",
                       g_vblank_tick,
                       (unsigned long long)((host_us() - g_boot_ns / 1000ull) / 1000000ull),
                       g_sw_n, g_idle_us / 1000ull);
                for (int i = 0; i < SCHED_MAX; i++) {
                    SchedThread *s = &g_sched[i];
                    if (s->st_since == 0) continue;
                    printf("[ystat]   t%-2d p%-2d run=%llu rdy=%llu sync=%llu arb=%llu slp=%llu ms\n",
                           i, s->prio, s->st_acc[ST_RUNNING] / 1000ull, s->st_acc[ST_READY] / 1000ull,
                           s->st_acc[ST_WAIT_SYNC] / 1000ull, s->st_acc[ST_WAIT_ARB] / 1000ull,
                           s->st_acc[ST_SLEEP] / 1000ull);
                    memset(s->st_acc, 0, sizeof(s->st_acc));
                }
                fflush(stdout);
            }
        }
        hid_poll();
    }
    /* DSP clock (EXT_DSP): run the frame atomically for the guest, interrupt
     * delivery (Azahar AudioTickCallback in core_timing). */
    audio_dsp_run_due();
    audio_dsp_flush_events();
    gsp_flush_pending_irqs();
    y2r_poll();
}

/* Next deadline (host_ns) of all waiting/sleeping threads and timers;
 * 0 = none. */
static uint64_t sched_next_deadline(void) {
    uint64_t d = g_timer_next_ns;
    for (int i = 0; i < SCHED_MAX; i++) {
        SchedThread *s = &g_sched[i];
        if (!s->used) continue;
        if (s->state != ST_WAIT_SYNC && s->state != ST_WAIT_ARB && s->state != ST_SLEEP)
            continue;
        if (s->deadline_ns == 0) continue;
        if (d == 0 || s->deadline_ns < d) d = s->deadline_ns;
    }
    if (g_y2r_busy) {
        uint64_t y = g_y2r_due_us * 1000ull;
        if (d == 0 || y < d) d = y;
    }
    return d;
}

/* Idle thread (Azahar: idle when the ready_queue is empty). If it holds
 * the baton, it waits for the next deadline or an external event,
 * processes it and hands over to the best ready thread. At the latest
 * every millisecond HID is updated. */
#define IDLE_MAX_NS 1000000ull
static DWORD WINAPI idle_thread(LPVOID p) {
    (void)p;
    t_self = &g_idle;
    WaitForSingleObject(g_idle.ev, INFINITE);
    t_has_baton = 1;
    for (;;) {
        uint64_t now = guest_ns();
        uint64_t d;
        SchedThread *next;
        sched_service(now);
        hid_poll();
        y2r_poll();
        next = sched_pick(NULL, now);
        if (next != NULL) {
            sched_handover(&g_idle, next, 1);
            continue;
        }
        d = sched_next_deadline();
        if (g_det) {
            /* Nobody ready: advance virtual time to the next deadline or to the
             * next VBlank/DSP frame, without waiting. */
            uint64_t dd = audio_dsp_defer_until_ns();
            if (dd != 0 && dd > g_vc.now_ns && (d == 0 || dd < d)) d = dd;
            vclock_idle_jump(&g_vc, d);
            if (g_vc.now_ns >= g_vc.next_ns) det_collect();
            continue;
        }
        if (d == 0 || d > now + IDLE_MAX_NS) d = now + IDLE_MAX_NS;
        if (d > now) {
            HANDLE hs[2];
            DWORD nh = 1;
            uint64_t t0 = g_ystat ? host_us() : 0;
            hs[0] = g_ext_event;
            if (g_idle_timer != NULL) {
                LARGE_INTEGER due;
                due.QuadPart = -(LONGLONG)((d - now + 99ull) / 100ull);
                if (SetWaitableTimer(g_idle_timer, &due, 0, NULL, NULL, FALSE)) {
                    hs[1] = g_idle_timer;
                    nh = 2;
                }
            }
            WaitForMultipleObjects(nh, hs, FALSE,
                                   nh == 2 ? INFINITE : (DWORD)((d - now) / 1000000ull + 1ull));
            if (g_ystat) g_idle_us += host_us() - t0;
        }
    }
    return 0;
}


/* ---- Diagnostics HLE_STALLDUMP: scheduler watchdog (read-only) ----
 * Checks twice per second the invariants of the baton and reports
 * violations on stderr:
 *   * orphaned wait entry: thread in WAIT_SYNC whose kw_slot no longer
 *     (any more) belongs to it (the result of duplicate thread IDs);
 *   * ready but not selected: the idle thread holds the baton while
 *     a guest thread has been ready for >= 2 checks;
 *   * no progress: no guest block for 2 s -> state of all threads.
 * Reads kernel state without synchronization (diagnostics only, not guest state). */
static const char *sched_state_name(LONG st) {
    switch (st) {
    case ST_READY: return "READY";
    case ST_RUNNING: return "RUNNING";
    case ST_WAIT_SYNC: return "WAIT_SYNC";
    case ST_WAIT_ARB: return "WAIT_ARB";
    case ST_SLEEP: return "SLEEP";
    case ST_DEAD: return "DEAD";
    default: return "FREE";
    }
}

static void sched_dump(FILE *f, const char *why) {
    uint64_t now = guest_ns();
    SchedThread *run = g_run;
    fprintf(f, "[sched] %s: baton=%s%d ext=%ld dsp_due=%d gxq=%u/%u kwait_lost=%llu\n", why,
            run == &g_idle ? "idle" : "t", run == &g_idle || run == NULL ? -1 : (int)(run - g_sched),
            (long)g_ext_pending, audio_dsp_due(), g_gxq_tail, g_gxq_head, g_kwait_lost);
    for (int i = 0; i < SCHED_MAX; i++) {
        SchedThread *s = &g_sched[i];
        if (!s->used) continue;
        fprintf(f, "[sched]   t%-2d id=%u p%-2d %-9s ready=%d qseq=%lld dl=%lldms kw=%d%s arb=%d%s\n",
                i, s->tid, s->prio, sched_state_name(s->state), sched_ready(s, now), s->qseq,
                s->deadline_ns ? (long long)((int64_t)(s->deadline_ns - now) / 1000000) : 0ll,
                s->kw_slot, (s->state == ST_WAIT_SYNC && !kwait_owned(s->kw_slot, s->tid)) ? "(foreign!)" : "",
                s->arb_slot, (s->arb_slot >= 0 && g_arbq[s->arb_slot].woken) ? "(woken)" : "");
    }
    fflush(f);
}

static DWORD WINAPI sched_watchdog(LPVOID p) {
    unsigned long long last = 0;
    int still = 0, reported = 0;
    static long long prev_qseq[SCHED_MAX];
    static unsigned char prev_ready[SCHED_MAX];
    (void)p;
    for (;;) {
        uint64_t now;
        int stuck = -1;
        Sleep(500);
        now = guest_ns();
        for (int i = 0; i < SCHED_MAX; i++) {
            SchedThread *s = &g_sched[i];
            int r;
            if (!s->used) { prev_ready[i] = 0; continue; }
            if (s->state == ST_WAIT_SYNC && s->kw_slot >= 0 && !kwait_owned(s->kw_slot, s->tid))
                fprintf(stderr, "[sched] VIOLATION: t%d (id=%u) waits with foreign/orphaned entry %d\n",
                        i, s->tid, s->kw_slot);
            /* The same thread (same rank) has been ready since the last check,
             * and the idle thread holds the baton. */
            r = s->state != ST_RUNNING && sched_ready(s, now);
            if (r && prev_ready[i] && prev_qseq[i] == s->qseq && g_run == &g_idle) stuck = i;
            prev_ready[i] = (unsigned char)r;
            prev_qseq[i] = s->qseq;
        }
        if (stuck >= 0) sched_dump(stderr, "VIOLATION: ready, but idle holds the baton");
        still = (g_guest_blocks == last) ? still + 1 : 0;
        last = g_guest_blocks;
        if (still == 4 && !reported && g_run != NULL) {
            sched_dump(stderr, "no guest block for 2 s");
            reported = 1;
        }
        if (still == 0) reported = 0;
    }
    return 0;
}

static void sched_init_once(void) {
    if (g_sched_init) return;
    g_sched_init = 1;
    g_ext_event = CreateEventW(NULL, FALSE, FALSE, NULL);
    /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION (Windows 10 1803+): Deadlines
     * with ~0.5 ms precision instead of the system clock tick. Otherwise it falls back to a
     * normal timer. */
    g_idle_timer = CreateWaitableTimerExW(NULL, NULL, 0x00000002u, TIMER_ALL_ACCESS);
    if (g_idle_timer == NULL) g_idle_timer = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_ALL_ACCESS);
    memset(&g_idle, 0, sizeof(g_idle));
    g_idle.used = 0;            /* never part of the selection */
    g_idle.prio = 64;
    g_idle.kw_slot = -1;
    g_idle.arb_slot = -1;
    g_idle.ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    CreateThread(NULL, 0, idle_thread, NULL, 0, NULL);
    CreateThread(NULL, 0, gx_worker, NULL, 0, NULL);
    if (getenv("HLE_STALLDUMP") != NULL) CreateThread(NULL, 0, sched_watchdog, NULL, 0, NULL);
}

/* Registers a guest thread in the selection (index 0 = main thread). */
static SchedThread *sched_register(int idx, uint32_t tid, int prio, int state) {
    SchedThread *s = &g_sched[idx];
    memset(s, 0, sizeof(*s));
    s->prio = prio;
    s->tid = tid;
    s->kw_slot = -1;
    s->arb_slot = -1;
    s->qseq = InterlockedIncrement64(&g_qseq);
    s->ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    s->state = state;
    s->used = 1;
    return s;
}

void hle_init(ArmCpu *c, const char *romfs_dir) {
    ensure_savedata();
    fs_archive_init(g_savedir);
    /* SharedExtSaveData is an existing system archive on real hardware.
     * The host provides it at startup (not at OpenArchive, see
     * Azahar ArchiveFactory_ExtSaveData::Open -> NotFormatted).  The ID comes
     * from the Azahar reference trace (OpenArchive 7, Path 000000000b0000f0...):
     * 00048000/F000000B, containing /gamecoin.dat. */
    fs_archive_provision_shared(0xF000000Bu);
    g_cpu = c;
    g_main_cpu = c;
    g_boot_ns = host_ns();
    if (g_det) {
        vclock_init(&g_vc, g_boot_ns);
        g_det_frame_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
        g_det_ack_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
        printf("[hle] deterministic: virtual time, %llu ns per block, VBlank in lockstep with the host\n",
               (unsigned long long)VCLOCK_NS_PER_BLOCK);
    }
    snprintf(g_romfs, sizeof(g_romfs), "%s", romfs_dir ? romfs_dir : "out/romfs");
    /* Mods: only with --mods resp. port.ini [mods] enabled = 1.
     * Without an effective mod file, everything stays with the original image. */
    if (g_mods_enabled) {
        rfo_init("out/romfs_image.bin", 0x1000, g_mods_dir);
        /* Stage B: scripts/main.lua per mod (main chunk + on_load run here,
         * before the first guest command). Stage C: function hooks (hook.*)
         * to be hooked up beforehand; the main chunk may already set them. */
        mod_hooks_install();
        mlua_init(g_mods_dir, &g_mods_mem);
    }
    g_log = getenv("HLE_LOG") != NULL;
    g_ystat = getenv("HLE_YSTAT") != NULL;
    g_wstat = getenv("HLE_WSTAT") != NULL;
    g_gtime = getenv("HLE_GTIME") != NULL;
    g_gxstat = getenv("HLE_GXSTAT") != NULL;
    g_ft_path = getenv("HLE_FTRACE");
    if (g_ft_path && *g_ft_path) {
        g_ft = (FtEv *)calloc(FT_N, sizeof(FtEv));
        if (g_ft) atexit(ft_dump);
    }
    {
        const char *dd = getenv("HLE_Y2R_DUMP");
        if (dd != NULL && dd[0] != '\0') {
            snprintf(g_y2r_dump_dir, sizeof(g_y2r_dump_dir), "%s", dd);
            _mkdir(g_y2r_dump_dir);
        }
    }
    {
        /* Parallel rasterization of large triangles (pixel-identical result).
         * HLE_RASTER_THREADS=0 disables it for measurements. */
        const char *rt = getenv("HLE_RASTER_THREADS");
        gpu_pica_set_raster_threads(rt ? atoi(rt) : 3);
    }
    /* Diagnostic runs are ended by timeout; unbuffered output
       prevents the last lines from being lost in the stdio buffer. */
    if (getenv("HLE_ARB_LOG") || getenv("HLE_KLOG")) setvbuf(stdout, NULL, _IONBF, 0);
    {
        const char *lim = getenv("HLE_IPC_LOG");
        if (lim) g_ipc_log_limit = atoi(lim);
    }
    setup_config_mem(c);
    arm_pump_hook = hle_pump;
    gpu_pica_reset();
    gpu_pica_set_irq_handler(gsp_pica_irq);
    gsp_fb_init();

    memset(g_handles, 0, sizeof(g_handles));
    g_next_handle = 1;
    g_srv_handle = (uint32_t)alloc_handle(SVC_SRV, "srv:");
    /* Azahar creates the HID module when the services are set up: shared memory and the
       five events exist, and the pad update clock runs from now on. */
    hid_init_once();

    /* Purely read-only diagnostics. */
    if (getenv("ARM_WATCH"))
        arm_watch_pc = (uint32_t)strtoul(getenv("ARM_WATCH"), NULL, 16);
    if (getenv("HLE_TRACE"))
        g_trace_file = fopen("out/hle_trace.txt", "w");

    if (!g_gpu_cs_init) {
        InitializeCriticalSection(&g_gpu_cs);
        g_gpu_cs_init = 1;
    }
    sched_init_once();
    /* Start the VBlank clock only after scheduler and HID initialization. */
    g_vblank_run = 1;
    if (!g_det) CreateThread(NULL, 0, vblank_thread, NULL, 0, NULL);

    /* DSP-HLE audio: regions 0x1FF50000/0x1FF70000 in guest memory,
       pipe-2 interrupts per frame, delivered by the baton holder. */
    audio_dsp_init(c->mem, c->mem_size);
    /* DSP frames report to the scheduler; delivered by the baton holder. */
    audio_dsp_set_notify(dsp_notify);
    audio_dsp_set_interrupt(dsp_interrupt_cb);
    audio_dsp_set_struct_addresses(dsp_audio_struct_addresses);
    if (g_det) audio_dsp_set_clock(guest_ns);
    audio_dsp_start();
    printf("[hle] romfs=%s log=%d srv-handle=%u\n", g_romfs, g_log, g_srv_handle);
}

/* The baton belongs to the thread that executes guest code: game_thread
 * (runtime/main.c) registers here as the main thread (index 0), not the
 * host main thread that runs hle_init() (finding 2026-11-24, commit
 * b45dca9). */
void hle_guest_enter(void) {
    SchedThread *s;
    sched_init_once();
    s = sched_register(0, 0u, g_main_prio, ST_RUNNING);
    t_self = s;
    g_run = s;
    t_has_baton = 1;
}

void hle_guest_leave(void) {
    sched_exit();
}

void hle_set_deterministic(int on) {
    g_det = on != 0;
}

int hle_deterministic(void) {
    return g_det;
}

int hle_det_wait_vblank(unsigned timeout_ms) {
    if (!g_det || g_det_frame_ev == NULL) return 0;
    return WaitForSingleObject(g_det_frame_ev, timeout_ms) == WAIT_OBJECT_0;
}

void hle_det_release(void) {
    if (g_det && g_det_ack_ev != NULL) SetEvent(g_det_ack_ev);
}

void hle_det_quit(void) {
    InterlockedExchange(&g_det_quit, 1);
    hle_det_release();
}

void hle_tick_stats(int *calls, unsigned long long *tick) {
    if (calls) *calls = g_tick_calls;
    if (tick) *tick = g_tick;
}

void hle_report(void) {
    printf("[hle] ipc=%d ticks=%llu tickcalls=%d\n", g_ipc_count, (unsigned long long)g_tick, g_tick_calls);
    if (g_gtime) {
        unsigned long long wall_ms = (host_us() - g_boot_ns / 1000ull) / 1000ull;
        unsigned long long frag = 0, tex = 0, lit = 0, fb = 0;
        unsigned long long pc = 0, sc = 0, pr = 0, sr = 0;
        unsigned long long up = 0, udec = 0;
        gpu_pica_work_stats(&frag, &tex, &lit, &fb);
        gpu_pica_par_stats(&pc, &sc, &pr, &sr);
        gpu_pica_texture_stats(&up, &udec);
        printf("[gtime] lists=%llu raster_ms=%llu wall_ms=%llu (%.1f%%) "
               "frag=%llu tex=%llu lit=%llu fb=%llu par=%llu/%llu ser=%llu/%llu "
               "texup=%llu texdec_ms=%llu\n",
               g_gtime_lists, g_gtime_us / 1000ull, wall_ms,
               wall_ms ? 100.0 * (double)g_gtime_us / 1000.0 / (double)wall_ms : 0.0,
               frag, tex, lit, fb, pc, pr, sc, sr, up, udec / 1000ull);
    }
    if (g_log) printf("[audio] frames=%llu host_dropped=%u underruns=%u late=%llu tick_dropped=%llu waited=%llu\n",
                      audio_dsp_frames(), host_audio_dropped(), host_audio_underruns(),
                      audio_dsp_late_frames(), audio_dsp_dropped_due(),
                      audio_dsp_waited_frames());
    arm_perfmap_report();
    printf("[hle] last events:\n");
    for (int i = 0; i < HLE_EV_RING; i++) {
        int idx = (g_ev_pos + i) % HLE_EV_RING;
        if (g_ev_ring[idx].kind == 0) continue;
        if (g_ev_ring[idx].kind == 1) {
            printf("   svc 0x%02X  r0=0x%08X r1=0x%08X\n",
                   g_ev_ring[idx].a, g_ev_ring[idx].b, g_ev_ring[idx].c);
        } else {
            printf("   ipc %-9s cmd=0x%04X n=%d\n",
                   SERVICE_NAMES[g_ev_ring[idx].a], g_ev_ring[idx].b, (int)g_ev_ring[idx].c);
        }
    }
}

/* Thread exit: signal the thread handle (Azahar Thread::Stop sets the
 * status Dead; ShouldWait is then permanently false) and release every mutex
 * the thread holds (ReleaseThreadMutexes). */
static void thread_signal_exit(ArmCpu *c) {
    for (int i = 0; i < g_thread_count; i++) {
        if (!g_threads[i].used || g_threads[i].cpu != c) continue;
        uint32_t tid = (uint32_t)g_threads[i].id;
        kwait_unregister_tid(tid);
        Handle *hh = get_handle(g_threads[i].handle);
        /* Only signal if the slot is still this thread: after
           CloseHandle, it may have been reused for another object. */
        if (hh != NULL && hh->used && hh->kind == HK_THREAD)
            hs_signal(hh);
        for (int k = 1; k < MAX_HANDLES; k++) {
            Handle *m = &g_handles[k];
            if (m->used && m->kind == HK_MUTEX && m->lock_count > 0 && m->owner == tid) {
                m->lock_count = 0;
                m->owner = 0;
                if (getenv("HLE_THR_LOG"))
                    printf("[threxit] mutex %d released (tid=%u)\n", k, tid);
            }
        }
        if (getenv("HLE_THR_LOG"))
            printf("[threxit] id=%u handle=%u\n", tid, g_threads[i].handle);
        g_threads[i].used = 0;
        return;
    }
}

static uint32_t hle_svc_dispatch(ArmCpu *c, uint32_t imm) {
    if (getenv("HLE_SVC_SEEN")) {
        static unsigned char seen[256];
        if (imm < 256 && !seen[imm]) {
            seen[imm] = 1;
            printf("[svcseen] 0x%02X\n", imm);
        }
    }
    if (imm == 0x32 && getenv("HLE_SVC32_LOG") != NULL) {
        static int n32 = 0;
        if (n32++ < 30)
            printf("[svc32] #%d r0=%08X r1=%08X lr=%08X blk=%08X\n",
                   n32, c->r[0], c->r[1], c->r[14], arm_last_block);
        fflush(stdout);
    }
    g_cpu = c;
    ev(1, imm, c->r[0], c->r[1]);
    svc_trace(imm, c);
    if (imm == 0x3C) {
        printf("[svc] Break at block 0x%08X: r0=%08X r1=%08X r2=%08X r3=%08X lr=%08X th=%u\n",
               arm_last_block, c->r[0], c->r[1], c->r[2], c->r[3], c->r[14],
               (uint32_t)((c->tpidruro >> 12) & 0xFu));
        arm_trace_thread_dump((int)((c->tpidruro >> 12) & 0xFu), 16);
    }
    switch (imm) {
        case 0x01: { /* ControlMemory(out, addr0, addr1, size, op, perm) */
            /* SDK wrapper (0x28ED30): r0=operation, r4=permissions,
               r1=addr0, r2=addr1, r3=size; the out pointer lies on the stack. */
            uint32_t out = (uint32_t)arm_mem_read(c, c->r[13], 4);
            uint32_t addr0 = c->r[1], size = c->r[3];
            uint32_t operation = c->r[0];
            uint32_t perms = c->r[4];
            (void)perms;
            uint32_t op = operation & 0xFFu;
            int linear = (operation & 0x10000u) != 0;
            uint32_t addr = addr0;

            if (op == 1) {                     /* MEMOP_FREE */
                addr = addr0;
            } else if (op == 3) {              /* MEMOP_COMMIT */
                if (addr == 0) {
                    if (linear) {
                        addr = g_lin_cursor;
                        g_lin_cursor += (size + 0xFFFu) & ~0xFFFu;
                    } else {
                        addr = g_heap_cursor;
                        g_heap_cursor += (size + 0xFFFu) & ~0xFFFu;
                    }
                }
            } else {                            /* RESERVE/MAP/UNMAP/PROTECT */
                addr = addr0;
            }
            if (out) write_u32(c, out, addr);
            c->r[1] = addr;          /* SDK wrapper stores r1 to *out */
            if (g_log) {
                printf("[svc] ControlMemory op=%u addr0=0x%08X size=0x%X linear=%d -> 0x%08X",
                       op, addr0, size, linear, addr);
                printf(" | r0=%08X r4=%08X stack:", c->r[0], c->r[4]);
                for (int i = 0; i < 6; i++) {
                    printf(" %08X", (uint32_t)arm_mem_read(c, c->r[13] + i * 4, 4));
                }
                printf("\n");
            }
            return 0;
        }
        case 0x02: { /* QueryMemory(info, page_info, addr) */
            uint32_t info = c->r[0], page = c->r[1], addr = c->r[2];
            uint32_t base = 0x08000000u, size = 0x08000000u;
            if (addr >= 0x14000000u) { base = 0x14000000u; size = 0x08000000u; }
            if (addr >= 0x1F000000u) { base = 0x1F000000u; size = 0x00600000u; }
            if (info) {
                write_u32(c, info + 0, base);
                write_u32(c, info + 4, size);
                write_u32(c, info + 8, 3);      /* state = committed */
                write_u32(c, info + 12, 3);     /* perm = rw */
            }
            if (page) write_u32(c, page, 0);
            return 0;
        }
        case 0x08: { /* CreateThread: SVC-ABI (Azahar svc_wrapper.h):
                        r0 = priority, r1 = entry, r2 = arg, r3 = stack_top,
                        r4 = processor_id; return Result in r0, handle in r1.
                        (The `out` pointer argument of the C signature is an
                        output parameter and is returned via r1.) */
            uint32_t prio = c->r[0];
            uint32_t entry = c->r[1], arg = c->r[2], stack = c->r[3];
            int32_t proc = (int32_t)c->r[4];
            uint32_t h;
            /* Azahar svc.cpp/CreateThread: ThreadProcessorIdDefault (-2) takes
               the process's ideal processor (ExHeader), All (-1) runs on
               core 0. Priority > ThreadPrioLowest = OutOfRange. */
            if (proc == -2) proc = g_main_proc;
            if (proc == -1) proc = 0;
            if (getenv("HLE_THR_LOG"))
                printf("[thrarg] prio=%u entry=%08X arg=%08X stack=%08X proc=%d"
                       " lr=%08X\n", prio, entry, arg, stack, (int)proc, c->r[14]);
            if (prio > KS_PRIO_LOWEST) return RESULT_OUT_OF_RANGE;
            if (proc < 0 || proc > 3) return RESULT_OUT_OF_RANGE;
            h = (uint32_t)alloc_handle(SVC_OTHER, "thread");
            {
                Handle *th = get_handle(h);
                if (th != NULL) th->kind = HK_THREAD;   /* ShouldWait: still alive */
            }
            if (g_thread_count < 32) {
                GuestThread *t = &g_threads[g_thread_count];
                ArmCpu *tc = (ArmCpu *)calloc(1, sizeof(ArmCpu));
                if (tc != NULL) {
                    arm_cpu_init(tc, c->mem, c->mem_size);
                    tc->tpidruro = c->tpidruro + (uint32_t)(g_thread_count + 1) * 0x1000u;
                    tc->r[0] = arg;
                    tc->r[13] = stack;
                    tc->r[15] = entry;
                    t->used = 1;
                    t->cpu = tc;
                    t->entry = entry;
                    /* Unique and never reused (ks_thread_id): wait lists,
                       mutex ownership and GetThreadId depend on the ID. */
                    t->id = (int)ks_thread_id(g_thread_count);
                    t->prio = (int)prio;
                    t->proc_id = (int)proc;
                    t->handle = h;
                    if (getenv("HLE_THR_LOG"))
                        printf("[thrnew] handle=%u entry=%08X arg=%08X stack=%08X id=%d"
                               " prio=%u proc=%d\n",
                               h, entry, arg, stack, t->id, prio, (int)proc);
                    /* Azahar CreateThread: the new thread is Ready and sits
                       at the back of its priority class; whether it runs
                       immediately is decided by the preemption point after the SVC. */
                    sched_register(g_thread_count + 1, (uint32_t)t->id, (int)prio, ST_READY);
                    g_thread_count++;
                    CreateThread(NULL, 0, guest_thread_main, t, 0, NULL);
                }
            }
            c->r[1] = h;
            return 0;
        }
        case 0x09: /* ExitThread */
            if (c != g_main_cpu) {
                thread_signal_exit(c);
                sched_exit();
                ExitThread(0);
            }
            return 0;
        case 0x0B: { /* GetThreadPriority(out*, handle) */
            uint32_t out = c->r[0], handle = c->r[1];
            if (handle == 0xFFFF8000u) {
                if (out) write_u32(c, out, (uint32_t)g_main_prio);
                c->r[1] = (uint32_t)g_main_prio;   /* SVC-ABI: Output in r1 */
                return 0;
            }
            for (int i = 0; i < 32; i++) {
                if (g_threads[i].used && g_threads[i].handle == handle) {
                    if (out) write_u32(c, out, (uint32_t)g_threads[i].prio);
                    c->r[1] = (uint32_t)g_threads[i].prio;
                    return 0;
                }
            }
            return RESULT_INVALID_HANDLE;
        }
        case 0x0C: { /* SetThreadPriority(handle, prio) -> Result */
            Handle *hh;
            if (c->r[1] > KS_PRIO_LOWEST) return RESULT_OUT_OF_RANGE;
            /* Azahar: ResourceLimit priority of the Application category = 0x18;
               an app may not set a higher (smaller value) one. */
            if (c->r[1] < KS_PRIO_APP_MAX) return RESULT_NOT_AUTHORIZED;
            if (c->r[0] == 0xFFFF8000u) {
                g_main_prio = (int)c->r[1];
                if (g_sched[0].used) g_sched[0].prio = g_main_prio;
                return 0;
            }
            hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_THREAD) return RESULT_INVALID_HANDLE;
            for (int i = 0; i < 32; i++) {
                if (g_threads[i].used && g_threads[i].handle == c->r[0]) {
                    g_threads[i].prio = (int)c->r[1];
                    if (g_sched[i + 1].used) g_sched[i + 1].prio = (int)c->r[1];
                    break;
                }
            }
            return 0;
        }
        case 0x0F: { /* GetThreadIdealProcessor(out*, handle) */
            uint32_t out = c->r[0], handle = c->r[1];
            if (handle == 0xFFFF8000u) {
                if (out) write_u32(c, out, (uint32_t)g_main_proc);
                c->r[1] = (uint32_t)g_main_proc;
                return 0;
            }
            for (int i = 0; i < 32; i++) {
                if (g_threads[i].used && g_threads[i].handle == handle) {
                    if (out) write_u32(c, out, (uint32_t)g_threads[i].proc_id);
                    c->r[1] = (uint32_t)g_threads[i].proc_id;
                    return 0;
                }
            }
            return RESULT_INVALID_HANDLE;
        }
        case 0x11: /* GetCurrentProcessorNumber -> r0 = Core (0 App, 1 Sys) */
            return (uint32_t)cur_proc(c);
        case 0x0A: { /* SleepThread(ns): real wait time (Azahar svc.cpp:
                        WakeAfterDelay; ns <= 0 = continue immediately, Yield) */
            int64_t ns = (int64_t)((uint64_t)c->r[0] | ((uint64_t)c->r[1] << 32));
            SchedThread *self = t_self;
            if (getenv("HLE_SLEEP_LOG") && g_sleeplog_n < 200) {
                g_sleeplog_n++;
                printf("[sleep] tid=%u ns=%lld blk=%08X lr=%08X\n",
                       cur_tid(c), (long long)ns, arm_last_block, c->r[14]);
            }
            /* Azahar SleepThread: ns == 0 is a yield (to the back of the
               priority class), otherwise WaitSleep until the deadline. */
            if (self == NULL || !t_has_baton) { Sleep(0); return 0; }
            self->deadline_ns = guest_ns() + (ns > 0 ? (uint64_t)ns : 0ull);
            sched_set(self, ST_SLEEP);
            sched_block();
            self->deadline_ns = 0;
            return 0;
        }
        case 0x13: { /* CreateMutex(out, initial_locked) */
            uint32_t out = c->r[0];
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "mutex");
            Handle *hh = get_handle(h);
            if (hh != NULL) {
                hh->kind = HK_MUTEX;
                if (c->r[1] != 0) {   /* initially locked */
                    hh->owner = cur_tid(c);
                    hh->lock_count = 1;
                }
            }
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            return 0;
        }
        case 0x14: { /* ReleaseMutex(handle) */
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_MUTEX) return RESULT_INVALID_HANDLE;
            uint32_t tid = cur_tid(c);
            if (hh->lock_count <= 0 || hh->owner != tid) return RESULT_WRONG_THREAD;
            hh->lock_count--;
            if (hh->lock_count == 0) hh->owner = 0;
            return 0;
        }
        case 0x15: { /* CreateSemaphore(out, initial, max) */
            uint32_t out = c->r[0];
            int32_t initial = (int32_t)c->r[1], maxc = (int32_t)c->r[2];
            if (initial > maxc) return RESULT_OUT_OF_RANGE;
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "semaphore");
            Handle *hh = get_handle(h);
            if (hh != NULL) {
                hh->kind = HK_SEMAPHORE;
                hh->avail = initial;
                hh->max_count = maxc;
            }
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            return 0;
        }
        case 0x16: { /* ReleaseSemaphore(out_count, handle, release_count) */
            uint32_t out = c->r[0];
            Handle *hh = get_handle(c->r[1]);
            int32_t rel = (int32_t)c->r[2];
            if (hh == NULL || hh->kind != HK_SEMAPHORE) return RESULT_INVALID_HANDLE;
            if (rel < 0 || hh->avail + rel > hh->max_count) return RESULT_OUT_OF_RANGE;
            if (out) write_u32(c, out, (uint32_t)hh->avail);
            hh->avail += rel;
            return 0;
        }
        case 0x17: { /* CreateEvent(out, reset_type) */
            uint32_t out = c->r[0];
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "event");
            Handle *hh = get_handle(h);
            if (hh != NULL) {
                hh->kind = HK_EVENT;
                hh->reset_type = (int)c->r[1];
                hh->signaled = 0;
            }
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            return 0;
        }
        case 0x18: { /* SignalEvent(handle) */
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_EVENT) return RESULT_INVALID_HANDLE;
            hs_signal(hh);
            return 0;
        }
        case 0x19: { /* ClearEvent(handle) */
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_EVENT) return RESULT_INVALID_HANDLE;
            hh->signaled = 0;
            return 0;
        }
        case 0x1A: { /* CreateTimer(out, reset_type) */
            uint32_t out = c->r[0];
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "timer");
            Handle *hh = get_handle(h);
            if (hh != NULL) {
                hh->kind = HK_TIMER;
                hh->reset_type = (int)c->r[1];
                hh->signaled = 0;
                hh->timer_active = 0;
            }
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            return 0;
        }
        case 0x1B: { /* SetTimer(handle, initial_ns, interval_ns) */
            Handle *hh = get_handle(c->r[0]);
            int64_t initial = (int64_t)((uint64_t)c->r[1] | ((uint64_t)c->r[2] << 32));
            int64_t interval = (int64_t)((uint64_t)c->r[3] | ((uint64_t)c->r[4] << 32));
            if (hh == NULL || hh->kind != HK_TIMER) return RESULT_INVALID_HANDLE;
            if (initial < 0 || interval < 0) return RESULT_OUT_OF_RANGE;
            /* Azahar Timer::Set leaves the signal state unchanged.
               The time base is host nanoseconds (CoreTiming tick ~3.7 ns). */
            hh->timer_interval = (uint64_t)interval;
            if (initial == 0) {
                hh->timer_active = 0;
                hh->signaled = 1;              /* due immediately */
            } else {
                hh->timer_due = guest_ns() + (uint64_t)initial;
                hh->timer_active = 1;
                if (g_timer_next_ns == 0 || hh->timer_due < g_timer_next_ns)
                    g_timer_next_ns = hh->timer_due;
            }
            return 0;
        }
        case 0x1C: { /* CancelTimer(handle): only deregister (Azahar Timer::Cancel) */
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_TIMER) return RESULT_INVALID_HANDLE;
            hh->timer_active = 0;
            return 0;
        }
        case 0x1D: { /* ClearTimer(handle): clear signal (Azahar Timer::Clear) */
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_TIMER) return RESULT_INVALID_HANDLE;
            hh->signaled = 0;
            return 0;
        }
        case 0x1E: { /* CreateMemoryBlock(out, addr, size, myperm, otherperm) */
            uint32_t out = c->r[0], addr = c->r[1], size = c->r[2];
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "memoryblock");
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            if (getenv("HLE_MAP_LOG"))
                printf("[map] CreateMemoryBlock addr=%08X size=%08X -> h=%u\n",
                       addr, size, h);
            return 0;
        }
        case 0x1F: { /* MapMemoryBlock(handle, addr, myperm, otherperm) */
            uint32_t h = c->r[0], addr = c->r[1];
            if (g_hid.initialized &&
                canonical_slot(h) == canonical_slot(g_hid.shmem))
                hid_map_guest(addr);
            if (getenv("HLE_MAP_LOG"))
                printf("[map] MapMemoryBlock h=%u addr=%08X perm=%08X/%08X\n",
                       h, addr, c->r[2], c->r[3]);
            return 0;
        }
        case 0x20: { /* UnmapMemoryBlock(handle, addr) */
            if (g_hid.initialized &&
                canonical_slot(c->r[0]) == canonical_slot(g_hid.shmem))
                hid_unmap_guest(c->r[1]);
            return 0;
        }
        case 0x21: { /* CreateAddressArbiter(out) */
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "arbiter");
            Handle *hh = get_handle(h);
            if (hh != NULL) hh->kind = HK_ARBITER;
            if (c->r[0]) write_u32(c, c->r[0], h);
            c->r[1] = h;
            return 0;
        }
        case 0x22: { /* ArbitrateAddress(handle, addr, type, value, timeout) */
            static int arb_prints = 0;
            uint32_t addr = c->r[1] & ~3u;
            uint32_t type = c->r[2];
            int32_t value = (int32_t)c->r[3];
            uint64_t timeout_ns = (uint64_t)c->r[4] | ((uint64_t)c->r[5] << 32);
            uint32_t off = addr & 0x1FFFFFFFu;
            Handle *hh = get_handle(c->r[0]);
            if (hh == NULL || hh->kind != HK_ARBITER) return RESULT_INVALID_HANDLE;

            if (getenv("HLE_ARB_LOG") && arb_prints < 300) {
                int32_t adbg = 0;
                if (off + 4 <= c->mem_size) memcpy(&adbg, c->mem + off, 4);
                printf("[arb] tid=%u addr=%08X type=%u val=%d mem=%08X to=%llu blk=%08X lr=%08X\n",
                       cur_tid(c), addr, type, value, (uint32_t)adbg,
                       (unsigned long long)timeout_ns, arm_last_block, c->r[14]);
                arb_prints++;
            }
            if (off + 4 > c->mem_size) return 0;

            /* Azahar ArbitrationType: 0 Signal, 1 WaitIfLessThan,
             * 2 DecrementAndWaitIfLessThan, 3 WaitIfLessThanWithTimeout,
             * 4 DecrementAndWaitIfLessThanWithTimeout.
             * Signal never blocks. 1/2 wait without limit, 3/4 evaluate the
             * timeout and always return ResultTimeout (even without waiting).
             * Decrement only happens for 2/4 and only when waiting takes place. */
            if (type == 0) {
                arb_resume(addr, value);
                return 0;
            }
            if (type > 4) return 0xD8E093EDu;

            {
                int32_t cur = 0;
                memcpy(&cur, c->mem + off, 4);
                if (cur < value) {
                    if (type == 2 || type == 4) {
                        int32_t nv = cur - 1;
                        memcpy(c->mem + off, &nv, 4);
                    }
                    uint32_t tid = cur_tid(c);
                    int slot = arb_register(addr, tid, cur_prio(c));
                    uint64_t start = guest_ns();
                    /* 1/2 wait without limit; only 3/4 evaluate the timeout. */
                    int infinite = (type == 1 || type == 2) ||
                                   timeout_ns == UINT64_MAX;
                    SchedThread *self = t_self;
                    if (getenv("HLE_KLOG"))
                        printf("[karb] tid=%u addr=%08X type=%u val=%d slot=%d"
                               " mem=%d\n", tid, addr, type, value, slot, cur);
                    for (;;) {
                        if (slot < 0 || g_arbq[slot].woken) break;
                        if (!infinite && (guest_ns() - start) >= timeout_ns) break;
                        if (self == NULL || !t_has_baton) { Sleep(0); continue; }
                        self->arb_slot = slot;
                        self->deadline_ns = infinite ? 0 : start + timeout_ns;
                        if (self->deadline_ns == 0 && !infinite) self->deadline_ns = 1;
                        sched_set(self, ST_WAIT_ARB);
                        sched_block();
                        self->arb_slot = -1;
                        self->deadline_ns = 0;
                    }
                    arb_unregister(slot);
                }
            }
            /* Azahar: the WithTimeout types always return ResultTimeout. */
            if (type == 3 || type == 4) return RESULT_TIMEOUT;
            return 0;
        }
        case 0x23: { /* CloseHandle(handle) */
            uint32_t h = c->r[0];
            Handle *hh = get_handle(h);
            if (hh == NULL) return RESULT_INVALID_HANDLE;
            close_handle_slot(h);
            return 0;
        }
        case 0x24: { /* WaitSynchronization1(handle, timeout) */
            uint32_t h = c->r[0];
            uint64_t timeout_ns = (uint64_t)c->r[1] | ((uint64_t)c->r[2] << 32);
            Handle *hh = get_handle(h);
            if (hh == NULL) {
                if (getenv("HLE_KLOG")) printf("[kwait] WaitSync1 invalid handle %u\n", h);
                return RESULT_INVALID_HANDLE;
            }
            {
                Handle *objs[1];
                int idx = 0;
                uint32_t res = 0;
                objs[0] = hh;
                if (!hs_wait(c, objs, 1, 0, timeout_ns, &idx, &res)) return res;
            }
            return 0;
        }
        case 0x25: { /* WaitSynchronizationN: SVC-ABI (Azahar svc_wrapper.h)
                        r1 = handle list, r2 = count, r3 = wait_all,
                        timeout (s64) in r0:r4 (stack arguments are moved into the
                        free registers r0/r4). The index is returned as
                        output parameter in r1. */
            static int wl = 0;
            uint32_t hlist = c->r[1], cnt = c->r[2];
            int32_t wait_all = (int32_t)c->r[3];
            uint64_t timeout_ns = (uint64_t)c->r[0] | ((uint64_t)c->r[4] << 32);
            Handle *objs[32];
            int idx = -1;
            uint32_t res = 0;

            if (getenv("HLE_WAIT_LOG") && wl < 40) {
                wl++;
                printf("[wait25] tid=%u r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X blk=%08X lr=%08X\n",
                       cur_tid(c), c->r[0], c->r[1], c->r[2], c->r[3], c->r[4], c->r[5],
                       arm_last_block, c->r[14]);
            }
            if (cnt > 32u) return RESULT_OUT_OF_RANGE;
            for (uint32_t k = 0; k < cnt; k++) {
                uint32_t hv = (hlist != 0) ? arm_mem_read(c, hlist + k * 4, 4) : 0;
                objs[k] = get_handle(hv);
                if (objs[k] == NULL) {
                    /* Real kernel: ResultInvalidHandle, no waiting. */
                    if (getenv("HLE_KLOG"))
                        printf("[kwait] tid=%u WaitSyncN invalid handle %u (idx=%u/%u)\n",
                               cur_tid(c), hv, k, cnt);
                    return RESULT_INVALID_HANDLE;
                }
            }
            if (getenv("HLE_KLOG")) {
                int blocks = 0;
                for (uint32_t k = 0; k < cnt; k++)
                    if (hs_should_wait(objs[k], cur_tid(c))) blocks = 1;
                if (blocks && cnt <= 8) {
                    printf("[kblock] tid=%u n=%u timeout=%llX blk=%08X lr=%08X:", cur_tid(c), cnt,
                           (unsigned long long)timeout_ns, arm_last_block, c->r[14]);
                    for (uint32_t k = 0; k < cnt; k++)
                        printf(" %u(%s:%s)", (unsigned)(objs[k] - g_handles),
                               objs[k]->name, handle_kind_name(objs[k]));
                    printf("\n");
                }
            }
            if (!hs_wait(c, objs, (int)cnt, wait_all != 0, timeout_ns, &idx, &res)) {
                if (getenv("HLE_KLOG"))
                    printf("[kwait] tid=%u timeout cnt=%u all=%d res=%08X\n",
                           cur_tid(c), cnt, wait_all, res);
                if (getenv("HLE_WAIT_LOG"))
                    printf("[wait25 idx] tid=%u cnt=%u -> timeout\n", cur_tid(c), cnt);
                return res;
            }
            if (getenv("HLE_WAIT_LOG"))
                printf("[wait25 idx] tid=%u cnt=%u -> idx=%d\n", cur_tid(c), cnt, idx);
            /* SVC ABI: the index is an output parameter in r1; the SDK stub
               (0x287B90) stores r1 to *out. */
            c->r[1] = (uint32_t)idx;
            return 0;
        }
        case 0x27: { /* DuplicateHandle(out, handleO) */
            Handle *h = get_handle(c->r[1]);
            int canon = canonical_slot(c->r[1]);
            if (h == NULL || canon <= 0) return RESULT_INVALID_HANDLE;
            {
                /* Azahar kernel/handle_table.cpp Duplicate: new handle slot
                   for the same object (same state, same file). */
                int nh = alloc_handle(h->service, h->name);
                Handle *n;
                if (nh <= 0) return RESULT_OUT_OF_RANGE;
                n = &g_handles[nh];
                memset(n, 0, sizeof(*n));
                n->used = 1;
                n->file = -1;
                n->alias = canon;
                n->refs = 0;
                g_handles[canon].refs++;
                if (c->r[0]) write_u32(c, c->r[0], (uint32_t)nh);
                c->r[1] = (uint32_t)nh;
            }
            return 0;
        }
        case 0x28: { /* GetSystemTick -> 64-bit in r0:r1.
                        Azahar: GetTimer().GetTicks() with
                        BASE_CLOCK_RATE_ARM11 = 268111856 Hz; the same
                        time base as the hid timestamps. */
            g_tick = host_system_ticks();
            g_tick_calls++;
            if (getenv("HLE_TICK_LOG") && g_ticklog_n < 200) {
                g_ticklog_n++;
                printf("[tick] tid=%u blk=%08X lr=%08X t=%llu\n",
                       cur_tid(c), arm_last_block, c->r[14],
                       (unsigned long long)g_tick);
            }
            c->r[1] = (uint32_t)(g_tick >> 32);
            return (uint32_t)g_tick;
        }
        case 0x2A: { /* GetSystemInfo: out-Pointer r0, type r1;
                        output (s64) as output parameter in r1:r2. */
            uint32_t type = c->r[1], out = c->r[0];
            uint64_t value = 0;
            switch (type) {
                case 0x10000: value = 0x08000000ull; break;  /* FCRAM total */
                case 0x10001: value = 0x00800000ull; break;  /* in use */
                case 0x10002: value = 0x1FF00000ull; break;  /* VRAM base */
                case 0x10003: value = 0x00600000ull; break;  /* VRAM size */
                default: value = 0; break;
            }
            if (out) write_u64(c, out, value);
            c->r[1] = (uint32_t)value;
            c->r[2] = (uint32_t)(value >> 32);
            if (g_log) printf("[svc] GetSystemInfo type=0x%X -> 0x%llX\n", type,
                              (unsigned long long)value);
            return 0;
        }
        case 0x2B: { /* GetProcessInfo: out-Pointer r0, type r1 */
            uint32_t type = c->r[1], out = c->r[0];
            uint64_t value = 0;
            switch (type) {
                case 0: value = 0x00000020ull; break;
                case 2: value = 0x08000000ull; break;
                case 0x10000: value = 0x00000000ull; break;
                default: value = 0; break;
            }
            if (out) write_u64(c, out, value);
            c->r[1] = (uint32_t)value;
            c->r[2] = (uint32_t)(value >> 32);
            return 0;
        }
        case 0x2D: { /* ConnectToPort(out_ptr=r0, name=r1) -> r1 = handle */
            const char *name = (const char *)(c->mem + (c->r[1] & 0x1FFFFFFF));
            /* err:f is a named port (Azahar err_f.cpp InstallAsNamedPort),
               not reachable via srv:GetServiceHandle. */
            int svc = (strcmp(name, "err:f") == 0) ? SVC_ERRF : service_from_name(name);
            uint32_t h = (uint32_t)alloc_handle(svc, name);
            if (g_log) printf("[svc] ConnectToPort(\"%s\") -> %u (lr=%08X sp=%08X)\n",
                              name, h, c->r[14], c->r[13]);
            c->r[1] = h;
            return 0;
        }
        case 0x32: { /* SendSyncRequest(handle) */
            uint32_t handle = c->r[0];
            if (getenv("HLE_IPC_RAW")) {
                uint32_t *rb = (uint32_t *)(c->mem + c->tpidruro + TLS_CMD_BUF);
                uint32_t hdr = rb[0];
                printf("[ipcraw] h=%u hdr=%08X cmd=%04X n=%d t=%d p0=%08X p1=%08X blk=%08X lr=%08X\n",
                       handle, hdr, (hdr >> 16) & 0xFFFFu,
                       (int)((hdr >> 6) & 0x3Fu), (int)(hdr & 0x3Fu),
                       rb[1], rb[2], arm_last_block, c->r[14]);
            }
            dispatch_ipc(handle);
            return 0;
        }
        case 0x35: /* GetProcessId: process handle r1, PID as output in r1 */
            if (c->r[0]) write_u32(c, c->r[0], 0x20);
            c->r[1] = 0x20;
            return 0;
        case 0x37: { /* GetThreadId: handle in r1, thread id as output in r1
                        (SVC ABI; the SDK stub 0x283354 stores r1). */
            uint32_t handle = c->r[1];
            uint32_t tid;
            if (handle == 0xFFFF8000u) {
                tid = 0x100u + cur_tid(c);      /* current thread */
            } else {
                int found = 0;
                tid = 0;
                for (int i = 0; i < 32; i++)
                    if (g_threads[i].used && g_threads[i].handle == handle) {
                        tid = 0x100u + (uint32_t)g_threads[i].id;
                        found = 1;
                        break;
                    }
                if (!found) return RESULT_INVALID_HANDLE;
            }
            c->r[1] = tid;
            return 0;
        }
        case 0x38: { /* GetResourceLimit(out, process) */
            uint32_t out = c->r[0];
            uint32_t h = (uint32_t)alloc_handle(SVC_OTHER, "reslimit");
            if (out) write_u32(c, out, h);
            c->r[1] = h;
            return 0;
        }
        case 0x39: { /* GetResourceLimitLimitValues(vals, handle, names, count) */
            uint32_t vals = c->r[0], names = c->r[2], count = c->r[3];
            for (uint32_t i = 0; i < count && i < 16; i++) {
                write_u64(c, vals + i * 8, 0x08000000ull);   /* 128 MiB per resource */
            }
            return 0;
        }
        case 0x3A: { /* GetResourceLimitCurrentValues(vals, handle, names, count) */
            uint32_t vals = c->r[0], count = c->r[3];
            for (uint32_t i = 0; i < count && i < 16; i++) write_u64(c, vals + i * 8, 0ull);
            return 0;
        }
        case 0x3C: /* Break */
            return 0;
        default:
            if (g_log) {
                static unsigned char seen[256];
                if (imm < 256 && !seen[imm]) {
                    seen[imm] = 1;
                    printf("[svc] 0x%02X unhandled (r0=%08X r1=%08X)\n", imm, c->r[0], c->r[1]);
                }
            }
            return 0;
    }
}

/* Public SVC entry point: after the actual command comes the
 * preemption point. Azahar calls system.PrepareReschedule() after every SVC;
 * there runs a thread made ready by the SVC with higher priority before the
 * return to guest code; here sched_preempt_check() after
 * processing external events. */
uint32_t hle_svc(ArmCpu *c, uint32_t imm) {
    uint32_t r = hle_svc_dispatch(c, imm);
    if (t_has_baton) {
        sched_service(guest_ns());
        sched_preempt_check();
    }
    return r;
}

/* Placeholder until the GPU is connected */
void hle_gpu_write_reg(uint32_t addr, uint32_t value) { (void)addr; (void)value; }
void hle_gpu_command_list(const uint8_t *data, uint32_t size, uint32_t flags) {
    (void)data; (void)size; (void)flags;
}
