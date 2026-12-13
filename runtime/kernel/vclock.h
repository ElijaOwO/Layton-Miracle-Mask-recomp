/* Virtual time base for reproducible runs (port.exe --deterministic).
 *
 * All guest-visible clocks of the kernel (svcGetSystemTick, sleep/wait
 * deadlines, kernel timers, HID sample times, Y2R end) read a
 * shared time `guest_ns()` (hle.c). In normal operation this is the
 * host wall-clock time (QPC) as before; VBlank and DSP clocks then run in
 * their own host threads in wall-clock time.
 *
 * In deterministic mode the time depends only on guest progress:
 *
 *   * each executed guest block VCLOCK_NS_PER_BLOCK nanoseconds
 *     (rough approximation of ARM11 cycles; only reproducibility matters),
 *   * if no guest thread is ready, time jumps directly to the next
 *     deadline (idle does not wait for the wall clock),
 *   * VBlank (4481136 ticks) and DSP frame (160 * 4096 * 2 = 1310720 ticks,
 *     Azahar audio_core/hle/hle.cpp) are events on this time axis,
 *     triggered by the lock holder when time passes them.
 *
 * Thus two runs with the same inputs (bound to VBlank numbers, see runtime/main.c)
 * produce the same event sequence in the guest. This is a clock mode of the host;
 * guest memory and game code remain untouched.
 *
 * Pure integer arithmetic without OS dependency (tests/sched_selftest.c).
 */
#ifndef RUNTIME_KERNEL_VCLOCK_H
#define RUNTIME_KERNEL_VCLOCK_H

#include <stdint.h>

#define VCLOCK_TICK_HZ        268111856ull   /* ARM11 (Azahar core_timing.h) */
#define VCLOCK_VBLANK_TICKS   4481136ull     /* per VBlank (Azahar gpu.cpp) */
#define VCLOCK_DSP_TICKS      1310720ull     /* per DSP frame (160 samples) */
#define VCLOCK_NS_PER_BLOCK   30ull          /* ~8 ARM11 cycles per block */

/* Point in time (ns from base) of the n-th event with period `ticks`. Exact
 * (rounded down) without accumulated rounding errors. */
static inline uint64_t vclock_event_ns(uint64_t base, uint64_t n, uint64_t ticks) {
#if defined(__SIZEOF_INT128__)
    return base + (uint64_t)(((unsigned __int128)n * ticks * 1000000000ull) / VCLOCK_TICK_HZ);
#else
    return base + (uint64_t)(((long double)n * (long double)ticks * 1e9L) /
                             (long double)VCLOCK_TICK_HZ);
#endif
}

typedef struct {
    uint64_t base_ns;   /* Zero point (boot) */
    uint64_t now_ns;    /* current virtual time */
    uint64_t vbl_n;     /* number of the next VBlank (from 1) */
    uint64_t dsp_n;     /* number of the next DSP frame (from 1) */
    uint64_t next_ns;   /* earliest of the two next events */
} VClock;

static inline void vclock_update_next(VClock *v) {
    uint64_t a = vclock_event_ns(v->base_ns, v->vbl_n, VCLOCK_VBLANK_TICKS);
    uint64_t b = vclock_event_ns(v->base_ns, v->dsp_n, VCLOCK_DSP_TICKS);
    v->next_ns = a < b ? a : b;
}

static inline void vclock_init(VClock *v, uint64_t base_ns) {
    v->base_ns = base_ns;
    v->now_ns = base_ns;
    v->vbl_n = 1;
    v->dsp_n = 1;
    vclock_update_next(v);
}

/* Pulls in all events due up to now_ns: *vbl/*dsp receive the
 * number of due VBlanks or DSP frames. */
static inline void vclock_collect(VClock *v, unsigned *vbl, unsigned *dsp) {
    unsigned a = 0, b = 0;
    while (v->now_ns >= vclock_event_ns(v->base_ns, v->vbl_n, VCLOCK_VBLANK_TICKS)) {
        v->vbl_n++;
        a++;
    }
    while (v->now_ns >= vclock_event_ns(v->base_ns, v->dsp_n, VCLOCK_DSP_TICKS)) {
        v->dsp_n++;
        b++;
    }
    vclock_update_next(v);
    *vbl = a;
    *dsp = b;
}

/* Idle: advance time to `deadline`, but never beyond the next
 * VBlank/DSP event and never backwards. deadline == 0 = none. */
static inline void vclock_idle_jump(VClock *v, uint64_t deadline) {
    uint64_t t = v->next_ns;
    if (deadline != 0 && deadline > v->now_ns && deadline < t) t = deadline;
    if (t > v->now_ns) v->now_ns = t;
}

#endif
