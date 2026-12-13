/* Host frame clock of the 3DS: VBlank at 268111856/4481136 Hz (59.8312 Hz).
 *
 * The 3DS system tick runs at 268111856 Hz, and one VBlank interval is
 * 4481136 ticks (3dbrew "GPU", Azahar video_core/gpu.cpp: 4481136 ticks per
 * VBlank). So the rate is 268111856/4481136 Hz, and the period
 * 4481136/268111856 s = 16.71368 ms.
 *
 * The functions here are pure integer arithmetic and can therefore be
 * tested in tests/frame_clock_selftest.c without a Windows dependency. The
 * waiting part uses QueryPerformanceCounter and a high-resolution
 * waitable timer (CreateWaitableTimerExW with
 * CREATE_WAITABLE_TIMER_HIGH_RESOLUTION); it never busy-waits.
 *
 * The clock depends only on the host. The guest can neither slow it down nor
 * speed it up; a single long guest stall leads to re-anchoring, not to a
 * catch-up burst.
 */
#ifndef FRAME_CLOCK_H
#define FRAME_CLOCK_H

#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <mmsystem.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#endif
#endif

/* VBlank rate = NUM/DEN Hz, VBlank period = DEN/NUM s. */
#define FRAME_CLOCK_RATE_NUM 268111856ull
#define FRAME_CLOCK_RATE_DEN 4481136ull

/* QPC ticks that `frame` VBlank periods amount to (rounded down). */
static inline uint64_t frame_clock_offset_qpc(uint64_t frame, uint64_t freq) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__int128)frame * (__int128)FRAME_CLOCK_RATE_DEN *
                       (__int128)freq) /
                      (__int128)FRAME_CLOCK_RATE_NUM);
#else
    /* Fallback without 128-bit arithmetic (the port builds with zig cc/x86_64 and always takes
     * the branch above). Inaccurate for very large frame values, but without
     * overflow and without a jump in the rate. */
    return (uint64_t)(((long double)frame * (long double)FRAME_CLOCK_RATE_DEN *
                       (long double)freq) /
                      (long double)FRAME_CLOCK_RATE_NUM);
#endif
}

/* Absolute QPC target time of frame `frame` counted from anchor `anchor`. */
static inline uint64_t frame_clock_target_qpc(uint64_t anchor, uint64_t frame,
                                              uint64_t freq) {
    return anchor + frame_clock_offset_qpc(frame, freq);
}

/* QPC ticks per VBlank period (rounded). */
static inline uint64_t frame_clock_period_qpc(uint64_t freq) {
    uint64_t a = frame_clock_offset_qpc(1, freq);
    uint64_t b = frame_clock_offset_qpc(2, freq);
    return b - a;
}

#if defined(_WIN32)

/* One FrameClock per thread (own timer); the global
 * timeBeginPeriod(1) is set once on first start. */
typedef struct {
    uint64_t freq;      /* QueryPerformanceFrequency */
    uint64_t anchor;    /* QPC time of frame 0 */
    uint64_t frame;     /* next frame to wait for */
    HANDLE timer;       /* high-resolution waitable timer */
    int started;
} FrameClock;

static inline void frame_clock_start(FrameClock *c) {
    static LONG period_set = 0;
    LARGE_INTEGER f, tt;
    memset(c, 0, sizeof(*c));
    if (InterlockedCompareExchange(&period_set, 1, 0) == 0) {
        timeBeginPeriod(1);   /* fallback resolution for Sleep/Timer */
    }
    QueryPerformanceFrequency(&f);
    c->freq = (uint64_t)f.QuadPart;
    if (c->freq == 0) c->freq = 10000000ull;
    QueryPerformanceCounter(&tt);
    c->anchor = (uint64_t)tt.QuadPart;
    c->timer = NULL;
    {
        /* First the high-resolution timer (Windows 10 1803+), otherwise the
         * regular waitable timer (backed by timeBeginPeriod(1)). */
        typedef HANDLE(WINAPI * CWTExW)(LPSECURITY_ATTRIBUTES, LPCWSTR, DWORD,
                                        DWORD);
        CWTExW fn = (CWTExW)(void *)GetProcAddress(
            GetModuleHandleA("kernel32.dll"), "CreateWaitableTimerExW");
        if (fn != NULL) {
            c->timer = fn(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                          TIMER_ALL_ACCESS);
        }
        if (c->timer == NULL) {
            c->timer = CreateWaitableTimerW(NULL, FALSE, NULL);
        }
    }
    c->started = 1;
}

static inline uint64_t frame_clock_now_qpc(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint64_t)t.QuadPart;
}

/* Waits until the next VBlank target. No busy-wait: the thread sleeps
 * on the timer; after waking, it only re-checks (max. 4 rounds,
 * in case the timer resolution returns early). */
static inline void frame_clock_wait(FrameClock *c) {
    uint64_t target, now, period, remaining;
    int i;
    if (!c->started) {
        frame_clock_start(c);
        return;
    }
    c->frame++;
    target = frame_clock_target_qpc(c->anchor, c->frame, c->freq);
    now = frame_clock_now_qpc();
    period = frame_clock_period_qpc(c->freq);
    if (now > target + period * 4ull) {
        /* Host was blocked for more than four frames: re-anchor, so that
         * several frames are not caught up without a pause. */
        c->anchor = now;
        c->frame = 0;
        return;
    }
    for (i = 0; i < 4 && c->timer != NULL; i++) {
        LONGLONG rel100;
        LARGE_INTEGER due;
        now = frame_clock_now_qpc();
        if (now >= target) break;
        remaining = target - now;
#if defined(__SIZEOF_INT128__)
        rel100 = (LONGLONG)(((( __int128)remaining * 10000000) +
                             (__int128)c->freq - 1) /
                            (__int128)c->freq);
#else
        rel100 = (LONGLONG)((remaining * 10000000ull + c->freq - 1) / c->freq);
#endif
        if (rel100 < 1) rel100 = 1;
        due.QuadPart = -rel100;
        if (!SetWaitableTimer(c->timer, &due, 0, NULL, NULL, FALSE)) break;
        WaitForSingleObject(c->timer, INFINITE);
    }
    /* Without a timer (exotic environment): sleep until the next millisecond
     * without spinning. */
    if (c->timer == NULL) {
        now = frame_clock_now_qpc();
        if (now < target) {
            uint64_t ms = (target - now) * 1000ull / c->freq;
            Sleep((DWORD)(ms ? ms : 1));
        }
    }
}

static inline void frame_clock_stop(FrameClock *c) {
    if (c->timer != NULL) {
        CloseHandle(c->timer);
        c->timer = NULL;
    }
    c->started = 0;
}

#endif /* _WIN32 */

#endif /* FRAME_CLOCK_H */
