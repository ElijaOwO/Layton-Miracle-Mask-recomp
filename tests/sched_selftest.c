/* Deterministic test of the scheduler decisions from
 * runtime/kernel/kernel_sched.h (priorities, wakeup order,
 * WaitSynchronizationN index, SystemTick/Timer).
 *
 *   python tests/sched_selftest.py
 *
 * The pure decisions used by hle.c are tested; OS threads,
 * guest lock and IPC are not involved (hence deterministic).
 */
#include <stdio.h>
#include <stdint.h>

#include "kernel_sched.h"
#include "vclock.h"

static int fails = 0;

#define CHECK(cond, what)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            printf("FAIL %s (line %d)\n", (what), __LINE__);          \
            fails++;                                                   \
        }                                                              \
    } while (0)

/* 1) Priorities: lower value = higher; tie = registered first. */
static void test_priority(void) {
    int prio[8] = {(int)KS_PRIO_DEFAULT, 0x18, (int)KS_PRIO_LOWEST, 0x18, 0, 0, 0, 0};
    unsigned char used[8] = {1, 1, 1, 1, 0, 0, 0, 0};

    CHECK(ks_pick_highest(prio, used, 8) == 1, "Tie: earlier entry");
    used[1] = 0;
    CHECK(ks_pick_highest(prio, used, 8) == 3, "next waiter of the same priority");
    {
        int p2[4] = {(int)KS_PRIO_LOWEST, 0, 0, 10};
        unsigned char u2[4] = {1, 0, 0, 1};
        CHECK(ks_pick_highest(p2, u2, 4) == 3, "unused entries do not count");
        CHECK(ks_pick_highest(p2, u2, 2) == 0, "only range 0..1 considered");
    }

    /* App main thread 0x30 has lower priority than worker 0x18. */
    CHECK(KS_PRIO_APP_MAX < KS_PRIO_DEFAULT && KS_PRIO_DEFAULT < KS_PRIO_LOWEST,
          "Priority order 0x18 < 0x30 < 0x3F");
}

/* 2) GetSystemTick: 268111856 Hz from host nanoseconds, without overflow. */
static void test_ticks(void) {
    CHECK(ks_tick_from_ns(0) == 0, "Tick 0");
    CHECK(ks_tick_from_ns(1000000000ull) == KS_TICK_HZ, "1 s = 268111856 Ticks");
    CHECK(ks_tick_from_ns(1000000ull) == 268111ull, "1 ms");
    CHECK(ks_tick_from_ns(200000000000ull) == 200ull * KS_TICK_HZ,
          "200 s without 64-bit overflow");

    uint64_t prev = 0;
    for (uint64_t ms = 0; ms <= 30000; ms += 17) {
        uint64_t t = ks_tick_from_ns(ms * 1000000ull);
        CHECK(t >= prev, "Ticks monotonic");
        CHECK(ks_ns_from_tick(t) + 4 >= ms * 1000000ull &&
              ks_ns_from_tick(t) <= ms * 1000000ull + 4,
              "Tick -> ns consistent (max. 4 ns error)");
        prev = t;
    }
    /* Host time and tick must not drift apart: 16-ms VBlank. */
    uint64_t t0 = ks_tick_from_ns(1000ull * 1000000ull);
    uint64_t t1 = ks_tick_from_ns(1016ull * 1000000ull);
    CHECK(t1 - t0 == ks_tick_from_ns(16000000ull), "Difference = 16 ms in ticks");
}

/* 3) WaitSynchronizationN: Azahar searches the index backwards (rbegin). */
static void test_wait_index(void) {
    int a = 1, b = 2;
    const void *objs[3];
    objs[0] = &a;
    objs[1] = &b;
    objs[2] = &a;

    CHECK(ks_wait_index_last(objs, 3, 0) == 2, "duplicate object: last index");
    CHECK(ks_wait_index_last(objs, 3, 1) == 1, "single object");
    CHECK(ks_wait_index_last(objs, 1, 0) == 0, "list with one entry");
}

/* 4) Wakeup order of an object with multiple waiters: priority, then
 *    entry order (Azahar WakeupAllWaitingThreads). */
static void test_wake_order(void) {
    int prio[4] = {(int)KS_PRIO_DEFAULT, 0x18, 0x20, 0x18};
    unsigned char used[4] = {1, 1, 1, 1};
    int order[4];
    int n = 0;

    while (n < 4) {
        int k = ks_pick_highest(prio, used, 4);
        if (k < 0) break;
        order[n++] = k;
        used[k] = 0;
    }
    CHECK(n == 4, "all waiters are woken");
    CHECK(order[0] == 1 && order[1] == 3 && order[2] == 2 && order[3] == 0,
          "Order 0x18,0x18,0x20,0x30");
}

/* 5) Baton: selection, FIFO within the priority class, yield to the end,
 *    preemption only by strictly better threads (push_front). */
static void test_baton(void) {
    /* 0 = main thread 0x30, 1 = render 0x1A, 2/3 = two workers 0x31 */
    int prio[4] = {0x30, 0x1A, 0x31, 0x31};
    long long qseq[4] = {1, 2, 3, 4};
    unsigned char ready[4] = {1, 0, 1, 1};
    long long seq = 4, front = 0;
    int cur, next;

    cur = ks_pick_ready(prio, qseq, ready, 4, -1);
    CHECK(cur == 0, "best ready: main thread 0x30 before 0x31");
    /* Render thread becomes ready: preempts the main thread. */
    ready[1] = 1;
    next = ks_pick_ready(prio, qseq, ready, 4, cur);
    CHECK(next == 1 && ks_preempts(prio[next], prio[cur]), "0x1A preempts 0x30");
    qseq[cur] = --front;                 /* preempts: to the front of the class */
    /* Render thread waits again -> main thread comes back. */
    ready[1] = 0;
    qseq[1] = ++seq;
    cur = ks_pick_ready(prio, qseq, ready, 4, -1);
    CHECK(cur == 0, "after waiting: preempted main thread first");
    /* Tie does not preempt. */
    CHECK(!ks_preempts(prio[2], prio[3]), "same priority does not preempt");
    /* Main thread waits: workers 2/3 alternate via yield (round-robin). */
    ready[0] = 0;
    cur = ks_pick_ready(prio, qseq, ready, 4, -1);
    CHECK(cur == 2, "Worker 2 first (queued earlier)");
    qseq[cur] = ++seq;                   /* SleepThread(0): to the end */
    cur = ks_pick_ready(prio, qseq, ready, 4, -1);
    CHECK(cur == 3, "Yield: worker 3 is next");
    qseq[cur] = ++seq;
    cur = ks_pick_ready(prio, qseq, ready, 4, -1);
    CHECK(cur == 2, "Yield: worker 2 again");
    /* Nobody ready -> -1 (idle). */
    ready[2] = ready[3] = 0;
    CHECK(ks_pick_ready(prio, qseq, ready, 4, -1) == -1, "nobody ready: idle");
}

/* 6) Thread IDs unique: an ending thread removes only ITS wait-
 *    entries (hle.c thread_signal_exit -> kwait_unregister_tid). With
 *    the earlier formula (n + 1) & 15 the 16th thread got id 0 of
 *    the main thread; its end deleted that entry (hang 2026-11-26). */
static void test_thread_ids(void) {
    enum { N = 200 };
    static uint32_t ids[N];
    int ok = 1;
    for (int n = 0; n < N; n++) {
        ids[n] = ks_thread_id(n);
        if (ids[n] == 0) ok = 0;                   /* 0 = main thread */
        for (int k = 0; k < n; k++)
            if (ids[k] == ids[n]) ok = 0;
    }
    CHECK(ok, "Thread ids unique and different from the main thread");

    /* Scenario: main thread (id 0) and thread #0 wait; thread #15 ends and
     * removes its entries by id. */
    {
        uint32_t waiter_tid[2] = {0u, ks_thread_id(0)};
        int used[2] = {1, 1};
        uint32_t exiting = ks_thread_id(15);
        for (int i = 0; i < 2; i++)
            if (used[i] && waiter_tid[i] == exiting) used[i] = 0;
        CHECK(used[0] && used[1], "Thread end does not delete foreign wait entries");
    }
}

/* Virtual time (--deterministic, vclock.h): exact event times, no
 * cumulative rounding, idle never jumps over the next event. */
static void test_vclock(void) {
    VClock v;
    unsigned vbl = 0, dsp = 0;
    const uint64_t base = 1000000000ull;
    vclock_init(&v, base);
    /* VBlank 1 at 4481136/268111856 s = 16713680 ns (rounded down),
     * DSP frame 1 at 1310720/268111856 s = 4888705 ns. */
    CHECK(vclock_event_ns(0, 1, VCLOCK_VBLANK_TICKS) == 16713680ull, "VBlank period 16713680 ns");
    CHECK(vclock_event_ns(0, 1, VCLOCK_DSP_TICKS) == 4888705ull, "DSP period 4888705 ns");
    /* 268111856 ticks = exactly 1 s: after 59,83 VBlanks no drift. */
    CHECK(vclock_event_ns(0, VCLOCK_TICK_HZ, VCLOCK_VBLANK_TICKS) ==
              VCLOCK_VBLANK_TICKS * 1000000000ull, "VBlank time axis without drift");
    CHECK(v.next_ns == base + 4888705ull, "first event is the DSP frame");
    /* Idle without deadline: exactly to the next event. */
    vclock_idle_jump(&v, 0);
    CHECK(v.now_ns == base + 4888705ull, "idle jumps to the DSP frame");
    vclock_collect(&v, &vbl, &dsp);
    CHECK(vbl == 0 && dsp == 1, "one DSP frame due");
    /* Deadline before the next event is hit exactly. */
    vclock_idle_jump(&v, base + 5000000ull);
    CHECK(v.now_ns == base + 5000000ull, "idle hits an earlier deadline");
    /* Deadline in the past: no step back, continue to the event. */
    vclock_idle_jump(&v, base + 1ull);
    CHECK(v.now_ns == base + 2ull * 4888705ull + 1ull, "no time going backwards, progress guaranteed");
    /* Up to 1 s: 59 VBlanks and 204 DSP frames in total. */
    {
        unsigned tv = 0, td = 1;
        while (v.next_ns <= base + 1000000000ull) {
            vclock_idle_jump(&v, 0);
            vclock_collect(&v, &vbl, &dsp);
            tv += vbl;
            td += dsp;
        }
        CHECK(tv == 59 && td == 204, "1 s virtual: 59 VBlanks, 204 DSP frames");
    }
    /* Same step sequence -> same event sequence (reproducibility). */
    {
        VClock a, b;
        uint64_t ha = 0, hb = 0;
        vclock_init(&a, base);
        vclock_init(&b, base);
        for (int i = 0; i < 100000; i++) {
            unsigned x, y;
            a.now_ns += VCLOCK_NS_PER_BLOCK * (uint64_t)(1 + (i % 7));
            b.now_ns += VCLOCK_NS_PER_BLOCK * (uint64_t)(1 + (i % 7));
            if (a.now_ns >= a.next_ns) { vclock_collect(&a, &x, &y); ha = ha * 31u + (uint64_t)i * 4u + x * 2u + y; }
            if (b.now_ns >= b.next_ns) { vclock_collect(&b, &x, &y); hb = hb * 31u + (uint64_t)i * 4u + x * 2u + y; }
        }
        CHECK(ha == hb && ha != 0, "same blocks -> same event sequence");
    }
}

int main(void) {
    test_priority();
    test_vclock();
    test_ticks();
    test_wait_index();
    test_wake_order();
    test_baton();
    test_thread_ids();
    if (fails) {
        printf("%d errors\n", fails);
        return 1;
    }
    printf("OK\n");
    return 0;
}
