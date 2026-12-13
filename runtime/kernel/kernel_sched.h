/* Pure decision logic of the cooperative guest scheduler.
 *
 * This file deliberately contains no OS dependencies: hle.c uses it for
 * priority/tick/timer decisions, tests/sched_selftest.c checks it
 * deterministically. Semantics after Azahar (read only as a reference):
 *
 *   kernel/thread.h   ThreadPrioHighest = 0, ThreadPrioDefault = 48 (0x30),
 *                     ThreadPrioLowest = 63  -> smaller value = higher prio
 *   kernel/wait_object.cpp  GetHighestPriorityReadyThread: smallest
 *                     current_priority wins; on a tie the thread registered
 *                     first wins
 *   kernel/thread.cpp GetWaitObjectIndex: searches backwards (rbegin), returns
 *                     so for duplicate handles the *last* index
 *   core_timing.h     BASE_CLOCK_RATE_ARM11 = 268111856 Hz
 */
#ifndef RUNTIME_KERNEL_KERNEL_SCHED_H
#define RUNTIME_KERNEL_KERNEL_SCHED_H

#include <stdint.h>

/* Priority range of the ARM11 kernel (Azahar thread.h). */
#define KS_PRIO_HIGHEST   0u
#define KS_PRIO_APP_MAX   24u   /* highest priority for userland apps */
#define KS_PRIO_DEFAULT   48u   /* 0x30: main thread of an app (ExHeader) */
#define KS_PRIO_LOWEST    63u

/* GetSystemTick: ARM11 clock (Azahar core_timing.h). */
#define KS_TICK_HZ 268111856ull

/* Selects, among the used entries, the one with the smallest priority
 * (smaller = higher). On a tie the smaller index wins, because the
 * wait list is traversed in entry order
 * (Azahar GetHighestPriorityReadyThread). Return -1 = none. */
static inline int ks_pick_highest(const int *prio, const unsigned char *used, int n) {
    int best = -1;
    for (int i = 0; i < n; i++) {
        if (!used[i]) continue;
        if (best < 0 || prio[i] < prio[best]) best = i;
    }
    return best;
}

/* Baton-passing scheduler (hle.c sched_pick/sched_preempt_check), after Azahar
 * ThreadManager::PopNextReadyThread and ready_queue:
 *
 *   * the ready thread with the smallest priority value is chosen,
 *     on a tie the one with the smallest rank `qseq` (FIFO per class);
 *   * whoever waits/sleeps/yields gets a new, largest rank
 *     (push_back), a preempted thread a smallest one (push_front);
 *   * a running thread is preempted only by a strictly higher-priority
 *     one (pop_first_better). */
static inline int ks_better(int prio_a, long long qseq_a, int prio_b, long long qseq_b) {
    return prio_a < prio_b || (prio_a == prio_b && qseq_a < qseq_b);
}

/* Index of the best ready entry except `excl` (-1 = none). */
static inline int ks_pick_ready(const int *prio, const long long *qseq,
                                const unsigned char *ready, int n, int excl) {
    int best = -1;
    for (int i = 0; i < n; i++) {
        if (!ready[i] || i == excl) continue;
        if (best < 0 || ks_better(prio[i], qseq[i], prio[best], qseq[best])) best = i;
    }
    return best;
}

/* Thread id of the n-th thread created with svcCreateThread (n from 0). The
 * main thread has id 0. IDs are unique and are never reused
 * (Azahar ThreadManager: ++next_thread_id). Earlier: (n + 1) & 15: the 16th
 * thread got id 0 like the main thread, later ones shared ids with
 * living threads. Wait lists (kwait), mutex ownership and removal at
 * thread end were tied to the id: an ending thread removed the
 * wait entry of a living thread with the same id, and that thread stayed
 * without its own entry "always ready" and ran in circles in the scheduler
 * without executing guest code (stall in the first in-world scene,
 * 2026-11-26). */
static inline uint32_t ks_thread_id(int n) {
    return (uint32_t)n + 1u;
}

/* Does next_prio preempt a running thread with cur_prio? */
static inline int ks_preempts(int next_prio, int cur_prio) {
    return next_prio < cur_prio;
}

/* Number of ARM11 ticks since the same zero point as `ns` (nanoseconds).
 * Splitting into seconds/remainder prevents the 64-bit overflow
 * (ns * 268111856 no longer fits in uint64_t from about 68 s on). */
static inline uint64_t ks_tick_from_ns(uint64_t ns) {
    uint64_t sec = ns / 1000000000ull;
    uint64_t rem = ns % 1000000000ull;
    return sec * KS_TICK_HZ + (rem * KS_TICK_HZ) / 1000000000ull;
}

/* Tick difference in nanoseconds (for diagnostics/tests). */
static inline uint64_t ks_ns_from_tick(uint64_t tick) {
    return (tick / KS_TICK_HZ) * 1000000000ull +
           ((tick % KS_TICK_HZ) * 1000000000ull) / KS_TICK_HZ;
}

/* Azahar Thread::GetWaitObjectIndex searches backwards: with multiple
 * occurrences of the same object in the handle list, the last index
 * is reported. `key` is the object pointer at position `first`. */
static inline int ks_wait_index_last(const void *const *objs, int n, int first) {
    const void *key = objs[first];
    for (int i = n - 1; i >= 0; i--)
        if (objs[i] == key) return i;
    return first;
}

#endif /* RUNTIME_KERNEL_KERNEL_SCHED_H */
