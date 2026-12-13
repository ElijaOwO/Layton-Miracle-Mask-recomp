/* Function hooks (modding stage C), see arm_hooks.h.
 * There is NO game-specific code here: which function receives a
 * hook is decided solely by a mod via arm_hook_set_flags. */
#include "arm_hooks.h"
#include "arm_cpu.h"

#include <string.h>

static ArmHookOps g_ops;

/* Index of the function whose body arm_hook_enter is currently calling itself: the
 * next entry of exactly this function on this thread runs without
 * hooks. Thread-local, because each guest thread is its own host thread
 * (recursive calls of the same function in the body are hooked again;
 * the marker is already consumed on the first entry). */
static _Thread_local uint32_t t_bypass = UINT32_MAX;

void arm_hooks_set_ops(const ArmHookOps *ops) {
    if (ops != NULL) g_ops = *ops;
    else memset(&g_ops, 0, sizeof(g_ops));
}

int arm_hook_enter(ArmCpu *c, uint32_t idx) {
    uint32_t addr = 0, f, entry[16];
    if (t_bypass == idx) {
        t_bypass = UINT32_MAX;
        return 0;
    }
    f = arm_hook_flags[idx];
    if (g_ops.wants != NULL) f &= g_ops.wants(c, idx);   /* conditions at entry */
    if (f == 0) return 0;
    arm_hook_info(idx, &addr);
    if ((f & ARM_HOOK_BEFORE) && g_ops.before != NULL) g_ops.before(c, idx, addr);
    f &= arm_hook_flags[idx];  /* re-read: a hook error may remove hooks */
    if (!(f & (ARM_HOOK_AFTER | ARM_HOOK_REPLACE))) return 0;
    memcpy(entry, c->r, sizeof(entry));
    if ((f & ARM_HOOK_REPLACE) && g_ops.replace != NULL && g_ops.replace(c, idx, addr)) {
        /* like `bx lr` at the end of the body */
        uint32_t lr = c->r[ARM_LR];
        c->t = lr & 1u;
        c->r[ARM_PC] = lr & ~1u;
    } else {
        t_bypass = idx;
        arm_hook_call(c, idx);
        t_bypass = UINT32_MAX;
    }
    if (!c->aborted && (f & ARM_HOOK_AFTER) && (arm_hook_flags[idx] & ARM_HOOK_AFTER) && g_ops.after != NULL)
        g_ops.after(c, idx, addr, entry);
    return 1;
}

int arm_hook_lookup(uint32_t addr, uint32_t *idx, uint32_t *prev) {
    uint32_t lo = 0, hi = arm_hook_count, a = addr & ~1u, ea = 0;
    *prev = 0;
    /* Entries are sorted by address (bit 0 = Thumb). */
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        arm_hook_info(mid, &ea);
        if ((ea & ~1u) <= a) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return 0;
    {
        int ok = arm_hook_info(lo - 1, &ea);
        if ((ea & ~1u) != a) {
            *prev = ea & ~1u;
            return 0;
        }
        *idx = lo - 1;
        return ok ? 1 : -1;
    }
}

void arm_hook_set_flags(uint32_t idx, uint32_t flags) {
    uint32_t a;
    if (idx >= arm_hook_count || !arm_hook_info(idx, &a)) return;
    arm_hook_flags[idx] = (uint8_t)(flags & (ARM_HOOK_BEFORE | ARM_HOOK_AFTER | ARM_HOOK_REPLACE));
}
