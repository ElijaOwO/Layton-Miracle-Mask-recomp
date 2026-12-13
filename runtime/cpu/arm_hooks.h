/* Function hooks (modding stage C).
 *
 * Generic: no game addresses. The recompiler (tools/recomp/cli.py)
 * generates, for each guest function fn_XXXXXXXX, exactly one check at the start
 *
 *     if (arm_hook_flags[idx] && arm_hook_enter(c, idx)) return;
 *
 * idx is the index of the function in the entry table of the generated
 * code (ascending by address). Without registered hooks all
 * flags are 0: one byte load and one untaken branch per call, no
 * guest block, no virtual time.
 *
 * arm_hook_enter (arm_hooks.c):
 *   1. before hooks (read/write registers, e.g. change arguments),
 *   2. only before: return 0, the function body continues running normally;
 *      otherwise save registers (entry) and either run the replace hook instead of
 *      the body or call the body itself
 *      (arm_hook_call; re-entering arm_hook_enter recognizes this via
 *      a thread-local marker and lets the body through),
 *   3. after hooks (r0/r1 = result, entry = registers at entry),
 *      return 1: the outer fn_XXXXXXXX returns immediately.
 * This way the generated code needs no check before each return.
 *
 * A replace hook ends like `bx lr` (c->t/c->r[15] from LR); SP stays as
 * it was at entry (the caller restores it after the call anyway via
 * arm_restore_sp).
 *
 * Hooks run on the host thread of the calling guest thread, i.e. on the
 * baton holder; never in parallel. */
#ifndef ARM_HOOKS_H
#define ARM_HOOKS_H

#include <stdint.h>

struct ArmCpu;

enum { ARM_HOOK_BEFORE = 1u, ARM_HOOK_AFTER = 2u, ARM_HOOK_REPLACE = 4u };

typedef struct {
    void (*before)(struct ArmCpu *c, uint32_t idx, uint32_t addr);
    /* 1 = replaces (body omitted), 0 = execute the body (e.g. on error) */
    int (*replace)(struct ArmCpu *c, uint32_t idx, uint32_t addr);
    void (*after)(struct ArmCpu *c, uint32_t idx, uint32_t addr, const uint32_t entry[16]);
    /* Optional: which hook kinds want this entry (conditions on
     * the registers)? 0 = body runs inline as without a hook. NULL = all. */
    uint32_t (*wants)(struct ArmCpu *c, uint32_t idx);
} ArmHookOps;

/* Provided by the generated code. */
extern uint8_t arm_hook_flags[];
extern const uint32_t arm_hook_count;
/* Address (bit 0 = Thumb) of entry idx; 1 = translated function with
 * hook check, 0 = only a stub (missing/empty) or idx invalid. */
int arm_hook_info(uint32_t idx, uint32_t *addr);
/* Call the body of entry idx (like a direct call). */
void arm_hook_call(struct ArmCpu *c, uint32_t idx);

/* Called by the generated code (only if arm_hook_flags[idx] != 0). */
int arm_hook_enter(struct ArmCpu *c, uint32_t idx);

void arm_hooks_set_ops(const ArmHookOps *ops);
/* Look up the function start (with or without Thumb bit).
 *   1: *idx set, function hookable
 *   0: no function start; *prev = nearest function start before it (0 = none)
 *  -1: function start, but not translated (stub, e.g. missing function) */
int arm_hook_lookup(uint32_t addr, uint32_t *idx, uint32_t *prev);
void arm_hook_set_flags(uint32_t idx, uint32_t flags);

#endif
