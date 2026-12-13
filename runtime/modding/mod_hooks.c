/* Connection between function hooks (runtime/cpu/arm_hooks.c) and Lua mods
 * (lua_host.c), modding stage C. Generic: no game
 * addresses. Called from hle_init before mlua_init (hook.* in the
 * main chunk needs the table) and from the self-tests. */
#include "mod_hooks.h"

#include "arm_cpu.h"
#include "arm_hooks.h"
#include "lua_host.h"

static void mh_before(ArmCpu *c, uint32_t idx, uint32_t addr) {
    mlua_hook_before(idx, addr, c->r);
}

static int mh_replace(ArmCpu *c, uint32_t idx, uint32_t addr) {
    return mlua_hook_replace(idx, addr, c->r);
}

static void mh_after(ArmCpu *c, uint32_t idx, uint32_t addr, const uint32_t entry[16]) {
    mlua_hook_after(idx, addr, c->r, entry);
}

static uint32_t mh_wants(ArmCpu *c, uint32_t idx) {
    return mlua_hook_wants(idx, c->r);
}

static int mh_find(uint32_t addr, uint32_t *idx, uint32_t *prev) {
    return arm_hook_lookup(addr, idx, prev);
}

static void mh_set_flags(uint32_t idx, uint32_t flags) {
    arm_hook_set_flags(idx, flags);
}

void mod_hooks_install(void) {
    static const ArmHookOps aops = {mh_before, mh_replace, mh_after, mh_wants};
    static const MluaHookOps lops = {mh_find, mh_set_flags};
    _Static_assert(ARM_HOOK_BEFORE == MLUA_HOOK_BEFORE && ARM_HOOK_AFTER == MLUA_HOOK_AFTER &&
                   ARM_HOOK_REPLACE == MLUA_HOOK_REPLACE, "same bit values on both sides");
    arm_hooks_set_ops(&aops);
    mlua_set_hook_ops(&lops);
}
