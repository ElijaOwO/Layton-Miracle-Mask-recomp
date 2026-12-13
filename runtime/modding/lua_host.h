/* Lua mods (stage B): one Lua VM for all mods.
 *
 * Generic: no game addresses, no game file names. What a mod reads
 * or writes is defined only in the mod itself (mods/<name>/scripts/main.lua).
 *
 * Flow:
 *   mlua_init(dir, mem)     at startup (hle_init, guest not yet started):
 *                           find mods as in stage A (folders under dir,
 *                           priority from mod.ini ascending, ties broken
 *                           by folder name), run scripts/main.lua of each mod
 *                           in its own environment, then all
 *                           on_load functions.
 *   mlua_frame(...)         once per guest VBlank at the safe point (all
 *                           guest threads parked, caller holds
 *                           the baton): on_frame functions; returns the
 *                           input override (input.set) until the
 *                           next VBlank.
 *   mlua_hook_*(...)        function hooks (stage C): from arm_hook_enter
 *                           on the baton holder (runtime/modding/mod_hooks.c).
 *
 * All Lua calls run on the respective baton holder (or, at startup, on
 * the main thread before the guest), never in parallel. Lua runs on the host
 * and does not run guest blocks; the virtual time (--deterministic) remains
 * unaffected.
 *
 * Errors in a script (including budget overruns) are logged with the mod name
 * and traceback; afterwards the runtime no longer calls any function of this mod,
 * the game continues to run. */
#ifndef LUA_HOST_H
#define LUA_HOST_H

#include <stdint.h>

#include "hid_ring.h"

/* Guest memory: checked (0 = address invalid, Lua error instead of a crash). */
typedef struct {
    void *ctx;
    int (*read)(void *ctx, uint32_t addr, int size, uint32_t *out);
    int (*write)(void *ctx, uint32_t addr, int size, uint32_t val);
} MluaMemOps;

/* Mouse in touchscreen pixels (0..319, 0..239 on the touchscreen; outside
 * also negative/larger). over_window = pointer over a game window.
 * top_x/top_y: the same position in pixels of the upper screen
 * (0..399, 0..239), inside_top = pointer above it. */
typedef struct {
    int over_window;
    int x, y;
    int inside_touch;
    int down;
    int top_x, top_y;
    int inside_top;
} MluaMouse;

enum { MLUA_CURSOR_ARROW = 0, MLUA_CURSOR_HIDDEN = 1, MLUA_CURSOR_CROSSHAIR = 2 };

/* Host side (window). Each pointer may be NULL (neutral: no mouse,
 * no key). key: -1 = unknown key name, otherwise 0/1. */
typedef struct {
    void (*mouse)(MluaMouse *out);
    int (*key)(const char *name);
    void (*set_cursor)(int mode);
} MluaHostOps;

/* input.set: fields that a mod overrides for the current VBlank. */
enum {
    MLUA_IN_A = 1u << 0, MLUA_IN_B = 1u << 1, MLUA_IN_X = 1u << 2, MLUA_IN_Y = 1u << 3,
    MLUA_IN_L = 1u << 4, MLUA_IN_R = 1u << 5, MLUA_IN_START = 1u << 6, MLUA_IN_SELECT = 1u << 7,
    MLUA_IN_UP = 1u << 8, MLUA_IN_DOWN = 1u << 9, MLUA_IN_LEFT = 1u << 10, MLUA_IN_RIGHT = 1u << 11,
    MLUA_IN_CIRCLE_X = 1u << 12, MLUA_IN_CIRCLE_Y = 1u << 13,
    MLUA_IN_TOUCH = 1u << 14, MLUA_IN_TOUCH_X = 1u << 15, MLUA_IN_TOUCH_Y = 1u << 16
};

typedef struct {
    uint32_t mask;
    HidRingInput v;
} MluaInputOverride;

static inline void mlua_apply_override(HidRingInput *in, const MluaInputOverride *ov) {
    uint32_t m = ov->mask;
    if (m == 0) return;
    if (m & MLUA_IN_A) in->a = ov->v.a;
    if (m & MLUA_IN_B) in->b = ov->v.b;
    if (m & MLUA_IN_X) in->x = ov->v.x;
    if (m & MLUA_IN_Y) in->y = ov->v.y;
    if (m & MLUA_IN_L) in->l = ov->v.l;
    if (m & MLUA_IN_R) in->r = ov->v.r;
    if (m & MLUA_IN_START) in->start = ov->v.start;
    if (m & MLUA_IN_SELECT) in->select = ov->v.select;
    if (m & MLUA_IN_UP) in->up = ov->v.up;
    if (m & MLUA_IN_DOWN) in->down = ov->v.down;
    if (m & MLUA_IN_LEFT) in->left = ov->v.left;
    if (m & MLUA_IN_RIGHT) in->right = ov->v.right;
    if (m & MLUA_IN_CIRCLE_X) in->circle_x = ov->v.circle_x;
    if (m & MLUA_IN_CIRCLE_Y) in->circle_y = ov->v.circle_y;
    if (m & MLUA_IN_TOUCH) in->touch_pressed = ov->v.touch_pressed;
    if (m & MLUA_IN_TOUCH_X) in->touch_x = ov->v.touch_x;
    if (m & MLUA_IN_TOUCH_Y) in->touch_y = ov->v.touch_y;
}

/* Function hooks (stage C). Values as ARM_HOOK_* (runtime/cpu/arm_hooks.h). */
enum { MLUA_HOOK_BEFORE = 1u, MLUA_HOOK_AFTER = 2u, MLUA_HOOK_REPLACE = 4u };

/* Binding to the hook table of the generated code (testable without guest).
 * find: 1 = function start (*idx), 0 = none (*prev = nearest before it),
 *       -1 = function start without translation (stub).
 * set_flags: hook kinds (MLUA_HOOK_*) of function idx; 0 = none. */
typedef struct {
    int (*find)(uint32_t addr, uint32_t *idx, uint32_t *prev);
    void (*set_flags)(uint32_t idx, uint32_t flags);
} MluaHookOps;

/* Set before mlua_init (hook.* in the main chunk); NULL = hook.* returns an error. */
void mlua_set_hook_ops(const MluaHookOps *ops);
/* Calls from arm_hook_enter (baton holder). regs = r0..r15 of the guest thread
 * (read/write), addr = function start (regs.pc in the hook).
 * mlua_hook_replace: 1 = a replace hook ran (body omitted), 0 = none
 * or error (body runs). entry = registers at entry (read-only). */
/* mlua_hook_wants: hook kinds (MLUA_HOOK_*) of function idx whose
 * condition (hook.*(addr, fn, when)) matches regs; pure C, no Lua.
 * 0 = the function runs as if without a hook. */
uint32_t mlua_hook_wants(uint32_t idx, const uint32_t regs[16]);
void mlua_hook_before(uint32_t idx, uint32_t addr, uint32_t regs[16]);
int mlua_hook_replace(uint32_t idx, uint32_t addr, uint32_t regs[16]);
void mlua_hook_after(uint32_t idx, uint32_t addr, uint32_t regs[16], const uint32_t entry[16]);

/* Returns the number of mods with main.lua (0 = Lua inactive). */
int mlua_init(const char *mods_dir, const MluaMemOps *mem);
int mlua_active(void);
void mlua_set_host_ops(const MluaHostOps *ops);
/* Instruction budget per call (main chunk, on_load, on_frame). */
void mlua_set_budget(uint64_t instructions);
/* base = input the game would see without mods; ov = override until
 * the next VBlank (mask 0 = none). */
void mlua_frame(uint32_t guest_frame, uint64_t guest_ns, const HidRingInput *base,
                MluaInputOverride *ov);
void mlua_shutdown(void);

#endif
