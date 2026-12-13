/* Test driver for runtime/modding/lua_host.c (tests/lua_host_test.py).
 *
 *   lua_host_selftest.exe <mods-folder> <vblanks> [budget]
 *
 * No guest: a wrong guest memory (0x1000 bytes from 0x00100000, content
 * i & 0xFF), fixed host states (mouse 12/34 on the touchscreen, F5 key
 * pressed) and a synthetic input per VBlank. Outputs "[test] ..."
 * are checked by the Python script. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lua_host.h"

#define FAKE_BASE 0x00100000u
#define FAKE_SIZE 0x1000u
static uint8_t g_fake[FAKE_SIZE];

static int fake_read(void *ctx, uint32_t addr, int size, uint32_t *out) {
    uint32_t v = 0;
    int i;
    (void)ctx;
    if (addr < FAKE_BASE || (uint64_t)addr + (uint64_t)size > FAKE_BASE + FAKE_SIZE) return 0;
    for (i = size - 1; i >= 0; i--) v = (v << 8) | g_fake[addr - FAKE_BASE + (uint32_t)i];
    *out = v;
    return 1;
}

static int fake_write(void *ctx, uint32_t addr, int size, uint32_t val) {
    int i;
    (void)ctx;
    if (addr < FAKE_BASE || (uint64_t)addr + (uint64_t)size > FAKE_BASE + FAKE_SIZE) return 0;
    for (i = 0; i < size; i++) g_fake[addr - FAKE_BASE + (uint32_t)i] = (uint8_t)(val >> (8 * i));
    return 1;
}

static void fake_mouse(MluaMouse *m) {
    m->over_window = 1;
    m->x = 12;
    m->y = 34;
    m->inside_touch = 1;
    m->top_x = 52;
    m->top_y = 274;
    m->inside_top = 0;
    m->down = 0;
}

static int fake_key(const char *name) {
    if (strcmp(name, "F5") == 0) return 1;
    if (strcmp(name, "A") == 0) return 0;
    return -1;
}

static void fake_cursor(int mode) {
    printf("[test] cursor=%d\n", mode);
}

/* Wrong function table for hook.*: 0x00100000 (idx 0), 0x00100100
 * (idx 1) translated, 0x00100201 stub without translation (idx 2). */
static const uint32_t FN_ADDR[3] = {0x00100000u, 0x00100100u, 0x00100201u};
static uint32_t g_flags[3];

static int fake_find(uint32_t addr, uint32_t *idx, uint32_t *prev) {
    int i;
    *prev = 0;
    for (i = 0; i < 3; i++) {
        if ((FN_ADDR[i] & ~1u) == (addr & ~1u)) {
            *idx = (uint32_t)i;
            return (FN_ADDR[i] & 1u) ? -1 : 1;
        }
        if ((FN_ADDR[i] & ~1u) < addr) *prev = FN_ADDR[i] & ~1u;
    }
    return 0;
}

static void fake_set_flags(uint32_t idx, uint32_t flags) {
    if (idx < 3) g_flags[idx] = flags;
    printf("[test] flags idx=%u f=%u\n", (unsigned)idx, (unsigned)flags);
}

/* Flow like arm_hook_enter (runtime/cpu/arm_hooks.c) with a wrong
 * body: idx 0 sets r0 = 7, idx 1 doubles r0. */
static void fake_call(uint32_t idx, uint32_t *r) {
    uint32_t entry[16], f = g_flags[idx] ? g_flags[idx] & mlua_hook_wants(idx, r) : 0;
    int replaced = 0;
    printf("[test] wants idx=%u f=%u\n", (unsigned)idx, (unsigned)f);
    if (f & MLUA_HOOK_BEFORE) mlua_hook_before(idx, FN_ADDR[idx], r);
    memcpy(entry, r, sizeof(entry));
    if ((f & MLUA_HOOK_REPLACE) && mlua_hook_replace(idx, FN_ADDR[idx], r)) replaced = 1;
    else if (idx == 0) r[0] = 7;
    else r[0] *= 2;
    if ((f & MLUA_HOOK_AFTER) && (g_flags[idx] & MLUA_HOOK_AFTER)) mlua_hook_after(idx, FN_ADDR[idx], r, entry);
    printf("[test] call idx=%u r0=%08X r1=%08X replaced=%d\n", (unsigned)idx, r[0], r[1], replaced);
}

int main(int argc, char **argv) {
    static const MluaMemOps mem = {NULL, fake_read, fake_write};
    static const MluaHookOps hops = {fake_find, fake_set_flags};
    MluaHostOps host = {fake_mouse, fake_key, fake_cursor};
    int n, f, i, hooks = argc > 4 && strcmp(argv[4], "hooks") == 0;
    uint32_t sum = 0;
    if (argc < 3) {
        printf("usage: %s <mods> <vblanks> [budget [hooks]]\n", argv[0]);
        return 2;
    }
    for (i = 0; i < (int)FAKE_SIZE; i++) g_fake[i] = (uint8_t)i;
    if (argc > 3) mlua_set_budget(strtoull(argv[3], NULL, 0));
    mlua_set_host_ops(&host);
    mlua_set_hook_ops(&hops);
    n = mlua_init(argv[1], &mem);
    printf("[test] init=%d active=%d\n", n, mlua_active());
    for (f = 0; f < atoi(argv[2]); f++) {
        HidRingInput base;
        MluaInputOverride ov;
        memset(&base, 0, sizeof(base));
        base.a = (uint32_t)(f & 1);
        base.touch_x = 100;
        mlua_frame((uint32_t)(f / 2), (uint64_t)f * 16666667ull, &base, &ov);
        mlua_apply_override(&base, &ov);
        printf("[test] vbl=%d mask=%05X a=%u b=%u start=%u touch=%d,%u,%u circle=%d,%d\n", f,
               (unsigned)ov.mask, base.a, base.b, base.start, base.touch_pressed, base.touch_x,
               base.touch_y, base.circle_x, base.circle_y);
        if (hooks) {
            uint32_t r[16];
            uint32_t k;
            for (k = 0; k < 2; k++) {
                memset(r, 0, sizeof(r));
                r[0] = (uint32_t)f;
                r[1] = 100;
                r[13] = 0x0FFFFF00u;
                r[14] = 0x00100050u;
                fake_call(k, r);
            }
        }
    }
    for (i = 0; i < (int)FAKE_SIZE; i++) sum = sum * 31u + g_fake[i];
    printf("[test] mem sum=%08X w0=%02X%02X%02X%02X\n", sum, g_fake[3], g_fake[2], g_fake[1], g_fake[0]);
    mlua_shutdown();
    if (hooks) printf("[test] flags-end %u %u %u\n", (unsigned)g_flags[0], (unsigned)g_flags[1], (unsigned)g_flags[2]);
    printf("[test] end\n");
    return 0;
}
