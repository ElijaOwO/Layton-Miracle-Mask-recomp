/* Lua mods (stage B, function hooks stage C), see lua_host.h.
 *
 * Sandbox: only base, string, table, math, utf8 and
 * coroutine are opened (third_party/lua, without io/os/debug/package). Removed from base:
 * dofile, loadfile, print (replaced per mod by log), warn; load accepts only
 * text chunks; require loads only .lua files from scripts/ of the same mod.
 * math.random is fixed-seeded (math.randomseed() without argument = 0), the
 * string hash seed is fixed (LUA_DEFINES in tools/build.py). Each mod has
 * its own environment (global variables separate, reads fall back to the
 * shared base).
 *
 * Limits: instruction budget per call via a count hook (an error that
 * pcall/xpcall/coroutine.resume cannot catch), memory limit in the
 * allocator. */
#include "lua_host.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "lauxlib.h"
#include "lua.h"
#include "lualib.h"

#define MLUA_MAX_MODS 64
#define MLUA_HOOK_STEP 1000
#define MLUA_MEM_LIMIT ((size_t)256 << 20)

typedef struct {
    char name[128];
    wchar_t *dir;
    int prio;
    int disabled;
    int env_ref;       /* environment table */
    int load_ref;      /* list of on_load functions */
    int frame_ref;     /* list of on_frame functions */
    int loaded_ref;    /* require cache */
} LMod;

/* Function hook (stage C): one entry per hook.before/after/replace call.
 * The condition (mask/val) is checked in C without Lua: if it does not match at entry,
 * the function runs as if without a hook (mlua_hook_wants). */
#define MLUA_HOOK_BUCKETS 256
typedef struct {
    uint32_t idx;
    uint8_t kind;      /* MLUA_HOOK_* */
    uint8_t mod;
    uint16_t mask;     /* bit r: condition regs[r] == val[r] (r0..r14) */
    uint32_t val[15];
    int fn_ref;
    int next;          /* index+1 of the next entry in the bucket, 0 = end */
} HookRec;

static struct {
    lua_State *L;
    LMod mods[MLUA_MAX_MODS];
    int nmods;
    int active;
    int phase_load;    /* 1 = main chunks running (on_load allowed) */
    const MluaMemOps *mem;
    MluaHostOps host;
    uint64_t budget;
    uint64_t used;
    int exhausted;
    size_t mem_used;
    /* State of the current VBlank */
    uint32_t frame;
    uint64_t time_ns;
    uint64_t vblanks;
    HidRingInput base;
    MluaInputOverride *ov;
    MluaInputOverride ov_none;
    /* Function hooks (stage C) */
    MluaHookOps hook;
    int regs_ref, entry_ref;        /* userdata regs / entry */
    uint32_t *cur_regs;             /* set only during a hook call */
    const uint32_t *cur_entry;
    uint32_t cur_addr;
    HookRec *recs;                  /* in registration order */
    int nrecs, caprecs;
    int head[MLUA_HOOK_BUCKETS], tail[MLUA_HOOK_BUCKETS];   /* index+1, 0 = empty */
} g;

/* ------------------------------------------------------------------ */
/* Memory and budget                                                 */

static void *l_alloc(void *ud, void *ptr, size_t osize, size_t nsize) {
    (void)ud;
    if (ptr == NULL) osize = 0;
    if (nsize == 0) {
        free(ptr);
        g.mem_used -= osize;
        return NULL;
    }
    if (nsize > osize && g.mem_used - osize + nsize > MLUA_MEM_LIMIT) return NULL;
    {
        void *p = realloc(ptr, nsize);
        if (p != NULL) g.mem_used = g.mem_used - osize + nsize;
        return p;
    }
}

static void count_hook(lua_State *L, lua_Debug *ar) {
    (void)ar;
    g.used += MLUA_HOOK_STEP;
    if (g.used > g.budget) {
        g.exhausted = 1;
        luaL_error(L, "instruction budget (%I) exceeded", (lua_Integer)g.budget);
    }
}

void mlua_set_budget(uint64_t instructions) {
    g.budget = instructions ? instructions : 1;
}

/* pcall/xpcall like lbaselib, but an exhausted budget is passed on. */
static int finish_pcall(lua_State *L, int status, lua_KContext extra) {
    if (status != LUA_OK && status != LUA_YIELD) {
        if (g.exhausted) return lua_error(L);
        lua_pushboolean(L, 0);
        lua_pushvalue(L, -2);
        return 2;
    }
    return lua_gettop(L) - (int)extra;
}

static int sb_pcall(lua_State *L) {
    int status;
    luaL_checkany(L, 1);
    lua_pushboolean(L, 1);
    lua_insert(L, 1);
    status = lua_pcallk(L, lua_gettop(L) - 2, LUA_MULTRET, 0, 0, finish_pcall);
    return finish_pcall(L, status, 0);
}

static int sb_xpcall(lua_State *L) {
    int status;
    int n = lua_gettop(L);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    lua_pushboolean(L, 1);
    lua_pushvalue(L, 1);
    lua_rotate(L, 3, 2);
    status = lua_pcallk(L, n - 2, LUA_MULTRET, 2, 2, finish_pcall);
    return finish_pcall(L, status, 2);
}

/* coroutine.resume catches errors; an exhausted budget is not. */
static int sb_resume(lua_State *L) {
    int n = lua_gettop(L);
    lua_pushvalue(L, lua_upvalueindex(1));
    lua_insert(L, 1);
    lua_call(L, n, LUA_MULTRET);
    if (g.exhausted) return luaL_error(L, "instruction budget (%I) exceeded", (lua_Integer)g.budget);
    return lua_gettop(L);
}

/* math.randomseed() without argument: fixed value instead of the clock. */
static int sb_randomseed(lua_State *L) {
    int n = lua_gettop(L);
    lua_pushvalue(L, lua_upvalueindex(1));
    if (n == 0) {
        lua_pushinteger(L, 0);
        n = 1;
    } else {
        lua_insert(L, 1);
    }
    lua_call(L, n, 2);
    return 2;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                              */

static LMod *cur_mod(lua_State *L) {
    int i = (int)lua_tointeger(L, lua_upvalueindex(1));
    return (i >= 0 && i < g.nmods) ? &g.mods[i] : &g.mods[0];
}

static void log_line(const char *mod, const char *text) {
    printf("[mod:%s] %s\n", mod, text);
    fflush(stdout);
}

/* log(...) / print(...): arguments converted with tostring, separated by spaces. */
static int api_log(lua_State *L) {
    LMod *m = cur_mod(L);
    int n = lua_gettop(L), i;
    luaL_Buffer b;
    luaL_buffinit(L, &b);
    for (i = 1; i <= n; i++) {
        size_t l;
        const char *s = luaL_tolstring(L, i, &l);
        if (i > 1) luaL_addchar(&b, ' ');
        luaL_addvalue(&b);
        (void)s;
    }
    luaL_pushresult(&b);
    log_line(m->name, lua_tostring(L, -1));
    return 0;
}

static wchar_t *widen(const char *s) {
    UINT cp = CP_UTF8;
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    wchar_t *w;
    if (n <= 0) {
        cp = CP_ACP;
        n = MultiByteToWideChar(cp, 0, s, -1, NULL, 0);
    }
    w = (wchar_t *)malloc(sizeof(wchar_t) * (size_t)(n > 0 ? n : 1));
    if (w == NULL) return NULL;
    if (n <= 0 || MultiByteToWideChar(cp, 0, s, -1, w, n) <= 0) w[0] = 0;
    return w;
}

/* read the whole file (NULL = missing). */
static char *read_file(const wchar_t *path, size_t *len) {
    FILE *f = _wfopen(path, L"rb");
    char *buf;
    long n;
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) n = 0;
    buf = (char *)malloc((size_t)n + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    *len = fread(buf, 1, (size_t)n, f);
    buf[*len] = 0;
    fclose(f);
    return buf;
}

/* load the chunk (text) and set the mod environment as the first upvalue. */
static int load_mod_chunk(lua_State *L, LMod *m, const char *buf, size_t len, const char *chunkname) {
    int st = luaL_loadbufferx(L, buf, len, chunkname, "t");
    if (st != LUA_OK) return st;
    lua_rawgeti(L, LUA_REGISTRYINDEX, m->env_ref);
    if (lua_setupvalue(L, -2, 1) == NULL) lua_pop(L, 1);
    return LUA_OK;
}

/* load(chunk [, name [, mode [, env]]]): only strings, only text. Without env
 * the environment of the mod applies. */
static int sb_load(lua_State *L) {
    size_t l;
    const char *s = luaL_checklstring(L, 1, &l);
    const char *name = luaL_optstring(L, 2, s);
    int has_env = !lua_isnone(L, 4);
    int st = luaL_loadbufferx(L, s, l, name, "t");
    if (st != LUA_OK) {
        luaL_pushfail(L);
        lua_insert(L, -2);
        return 2;
    }
    if (has_env) lua_pushvalue(L, 4);
    else lua_pushvalue(L, lua_upvalueindex(2));
    if (lua_setupvalue(L, -2, 1) == NULL) lua_pop(L, 1);
    return 1;
}

/* require("name") / require("folder.name"): scripts/<name>.lua of the same mod. */
static int sb_require(lua_State *L) {
    LMod *m = cur_mod(L);
    const char *name = luaL_checkstring(L, 1);
    size_t i, n = strlen(name);
    char rel[256], chunk[512];
    wchar_t *wrel, path[1024];
    char *buf;
    size_t len;
    if (n == 0 || n > 200 || name[0] == '.' || name[n - 1] == '.' || strstr(name, "..") != NULL)
        return luaL_error(L, "require: invalid module name '%s'", name);
    for (i = 0; i < n; i++) {
        char c = name[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '-' || c == '.'))
            return luaL_error(L, "require: invalid module name '%s'", name);
    }
    lua_rawgeti(L, LUA_REGISTRYINDEX, m->loaded_ref);
    if (lua_getfield(L, -1, name) != LUA_TNIL) return 1;
    lua_pop(L, 1);
    for (i = 0; i <= n; i++) rel[i] = name[i] == '.' ? '\\' : name[i];
    wrel = widen(rel);
    _snwprintf(path, 1024, L"%ls\\scripts\\%ls.lua", m->dir, wrel ? wrel : L"");
    path[1023] = 0;
    free(wrel);
    buf = read_file(path, &len);
    if (buf == NULL) return luaL_error(L, "require: module '%s' not found (scripts/%s.lua)", name, rel);
    snprintf(chunk, sizeof(chunk), "@%s/scripts/%s.lua", m->name, rel);
    if (load_mod_chunk(L, m, buf, len, chunk) != LUA_OK) {
        free(buf);
        return lua_error(L);
    }
    free(buf);
    lua_pushstring(L, name);
    lua_call(L, 1, 1);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        lua_pushboolean(L, 1);
    }
    lua_pushvalue(L, -1);
    lua_setfield(L, -3, name);
    return 1;
}

/* on_load(fn) / on_frame(fn): append to the mod's list. */
static int add_cb(lua_State *L, int ref) {
    luaL_checktype(L, 1, LUA_TFUNCTION);
    lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
    lua_pushvalue(L, 1);
    lua_rawseti(L, -2, (lua_Integer)lua_rawlen(L, -2) + 1);
    return 0;
}

static int api_on_load(lua_State *L) {
    LMod *m = cur_mod(L);
    if (!g.phase_load) return luaL_error(L, "on_load only allowed in the main chunk (main.lua)");
    return add_cb(L, m->load_ref);
}

static int api_on_frame(lua_State *L) {
    return add_cb(L, cur_mod(L)->frame_ref);
}

/* ------------------------------------------------------------------ */
/* mem.*                                                               */

/* Upvalues: size, kind (0 unsigned, 1 signed, 2 float). */
static uint32_t check_addr(lua_State *L, int size) {
    lua_Integer a = luaL_checkinteger(L, 1);
    if (a < 0 || a > 0xFFFFFFFFll || (uint64_t)a + (uint64_t)size > 0x100000000ull)
        luaL_error(L, "mem: address %I outside 0..0xFFFFFFFF", a);
    return (uint32_t)a;
}

/* lua_pushfstring does not know %08X: format the message beforehand. */
static int mem_fail(lua_State *L, const char *what, int size, uint32_t addr) {
    char msg[96];
    snprintf(msg, sizeof(msg), "mem: %s of %d bytes at 0x%08X invalid", what, size, (unsigned)addr);
    return luaL_error(L, "%s", msg);
}

static int api_mem_read(lua_State *L) {
    int size = (int)lua_tointeger(L, lua_upvalueindex(1));
    int kind = (int)lua_tointeger(L, lua_upvalueindex(2));
    uint32_t addr = check_addr(L, size), v = 0;
    if (g.mem == NULL || g.mem->read == NULL || !g.mem->read(g.mem->ctx, addr, size, &v))
        return mem_fail(L, "read", size, addr);
    if (kind == 2) {
        float f;
        memcpy(&f, &v, 4);
        lua_pushnumber(L, (lua_Number)f);
    } else if (kind == 1) {
        int64_t s = size == 1 ? (int8_t)v : size == 2 ? (int16_t)v : (int32_t)v;
        lua_pushinteger(L, (lua_Integer)s);
    } else {
        lua_pushinteger(L, (lua_Integer)v);
    }
    return 1;
}

static int api_mem_write(lua_State *L) {
    int size = (int)lua_tointeger(L, lua_upvalueindex(1));
    int kind = (int)lua_tointeger(L, lua_upvalueindex(2));
    uint32_t addr = check_addr(L, size), v;
    if (kind == 2) {
        float f = (float)luaL_checknumber(L, 2);
        memcpy(&v, &f, 4);
    } else {
        lua_Integer x = luaL_checkinteger(L, 2);
        v = (uint32_t)(uint64_t)x;
        if (size == 1) v &= 0xFFu;
        else if (size == 2) v &= 0xFFFFu;
    }
    if (g.mem == NULL || g.mem->write == NULL || !g.mem->write(g.mem->ctx, addr, size, v))
        return mem_fail(L, "write", size, addr);
    return 0;
}

/* ------------------------------------------------------------------ */
/* input.*                                                             */

typedef struct {
    const char *name;
    uint32_t bit;
    int kind;            /* 0 key, 1 circle, 2 touch coordinate */
    size_t off;
    int lo, hi;
} InField;

#define OFF(f) offsetof(HidRingInput, f)
static const InField IN_FIELDS[] = {
    {"a", MLUA_IN_A, 0, OFF(a), 0, 1}, {"b", MLUA_IN_B, 0, OFF(b), 0, 1},
    {"x", MLUA_IN_X, 0, OFF(x), 0, 1}, {"y", MLUA_IN_Y, 0, OFF(y), 0, 1},
    {"l", MLUA_IN_L, 0, OFF(l), 0, 1}, {"r", MLUA_IN_R, 0, OFF(r), 0, 1},
    {"start", MLUA_IN_START, 0, OFF(start), 0, 1}, {"select", MLUA_IN_SELECT, 0, OFF(select), 0, 1},
    {"up", MLUA_IN_UP, 0, OFF(up), 0, 1}, {"down", MLUA_IN_DOWN, 0, OFF(down), 0, 1},
    {"left", MLUA_IN_LEFT, 0, OFF(left), 0, 1}, {"right", MLUA_IN_RIGHT, 0, OFF(right), 0, 1},
    {"circle_x", MLUA_IN_CIRCLE_X, 1, OFF(circle_x), -0x9C, 0x9C},
    {"circle_y", MLUA_IN_CIRCLE_Y, 1, OFF(circle_y), -0x9C, 0x9C},
    {"touch", MLUA_IN_TOUCH, 3, OFF(touch_pressed), 0, 1},
    {"touch_x", MLUA_IN_TOUCH_X, 2, OFF(touch_x), 0, 319},
    {"touch_y", MLUA_IN_TOUCH_Y, 2, OFF(touch_y), 0, 239},
};
#undef OFF
#define N_IN_FIELDS (sizeof(IN_FIELDS) / sizeof(IN_FIELDS[0]))

static int field_get(const HidRingInput *in, const InField *f) {
    const char *p = (const char *)in + f->off;
    switch (f->kind) {
        case 0: return *(const uint32_t *)p != 0;
        case 1: return *(const int16_t *)p;
        case 2: return *(const uint16_t *)p;
        default: return *(const int *)p != 0;
    }
}

static void field_set(HidRingInput *in, const InField *f, int v) {
    char *p = (char *)in + f->off;
    switch (f->kind) {
        case 0: *(uint32_t *)p = (uint32_t)(v != 0); break;
        case 1: *(int16_t *)p = (int16_t)v; break;
        case 2: *(uint16_t *)p = (uint16_t)v; break;
        default: *(int *)p = v != 0; break;
    }
}

static int api_input_get(lua_State *L) {
    HidRingInput in = g.base;
    size_t i;
    mlua_apply_override(&in, g.ov);
    lua_createtable(L, 0, (int)N_IN_FIELDS);
    for (i = 0; i < N_IN_FIELDS; i++) {
        const InField *f = &IN_FIELDS[i];
        int v = field_get(&in, f);
        if (f->kind == 0 || f->kind == 3) lua_pushboolean(L, v);
        else lua_pushinteger(L, v);
        lua_setfield(L, -2, f->name);
    }
    return 1;
}

/* input.set{a=true, touch=true, touch_x=160, ...}: only for this VBlank. */
static int api_input_set(lua_State *L) {
    MluaInputOverride tmp = *g.ov;
    if (g.ov == &g.ov_none) return luaL_error(L, "input.set only in on_frame");
    luaL_checktype(L, 1, LUA_TTABLE);
    lua_pushnil(L);
    while (lua_next(L, 1) != 0) {
        const char *k = lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : NULL;
        const InField *f = NULL;
        size_t i;
        int v;
        for (i = 0; k != NULL && i < N_IN_FIELDS; i++)
            if (strcmp(k, IN_FIELDS[i].name) == 0) f = &IN_FIELDS[i];
        if (f == NULL) return luaL_error(L, "input.set: unknown field '%s'", k ? k : "?");
        if (f->kind == 0 || f->kind == 3) {
            if (!lua_isboolean(L, -1)) return luaL_error(L, "input.set: '%s' expects true/false", f->name);
            v = lua_toboolean(L, -1);
        } else {
            lua_Integer x;
            if (!lua_isinteger(L, -1)) return luaL_error(L, "input.set: '%s' expects an integer", f->name);
            x = lua_tointeger(L, -1);
            v = x < f->lo ? f->lo : x > f->hi ? f->hi : (int)x;
        }
        field_set(&tmp.v, f, v);
        tmp.mask |= f->bit;
        lua_pop(L, 1);
    }
    *g.ov = tmp;
    return 0;
}

/* ------------------------------------------------------------------ */
/* host.*, guest.*                                                     */

static int api_host_mouse(lua_State *L) {
    MluaMouse mm;
    memset(&mm, 0, sizeof(mm));
    mm.x = mm.y = mm.top_x = mm.top_y = -1;
    if (g.host.mouse != NULL) g.host.mouse(&mm);
    lua_createtable(L, 0, 8);
    lua_pushinteger(L, mm.x);
    lua_setfield(L, -2, "x");
    lua_pushinteger(L, mm.y);
    lua_setfield(L, -2, "y");
    lua_pushboolean(L, mm.inside_touch);
    lua_setfield(L, -2, "inside_touch");
    lua_pushboolean(L, mm.down);
    lua_setfield(L, -2, "down");
    lua_pushboolean(L, mm.over_window);
    lua_setfield(L, -2, "over_window");
    lua_pushinteger(L, mm.top_x);
    lua_setfield(L, -2, "top_x");
    lua_pushinteger(L, mm.top_y);
    lua_setfield(L, -2, "top_y");
    lua_pushboolean(L, mm.inside_top);
    lua_setfield(L, -2, "inside_top");
    return 1;
}

static int api_host_key(lua_State *L) {
    const char *name = luaL_checkstring(L, 1);
    int v = 0;
    if (g.host.key != NULL) {
        v = g.host.key(name);
        if (v < 0) return luaL_error(L, "host.key: unknown key '%s'", name);
    }
    lua_pushboolean(L, v > 0);
    return 1;
}

static int api_host_set_cursor(lua_State *L) {
    static const char *const modes[] = {"arrow", "hidden", "crosshair", NULL};
    int m = luaL_checkoption(L, 1, NULL, modes);
    if (g.host.set_cursor != NULL) g.host.set_cursor(m);
    return 0;
}

static int api_guest_frame(lua_State *L) {
    lua_pushinteger(L, (lua_Integer)g.frame);
    return 1;
}

static int api_guest_time_ns(lua_State *L) {
    lua_pushinteger(L, (lua_Integer)g.time_ns);
    return 1;
}

static int api_guest_vblank(lua_State *L) {
    lua_pushinteger(L, (lua_Integer)g.vblanks);
    return 1;
}

/* ------------------------------------------------------------------ */
/* regs / entry (function hooks)                                      */

/* "r0".."r15", "sp", "lr", "pc" -> 0..15, otherwise -1. */
static int reg_index_of(const char *k) {
    if (strcmp(k, "sp") == 0) return 13;
    if (strcmp(k, "lr") == 0) return 14;
    if (strcmp(k, "pc") == 0) return 15;
    if (k[0] == 'r' && k[1] >= '0' && k[1] <= '9') {
        if (k[2] == 0) return k[1] - '0';
        if (k[1] == '1' && k[2] >= '0' && k[2] <= '5' && k[3] == 0) return 10 + (k[2] - '0');
    }
    return -1;
}

/* Upvalue 1: 0 = regs (read/write), 1 = entry (read only). */
static int regs_index(lua_State *L) {
    int is_entry = (int)lua_tointeger(L, lua_upvalueindex(1));
    const uint32_t *r = is_entry ? g.cur_entry : g.cur_regs;
    const char *k = lua_type(L, 2) == LUA_TSTRING ? lua_tostring(L, 2) : "?";
    int i = reg_index_of(k);
    if (r == NULL) return luaL_error(L, "%s only valid inside a hook", is_entry ? "entry" : "regs");
    if (i < 0) return luaL_error(L, "regs: unknown register '%s' (r0..r15, sp, lr, pc)", k);
    lua_pushinteger(L, (lua_Integer)(i == 15 ? g.cur_addr : r[i]));
    return 1;
}

static int regs_newindex(lua_State *L) {
    int is_entry = (int)lua_tointeger(L, lua_upvalueindex(1));
    const char *k = lua_type(L, 2) == LUA_TSTRING ? lua_tostring(L, 2) : "?";
    int i = reg_index_of(k);
    lua_Integer v;
    if (is_entry) return luaL_error(L, "entry is read-only");
    if (g.cur_regs == NULL) return luaL_error(L, "regs only valid inside a hook");
    if (i < 0) return luaL_error(L, "regs: unknown register '%s' (r0..r15, sp, lr, pc)", k);
    if (i == 15) return luaL_error(L, "regs.pc/r15 is not writable");
    v = luaL_checkinteger(L, 3);
    g.cur_regs[i] = (uint32_t)(uint64_t)v;
    return 0;
}

static int api_hook_add(lua_State *L);

/* ------------------------------------------------------------------ */
/* VM setup                                                       */

static void set_fn(lua_State *L, const char *name, lua_CFunction f) {
    lua_pushcfunction(L, f);
    lua_setfield(L, -2, name);
}

static void build_api(lua_State *L) {
    static const struct { const char *name; int size, kind; } rd[] = {
        {"read_u8", 1, 0}, {"read_u16", 2, 0}, {"read_u32", 4, 0},
        {"read_s8", 1, 1}, {"read_s16", 2, 1}, {"read_s32", 4, 1}, {"read_f32", 4, 2},
    };
    static const struct { const char *name; int size, kind; } wr[] = {
        {"write_u8", 1, 0}, {"write_u16", 2, 0}, {"write_u32", 4, 0}, {"write_f32", 4, 2},
    };
    size_t i;
    lua_newtable(L);
    for (i = 0; i < sizeof(rd) / sizeof(rd[0]); i++) {
        lua_pushinteger(L, rd[i].size);
        lua_pushinteger(L, rd[i].kind);
        lua_pushcclosure(L, api_mem_read, 2);
        lua_setfield(L, -2, rd[i].name);
    }
    for (i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        lua_pushinteger(L, wr[i].size);
        lua_pushinteger(L, wr[i].kind);
        lua_pushcclosure(L, api_mem_write, 2);
        lua_setfield(L, -2, wr[i].name);
    }
    lua_setglobal(L, "mem");

    lua_newtable(L);
    set_fn(L, "get", api_input_get);
    set_fn(L, "set", api_input_set);
    lua_setglobal(L, "input");

    lua_newtable(L);
    set_fn(L, "mouse", api_host_mouse);
    set_fn(L, "key", api_host_key);
    set_fn(L, "set_cursor", api_host_set_cursor);
    lua_setglobal(L, "host");

    lua_newtable(L);
    set_fn(L, "frame", api_guest_frame);
    set_fn(L, "time_ns", api_guest_time_ns);
    set_fn(L, "vblank", api_guest_vblank);
    lua_setglobal(L, "guest");
}

static void build_sandbox(lua_State *L) {
    static const char *const drop[] = {"dofile", "loadfile", "load", "print", "warn", "require", NULL};
    int i;
    luaL_requiref(L, LUA_GNAME, luaopen_base, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_STRLIBNAME, luaopen_string, 1);
    lua_pushnil(L);
    lua_setfield(L, -2, "dump");          /* binary chunks are blocked anyway */
    lua_pop(L, 1);
    luaL_requiref(L, LUA_TABLIBNAME, luaopen_table, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_UTF8LIBNAME, luaopen_utf8, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_COLIBNAME, luaopen_coroutine, 1);
    lua_getfield(L, -1, "resume");
    lua_pushcclosure(L, sb_resume, 1);
    lua_setfield(L, -2, "resume");
    lua_pop(L, 1);
    luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math, 1);
    lua_getfield(L, -1, "randomseed");
    lua_pushvalue(L, -1);
    lua_pushinteger(L, 0);
    lua_call(L, 1, 0);                    /* fixed seed instead of the clock */
    lua_pushcclosure(L, sb_randomseed, 1);
    lua_setfield(L, -2, "randomseed");
    lua_pop(L, 1);

    lua_pushglobaltable(L);
    for (i = 0; drop[i] != NULL; i++) {
        lua_pushnil(L);
        lua_setfield(L, -2, drop[i]);
    }
    set_fn(L, "pcall", sb_pcall);
    set_fn(L, "xpcall", sb_xpcall);
    lua_pop(L, 1);
    build_api(L);

    /* regs / entry: one userdata each for all hooks; what is always read is the
     * register set of the hook that is currently running. */
    for (i = 0; i < 2; i++) {
        lua_newuserdatauv(L, 0, 0);
        lua_createtable(L, 0, 4);
        lua_pushinteger(L, i);
        lua_pushcclosure(L, regs_index, 1);
        lua_setfield(L, -2, "__index");
        lua_pushinteger(L, i);
        lua_pushcclosure(L, regs_newindex, 1);
        lua_setfield(L, -2, "__newindex");
        lua_pushstring(L, i ? "entry" : "regs");
        lua_setfield(L, -2, "__name");
        lua_pushboolean(L, 0);
        lua_setfield(L, -2, "__metatable");
        lua_setmetatable(L, -2);
        if (i == 0) g.regs_ref = luaL_ref(L, LUA_REGISTRYINDEX);
        else g.entry_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    }
}

/* Own environment per mod: global variables of the mod, reads fall back to the
 * shared base. */
static void build_env(lua_State *L, int idx) {
    LMod *m = &g.mods[idx];
    lua_newtable(L);                       /* env */
    lua_newtable(L);                       /* metatable */
    lua_pushglobaltable(L);
    lua_setfield(L, -2, "__index");
    lua_setmetatable(L, -2);
    lua_pushvalue(L, -1);
    lua_setfield(L, -2, "_G");

#define CLOSURE(name, fn)                     \
    lua_pushinteger(L, idx);                  \
    lua_pushcclosure(L, fn, 1);               \
    lua_setfield(L, -2, name)
    CLOSURE("log", api_log);
    CLOSURE("print", api_log);
    CLOSURE("on_load", api_on_load);
    CLOSURE("on_frame", api_on_frame);
    CLOSURE("require", sb_require);
#undef CLOSURE
    lua_pushinteger(L, idx);
    lua_pushvalue(L, -2);                  /* env as the default environment */
    lua_pushcclosure(L, sb_load, 2);
    lua_setfield(L, -2, "load");

    /* hook = {before, after, replace} (stage C) */
    {
        static const struct { const char *name; int kind; } hk[] = {
            {"before", MLUA_HOOK_BEFORE}, {"after", MLUA_HOOK_AFTER}, {"replace", MLUA_HOOK_REPLACE},
        };
        int k;
        lua_createtable(L, 0, 3);
        for (k = 0; k < 3; k++) {
            lua_pushinteger(L, idx);
            lua_pushinteger(L, hk[k].kind);
            lua_pushcclosure(L, api_hook_add, 2);
            lua_setfield(L, -2, hk[k].name);
        }
        lua_setfield(L, -2, "hook");
    }

    /* mod = {name, priority, on_load, on_frame} */
    lua_newtable(L);
    lua_pushstring(L, m->name);
    lua_setfield(L, -2, "name");
    lua_pushinteger(L, m->prio);
    lua_setfield(L, -2, "priority");
    lua_getfield(L, -2, "on_load");
    lua_setfield(L, -2, "on_load");
    lua_getfield(L, -2, "on_frame");
    lua_setfield(L, -2, "on_frame");
    lua_setfield(L, -2, "mod");

    m->env_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_newtable(L);
    m->load_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_newtable(L);
    m->frame_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_newtable(L);
    m->loaded_ref = luaL_ref(L, LUA_REGISTRYINDEX);
}

static int msgh(lua_State *L) {
    const char *msg = lua_tostring(L, 1);
    if (msg == NULL) msg = luaL_tolstring(L, 1, NULL);
    luaL_traceback(L, L, msg, 1);
    return 1;
}

static void hook_update(uint32_t idx);

/* Re-evaluate all functions on which the mod has set hooks (after
 * deactivating or on shutdown). */
static void hook_update_mod(LMod *m) {
    int k, mi = (int)(m - g.mods);
    if (g.L == NULL) return;
    for (k = 0; k < g.nrecs; k++)
        if (g.recs[k].mod == mi) hook_update(g.recs[k].idx);
}

static void disable_mod(LMod *m) {
    m->disabled = 1;
    log_line(m->name, "disabled (no further calls, the game keeps running)");
    hook_update_mod(m);
}

/* Function + nargs arguments lie on top; call protected with budget.
 * 1 = ok (nres results are on top), 0 = error (logged, mod
 * deactivated, nothing on top). */
static int call_mod_n(LMod *m, int nargs, int nres) {
    lua_State *L = g.L;
    int base = lua_gettop(L) - nargs;
    int st;
    lua_pushcfunction(L, msgh);
    lua_insert(L, base);
    g.used = 0;
    g.exhausted = 0;
    st = lua_pcall(L, nargs, nres, base);
    lua_remove(L, base);
    g.exhausted = 0;
    if (st != LUA_OK) {
        const char *e = lua_tostring(L, -1);
        printf("[mod:%s] error: %s\n", m->name, e ? e : "(no text)");
        lua_pop(L, 1);
        disable_mod(m);
        return 0;
    }
    return 1;
}

static int call_mod(LMod *m, int nargs) {
    return call_mod_n(m, nargs, 0);
}

/* Call all functions of a list (registry reference) of the mod. */
static void run_list(LMod *m, int ref, int with_frame) {
    lua_State *L = g.L;
    lua_Integer i, n;
    if (m->disabled) return;
    lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
    n = (lua_Integer)lua_rawlen(L, -1);
    for (i = 1; i <= n && !m->disabled; i++) {
        lua_rawgeti(L, -1, i);
        if (with_frame) lua_pushinteger(L, (lua_Integer)g.frame);
        if (!call_mod(m, with_frame ? 1 : 0)) break;
        n = (lua_Integer)lua_rawlen(L, -1);    /* on_frame may append more */
    }
    lua_pop(L, 1);
}

/* ------------------------------------------------------------------ */
/* Function hooks (stage C)                                           */

static int hook_match(const HookRec *h, const uint32_t *regs) {
    uint32_t m = h->mask;
    int r;
    for (r = 0; m != 0; r++, m >>= 1)
        if ((m & 1u) && regs[r] != h->val[r]) return 0;
    return 1;
}

#define FOR_HOOKS(k, idx) \
    for (k = g.head[(idx) % MLUA_HOOK_BUCKETS]; k != 0; k = g.recs[k - 1].next)

static uint32_t hook_flags_of(uint32_t idx) {
    uint32_t f = 0;
    int k;
    FOR_HOOKS(k, idx) {
        const HookRec *h = &g.recs[k - 1];
        if (h->idx == idx && !g.mods[h->mod].disabled) f |= h->kind;
    }
    return f;
}

uint32_t mlua_hook_wants(uint32_t idx, const uint32_t regs[16]) {
    uint32_t f = 0;
    int k;
    if (g.L == NULL) return 0;
    FOR_HOOKS(k, idx) {
        const HookRec *h = &g.recs[k - 1];
        if (h->idx == idx && !g.mods[h->mod].disabled && hook_match(h, regs)) f |= h->kind;
    }
    return f;
}

static void hook_update(uint32_t idx) {
    if (g.hook.set_flags != NULL) g.hook.set_flags(idx, g.L != NULL ? hook_flags_of(idx) : 0);
}

/* hook.before/after/replace(addr, fn [, when]). Upvalues: mod index, kind.
 * when = {r0 = .., ..., r12 = .., sp = .., lr = ..}: hook only if the
 * registers have these values at entry (checked in C, without Lua). */
static int api_hook_add(lua_State *L) {
    static const char *const kname[] = {"", "before", "after", "", "replace"};
    LMod *m = cur_mod(L);
    int mi = (int)(m - g.mods);
    int kind = (int)lua_tointeger(L, lua_upvalueindex(2));
    lua_Integer a = luaL_checkinteger(L, 1);
    uint32_t idx = 0, prev = 0, val[15];
    uint16_t mask = 0;
    int r, k, b;
    HookRec *h;
    char msg[256];
    luaL_checktype(L, 2, LUA_TFUNCTION);
    memset(val, 0, sizeof(val));
    if (!lua_isnoneornil(L, 3)) {
        luaL_checktype(L, 3, LUA_TTABLE);
        lua_pushnil(L);
        while (lua_next(L, 3) != 0) {
            int ri = lua_type(L, -2) == LUA_TSTRING ? reg_index_of(lua_tostring(L, -2)) : -1;
            lua_Integer v;
            if (ri < 0 || ri > 14)
                return luaL_error(L, "hook.%s: condition: key must be r0..r14, sp or lr", kname[kind]);
            if (!lua_isinteger(L, -1))
                return luaL_error(L, "hook.%s: condition %s: value must be an integer", kname[kind],
                                  lua_tostring(L, -2));
            v = lua_tointeger(L, -1);
            if (v < 0 || v > 0xFFFFFFFFll)
                return luaL_error(L, "hook.%s: condition %s: value outside 0..0xFFFFFFFF", kname[kind],
                                  lua_tostring(L, -2));
            mask |= (uint16_t)(1u << ri);
            val[ri] = (uint32_t)v;
            lua_pop(L, 1);
        }
    }
    if (a < 0 || a > 0xFFFFFFFFll) return luaL_error(L, "hook.%s: address %I outside 0..0xFFFFFFFF", kname[kind], a);
    if (g.hook.find == NULL) return luaL_error(L, "hook.%s: function hooks not available", kname[kind]);
    r = g.hook.find((uint32_t)a, &idx, &prev);
    if (r == 0) {
        if (prev != 0)
            snprintf(msg, sizeof(msg),
                     "hook.%s: 0x%08X is not a function start (nearest before: 0x%08X, +0x%X). "
                     "Hooks only work on the start of a function (fn_XXXXXXXX in the generated code)",
                     kname[kind], (unsigned)a, (unsigned)prev, (unsigned)((uint32_t)a - prev));
        else
            snprintf(msg, sizeof(msg), "hook.%s: 0x%08X is not a function start (before the first function)",
                     kname[kind], (unsigned)a);
        return luaL_error(L, "%s", msg);
    }
    if (r < 0) {
        snprintf(msg, sizeof(msg), "hook.%s: 0x%08X is a function entry without translation (stub), no hook possible",
                 kname[kind], (unsigned)a);
        return luaL_error(L, "%s", msg);
    }
    if (kind == MLUA_HOOK_REPLACE) {
        int logged[MLUA_MAX_MODS] = {0};
        FOR_HOOKS(k, idx) {
            const HookRec *o = &g.recs[k - 1];
            if (o->idx != idx || o->kind != MLUA_HOOK_REPLACE || o->mod == mi ||
                g.mods[o->mod].disabled || logged[o->mod])
                continue;
            logged[o->mod] = 1;
            printf("[mods] conflict: hook.replace 0x%08X in %s and %s, %s wins (higher priority)\n",
                   (unsigned)a, g.mods[o->mod].name, m->name, (o->mod > mi ? g.mods[o->mod].name : m->name));
        }
    }
    if (g.nrecs == g.caprecs) {
        int cap = g.caprecs ? g.caprecs * 2 : 32;
        HookRec *n = (HookRec *)realloc(g.recs, (size_t)cap * sizeof(HookRec));
        if (n == NULL) return luaL_error(L, "hook.%s: out of memory", kname[kind]);
        g.recs = n;
        g.caprecs = cap;
    }
    lua_pushvalue(L, 2);
    h = &g.recs[g.nrecs];
    memset(h, 0, sizeof(*h));
    h->idx = idx;
    h->kind = (uint8_t)kind;
    h->mod = (uint8_t)mi;
    h->mask = mask;
    memcpy(h->val, val, sizeof(val));
    h->fn_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    g.nrecs++;
    b = (int)(idx % MLUA_HOOK_BUCKETS);
    if (g.tail[b] != 0) g.recs[g.tail[b] - 1].next = g.nrecs;
    else g.head[b] = g.nrecs;
    g.tail[b] = g.nrecs;
    hook_update(idx);
    return 0;
}

void mlua_set_hook_ops(const MluaHookOps *ops) {
    if (ops != NULL) g.hook = *ops;
    else memset(&g.hook, 0, sizeof(g.hook));
}

/* Call before/after hooks of all mods in mod order (each mod in
 * registration order); check the condition against match. */
static void run_hooks(uint32_t idx, uint32_t kind, const uint32_t *match, int with_entry) {
    lua_State *L = g.L;
    int i, k, n0 = g.nrecs;     /* hooks set during the run only take effect at the next call */
    for (i = 0; i < g.nmods; i++) {
        LMod *m = &g.mods[i];
        FOR_HOOKS(k, idx) {
            HookRec h;
            if (m->disabled) break;
            if (k > n0) break;              /* chain is ordered by registration */
            h = g.recs[k - 1];              /* copy: a hook may create more (realloc) */
            if (h.idx != idx || h.mod != i || h.kind != kind || !hook_match(&h, match)) continue;
            lua_rawgeti(L, LUA_REGISTRYINDEX, h.fn_ref);
            lua_rawgeti(L, LUA_REGISTRYINDEX, g.regs_ref);
            if (with_entry) lua_rawgeti(L, LUA_REGISTRYINDEX, g.entry_ref);
            if (!call_mod(m, with_entry ? 2 : 1)) break;
        }
    }
}

void mlua_hook_before(uint32_t idx, uint32_t addr, uint32_t regs[16]) {
    int top;
    if (g.L == NULL) return;
    top = lua_gettop(g.L);
    g.cur_regs = regs;
    g.cur_entry = NULL;
    g.cur_addr = addr;
    run_hooks(idx, MLUA_HOOK_BEFORE, regs, 0);
    g.cur_regs = NULL;
    lua_settop(g.L, top);
}

void mlua_hook_after(uint32_t idx, uint32_t addr, uint32_t regs[16], const uint32_t entry[16]) {
    int top;
    if (g.L == NULL) return;
    top = lua_gettop(g.L);
    g.cur_regs = regs;
    g.cur_entry = entry;
    g.cur_addr = addr;
    run_hooks(idx, MLUA_HOOK_AFTER, entry, 1);
    g.cur_regs = NULL;
    g.cur_entry = NULL;
    lua_settop(g.L, top);
}

/* Return value of a replace hook to regs[ri]: nil = unchanged,
 * integer (masked to 32 bits), true/false = 1/0. 0 = invalid type. */
static int replace_result(lua_State *L, int i, uint32_t *regs, int ri) {
    switch (lua_type(L, i)) {
        case LUA_TNIL: return 1;
        case LUA_TBOOLEAN: regs[ri] = (uint32_t)lua_toboolean(L, i); return 1;
        case LUA_TNUMBER:
            if (!lua_isinteger(L, i)) {
                lua_Integer v;
                if (!lua_numbertointeger(lua_tonumber(L, i), &v)) return 0;
                regs[ri] = (uint32_t)(uint64_t)v;
                return 1;
            }
            regs[ri] = (uint32_t)(uint64_t)lua_tointeger(L, i);
            return 1;
        default: return 0;
    }
}

int mlua_hook_replace(uint32_t idx, uint32_t addr, uint32_t regs[16]) {
    lua_State *L = g.L;
    LMod *win = NULL;
    int i, k, top, done = 0, fn_ref = 0;
    if (L == NULL) return 0;
    top = lua_gettop(L);
    /* highest priority = last mod in order wins, in the mod the
     * most recently set matching replace hook */
    for (i = g.nmods - 1; i >= 0 && win == NULL; i--) {
        if (g.mods[i].disabled) continue;
        FOR_HOOKS(k, idx) {
            const HookRec *h = &g.recs[k - 1];
            if (h->idx == idx && h->mod == i && h->kind == MLUA_HOOK_REPLACE && hook_match(h, regs)) {
                win = &g.mods[i];
                fn_ref = h->fn_ref;
            }
        }
    }
    if (win == NULL) return 0;
    g.cur_regs = regs;
    g.cur_entry = NULL;
    g.cur_addr = addr;
    lua_rawgeti(L, LUA_REGISTRYINDEX, fn_ref);
    lua_rawgeti(L, LUA_REGISTRYINDEX, g.regs_ref);
    if (call_mod_n(win, 1, 2)) {
        uint32_t r0 = regs[0], r1 = regs[1];
        if (replace_result(L, -2, regs, 0) && replace_result(L, -1, regs, 1)) {
            done = 1;
        } else {
            regs[0] = r0;
            regs[1] = r1;
            printf("[mod:%s] error: hook.replace 0x%08X: return value must be nil, integer or boolean\n",
                   win->name, (unsigned)addr);
            disable_mod(win);
        }
    }
    g.cur_regs = NULL;
    lua_settop(L, top);
    return done;
}

/* ------------------------------------------------------------------ */
/* Finding mods (like romfs_overlay.c: folders, priority from mod.ini)     */

static void read_mod_ini(LMod *m) {
    wchar_t p[1024];
    char line[512];
    FILE *f;
    _snwprintf(p, 1024, L"%ls\\mod.ini", m->dir);
    p[1023] = 0;
    f = _wfopen(p, L"rb");
    if (f == NULL) return;
    while (fgets(line, sizeof(line), f)) {
        char *k = line, *v, *e;
        while (*k == ' ' || *k == '\t') k++;
        if (*k == '#' || *k == ';' || *k == '[') continue;
        v = strchr(k, '=');
        if (v == NULL) continue;
        *v++ = 0;
        for (e = v + strlen(v); e > v && (e[-1] == '\r' || e[-1] == '\n' || e[-1] == ' ' || e[-1] == '\t');) *--e = 0;
        while (*v == ' ' || *v == '\t') v++;
        for (e = k + strlen(k); e > k && (e[-1] == ' ' || e[-1] == '\t');) *--e = 0;
        if (_stricmp(k, "priority") == 0) m->prio = atoi(v);
    }
    fclose(f);
}

static int mod_cmp(const void *a, const void *b) {
    const LMod *x = (const LMod *)a, *y = (const LMod *)b;
    if (x->prio != y->prio) return x->prio < y->prio ? -1 : 1;
    return wcscmp(x->dir, y->dir);
}

static void find_mods(const char *mods_dir) {
    wchar_t *wdir = widen(mods_dir), pat[1024];
    WIN32_FIND_DATAW fd;
    HANDLE h;
    if (wdir == NULL) return;
    _snwprintf(pat, 1024, L"%ls\\*", wdir);
    pat[1023] = 0;
    h = FindFirstFileW(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            wchar_t p[1024];
            LMod *m;
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            _snwprintf(p, 1024, L"%ls\\%ls\\scripts\\main.lua", wdir, fd.cFileName);
            p[1023] = 0;
            if (GetFileAttributesW(p) == INVALID_FILE_ATTRIBUTES) continue;
            if (g.nmods == MLUA_MAX_MODS) {
                printf("[mods] more than %d Lua mods, rest ignored\n", MLUA_MAX_MODS);
                break;
            }
            m = &g.mods[g.nmods++];
            memset(m, 0, sizeof(*m));
            _snwprintf(p, 1024, L"%ls\\%ls", wdir, fd.cFileName);
            p[1023] = 0;
            m->dir = _wcsdup(p);
            WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, m->name, (int)sizeof(m->name) - 1, NULL, NULL);
            read_mod_ini(m);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    free(wdir);
    qsort(g.mods, (size_t)g.nmods, sizeof(LMod), mod_cmp);
}

/* ------------------------------------------------------------------ */
/* Interface                                                       */

int mlua_init(const char *mods_dir, const MluaMemOps *mem) {
    int i;
    mlua_shutdown();
    if (g.budget == 0) g.budget = 50000000ull;
    g.mem = mem;
    g.ov = &g.ov_none;
    find_mods(mods_dir);
    if (g.nmods == 0) return 0;
    g.L = lua_newstate(l_alloc, NULL);
    if (g.L == NULL) {
        printf("[mods] could not create Lua VM\n");
        return 0;
    }
    lua_sethook(g.L, count_hook, LUA_MASKCOUNT, MLUA_HOOK_STEP);
    build_sandbox(g.L);
    printf("[mods] Lua: %d mod(s) with scripts/main.lua\n", g.nmods);
    g.phase_load = 1;
    for (i = 0; i < g.nmods; i++) {
        LMod *m = &g.mods[i];
        wchar_t p[1024];
        char *buf, chunk[200];
        size_t len = 0;
        build_env(g.L, i);
        printf("[mods]   Lua %s (priority %d)\n", m->name, m->prio);
        _snwprintf(p, 1024, L"%ls\\scripts\\main.lua", m->dir);
        p[1023] = 0;
        buf = read_file(p, &len);
        if (buf == NULL) {
            log_line(m->name, "scripts/main.lua not readable");
            m->disabled = 1;
            continue;
        }
        snprintf(chunk, sizeof(chunk), "@%s/scripts/main.lua", m->name);
        if (load_mod_chunk(g.L, m, buf, len, chunk) != LUA_OK) {
            printf("[mod:%s] error: %s\n", m->name, lua_tostring(g.L, -1));
            lua_pop(g.L, 1);
            disable_mod(m);
        } else {
            call_mod(m, 0);
        }
        free(buf);
    }
    g.phase_load = 0;
    for (i = 0; i < g.nmods; i++) run_list(&g.mods[i], g.mods[i].load_ref, 0);
    g.active = 1;
    return g.nmods;
}

int mlua_active(void) {
    return g.active;
}

void mlua_set_host_ops(const MluaHostOps *ops) {
    if (ops != NULL) g.host = *ops;
    else memset(&g.host, 0, sizeof(g.host));
}

void mlua_frame(uint32_t guest_frame, uint64_t guest_ns, const HidRingInput *base,
                MluaInputOverride *ov) {
    int i;
    memset(ov, 0, sizeof(*ov));
    if (!g.active) return;
    g.frame = guest_frame;
    g.time_ns = guest_ns;
    g.vblanks++;
    if (base != NULL) g.base = *base;
    else memset(&g.base, 0, sizeof(g.base));
    g.ov = ov;
    for (i = 0; i < g.nmods; i++) run_list(&g.mods[i], g.mods[i].frame_ref, 1);
    g.ov = &g.ov_none;
    lua_settop(g.L, 0);
}

void mlua_shutdown(void) {
    int i;
    if (g.L != NULL) {
        /* revoke all hook flags */
        for (i = 0; i < g.nmods; i++) g.mods[i].disabled = 1;
        for (i = 0; i < g.nmods; i++) hook_update_mod(&g.mods[i]);
        lua_close(g.L);
    }
    free(g.recs);
    for (i = 0; i < g.nmods; i++) free(g.mods[i].dir);
    {
        uint64_t budget = g.budget;
        MluaHostOps host = g.host;
        MluaHookOps hook = g.hook;
        memset(&g, 0, sizeof(g));
        g.budget = budget;
        g.host = host;
        g.hook = hook;
    }
    g.ov = &g.ov_none;
}
