/* Port-Host: loads the game code, starts the recompiled entry point
 * 0x00100000 in the guest thread and displays both screens (top 400x240, bottom
 * 320x240) from the framebuffers that the game reported via GSP-FrameBufferInfo /
 * SetBufferSwap. The visible buffer is taken over at VBlank
 * (runtime/kernel/hle.c) and decoded in
 * runtime/platform/framebuffer.h.
 *
 *   port.exe [romfs-dir] [--shot file.bmp] [--frames n] [--savedata folder]
 *
 * --shot saves both screens one below the other as BMP; --frames n ends the
 * run after n host frames (without it, the window runs until it is closed).
 * --savedata folder replaces out/savedata as the save-game root
 * (test runs work this way on fixture copies).
 *
 * --deterministic: reproducible runs (M18). All guest-visible clocks run on
 * virtual time (runtime/kernel/vclock.h), and each pass of the window loop belongs
 * to exactly one VBlank: the guest waits while the image, screenshots and --press
 * inputs are handled here. Host frame = VBlank number; two runs with the same
 * arguments yield the same image sequence. The run is not tied to the wall clock
 * (audio is only meaningful as WAV). Real mouse/key/gamepad inputs are ignored
 * (only --press takes effect) and the window appears without focus. Without the
 * switch everything stays in real-time mode.
 *
 * There are deliberately no game addresses and no substitute images here: whatever
 * appears in the window, the game itself wrote into its framebuffer.
 */
#include "arm_cpu.h"
#include "arm_trace.h"
#include "dsp_hle.h"
#include "frame_clock.h"
#include "framebuffer.h"
#include "gpu.h"
#include "hle.h"
#include "hw_d3d11.h"
#include "hw_present.h"
#include "host_output.h"
#include "logtee.h"
#include "lua_host.h"
#include "press_spec.h"
#include "window.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

#define MEM_SIZE 0x30000000u
#define CODE_BASE 0x00100000u
/* Upper bound for the decompressed .code (text+ro+data). Previously 0x300000, which
 * fit Azran (0x2EB000) but truncated Miracle Mask (0x324000, data segment at
 * 0x40A000). Nothing else lives between here and the heap at 0x08000000. */
#define CODE_MAX 0x01000000u

/* Window title of the game this port.exe was built for; tools/build.py
 * passes the profile title from tools/games.py. */
#ifndef GAME_TITLE
#define GAME_TITLE "Professor Layton and the Miracle Mask"
#endif

/* Window: top screen 400x240, below it, centered, the bottom 320x240
 * (sizes and layout are in runtime/platform/framebuffer.h). */
#define FB_W FB_CANVAS_W
#define FB_H FB_CANVAS_H
#define BOT_X FB_BOTTOM_X
#define BOT_Y FB_BOTTOM_Y

void fn_00100000(ArmCpu *c);

static unsigned char *g_mem = NULL;

/* Guest memory as a section with two views (work package 10): g_mem is
 * the view for guest and runtime; the second one is used only by the
 * HW renderer to write back GPU results read back while the pages of g_mem
 * are still protected (runtime/gpu/hw_d3d11.c, "published" mode).
 * Both are filled with zeros like calloc. If that fails, calloc stays without
 * a second view (write-back immediately). */
static unsigned char *guest_mem_alloc(void) {
    HANDLE sec = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT,
                                    0, MEM_SIZE, NULL);
    if (sec != NULL) {
        unsigned char *a = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, MEM_SIZE);
        unsigned char *b = (unsigned char *)MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, MEM_SIZE);
        CloseHandle(sec);       /* the views keep the section alive */
        if (a != NULL && b != NULL) {
            gpu_pica_set_guest_alias(a, b, MEM_SIZE);
            return a;
        }
        if (a) UnmapViewOfFile(a);
        if (b) UnmapViewOfFile(b);
    }
    return (unsigned char *)calloc(1, MEM_SIZE);
}
static ArmCpu g_cpu;
static volatile int g_halt = 0;
static unsigned char g_rgb[FB_W * FB_H * 3];
static HleGspFrame g_top, g_bottom;     /* state of the last compose_frame */
static int g_shot_scaled = 0;           /* --shot-scaled */

static DWORD WINAPI game_thread(LPVOID unused) {
    (void)unused;
    /* The guest lock belongs to the thread that runs guest code. hle_init()
       runs on the host main thread and must not take it. */
    hle_guest_enter();
    fn_00100000(&g_cpu);
    hle_guest_leave();
    g_halt = 1;
    return 0;
}

/* Builds the image from the framebuffer bindings that the GSP took over at the
 * last VBlank. Nothing is rebuilt: only the buffers that the game reported via
 * SetBufferSwap/Framebuffer-Info are read.
 * 3DS framebuffers are column-major: pixel (x,y) at
 * address + x*stride + (239-y)*bpp (see framebuffer.h). */
/* Screens that the last compose_frame did not decode (bit 0 top,
 * bit 1 bottom): their framebuffer comes from a still-pending
 * GPU DisplayTransfer (hw_display_pending) and is shown only from the
 * GPU display surface. Decoding would mean: perform the transfer now
 * (read back). */
static int g_rgb_skip = 0;

static uint64_t screen_bytes(const FbScreen *s, int columns, int rows) {
    uint64_t bpp = (uint64_t)fb_bytes_per_pixel(s->format);
    uint64_t stride = s->stride != 0u ? (uint64_t)s->stride : (uint64_t)rows * bpp;
    return stride * (uint64_t)(columns - 1) + (uint64_t)rows * bpp;
}

/* Framebuffer bindings of the last compose_frame (screen 0 top, 1 bottom). */
static FbScreen g_fs[2];
static const int g_fs_cols[2] = { FB_TOP_COLUMNS, FB_BOTTOM_COLUMNS };
static const int g_fs_rows[2] = { FB_TOP_ROWS, FB_BOTTOM_ROWS };
static const int g_fs_x[2] = { 0, FB_BOTTOM_X };
static const int g_fs_y[2] = { 0, FB_BOTTOM_Y };

/* Decode the screens from mask with the bindings of the last compose_frame into g_rgb.
 * HW renderer: as a declared reader (pending results go into the guest first,
 * exactly in these bytes, read via the second view; a page shared with the
 * neighbouring buffer does not request its result), and hw_lock stays held
 * until decoding ends: no delayed transfer and no publish can set the buffer
 * back to "pending" in between (the second view would otherwise still show old
 * bytes). */
static void decode_screens(int mask) {
    int hw = gpu_pica_render_hw(), i;
    if (hw) hw_lock();
    for (i = 0; i < 2; i++) {
        const unsigned char *view = g_mem;
        const FbScreen *s = &g_fs[i];
        if (!(mask & (1 << i))) continue;
        if (!fb_screen_in_bounds(s, g_fs_cols[i], g_fs_rows[i], MEM_SIZE)) continue;
        if (hw) {
            const unsigned char *p = gpu_pica_guest_access(
                g_mem + s->address, (uint32_t)screen_bytes(s, g_fs_cols[i], g_fs_rows[i]), 0,
                "image");
            if (p != NULL) view = p - s->address;
        }
        fb_blit_screen(g_rgb, FB_W, FB_H, g_fs_x[i], g_fs_y[i], g_fs_cols[i], g_fs_rows[i],
                       view, MEM_SIZE, s);
    }
    if (hw) hw_unlock();
}

/* full = 1: decode both screens (screenshots: exactly the image of the
 * guest memory); 0: skip GPU screens whose HW display is pending. */
static void compose_frame(int full) {
    HleGspFrame top, bottom;
    int skip = 0, i;
    hle_gsp_frame(0, &top);
    hle_gsp_frame(1, &bottom);
    g_top = top;
    g_bottom = bottom;
    g_fs[0].valid = top.valid;
    g_fs[0].address = top.address;
    g_fs[0].stride = top.stride;
    g_fs[0].format = top.format;
    g_fs[1].valid = bottom.valid;
    g_fs[1].address = bottom.address;
    g_fs[1].stride = bottom.stride;
    g_fs[1].format = bottom.format;
    if (!full && gpu_pica_render_hw() && hwp_active()) {
        for (i = 0; i < 2; i++)
            if (fb_screen_in_bounds(&g_fs[i], g_fs_cols[i], g_fs_rows[i], MEM_SIZE) &&
                hw_display_pending(g_mem + g_fs[i].address, g_fs[i].stride, g_fs[i].format,
                                   g_fs_cols[i], g_fs_rows[i]))
                skip |= 1 << i;
    }
    memset(g_rgb, 0, sizeof(g_rgb));
    decode_screens(3 & ~skip);
    g_rgb_skip = skip;
}

/* M17: canvas at internal resolution on the GPU (HW renderer). Same
 * framebuffer bindings as compose_frame; screens without a GPU display surface
 * come from g_rgb. */
static void present_frame(void) {
    HwpScreen scr[2];
    int miss;
    memset(scr, 0, sizeof(scr));
    scr[0].valid = g_top.valid;
    scr[0].address = g_top.address;
    scr[0].stride = g_top.stride;
    scr[0].format = g_top.format;
    scr[0].dx = 0;
    scr[0].dy = 0;
    scr[0].columns = FB_TOP_COLUMNS;
    scr[0].rows = FB_TOP_ROWS;
    scr[1].valid = g_bottom.valid;
    scr[1].address = g_bottom.address;
    scr[1].stride = g_bottom.stride;
    scr[1].format = g_bottom.format;
    scr[1].dx = BOT_X;
    scr[1].dy = BOT_Y;
    scr[1].columns = FB_BOTTOM_COLUMNS;
    scr[1].rows = FB_BOTTOM_ROWS;
    while ((miss = hwp_frame(g_mem, MEM_SIZE, scr, g_rgb, g_rgb_skip)) != 0) {
        /* A skipped screen no longer has a GPU surface
           (e.g. a new transfer in between): still decode it
           with the same bindings. */
        decode_screens(miss);
        g_rgb_skip &= ~miss;
    }
}

static int present_pane(const WinPresentInfo *in) {
    return hwp_present(in->hwnd, in->client_w, in->client_h, in->vp.x, in->vp.y,
                       in->vp.width, in->vp.height, in->src_x, in->src_y,
                       in->src_w, in->src_h, in->status, in->nstatus);
}

static void save_shot(const char *path) {
    /* The main loop fully decodes before a scheduled capture;
       otherwise catch up on the skipped screens now - with the
       bindings of the most recently composed image, not re-read. */
    if (g_rgb_skip) {
        decode_screens(g_rgb_skip);
        g_rgb_skip = 0;
    }
    if (fb_write_bmp(path, g_rgb, FB_W, FB_H)) {
        printf("Screenshot: %s (%dx%d: top %dx%d, bottom %dx%d)\n", path, FB_W,
               FB_H, FB_TOP_COLUMNS, FB_TOP_ROWS, FB_BOTTOM_COLUMNS, FB_BOTTOM_ROWS);
    } else {
        printf("Screenshot failed: %s\n", path);
    }
    /* --shot-scaled: additionally the display at internal resolution as
       "hd_<name>" next to it (HW renderer only; the native image remains the
       reference for comparisons). */
    if (g_shot_scaled && hwp_active()) {
        char hd[600];
        const char *base = path, *q;
        for (q = path; *q; q++)
            if (*q == '/' || *q == '\\') base = q + 1;
        snprintf(hd, sizeof(hd), "%.*shd_%s", (int)(base - path), path, base);
        if (hwp_save_bmp(hd)) printf("Screenshot internal: %s\n", hd);
    }
}

/* --shot-every N: additionally an image every N host frames
 * ("name_000600.bmp"), with --shot-from M only from host frame M on (e.g. for
 * flicker analysis with --shot-every 1). Pure diagnostics, no guest state. */
static void save_shot_numbered(const char *path, int frame) {
    char out[512];
    size_t n = strlen(path);
    size_t dot = n;
    while (dot > 0 && path[dot - 1] != '.') dot--;
    if (dot == 0) {                              /* no dot: append */
        snprintf(out, sizeof(out), "%s_%06d", path, frame);
    } else {
        snprintf(out, sizeof(out), "%.*s_%06d%s", (int)(dot - 1), path, frame, path + dot - 1);
    }
    save_shot(out);
}

/* Scriptable host input for test runs: --press start@300:10,a@600
 * (key@host-frame[:duration], duration default 10 frames), with prefix `g`
 * in guest frames (touch@g1200:20:160:118). `touch` additionally takes
 * coordinates on the lower screen (default 160,120). Parser in
 * runtime/platform/press_spec.h. Takes the same path as keyboard/gamepad
 * (hle_hid_set_input) and does not change guest state. */
static PressEv g_press[PRESS_MAX];
static int g_press_n = 0;

static void press_apply(HleHidInput *hi, int frame, unsigned guest) {
    for (int i = 0; i < g_press_n; i++) {
        PressEv *e = &g_press[i];
        if (!press_ev_active(e, frame, guest)) continue;
        if (!strcmp(e->key, "a")) hi->a = 1;
        else if (!strcmp(e->key, "b")) hi->b = 1;
        else if (!strcmp(e->key, "x")) hi->x = 1;
        else if (!strcmp(e->key, "y")) hi->y = 1;
        else if (!strcmp(e->key, "start")) hi->start = 1;
        else if (!strcmp(e->key, "select")) hi->select = 1;
        else if (!strcmp(e->key, "l")) hi->l = 1;
        else if (!strcmp(e->key, "r")) hi->r = 1;
        else if (!strcmp(e->key, "up")) hi->up = 1;
        else if (!strcmp(e->key, "down")) hi->down = 1;
        else if (!strcmp(e->key, "left")) hi->left = 1;
        else if (!strcmp(e->key, "right")) hi->right = 1;
        else if (!strcmp(e->key, "touch")) {
            hi->touch_pressed = 1;
            hi->touch_x = (uint16_t)(e->tx < 0 ? 0 : e->tx > 319 ? 319 : e->tx);
            hi->touch_y = (uint16_t)(e->ty < 0 ? 0 : e->ty > 239 ? 239 : e->ty);
        }
    }
}

/* Lua mods (host.*): mouse/keys from the window. In deterministic mode
 * neutral (no mouse, no key pressed), as for game input: a run must not depend
 * on window or keyboard. */
static void mods_mouse(MluaMouse *m) {
    m->over_window = win_mouse_touch(&m->x, &m->y, &m->inside_touch, &m->down);
    /* Canvas: top screen at (0,0), touch screen at (BOT_X, BOT_Y). */
    m->top_x = m->over_window ? m->x + BOT_X : -1;
    m->top_y = m->over_window ? m->y + BOT_Y : -1;
    m->inside_top = m->over_window && m->top_x >= 0 && m->top_x < FB_TOP_COLUMNS &&
                    m->top_y >= 0 && m->top_y < FB_TOP_ROWS;
}

/* Startup error: port.exe has no console window without --console, so in
 * addition as a message box (not in deterministic test runs, there the tool
 * reads the output). */
static int g_quiet_errors = 0;
static int fatal(int rc, const char *msg) {
    printf("%s\n", msg);
    if (!g_quiet_errors) {
        char m[1024];
        if (log_path()[0]) snprintf(m, sizeof(m), "%s\n\nLog: %s", msg, log_path());
        else snprintf(m, sizeof(m), "%s\n\n(No log file: set [debug] log_file = 1 in "
                      "port.ini to write one.)", msg);
        MessageBoxA(NULL, m, "Professor Layton - Port", MB_OK | MB_ICONERROR);
    }
    return rc;
}

/* ---- Settings menu glue (window.c shows the menu) ----
 * Resolution, texture filter and volume picked in the menu arrive here via
 * win_menu_take and take effect immediately; they are saved to port.ini (not
 * for --menu-test). Host side only: the guest never sees any of this. */
static int menu_get(int what) {
    switch (what) {
    case WIN_SET_SCALE: return gpu_pica_render_hw() ? hw_scale() : -1;
    case WIN_SET_FILTER: return gpu_pica_render_hw() ? hw_texture_filter() : -1;
    case WIN_SET_VOLUME: return host_audio_get_volume();
    }
    return -1;
}

static void menu_save(const char *section, const char *key, const char *value) {
    if (!win_config_set(section, key, value))
        printf("[port] settings: could not save %s.%s to port.ini\n", section, key);
}

static void menu_apply(int what, int value, int save) {
    char v[32];
    switch (what) {
    case WIN_SET_SCALE:
        if (!gpu_pica_render_hw()) return;
        hw_set_scale(value);
        printf("[port] settings: resolution %dx\n", hw_scale());
        snprintf(v, sizeof(v), "%d", hw_scale());
        if (save) menu_save("display", "scale", v);
        break;
    case WIN_SET_FILTER:
        if (!gpu_pica_render_hw()) return;
        hw_set_texture_filter(value);
        printf("[port] settings: texture filter %s\n", hw_texture_filter_name(hw_texture_filter()));
        if (save) menu_save("display", "texture_filter", hw_texture_filter_name(hw_texture_filter()));
        break;
    case WIN_SET_VOLUME:
        host_audio_set_volume(value);
        printf("[port] settings: volume %d%%\n", host_audio_get_volume());
        snprintf(v, sizeof(v), "%d", host_audio_get_volume());
        if (save) menu_save("audio", "volume", v);
        break;
    }
}

/* --menu-test scale=4,filter=xbrz,volume=50,fps=1 [--menu-test-at N]: applies
 * the commands like the menu would (same code path, but nothing is saved) at
 * host frame N (default 30). Diagnostics for test runs, where the menu itself
 * is off. */
#define MENU_TEST_MAX 8
static struct { int what, value; } g_menu_test[MENU_TEST_MAX];
static int g_menu_test_n = 0;
static int g_menu_test_fps = -1;
static int g_menu_test_at = 30;

static void menu_test_parse(const char *spec) {
    char buf[256];
    char *tok, *save = NULL;
    snprintf(buf, sizeof(buf), "%s", spec);
    for (tok = strtok_s(buf, ",", &save); tok != NULL; tok = strtok_s(NULL, ",", &save)) {
        char *eq = strchr(tok, '=');
        const char *k = tok, *val = "";
        if (eq != NULL) {
            *eq = '\0';
            val = eq + 1;
        }
        if (strcmp(k, "fps") == 0) {
            g_menu_test_fps = atoi(val) != 0;
        } else if (g_menu_test_n < MENU_TEST_MAX) {
            int w = 0, n = -1;
            if (strcmp(k, "scale") == 0) { w = WIN_SET_SCALE; n = atoi(val); }
            else if (strcmp(k, "filter") == 0) { w = WIN_SET_FILTER; n = hw_texture_filter_parse(val); }
            else if (strcmp(k, "volume") == 0) { w = WIN_SET_VOLUME; n = atoi(val); }
            if (w != 0 && n >= 0) {
                g_menu_test[g_menu_test_n].what = w;
                g_menu_test[g_menu_test_n].value = n;
                g_menu_test_n++;
            } else {
                printf("[port] --menu-test: ignoring '%s=%s'\n", k, val);
            }
        }
    }
}

static void menu_test_run(void) {
    int i;
    for (i = 0; i < g_menu_test_n; i++) menu_apply(g_menu_test[i].what, g_menu_test[i].value, 0);
    if (g_menu_test_fps >= 0) win_set_fps_overlay(g_menu_test_fps);
    printf("[port] menu-test applied: scale=%d filter=%s volume=%d\n", menu_get(WIN_SET_SCALE),
           menu_get(WIN_SET_FILTER) >= 0 ? hw_texture_filter_name(menu_get(WIN_SET_FILTER)) : "n/a",
           menu_get(WIN_SET_VOLUME));
}

static int mods_key_det(const char *name) {
    int v = win_key_state(name);
    return v < 0 ? -1 : 0;
}

/* Work package 6 (builder package): all game data lies relative to the
 * working directory under out/ (repo layout: <root>/out/port.exe). If
 * out/exefs/code_decomp.bin is missing there but lies relative to the parent
 * folder of the exe folder, that folder becomes the working directory - so a
 * double-click on <root>/out/port.exe (Explorer: working directory =
 * exe folder) starts like a start from <root>. Started from the repo root
 * (tools, test runs) nothing changes. */
static void data_root_fallback(void) {
    wchar_t exe[MAX_PATH], probe[MAX_PATH + 64];
    FILE *f = fopen("out/exefs/code_decomp.bin", "rb");
    DWORD len;
    if (f) {
        fclose(f);
        return;
    }
    len = GetModuleFileNameW(NULL, exe, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return;
    for (int k = 0; k < 2; k++) {                 /* file name, then exe folder */
        wchar_t *s = wcsrchr(exe, L'\\');
        if (s == NULL) return;
        *s = 0;
    }
    if (exe[0] == 0) return;
    _snwprintf(probe, sizeof(probe) / sizeof(probe[0]), L"%ls\\out\\exefs\\code_decomp.bin", exe);
    probe[sizeof(probe) / sizeof(probe[0]) - 1] = 0;
    if (GetFileAttributesW(probe) == INVALID_FILE_ATTRIBUTES) return;
    if (SetCurrentDirectoryW(exe)) printf("[port] working directory: %ls\n", exe);
}

int main(int argc, char **argv) {
    const char *romfs = "out/romfs";
    const char *shot = NULL;
    const char *savedata = NULL;
    int frames_limit = -1;
    int guest_limit = -1;
    int shot_every = 0;
    int shot_from = 0;
    int shot_guest = 0;
    int gast_shot_next = 0;
    int renderer_hw = 1;      /* M17: hardware renderer is the default */
    int scale = 0;
    int texfilter = -1;       /* -1 = port.ini [display] texture_filter */
    int det = 0;
    int mods_cli = -1;            /* -1 = port.ini [mods] enabled decides */
    const char *mods_dir = NULL;
    int console_cli = -1;         /* -1 = port.ini [debug] console */
    int mute = 0;                 /* host output only, guest unchanged */
    /* Work package 7: output goes to logs/port-*.log (logtee.h). Development
     * builds always write it. Release builds (build.py --release, defines
     * PORT_RELEASE) write no log file unless port.ini [debug] log_file = 1 or
     * --log-file asks for it; the output still reaches pipes and --console. */
    {
        int log_file = 1;
#ifdef PORT_RELEASE
        char v[16];
        log_file = 0;
        if (win_config_get("debug", "log_file", v, sizeof(v))) log_file = atoi(v) != 0;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--log-file") == 0) log_file = 1;
            else if (strcmp(argv[i], "--no-log-file") == 0) log_file = 0;
        }
#endif
        log_init(log_file);
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--console") == 0) console_cli = 1;
        else if (strcmp(argv[i], "--no-console") == 0) console_cli = 0;
        else if (strcmp(argv[i], "--deterministic") == 0) g_quiet_errors = 1;
    }
    {
        char v[16];
        int on = 0;
        if (win_config_get("debug", "console", v, sizeof(v))) on = atoi(v) != 0;
        if (console_cli >= 0) on = console_cli;
        if (on) log_open_console();
    }
    if (log_path()[0]) printf("[port] Log: %s\n", log_path());
    data_root_fallback();
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--console") == 0 || strcmp(argv[i], "--no-console") == 0 ||
            strcmp(argv[i], "--log-file") == 0 || strcmp(argv[i], "--no-log-file") == 0) continue;
        if (strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shot = argv[++i];
        else if (strcmp(argv[i], "--shot-every") == 0 && i + 1 < argc) shot_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shot-from") == 0 && i + 1 < argc) shot_from = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shot-guest") == 0) shot_guest = 1;
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames_limit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--frames-guest") == 0 && i + 1 < argc) guest_limit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--press") == 0 && i + 1 < argc)
            g_press_n = press_spec_parse(argv[++i], g_press, g_press_n, PRESS_MAX);
        else if (strcmp(argv[i], "--press-file") == 0 && i + 1 < argc)
            g_press_n = press_file_parse(argv[++i], g_press, g_press_n, PRESS_MAX);
        else if (strcmp(argv[i], "--savedata") == 0 && i + 1 < argc) savedata = argv[++i];
        else if (strcmp(argv[i], "--deterministic") == 0) det = 1;
        else if (strcmp(argv[i], "--mute") == 0) mute = 1;
        else if (strcmp(argv[i], "--menu-test") == 0 && i + 1 < argc) {
            menu_test_parse(argv[++i]);
        }
        else if (strcmp(argv[i], "--menu-test-at") == 0 && i + 1 < argc) g_menu_test_at = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mods") == 0) mods_cli = 1;
        else if (strcmp(argv[i], "--no-mods") == 0) mods_cli = 0;
        else if (strcmp(argv[i], "--mods-dir") == 0 && i + 1 < argc) mods_dir = argv[++i];
        else if (strcmp(argv[i], "--split-screens") == 0) win_set_split(1);
        else if (strcmp(argv[i], "--debug") == 0) win_set_debug(1);
        else if (strcmp(argv[i], "--no-debug") == 0) win_set_debug(0);
        else if (strcmp(argv[i], "--fps") == 0) win_set_fps_overlay(1);
        else if (strcmp(argv[i], "--no-fps") == 0) win_set_fps_overlay(0);
        else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            scale = atoi(argv[++i]);
            if (scale < 1 || scale > 4) {
                printf("[port] --scale %d invalid (1..4), using 1\n", scale);
                scale = 1;
            }
        }
        else if (strcmp(argv[i], "--texture-filter") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            texfilter = hw_texture_filter_parse(f);
            if (texfilter < 0)
                printf("[port] --texture-filter '%s' unknown (none, linear, xbrz), using none\n", f);
            if (texfilter < 0) texfilter = HW_TEXFILTER_NONE;
        }
        else if (strcmp(argv[i], "--shot-scaled") == 0) g_shot_scaled = 1;
        else if (strcmp(argv[i], "--single-window") == 0) win_set_split(0);
        else if (strcmp(argv[i], "--renderer") == 0 && i + 1 < argc) {
            const char *r = argv[++i];
            if (strcmp(r, "hw") == 0) renderer_hw = 1;
            else if (strcmp(r, "soft") == 0) renderer_hw = 0;
            else
                printf("[port] unknown renderer '%s' (allowed: soft, hw)\n", r);
        }
        else romfs = argv[i];
    }
    if (shot != NULL && frames_limit < 0 && guest_limit < 0) frames_limit = 600;
    {
        /* Audio off: --mute, HLE_MUTE=1 (for agent/test runs) or
         * automatically in test runs (--deterministic, --shot*, --frames*).
         * Only disables the waveOut output; the DSP keeps computing,
         * HLE_AUDIO_WAV keeps writing, the guest state is unchanged. */
        const char *e = getenv("HLE_MUTE");
        if (e != NULL && *e && strcmp(e, "0") != 0) mute = 1;
        if (det || shot != NULL || shot_every > 0 || frames_limit >= 0 || guest_limit >= 0)
            mute = 1;
        if (mute) {
            audio_dsp_set_host_output(0);
            printf("[port] sound off (--mute, HLE_MUTE or test run)\n");
        }
    }

    {
        /* Host volume: port.ini [audio] volume = 0..100 (missing/invalid = 100). */
        char v[16], *end = NULL;
        if (win_config_get("audio", "volume", v, sizeof(v)) && v[0]) {
            long vol = strtol(v, &end, 10);
            if (end != NULL && *end == '\0') host_audio_set_volume((int)vol);
            else printf("[port] port.ini [audio] volume '%s' invalid, using 100\n", v);
        }
    }

    g_mem = guest_mem_alloc();
    if (!g_mem) return fatal(2, "out of memory");
    {
        FILE *f = fopen("out/exefs/code_decomp.bin", "rb");
        size_t n;
        if (!f) return fatal(2, "out/exefs/code_decomp.bin missing (python tools/build.py)");
        n = fread(g_mem + CODE_BASE, 1, CODE_MAX, f);
        fclose(f);
        printf("code: %zu bytes loaded\n", n);
    }

    arm_cpu_init(&g_cpu, g_mem, MEM_SIZE);
    g_cpu.r[13] = 0x0FFF0000u;
    g_cpu.tpidruro = 0x1FF82000u;
    g_cpu.r[15] = CODE_BASE;
    if (savedata != NULL) {
        hle_set_savedata_dir(savedata);
        printf("[port] save data: %s\n", savedata);
    }
    hle_set_deterministic(det);
    {
        /* Mods: off by default; port.ini [mods]
         * enabled/dir, --mods/--no-mods/--mods-dir override. */
        static char ini_dir[512];
        char v[32];
        int on = 0;
        if (win_config_get("mods", "enabled", v, sizeof(v))) on = atoi(v) != 0;
        if (mods_cli >= 0) on = mods_cli;
        if (mods_dir == NULL && win_config_get("mods", "dir", ini_dir, sizeof(ini_dir)) && ini_dir[0])
            mods_dir = ini_dir;
        hle_set_mods(on, mods_dir != NULL ? mods_dir : "mods");
        if (on) printf("[port] mods on: %s\n", mods_dir != NULL ? mods_dir : "mods");
    }
    hle_init(&g_cpu, romfs);
    arm_set_svc_handler(hle_svc);
    if (renderer_hw) gpu_pica_set_render_hw(1);

    if (det) win_set_no_activate(1);
    if (!win_open(FB_W, FB_H, GAME_TITLE)) {
        return fatal(3, "could not open window");
    }
    /* M17: output of the HW renderer via a D3D11 swap chain per window,
       internal resolution from --scale resp. port.ini [display] scale. The
       software renderer stays with GDI. */
    if (gpu_pica_render_hw()) {
        if (scale <= 0) scale = win_config_scale();
        hw_set_scale(scale > 0 ? scale : 1);
        /* Texture filter of the internal resolution (display only): --texture-filter
           resp. port.ini [display] texture_filter, default none. */
        if (texfilter < 0) {
            char v[32];
            if (win_config_get("display", "texture_filter", v, sizeof(v)) && v[0]) {
                texfilter = hw_texture_filter_parse(v);
                if (texfilter < 0)
                    printf("[port] port.ini texture_filter '%s' unknown, using none\n", v);
            }
            if (texfilter < 0) texfilter = HW_TEXFILTER_NONE;
        }
        hw_texture_filter_sync(det);   /* reproducible hd images */
        hw_set_texture_filter(texfilter);
        if (texfilter != HW_TEXFILTER_NONE)
            printf("[port] texture filter %s%s\n", hw_texture_filter_name(texfilter),
                   hw_scale() > 1 ? "" : " (takes effect from --scale 2)");
        if (hwp_init(FB_W, FB_H)) win_set_present(present_pane, hwp_detach);
    }
    /* Lower screen as touch area; key mapping see window.h. */
    win_set_touch_rect(BOT_X, BOT_Y, 320, 240);
    /* Title line without diagnostics; with --debug / [debug] overlay = 1 fps and
       guest frames are added, and the window shows the status lines. */
    win_set_title(GAME_TITLE);
    win_status("Keys: port.ini next to port.exe", 2);
    win_status("F11=Fullscreen  F1/right click=Settings  Touch=mouse over the lower screen", 3);
    /* Settings menu (right mouse button / MENU key): never in deterministic runs,
       a test run must not depend on the window. */
    if (!det) win_menu_enable(menu_get);
    {
        MluaHostOps ops;
        ops.mouse = det ? NULL : mods_mouse;
        ops.key = det ? mods_key_det : win_key_state;
        ops.set_cursor = win_set_cursor_mode;
        mlua_set_host_ops(&ops);
    }
    if (!CreateThread(NULL, 0, game_thread, NULL, 0, NULL)) {
        return fatal(3, "Thread failed");
    }

    int frames = 0;
    unsigned guest_frames = 0;
    FrameClock clock;
    uint64_t fps_t0;
    int fps_frames0 = 0;
    double host_fps = 0.0;
    unsigned fps_guest0 = 0;
    double guest_fps = 0.0;
    frame_clock_start(&clock);
    fps_t0 = frame_clock_now_qpc();
    while (win_pump()) {
        char line[160];
        WinInput wi;
        HleHidInput hi;
        if (det) {
            /* Lockstep: wait until the guest stands at the next VBlank;
               the window remains operable meanwhile. */
            int got = 0;
            while (!(got = hle_det_wait_vblank(20)) && !g_halt)
                if (!win_pump()) break;
            if (!got) break;
        }
        /* --frames-guest N: end at the N-th guest frame (robust under load,
           test runs); --frames remains as host limit. */
        if ((frames_limit >= 0 && frames >= frames_limit) ||
            (guest_limit >= 0 && (int)hle_gsp_guest_frames() >= guest_limit)) {
            if (shot != NULL) save_shot(shot);
            break;
        }
        /* Host input per frame; the runtime applies it in hid_poll under the
           guest lock (host buffers only, never direct guest access). */
        {
            /* Settings picked in the menu take effect before this frame is built. */
            int what, value;
            while (win_menu_take(&what, &value)) menu_apply(what, value, 1);
            if (g_menu_test_n > 0 || g_menu_test_fps >= 0) {
                if (frames == g_menu_test_at) menu_test_run();
            }
        }
        win_input_poll(&wi);
        /* Deterministic: only --press reaches the guest; a click into the
           test window must not change the run. */
        if (det) memset(&wi, 0, sizeof(wi));
        memset(&hi, 0, sizeof(hi));
        hi.a = (uint32_t)wi.a; hi.b = (uint32_t)wi.b;
        hi.x = (uint32_t)wi.x; hi.y = (uint32_t)wi.y;
        hi.l = (uint32_t)wi.l; hi.r = (uint32_t)wi.r;
        hi.start = (uint32_t)wi.start; hi.select = (uint32_t)wi.select;
        hi.up = (uint32_t)wi.up; hi.down = (uint32_t)wi.down;
        hi.left = (uint32_t)wi.left; hi.right = (uint32_t)wi.right;
        hi.circle_x = wi.circle_x; hi.circle_y = wi.circle_y;
        hi.touch_pressed = wi.touch_pressed;
        hi.touch_x = (uint16_t)wi.touch_x; hi.touch_y = (uint16_t)wi.touch_y;
        press_apply(&hi, frames, hle_gsp_guest_frames());
        hle_hid_set_input(&hi);

        {
            /* Decode fully if this image becomes a capture: now
               (--shot-every) or at the start of the next pass
               (end via --frames/--frames-guest; the guest counter
               increases per pass by at most one). Otherwise
               pending GPU screens skip the read-back. */
            int full = 0;
            if (shot != NULL) {
                unsigned g = hle_gsp_guest_frames();
                if ((frames_limit >= 0 && frames + 1 >= frames_limit) ||
                    (guest_limit >= 0 && (int)g + 1 >= guest_limit))
                    full = 1;
                if (shot_every > 0) {
                    if (shot_guest ? (gast_shot_next + shot_every <= (int)g)
                                   : (frames > 0 && frames >= shot_from &&
                                      (frames % shot_every) == 0))
                        full = 1;
                }
            }
            compose_frame(full);
        }
        if (hwp_active()) present_frame();
        /* GDI image only from fully decoded images (skipped
           screens would be black; then the last one stays). */
        if (g_rgb_skip == 0) win_blit(g_rgb, FB_W, FB_H);
        if (shot != NULL && shot_every > 0) {
            if (shot_guest) {
                /* Diagnostics: capture at the same guest frames on both paths
                   (the host frame count is not comparable due to differing
                   guest speed). */
                unsigned g = hle_gsp_guest_frames();
                while (gast_shot_next + shot_every <= (int)g) {
                    gast_shot_next += shot_every;
                    if (gast_shot_next >= shot_from)
                        save_shot_numbered(shot, gast_shot_next);
                }
            } else if (frames > 0 && frames >= shot_from &&
                       (frames % shot_every) == 0) {
                save_shot_numbered(shot, frames);
            }
        }
        if ((frames % 30) == 0) {
            HleGspFrame top, bottom;
            char title[160];
            uint64_t now = frame_clock_now_qpc();
            uint64_t elapsed = now - fps_t0;
            hle_gsp_frame(0, &top);
            hle_gsp_frame(1, &bottom);
            if (elapsed > 0) {
                host_fps = (double)(frames - fps_frames0) * (double)clock.freq /
                           (double)elapsed;
            }
            guest_frames = hle_gsp_guest_frames();
            /* Guest fps: VBlanks with a new game image per second of wall time
               (the frame rate of the game, not that of the host window). */
            if (elapsed > 0) {
                guest_fps = (double)(guest_frames - fps_guest0) *
                            (double)clock.freq / (double)elapsed;
            }
            fps_t0 = now;
            fps_frames0 = frames;
            fps_guest0 = guest_frames;
            snprintf(line, sizeof(line), "%.1f FPS", guest_fps);
            win_status(line, 0);
            snprintf(title, sizeof(title),
                     GAME_TITLE "  |  fps=%.1f  |  "
                     "Guest fps=%.1f  |  Guest frames=%u  |  F11=Fullscreen",
                     host_fps, guest_fps, guest_frames);
            if (win_debug()) win_set_title(title);
            snprintf(line, sizeof(line),
                     "frames=%d  fps=%.1f guest=%u  block=0x%08X  halted=%d  "
                     "fb0=%d:0x%08X/%u/%X fb1=%d:0x%08X/%u/%X",
                     frames, host_fps, guest_frames, arm_last_block, g_halt,
                     top.valid, top.address, top.stride, top.format & 7u,
                     bottom.valid, bottom.address, bottom.stride,
                     bottom.format & 7u);
            win_status(line, 1);
            if (frames % 300 == 0) {
                printf("[port] %s\n", line);
                /* Diagnostics (HLE_STALLDUMP): last blocks per guest thread,
                   to localize a hang without IPC. */
                /* Only on stall (guest counter unchanged since the last check),
                   otherwise the log would grow by a complete dump every 5 s. */
                static unsigned stall_last = 0xFFFFFFFFu;
                unsigned gnow = hle_gsp_guest_frames();
                int stalled = (gnow == stall_last);
                stall_last = gnow;
                if (getenv("HLE_STALLDUMP") && stalled) {
                    int ti;
                    for (ti = 0; ti < 16; ti++)
                        if (arm_thread_last_pc[ti] != 0u) {
                            arm_trace_thread_dump(ti, 12);
                            arm_trace_thread_regs(ti);
                        }
                }
            }
        }
        frames++;
        if (det) hle_det_release();
        else frame_clock_wait(&clock);
    }
    if (det) hle_det_quit();
    frame_clock_stop(&clock);
    if (shot != NULL && frames_limit < 0) save_shot(shot);
    {
        /* Diagnostics (HLE_VRAM_DUMP=<path>): output VRAM raw, to be able to
           verify color/transfer targets independently. */
        const char *vd = getenv("HLE_VRAM_DUMP");
        if (vd != NULL && *vd != 0) {
            FILE *f = fopen(vd, "wb");
            if (f != NULL) {
                fwrite(gpu_pica_guest_access(g_mem + 0x1F000000u, 0x600000u, 0, "vram_dump"),
                       1, 0x600000u, f);
                fclose(f);
                printf("VRAM-Dump: %s (0x600000 Byte)\n", vd);
            }
        }
    }
    win_close();
    if (hwp_active()) {
        unsigned long long sg = 0, sc = 0, tg = 0, tc = 0;
        hwp_stats(&sg, &sc);
        hw_display_stats(&tg, &tc);
        printf("[present] Screens GPU=%llu CPU=%llu, transfers GPU=%llu CPU=%llu\n",
               sg, sc, tg, tc);
        hwp_shutdown();
    }
    hle_report();
    return 0;
}
