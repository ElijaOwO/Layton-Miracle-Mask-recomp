/* Minimal Win32 window without external dependencies. */
#ifndef WINDOW_H
#define WINDOW_H

#include <stddef.h>
#include <stdint.h>

/* Read a value from port.ini (next to port.exe) without creating the file.
 * Returns 1 if [section] key = ... is present. */
int win_config_get(const char *section, const char *key, char *out, size_t n);
/* Write one key into port.ini in place (other lines, comments and unknown keys
 * stay as they are; a missing key/section is added; atomic temp file + rename;
 * the file is created from the template if it does not exist). 1 = saved. */
int win_config_set(const char *section, const char *key, const char *value);

/* In-game settings menu (right mouse button or the [keys] MENU key, default F1).
 * Host only; not enabled in --deterministic runs. win_menu_enable installs the
 * getter that returns the current value of a setting (WIN_SET_SCALE/FILTER:
 * -1 = not available, e.g. software renderer). Resolution, texture filter and
 * volume picked in the menu are queued: the main loop fetches them with
 * win_menu_take, applies them and saves them. Fullscreen, FPS display and the
 * layout are handled inside window.c. */
enum { WIN_SET_SCALE = 1, WIN_SET_FILTER = 2, WIN_SET_VOLUME = 3 };
typedef int (*WinMenuGetFn)(int what);
void win_menu_enable(WinMenuGetFn get);
int win_menu_take(int *what, int *value);

int win_open(int width, int height, const char *title);
void win_set_no_activate(int on);                 /* before win_open: show without focus */
void win_set_split(int on);   /* before win_open: one window per screen (overrides port.ini) */
/* Diagnostic display (status lines in the window, fps/guest frames in the title):
 * Default off; port.ini [debug] overlay = 1 or --debug. win_set_debug
 * (start option) overrides port.ini; win_debug applies after win_open. */
void win_set_debug(int on);
int win_debug(void);
/* Only guest fps at top left (status line 0); port.ini [debug] fps = 1 or
 * --fps, --no-fps overrides it. With the debug display the line is there anyway. */
void win_set_fps_overlay(int on);
int win_pump(void);                              /* 1 = window open */
void win_blit(const uint8_t *rgb, int w, int h);  /* RGB24 -> window */
void win_status(const char *text, int line);
void win_set_title(const char *text);            /* title line (fps/frames) */
void win_close(void);

/* Image area in the window: continuous scale (fills the window as far
 * as possible), aspect ratio canvas_w:canvas_h, centered (black
 * bars instead of distortion). Previously integer: a window just under 2x
 * fell back to 1x. Pure function, so that tests/frame_clock_selftest.c
 * can check it. */
typedef struct {
    int x, y, width, height;   /* target rectangle in the client area */
    double scale;              /* factor > 0 (window pixels per canvas pixel) */
} WinViewport;

static inline WinViewport win_fit_viewport(int client_w, int client_h,
                                           int canvas_w, int canvas_h) {
    WinViewport v;
    double sx, sy, s;
    if (canvas_w <= 0) canvas_w = 1;
    if (canvas_h <= 0) canvas_h = 1;
    if (client_w < 1) client_w = 1;
    if (client_h < 1) client_h = 1;
    sx = (double)client_w / canvas_w;
    sy = (double)client_h / canvas_h;
    s = (sx < sy) ? sx : sy;
    v.scale = s;
    v.width = (int)(canvas_w * s + 0.5);
    v.height = (int)(canvas_h * s + 0.5);
    if (v.width < 1) v.width = 1;
    if (v.height < 1) v.height = 1;
    v.x = (client_w - v.width) / 2;
    v.y = (client_h - v.height) / 2;
    return v;
}

/* Image output via another API (M17: D3D11 swapchain of the
 * HW renderer, runtime/gpu/hw_present.c). If a hook is set, it is called by
 * WM_PAINT per window; if it returns 0, the window is drawn as before, via GDI
 * from the canvas (win_blit). Viewport, cutout and touch conversion stay in
 * window.c. */
typedef struct {
    void *hwnd;
    int pane;
    int client_w, client_h;
    WinViewport vp;                    /* target rectangle in the client area */
    int src_x, src_y, src_w, src_h;    /* canvas section (native pixels) */
    const char *const *status;         /* status lines (window 0 only) */
    int nstatus;
} WinPresentInfo;
typedef int (*WinPresentFn)(const WinPresentInfo *info);
typedef void (*WinDetachFn)(void *hwnd);
void win_set_present(WinPresentFn present, WinDetachFn detach);
/* [display] scale = N from port.ini (0 = not set), after win_open. */
int win_config_scale(void);

/* Snapshot of host input for hid. Default mapping (overridable
 * in port.ini next to port.exe):
 *   A=X, B=Z, X=S, Y=A, L=Q, R=W, Start=Enter, Select=Backspace,
 *   D-pad=arrow keys, Circle-Pad=I/J/K/L (up/left/down/right).
 * Mouse over the touch rectangle (win_set_touch_rect) = touchscreen.
 * An XInput gamepad is additionally read if needed. */
typedef struct {
    int a, b, x, y, l, r, start, select;
    int up, down, left, right;
    int16_t circle_x, circle_y;      /* raw values -0x9A..0x9A */
    int touch_pressed;
    int touch_x, touch_y;            /* pixels in the lower screen */
} WinInput;

void win_set_touch_rect(int x, int y, int w, int h);
void win_input_poll(WinInput *out);

int win_key_take(int vk);

/* For Lua mods (host.*). Reads only host state.
 * win_mouse_touch: 1 = pointer over a game window; tx/ty in pixels
 *   of the touchscreen (even without a click), inside = in the touch rectangle,
 *   down = left button (pressed in the window).
 * win_key_state: key by port.ini name ("F5", "A", "SPACE", "0x41");
 *   -1 unknown, otherwise 0/1 (only while a game window has focus).
 * win_set_cursor_mode: 0 arrow, 1 hidden, 2 crosshair (only over the game
 *   windows, simple and split layout). */
int win_mouse_touch(int *tx, int *ty, int *inside, int *down);
int win_key_state(const char *name);
void win_set_cursor_mode(int mode);
void win_key_push(int vk);

#endif
