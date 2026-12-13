/* Release launcher (Layton Miracle Mask Recomp.exe): plain C + Win32.
 *
 * The release is this one exe. It contains no game code. The launcher asks for
 * the user's own decrypted dump, checks it, unpacks the bundled build tools
 * (portable Python, trimmed Zig, the recompiler and runtime sources: the payload
 * appended to this exe, see "Payload" below) into a temporary folder inside the
 * game folder, builds the game locally (tools/builder.py run by that Python),
 * deletes the unpacked tools again and starts the game.
 *
 *   Layton Miracle Mask Recomp.exe [--root <dir>]
 *   Layton Miracle Mask Recomp.exe --headless-build <dump> [--root <dir>] [--game <dir>] [--log <file>]
 *   Layton Miracle Mask Recomp.exe --headless-rebuild      [--root <dir>] [--game <dir>] [--log <file>]
 *   Layton Miracle Mask Recomp.exe --headless-check <dump> [--root <dir>] [--log <file>]
 *   Layton Miracle Mask Recomp.exe --headless-status       [--root <dir>] [--game <dir>] [--log <file>]
 *
 * Headless modes run exactly the code the GUI buttons run (run_task), without
 * windows or dialogs; the output lines go to stdout (if the caller gave one)
 * and, with --log, to that file. <root> is the folder of the exe unless --root;
 * the game folder is <root>\Layton Miracle Mask Recomp unless --game (headless)
 * or the "Change..." button (GUI) picks another one. Exit code 0 = success,
 * 1 = failed, 2 = usage, 3 = damaged exe (no payload), 4 = unusable game
 * folder. --headless-status: 0 = ready, 10 = update available, 11 = not built.
 *
 * Log files: none while everything works. The output of a build is kept in
 * memory (the "Show log" window); only a failed or cancelled build writes
 * <game>\build.log (so it can be reported), a successful build deletes an old
 * one. --log <file> always writes that file instead.
 *
 * Payload (appended to the exe, built by tools/package.py):
 *   [chunk 0][chunk 1]...[header][trailer]
 *   trailer (24 bytes, at the very end): "MMRPAYL1", u64 header offset, u64 header size
 *   header (uncompressed, little endian): u32 version (1), u32 chunk count,
 *     u32 file count, u32 stamp length, u64 unpacked bytes (sum of file sizes),
 *     u64 stream bytes, stamp (ASCII), then per chunk: u64 file offset,
 *     u32 compressed size, u32 raw size
 *   chunk: one buffer compressed with the Windows Compression API (LZMS, bundled
 *     with Windows: cabinet.dll), independent of the other chunks. The
 *     concatenated raw chunks form a stream of records
 *     [u32 path length][path, UTF-8, '/' separated][u64 size][data].
 * Only the trailer and the small header are read at start-up (the stamp in it
 * is what the "update available" check compares); nothing is decompressed
 * before a build.
 *
 * Unpacked payload layout (under <game>\build\toolchain-tmp): toolchain\python,
 * toolchain\zig, src\ (tools, runtime, third_party). The game folder holds what
 * the build creates: out\port.exe, out\exefs, out\romfs, out\port.ini,
 * out\savedata, out\build.stamp.
 */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "protocol.h"

#define PATHLEN 1024
#define APP_TITLE L"Layton Miracle Mask Recomp"
#define DEFAULT_GAME_DIR L"Layton Miracle Mask Recomp"
#define PAYLOAD_TMP L"toolchain-tmp"          /* inside <game>\build */
#define MAX_GAME_PATH 120                     /* longest payload path + this stays below MAX_PATH */
#define EXTRACT_PCT 6                         /* share of the progress bar taken by unpacking */
#define BUILDER_STEPS_BUILD 6                 /* steps of builder.py build/rebuild (labels only) */
#define BUILDER_STEPS_REBUILD 3
#define NEED_BUILD ((ULONGLONG)3 << 30)       /* free space besides the unpacked tools */
#define NEED_REBUILD ((ULONGLONG)3 << 29)     /* (same figures as tools/builder.py) */

/* ---------------------------------------------------------------- paths */

static wchar_t g_root[PATHLEN];       /* folder of the exe (or --root) */
static wchar_t g_self[PATHLEN];       /* this exe (holds the payload) */
static wchar_t g_game[PATHLEN];
static wchar_t g_out[PATHLEN];        /* <game>\out */
static wchar_t g_build[PATHLEN];      /* <game>\build (intermediate files) */
static wchar_t g_tmp[PATHLEN];        /* <game>\build\toolchain-tmp (unpacked payload) */
static wchar_t g_src[PATHLEN];        /* <tmp>\src (cwd of the builder) */
static wchar_t g_python[PATHLEN];
static wchar_t g_builder[PATHLEN];
static wchar_t g_zig[PATHLEN];
static wchar_t g_exe[PATHLEN];        /* <game>\out\port.exe */
static wchar_t g_stamp[PATHLEN];      /* <game>\out\build.stamp */
static wchar_t g_code[PATHLEN];       /* <game>\out\exefs\code.bin */
static wchar_t g_buildlog[PATHLEN];   /* <game>\build.log (failed/cancelled builds only) */
static wchar_t g_log_override[PATHLEN];
static int g_has_log_override = 0;
static HANDLE g_echo = INVALID_HANDLE_VALUE;   /* headless: stdout of the caller */

static void join(wchar_t *out, const wchar_t *a, const wchar_t *b) {
    size_t n;
    lstrcpynW(out, a, PATHLEN);
    n = wcslen(out);
    if (n > 0 && out[n - 1] != L'\\' && n + 1 < PATHLEN) out[n++] = L'\\';
    lstrcpynW(out + n, b, (int)(PATHLEN - n));
}

static int file_exists(const wchar_t *p) {
    DWORD a = GetFileAttributesW(p);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static int dir_exists(const wchar_t *p) {
    DWORD a = GetFileAttributesW(p);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

static void narrow(const wchar_t *w, char *out, int n) {
    int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, n, NULL, NULL);
    if (k <= 0) out[0] = 0;
}

static void widen(const char *s, wchar_t *out, int n) {
    int k = MultiByteToWideChar(CP_UTF8, 0, s, -1, out, n);
    if (k <= 0) out[0] = 0;
}

/* Derives everything that depends on the game folder. */
static void set_game_dir(const wchar_t *dir) {
    wchar_t tmp[PATHLEN];
    size_t n;
    GetFullPathNameW(dir, PATHLEN, g_game, NULL);
    n = wcslen(g_game);
    while (n > 3 && g_game[n - 1] == L'\\') g_game[--n] = 0;
    join(g_out, g_game, L"out");
    join(g_build, g_game, L"build");
    join(g_tmp, g_build, PAYLOAD_TMP);
    join(g_src, g_tmp, L"src");
    join(tmp, g_tmp, L"toolchain\\python");
    join(g_python, tmp, L"python.exe");
    join(tmp, g_tmp, L"toolchain\\zig");
    join(g_zig, tmp, L"zig.exe");
    join(tmp, g_src, L"tools");
    join(g_builder, tmp, L"builder.py");
    join(g_exe, g_out, L"port.exe");
    join(g_stamp, g_out, L"build.stamp");
    join(tmp, g_out, L"exefs");
    join(g_code, tmp, L"code.bin");
    join(g_buildlog, g_game, L"build.log");
}

/* Finds the root (folder of the exe unless --root) and derives all paths; the
 * game folder starts as <root>\Layton Miracle Mask Recomp. */
static void init_paths(const wchar_t *root_override, const wchar_t *log_override) {
    wchar_t tmp[PATHLEN];
    DWORD n = GetModuleFileNameW(NULL, g_self, PATHLEN);
    if (n == 0 || n >= PATHLEN) g_self[0] = 0;
    if (root_override != NULL) {
        GetFullPathNameW(root_override, PATHLEN, g_root, NULL);
    } else {
        wchar_t *s;
        lstrcpynW(g_root, g_self, PATHLEN);
        s = wcsrchr(g_root, L'\\');
        if (s) *s = 0;
    }
    {   /* strip a trailing backslash (quoting of paths on command lines) */
        size_t k = wcslen(g_root);
        while (k > 3 && g_root[k - 1] == L'\\') g_root[--k] = 0;
    }
    if (log_override != NULL) {
        GetFullPathNameW(log_override, PATHLEN, g_log_override, NULL);
        g_has_log_override = 1;
    }
    join(tmp, g_root, DEFAULT_GAME_DIR);
    set_game_dir(tmp);
}

/* "\\?\" form of an absolute path (file operations on the unpacked payload do not
 * depend on MAX_PATH). */
static void long_path(const wchar_t *p, wchar_t *out, size_t n) {
    if (wcsncmp(p, L"\\\\?\\", 4) == 0) _snwprintf(out, n, L"%ls", p);
    else if (p[0] == L'\\' && p[1] == L'\\') _snwprintf(out, n, L"\\\\?\\UNC\\%ls", p + 2);
    else _snwprintf(out, n, L"\\\\?\\%ls", p);
    out[n - 1] = 0;
}

/* Creates a folder and its parents. 1 = exists afterwards. */
static int mkdir_p(const wchar_t *dir) {
    wchar_t lp[PATHLEN * 2];
    long_path(dir, lp, PATHLEN * 2);
    if (CreateDirectoryW(lp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS) return 1;
    if (GetLastError() == ERROR_PATH_NOT_FOUND) {
        wchar_t par[PATHLEN * 2], *s;
        lstrcpynW(par, dir, PATHLEN * 2);
        s = wcsrchr(par, L'\\');
        if (!s || s <= par + 2) return 0;
        *s = 0;
        if (!mkdir_p(par)) return 0;
        return CreateDirectoryW(lp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS;
    }
    return 0;
}

/* Deletes a folder tree (lp: "\\?\" path without trailing backslash). One pass. */
static void rm_tree_pass(const wchar_t *lp) {
    WIN32_FIND_DATAW fd;
    wchar_t pat[PATHLEN * 2], child[PATHLEN * 2];
    HANDLE h;
    _snwprintf(pat, PATHLEN * 2, L"%ls\\*", lp);
    pat[PATHLEN * 2 - 1] = 0;
    h = FindFirstFileW(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            _snwprintf(child, PATHLEN * 2, L"%ls\\%ls", lp, fd.cFileName);
            child[PATHLEN * 2 - 1] = 0;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                rm_tree_pass(child);
            } else if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                RemoveDirectoryW(child);            /* a link: never follow it */
            } else {
                if (fd.dwFileAttributes & (FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_HIDDEN |
                                           FILE_ATTRIBUTE_SYSTEM))
                    SetFileAttributesW(child, FILE_ATTRIBUTE_NORMAL);
                DeleteFileW(child);
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(lp);
}

/* Deletes a folder tree, retrying for a few seconds (just-killed processes
 * and antivirus scanners still hold handles for a moment). */
static void rm_tree(const wchar_t *dir) {
    wchar_t lp[PATHLEN * 2];
    int i;
    if (!dir_exists(dir)) return;
    long_path(dir, lp, PATHLEN * 2);
    for (i = 0; i < 40; i++) {
        rm_tree_pass(lp);
        if (!dir_exists(dir)) return;
        Sleep(250);
    }
}

/* ---------------------------------------------------------- game folder */

/* True if `path` is `base` or lies inside it (case-insensitive, full paths). */
static int path_within(const wchar_t *path, const wchar_t *base) {
    size_t n = wcslen(base);
    if (_wcsnicmp(path, base, n) != 0) return 0;
    return path[n] == 0 || path[n] == L'\\' || (n > 0 && base[n - 1] == L'\\');
}

/* Checks a folder as the target of a build. Returns 0 = usable (new/empty/
 * previous build), 1 = it already holds a built game (out\port.exe), -1 = refused
 * (reason in why). Creates the folder if missing (it is needed anyway). */
static int check_game_dir(const wchar_t *dir_in, wchar_t *why, size_t wn) {
    wchar_t dir[PATHLEN], p[PATHLEN];
    size_t n;
    GetFullPathNameW(dir_in, PATHLEN, dir, NULL);
    n = wcslen(dir);
    while (n > 3 && dir[n - 1] == L'\\') dir[--n] = 0;
    if (n > MAX_GAME_PATH) {
        _snwprintf(why, wn, L"The path of this folder is too long (%d characters, at most %d). "
                   L"Please choose a folder with a shorter path.", (int)n, MAX_GAME_PATH);
        return -1;
    }
    if (GetFileAttributesW(dir) != INVALID_FILE_ATTRIBUTES && !dir_exists(dir)) {
        _snwprintf(why, wn, L"This path is a file, not a folder.");
        return -1;
    }
    join(p, dir, L"out\\port.exe");
    if (file_exists(p)) return 1;
    if (dir_exists(dir)) {
        WIN32_FIND_DATAW fd;
        HANDLE h;
        join(p, dir, L"*");
        h = FindFirstFileW(p, &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                const wchar_t *f = fd.cFileName;
                if (wcscmp(f, L".") == 0 || wcscmp(f, L"..") == 0) continue;
                if (_wcsicmp(f, L"out") == 0 || _wcsicmp(f, L"build") == 0 ||
                    _wcsicmp(f, L"build.log") == 0) continue;
                FindClose(h);
                _snwprintf(why, wn, L"This folder already contains other files (for example "
                           L"\"%ls\"). The build creates and later deletes its own working "
                           L"files here, so please choose an empty folder (use \"Make New "
                           L"Folder\" in the dialog).", f);
                return -1;
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
    }
    SHCreateDirectoryExW(NULL, dir, NULL);
    join(p, dir, L".mm_write_test");
    {
        HANDLE h = CreateFileW(p, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (h == INVALID_HANDLE_VALUE) {
            _snwprintf(why, wn, L"This folder cannot be written to (Windows error %lu). "
                       L"Please choose a folder you can write to.", (unsigned long)GetLastError());
            return -1;
        }
        CloseHandle(h);
    }
    return 0;
}

/* Free bytes on the drive of `dir` (nearest existing parent); 0 if unknown. */
static ULONGLONG free_space(const wchar_t *dir) {
    wchar_t p[PATHLEN];
    ULARGE_INTEGER fb;
    lstrcpynW(p, dir, PATHLEN);
    while (p[0] && !dir_exists(p)) {
        wchar_t *s = wcsrchr(p, L'\\');
        if (!s) return 0;
        *s = 0;
        if (wcslen(p) == 2 && p[1] == L':') {   /* "D:" -> "D:\" */
            p[2] = L'\\';
            p[3] = 0;
            break;
        }
    }
    if (!p[0] || !GetDiskFreeSpaceExW(p, &fb, NULL, NULL)) return 0;
    return fb.QuadPart;
}

/* Environment for the builder: UTF-8 output; ZIG_EXE is set once the payload is
 * unpacked. -I on the Python command line already ignores PYTHON* variables. */
static void init_env(void) {
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
}

/* ------------------------------------------------------------- payload */

typedef struct {
    ULONGLONG off;
    DWORD comp, raw;
} PChunk;

static struct {
    int ok;
    DWORD nchunks, nfiles;
    ULONGLONG unpacked, stream;
    PChunk *ch;
    char stamp[130];                    /* build stamp of the bundled sources */
} g_pl;

static int read_at(HANDLE h, ULONGLONG off, void *buf, DWORD n) {
    LARGE_INTEGER li;
    DWORD got = 0;
    li.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) return 0;
    return ReadFile(h, buf, n, &got, NULL) && got == n;
}

static DWORD rd32(const BYTE *b) {
    DWORD v;
    memcpy(&v, b, 4);
    return v;
}

static ULONGLONG rd64(const BYTE *b) {
    ULONGLONG v;
    memcpy(&v, b, 8);
    return v;
}

/* Reads trailer + header of the payload at the end of this exe (a few hundred
 * bytes). g_pl.ok stays 0 for an exe without (or with a damaged) payload. */
static void payload_open(void) {
    HANDLE h;
    LARGE_INTEGER sz;
    BYTE tr[24], *hd = NULL;
    ULONGLONG hoff, hsize;
    DWORD i, slen;
    memset(&g_pl, 0, sizeof g_pl);
    h = CreateFileW(g_self, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 24 + 32) goto out;
    if (!read_at(h, (ULONGLONG)sz.QuadPart - 24, tr, 24)) goto out;
    if (memcmp(tr, "MMRPAYL1", 8) != 0) goto out;
    hoff = rd64(tr + 8);
    hsize = rd64(tr + 16);
    if (hsize < 32 || hsize > (1u << 22) || hoff + hsize + 24 != (ULONGLONG)sz.QuadPart) goto out;
    hd = (BYTE *)malloc((size_t)hsize);
    if (!hd || !read_at(h, hoff, hd, (DWORD)hsize)) goto out;
    if (rd32(hd) != 1) goto out;
    g_pl.nchunks = rd32(hd + 4);
    g_pl.nfiles = rd32(hd + 8);
    slen = rd32(hd + 12);
    g_pl.unpacked = rd64(hd + 16);
    g_pl.stream = rd64(hd + 24);
    if (slen >= sizeof g_pl.stamp || g_pl.nchunks == 0 || g_pl.nchunks > 100000 ||
        32 + (ULONGLONG)slen + (ULONGLONG)g_pl.nchunks * 16 != hsize)
        goto out;
    memcpy(g_pl.stamp, hd + 32, slen);
    g_pl.stamp[slen] = 0;
    g_pl.ch = (PChunk *)malloc(g_pl.nchunks * sizeof(PChunk));
    if (!g_pl.ch) goto out;
    for (i = 0; i < g_pl.nchunks; i++) {
        const BYTE *e = hd + 32 + slen + (size_t)i * 16;
        g_pl.ch[i].off = rd64(e);
        g_pl.ch[i].comp = rd32(e + 8);
        g_pl.ch[i].raw = rd32(e + 12);
        if (g_pl.ch[i].off + g_pl.ch[i].comp > hoff) goto out;
    }
    g_pl.ok = 1;
out:
    free(hd);
    CloseHandle(h);
}

/* NULL if the exe carries its payload, otherwise a message. */
static const wchar_t *install_problem(void) {
    if (!g_pl.ok)
        return L"This file is damaged or incomplete: the bundled build tools are missing.\n\n"
               L"Please download Layton Miracle Mask Recomp.exe again.";
    return NULL;
}

/* Windows Compression API (cabinet.dll, part of Windows): LZMS decompressor. */
typedef BOOL(WINAPI *CreateDecompressorFn)(DWORD, void *, HANDLE *);
typedef BOOL(WINAPI *DecompressFn)(HANDLE, const void *, SIZE_T, void *, SIZE_T, SIZE_T *);
typedef BOOL(WINAPI *CloseDecompressorFn)(HANDLE);
#define COMPRESS_ALGORITHM_LZMS 5

/* ---------------------------------------------------- task result/context */

typedef enum { T_CHECK, T_BUILD, T_REBUILD } TaskKind;

typedef struct {
    int ok;                  /* success (for build/rebuild: exit code 0 and @done seen) */
    DWORD exit_code;
    DWORD launch_error;      /* != 0: the process could not be started */
    int done_seen;
    char error[1024];        /* text of the last @error (UTF-8) */
    char last_line[1024];    /* last non-empty output line */
} TaskResult;

typedef void (*LineFn)(const char *line, void *ud);

typedef struct {
    HANDLE log;              /* --log file (streamed), INVALID_HANDLE_VALUE: none */
    char *mem;               /* the whole output in memory (for build.log on failure) */
    size_t mem_len, mem_cap;
    int mem_full;
    LineFn sink;
    void *sink_ud;
    TaskResult *res;
    int remap;               /* builder lines: shift steps/progress behind the unpacking step */
    int extra_steps;
} TaskCtx;

#define MEM_LOG_MAX (24u << 20)

static void log_write(HANDLE h, const char *s) {
    DWORD n;
    if (h == INVALID_HANDLE_VALUE) return;
    WriteFile(h, s, (DWORD)strlen(s), &n, NULL);
}

static void mem_add(TaskCtx *c, const char *s) {
    size_t n = strlen(s);
    if (c->mem_full) return;
    if (c->mem_len + n + 1 > MEM_LOG_MAX) {
        c->mem_full = 1;
        s = "... (output truncated)\r\n";
        n = strlen(s);
    }
    if (c->mem_len + n + 1 > c->mem_cap) {
        size_t cap = c->mem_cap ? c->mem_cap : 65536;
        char *m;
        while (cap < c->mem_len + n + 1) cap *= 2;
        m = (char *)realloc(c->mem, cap);
        if (!m) return;
        c->mem = m;
        c->mem_cap = cap;
    }
    memcpy(c->mem + c->mem_len, s, n);
    c->mem_len += n;
    c->mem[c->mem_len] = 0;
}

/* One final line of the task: log, memory, result, sink. */
static void ctx_emit(TaskCtx *c, const char *line) {
    pl_event e = pl_parse(line);
    if (c->log != INVALID_HANDLE_VALUE) {
        log_write(c->log, line);
        log_write(c->log, "\r\n");
    }
    mem_add(c, line);
    mem_add(c, "\r\n");
    if (g_echo != INVALID_HANDLE_VALUE) {
        log_write(g_echo, line);
        log_write(g_echo, "\r\n");
    }
    if (e.kind == PL_ERROR) lstrcpynA(c->res->error, e.text, sizeof c->res->error);
    else if (e.kind == PL_DONE) c->res->done_seen = 1;
    if (line[0] != 0) lstrcpynA(c->res->last_line, line, sizeof c->res->last_line);
    if (c->sink) c->sink(line, c->sink_ud);
}

static void ctx_error(TaskCtx *c, const char *msg) {
    char l[1200];
    _snprintf(l, sizeof l, "@error %s", msg);
    l[sizeof l - 1] = 0;
    ctx_emit(c, l);
}

/* A line from the builder: steps and progress are moved behind the launcher's
 * own step 1 (unpacking the build tools). */
static void task_line(const char *line, void *ud) {
    TaskCtx *c = (TaskCtx *)ud;
    char tmp[1200];
    if (c->remap) {
        pl_event e = pl_parse(line);
        if (e.kind == PL_STEP) {
            _snprintf(tmp, sizeof tmp, "@step %d/%d %s", e.n + c->extra_steps,
                      e.m + c->extra_steps, e.text);
            tmp[sizeof tmp - 1] = 0;
            line = tmp;
        } else if (e.kind == PL_PROGRESS) {
            _snprintf(tmp, sizeof tmp, "@progress %d",
                      EXTRACT_PCT + e.pct * (100 - EXTRACT_PCT) / 100);
            line = tmp;
        }
    }
    ctx_emit(c, line);
}

/* ------------------------------------------------------- child process */

static volatile HANDLE g_job = NULL;     /* job of the running child tree */
static volatile LONG g_cancel = 0;

static void kill_child_tree(void) {
    HANDLE j = g_job;
    InterlockedExchange(&g_cancel, 1);
    if (j != NULL) TerminateJobObject(j, 1);
}

static void append_arg(wchar_t *cmd, size_t cap, const wchar_t *arg) {
    size_t n = wcslen(cmd);
    if (n + 4 + wcslen(arg) >= cap) return;
    if (n > 0) cmd[n++] = L' ';
    cmd[n++] = L'"';
    wcscpy(cmd + n, arg);
    n += wcslen(arg);
    cmd[n++] = L'"';
    cmd[n] = 0;
}

/* Runs cmdline with stdout+stderr piped line by line to fn. The child (and
 * everything it starts) lives in a Job object: kill_child_tree() ends exactly
 * this tree, and it dies with the launcher. Returns 0 if the process ran
 * (exit code in *code), else the Win32 error. */
static DWORD run_child(const wchar_t *cmdline, const wchar_t *cwd, LineFn fn, void *ud,
                       DWORD *code) {
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE rd = NULL, wr = NULL, nul;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    wchar_t cmd[8192];
    HANDLE job;
    DWORD err = 0;
    char buf[8192], line[16384];
    size_t ll = 0;

    *code = 1;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return GetLastError();
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                      OPEN_EXISTING, 0, NULL);
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = wr;
    si.hStdError = wr;
    lstrcpynW(cmd, cmdline, 8192);

    job = CreateJobObjectW(NULL, NULL);
    if (job != NULL) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
        memset(&li, 0, sizeof li);
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
    }
    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED,
                        NULL, cwd, &si, &pi)) {
        err = GetLastError();
        CloseHandle(rd);
        CloseHandle(wr);
        if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        if (job) CloseHandle(job);
        return err ? err : ERROR_GEN_FAILURE;
    }
    if (job != NULL) AssignProcessToJobObject(job, pi.hProcess);
    g_job = job;
    if (g_cancel && job != NULL) TerminateJobObject(job, 1);   /* cancelled meanwhile */
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    CloseHandle(wr);                      /* only the child holds the write end now */
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);

    for (;;) {
        DWORD n, i;
        if (!ReadFile(rd, buf, sizeof buf, &n, NULL) || n == 0) break;
        for (i = 0; i < n; i++) {
            char c = buf[i];
            if (c == '\n') {
                if (ll > 0 && line[ll - 1] == '\r') ll--;
                line[ll] = 0;
                fn(line, ud);
                ll = 0;
            } else if (ll < sizeof line - 1) {
                line[ll++] = c;
            }
        }
    }
    if (ll > 0) {
        line[ll] = 0;
        fn(line, ud);
    }
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, code);
    CloseHandle(pi.hProcess);
    g_job = NULL;
    if (job) CloseHandle(job);
    return 0;
}

/* -------------------------------------------------------- unpacking */

typedef struct {
    const wchar_t *dest;                /* folder the payload is unpacked into */
    int st;                             /* 0 path length, 1 path, 2 size, 3 file data */
    BYTE buf[1100];
    DWORD have, need;
    DWORD pathlen;
    char path[1100];
    HANDLE f;
    ULONGLONG remain;
    wchar_t lastdir[PATHLEN * 2];
    DWORD files;
    char err[300];
} Extractor;

static int ex_fail(Extractor *x, const char *what, DWORD winerr) {
    if (winerr) _snprintf(x->err, sizeof x->err, "%s (Windows error %lu)", what,
                          (unsigned long)winerr);
    else _snprintf(x->err, sizeof x->err, "%s", what);
    x->err[sizeof x->err - 1] = 0;
    return 0;
}

static int ex_open(Extractor *x, ULONGLONG size) {
    wchar_t rel[1100], full[PATHLEN * 2], dir[PATHLEN * 2], lp[PATHLEN * 2], *s, *d;
    widen(x->path, rel, 1100);
    if (rel[0] == 0 || rel[0] == L'/' || rel[0] == L'\\' || wcschr(rel, L':') ||
        wcsstr(rel, L".."))
        return ex_fail(x, "the payload contains an invalid file name", 0);
    for (d = rel; *d; d++)
        if (*d == L'/') *d = L'\\';
    _snwprintf(full, PATHLEN * 2, L"%ls\\%ls", x->dest, rel);
    full[PATHLEN * 2 - 1] = 0;
    lstrcpynW(dir, full, PATHLEN * 2);
    s = wcsrchr(dir, L'\\');
    if (s) *s = 0;
    if (wcscmp(dir, x->lastdir) != 0) {
        if (!mkdir_p(dir)) return ex_fail(x, "cannot create a folder", GetLastError());
        lstrcpynW(x->lastdir, dir, PATHLEN * 2);
    }
    long_path(full, lp, PATHLEN * 2);
    x->f = CreateFileW(lp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (x->f == INVALID_HANDLE_VALUE) {
        x->f = NULL;
        return ex_fail(x, "cannot create a file", GetLastError());
    }
    x->remain = size;
    return 1;
}

static int ex_feed(Extractor *x, const BYTE *p, size_t n) {
    while (n > 0) {
        if (x->st == 3) {
            DWORD k = (DWORD)(n < x->remain ? n : x->remain), w = 0;
            if (k > 0 && (!WriteFile(x->f, p, k, &w, NULL) || w != k))
                return ex_fail(x, "cannot write a file (disk full?)", GetLastError());
            p += k;
            n -= k;
            x->remain -= k;
            if (x->remain == 0) {
                CloseHandle(x->f);
                x->f = NULL;
                x->files++;
                x->st = 0;
                x->need = 4;
                x->have = 0;
            }
            continue;
        }
        {
            size_t take = x->need - x->have;
            if (take > n) take = n;
            memcpy(x->buf + x->have, p, take);
            x->have += (DWORD)take;
            p += take;
            n -= take;
        }
        if (x->have < x->need) continue;
        if (x->st == 0) {
            x->pathlen = rd32(x->buf);
            if (x->pathlen == 0 || x->pathlen >= sizeof x->path)
                return ex_fail(x, "the payload is damaged (bad name length)", 0);
            x->st = 1;
            x->need = x->pathlen;
            x->have = 0;
        } else if (x->st == 1) {
            memcpy(x->path, x->buf, x->pathlen);
            x->path[x->pathlen] = 0;
            x->st = 2;
            x->need = 8;
            x->have = 0;
        } else {
            ULONGLONG size = rd64(x->buf);
            x->have = 0;
            if (!ex_open(x, size)) return 0;
            if (size == 0) {
                CloseHandle(x->f);
                x->f = NULL;
                x->files++;
                x->st = 0;
                x->need = 4;
            } else {
                x->st = 3;
            }
        }
    }
    return 1;
}

/* Unpacks the payload into dest (progress lines go to the task). On failure the
 * reason is in err and the return value is 0. */
static int extract_payload(const wchar_t *dest, TaskCtx *ctx, char *err, size_t en) {
    HANDLE exe = INVALID_HANDLE_VALUE, dec_dll;
    CreateDecompressorFn create_dec;
    DecompressFn decompress;
    CloseDecompressorFn close_dec;
    BYTE *comp = NULL, *raw = NULL;
    DWORD i, maxc = 0, maxr = 0;
    Extractor *x = NULL;
    int ok = 0;
    DWORD t0 = GetTickCount();
    char l[300];

    err[0] = 0;
    dec_dll = LoadLibraryExW(L"cabinet.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dec_dll) dec_dll = LoadLibraryW(L"cabinet.dll");
    create_dec = dec_dll ? (CreateDecompressorFn)GetProcAddress(dec_dll, "CreateDecompressor") : NULL;
    decompress = dec_dll ? (DecompressFn)GetProcAddress(dec_dll, "Decompress") : NULL;
    close_dec = dec_dll ? (CloseDecompressorFn)GetProcAddress(dec_dll, "CloseDecompressor") : NULL;
    if (!create_dec || !decompress || !close_dec) {
        _snprintf(err, en, "the Windows compression library (cabinet.dll) is not available");
        goto out;
    }
    exe = CreateFileW(g_self, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                      NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (exe == INVALID_HANDLE_VALUE) {
        _snprintf(err, en, "cannot read the launcher file itself (Windows error %lu)",
                  (unsigned long)GetLastError());
        goto out;
    }
    for (i = 0; i < g_pl.nchunks; i++) {
        if (g_pl.ch[i].comp > maxc) maxc = g_pl.ch[i].comp;
        if (g_pl.ch[i].raw > maxr) maxr = g_pl.ch[i].raw;
    }
    comp = (BYTE *)malloc(maxc);
    raw = (BYTE *)malloc(maxr);
    x = (Extractor *)calloc(1, sizeof *x);
    if (!comp || !raw || !x) {
        _snprintf(err, en, "not enough memory to unpack the build tools");
        goto out;
    }
    x->dest = dest;
    x->need = 4;
    if (!mkdir_p(dest)) {
        _snprintf(err, en, "cannot create the folder for the build tools (Windows error %lu)",
                  (unsigned long)GetLastError());
        goto out;
    }
    for (i = 0; i < g_pl.nchunks; i++) {
        HANDLE dec = NULL;
        SIZE_T used = 0;
        BOOL dok;
        if (g_cancel) {
            _snprintf(err, en, "cancelled");
            goto out;
        }
        if (!read_at(exe, g_pl.ch[i].off, comp, g_pl.ch[i].comp)) {
            _snprintf(err, en, "cannot read the bundled build tools (damaged file?)");
            goto out;
        }
        if (!create_dec(COMPRESS_ALGORITHM_LZMS, NULL, &dec)) {
            _snprintf(err, en, "cannot start the decompressor (Windows error %lu)",
                      (unsigned long)GetLastError());
            goto out;
        }
        dok = decompress(dec, comp, g_pl.ch[i].comp, raw, g_pl.ch[i].raw, &used);
        close_dec(dec);
        if (!dok || used != g_pl.ch[i].raw) {
            _snprintf(err, en, "the bundled build tools are damaged (decompression failed, "
                      "Windows error %lu)", (unsigned long)GetLastError());
            goto out;
        }
        if (!ex_feed(x, raw, used)) {
            _snprintf(err, en, "%s", x->err);
            goto out;
        }
        _snprintf(l, sizeof l, "@progress %d", (int)((i + 1) * EXTRACT_PCT / g_pl.nchunks));
        ctx_emit(ctx, l);
    }
    if (x->st != 0 || x->have != 0 || x->files != g_pl.nfiles) {
        _snprintf(err, en, "the bundled build tools are incomplete (%lu of %lu files)",
                  (unsigned long)x->files, (unsigned long)g_pl.nfiles);
        goto out;
    }
    _snprintf(l, sizeof l, "unpacked %lu files (%.0f MiB) in %.1f s",
              (unsigned long)x->files, (double)g_pl.unpacked / 1048576.0,
              (GetTickCount() - t0) / 1000.0);
    ctx_emit(ctx, l);
    ok = 1;
out:
    if (x && x->f) CloseHandle(x->f);
    free(x);
    free(comp);
    free(raw);
    if (exe != INVALID_HANDLE_VALUE) CloseHandle(exe);
    if (dec_dll) FreeLibrary(dec_dll);
    err[en - 1] = 0;
    return ok;
}

/* ------------------------------------------------------- dump check */

/* Quick check of the dump (same rules as tools/builder.py check_dump, minus the
 * code hash, which only tells tested from untested versions): catches the usual
 * mistakes before anything is unpacked. The builder checks again, in full. */
static int check_dump_c(TaskCtx *c, const wchar_t *dump) {
    HANDLE h;
    LARGE_INTEGER fsz;
    BYTE head[0x200], ncch[0x200], exefs[0x200], magic[4];
    char m[1200], d8[PATHLEN * 3], product[17];
    DWORD got;
    ULONGLONG p0_off, p0_size, mu_ncsd, mu, exefs_off, romfs_off, romfs_size, size;
    const char *region;
    h = CreateFileW(dump, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &fsz)) {
        narrow(dump, d8, sizeof d8);
        _snprintf(m, sizeof m, "The file does not exist: %s", d8);
        m[sizeof m - 1] = 0;
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        ctx_error(c, m);
        return 0;
    }
    size = (ULONGLONG)fsz.QuadPart;
#define FAIL(txt) do { CloseHandle(h); ctx_error(c, txt); return 0; } while (0)
    if (!ReadFile(h, head, 0x200, &got, NULL) || got < 0x200)
        FAIL("The file is too small to be a 3DS cartridge dump.");
    if (memcmp(head + 0x100, "NCSD", 4) != 0) {
        if (memcmp(head + 0x100, "NCCH", 4) == 0)
            FAIL("This is a single NCCH/CXI partition, not a full cartridge dump. Please dump "
                 "the whole cartridge as a decrypted .3ds file (e.g. with GodMode9).");
        if (rd32(head) == 0x2020)
            FAIL("This is a CIA file (installable title), not a cartridge dump. Please dump the "
                 "cartridge as a decrypted .3ds file (e.g. with GodMode9).");
        FAIL("This is not a 3DS cartridge dump (.3ds). No NCSD header found.");
    }
    mu_ncsd = (ULONGLONG)0x200 << (head[0x188 + 6] & 31);
    p0_off = (ULONGLONG)rd32(head + 0x120) * mu_ncsd;
    p0_size = (ULONGLONG)rd32(head + 0x124) * mu_ncsd;
    if (p0_size == 0 || p0_off < 0x200) FAIL("The cartridge dump has no game partition.");
    if (p0_off + 0x200 > size)
        FAIL("The dump is incomplete (file ends before the game partition).");
    if (!read_at(h, p0_off, ncch, 0x200) || memcmp(ncch + 0x100, "NCCH", 4) != 0)
        FAIL("Partition 0 of the dump is not a valid NCCH (bad or corrupted dump).");
    memcpy(product, ncch + 0x150, 16);
    product[16] = 0;
    if (strlen(product) != 10 || strncmp(product, "CTR-P-AKK", 9) != 0) {
        _snprintf(m, sizeof m, "This is not a supported game (found product code '%s', title ID "
                  "%016llX; expected Professor Layton and the Miracle Mask, product code "
                  "CTR-P-AKK + region letter).", product, (unsigned long long)rd64(ncch + 0x118));
        m[sizeof m - 1] = 0;
        FAIL(m);
    }
    mu = (ULONGLONG)0x200 << (ncch[0x188 + 6] & 31);
    exefs_off = (ULONGLONG)rd32(ncch + 0x1A0) * mu;
    romfs_off = (ULONGLONG)rd32(ncch + 0x1B0) * mu;
    romfs_size = (ULONGLONG)rd32(ncch + 0x1B4) * mu;
    if (exefs_off == 0 || romfs_off == 0)
        FAIL("The game partition has no ExeFS/RomFS (bad or corrupted dump).");
    if (p0_off + romfs_off + romfs_size > size)
        FAIL("The dump is incomplete (file ends inside the game data). Please dump the "
             "cartridge again.");
    if (!read_at(h, p0_off + exefs_off, exefs, 0x200) ||
        !read_at(h, p0_off + romfs_off, magic, 4))
        FAIL("The dump cannot be read (bad or corrupted dump).");
    if (memcmp(exefs, ".code\0\0\0", 8) != 0 || memcmp(magic, "IVFC", 4) != 0)
        FAIL("The dump is encrypted. Please create a decrypted dump (GodMode9: dump the "
             "cartridge, then use 'Decrypt file (...)' on the .3ds) and select that file.");
#undef FAIL
    CloseHandle(h);
    switch (product[9]) {
    case 'P': region = "European"; break;
    case 'E': region = "North American"; break;
    case 'J': region = "Japanese"; break;
    case 'K': region = "Korean"; break;
    case 'C': region = "Chinese"; break;
    case 'W': region = "Taiwanese"; break;
    default: region = "unknown region"; break;
    }
    _snprintf(m, sizeof m, "OK: Professor Layton and the Miracle Mask (%s), %s version, %.1f MiB",
              product, region, (double)size / 1048576.0);
    m[sizeof m - 1] = 0;
    ctx_emit(c, m);
    return 1;
}

/* --------------------------------------------------------------- tasks */

static void make_dirs(const wchar_t *dir) {
    SHCreateDirectoryExW(NULL, dir, NULL);
}

static void write_file_bytes(const wchar_t *path, const char *data, size_t n) {
    HANDLE h = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD w;
    if (h == INVALID_HANDLE_VALUE) return;
    if (n > 0) WriteFile(h, data, (DWORD)n, &w, NULL);
    CloseHandle(h);
}

/* The one code path behind every button and every headless mode. */
static void run_task(TaskKind kind, const wchar_t *dump, LineFn sink, void *sink_ud,
                     TaskResult *res) {
    wchar_t cmd[8192];
    TaskCtx ctx;
    char u8[PATHLEN * 3], l[400];
    int build_kind = kind != T_CHECK;
    int touched = 0;                    /* the payload was (or is being) unpacked */

    memset(res, 0, sizeof *res);
    memset(&ctx, 0, sizeof ctx);
    InterlockedExchange(&g_cancel, 0);
    res->exit_code = 1;
    ctx.log = INVALID_HANDLE_VALUE;
    ctx.sink = sink;
    ctx.sink_ud = sink_ud;
    ctx.res = res;
    ctx.extra_steps = 1;
    if (g_has_log_override) {
        wchar_t dir[PATHLEN], *s;
        lstrcpynW(dir, g_log_override, PATHLEN);
        s = wcsrchr(dir, L'\\');
        if (s) {
            *s = 0;
            make_dirs(dir);
        }
        ctx.log = CreateFileW(g_log_override, GENERIC_WRITE, FILE_SHARE_READ, NULL,
                              CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    }

    if (kind == T_CHECK) {
        res->exit_code = check_dump_c(&ctx, dump) ? 0 : 1;
        res->ok = res->exit_code == 0;
        goto finish;
    }
    if (kind == T_BUILD && !check_dump_c(&ctx, dump)) goto cleanup;
    if (install_problem()) {
        ctx_error(&ctx, "The launcher file is damaged: the bundled build tools are missing.");
        goto cleanup;
    }
    {   /* free space: unpacked tools + the build itself */
        ULONGLONG need = g_pl.stream + (kind == T_BUILD ? NEED_BUILD : NEED_REBUILD);
        ULONGLONG fr = free_space(g_game);
        if (fr != 0 && fr < need) {
            char e[300];
            narrow(g_game, u8, sizeof u8);
            _snprintf(e, sizeof e, "Not enough disk space for %s: %.1f GB free, about %.1f GB "
                      "needed.", u8, (double)fr / 1e9, (double)need / 1e9);
            e[sizeof e - 1] = 0;
            ctx_error(&ctx, e);
            goto cleanup;
        }
    }

    /* step 1: unpack the build tools into <game>\build\toolchain-tmp */
    touched = 1;
    rm_tree(g_tmp);                     /* leftover of a crashed run */
    _snprintf(l, sizeof l, "@step 1/%d Unpacking the build tools",
              1 + (kind == T_BUILD ? BUILDER_STEPS_BUILD : BUILDER_STEPS_REBUILD));
    ctx_emit(&ctx, l);
    ctx_emit(&ctx, "@progress 0");
    narrow(g_tmp, u8, sizeof u8);
    _snprintf(l, sizeof l, "unpacking the build tools to %s (deleted again afterwards)", u8);
    ctx_emit(&ctx, l);
    {
        char err[400];
        if (!extract_payload(g_tmp, &ctx, err, sizeof err)) {
            if (!g_cancel) {
                char e[500];
                _snprintf(e, sizeof e, "Could not unpack the build tools: %s", err);
                e[sizeof e - 1] = 0;
                ctx_error(&ctx, e);
            }
            goto cleanup;
        }
    }
    if (g_cancel) goto cleanup;

    SetEnvironmentVariableW(L"ZIG_EXE", g_zig);
    lstrcpynW(cmd, L"", 8192);
    append_arg(cmd, 8192, g_python);
    wcscat(cmd, L" -I -u");
    append_arg(cmd, 8192, g_builder);
    if (kind == T_BUILD) {
        wcscat(cmd, L" build");
        append_arg(cmd, 8192, dump);
        wcscat(cmd, L" --game");
        append_arg(cmd, 8192, g_game);
        wcscat(cmd, L" --release");
    } else {
        wcscat(cmd, L" rebuild --game");
        append_arg(cmd, 8192, g_game);
        wcscat(cmd, L" --release");
    }
    narrow(cmd, u8, sizeof u8);
    {
        char *line = (char *)malloc(strlen(u8) + 32);
        if (line) {
            _snprintf(line, strlen(u8) + 32, "> launcher: %s", u8);
            line[strlen(u8) + 31] = 0;
            ctx_emit(&ctx, line);
            free(line);
        }
    }
    ctx.remap = 1;
    res->launch_error = run_child(cmd, g_src, task_line, &ctx, &res->exit_code);
    ctx.remap = 0;
    if (res->launch_error != 0) {
        _snprintf(l, sizeof l, "launcher: cannot start the build tool (Windows error %lu)",
                  (unsigned long)res->launch_error);
        l[sizeof l - 1] = 0;
        ctx_emit(&ctx, l);
    }
    res->ok = res->launch_error == 0 && res->exit_code == 0 && res->done_seen;

cleanup:
    if (touched) {                      /* success, failure and cancel alike */
        rm_tree(g_tmp);
        rm_tree(g_build);               /* intermediate files; empty after a success */
    }
    if (build_kind && !g_has_log_override) {
        if (res->ok) {
            DeleteFileW(g_buildlog);
        } else if (ctx.mem) {
            make_dirs(g_game);
            write_file_bytes(g_buildlog, ctx.mem, ctx.mem_len);
        }
    }
finish:
    if (ctx.log != INVALID_HANDLE_VALUE) CloseHandle(ctx.log);
    free(ctx.mem);
}

/* ---------------------------------------------------------- game state */

enum { ST_NOTBUILT, ST_DUMPOK, ST_CHECKING, ST_BUILDING, ST_READY, ST_UPDATE, ST_BROKEN };

static int read_first_line(const wchar_t *path, char *out, size_t n) {
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD got = 0;
    size_t i;
    if (h == INVALID_HANDLE_VALUE) return 0;
    if (!ReadFile(h, out, (DWORD)(n - 1), &got, NULL)) got = 0;
    CloseHandle(h);
    out[got] = 0;
    for (i = 0; i < got; i++)
        if (out[i] == '\r' || out[i] == '\n') {
            out[i] = 0;
            break;
        }
    return 1;
}

/* not built / ready / update. The stamp of the bundled sources (stored in the
 * payload header) is compared with the one written next to the built game. */
static int compute_state(void) {
    char have[256];
    if (!file_exists(g_exe)) return ST_NOTBUILT;
    if (!g_pl.ok || g_pl.stamp[0] == 0) return ST_READY;      /* cannot tell: do not nag */
    if (!read_first_line(g_stamp, have, sizeof have) || strcmp(have, g_pl.stamp) != 0) {
        if (!file_exists(g_code)) return ST_READY;          /* no kept code: cannot update */
        return ST_UPDATE;
    }
    return ST_READY;
}

/* ------------------------------------------------------------ headless */

/* stdout of the caller if it gave one (pipe/file), else the parent's console. */
static void init_echo(void) {
    HANDLE o = GetStdHandle(STD_OUTPUT_HANDLE);
    if (o != NULL && o != INVALID_HANDLE_VALUE && GetFileType(o) != FILE_TYPE_UNKNOWN) {
        g_echo = o;
    } else if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        HANDLE con = CreateFileW(L"CONOUT$", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 NULL, OPEN_EXISTING, 0, NULL);
        if (con != INVALID_HANDLE_VALUE) g_echo = con;
    }
}

static void headless_msg(const char *m) {
    if (g_echo != INVALID_HANDLE_VALUE) {
        log_write(g_echo, m);
        log_write(g_echo, "\r\n");
    }
}

static int headless_main(int argc, wchar_t **argv) {
    const wchar_t *root = NULL, *log = NULL, *dump = NULL, *mode = NULL, *game = NULL;
    TaskResult r;
    int i;
    TaskKind kind;
    for (i = 1; i < argc; i++) {
        if (wcscmp(argv[i], L"--root") == 0 && i + 1 < argc) root = argv[++i];
        else if (wcscmp(argv[i], L"--log") == 0 && i + 1 < argc) log = argv[++i];
        else if (wcscmp(argv[i], L"--game") == 0 && i + 1 < argc) game = argv[++i];
        else if (wcsncmp(argv[i], L"--headless-", 11) == 0) {
            mode = argv[i] + 11;
            if ((wcscmp(mode, L"build") == 0 || wcscmp(mode, L"check") == 0) && i + 1 < argc)
                dump = argv[++i];
        }
    }
    init_paths(root, log);
    if (game != NULL) set_game_dir(game);
    init_env();
    init_echo();
    payload_open();
    if (mode == NULL) return 2;
    if (wcscmp(mode, L"status") == 0) {
        int st;
        if (install_problem()) return 3;
        st = compute_state();
        return st == ST_READY ? 0 : (st == ST_UPDATE ? 10 : 11);
    }
    if (wcscmp(mode, L"build") == 0 && dump) kind = T_BUILD;
    else if (wcscmp(mode, L"check") == 0 && dump) kind = T_CHECK;
    else if (wcscmp(mode, L"rebuild") == 0) kind = T_REBUILD;
    else return 2;
    if (kind != T_CHECK && install_problem()) {
        headless_msg("@error The launcher file is damaged: the bundled build tools are missing.");
        return 3;
    }
    if (kind == T_BUILD) {
        wchar_t why[1024];
        if (check_game_dir(g_game, why, 1024) < 0) {
            char u8[2048], m[2100];
            narrow(why, u8, sizeof u8);
            _snprintf(m, sizeof m, "@error %s", u8);
            m[sizeof m - 1] = 0;
            headless_msg(m);
            return 4;
        }
    }
    run_task(kind, dump, NULL, NULL, &r);
    return r.ok ? 0 : 1;
}

/* ----------------------------------------------------------------- GUI */

#define WM_APP_LINE (WM_APP + 1)   /* lParam: malloc'ed UTF-8 line */
#define WM_APP_END (WM_APP + 2)    /* worker finished; result in g_result */

enum { ID_SELECT = 101, ID_BUILD, ID_PLAY, ID_UPDATE, ID_CANCEL, ID_LOG, ID_CHANGE, ID_OPEN };
#define NBTN 8

static HWND g_hwnd, g_title, g_info, g_status, g_prog, g_log, g_folder;
static HWND g_btn[NBTN];             /* indexed by ID - ID_SELECT */
static HFONT g_font, g_font_title, g_font_mono;
static int g_dpi = 96;
static int g_state = ST_NOTBUILT;
static int g_log_visible = 0;
static wchar_t g_dump[PATHLEN];
static wchar_t g_step[256];
static int g_pct = 0;
static TaskKind g_task_kind;
static wchar_t g_task_dump[PATHLEN];
static TaskResult g_result;
static HANDLE g_thread = NULL;

#define S(x) MulDiv((x), g_dpi, 96)
#define CLIENT_W 640

static int get_dpi(HWND h) {
    typedef UINT(WINAPI * GetDpiForWindowFn)(HWND);
    GetDpiForWindowFn fn =
        (GetDpiForWindowFn)GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow");
    if (fn && h) return (int)fn(h);
    {
        HDC dc = GetDC(NULL);
        int d = GetDeviceCaps(dc, LOGPIXELSX);
        ReleaseDC(NULL, dc);
        return d > 0 ? d : 96;
    }
}

static void make_fonts(void) {
    if (g_font) DeleteObject(g_font);
    if (g_font_title) DeleteObject(g_font_title);
    if (g_font_mono) DeleteObject(g_font_mono);
    g_font = CreateFontW(-MulDiv(9, g_dpi, 72), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET,
                         0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_font_title = CreateFontW(-MulDiv(15, g_dpi, 72), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0,
                               DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_font_mono = CreateFontW(-MulDiv(8, g_dpi, 72), 0, 0, 0, FW_NORMAL, 0, 0, 0,
                              DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Consolas");
}

static void set_fonts(void) {
    int i;
    SendMessageW(g_title, WM_SETFONT, (WPARAM)g_font_title, TRUE);
    SendMessageW(g_info, WM_SETFONT, (WPARAM)g_font, TRUE);
    SendMessageW(g_status, WM_SETFONT, (WPARAM)g_font, TRUE);
    SendMessageW(g_log, WM_SETFONT, (WPARAM)g_font_mono, TRUE);
    SendMessageW(g_folder, WM_SETFONT, (WPARAM)g_font, TRUE);
    for (i = 0; i < NBTN; i++) SendMessageW(g_btn[i], WM_SETFONT, (WPARAM)g_font, TRUE);
}

static void msg_box(const wchar_t *text, UINT flags) {
    MessageBoxW(g_hwnd, text, APP_TITLE, flags);
}

static const wchar_t *base_name(const wchar_t *p) {
    const wchar_t *s = wcsrchr(p, L'\\');
    return s ? s + 1 : p;
}

/* Text of the explanation for the current state. */
static void state_text(wchar_t *info, size_t n, wchar_t *status, size_t sn) {
    status[0] = 0;
    switch (g_state) {
    case ST_NOTBUILT:
        _snwprintf(info, n,
                   L"You need a decrypted dump of your own copy of the game (.3ds or .cci).\n\n"
                   L"The build takes a few minutes. About 3.5 GB of free space is required "
                   L"while it runs (the game itself needs 1.6 GB afterwards).");
        {
            ULONGLONG fr = free_space(g_game);
            if (fr) _snwprintf(status, sn, L"Free space on the drive of the game folder: %.1f GB",
                               (double)fr / 1e9);
        }
        break;
    case ST_CHECKING:
        _snwprintf(info, n, L"Checking the dump ...");
        lstrcpynW(status, g_dump, (int)sn);
        break;
    case ST_DUMPOK:
        _snwprintf(info, n,
                   L"The dump is valid.\n\nClick Build to create the game "
                   L"in the game folder below. This takes a few minutes and about 3.5 GB of free "
                   L"disk space while it runs. The dump is only read, never copied.");
        lstrcpynW(status, g_dump, (int)sn);
        break;
    case ST_BUILDING:
        _snwprintf(info, n,
                   L"Building the game. This takes a few minutes and keeps the processor busy; "
                   L"you can leave this window open and do something else.");
        _snwprintf(status, sn, L"%ls  (%d %%)", g_step, g_pct);
        break;
    case ST_READY:
        _snwprintf(info, n,
                   L"The game is ready.\n\nSettings (resolution, texture filter, fullscreen, "
                   L"volume): right-click in the game window or press F1.\n\n"
                   L"Saves and settings are kept in the \"out\" folder inside the game folder "
                   L"(savedata, port.ini). You can also start the game directly from "
                   L"out\\port.exe there; the folder holds nothing else that the game needs.");
        break;
    case ST_UPDATE:
        _snwprintf(info, n,
                   L"This version of the launcher brings a newer game build. Updating rebuilds "
                   L"the game from the game data kept on this PC; it does not ask for your dump "
                   L"again and takes a few minutes. Your saves and settings stay.\n\n"
                   L"You can also keep playing the current build.");
        break;
    default:
        _snwprintf(info, n, L"%ls", install_problem() ? install_problem() : L"");
        break;
    }
    info[n - 1] = 0;
    status[sn - 1] = 0;
}

static void place_buttons(int *ids, const wchar_t **labels, const int *widths, int count,
                          int primary) {
    int x = S(20), y, i, b;
    RECT rc;
    GetClientRect(g_hwnd, &rc);
    y = S(252);
    for (b = 0; b < 5; b++) ShowWindow(g_btn[b], SW_HIDE);
    for (i = 0; i < count; i++) {
        HWND h = g_btn[ids[i] - ID_SELECT];
        SetWindowTextW(h, labels[i]);
        SetWindowPos(h, NULL, x, y, S(widths[i]), S(32), SWP_NOZORDER | SWP_SHOWWINDOW);
        SendMessageW(h, BM_SETSTYLE, i == primary ? BS_DEFPUSHBUTTON : BS_PUSHBUTTON, TRUE);
        x += S(widths[i]) + S(10);
    }
}

/* Applies the current state to all controls and the window size. */
static void update_ui(void) {
    wchar_t info[1400], status[PATHLEN + 64], folder[PATHLEN + 100];
    int cw = S(CLIENT_W), ch;
    RECT wr, cr;
    int busy = g_state == ST_CHECKING || g_state == ST_BUILDING;
    int log_has_text = GetWindowTextLengthW(g_log) > 0;
    int showlog_btn = g_state == ST_BUILDING || log_has_text;

    state_text(info, 1400, status, PATHLEN + 64);
    SetWindowTextW(g_info, info);
    SetWindowTextW(g_status, status);
    SetWindowPos(g_title, NULL, S(20), S(14), cw - S(40), S(30), SWP_NOZORDER);
    SetWindowPos(g_info, NULL, S(20), S(54), cw - S(40), S(110), SWP_NOZORDER);
    SetWindowPos(g_status, NULL, S(20), S(166), cw - S(40), S(20), SWP_NOZORDER);
    SetWindowPos(g_prog, NULL, S(20), S(190), cw - S(40), S(18), SWP_NOZORDER);
    {   /* game folder row */
        ULONGLONG fr = 0;
        int can_change = g_state == ST_NOTBUILT || g_state == ST_DUMPOK;
        int has_game = g_state == ST_READY || g_state == ST_UPDATE;
        int show = g_state != ST_BROKEN;
        (void)fr;
        _snwprintf(folder, PATHLEN + 100, L"Game folder: %ls", g_game);
        folder[PATHLEN + 99] = 0;
        SetWindowTextW(g_folder, folder);
        SetWindowPos(g_folder, NULL, S(20), S(220), cw - S(40) - S(220), S(22),
                     SWP_NOZORDER | (show ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
        SetWindowTextW(g_btn[ID_CHANGE - ID_SELECT], L"Change...");
        SetWindowPos(g_btn[ID_CHANGE - ID_SELECT], NULL, cw - S(20) - S(110) - S(10) - S(100),
                     S(214), S(100), S(28),
                     SWP_NOZORDER | (show && !has_game ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
        EnableWindow(g_btn[ID_CHANGE - ID_SELECT], can_change);
        SetWindowTextW(g_btn[ID_OPEN - ID_SELECT], L"Open folder");
        SetWindowPos(g_btn[ID_OPEN - ID_SELECT], NULL, cw - S(20) - S(110), S(214), S(110),
                     S(28), SWP_NOZORDER | (has_game && dir_exists(g_game) ? SWP_SHOWWINDOW
                                                                            : SWP_HIDEWINDOW));
    }
    ShowWindow(g_prog, g_state == ST_BUILDING ? SW_SHOW : SW_HIDE);
    SendMessageW(g_prog, PBM_SETPOS, g_pct, 0);

    {
        int ids[3], widths[3], n = 0, primary = 0;
        const wchar_t *labels[3];
        switch (g_state) {
        case ST_NOTBUILT:
        case ST_CHECKING:
            ids[n] = ID_SELECT; labels[n] = L"Select dump..."; widths[n++] = 150;
            break;
        case ST_DUMPOK:
            ids[n] = ID_BUILD; labels[n] = L"Build"; widths[n++] = 130;
            ids[n] = ID_SELECT; labels[n] = L"Select other dump..."; widths[n++] = 180;
            break;
        case ST_BUILDING:
            ids[n] = ID_CANCEL; labels[n] = L"Cancel"; widths[n++] = 130;
            break;
        case ST_READY:
            ids[n] = ID_PLAY; labels[n] = L"Play"; widths[n++] = 150;
            break;
        case ST_UPDATE:
            ids[n] = ID_UPDATE; labels[n] = L"Update game (a few minutes)"; widths[n++] = 240;
            ids[n] = ID_PLAY; labels[n] = L"Play anyway"; widths[n++] = 130;
            break;
        default:
            break;
        }
        place_buttons(ids, labels, widths, n, primary);
        {
            int i;
            for (i = 0; i < n; i++)
                EnableWindow(g_btn[ids[i] - ID_SELECT], g_state != ST_CHECKING);
        }
    }
    SetWindowTextW(g_btn[ID_LOG - ID_SELECT], g_log_visible ? L"Hide log" : L"Show log");
    SetWindowPos(g_btn[ID_LOG - ID_SELECT], NULL, cw - S(20) - S(110), S(252), S(110), S(32),
                 SWP_NOZORDER | (showlog_btn ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));

    ch = S(300) + (g_log_visible ? S(250) : 0);
    SetWindowPos(g_log, NULL, S(20), S(300), cw - S(40), S(234), SWP_NOZORDER);
    ShowWindow(g_log, g_log_visible ? SW_SHOW : SW_HIDE);

    cr.left = cr.top = 0;
    cr.right = cw;
    cr.bottom = ch;
    {
        typedef BOOL(WINAPI * AdjFn)(LPRECT, DWORD, BOOL, DWORD, UINT);
        AdjFn adj = (AdjFn)GetProcAddress(GetModuleHandleW(L"user32.dll"),
                                          "AdjustWindowRectExForDpi");
        DWORD style = (DWORD)GetWindowLongW(g_hwnd, GWL_STYLE);
        if (adj) adj(&cr, style, FALSE, 0, (UINT)g_dpi);
        else AdjustWindowRect(&cr, style, FALSE);
    }
    GetWindowRect(g_hwnd, &wr);
    SetWindowPos(g_hwnd, NULL, 0, 0, cr.right - cr.left, cr.bottom - cr.top,
                 SWP_NOZORDER | SWP_NOMOVE);
    (void)busy;
}

static void set_state(int st) {
    g_state = st;
    update_ui();
}

static void log_append(const wchar_t *w) {
    int len = GetWindowTextLengthW(g_log);
    if (len > 800000) {                 /* keep the control small: drop the first half */
        SendMessageW(g_log, EM_SETSEL, 0, 400000);
        SendMessageW(g_log, EM_REPLACESEL, FALSE, (LPARAM)L"");
        len = GetWindowTextLengthW(g_log);
    }
    SendMessageW(g_log, EM_SETSEL, len, len);
    SendMessageW(g_log, EM_REPLACESEL, FALSE, (LPARAM)w);
    SendMessageW(g_log, EM_REPLACESEL, FALSE, (LPARAM)L"\r\n");
}

/* Worker thread: runs the task, forwards lines to the window. */
static void gui_sink(const char *line, void *ud) {
    char *copy = _strdup(line);
    (void)ud;
    if (copy && !PostMessageW(g_hwnd, WM_APP_LINE, 0, (LPARAM)copy)) free(copy);
}

static DWORD WINAPI worker(LPVOID p) {
    (void)p;
    run_task(g_task_kind, g_task_dump, gui_sink, NULL, &g_result);
    PostMessageW(g_hwnd, WM_APP_END, g_task_kind, 0);
    return 0;
}

static void start_task(TaskKind kind, const wchar_t *dump) {
    DWORD id;
    g_task_kind = kind;
    lstrcpynW(g_task_dump, dump ? dump : L"", PATHLEN);
    if (kind == T_BUILD || kind == T_REBUILD) {
        g_pct = 0;
        g_step[0] = 0;
        SetWindowTextW(g_log, L"");
        set_state(ST_BUILDING);
        SetFocus(g_btn[ID_CANCEL - ID_SELECT]);
    } else {
        set_state(ST_CHECKING);
    }
    g_thread = CreateThread(NULL, 0, worker, NULL, 0, &id);
    if (!g_thread) {
        msg_box(L"Cannot start the worker thread.", MB_ICONERROR);
        set_state(ST_NOTBUILT);
    }
}

static int pick_dump(wchar_t *out) {
    OPENFILENAMEW ofn;
    out[0] = 0;
    memset(&ofn, 0, sizeof ofn);
    ofn.lStructSize = sizeof ofn;
    ofn.hwndOwner = g_hwnd;
    ofn.lpstrFilter = L"3DS dumps (*.3ds;*.cci)\0*.3ds;*.cci\0All files (*.*)\0*.*\0";
    ofn.lpstrFile = out;
    ofn.nMaxFile = PATHLEN;
    ofn.lpstrTitle = L"Select your decrypted Professor Layton and the Miracle Mask dump (EUR)";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_EXPLORER;
    return GetOpenFileNameW(&ofn);
}

/* Folder picker (IFileOpenDialog, pick-folders mode). Returns 1 and the path. */
static int pick_folder(wchar_t *out) {
    IFileOpenDialog *dlg = NULL;
    IShellItem *item = NULL;
    DWORD opts = 0;
    int ok = 0;
    wchar_t start[PATHLEN];
    out[0] = 0;
    if (FAILED(CoCreateInstance(&CLSID_FileOpenDialog, NULL, CLSCTX_INPROC_SERVER,
                                &IID_IFileOpenDialog, (void **)&dlg)))
        return 0;
    dlg->lpVtbl->GetOptions(dlg, &opts);
    dlg->lpVtbl->SetOptions(dlg, opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM |
                                     FOS_PATHMUSTEXIST);
    dlg->lpVtbl->SetTitle(dlg, L"Choose the folder where the game is built "
                               L"(an empty folder, or an existing game folder)");
    lstrcpynW(start, g_game, PATHLEN);
    while (start[0] && !dir_exists(start)) {          /* nearest existing parent */
        wchar_t *sl = wcsrchr(start, L'\\');
        if (!sl) { start[0] = 0; break; }
        *sl = 0;
    }
    if (start[0] && wcslen(start) == 2) wcscat(start, L"\\");
    if (start[0] && SUCCEEDED(SHCreateItemFromParsingName(start, NULL, &IID_IShellItem,
                                                          (void **)&item))) {
        dlg->lpVtbl->SetFolder(dlg, item);
        item->lpVtbl->Release(item);
        item = NULL;
    }
    if (SUCCEEDED(dlg->lpVtbl->Show(dlg, g_hwnd)) &&
        SUCCEEDED(dlg->lpVtbl->GetResult(dlg, &item))) {
        PWSTR path = NULL;
        if (SUCCEEDED(item->lpVtbl->GetDisplayName(item, SIGDN_FILESYSPATH, &path)) && path) {
            lstrcpynW(out, path, PATHLEN);
            CoTaskMemFree(path);
            ok = out[0] != 0;
        }
        item->lpVtbl->Release(item);
    }
    dlg->lpVtbl->Release(dlg);
    return ok;
}

/* "Change...": choose the game folder (only before a game is built). A folder
 * that already holds a built game is recognised (ready / update available). */
static void change_folder(void) {
    wchar_t p[PATHLEN], why[1100];
    int r;
    if (!pick_folder(p)) return;
    r = check_game_dir(p, why, 1100);
    if (r < 0) {
        msg_box(why, MB_ICONWARNING);
        return;
    }
    set_game_dir(p);
    if (r == 1) {
        g_dump[0] = 0;
        set_state(compute_state());
        if (g_state == ST_NOTBUILT) set_state(ST_READY);
    } else {
        update_ui();
    }
}

static void open_folder(void) {
    ShellExecuteW(g_hwnd, L"open", g_game, NULL, NULL, SW_SHOWNORMAL);
}

/* Build button: re-check the folder and build. Every version of the game is
   built without asking; the detected version is only written to build.log. */
static void build_clicked(void) {
    wchar_t why[1100];
    if (check_game_dir(g_game, why, 1100) < 0) {
        msg_box(why, MB_ICONWARNING);
        return;
    }
    start_task(T_BUILD, g_dump);
}

static void play(void) {
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    wchar_t cmd[PATHLEN + 4];
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    _snwprintf(cmd, PATHLEN + 4, L"\"%ls\"", g_exe);
    cmd[PATHLEN + 3] = 0;
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, 0, NULL, g_out, &si, &pi)) {
        msg_box(L"Could not start the game (out\\port.exe in the game folder). Try \"Update "
                L"game\" or build the game again.", MB_ICONERROR);
        return;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    DestroyWindow(g_hwnd);               /* the launcher closes once the game runs */
}

static void to_wide_err(const char *u8, wchar_t *out, int n) {
    widen(u8, out, n);
}

static void on_task_end(TaskKind kind) {
    wchar_t text[2048], err[1100];
    int cancelled = (int)g_cancel;
    if (g_thread) {
        WaitForSingleObject(g_thread, 5000);
        CloseHandle(g_thread);
        g_thread = NULL;
    }
    err[0] = 0;
    if (g_result.error[0]) to_wide_err(g_result.error, err, 1100);
    else if (g_result.launch_error)
        _snwprintf(err, 1100, L"The build tool could not be started (Windows error %lu). "
                   L"The installation may be incomplete or blocked by antivirus software.",
                   (unsigned long)g_result.launch_error);
    else
        _snwprintf(err, 1100, L"The process ended unexpectedly (exit code %lu). "
                   L"See the log for details.", (unsigned long)g_result.exit_code);
    err[1099] = 0;

    if (kind == T_CHECK) {
        if (g_result.ok) {
            set_state(ST_DUMPOK);
        } else {
            g_dump[0] = 0;
            set_state(ST_NOTBUILT);
            _snwprintf(text, 2048, L"This dump cannot be used.\n\n%ls", err);
            text[2047] = 0;
            msg_box(text, MB_ICONERROR);
        }
        return;
    }
    if (g_result.ok) {
        g_pct = 100;
        set_state(compute_state());
        if (g_state != ST_READY) set_state(ST_READY);
        return;
    }
    /* failed or cancelled: back to a state where the action can be retried */
    set_state(kind == T_REBUILD ? ST_UPDATE : (g_dump[0] ? ST_DUMPOK : ST_NOTBUILT));
    if (cancelled) {
        SetWindowTextW(g_status, L"Cancelled. You can start again.");
        return;
    }
    _snwprintf(text, 2048, L"The build failed.\n\n%ls\n\nThe full log (for a bug report) is in:\n%ls", err,
               g_buildlog);
    text[2047] = 0;
    msg_box(text, MB_ICONERROR);
}

static int confirm_cancel(void) {
    return MessageBoxW(g_hwnd, L"Cancel the build? The work done so far is discarded and the "
                       L"build starts from the beginning next time.", APP_TITLE,
                       MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2) == IDYES;
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_CREATE: {
        INITCOMMONCONTROLSEX icc = {sizeof icc, ICC_PROGRESS_CLASS};
        const wchar_t *names[NBTN] = {L"", L"", L"", L"", L"", L"", L"", L""};
        int i;
        g_hwnd = h;
        InitCommonControlsEx(&icc);
        g_dpi = get_dpi(h);
        make_fonts();
        g_title = CreateWindowW(L"STATIC", L"Layton Miracle Mask Recomp", WS_CHILD | WS_VISIBLE | SS_LEFT,
                                0, 0, 10, 10, h, NULL, NULL, NULL);
        g_info = CreateWindowW(L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFT, 0, 0, 10, 10,
                               h, NULL, NULL, NULL);
        g_status = CreateWindowW(L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFT | SS_PATHELLIPSIS,
                                 0, 0, 10, 10, h, NULL, NULL, NULL);
        g_prog = CreateWindowW(PROGRESS_CLASSW, L"", WS_CHILD | PBS_SMOOTH, 0, 0, 10, 10, h,
                               NULL, NULL, NULL);
        SendMessageW(g_prog, PBM_SETRANGE32, 0, 100);
        g_folder = CreateWindowW(L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFT | SS_ENDELLIPSIS,
                                 0, 0, 10, 10, h, NULL, NULL, NULL);
        for (i = 0; i < NBTN; i++)
            g_btn[i] = CreateWindowW(L"BUTTON", names[i], WS_CHILD | WS_TABSTOP | BS_PUSHBUTTON,
                                     0, 0, 10, 10, h, (HMENU)(INT_PTR)(ID_SELECT + i), NULL,
                                     NULL);
        g_log = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                WS_CHILD | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE |
                                    ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL,
                                0, 0, 10, 10, h, NULL, NULL, NULL);
        SendMessageW(g_log, EM_SETLIMITTEXT, 0x7FFFFFFE, 0);
        set_fonts();
        update_ui();
        return 0;
    }
    case WM_CTLCOLORSTATIC:
        SetBkColor((HDC)w, GetSysColor(COLOR_WINDOW));
        if ((HWND)l == g_status) SetTextColor((HDC)w, GetSysColor(COLOR_GRAYTEXT));
        return (LRESULT)GetSysColorBrush(COLOR_WINDOW);
    case WM_DPICHANGED: {
        RECT *r = (RECT *)l;
        g_dpi = HIWORD(w);
        make_fonts();
        set_fonts();
        update_ui();
        SetWindowPos(h, NULL, r->left, r->top, 0, 0, SWP_NOZORDER | SWP_NOSIZE);
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(w)) {
        case ID_SELECT:
            if (g_state == ST_NOTBUILT || g_state == ST_DUMPOK) {
                wchar_t p[PATHLEN];
                if (pick_dump(p)) {
                    lstrcpynW(g_dump, p, PATHLEN);
                    start_task(T_CHECK, g_dump);
                }
            }
            break;
        case ID_BUILD:
            if (g_state == ST_DUMPOK) build_clicked();
            break;
        case ID_CHANGE:
            if (g_state == ST_NOTBUILT || g_state == ST_DUMPOK) change_folder();
            break;
        case ID_OPEN:
            open_folder();
            break;
        case ID_UPDATE:
            if (g_state == ST_UPDATE) start_task(T_REBUILD, NULL);
            break;
        case ID_PLAY:
            play();
            break;
        case ID_CANCEL:
            if (g_state == ST_BUILDING && confirm_cancel()) kill_child_tree();
            break;
        case ID_LOG:
            g_log_visible = !g_log_visible;
            update_ui();
            break;
        case IDOK: {                      /* Enter: the default button */
            int b;
            for (b = 0; b < 5; b++)
                if (IsWindowVisible(g_btn[b]) && IsWindowEnabled(g_btn[b]) &&
                    (GetWindowLongW(g_btn[b], GWL_STYLE) & BS_DEFPUSHBUTTON) == BS_DEFPUSHBUTTON) {
                    SendMessageW(h, WM_COMMAND, ID_SELECT + b, 0);
                    break;
                }
            break;
        }
        }
        return 0;
    case WM_APP_LINE: {
        char *line = (char *)l;
        pl_event e = pl_parse(line);
        wchar_t wl[2048];
        widen(line, wl, 2048);
        log_append(wl);
        if (g_state == ST_BUILDING) {
            if (e.kind == PL_STEP) {
                wchar_t t[200];
                widen(e.text, t, 200);
                _snwprintf(g_step, 256, L"Step %d/%d: %ls", e.n, e.m, t);
                g_step[255] = 0;
                update_ui();
            } else if (e.kind == PL_PROGRESS) {
                g_pct = e.pct;
                SendMessageW(g_prog, PBM_SETPOS, g_pct, 0);
                update_ui();
            }
        }
        if (g_state == ST_BUILDING && !IsWindowVisible(g_btn[ID_LOG - ID_SELECT]))
            ShowWindow(g_btn[ID_LOG - ID_SELECT], SW_SHOW);
        free(line);
        return 0;
    }
    case WM_APP_END:
        on_task_end((TaskKind)w);
        return 0;
    case WM_CLOSE:
        if (g_state == ST_BUILDING) {
            if (!confirm_cancel()) return 0;
            kill_child_tree();
            if (g_thread) WaitForSingleObject(g_thread, 60000);   /* incl. deleting the tools */
        }
        DestroyWindow(h);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

static int gui_main(int argc, wchar_t **argv) {
    WNDCLASSW wc;
    MSG msg;
    const wchar_t *root = NULL;
    int i, x, y;
    RECT wa, wr;
    for (i = 1; i < argc; i++)
        if (wcscmp(argv[i], L"--root") == 0 && i + 1 < argc) root = argv[++i];
    init_paths(root, NULL);
    init_env();
    payload_open();
    CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);

    memset(&wc, 0, sizeof wc);
    wc.lpfnWndProc = wndproc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = GetSysColorBrush(COLOR_WINDOW);
    wc.lpszClassName = L"MiracleMaskLauncher";
    RegisterClassW(&wc);
    g_hwnd = CreateWindowExW(0, wc.lpszClassName, APP_TITLE,
                             WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                             CW_USEDEFAULT, CW_USEDEFAULT, 600, 400, NULL, NULL, wc.hInstance,
                             NULL);
    if (!g_hwnd) return 1;
    /* initial state (needs the window: fonts/DPI are set up in WM_CREATE) */
    if (install_problem()) {
        g_state = ST_BROKEN;
    } else {
        g_state = compute_state();
    }
    update_ui();
    GetWindowRect(g_hwnd, &wr);
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    x = wa.left + ((wa.right - wa.left) - (wr.right - wr.left)) / 2;
    y = wa.top + ((wa.bottom - wa.top) - (wr.bottom - wr.top)) / 3;
    SetWindowPos(g_hwnd, NULL, x, y, 0, 0, SWP_NOZORDER | SWP_NOSIZE);
    ShowWindow(g_hwnd, SW_SHOW);
    UpdateWindow(g_hwnd);

    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        if (!IsDialogMessageW(g_hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    return 0;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, LPWSTR cmdline, int show) {
    int argc = 0, i, headless = 0, rc;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    (void)inst; (void)prev; (void)cmdline; (void)show;
    if (argv == NULL) return 1;
    for (i = 1; i < argc; i++)
        if (wcsncmp(argv[i], L"--headless-", 11) == 0) headless = 1;
    rc = headless ? headless_main(argc, argv) : gui_main(argc, argv);
    LocalFree(argv);
    return rc;
}
