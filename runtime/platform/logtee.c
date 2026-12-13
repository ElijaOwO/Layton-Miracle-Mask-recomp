/* Console/log output, see logtee.h.
 *
 * Layout: stdout and stderr each point to an anonymous pipe; one reader
 * thread per pipe writes everything to the log file (shared, under a lock)
 * and forwards it to the original destination (redirected stdout/stderr of the
 * caller), and to the console if applicable. stdout stays unbuffered
 * (main.c), every printf line reaches the pipe immediately.
 *
 * Shutdown: the pipes are synchronous handles; Windows processes I/O on
 * the same handle one after another, so a PeekNamedPipe waited for the
 * blocking ReadFile of the reader thread (hang at program end). Instead of
 * polling, the write ends are closed at exit (atexit) and on a crash (unhandled-
 * exception filter): the reader thread reads the remainder, then receives
 * "pipe closed" and exits; the caller waits briefly
 * for that. */
#include "logtee.h"

#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    HANDLE rd, wr;        /* Pipe: runtime writes wr, thread reads rd */
    HANDLE orig;          /* original destination of the caller, or NULL */
    HANDLE thread;
    FILE *fp;             /* stdout/stderr */
    int fd_pipe;          /* CRT fd that owns wr */
} LogStream;

static CRITICAL_SECTION g_log_cs;
static HANDLE g_log_file = INVALID_HANDLE_VALUE;
static HANDLE g_con = NULL;               /* Console (CONOUT$) or NULL */
static LogStream g_out, g_err;
static char g_log_path[MAX_PATH + 64] = "";
static volatile LONG g_active = 0;

static int handle_usable(HANDLE h) {
    return h != NULL && h != INVALID_HANDLE_VALUE &&
           GetFileType(h) != FILE_TYPE_UNKNOWN;
}

static void write_all(HANDLE h, const char *buf, DWORD n) {
    while (n > 0) {
        DWORD w = 0;
        if (!WriteFile(h, buf, n, &w, NULL) || w == 0) return;
        buf += w;
        n -= w;
    }
}

static DWORD WINAPI reader_main(LPVOID arg) {
    LogStream *s = (LogStream *)arg;
    char buf[4096];
    for (;;) {
        DWORD n = 0;
        /* Only an error (pipe closed) ends the thread: a
           A write of 0 bytes makes ReadFile succeed with n == 0. */
        if (!ReadFile(s->rd, buf, sizeof(buf), &n, NULL)) break;
        if (n == 0) continue;
        EnterCriticalSection(&g_log_cs);
        if (g_log_file != INVALID_HANDLE_VALUE) write_all(g_log_file, buf, n);
        if (g_con != NULL) write_all(g_con, buf, n);
        LeaveCriticalSection(&g_log_cs);
        if (s->orig != NULL) write_all(s->orig, buf, n);
    }
    return 0;
}

/* <exe folder>\logs */
static void log_dir(char *out, size_t n) {
    char exe[MAX_PATH];
    DWORD len = GetModuleFileNameA(NULL, exe, sizeof(exe));
    char *slash;
    if (len == 0 || len >= sizeof(exe) || (slash = strrchr(exe, '\\')) == NULL) {
        snprintf(out, n, "logs");
        return;
    }
    *slash = '\0';
    snprintf(out, n, "%s\\logs", exe);
}

static int cmp_names(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

/* Delete older port-*.log files so that, together with the new one, at most LOG_KEEP
 * remain. The names begin with the timestamp and therefore sort
 * chronologically. */
static void rotate(const char *dir) {
    enum { MAXF = 512 };
    static char names[MAXF][MAX_PATH];
    char pat[MAX_PATH + 16];
    WIN32_FIND_DATAA fd;
    HANDLE f;
    int n = 0, i;
    snprintf(pat, sizeof(pat), "%s\\port-*.log", dir);
    f = FindFirstFileA(pat, &fd);
    if (f == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && n < MAXF)
            snprintf(names[n++], MAX_PATH, "%s", fd.cFileName);
    } while (FindNextFileA(f, &fd));
    FindClose(f);
    qsort(names, (size_t)n, sizeof(names[0]), cmp_names);
    for (i = 0; i + (LOG_KEEP - 1) < n; i++) {
        char p[MAX_PATH * 2];
        snprintf(p, sizeof(p), "%s\\%s", dir, names[i]);
        DeleteFileA(p);
    }
}

/* fd of a FILE stream redirected to the pipe. In a program without
 * console, stdout initially has no valid fd; freopen to NUL creates
 * one, which _dup2 then replaces. */
static int redirect_stream(LogStream *s) {
    s->fd_pipe = _open_osfhandle((intptr_t)s->wr, _O_WRONLY | _O_TEXT);
    if (s->fd_pipe < 0) return 0;
    if (_fileno(s->fp) < 0) {
        if (freopen("NUL", "w", s->fp) == NULL) return 0;
    }
    return _dup2(s->fd_pipe, _fileno(s->fp)) == 0;
}

static int stream_init(LogStream *s, DWORD std_id, FILE *fp) {
    HANDLE orig = GetStdHandle(std_id);
    memset(s, 0, sizeof(*s));
    s->fp = fp;
    s->fd_pipe = -1;
    if (handle_usable(orig)) {
        HANDLE dup = NULL;
        if (DuplicateHandle(GetCurrentProcess(), orig, GetCurrentProcess(),
                            &dup, 0, FALSE, DUPLICATE_SAME_ACCESS))
            s->orig = dup;
    }
    if (!CreatePipe(&s->rd, &s->wr, NULL, 1u << 16)) return 0;
    if (!redirect_stream(s)) return 0;
    SetStdHandle(std_id, s->wr);
    s->thread = CreateThread(NULL, 0, reader_main, s, 0, NULL);
    return s->thread != NULL;
}

/* Close the write end: the stream then points to NUL (late output of
 * other threads goes nowhere instead of into a reused fd). */
static void stream_close(LogStream *s) {
    int nul;
    fflush(s->fp);
    nul = _open("NUL", _O_WRONLY);
    if (nul >= 0) {
        _dup2(nul, _fileno(s->fp));
        _close(nul);
    }
    if (s->fd_pipe >= 0) {
        _close(s->fd_pipe);       /* closes wr */
        s->fd_pipe = -1;
    }
}

static void finish(DWORD ms) {
    HANDLE t[2];
    if (InterlockedExchange(&g_active, 0) == 0) return;
    stream_close(&g_out);
    stream_close(&g_err);
    t[0] = g_out.thread;
    t[1] = g_err.thread;
    WaitForMultipleObjects(2, t, TRUE, ms);
}

static void at_exit(void) {
    finish(2000);
}

static LONG WINAPI on_crash(EXCEPTION_POINTERS *ep) {
    (void)ep;
    if (g_active) {
        fputs("\n[port] crash (unhandled exception) - log ends here\n", stdout);
        finish(500);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

int log_init(int to_file) {
    char dir[MAX_PATH + 16];
    SYSTEMTIME st;
    InitializeCriticalSection(&g_log_cs);
    if (to_file) {
        log_dir(dir, sizeof(dir));
        CreateDirectoryA(dir, NULL);
        rotate(dir);
        GetLocalTime(&st);
        snprintf(g_log_path, sizeof(g_log_path),
                 "%s\\port-%04u%02u%02u-%02u%02u%02u-%lu.log", dir,
                 st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond,
                 (unsigned long)GetCurrentProcessId());
        g_log_file = CreateFileA(g_log_path, GENERIC_WRITE, FILE_SHARE_READ, NULL,
                                 CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (g_log_file == INVALID_HANDLE_VALUE) g_log_path[0] = '\0';
    }
    if (!stream_init(&g_out, STD_OUTPUT_HANDLE, stdout) ||
        !stream_init(&g_err, STD_ERROR_HANDLE, stderr)) {
        return 0;
    }
    g_active = 1;
    atexit(at_exit);
    SetUnhandledExceptionFilter(on_crash);
    return g_log_file != INVALID_HANDLE_VALUE;
}

void log_open_console(void) {
    HANDLE con;
    /* If the caller's stdout already goes to a console, it is visible. */
    if (g_out.orig != NULL && GetFileType(g_out.orig) == FILE_TYPE_CHAR) return;
    if (!AttachConsole(ATTACH_PARENT_PROCESS) && !AllocConsole()) return;
    con = CreateFileA("CONOUT$", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                      NULL, OPEN_EXISTING, 0, NULL);
    if (con == INVALID_HANDLE_VALUE) return;
    EnterCriticalSection(&g_log_cs);
    g_con = con;
    LeaveCriticalSection(&g_log_cs);
}

const char *log_path(void) {
    return g_log_path;
}
