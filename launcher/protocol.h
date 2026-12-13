/* Parser for the output protocol of tools/builder.py (one line per event):
 *   @step <n>/<m> <Text>   new step
 *   @progress <0..100>     overall progress
 *   @error <Text>          message for the user (the process then exits != 0)
 *   @done <port.exe>       finished
 *   @warning <Text>        not an error (e.g. untested game version)
 *   @version <tested|untested> <Text>   result of `builder.py check`
 * Everything else is plain log. Header-only, plain C11, no Windows
 * dependency, so tests/launcher_protocol_selftest.c can build it standalone. */
#ifndef LAUNCHER_PROTOCOL_H
#define LAUNCHER_PROTOCOL_H

#include <stdlib.h>
#include <string.h>

typedef enum { PL_LOG, PL_STEP, PL_PROGRESS, PL_ERROR, PL_DONE, PL_WARNING, PL_VERSION } pl_kind;

typedef struct {
    pl_kind kind;
    int n, m;           /* PL_STEP: step n of m; PL_VERSION: n = 1 tested, 0 untested */
    int pct;            /* PL_PROGRESS: 0..100 (clamped) */
    const char *text;   /* PL_STEP/ERROR/DONE/WARNING/VERSION: text inside the parsed line */
} pl_event;

static const char *pl_skip_spaces(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    return s;
}

/* True if `line` starts with the tag followed by end of line or a blank. */
static int pl_tag(const char *line, const char *tag, const char **rest) {
    size_t n = strlen(tag);
    if (strncmp(line, tag, n) != 0) return 0;
    if (line[n] != 0 && line[n] != ' ' && line[n] != '\t') return 0;
    *rest = pl_skip_spaces(line + n);
    return 1;
}

/* Tags only count at column 0; child tools indent their output, so a
 * stray "@error" inside a log line never is an event. */
static pl_event pl_parse(const char *line) {
    pl_event e;
    const char *r = NULL;
    char *end = NULL;
    e.kind = PL_LOG;
    e.n = e.m = e.pct = 0;
    e.text = line;
    if (line[0] != '@') return e;
    if (pl_tag(line, "@step", &r)) {
        long n = strtol(r, &end, 10);
        if (end != r && *end == '/') {
            const char *r2 = end + 1;
            long m = strtol(r2, &end, 10);
            if (end != r2) {
                e.kind = PL_STEP;
                e.n = (int)n;
                e.m = (int)m;
                e.text = pl_skip_spaces(end);
            }
        }
    } else if (pl_tag(line, "@progress", &r)) {
        long v = strtol(r, &end, 10);
        if (end != r) {
            e.kind = PL_PROGRESS;
            e.pct = v < 0 ? 0 : (v > 100 ? 100 : (int)v);
        }
    } else if (pl_tag(line, "@error", &r)) {
        e.kind = PL_ERROR;
        e.text = r;
    } else if (pl_tag(line, "@done", &r)) {
        e.kind = PL_DONE;
        e.text = r;
    } else if (pl_tag(line, "@warning", &r)) {
        e.kind = PL_WARNING;
        e.text = r;
    } else if (pl_tag(line, "@version", &r)) {
        const char *rest = NULL;
        if (pl_tag(r, "tested", &rest)) {
            e.kind = PL_VERSION;
            e.n = 1;
            e.text = rest;
        } else if (pl_tag(r, "untested", &rest)) {
            e.kind = PL_VERSION;
            e.n = 0;
            e.text = rest;
        }
    }
    return e;
}

#endif
