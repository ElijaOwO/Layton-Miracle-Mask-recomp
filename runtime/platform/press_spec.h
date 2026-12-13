/* Parser for the diagnostic input --press (runtime/main.c).
 *
 *   key@frame[:duration[:x:y]]     Host frames (window clock, as before)
 *   key@gframe[:duration[:x:y]]    Guest frames (hle_gsp_guest_frames)
 *   key@gframe+h[:duration[:x:y]]  h host frames after the guest counter
 *                                 `frame` has reached; duration in host frames
 *
 * With the prefix `g`, both the start AND the duration count in guest frames, i.e. in
 * VBlanks in which the game has published its own frame. This is
 * robust under load: if the guest runs slower than the host, the input shifts
 * along with it. If the guest stalls (loading pause), a running input stays
 * pressed until it delivers frames again. If the game waits for input on a
 * still image, it publishes no new frames, and the guest counter
 * stands still - for that use the form `g<frame>+<host>`: anchored to the
 * guest progress; the wait afterwards runs in host frames.
 *
 * Pure host code without dependencies, so that tests/frame_clock_selftest.c
 * can check it directly. Does not change any guest state.
 */
#ifndef PRESS_SPEC_H
#define PRESS_SPEC_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PRESS_MAX 4096  /* scripted test input; long play-throughs use --press-file */

typedef struct {
    char key[8];
    int at;      /* Start (host or guest frame) */
    int dur;     /* Duration in the same unit, default 10 */
    int tx, ty;  /* touch only: lower screen, default 160,120 */
    int guest;   /* 1 = at in guest frames */
    int delay;   /* >= 0: form g<at>+<delay>, start/duration in host frames */
    int anchor;  /* host frame in which the guest counter reached `at` (-1) */
} PressEv;

/* Appends the events from `spec` (comma-separated) to out[n..max) and
 * returns the new count. Invalid entries are skipped. */
static int press_spec_parse(const char *spec, PressEv *out, int n, int max) {
    const char *p = spec;
    while (p != NULL && *p != 0 && n < max) {
        char tok[96];
        const char *end = strchr(p, ',');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len >= sizeof(tok)) len = sizeof(tok) - 1;
        memcpy(tok, p, len);
        tok[len] = 0;
        p = end ? end + 1 : NULL;
        {
            PressEv *e = &out[n];
            char *at = strchr(tok, '@');
            char *num;
            char tail;
            int got;
            if (at == NULL || at == tok) continue;
            *at = 0;
            memset(e, 0, sizeof(*e));
            snprintf(e->key, sizeof(e->key), "%s", tok);
            e->dur = 10;
            e->tx = 160;
            e->ty = 120;
            e->delay = -1;
            e->anchor = -1;
            num = at + 1;
            if (*num == 'g' || *num == 'G') {
                char *plus;
                e->guest = 1;
                num++;
                plus = strchr(num, '+');
                if (plus != NULL) {
                    char *colon = strchr(num, ':');
                    char *rest;
                    if (colon != NULL && colon < plus) continue;
                    e->delay = (int)strtol(plus + 1, &rest, 10);
                    if (rest == plus + 1 || e->delay < 0 || (*rest != 0 && *rest != ':')) continue;
                    *plus = 0;
                    if (*rest == ':') {
                        /* reassemble "at" + remainder without "+delay" */
                        memmove(plus, rest, strlen(rest) + 1);
                    }
                }
            }
            got = sscanf(num, "%d:%d:%d:%d%c", &e->at, &e->dur, &e->tx, &e->ty, &tail);
            if (got < 1 || got > 4 || e->at < 0 || e->dur <= 0) continue;
            n++;
        }
    }
    return n;
}

/* 1 if the event is pressed in the current host/guest frame. Call once
 * per host frame in ascending order (remembers the anchor of the
 * form g<at>+<delay>). */
static int press_ev_active(PressEv *e, int host_frame, unsigned guest_frame) {
    long long now;
    if (e->delay >= 0) {
        if (e->anchor < 0) {
            if ((long long)guest_frame < e->at) return 0;
            e->anchor = host_frame;
        }
        now = (long long)host_frame - e->anchor;
        return now >= e->delay && now < (long long)e->delay + e->dur;
    }
    now = e->guest ? (long long)guest_frame : (long long)host_frame;
    return now >= e->at && now < (long long)e->at + e->dur;
}

/* --press-file: same event syntax as --press, read from a text file; events
 * may be separated by commas, whitespace or newlines, and lines starting
 * with # are comments. Long scripted play-throughs exceed the command line.
 * Returns the new event count (unchanged if the file cannot be read). */
static int press_file_parse(const char *path, PressEv *out, int n, int max) {
    FILE *f = fopen(path, "rb");
    char *buf;
    long len, i;
    int line_start = 1, in_comment = 0;
    if (f == NULL) {
        fprintf(stderr, "--press-file: cannot open %s\n", path);
        return n;
    }
    fseek(f, 0, SEEK_END);
    len = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = (char *)malloc((size_t)len + 1);
    if (buf == NULL) { fclose(f); return n; }
    len = (long)fread(buf, 1, (size_t)len, f);
    fclose(f);
    buf[len] = 0;
    for (i = 0; i < len; i++) {
        char ch = buf[i];
        if (line_start && ch == '#') in_comment = 1;
        line_start = (ch == '\n');
        if (ch == '\n') in_comment = 0;
        if (in_comment || ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t')
            buf[i] = ',';
    }
    n = press_spec_parse(buf, out, n, max);
    free(buf);
    return n;
}

#endif
