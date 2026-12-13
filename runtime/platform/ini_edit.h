/* In-place update of a single "key = value" in INI text / a file (header only,
 * so tests/ini_edit_selftest.c can include it without the window code).
 *
 * Used by the in-game settings menu to save a changed setting into port.ini:
 *  - every other line (comments, blank lines, unknown keys/sections, other
 *    line endings) stays byte-for-byte as it was;
 *  - an existing key is rewritten in place (the last one, as the reader keeps
 *    the last occurrence); leading blanks and the key spelling are kept;
 *  - a missing key is added after the last key line of its section;
 *  - a missing section is appended at the end of the file.
 * File writes are atomic: temp file next to the target, then MoveFileEx
 * with MOVEFILE_REPLACE_EXISTING.
 * Section and key names compare case-insensitively (like the port.ini reader). */
#ifndef INI_EDIT_H
#define INI_EDIT_H

#include <ctype.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

typedef struct {
    char *p;
    size_t n, cap;
    int fail;
} IniBuf;

static inline void ini_buf_add(IniBuf *b, const char *s, size_t n) {
    if (b->fail || n == 0) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        char *np;
        while (cap < b->n + n + 1) cap *= 2;
        np = (char *)realloc(b->p, cap);
        if (np == NULL) { b->fail = 1; return; }
        b->p = np;
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

static inline int ini_eq_n(const char *a, size_t an, const char *b) {
    size_t i;
    if (strlen(b) != an) return 0;
    for (i = 0; i < an; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    return 1;
}

/* Returns a new NUL-terminated text (free() it) or NULL on memory failure.
 * *out_len (optional) receives the length. */
static inline char *ini_set_text(const char *text, size_t len, const char *section,
                                 const char *key, const char *value, size_t *out_len) {
    size_t nlines = 0, i, pos;
    size_t cap = 64;
    size_t *ls = (size_t *)malloc(cap * 3 * sizeof(size_t));   /* start, content end, eol end */
    long last_match = -1, ins = -1, ins_key = -1;
    int in_sec = 0;
    const char *eol = "\n";
    IniBuf b;
    if (ls == NULL) return NULL;
    memset(&b, 0, sizeof(b));

    /* Split into lines; remember the first line ending style for new lines. */
    for (pos = 0; pos < len;) {
        size_t e = pos;
        size_t ce, ne;
        while (e < len && text[e] != '\n') e++;
        ne = (e < len) ? e + 1 : e;                 /* with '\n' */
        ce = e;
        if (ce > pos && text[ce - 1] == '\r') ce--;
        if (nlines == 0 && e < len) eol = (ce < e) ? "\r\n" : "\n";
        if (nlines >= cap) {
            size_t *nl;
            cap *= 2;
            nl = (size_t *)realloc(ls, cap * 3 * sizeof(size_t));
            if (nl == NULL) { free(ls); return NULL; }
            ls = nl;
        }
        ls[nlines * 3 + 0] = pos;
        ls[nlines * 3 + 1] = ce;
        ls[nlines * 3 + 2] = ne;
        nlines++;
        pos = ne;
    }

    /* Classify the lines: find the section and the last matching key. */
    for (i = 0; i < nlines; i++) {
        const char *s = text + ls[i * 3 + 0];
        const char *e = text + ls[i * 3 + 1];
        while (s < e && (*s == ' ' || *s == '\t')) s++;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
        if (s == e) continue;
        if (*s == '#' || *s == ';') {
            if (in_sec) ins = (long)i;          /* comment-only section: add after it */
            continue;
        }
        if (*s == '[') {
            const char *c = (const char *)memchr(s, ']', (size_t)(e - s));
            if (c != NULL) {
                const char *a = s + 1, *z = c;
                while (a < z && (*a == ' ' || *a == '\t')) a++;
                while (z > a && (z[-1] == ' ' || z[-1] == '\t')) z--;
                in_sec = ini_eq_n(a, (size_t)(z - a), section);
                if (in_sec) ins = (long)i;
            }
            continue;
        }
        if (in_sec) {
            const char *eq = (const char *)memchr(s, '=', (size_t)(e - s));
            if (eq != NULL) {
                const char *z = eq;
                while (z > s && (z[-1] == ' ' || z[-1] == '\t')) z--;
                ins_key = (long)i;
                if (ini_eq_n(s, (size_t)(z - s), key)) last_match = (long)i;
            }
        }
    }

    if (ins_key >= 0) ins = ins_key;            /* after the last key line */
    for (i = 0; i < nlines; i++) {
        size_t st = ls[i * 3 + 0], ce = ls[i * 3 + 1], ne = ls[i * 3 + 2];
        if ((long)i == last_match) {
            /* Rewrite: leading blanks + original key spelling + new value. */
            const char *s = text + st;
            const char *e = text + ce;
            const char *k, *eq, *z;
            while (s < e && (*s == ' ' || *s == '\t')) s++;
            k = s;
            eq = (const char *)memchr(s, '=', (size_t)(e - s));
            z = eq;
            while (z > k && (z[-1] == ' ' || z[-1] == '\t')) z--;
            ini_buf_add(&b, text + st, (size_t)(z - (text + st)));
            ini_buf_add(&b, " = ", 3);
            ini_buf_add(&b, value, strlen(value));
            ini_buf_add(&b, text + ce, ne - ce);     /* original line ending */
            continue;
        }
        ini_buf_add(&b, text + st, ne - st);
        if ((long)i == ins && last_match < 0) {
            if (ne == ce) ini_buf_add(&b, eol, strlen(eol));   /* last line without EOL */
            ini_buf_add(&b, key, strlen(key));
            ini_buf_add(&b, " = ", 3);
            ini_buf_add(&b, value, strlen(value));
            ini_buf_add(&b, eol, strlen(eol));
        }
    }
    if (ins < 0) {
        /* Section missing: append at the end. */
        if (len > 0 && text[len - 1] != '\n') ini_buf_add(&b, eol, strlen(eol));
        if (len > 0) ini_buf_add(&b, eol, strlen(eol));
        ini_buf_add(&b, "[", 1);
        ini_buf_add(&b, section, strlen(section));
        ini_buf_add(&b, "]", 1);
        ini_buf_add(&b, eol, strlen(eol));
        ini_buf_add(&b, key, strlen(key));
        ini_buf_add(&b, " = ", 3);
        ini_buf_add(&b, value, strlen(value));
        ini_buf_add(&b, eol, strlen(eol));
    }
    free(ls);
    if (b.fail) { free(b.p); return NULL; }
    if (b.p == NULL) {                              /* cannot happen (value line added) */
        b.p = (char *)calloc(1, 1);
    }
    if (out_len != NULL) *out_len = b.n;
    return b.p;
}

#ifdef _WIN32
/* Read-modify-write of a file (a missing file counts as empty).
 * Returns 1 on success (also if nothing changed). */
static inline int ini_update_file(const char *path, const char *section, const char *key,
                                  const char *value) {
    FILE *f = fopen(path, "rb");
    char *old = NULL, *neu = NULL;
    size_t olen = 0, nlen = 0;
    char tmp[1100];
    int ok = 0;
    if (f != NULL) {
        long sz;
        fseek(f, 0, SEEK_END);
        sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz < 0 || sz > (16L << 20)) { fclose(f); return 0; }
        old = (char *)malloc((size_t)sz + 1);
        if (old == NULL) { fclose(f); return 0; }
        olen = fread(old, 1, (size_t)sz, f);
        old[olen] = '\0';
        fclose(f);
    }
    neu = ini_set_text(old != NULL ? old : "", olen, section, key, value, &nlen);
    if (neu == NULL) { free(old); return 0; }
    if (old != NULL && nlen == olen && memcmp(old, neu, olen) == 0) {
        free(old);
        free(neu);
        return 1;
    }
    free(old);
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (f != NULL) {
        ok = fwrite(neu, 1, nlen, f) == nlen;
        if (fclose(f) != 0) ok = 0;
        if (ok)
            ok = MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
        if (!ok) remove(tmp);
    }
    free(neu);
    return ok;
}
#endif

#endif
