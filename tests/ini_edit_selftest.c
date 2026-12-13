/* Self-test of the port.ini in-place update (runtime/platform/ini_edit.h):
 * comments/unknown keys/blank lines survive, an existing key is rewritten in
 * place, a missing key is added at the end of its section, a missing section
 * at the end of the file, CRLF files stay CRLF; plus the atomic file wrapper
 * (read-modify-write round trip on a temp file in tools/out). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ini_edit.h"

static int g_fail = 0;

static void check_text(const char *what, const char *in, const char *section, const char *key,
                       const char *value, const char *want) {
    size_t n = 0;
    char *got = ini_set_text(in, strlen(in), section, key, value, &n);
    if (got == NULL || n != strlen(want) || strcmp(got, want) != 0) {
        printf("ERROR %s:\n--- got ---\n%s\n--- want ---\n%s\n", what, got ? got : "(null)", want);
        g_fail = 1;
    } else {
        printf("ok %s\n", what);
    }
    free(got);
}

static char *read_all(const char *path) {
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    b = (char *)malloc((size_t)n + 1);
    n = (long)fread(b, 1, (size_t)n, f);
    b[n] = 0;
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "ini_edit_selftest.ini";
    char tmp[1100];
    const char *base =
        "# header comment\n"
        "[keys]\n"
        "A = X\n"
        "; keep me\n"
        "\n"
        "[Display]\n"
        "# note about scale\n"
        "  Scale = 1\n"
        "unknown_key = whatever # stays\n"
        "texture_filter = none\n"
        "\n"
        "[debug]\n"
        "fps = 0\n";

    /* 1. existing key, other case + indentation: rewritten in place */
    check_text("replace in place", base, "display", "scale", "3",
               "# header comment\n[keys]\nA = X\n; keep me\n\n[Display]\n# note about scale\n"
               "  Scale = 3\nunknown_key = whatever # stays\ntexture_filter = none\n\n[debug]\nfps = 0\n");
    /* 2. missing key in an existing section: after the last key line of the section,
     *    before the blank line and the next section */
    check_text("add key to section", base, "Display", "fullscreen", "1",
               "# header comment\n[keys]\nA = X\n; keep me\n\n[Display]\n# note about scale\n"
               "  Scale = 1\nunknown_key = whatever # stays\ntexture_filter = none\n"
               "fullscreen = 1\n\n[debug]\nfps = 0\n");
    /* 3. missing key in the last section (no blank line after it) */
    check_text("add key to last section", base, "debug", "overlay", "1",
               "# header comment\n[keys]\nA = X\n; keep me\n\n[Display]\n# note about scale\n"
               "  Scale = 1\nunknown_key = whatever # stays\ntexture_filter = none\n\n[debug]\nfps = 0\n"
               "overlay = 1\n");
    /* 4. missing section: appended at the end after a blank line */
    check_text("add section", base, "audio", "volume", "50",
               "# header comment\n[keys]\nA = X\n; keep me\n\n[Display]\n# note about scale\n"
               "  Scale = 1\nunknown_key = whatever # stays\ntexture_filter = none\n\n[debug]\nfps = 0\n"
               "\n[audio]\nvolume = 50\n");
    /* 5. last line without line ending */
    check_text("no trailing newline, new section", "[keys]\nA = X", "audio", "volume", "0",
               "[keys]\nA = X\n\n[audio]\nvolume = 0\n");
    check_text("no trailing newline, new key", "[audio]", "audio", "volume", "0",
               "[audio]\nvolume = 0\n");
    /* 6. CRLF file stays CRLF */
    check_text("crlf", "[a]\r\nx = 1\r\n[b]\r\ny = 2\r\n", "a", "z", "9",
               "[a]\r\nx = 1\r\nz = 9\r\n[b]\r\ny = 2\r\n");
    check_text("crlf replace", "[a]\r\nx = 1\r\n", "a", "x", "7", "[a]\r\nx = 7\r\n");
    /* 7. empty file */
    check_text("empty", "", "audio", "volume", "10", "[audio]\nvolume = 10\n");
    /* 8. duplicate key: the last one (the one the reader uses) changes */
    check_text("duplicate key", "[a]\nx = 1\nx = 2\n", "a", "x", "5", "[a]\nx = 1\nx = 5\n");
    /* 9. commented-out key is not a match */
    check_text("commented key ignored", "[a]\n# x = 1\n", "a", "x", "2", "[a]\n# x = 1\nx = 2\n");
    /* 10. same key name in another section is not touched */
    check_text("other section untouched", "[a]\nx = 1\n[b]\nx = 2\n", "b", "x", "9",
               "[a]\nx = 1\n[b]\nx = 9\n");

    /* File wrapper: round trip, atomic replace, no temp file left behind. */
    {
        FILE *f = fopen(path, "wb");
        char *got;
        if (!f) { printf("ERROR cannot create %s\n", path); return 1; }
        fputs(base, f);
        fclose(f);
        if (!ini_update_file(path, "display", "scale", "4") ||
            !ini_update_file(path, "audio", "volume", "25") ||
            !ini_update_file(path, "audio", "volume", "75")) {
            printf("ERROR ini_update_file failed\n");
            g_fail = 1;
        }
        got = read_all(path);
        if (got == NULL ||
            strcmp(got, "# header comment\n[keys]\nA = X\n; keep me\n\n[Display]\n# note about scale\n"
                        "  Scale = 4\nunknown_key = whatever # stays\ntexture_filter = none\n\n"
                        "[debug]\nfps = 0\n\n[audio]\nvolume = 75\n") != 0) {
            printf("ERROR file round trip:\n%s\n", got ? got : "(null)");
            g_fail = 1;
        } else {
            printf("ok file round trip\n");
        }
        free(got);
        snprintf(tmp, sizeof(tmp), "%s.tmp", path);
        f = fopen(tmp, "rb");
        if (f) { fclose(f); printf("ERROR temp file left behind\n"); g_fail = 1; }
        else printf("ok no temp file left\n");
        /* missing file is created */
        remove(path);
        if (!ini_update_file(path, "audio", "volume", "5")) { printf("ERROR create\n"); g_fail = 1; }
        got = read_all(path);
        if (got == NULL || strcmp(got, "[audio]\nvolume = 5\n") != 0) {
            printf("ERROR create missing file: %s\n", got ? got : "(null)");
            g_fail = 1;
        } else {
            printf("ok create missing file\n");
        }
        free(got);
        remove(path);
    }
    printf(g_fail ? "FAILED\n" : "ALL OK\n");
    return g_fail;
}
