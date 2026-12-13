/* Self-test driver for runtime/kernel/romfs_overlay.c (without game data).
 *
 *   romfs_overlay_selftest build <image> <l3_base> <mods> <output>
 *       builds the virtual level 3 and writes it completely to <output>
 *       (exit 0 = active, 3 = inactive). Additionally reads in
 *       odd-sized chunks to check the extent search across boundaries.
 *   romfs_overlay_selftest decomp <input> <output>
 *       Level-5 decompression of a file (comparison against Python).
 *
 * Driven by tests/romfs_overlay_test.py.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "romfs_overlay.h"

static unsigned char *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    unsigned char *b;
    long sz;
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    b = (unsigned char *)malloc((size_t)sz + 1);
    *n = fread(b, 1, (size_t)sz, f);
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "decomp") == 0) {
        size_t n = 0, raw = 0;
        unsigned char *in = slurp(argv[2], &n), *out;
        FILE *f;
        if (in == NULL) return 2;
        out = rfo_l5_decompress(in, n, &raw);
        if (out == NULL) {
            printf("Decompression failed\n");
            return 1;
        }
        f = fopen(argv[3], "wb");
        fwrite(out, 1, raw, f);
        fclose(f);
        return 0;
    }
    if (argc == 6 && strcmp(argv[1], "build") == 0) {
        unsigned long long base = strtoull(argv[3], NULL, 0);
        unsigned long long size, off;
        unsigned char *all, *chunked;
        FILE *f;
        if (!rfo_init(argv[2], base, argv[4])) return 3;
        size = rfo_size();
        all = (unsigned char *)malloc((size_t)size + 64);
        chunked = (unsigned char *)malloc((size_t)size + 64);
        if (rfo_read(0, all, (size_t)size + 64) != size) {
            printf("Read in one piece: wrong length\n");
            return 1;
        }
        for (off = 0; off < size;) {
            size_t n = (size_t)(1 + (off * 7919) % 97);
            size_t got = rfo_read(off, chunked + off, n);
            if (got == 0) break;
            off += got;
        }
        if (off != size || memcmp(all, chunked, (size_t)size) != 0) {
            printf("Read in chunks deviates\n");
            return 1;
        }
        if (rfo_read(size, chunked, 16) != 0) {
            printf("Read past the end returns data\n");
            return 1;
        }
        f = fopen(argv[5], "wb");
        fwrite(all, 1, (size_t)size, f);
        fclose(f);
        rfo_shutdown();
        return 0;
    }
    fprintf(stderr, "Usage: build <image> <base> <mods> <output> | decomp <in> <out>\n");
    return 2;
}
