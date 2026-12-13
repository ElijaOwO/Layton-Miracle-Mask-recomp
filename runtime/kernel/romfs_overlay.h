/* RomFS overlay for mods (stage A).
 *
 * The game reads its RomFS through fs:USER OpenFileDirectly (SelfNCCH) only
 * as offsets into level 3 and evaluates the hash/metadata tables itself
 * If mods are active, this module builds at startup
 * a virtual level-3 layer (LayeredFS principle, Azahar
 * core/file_sys/layered_fs.cpp, read only as a reference):
 *
 *   [Header + new hash/metadata tables]  (memory)
 *   [Data area of the original]          (unchanged, same relative offsets)
 *   [replaced/new files]                 (each aligned to 16 bytes)
 *
 * Sources per mod (mods/<name>/):
 *   romfs/<path>                 replaces or adds a RomFS file
 *   fa/<archive-path>/<entry>    replaces an entry of a level-5 ARC0-
 *                                archive; the archive is virtually reassembled
 *                                (file table uncompressed,
 *                                original data unchanged, new
 *                                entries appended)
 *   mod.ini                      priority = N (higher wins), name, ...
 *
 * Generic: no file names or addresses of the game. Without an effective
 * mod file the overlay stays inactive and the runtime reads the original.
 */
#ifndef ROMFS_OVERLAY_H
#define ROMFS_OVERLAY_H

#include <stddef.h>
#include <stdint.h>

/* image_path: host image (out/romfs_image.bin), l3_base: offset of the
 * level-3 layer in it (0x1000), mods_dir: root of the mods. Returns 1 if
 * at least one mod file takes effect (virtual image active), otherwise 0. */
int rfo_init(const char *image_path, uint64_t l3_base, const char *mods_dir);
int rfo_active(void);
/* Size of the virtual level-3 layer. */
uint64_t rfo_size(void);
/* Reads from level-3 offset on; bytes beyond the end are not returned.
 * Return value: bytes read. Thread-safe. */
size_t rfo_read(uint64_t off, void *dst, size_t len);
void rfo_shutdown(void);

/* Level-5 decompression (u32 header = raw size << 3 | method; 0 = none,
 * 1 = LZ10, 2/3 = Huffman 4/8 bit, 4 = RLE). Returns a malloc buffer or
 * NULL; *out_len = raw size. Exported for self-tests. */
uint8_t *rfo_l5_decompress(const uint8_t *src, size_t n, size_t *out_len);

#endif
