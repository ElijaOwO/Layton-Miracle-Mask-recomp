/* fs: Archive (SaveData, ExtSaveData, SharedExtSaveData, SystemSaveData).
 *
 * Maps the Azahar archives (core/hle/service/fs/archive.cpp,
 * file_sys/archive_savedata.cpp, archive_extsavedata.cpp,
 * archive_systemsavedata.cpp, savedata_archive.cpp) onto
 * host directories under out/savedata/<archive>/...
 *
 * The archives themselves are 64-bit values (ArchiveHandle) in 3DS code, not
 * kernel handles.  Directory and file objects, however, are real sessions;
 * binding them to the kernel handle table is done by hle.c.
 */
#ifndef FS_ARCHIVE_H
#define FS_ARCHIVE_H

#include <stddef.h>
#include <stdint.h>

#define FS_ARCHIVE_PATH_MAX 640

/* Azahar core/file_sys/errors.h: description | module(FS=17)<<10 |
 * summary<<21 | level<<27. */
#define FS_RESULT_SUCCESS                 0x00000000u
#define FS_RESULT_NOT_FOUND               0xC8804478u  /* 120, NotFound, Status */
#define FS_RESULT_FILE_NOT_FOUND          0xC8804470u  /* 112 */
#define FS_RESULT_PATH_NOT_FOUND          0xC8804471u  /* 113 */
#define FS_RESULT_NOT_FORMATTED           0xC8A04554u  /* 340, InvalidState */
#define FS_RESULT_NOT_FOUND_INVALID_STATE  0xC8A04478u /* 120, InvalidState */
#define FS_RESULT_INVALID_ARCHIVE_HANDLE  0xC8804465u  /* 101, ArchiveNotMounted */
#define FS_RESULT_INVALID_PATH            0xE0E046BEu  /* 702, InvalidArgument, Usage */
#define FS_RESULT_FILE_ALREADY_EXISTS     0xC8A044B4u  /* 180, NothingHappened */
#define FS_RESULT_DIR_ALREADY_EXISTS      0xC8A044B9u  /* 185, NothingHappened */
#define FS_RESULT_DIRECTORY_NOT_EMPTY     0xC92044F0u  /* 240, Canceled */
#define FS_RESULT_UNEXPECTED_FILE_OR_DIR  0xE0C04702u  /* 770, NotSupported, Usage */
#define FS_RESULT_UNSUPPORTED_OPEN_FLAGS  0xE0C046F8u  /* 760, NotSupported, Usage */
#define FS_RESULT_WRITE_BEYOND_END        0xE0E046C1u  /* 705, InvalidArgument, Usage */

typedef struct {
    uint32_t total_size;
    uint32_t number_directories;
    uint32_t number_files;
    uint8_t duplicate_data;
} FsFormatInfo;

/* Base directory (normally "out/savedata"). Created if necessary. */
void fs_archive_init(const char *base_dir);

/* Program ID of the FS session.  The port does not map fs:REG; Azahar takes
 * 0 without registration (ClientSlot::program_id). */
void fs_archive_set_program_id(uint64_t program_id);
uint64_t fs_archive_program_id(void);

/* Decodes a guest path (LowPathType: 1 Empty, 2 Binary, 3 Char nested,
 * 4 Wchar) from the guest buffer.  mem_size limits each access.
 * Returns the length in bytes or -1. */
int fs_archive_decode_path(const uint8_t *mem, uint32_t mem_size, uint32_t type, uint32_t size,
                           uint32_t addr, uint8_t *out, size_t out_cap);

/* Opens an archive.  raw/raw_len is the decoded archive path (binary/char).
 * Returns an ArchiveHandle > 0 or -1; *result carries the Azahar code. */
int64_t fs_archive_open(uint32_t archive_id, const uint8_t *raw, uint32_t raw_len,
                        uint64_t program_id, uint32_t *result);
uint32_t fs_archive_close(uint64_t handle);

/* Archive ID of an open archive (e.g. 3 = SelfNCCH), 0 for an invalid
 * handle. */
uint32_t fs_archive_id(uint64_t handle);

/* Copies the host root path of an open archive. 0 on success. */
int fs_archive_root(uint64_t handle, char *out, size_t out_size);

/* ControlArchive: Azahar SaveDataArchive inherits the default (Success).  The
 * port acknowledges Commit/Rollback likewise; open files are flushed. */
uint32_t fs_archive_control(uint64_t handle, uint32_t action, uint32_t input_size,
                            uint32_t output_size);

/* File/directory operations (paths relative, with leading '/'). */
/* fixed_size is set to 1 if the archive enforces fixed file sizes
 * (ExtSaveData/SharedExtSaveData: FixSizeDiskFile). */
uint32_t fs_archive_open_file(uint64_t handle, const char *guest_path, uint32_t mode,
                              uint32_t attributes, char *host_out, size_t host_size,
                              int *fixed_size);
uint32_t fs_archive_create_file(uint64_t handle, const char *guest_path, uint64_t size,
                                uint32_t attributes);
uint32_t fs_archive_delete_file(uint64_t handle, const char *guest_path);
uint32_t fs_archive_rename_file(uint64_t src_handle, const char *src_path, uint64_t dst_handle,
                                const char *dst_path);
uint32_t fs_archive_rename_directory(uint64_t src_handle, const char *src_path,
                                     uint64_t dst_handle, const char *dst_path);
uint32_t fs_archive_create_directory(uint64_t handle, const char *guest_path, uint32_t attributes);
uint32_t fs_archive_delete_directory(uint64_t handle, const char *guest_path, int recursive);
uint32_t fs_archive_open_directory(uint64_t handle, const char *guest_path, char *host_out,
                                   size_t host_size);

/* GetFreeBytes: Azahar SaveDataArchive::GetFreeBytes returns 32 MiB. */
uint32_t fs_archive_get_free_bytes(uint64_t handle, uint64_t *bytes);

/* Formatting/format info. */
uint32_t fs_archive_get_format_info(uint32_t archive_id, const uint8_t *raw, uint32_t raw_len,
                                    uint64_t program_id, FsFormatInfo *out);
uint32_t fs_archive_format(uint32_t archive_id, const uint8_t *raw, uint32_t raw_len,
                           uint64_t program_id, const FsFormatInfo *info);
uint32_t fs_archive_create_ext(uint32_t archive_id, const uint8_t *raw, uint32_t raw_len,
                               const FsFormatInfo *info, uint64_t program_id);
uint32_t fs_archive_create_system(uint32_t high, uint32_t low, const FsFormatInfo *info);

/* Makes an existing SharedExtSaveData archive available in host state.
 * On real hardware the system archive is already present; the port creates it
 * (like Azahar with a prepared NAND directory) at startup, NOT in
 * OpenArchive.  Source: Azahar archive_extsavedata.cpp GetCorrectedPath
 * (high = 0x00048000) and FormatAsExtData (user/, boss/, metadata). */
void fs_archive_provision_shared(uint32_t save_low);

/* Directory stream (real handle object in hle.c).  fs_archive_dir_open
 * returns a slot >= 0 or -1. */
int fs_archive_dir_open(const char *host_path, uint32_t *result);
uint32_t fs_archive_dir_read(int slot, uint8_t *entries, uint32_t count, uint32_t *read);
void fs_archive_dir_close(int slot);
int fs_archive_dir_valid(int slot);

#endif
