"""Extracts the RomFS image (SelfNCCH) from the 3DS ROM.

The port needs it because the game opens its own RomFS via
fs:USER OpenFileDirectly (archive ID 3 = SelfNCCH) and then reads
the IVFC header as well as the hash/metadata tables.
"""

import struct
import sys

ROM = sys.argv[1] if len(sys.argv) > 1 else \
    r"Professor Layton and the Miracle Mask.3ds"
OUT = sys.argv[2] if len(sys.argv) > 2 else r"out\romfs_image.bin"

with open(ROM, "rb") as f:
    head = f.read(0x200)

if head[0x100:0x104] != b"NCSD":
    raise SystemExit("no NCSD header")

part_off = struct.unpack_from("<I", head, 0x120)[0]   # Partition 1 (App)
ncch_off = part_off * 0x200

with open(ROM, "rb") as f:
    f.seek(ncch_off + 0x100)
    magic = f.read(4)
    f.seek(ncch_off + 0x1B0)
    romfs_off, romfs_size = struct.unpack("<II", f.read(8))

if magic != b"NCCH":
    raise SystemExit("no NCCH at 0x%X" % ncch_off)

start = ncch_off + romfs_off * 0x200
size = romfs_size * 0x200
print("NCCH @0x%X  RomFS @0x%X  %d Byte" % (ncch_off, start, size))

with open(ROM, "rb") as f, open(OUT, "wb") as g:
    f.seek(start)
    left = size
    while left > 0:
        chunk = f.read(min(1 << 20, left))
        if not chunk:
            break
        g.write(chunk)
        left -= len(chunk)

print("written:", OUT)

# The engine's parser reads the IVFC sizes as u32 at 0x10/0x18/0x20 and the
# areas SEQUENTIALLY:
#   0x208 + L1  -> metadata, then L2, then metadata (L3).
# Therefore the actual area sizes must be stored there:
#   L1 = 0x1000 - 0x208 = 0xDF8, L2 = 0, L3 = 0xDD80 (metadata).
# With the unmodified ROM header the engine would otherwise read 0 bytes
# (measured: off=0x208 len=0x0) and cannot parse the RomFS.
#
# The values were once hardcoded (L1=0xDF8, L3=0xDD80). They are now
# derived from the image itself so other games work too:
#   L1 = Lv3 offset - 0x208
#   L3 = Lv3 file data offset (= size of the Lv3 header + metadata tables)
with open(OUT, "r+b") as f:
    ivfc = f.read(0x60)
    master_hash_size = struct.unpack_from("<I", ivfc, 0x08)[0]
    lv3_block = 1 << struct.unpack_from("<I", ivfc, 0x4C)[0]
    lv3_off = (0x60 + master_hash_size + lv3_block - 1) // lv3_block * lv3_block
    f.seek(lv3_off)
    lv3 = f.read(0x28)
    if struct.unpack_from("<I", lv3, 0)[0] != 0x28:
        raise SystemExit("no RomFS Lv3 header at 0x%X" % lv3_off)
    l1 = lv3_off - 0x208
    l3 = struct.unpack_from("<I", lv3, 0x24)[0]
    f.seek(0x10)
    f.write(struct.pack("<I", l1))
    f.seek(0x18)
    f.write(struct.pack("<I", 0))
    f.seek(0x20)
    f.write(struct.pack("<I", l3))
print("IVFC sizes set for the engine: L1=0x%X L2=0 L3=0x%X" % (l1, l3))

