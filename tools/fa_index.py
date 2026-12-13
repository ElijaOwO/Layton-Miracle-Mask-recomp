"""Read the ARC0 .fa index: name -> file offset.

Format (tools/xfsatool/arc.cpp):
  header: magic, table1, table2, table3, filenameTable, dataOffset
  table3: compressed FileEntryArc[] {crc32, unknown, offset, filesize}
  filenameTable: compressed NUL-separated names (folders end with '/')
  file offset = dataOffset + entry.offset

  python tools\\fa_index.py out\\romfs\\lt5\\arc\\lt5_a.fa --find menu_logo.xq
"""
import argparse
import struct
import sys
import zlib

LZS_MASK = 0x80
LZS_THRESHOLD = 2


def lzss_decode(buf, raw_len):
    """Level-5 LZSS (cuecomp/lzss.cpp) for a buffered block."""
    if len(buf) < 4:
        return b""
    out = bytearray()
    i = 4
    flags = 0
    mask = 0
    while len(out) < raw_len and i < len(buf):
        mask >>= 1
        if mask == 0:
            flags = buf[i]
            i += 1
            mask = LZS_MASK
        if not (flags & mask):
            if i >= len(buf):
                break
            out.append(buf[i])
            i += 1
        else:
            if i + 1 >= len(buf):
                break
            pos = (buf[i] << 8) | buf[i + 1]
            i += 2
            length = (pos >> 12) + LZS_THRESHOLD + 1
            back = (pos & 0xFFF) + 1
            for _ in range(length):
                if len(out) >= raw_len:
                    break
                out.append(out[-back])
    return bytes(out[:raw_len])


def huf_decode(buf, raw_len, num_bits):
    """Level-5 Huffman (cuecomp/huffman.cpp, HUF_Decode)."""
    if len(buf) < 5:
        return b""
    pak = 4
    tree = pak
    pak += (buf[tree] + 1) * 2
    out = bytearray()
    pos = buf[tree + 1]
    nxt = 0
    mask4 = 0
    code = 0
    cur = 0
    nbits = 0
    while len(out) < raw_len:
        mask4 >>= 1
        if mask4 == 0:
            if pak + 4 > len(buf):
                break
            code = struct.unpack_from("<I", buf, pak)[0]
            pak += 4
            mask4 = 0x80000000
        nxt += ((pos & 0x3F) + 1) * 2
        if not (code & mask4):
            ch = pos & 0x80
            pos = buf[tree + nxt] if tree + nxt < len(buf) else 0
        else:
            ch = pos & 0x40
            pos = buf[tree + nxt + 1] if tree + nxt + 1 < len(buf) else 0
        if ch:
            # Level-5 Huff4: low nibble first (directory tables of the
            # ARC0 archives); Huff8: one symbol = one byte.
            cur |= (pos & ((1 << num_bits) - 1)) << nbits
            nbits += num_bits
            if nbits == 8:
                out.append(cur & 0xFF)
                cur = 0
                nbits = 0
            pos = buf[tree + 1]
            nxt = 0
    return bytes(out[:raw_len])


def rle_decode(buf, raw_len):
    """Level-5 RLE (method 4): flag byte, bit 7 = repetition."""
    out = bytearray()
    i = 4
    while len(out) < raw_len and i < len(buf):
        flag = buf[i]
        i += 1
        if flag & 0x80:
            n = (flag & 0x7F) + 3
            if i >= len(buf):
                break
            out += bytes([buf[i]]) * n
            i += 1
        else:
            n = (flag & 0x7F) + 1
            out += buf[i:i + n]
            i += n
    return bytes(out[:raw_len])


def decompress(buf):
    """Level-5 compression: u32 header = (raw size << 3) | method.

    Method 0 = uncompressed, 1 = LZ10, 2 = Huffman 4 bit, 3 = Huffman
    8 bit, 4 = RLE (Kuriimu2 Level5Compressor; the game itself uses method 0
    for the directory hash table of the ARC0 archives).
    """
    if len(buf) < 4:
        return b""
    head = struct.unpack_from("<I", buf, 0)[0]
    size, method = head >> 3, head & 7
    if method == 0:
        return bytes(buf[4:4 + size])
    if method == 1:
        return lzss_decode(buf, size)
    if method in (2, 3):
        return huf_decode(buf, size, 4 if method == 2 else 8)
    if method == 4:
        return rle_decode(buf, size)
    raise ValueError("unknown Level-5 compression %d" % method)


def parse(path):
    d = open(path, "rb").read()
    magic, t1, t2, t3, names_off, data_off = struct.unpack_from("<6I", d, 0)
    if magic != 0x30435241:
        raise SystemExit("not ARC0: %s" % path)
    names = decompress(d[names_off:data_off])
    table = decompress(d[t3:names_off])
    toc = {}
    for i in range(0, len(table) - 15, 16):
        crc, _unk, off, size = struct.unpack_from("<4I", table, i)
        toc[crc] = (data_off + off, size)
    files, folders = [], []
    cur = ""
    for name in names.split(b"\0"):
        if not name:
            continue
        text = name.decode("latin-1")
        if text.endswith("/"):
            folders.append(text)
            cur = text
            continue
        files.append((cur + text, text, zlib.crc32(name) & 0xFFFFFFFF))
    return d, data_off, toc, files, folders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--find")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--verify", action="store_true",
                    help="check offset content against the .xq magic")
    args = ap.parse_args()
    d, data_off, toc, files, folders = parse(args.archive)
    print("data=0x%X entries=%d names=%d folders=%d"
          % (data_off, len(toc), len(files), len(folders)))
    shown = 0
    for full, base, crc in files:
        if args.find and args.find not in full:
            continue
        hit = toc.get(crc)
        if hit is None:
            continue
        off, size = hit
        note = ""
        if args.verify and size >= 4:
            note = " magic=%s" % d[off:off + 4].hex()
        print("%-42s off=0x%08X size=0x%X%s" % (full, off, size, note))
        shown += 1
        if shown >= args.limit:
            break
    if args.find and shown == 0:
        print("not found:", args.find)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
