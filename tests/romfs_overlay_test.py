"""Builds and runs tests/romfs_overlay_selftest.c (RomFS/ARC0 overlay).

  python tests/romfs_overlay_test.py

Synthetic data only (no game content): tools/modkit.py builds a
level-3 RomFS with an ARC0 archive (tables compressed as in the game:
Huffman 4 bit, uncompressed, Huffman 8 bit, LZ10) and three mods. Checked:

* level-5 decompression in C == Python for all methods 0..4,
* virtual level 3: every file findable via its hash chain (as the game
  searches), contents = original or mod, new files/directories,
  priority on conflicts (higher wins, equal: later name wins),
* unchanged files keep their relative data offset,
* ARC0 overlay: replaced entry yields mod content, all other entries
  and the remaining tables stay byte-identical, file table method 0,
* an entry the archive does not have is ignored (logged),
* without an effective mod file the overlay stays inactive.
"""
import os
import random
import shutil
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import modkit  # noqa: E402

EXE = os.path.join(ROOT, "tools", "out", "romfs_overlay_selftest.exe")
WORK = os.path.join(ROOT, "tools", "out", "romfs_overlay_test")

FAILS = []


def check(cond, msg):
    print(("[OK]   " if cond else "[FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


def build():
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), "zig.exe")
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, "cc", "-std=c11", "-O1", "-Wall",
           "-I", os.path.join(ROOT, "runtime", "kernel"),
           os.path.join(ROOT, "runtime", "kernel", "romfs_overlay.c"),
           os.path.join(ROOT, "tests", "romfs_overlay_selftest.c"),
           "-o", EXE]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("BUILD ERROR:\n" + p.stderr[-3000:])
        sys.exit(1)


def wfile(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def blob(seed, n):
    r = random.Random(seed)
    # few symbols -> Huffman/LZ10 have something to do
    return bytes(r.choice(b"abcdefgh\0\x01") for _ in range(n))


def test_decomp():
    r = random.Random(7)
    cases = [b"", b"x", bytes(range(256)) * 3, b"A" * 1000, blob(1, 777),
             bytes(r.randrange(16) for _ in range(513))]
    for m in range(5):
        for i, data in enumerate(cases):
            if m in (2, 3) and len(set(data)) > 16:
                continue        # test encoder only for small alphabets
            comp = modkit.compress(data, m)
            ok_py = modkit.decompress(comp) == data
            src = os.path.join(WORK, "c%d_%d.bin" % (m, i))
            dst = src + ".out"
            wfile(src, comp)
            p = subprocess.run([EXE, "decomp", src, dst], capture_output=True, text=True)
            ok_c = p.returncode == 0 and open(dst, "rb").read() == data
            if not (ok_py and ok_c):
                check(False, "Level-5 method %d case %d: py=%s c=%s" % (m, i, ok_py, ok_c))
                return
    check(True, "Level-5 decompression C == Python (methods 0..4)")


def main():
    build()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    test_decomp()

    arc_files = {
        "img/a.bin": blob(10, 300),
        "img/b.bin": blob(11, 41),
        "txt/en/01.xs": blob(12, 123),
        "txt/en/02.xs": blob(13, 77),
        "txt/de/01.xs": blob(14, 55),
    }
    arc = modkit.build_arc0(arc_files)
    check(modkit.Arc0(arc).methods == [2, 0, 3, 1], "synthetic ARC0: table methods as in the game")
    files = {
        "data/arc/test.fa": arc,
        "data/snd/s1.bin": blob(20, 1000),
        "data/snd/s2.bin": blob(21, 17),
        "data/Movie.bin": blob(22, 4096),
        "top.bin": blob(23, 5),
        "empty.bin": b"",
    }
    l3 = modkit.build_romfs(files)
    image = os.path.join(WORK, "romfs_image.bin")
    wfile(image, b"\xAA" * 0x1000 + l3 + b"\xEE" * 0x200)   # prefix + tail

    orig = modkit.RomFS(image)
    check(all(orig.lookup(p) is not None for p in files), "Python builder: original findable by hash")

    mods = os.path.join(WORK, "mods")
    # empty mods directory -> inactive
    os.makedirs(os.path.join(mods, "empty", "romfs"))
    out = os.path.join(WORK, "virt.bin")
    p = subprocess.run([EXE, "build", image, "0x1000", mods, out], capture_output=True, text=True)
    check(p.returncode == 3, "inactive without mod file (exit %d)" % p.returncode)

    new_s1 = blob(30, 333)
    loser = blob(31, 64)
    winner = blob(32, 65)
    new_file = b"new file\n"
    new_entry = blob(33, 999)
    wfile(os.path.join(mods, "a-mod", "mod.ini"), b"name = A\npriority = 1\n")
    wfile(os.path.join(mods, "a-mod", "romfs", "data", "snd", "s1.bin"), new_s1)
    wfile(os.path.join(mods, "a-mod", "romfs", "top.bin"), loser)
    wfile(os.path.join(mods, "a-mod", "romfs", "new", "deep", "n.txt"), new_file)
    wfile(os.path.join(mods, "b-mod", "mod.ini"), b"[mod]\npriority = 5\n")
    wfile(os.path.join(mods, "b-mod", "romfs", "TOP.BIN"), winner)   # case does not matter
    wfile(os.path.join(mods, "c-mod", "fa", "data", "arc", "test.fa", "txt", "en", "02.xs"), new_entry)
    wfile(os.path.join(mods, "c-mod", "fa", "data", "arc", "test.fa", "txt", "fr", "01.xs"), b"x")
    p = subprocess.run([EXE, "build", image, "0x1000", mods, out], capture_output=True, text=True)
    print(p.stdout, end="")
    check(p.returncode == 0, "Overlay active, reading in one piece == in chunks (exit %d)" % p.returncode)
    if p.returncode != 0:
        return 1
    check("conflict" in p.stdout and "b-mod (priority 5) replaces a-mod (priority 1)" in p.stdout,
          "conflict logged, higher priority wins")
    check("txt/fr/01.xs not in archive" in p.stdout, "unknown archive entry logged and ignored")

    v = modkit.RomFS(out, 0)
    expect = dict(files)
    expect["data/snd/s1.bin"] = new_s1
    expect["top.bin"] = winner
    expect["new/deep/n.txt"] = new_file
    ok = True
    for path, data in expect.items():
        hit = v.lookup(path)
        if hit is None:
            print("  not found by hash:", path)
            ok = False
            continue
        if path == "data/arc/test.fa":
            continue
        got = v.read_file(path)
        if got != data:
            print("  Content wrong:", path)
            ok = False
    check(ok and len(v.files) == len(expect), "virtual level 3: all files by hash, contents correct")
    same = all(v.files[pth][0] == orig.files[pth][0] for pth in ("data/snd/s2.bin", "data/Movie.bin", "empty.bin"))
    check(same, "unchanged files keep their relative data offset")
    check(v.data_off % 16 == 0 and all(v.files[pth][0] % 16 == 0 for pth in v.files),
          "data offsets 16-byte aligned")

    varc_blob = v.read_file("data/arc/test.fa")
    varc = modkit.Arc0(varc_blob)
    oarc = modkit.Arc0(arc)
    check(varc.methods == [2, 0, 0, 1], "virtual ARC0: file table uncompressed, rest unchanged")
    check(varc_blob[oarc.t1:oarc.t3] == arc[oarc.t1:oarc.t3] and
          varc_blob[varc.tn:varc.td] == arc[oarc.tn:oarc.td] and
          varc_blob[0x18:0x48] == arc[0x18:0x48],
          "ARC0: header (from 0x18), directory/hash tables and names byte-identical")
    ok = True
    for path, data in arc_files.items():
        want = new_entry if path == "txt/en/02.xs" else data
        if varc.read(path) != want:
            print("  ARC0 entry wrong:", path)
            ok = False
    check(ok, "ARC0: replaced entry = mod, other entries unchanged")
    check([e[1] for e in varc.entries] == [e[1] for e in oarc.entries] and
          [e[0] for e in varc.entries] == [e[0] for e in oarc.entries],
          "ARC0: entry order/names unchanged")
    print("%d errors" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
