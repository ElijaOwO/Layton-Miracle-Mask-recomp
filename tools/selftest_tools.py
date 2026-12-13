"""Self-test for the recompiler scan, builder, modkit and release packaging.

  python tools/selftest_tools.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "tools" / "out" / "selftest_tools"


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def test_pica_regs():
    p = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "test_pica_c.py")],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    need(p.returncode == 0, "test_pica_c Exit %d\n%s"
         % (p.returncode, p.stdout[-1200:]))
    need("RESULT: OK" in p.stdout, "PICA checks failed")


def test_modkit():
    """modkit with synthetic data: Level-5 encoder/decoder, Level-3
    builder/reader (hash search), ARC0 and XSCR text replacement (no game content)."""
    import random
    import struct
    import modkit
    r = random.Random(3)
    samples = [b"", b"a", b"abcabcabcabc" * 50, bytes(r.randrange(8) for _ in range(999)),
               bytes(range(256)) * 4]
    for m in range(5):
        for data in samples:
            if m in (2, 3) and len(set(data)) > 16:
                continue
            need(modkit.decompress(modkit.compress(data, m)) == data,
                 "Level-5 method %d round trip (%d bytes)" % (m, len(data)))
    files = {"a/b/c.bin": b"123", "a/d.bin": b"x" * 40, "e.bin": b"", "a/b/f.bin": b"q"}
    img = OUT / "modkit_romfs.bin"
    img.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(modkit.build_romfs(files))
    rf = modkit.RomFS(img, 0)
    for path, data in files.items():
        need(rf.lookup(path) == rf.files[path][:2], "Hash lookup " + path)
        need(rf.read_file(path) == data, "Content " + path)
    arc = modkit.Arc0(modkit.build_arc0({"x/1.xs": b"one1", "x/2.xs": b"two2", "y/3.xs": b"thr3"}))
    need(arc.methods == [2, 0, 3, 1] and arc.read("x/2.xs") == b"two2", "ARC0 read")
    # XSCR: header 0x14, sections 0/1/2; the test mod replaces the first text run
    sec = [modkit.compress(b"\0" * 8, 1), modkit.compress(b"\1" * 12, 0)]
    text = b"\x01\x02\0<T><M1>Hello Worl.<W> Rest\r\nLine\0"
    body = sec[0] + b"\0" * ((-len(sec[0])) % 4)
    s1 = 0x14 + len(body)
    body += sec[1]
    s2 = 0x14 + len(body)
    blob = b"XSCR" + struct.pack("<HHIII", 1, 5, 0, s1 // 4, s2 // 4) + body + modkit.compress(text, 1)
    secs = modkit.xscr_sections(blob)
    need(secs[2][3] == text and secs[2][2] == 1, "XSCR sections")
    s, e = modkit.first_text_run(text)
    need(text[s:e] == b"Hello Worl.", "first text run")
    raw = bytearray(text)
    raw[s:e] = b"TEST".ljust(e - s)
    new = modkit.xscr_replace_last(blob, bytes(raw), 0)
    need(modkit.xscr_sections(new)[2][3] == bytes(raw) and new[:s2] == blob[:s2],
         "XSCR text section replaced, header/sections 0-1 unchanged")


def test_call_mode():
    """BLX switches the instruction set, BL keeps it (scan seeds)."""
    import capstone.arm as A
    from recomp import isa, scan
    cases = [
        ("000000eb", False, A.ARM_INS_BL, False),   # ARM  BL  -> ARM
        ("000000fa", False, A.ARM_INS_BLX, True),   # ARM  BLX -> Thumb
        ("00f000f8", True, A.ARM_INS_BL, True),     # Thumb BL -> Thumb
        ("00f040e8", True, A.ARM_INS_BLX, False),   # Thumb BLX -> ARM
    ]
    for raw, caller_thumb, ins_id, want_thumb in cases:
        ins = isa.decode(bytes.fromhex(raw), isa.ARM_BASE, thumb=caller_thumb)
        need(ins is not None and ins.id == ins_id,
             "%s not decoded as the expected instruction" % raw)
        got = scan.call_target_thumb(ins, caller_thumb)
        need(got is want_thumb,
             "%s: target mode %s instead of %s" % (raw, got, want_thumb))


def test_ldrpc_veneer():
    """An ARM veneer `ldr pc,[pc,#-4]` + Thumb target is seeded as a Thumb function."""
    import struct
    from recomp import isa, scan
    base = isa.ARM_BASE
    data = bytearray(0x40)
    struct.pack_into("<I", data, 0x00, 0xE51FF004)   # ldr pc, [pc, #-4]
    struct.pack_into("<I", data, 0x04, base + 0x11)  # Thumb target 0x100010 | 1
    data[0x10:0x12] = b"\x70\x47"                    # bx lr
    res = scan.scan(bytes(data), [(base, "entry", False)])
    fn = res.functions.get(base)
    need(fn is not None, "entry function missing")
    need((base + 0x10, True) in fn.calls,
         "Veneer target missing/mode wrong: %s" % sorted(fn.calls))
    target = res.functions.get(base + 0x10)
    need(target is not None and target.thumb,
         "Thumb target not created as a Thumb function")


def test_veneer_thumb_seed():
    """A veneer (`add r12,pc,#1; bx r12`) and an `ldr pc` stub seed Thumb targets."""
    import struct
    from recomp import isa, scan

    code = bytearray(0x40)
    code[0:8] = bytes.fromhex("01c08fe21cff2fe1")   # add r12,pc,#1; bx r12
    code[8:14] = bytes.fromhex("00b500207047")      # push {lr}; movs r0,#0; bx lr
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    need(0x00100008 in res.functions,
         "Thumb target of the veneer not seeded: %s"
         % sorted("%08X" % a for a in res.functions))
    need(res.functions[0x00100008].thumb,
         "Veneer target decoded as ARM instead of Thumb")

    code = bytearray(0x60)
    code[0:4] = struct.pack("<I", 0xEA000006)       # b 0x100020
    code[0x20:0x24] = bytes.fromhex("04f01fe5")     # ldr pc,[pc,#-4]
    code[0x24:0x28] = struct.pack("<I", 0x00100039) # Literal 0x100039 (Thumb)
    code[0x38:0x3E] = bytes.fromhex("00b500207047")
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    need(0x00100038 in res.functions and res.functions[0x00100038].thumb,
         "ldr-pc stub target not seeded as a Thumb function: %s"
         % sorted("%08X" % a for a in res.functions))


def test_pic_thumb_callback_seed():
    """`ldr r1,[pc,#4]; add r1, pc` forms a Thumb function pointer
    (callback, only stored) -> the target is seeded as a function."""
    import struct
    from recomp import isa, scan
    base = isa.ARM_BASE
    code = bytearray(0x20)
    code[0x00:0x02] = struct.pack("<H", 0x4901)   # ldr r1, [pc, #4]  (Literal @0x08)
    code[0x02:0x04] = struct.pack("<H", 0x4479)   # add r1, pc        (pc = 0x02+4)
    code[0x04:0x06] = struct.pack("<H", 0x6001)   # str r1, [r0]
    code[0x06:0x08] = struct.pack("<H", 0x4770)   # bx lr
    code[0x08:0x0C] = struct.pack("<I", 0x11 - 6) # offset -> base + 0x11 (Thumb)
    code[0x10:0x16] = bytes.fromhex("00b500207047")
    res = scan.scan(bytes(code), [(base, "entry", True)])
    need((base + 0x10) in res.functions and res.functions[base + 0x10].thumb,
         "PIC callback not seeded as a Thumb function: %s"
         % sorted("%08X" % a for a in res.functions))


def test_offset_table_seed():
    """`add pc,rX,rB` through an offset table seeds the handlers.

    The game's image decoder jumps this way to format handlers that lie BEFORE the
    function start (0x16A6F8 ...). Without a seed, the jump ended in the
    no-op and SP became unbalanced.
    """
    import struct
    from recomp import isa, scan

    code = bytearray(0x60)
    code[0x00:0x04] = bytes.fromhex("10608fe2")   # add r6, pc, #0x10
    code[0x04:0x08] = bytes.fromhex("055196e7")   # ldr r5,[r6,r5,lsl #2]
    code[0x08:0x0C] = bytes.fromhex("06f085e0")   # add pc, r5, r6
    code[0x18:0x1C] = struct.pack("<I", 0x18)     # offset -> 0x100030
    code[0x1C:0x20] = struct.pack("<I", 0x0)      # self-reference: default
    code[0x20:0x24] = struct.pack("<I", 0x0)      # self-reference: default
    code[0x24:0x28] = struct.pack("<I", 0x38)     # offset -> 0x100050
    code[0x30:0x34] = bytes.fromhex("00402de9")   # push {lr}
    code[0x34:0x38] = bytes.fromhex("0000a0e3")   # mov r0,#0
    code[0x38:0x3C] = bytes.fromhex("0080bde8")   # pop {pc}
    code[0x50:0x54] = bytes.fromhex("00402de9")   # push {lr}
    code[0x54:0x58] = bytes.fromhex("0000a0e3")   # mov r0,#0
    code[0x58:0x5C] = bytes.fromhex("0080bde8")   # pop {pc}
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    need(0x00100030 in res.functions,
         "Offset table target not seeded: %s"
         % sorted("%08X" % a for a in res.functions))
    # The two self-references must not end the search (in the game, the
    # 8/16-bit handlers 0x16AA08/20 resp. 0x16AF84/9C follow them).
    need(0x00100050 in res.functions,
         "Target behind self-references not seeded: %s"
         % sorted("%08X" % a for a in res.functions))

    # Second form: index already in bytes (`ldr rX,[rB,rI]`) and a negative
    # offset to a target BEFORE the table (like 0x16CF48 -> 0x16CEE4).
    code = bytearray(0x48)
    code[0x00:0x04] = bytes.fromhex("34608fe2")   # add r6, pc, #0x34
    code[0x04:0x08] = bytes.fromhex("085096e7")   # ldr r5,[r6,r8]
    code[0x08:0x0C] = bytes.fromhex("05f086e0")   # add pc, r6, r5
    code[0x10:0x14] = bytes.fromhex("00402de9")   # push {lr}
    code[0x14:0x18] = bytes.fromhex("0000a0e3")   # mov r0,#0
    code[0x18:0x1C] = bytes.fromhex("0080bde8")   # pop {pc}
    code[0x3C:0x40] = struct.pack("<I", 0xFFFFFFD4)  # -> 0x100010
    code[0x40:0x44] = struct.pack("<I", 0)           # points into the table: end
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    need(0x00100010 in res.functions,
         "Offset table without lsl#2/negative not seeded: %s"
         % sorted("%08X" % a for a in res.functions))


def test_chained_pc_add_seed():
    """`add rN, pc, #hi` + `add rN, rN, #lo` before `mov pc, rN` seeds the target.

    The image decoder computes the address of a format handler in two steps
    (e.g. 0x16C3B0: `add r4, pc, #0x2000; add r4, r4, #0x354;
    movle pc, r4` -> 0x16E70C). Without carrying the value forward, 0x16E3B8 remains
    and the handler is missing; from the 42nd video frame the movie ends in the no-op.
    """
    from recomp import isa, scan

    code = bytearray(0x38)
    code[0x00:0x04] = bytes.fromhex("10408fe2")   # add r4, pc, #0x10
    code[0x04:0x08] = bytes.fromhex("104084e2")   # add r4, r4, #0x10
    code[0x08:0x0C] = bytes.fromhex("000050e3")   # cmp r0, #0
    code[0x0C:0x10] = bytes.fromhex("04f0a0d1")   # movle pc, r4
    code[0x10:0x14] = bytes.fromhex("1eff2fe1")   # bx lr (fall-through)
    code[0x28:0x2C] = bytes.fromhex("00402de9")   # push {lr}
    code[0x2C:0x30] = bytes.fromhex("0000a0e3")   # mov r0,#0
    code[0x30:0x34] = bytes.fromhex("0080bde8")   # pop {pc}
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    blocks = {b.addr for f in res.functions.values() for b in f.blocks}
    need(0x00100028 in blocks,
         "Two-step PC address not decoded as a block: %s"
         % sorted("%08X" % a for a in blocks))


def test_dynamic_pc_resume():
    """Return of a table target into the middle of the calling function.

    The IDCT helpers of the image decoder are jumped to via `add lr, pc, #4; add pc, rN, rM`
    and return with `mov pc, lr` into the next block of the *calling*
    function (verified: LR 0x0016A600 from 0x0016EF38).
    The emitter must resolve this guest PC back into a local block,
    instead of leaving the function (otherwise r0-r6 and the epilogue are lost).
    """
    from recomp import emit

    em = emit.Emitter(0x0016A590, thumb=False)
    em.block_labels = {0x0016A590, 0x0016A600, 0x0016A680}
    em.pc_targets = set(em.block_labels)
    code = "\n".join(em.dynamic_pc("0x0016EF3Cu"))
    need("arm_call_guest(c, t); break;" in code,
         "Foreign target is not resolved via arm_call_guest:\n%s" % code)
    tail = code.split("break;", 1)[1]
    need("case 0x0016A600u: goto L_0016A590_0016A600;" in tail,
         "Return into the middle of the function missing:\n%s" % code)
    need("default: return;" in tail, "no fallthrough out of the resume switch:\n%s" % code)
def _fake_cci(product=b"CTR-P-AKKP", program_id=0x00040000000A8600, code=b"A" * 100,
              encrypted=False, truncate=0):
    """Synthetic NCSD dump (no game content): partition 0 = NCCH with
    ExeFS (.code) and RomFS (IVFC magic)."""
    import struct
    mu = 0x200
    p0 = 0x4000
    exefs = bytearray(0x200)
    struct.pack_into("<8sII", exefs, 0, b".code", 0, len(code))
    exefs += code + bytes((-len(code)) % mu)
    romfs = b"IVFC" + bytes(mu - 4)
    ncch = bytearray(0x200)
    ncch[0x100:0x104] = b"NCCH"
    struct.pack_into("<Q", ncch, 0x108, program_id)
    struct.pack_into("<Q", ncch, 0x118, program_id)
    ncch[0x150:0x150 + len(product)] = product
    ncch[0x188 + 7] = 0 if encrypted else 0x04
    exefs_off = 1
    romfs_off = exefs_off + len(exefs) // mu
    struct.pack_into("<II", ncch, 0x1A0, exefs_off, len(exefs) // mu)
    struct.pack_into("<II", ncch, 0x1B0, romfs_off, len(romfs) // mu)
    if encrypted:
        exefs = bytes(b ^ 0x5A for b in exefs)
        romfs = bytes(b ^ 0x5A for b in romfs)
    part = bytes(ncch) + bytes(exefs) + romfs
    head = bytearray(p0)
    head[0x100:0x104] = b"NCSD"
    struct.pack_into("<II", head, 0x120, p0 // mu, len(part) // mu)
    data = bytes(head) + part
    return data[:len(data) - truncate] if truncate else data


def test_builder_dumpcheck():
    """Builder dump check (tools/builder.py) with synthetic headers:
    tested dump, other regions/code (accepted as untested), wrong
    format/game, encrypted, incomplete."""
    import hashlib
    import struct
    import builder
    d = OUT / "dumpcheck"
    d.mkdir(parents=True, exist_ok=True)
    code = b"A" * 100
    good_hash = hashlib.sha256(code).hexdigest()

    def expect(name, data, want, tested=None, **kw):
        f = d / (name + ".3ds")
        f.write_bytes(data)
        try:
            info = builder.check_dump(str(f), code_sha256=kw.get("h", good_hash))
            got = "ok"
            if tested is not None:
                need(info["tested"] == tested, "%s: tested flag %s, expected %s"
                     % (name, info["tested"], tested))
        except builder.DumpError as e:
            got = e.code
            need(e.message and e.message.isascii(), "%s: message English/ASCII" % name)
        need(got == want, "%s: expected %s, got %s" % (name, want, got))
        return info if got == "ok" else None

    info = expect("ok", _fake_cci(), "ok", tested=True)
    need(info["region"] == "European", "EUR region name: %s" % info["region"])
    expect("small", b"x" * 100, "not_3ds")
    expect("random", bytes(0x400), "not_3ds")
    cia = bytearray(0x400)
    struct.pack_into("<I", cia, 0, 0x2020)
    expect("cia", bytes(cia), "cia")
    ncch = bytearray(0x400)
    ncch[0x100:0x104] = b"NCCH"
    expect("cxi", bytes(ncch), "ncch")
    # Other regions of the game and a different code hash: accepted, untested.
    info = expect("usa", _fake_cci(product=b"CTR-P-AKKE", program_id=0x00040000000A8500),
                  "ok", tested=False)
    need(info["region"] == "North American", "USA region name: %s" % info["region"])
    info = expect("jpn", _fake_cci(product=b"CTR-P-AKKJ", program_id=0x00040000000A8400),
                  "ok", tested=False)
    need(info["region"] == "Japanese", "JPN region name: %s" % info["region"])
    need(builder.untested_warning(info) ==
         "@warning untested version: Japanese (CTR-P-AKKJ)", "warning line format")
    expect("other_code", _fake_cci(code=b"B" * 100), "ok", tested=False)
    expect("other", _fake_cci(product=b"CTR-P-ABCD", program_id=0x0004000000001234), "wrong_game")
    expect("wrong_id", _fake_cci(program_id=0x0004000000001234), "ok", tested=False)
    expect("encrypted", _fake_cci(encrypted=True), "encrypted")
    expect("truncated", _fake_cci(truncate=0x100), "truncated")
    try:
        builder.check_dump(str(d / "does_not_exist.3ds"))
        need(False, "missing file accepted")
    except builder.DumpError as e:
        need(e.code == "not_found", "missing file: " + e.code)
    # Seeds only for the exact tested code (decided from the kept code.bin).
    sd = d / "seedcheck"
    (sd / "exefs").mkdir(parents=True, exist_ok=True)
    (sd / "exefs" / "code.bin").write_bytes(b"not the real code")
    need(not builder.seeds_apply(str(sd)), "seeds must not apply to other code")
    need(not builder.seeds_apply(str(sd / "missing")), "seeds must not apply without code.bin")
    # Default value: hash of the real EUR .code, not the synthetic one
    need(builder.CODE_SHA256 != good_hash and len(builder.CODE_SHA256) == 64,
         "CODE_SHA256 set")


def test_builder_rebuild_stamp():
    """`builder.py rebuild` (launcher update path) fails with a clear @error and
    exit != 0 if the kept game files are missing and creates nothing; `stamp`
    is a stable 64-digit hash."""
    import re
    import subprocess
    game = OUT / "rebuild_game"
    shutil.rmtree(game, ignore_errors=True)
    (game / "out" / "exefs").mkdir(parents=True)
    exe = [sys.executable, str(ROOT / "tools" / "builder.py")]
    p = subprocess.run(exe + ["rebuild", "--game", str(game), "--release"],
                       capture_output=True, text=True)
    need(p.returncode != 0, "rebuild without kept code.bin must fail")
    errs = [l for l in p.stdout.splitlines() if l.startswith("@error ")]
    need(len(errs) == 1 and "kept game files are missing" in errs[0], "rebuild @error: %r" % p.stdout)
    need(errs[0].isascii(), "rebuild @error English/ASCII")
    need(not (game / "out" / "port.exe").exists() and not (game / "build").exists(),
         "failed rebuild created output")
    # code.bin present but RomFS missing: still a clear error
    (game / "out" / "exefs" / "code.bin").write_bytes(b"x")
    p = subprocess.run(exe + ["rebuild", "--game", str(game)], capture_output=True, text=True)
    need(p.returncode != 0 and "incomplete" in p.stdout, "rebuild with partial files: %r" % p.stdout)
    s1 = subprocess.run(exe + ["stamp"], capture_output=True, text=True).stdout.strip()
    s2 = subprocess.run(exe + ["stamp"], capture_output=True, text=True).stdout.strip()
    need(re.fullmatch(r"[0-9a-f]{64}", s1) and s1 == s2, "stamp stable: %r %r" % (s1, s2))
    shutil.rmtree(game, ignore_errors=True)


def test_package_payload():
    """tools/package.py payload: stream/chunk/header format and the LZMS
    round trip through the Windows Compression API (the launcher reads the
    same format in C, launcher/launcher.c)."""
    import hashlib
    import struct
    sys.path.insert(0, str(ROOT / "tools"))
    import package
    d = OUT / "payload_test"
    shutil.rmtree(d, ignore_errors=True)
    (d / "stage" / "a" / "b").mkdir(parents=True)
    blob = hashlib.sha256(b"x").digest() * 3000
    files = {"a/one.txt": b"hello", "a/b/empty.bin": b"", "z.dat": blob * 40}
    for rel, data in files.items():
        (d / "stage" / rel).write_bytes(data)
    (d / "launcher.exe").write_bytes(b"MZ" + b"\0" * 100)
    lst = package.list_files(str(d / "stage"))
    need([r for r, _ in lst] == sorted(files), "file list: %r" % lst)
    stamp = "ab" * 32
    comp, stream, digest, table = package.build_payload(
        lst, str(d / "launcher.exe"), str(d / "out.exe"), stamp)
    package.verify_payload(str(d / "out.exe"), stream, digest, table, stamp)
    data = (d / "out.exe").read_bytes()
    need(data.startswith(b"MZ") and data[-24:-16] == package.MAGIC, "trailer magic")
    hoff, hsize = struct.unpack("<QQ", data[-16:])
    need(hoff + hsize + 24 == len(data), "trailer sizes")
    # re-read the stream the way the launcher does and compare every file
    cab = package.Cabinet()
    raw = b""
    for i in range(len(table)):
        off, c, r = struct.unpack_from("<QII", data, hoff + 32 + len(stamp) + 16 * i)
        raw += cab.decompress(data[off:off + c], r)
    pos = 0
    got = {}
    while pos < len(raw):
        n, = struct.unpack_from("<I", raw, pos)
        name = raw[pos + 4:pos + 4 + n].decode()
        size, = struct.unpack_from("<Q", raw, pos + 4 + n)
        pos += 12 + n
        got[name] = raw[pos:pos + size]
        pos += size
    need(got == files, "payload content differs")
    shutil.rmtree(d, ignore_errors=True)


def test_ldr_pc_stack_return():
    """`ldr pc,[sp],#imm` is an epilogue (return), not an indirect call.

    The ARM epilogue `add sp,#n; pop {callee-saved}; ldr pc,[sp],#m` loads the
    return address of this C call. An arm_call_guest at this address would
    start a guest function in the middle of the calling function (or end as a
    no-op in out/missing_calls.txt); the correct behavior is the return (`return`).
    """
    from recomp import isa, emit
    ins = isa.decode(bytes.fromhex("14f09de4"), isa.ARM_BASE)  # ldr pc,[sp],#0x14
    need(ins is not None, "ldr pc,[sp],#4 not decoded")
    em = emit.Emitter(isa.ARM_BASE)
    em.block_labels = {isa.ARM_BASE}
    lines = em.mem(ins)
    text = "\n".join(lines)
    need("return;" in text, "Epilogue without return: %s" % text)
    need("arm_call_guest" not in text,
         "Epilogue goes through arm_call_guest: %s" % text)

    # The return from the stack must perform the SP writeback (the epilogue
    # pops the arguments with it); `return` follows afterwards.
    need("c->r[13] = a + o" in text, "SP writeback missing: %s" % text)

    # Cross-check: `ldr pc,[sp]` (without writeback) is likewise a return.
    ins2 = isa.decode(bytes.fromhex("00f09de5"), isa.ARM_BASE)  # ldr pc,[sp]
    need(ins2 is not None, "ldr pc,[sp] not decoded")
    text2 = "\n".join(em.mem(ins2))
    need("arm_call_guest" not in text2,
         "ldr pc,[sp] goes through arm_call_guest: %s" % text2)


def test_pc_relative_lr_continuation():
    """`add lr, pc, #imm` marks table handlers as pseudo subprograms.

    The handler returns via `mov pc, lr` into the middle of the calling function
    (0x16A5F4 -> 0x16A600, 0x16EF38). Only such functions need the continuation
    check after arm_call_guest; this keeps the generated code small.
    """
    from recomp import isa, scan, cli
    code = bytearray(0x40)
    code[0x00:0x04] = bytes.fromhex("04e08fe2")   # add lr, pc, #4
    code[0x04:0x08] = bytes.fromhex("010000eb")   # bl 0x100010
    code[0x08:0x0C] = bytes.fromhex("1eff2fe1")   # bx lr
    code[0x10:0x14] = bytes.fromhex("0000a0e3")   # mov r0, #0
    code[0x14:0x18] = bytes.fromhex("1eff2fe1")   # bx lr
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    fn = res.functions[isa.ARM_BASE]
    need(cli.has_pc_relative_lr(fn), "add lr,pc not detected")
    plain = res.functions.get(isa.ARM_BASE + 0x10)
    need(plain is not None and not cli.has_pc_relative_lr(plain),
         "function without PC-LR wrongly marked")


def test_mov_lr_pc_continuation():
    """`mov lr, pc; mov pc, rN` is a call: the instruction after the jump
    must become a block and a pseudo-call continuation. Otherwise the
    generated C function returns early when the callee comes back and skips
    its own epilogue (callee-saved registers and sp not restored)."""
    from recomp import isa, scan
    code = bytearray(0x20)
    code[0x00:0x04] = bytes.fromhex("0fe0a0e1")   # mov lr, pc
    code[0x04:0x08] = bytes.fromhex("06f0a0e1")   # mov pc, r6
    code[0x08:0x0C] = bytes.fromhex("0000a0e3")   # mov r0, #0
    code[0x0C:0x10] = bytes.fromhex("1eff2fe1")   # bx lr
    res = scan.scan(bytes(code), [(isa.ARM_BASE, "entry", False)])
    fn = res.functions[isa.ARM_BASE]
    starts = {b.addr for b in fn.blocks}
    need(isa.ARM_BASE + 8 in starts, "continuation after `mov pc, r6` is not a block: %s"
         % sorted(hex(a) for a in starts))
    info = {}
    for b in fn.blocks:
        info.update(scan.pseudo_call_info(b, False))
    need(info.get(isa.ARM_BASE + 4) == isa.ARM_BASE + 8,
         "`mov pc, r6` not recognised as call with LR continuation: %r" % info)


def test_branch_pair_and_pointer_seeds():
    """`bne X; beq Y` has no fall-through, so the literal pool behind it and
    the next function must not be decoded as part of this one. A pointer to
    a word that decodes as a conditional instruction (a literal) is no
    function start; the real function behind the literal must still be
    found through its own pointer."""
    from recomp import isa, scan
    B = isa.ARM_BASE
    code = bytearray(0x28)
    code[0x00:0x04] = bytes.fromhex("000050e3")   # cmp r0, #0
    code[0x04:0x08] = bytes.fromhex("0200001a")   # bne +0x14
    code[0x08:0x0C] = bytes.fromhex("0200000a")   # beq +0x18
    code[0x0C:0x10] = bytes.fromhex("00a61100")   # literal (decodes as andseq)
    code[0x10:0x14] = bytes.fromhex("0100a0e3")   # next function: mov r0, #1
    code[0x14:0x18] = bytes.fromhex("1eff2fe1")   # bx lr
    code[0x18:0x1C] = bytes.fromhex("1eff2fe1")   # bx lr
    code[0x20:0x24] = (B + 0x10).to_bytes(4, "little")   # real pointer
    code[0x24:0x28] = (B + 0x0C).to_bytes(4, "little")   # pointer to literal
    res = scan.scan(bytes(code), [(B, "entry", False)], seed_pointers=True)
    starts = {b.addr for b in res.functions[B].blocks}
    need(B + 0x0C not in starts, "fall-through after `bne; beq` was decoded: %s"
         % sorted(hex(a) for a in starts))
    need(B + 0x0C not in res.functions, "pointer to a literal accepted as function")
    need(B + 0x10 in res.functions, "function behind the literal pool not found: %s"
         % sorted(hex(a) for a in res.functions))


def test_far_jump_table_cases():
    """A jump table far from the function start (function body continued via
    a tail `b`) must still get its local switch cases. With a window measured
    from the function start the cases were dropped and the jump went to
    arm_call_guest, which has no entry for a local block."""
    from recomp import isa, emit
    B = isa.ARM_BASE
    far = B + 0x50000
    data = bytearray(far - B + 4)
    data[far - B:far - B + 4] = bytes.fromhex("00f19f37")   # ldrlo pc, [pc, r0, lsl #2]
    ins = isa.decode(bytes(data), far)
    need(ins is not None, "ldrlo pc table jump not decoded")
    em = emit.Emitter(B)
    em.block_labels = {B, far, far + 0x40}
    text = "\n".join(em.emit(ins))
    need("case 0x%08Xu" % (far + 0x40) in text,
         "far jump-table case missing: %s" % text)


def test_pointer_seed_at_jump_target():
    """A leaf function without prologue that another function reaches by a
    tail `b` is decoded as part of that caller. A pointer to it (vtable) must
    still create a function entry, because control flow enters there."""
    from recomp import isa, scan
    B = isa.ARM_BASE
    code = bytearray(0x18)
    code[0x00:0x04] = bytes.fromhex("000000ea")   # b +0x08 (tail jump)
    code[0x04:0x08] = bytes.fromhex("0000a0e1")   # mov r0, r0 (unreachable)
    code[0x08:0x0C] = bytes.fromhex("0100a0e3")   # leaf: mov r0, #1
    code[0x0C:0x10] = bytes.fromhex("1eff2fe1")   # bx lr
    code[0x10:0x14] = (B + 0x08).to_bytes(4, "little")   # vtable pointer
    res = scan.scan(bytes(code), [(B, "entry", False)], seed_pointers=True)
    need(B + 0x08 in res.functions, "pointer to tail-jump target rejected: %s"
         % sorted(hex(a) for a in res.functions))


def test_relative_table_seeds():
    """A table of self-relative offsets (armcc static initializers: entry
    address + word = function) yields function seeds; zeros, short runs and
    random-looking words do not."""
    from recomp import isa, scan
    B = isa.ARM_BASE
    n = 10
    code = bytearray(0x40 + 8 * n + 0x80)
    code[0:4] = bytes.fromhex("1eff2fe1")                   # entry: bx lr
    fn0 = 0x40
    tab = fn0 + 8 * n + 0x10
    for i in range(n):                                      # mov r0,#i ; bx lr
        code[fn0 + 8 * i:fn0 + 8 * i + 4] = (0xE3A00000 | i).to_bytes(4, "little")
        code[fn0 + 8 * i + 4:fn0 + 8 * i + 8] = bytes.fromhex("1eff2fe1")
        code[tab + 4 * i:tab + 4 * i + 4] = ((fn0 + 8 * i) - (tab + 4 * i)).to_bytes(
            4, "little", signed=True)
    seeds = scan.relative_table_seeds(bytes(code))
    got = {a for a, _, _ in seeds}
    want = {B + fn0 + 8 * i for i in range(n)}
    need(got == want, "table targets wrong: %s" % sorted(hex(a) for a in got))
    res = scan.scan(bytes(code), [(B, "entry", False)], seed_relative=True)
    need(want <= set(res.functions), "table functions not scanned")
    res = scan.scan(bytes(code), [(B, "entry", False)])
    need(not (want & set(res.functions)), "functions found without the table seed flag")
    short = bytearray(code)
    short[tab + 4 * 7:tab + 4 * n] = bytes(4 * (n - 7))     # run of 7 < min_run
    need(not scan.relative_table_seeds(bytes(short)), "short run accepted")
    need(not scan.relative_table_seeds(bytes(0x400)), "zero words accepted")


def test_pic_arm_pointer_seed():
    """`ldr r3,[pc,#8]; add r3,pc,r3` builds the address of an ARM function that
    is only stored as a callback: seeded with seed_relative, not without."""
    from recomp import isa, scan
    B = isa.ARM_BASE
    code = bytearray(0x30)
    code[0x00:0x04] = bytes.fromhex("0830 9fe5".replace(" ", ""))   # ldr r3, [pc, #8]
    code[0x04:0x08] = bytes.fromhex("03308fe0")                    # add r3, pc, r3
    code[0x08:0x0C] = bytes.fromhex("1eff2fe1")                    # bx lr
    code[0x10:0x14] = (0x20 - 0x0C).to_bytes(4, "little")          # literal: target - pc
    code[0x20:0x24] = bytes.fromhex("0100a0e3")                    # callback: mov r0, #1
    code[0x24:0x28] = bytes.fromhex("1eff2fe1")                    # bx lr
    res = scan.scan(bytes(code), [(B, "entry", False)])
    need(B + 0x20 not in res.functions, "callback found without seed_relative")
    res = scan.scan(bytes(code), [(B, "entry", False)], seed_relative=True)
    need(B + 0x20 in res.functions, "PIC callback not seeded: %s"
         % sorted(hex(a) for a in res.functions))


TESTS = [
    ("mov lr,pc = call continuation", test_mov_lr_pc_continuation),
    ("pointer seed at jump target", test_pointer_seed_at_jump_target),
    ("far jump-table cases", test_far_jump_table_cases),
    ("bne;beq + literal pointer seeds", test_branch_pair_and_pointer_seeds),
    ("PICA register map", test_pica_regs),
    ("modkit Level-5/RomFS/ARC0/XSCR", test_modkit),
    ("BLX target mode in the scan", test_call_mode),
    ("ldr-pc veneer target in the scan", test_ldrpc_veneer),
    ("Veneer-Seed Thumb", test_veneer_thumb_seed),
    ("PIC-Callback-Seed Thumb", test_pic_thumb_callback_seed),
    ("Offset table seed", test_offset_table_seed),
    ("Two-step PC address", test_chained_pc_add_seed),
    ("Return into the middle of a function", test_dynamic_pc_resume),
    ("ldr pc from SP = return", test_ldr_pc_stack_return),
    ("pc-relative LR = continuation", test_pc_relative_lr_continuation),
    ("Relative-offset initializer table seeds", test_relative_table_seeds),
    ("PIC ARM callback pointer seed", test_pic_arm_pointer_seed),
    ("Builder dump check (synthetic)", test_builder_dumpcheck),
    ("Builder rebuild/stamp (update path)", test_builder_rebuild_stamp),
    ("Release payload (LZMS, format)", test_package_payload),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    t0 = time.time()
    for name, fn in TESTS:
        start = time.time()
        try:
            fn()
            print("[OK]   %-40s %5.1fs" % (name, time.time() - start))
        except Exception as exc:
            failed += 1
            print("[FAIL] %-40s %5.1fs  %s"
                  % (name, time.time() - start, exc))
    total = len(TESTS)
    print("\n%d/%d tests passed (%.1fs)"
          % (total - failed, total, time.time() - t0))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
