"""Command-line interface of the recompiler MVP.

  python -m recomp.cli scan --in out/exefs/code_decomp.bin
  python -m recomp.cli gen  --in out/exefs/code_decomp.bin --out build   (gen_common.h, gen_tables.c, gen_partNN.c)
"""
import argparse
import json
import os
import re
import sys

import capstone
import capstone.arm as A
from . import isa, emit
from . import scan as scanmod


# Game-specific block hooks (technical debt).
# The recompiler itself stays game-independent; hooks come only from this file.
def _load_block_hooks():
    import json as _json, os as _os2
    path = _os2.path.join(_os2.path.dirname(_os2.path.dirname(_os2.path.abspath(__file__))),
                          "workarounds", "block_hooks.json")
    if not _os2.path.exists(path):
        return {}
    data = _json.load(open(path, encoding="utf-8"))
    return {int(h["addr"], 16): list(h["c"]) for h in data.get("hooks", [])}


BLOCK_HOOKS = _load_block_hooks()


def load(path):
    with open(path, "rb") as f:
        return f.read()


def instruction_lines(em, ins):
    try:
        return em.emit(ins), True
    except emit.Unsupported:
        return emit.fallback(ins), False
    except Exception:
        return emit.fallback(ins), False


def collect_stats(res, data):
    arm_funcs = 0
    thumb_funcs = 0
    blocks = 0
    arm_ins = 0
    thumb_ins = 0
    unsupported = {}
    per_func = []

    for addr in sorted(res.functions):
        fn = res.functions[addr]
        if not fn.blocks:
            continue
        if fn.thumb:
            thumb_funcs += 1
            em = emit.Emitter(addr, True)
            for blk in fn.blocks:
                for ins in blk.insns:
                    thumb_ins += 1
                    _, ok = instruction_lines(em, ins)
                    if not ok:
                        key = ins.mnemonic.split(".")[0]
                        unsupported[key] = unsupported.get(key, 0) + 1
            continue
        arm_funcs += 1
        blocks += len(fn.blocks)
        em = emit.Emitter(addr)
        f_ins = 0
        f_bad = 0
        for blk in fn.blocks:
            for ins in blk.insns:
                arm_ins += 1
                f_ins += 1
                _, ok = instruction_lines(em, ins)
                if not ok:
                    f_bad += 1
                    key = ins.mnemonic.split(".")[0]
                    unsupported[key] = unsupported.get(key, 0) + 1
        per_func.append({"addr": addr, "insns": f_ins, "unsupported": f_bad})

    total_ins = arm_ins + thumb_ins
    return {
        "arm_functions": arm_funcs,
        "thumb_functions": thumb_funcs,
        "blocks": blocks,
        "arm_instructions": arm_ins,
        "thumb_instructions": thumb_ins,
        "instructions": total_ins,
        "unsupported_total": sum(unsupported.values()),
        "unsupported_pct": round(100.0 * sum(unsupported.values()) / max(1, arm_ins + thumb_ins),  2),
        "unsupported_by_mnemonic": dict(sorted(unsupported.items(), key=lambda kv: -kv[1])),
        "visited_bytes": sum(res.visited.values()),
        "text_bytes": len(data),
        "coverage_pct": round(100.0 * sum(res.visited.values()) / len(data), 2),
        "largest_functions": sorted(per_func, key=lambda d: -d["insns"])[:15],
    }


def return_bx_in_block(blk):
    """BX register loaded from the stack (return idiom).

    ARM/Thumb epilogues often load the return target into rN
    (`pop {rN}; ... bx rN`, `ldm sp!, {...}; bx rN`). This is a return into
    the calling C function, not an indirect call: `arm_call_guest` would start
    a guest function at the return target (possibly seeded incorrectly) and
    skip its prologue. Return instructions are therefore translated as
    `return`.
    """
    import capstone.arm as A
    out = set()
    last = {}

    def regno(r):
        if A.ARM_REG_R0 <= r <= A.ARM_REG_R12:
            return r - A.ARM_REG_R0
        if r == A.ARM_REG_SP:
            return 13
        if r == A.ARM_REG_LR:
            return 14
        if r == A.ARM_REG_PC:
            return 15
        return None

    stack_load_ids = (A.ARM_INS_POP, A.ARM_INS_LDM, A.ARM_INS_LDMIB,
                      A.ARM_INS_LDMDA, A.ARM_INS_LDMDB)
    for ins in blk.insns:
        if ins.id == A.ARM_INS_BX:
            ops = isa.split_operands(ins.op_str)
            reg = isa.reg_num(ops[0]) if ops else None
            if reg is not None and reg not in (14, 15) and last.get(reg) in ("sp", "lr"):
                out.add(ins.address)
            continue
        try:
            _, written = ins.regs_access()
        except Exception:
            written = ()
        src_lr = False
        if ins.id == A.ARM_INS_MOV:
            ops = isa.split_operands(ins.op_str)
            if len(ops) >= 2:
                src = isa.reg_num(ops[1])
                dst = isa.reg_num(ops[0])
                if src == 14:
                    src_lr = True
                if (dst == 15 and src is not None and src != 15
                        and last.get(src) == "lr"):
                    # `mov rN, lr` ... `mov pc, rN` is a return to the C caller
                    # (PIC epilogue), not an indirect guest call.
                    out.add(ins.address)
        is_stack_load = ins.id in stack_load_ids
        if is_stack_load:
            if ins.id == A.ARM_INS_POP:
                is_stack_load = True
            else:
                base = isa.split_operands(ins.op_str)[0].rstrip("!") if ins.op_str else ""
                is_stack_load = isa.reg_num(base) == 13
        for r in written:
            rr = regno(r)
            if rr is None or rr in (13, 15):
                continue
            last[rr] = "lr" if src_lr else ("sp" if is_stack_load else "other")
    return out


def lr_copy_returns(fn):
    """`mov pc, rN` / `bx rN` where rN is an unchanged copy of lr.

    Hand-written code often saves the return target in a register
    (`mov r6, lr; bl helper; ...; mov pc, r6`). This is a return to the
    caller. Translated as a dynamic jump, arm_call_guest started a
    nonexistent function at the return target (in the middle of the caller)
    -> no-op (Mobiclip decoder 0x16C1DC: `mov r6, lr` ... `mov pc, r6`).
    The search runs linearly backwards in address order within the function
    up to the last writer of rN.
    """
    import capstone.arm as A
    insns = sorted({i.address: i for b in fn.blocks for i in b.insns}.values(),
                   key=lambda i: i.address)
    out = set()

    def writes(ins):
        try:
            return {isa.reg_num(ins.reg_name(r)) for r in ins.regs_access()[1]}
        except Exception:
            return set()

    for k, ins in enumerate(insns):
        ops = isa.split_operands(ins.op_str) if ins.op_str else []
        src = None
        if ins.id == A.ARM_INS_MOV and len(ops) == 2 and isa.is_pc(ops[0]):
            src = isa.reg_num(ops[1])
        elif ins.id == A.ARM_INS_BX and ops:
            src = isa.reg_num(ops[0])
        if src is None or src in (13, 14, 15):
            continue
        for j in range(k - 1, -1, -1):
            prev = insns[j]
            if src not in writes(prev):
                continue
            pops = isa.split_operands(prev.op_str) if prev.op_str else []
            if (prev.id == A.ARM_INS_MOV and len(pops) == 2
                    and isa.reg_num(pops[0]) == src and isa.reg_num(pops[1]) == 14
                    and prev.cc in (A.ARM_CC_AL, A.ARM_CC_INVALID)):
                out.add(ins.address)
            break
    return out


def needs_fallthrough(ins, in_it=False):
    """True if the next block follows this instruction."""
    import capstone
    import capstone.arm as A
    # A terminator in a Thumb-2 IT block is conditionally executed, even if
    # its encoding carries no condition field.
    if in_it:
        return True
    # Conditionally executed terminators always have a fall-through
    if ins.cc != A.ARM_CC_AL:
        return True
    if ins.id == A.ARM_INS_B:
        return False
    if ins.id == A.ARM_INS_BX:
        return False
    if ins.id == A.ARM_INS_BLX:
        for op in ins.operands:
            if op.type == A.ARM_OP_REG:
                return False
        return True
    if ins.id == A.ARM_INS_POP:
        return "pc" not in ins.op_str
    if ins.id == A.ARM_INS_LDM:
        return "pc" not in ins.op_str
    if ins.id in (A.ARM_INS_LDR, A.ARM_INS_MOV) and ins.op_str.startswith("pc"):
        return False
    if ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and ins.op_str.startswith("pc"):
        return False
    return True



def _split_ldrpc_blocks(fn, data):
    """Create the `ldr pc,[pc,rN,lsl#2]` table targets as separate blocks."""
    if fn.thumb :
        return
    off0 = 0x100000

    def rd(a):
        o = a - off0
        if o < 0 or o + 4 > len(data):
            return None
        return int.from_bytes(data[o:o + 4], 'little')

    targets = set()
    for blk in list(fn.blocks):
        for ins in blk.insns:
            if ins.id != A.ARM_INS_LDR :
                continue
            op = ins.op_str.replace(' ', '')
            if 'pc' not in op or 'lsl#2' not in op:
                continue
            tbl = ins.address + 8
            for i in range(64):
                v = rd(tbl + i * 4)
                if v is None:
                    break
                if fn.addr <= v < fn.addr + 0x10000:
                    targets.add(v)
    for t in sorted(targets):
        if any(b.addr == t for b in fn.blocks):
            continue
        for i, b in enumerate(fn.blocks):
            if b.addr >= t:
                continue
            idx = None
            for j, x in enumerate(b.insns):
                if x.address == t:
                    idx = j
                    break
            if idx is None or idx == 0:
                continue
            nb = scanmod.Block(t, b.insns[idx:])
            b.insns = b.insns[:idx]
            fn.blocks.insert(i + 1, nb)
            break


def _ldrpc_targets(fn, data):
    if fn.thumb:
        return set()
    off0 = 0x100000

    def rd(a):
        o = a - off0
        if o < 0 or o + 4 > len(data):
            return None
        return int.from_bytes(data[o:o + 4], 'little')

    out = set()
    for blk in list(fn.blocks):
        for ins in blk.insns:
            if ins.id != A.ARM_INS_LDR:
                continue
            op = ins.op_str.replace(' ', '')
            if 'pc' not in op or 'lsl#2' not in op:
                continue
            for i in range(64):
                v = rd(ins.address + 8 + i * 4)
                if v is None:
                    break
                if fn.addr <= v < fn.addr + 0x10000:
                    out.add(v)
    return out



def _fill_empty_fns(res, data):
    """Fill empty functions with a linear block (up to a terminator)."""
    if data is None:
        return
    md = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_ARM)
    md.detail = True
    n = 0
    for fn in res.functions.values():
        if fn.thumb or fn.blocks:
            continue
        o = fn.addr - 0x100000
        if o < 0 or o >= len(data):
            continue
        insns = []
        for ins in md.disasm(data[o:o + 0x100], fn.addr):
            insns.append(ins)
            if ins.mnemonic in ('bx', 'pop') and 'pc' in ins.op_str:
                break
            if len(insns) >= 64:
                break
        if insns:
            fn.blocks = [scanmod.Block(fn.addr, insns)]
            n += 1
    if n:
        print("Empty functions filled: %d" % n)

def _all_split_ldrpc(res, data):
    """Global pre-pass: split the parent function at ldr-pc targets and
    remove empty duplicate functions at those targets."""
    for f in list(res.functions.values()):
        if f.thumb:
            continue
        for t in sorted(_ldrpc_targets(f, data)):
            idx = None
            bi = None
            for i, b in enumerate(f.blocks):
                for j, x in enumerate(b.insns):
                    if x.address == t:
                        idx, bi = j, i
                        break
                if idx is not None:
                    break
            if idx is not None and idx > 0:
                b = f.blocks[bi]
                nb = scanmod.Block(t, b.insns[idx:])
                b.insns = b.insns[:idx]
                f.blocks.insert(bi + 1, nb)
            g = res.functions.get(t)
            if g is not None and g is not f and not g.blocks and idx is not None:
                del res.functions[t]


def _merge_ldrpc_fragments(funcs, res, data):
    """Merge fn_ fragments (ldr-pc targets without a prologue) into the parent function."""
    if data is None:
        return funcs
    call_targets = set()
    for f in funcs:
        for c, _ in f.calls:
            call_targets.add(c)
    by_addr = {f.addr: f for f in funcs}
    owners = {}
    for f in funcs:
        for t in _ldrpc_targets(f, data):
            owners.setdefault(t, set()).add(f.addr)
    drop = set()
    changed = True
    while changed:
        changed = False
        for f in list(funcs):
            if f.thumb or not f.blocks:
                continue
            end = max(b.addr + 4 * len(b.insns) for b in f.blocks)
            g = by_addr.get(end)
            if g is None or g is f or g.thumb or end in call_targets:
                continue
            if not owners.get(end, set()) <= {f.addr}:
                continue
            if g.blocks and g.blocks[0].insns:
                first = g.blocks[0].insns[0]
                if first.id in (A.ARM_INS_PUSH, A.ARM_INS_STMDB):
                    continue
            f.blocks.extend(g.blocks)
            f.blocks.sort(key=lambda b: b.addr)
            seen = set()
            uniq = []
            for b in f.blocks:
                if b.addr in seen:
                    continue
                seen.add(b.addr)
                uniq.append(b)
            f.blocks = uniq
            try:
                f.calls |= g.calls
            except TypeError:
                f.calls = set(f.calls) | set(g.calls)
            drop.add(end)
            changed = True
    if drop:
        funcs = [f for f in funcs if f.addr not in drop]
        print("ldr-pc fragments merged: %d" % len(drop))
    return funcs

def has_pc_relative_lr(fn):
    """True if the function computes LR from PC (`add lr, pc, #imm`).

    This way the code calls table handlers like subroutines; their
    `mov pc, lr` returns into the middle of this function. The emitter must
    continue this return target as a local block after `arm_call_guest`,
    otherwise the guest path aborts (SP drift, corrected by arm_restore_sp).
    Emit.dynamic_pc always continues at a local block after every dynamic call
    (a superset); this detection remains as an analysis aid.
    """
    for blk in fn.blocks:
        for ins in blk.insns:
            v = scanmod.pc_relative_const(ins, ins.address, fn.thumb)
            if v is None:
                continue
            ops = isa.split_operands(ins.op_str)
            if ops and isa.reg_num(ops[0]) == 14:
                return True
    return False


def has_indirect_pc(fn):
    """True if the function sets PC from a register or memory.

    `mov pc, lr` is a return and needs no dynamic table; all other PC writes
    (ldr pc, add pc, mov pc, rN) can point to any instruction of the function.
    """
    import capstone.arm as A
    for blk in fn.blocks:
        for ins in blk.insns:
            if ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB,
                          A.ARM_INS_LDR, A.ARM_INS_MOV,
                          A.ARM_INS_TBB, A.ARM_INS_TBH):
                ops = isa.split_operands(ins.op_str)
                if not ops or not isa.is_pc(ops[0]):
                    continue
                if ins.id == A.ARM_INS_MOV and len(ops) > 1 and \
                        isa.reg_num(ops[1]) == 14:
                    continue
                return True
    return False


GEN_PARTS = 16          # default number of function-body translation units
GEN_HEADER = "gen_common.h"
GEN_TABLES = "gen_tables.c"


def gen_part_name(k):
    return "gen_part%02d.c" % k


def write_gen_files(out_dir, files, prune=True):
    """Writes the generated files into out_dir; unchanged files keep their
    mtime, stale parts of an earlier run with a different part count are
    removed."""
    os.makedirs(out_dir, exist_ok=True)
    for name, text in files.items():
        path = os.path.join(out_dir, name)
        data = text.encode("utf-8")
        if os.path.exists(path):
            with open(path, "rb") as f:
                if f.read() == data:
                    continue
        with open(path, "wb") as f:
            f.write(data)
    for name in os.listdir(out_dir) if prune else ():
        if re.fullmatch(r"gen_part\d+\.c", name) and name not in files:
            os.remove(os.path.join(out_dir, name))


def generate(res, out_dir, max_funcs=None, trace=False, data=None, parts=GEN_PARTS):
    """Writes gen_common.h, gen_tables.c and `parts` gen_partNN.c into out_dir.
    If out_dir ends in ".c", everything goes into that single file instead."""
    u32 = lambda v: v & 0xFFFFFFFF
    needed = set()
    for fn in res.functions.values():
        for call, _ in fn.calls:
            needed.add(call)
    if data is not None:
        for _a in needed:
            if _a not in res.functions:
                res.functions[_a] = scanmod.Function(_a)
    all_addrs = sorted(set(res.functions) | needed)
    if data is not None:
        _fill_empty_fns(res, data)
        _all_split_ldrpc(res, data)
        for _f in res.functions.values():
            _seen = set()
            _u = []
            for _b in sorted(_f.blocks, key=lambda b: b.addr):
                if _b.addr in _seen:
                    continue
                _seen.add(_b.addr)
                _u.append(_b)
            _f.blocks = _u
    funcs = [res.functions[a] for a in all_addrs if a in res.functions and res.functions[a].blocks]
    if max_funcs:
        funcs = funcs[:max_funcs]
    generated = set(fn.addr for fn in funcs)

    n_entries = len(all_addrs)
    hook_idx = {a: i for i, a in enumerate(all_addrs)}

    # --- gen_common.h: prototypes + the dispatch hot path ---------------------
    # Included by every part. The lookup tables are extern (defined in
    # gen_tables.c); the small lookup/dispatch helpers are static inline so
    # that the function bodies in all parts keep the same inlined hash probe
    # as before the split (no extra cross-TU call per indirect call/tail call).
    hdr = ["/* generated by the recompiler MVP (shared header of all parts) */",
           "#ifndef GEN_COMMON_H", "#define GEN_COMMON_H",
           '#include "arm_cpu.h"', '#include <stdio.h>', '#include <stdlib.h>',
           '#include "arm_trace.h"', '#include "arm_hooks.h"', ""]
    for a in all_addrs:
        hdr.append("void fn_%08X(ArmCpu *c);" % u32(a))
    hdr.append("")
    hdr.append("typedef struct { uint32_t addr; void (*fn)(ArmCpu *c); } ArmEntry;")
    # Hash table for arm_call_guest: open addressing (linear probing)
    # over the entry indices. The dispatcher runs on the hot path (every
    # indirect call/tail call); two binary searches over 13k entries cost
    # ~14 scattered memory accesses there, now 1-2.
    nb = 1
    while nb < n_entries * 4 and nb < (1 << 16):
        nb <<= 1
    nbits = nb.bit_length() - 1
    bucket = [0] * nb
    for idx, a in enumerate(all_addrs):
        fn = res.functions.get(a)
        key = u32(a) | (1 if (fn is not None and fn.thumb) else 0)
        h = ((key * 2654435761) & 0xFFFFFFFF) >> (32 - nbits)
        for probe in range(nb):
            slot = (h + probe) & (nb - 1)
            if bucket[slot] == 0:
                bucket[slot] = idx + 1
                break
    hdr += [
        "#define ARM_ENTRY_COUNT %du" % max(1, n_entries),
        "#define ARM_CALL_BUCKETS %du" % nb,
        "#define ARM_CALL_SHIFT %du" % (32 - nbits),
        "#define ARM_CALL_MASK %du" % (nb - 1),
        "extern const ArmEntry g_entries[ARM_ENTRY_COUNT];",
        "extern const uint16_t g_call_bucket[ARM_CALL_BUCKETS];",
        "extern int g_callcheck;",
        "/* Slow paths (gen_tables.c). */",
        "const ArmEntry *arm_call_find_slow(uint32_t addr);",
        "void arm_call_checked_slow(ArmCpu *c, const ArmEntry *e);",
        "static inline const ArmEntry *arm_call_lookup(uint32_t addr) {",
        "    uint32_t h = (addr * 2654435761u) >> ARM_CALL_SHIFT;",
        "    for (uint32_t i = 0; i < 24u; i++) {",
        "        uint32_t k = g_call_bucket[(h + i) & ARM_CALL_MASK];",
        "        if (k == 0) return 0;",
        "        if (g_entries[k - 1].addr == addr) return &g_entries[k - 1];",
        "    }",
        "    return 0;",
        "}",
        # Dispatch for jumps and tail calls: no register check, because the
        # target returns to *our* caller (sp/r4-r11 legitimately differ here).
        "static inline void arm_call_guest(ArmCpu *c, uint32_t addr) {",
        "    const ArmEntry *e = arm_call_lookup(addr);",
        "    if (e == 0) e = arm_call_find_slow(addr);",
        "    if (e != 0) e->fn(c);",
        "}",
        # Dispatch for real calls (LR set to a continuation in this function).
        # Diagnostic only (HLE_CALLCHECK=1, handled out of line): g_callcheck
        # is -1 until first use, 0 = off.
        "static inline void arm_call_checked(ArmCpu *c, uint32_t addr) {",
        "    const ArmEntry *e = arm_call_lookup(addr);",
        "    if (e == 0) e = arm_call_find_slow(addr);",
        "    if (e == 0) return;",
        "    if (g_callcheck == 0) { e->fn(c); return; }",
        "    arm_call_checked_slow(c, e);",
        "}",
        "#endif", ""]

    # --- gen_tables.c: entry table, buckets, slow paths, hook table, stubs -----
    tab = ["/* generated by the recompiler MVP (tables and slow paths) */",
           '#include "gen_common.h"', ""]
    tab.append("const ArmEntry g_entries[ARM_ENTRY_COUNT] = {")
    for a in all_addrs:
        fn = res.functions.get(a)
        key = u32(a) | (1 if (fn is not None and fn.thumb) else 0)
        tab.append("    { 0x%08Xu, fn_%08X }," % (key, u32(a)))
    tab.append("};")
    tab.append("static int g_miss_printed = 0, g_miss_logged = 0;")
    tab.append("const uint16_t g_call_bucket[ARM_CALL_BUCKETS] = {")
    for i in range(0, nb, 16):
        tab.append("    " + " ".join("%uu," % v for v in bucket[i:i + 16]))
    tab.append("};")
    # Target lookup after the inline fast path missed; logs unknown targets.
    tab += [
        "const ArmEntry *arm_call_find_slow(uint32_t addr) {",
        "    const ArmEntry *e = arm_call_lookup(addr ^ 1u);   /* Thumb-Bit */",
        "    if (e != 0) return e;",
        "    { unsigned i; for (i = 0; i < sizeof(g_entries)/sizeof(g_entries[0]); i++) {",
        "        if (g_entries[i].addr == addr) return &g_entries[i]; } }",
        "    if (g_miss_printed < 200) { g_miss_printed++;",
        '      fprintf(stderr, "arm: unknown call target 0x%08X (from block 0x%08X)\\n",',
        "              addr, arm_last_block); }",
        "    if (g_miss_logged < 8000) { g_miss_logged++;",
        '      FILE *mf = fopen("out/missing_calls.txt", "a");',
        '      if (mf) { fprintf(mf, "%08X\\n", addr); fclose(mf); } }',
        "    /* unknown target: treated as a no-op (best-effort mode) */",
        "    return 0;",
        "}",
        # Diagnostic only (HLE_CALLCHECK=1): report callees that did not
        # preserve the AAPCS callee-saved registers r4-r11 and sp. Reads
        # guest state, never changes it.
        "int g_callcheck = -1;",
        "static int g_callcheck_n = 0;",
        "void arm_call_checked_slow(ArmCpu *c, const ArmEntry *e) {",
        "    uint32_t saved[9], from;",
        "    int i;",
        "    if (g_callcheck < 0) {",
        '        const char *v = getenv("HLE_CALLCHECK");',
        "        g_callcheck = (v != 0 && *v && v[0] != '0');",
        "    }",
        "    if (!g_callcheck) { e->fn(c); return; }",
        "    from = arm_last_block;",
        "    for (i = 0; i < 8; i++) saved[i] = c->r[4 + i];",
        "    saved[8] = c->r[13];",
        "    e->fn(c);",
        "    for (i = 0; i < 9; i++) {",
        "        uint32_t now = i < 8 ? c->r[4 + i] : c->r[13];",
        "        if (now != saved[i] && g_callcheck_n < 200) {",
        "            g_callcheck_n++;",
        '            fprintf(stderr, "callcheck: fn 0x%08X (from block 0x%08X) changed %s%d %08X -> %08X\\n",',
        '                    e->addr, from, i < 8 ? "r" : "sp", i < 8 ? 4 + i : 13, saved[i], now);',
        "        }",
        "    }",
        "}",
        "void arm_call_guest_pub(ArmCpu *c, uint32_t addr) { arm_call_guest(c, addr); }",
        ""]
    # Function hooks (modding level C, runtime/cpu/arm_hooks.h): one flag byte
    # per entry, index = position in g_entries. Each translated function
    # checks its flag at the start; it is set only by the runtime (mods).
    # Generic: no address is preferred here.
    tab.append("uint8_t arm_hook_flags[%d];" % max(1, n_entries))
    tab.append("const uint32_t arm_hook_count = %du;" % n_entries)
    tab.append("static const uint8_t g_hookable[%d] = {" % max(1, n_entries))
    hookable = [1 if a in generated else 0 for a in all_addrs] or [0]
    for i in range(0, len(hookable), 32):
        tab.append("    " + ",".join(str(v) for v in hookable[i:i + 32]) + ",")
    tab.append("};")
    tab += ["int arm_hook_info(uint32_t idx, uint32_t *addr) {",
            "    if (idx >= arm_hook_count) return 0;",
            "    *addr = g_entries[idx].addr;",
            "    return g_hookable[idx];",
            "}",
            "void arm_hook_call(ArmCpu *c, uint32_t idx) { g_entries[idx].fn(c); }",
            ""]
    # Function bodies: one chunk of lines per function; distributed over the
    # `parts` translation units after the loop.
    chunks = []

    n_arm = 0
    n_thumb = 0
    for fn in funcs:
        if fn.thumb:
            n_thumb += 1
        else:
            n_arm += 1
        if data is not None:
            _split_ldrpc_blocks(fn, data)
        # Merge duplicate block addresses (from table splits); two labels at
        # the same address would otherwise be a C error.
        uniq = {}
        for b in fn.blocks:
            if b.addr not in uniq or len(b.insns) > len(uniq[b.addr].insns):
                uniq[b.addr] = b
        fn.blocks = [uniq[a] for a in sorted(uniq)]
        out = []
        em = emit.Emitter(fn.addr, fn.thumb)
        em.block_labels = set(b.addr for b in fn.blocks)
        if has_indirect_pc(fn):
            em.pc_targets = set(i.address for b in fn.blocks for i in b.insns)
        out.append("void fn_%08X(ArmCpu *c) {" % u32(fn.addr))
        # Hook check before the first block: does not count as a guest block
        # (arm_trace_block); without a hook it costs one byte load and one jump.
        out.append("  if (arm_hook_flags[%du] && arm_hook_enter(c, %du)) return;"
                   % (hook_idx[fn.addr], hook_idx[fn.addr]))
        _entry = fn.addr if any(b.addr == fn.addr for b in fn.blocks) else fn.blocks[0].addr
        out.append("  goto %s;" % em.label(_entry))
        labeled = set()
        lr_ret = lr_copy_returns(fn)
        for blk in fn.blocks:
            if blk.addr in labeled:
                continue
            out.append("%s:" % em.label(blk.addr))
            labeled.add(blk.addr)
            em.ret_bx = return_bx_in_block(blk) | lr_ret
            em.pseudo_calls = scanmod.pseudo_call_info(blk, fn.thumb)
            em.ret_mov = lr_ret
            em.it_cond = emit.it_conditions(blk.insns) if fn.thumb else {}
            for ln in BLOCK_HOOKS.get(u32(blk.addr), ()):
                out.append("  " + ln)
            if trace:
                out.append("  arm_trace_block(c, 0x%08Xu, %du);" % (u32(blk.addr), 1 if fn.thumb else 0))
            for ins in blk.insns:
                if (em.pc_targets is not None
                        and ins.address not in labeled):
                    out.append("%s:" % em.label(ins.address))
                    labeled.add(ins.address)
                lines, _ = instruction_lines(em, ins)
                for ln in lines:
                    out.append("  " + ln)
            if blk.insns and needs_fallthrough(
                    blk.insns[-1], fn.thumb and id(blk.insns[-1]) in em.it_cond):
                nxt = blk.insns[-1].address + blk.insns[-1].size
                known = set(b.addr for b in fn.blocks)
                if nxt in known:
                    out.append("  goto %s;" % em.label(nxt))
                else:
                    out.append("  return;")
        out.append("  return;")
        out.append("}")
        out.append("")
        chunks.append(out)

    # Stubs for everything that is called but was not generated (small: kept in
    # the tables file, not in a part).
    for a in all_addrs:
        if a in generated:
            continue
        fn = res.functions.get(a)
        reason = "thumb" if (fn is not None and fn.thumb) else ("empty" if fn else "missing")
        tab.append("void fn_%08X(ArmCpu *c) {" % u32(a))
        tab.append('  arm_unimplemented(c, 0x%08Xu, 0, "%s");' % (u32(a), reason))
        tab.append("}")
    tab.append("")

    # Distribute the function bodies over `parts` translation units: contiguous
    # runs of functions (ascending address), balanced by an estimated compile
    # cost via the midpoint of each function in the cumulative cost. Compile
    # time is not linear in the line count: the compiler needs far more time
    # per line for a function of tens of thousands of lines, and one function
    # cannot be split across files, so the estimate (lines + lines^3 / 4e8,
    # integer arithmetic) makes such a function fill a part on its own.
    # Purely a function of the generated text: identical on every machine, and
    # a local change only touches the part(s) near it.
    def cost(c):
        return len(c) + len(c) ** 3 // 400000000
    total = sum(cost(c) for c in chunks) or 1
    bodies = [[] for _ in range(parts)]
    part_cost = [0] * parts
    cum = 0
    for c in chunks:
        k = min(parts - 1, ((2 * cum + cost(c)) * parts) // (2 * total))
        bodies[k].append("\n".join(c))
        part_cost[k] += cost(c)
        cum += cost(c)
    if out_dir.endswith(".c"):
        # Single-file output (self-tests, small snippets): header, tables and
        # all bodies in one translation unit.
        write_gen_files(os.path.dirname(out_dir) or ".", {os.path.basename(out_dir): "\n".join(
            hdr + tab[2:] + [b for body in bodies for b in body]) + "\n"}, prune=False)
        return n_arm, n_thumb
    files = {GEN_HEADER: "\n".join(hdr), GEN_TABLES: "\n".join(tab)}
    for k in range(parts):
        # The cost estimate in the first line lets tools/build.py start the
        # most expensive parts first ("cost N").
        head = ["/* generated by the recompiler MVP (part %d/%d, cost %d) */"
                % (k + 1, parts, part_cost[k]),
                '#include "gen_common.h"', ""]
        files[gen_part_name(k)] = "\n".join(head) + "\n" + "\n".join(bodies[k]) + "\n"
    write_gen_files(out_dir, files)
    return n_arm, n_thumb


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--in", dest="inp", required=True)
    p_scan.add_argument("--json")
    p_scan.add_argument("--prologues", action="store_true")
    p_scan.add_argument("--trace", dest="trace_path")
    p_scan.add_argument("--seed-pointers", action="store_true")
    p_scan.add_argument("--seed-relative", action="store_true",
                        help="also seed self-relative addresses (initializer tables, PIC pointers)")
    p_scan.add_argument("--seed-file")

    p_gen = sub.add_parser("gen")
    p_gen.add_argument("--in", dest="inp", required=True)
    p_gen.add_argument("--out", required=True,
                       help="output folder (gen_common.h, gen_tables.c, gen_partNN.c)")
    p_gen.add_argument("--parts", type=int, default=GEN_PARTS)
    p_gen.add_argument("--prologues", action="store_true")
    p_gen.add_argument("--max-funcs", type=int)
    p_gen.add_argument("--trace", dest="trace_flag", action="store_true")
    p_gen.add_argument("--seed-pointers", action="store_true")
    p_gen.add_argument("--seed-relative", action="store_true",
                       help="also seed self-relative addresses (initializer tables, PIC pointers)")
    p_gen.add_argument("--seed-file")

    args = ap.parse_args(argv)
    data = load(args.inp)
    entries = [(isa.ARM_BASE, "entry", False)]
    seed_file = getattr(args, "seed_file", None)
    if seed_file:
        import os as _os
        if _os.path.exists(seed_file):
            seen = set()
            with open(seed_file, encoding="utf-8") as sf:
                for line in sf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        addr = int(line, 16)
                    except ValueError:
                        continue
                    if addr in seen:
                        continue
                    seen.add(addr)
                    entries.append((addr & ~1, "seedfile", bool(addr & 1)))
            # Sort Thumb seeds before ARM seeds of the same address
            head = entries[:1]
            tail = sorted(entries[1:], key=lambda e: (e[0], 0 if e[2] else 1))
            entries = head + tail
    if getattr(args, "trace_path", None):
        from . import trace as tracemod
        entries += tracemod.entry_points(args.trace_path)
    resimo = scanmod.scan(data, entries, follow_prologues=args.prologues,
                          seed_pointers=args.seed_pointers,
                          seed_relative=args.seed_relative)

    if args.cmd == "scan":
        stats = collect_stats(resimo, data)
        print(json.dumps({k: v for k, v in stats.items() if k != "largest_functions"
                          and k != "unsupported_by_mnemonic"}, indent=2))
        print("\nNot supported (top 20):")
        for k, v in list(stats["unsupported_by_mnemonic"].items())[:20]:
            print("  %-12s %6d" % (k, v))
        print("\nLargest ARM functions:")
        for d in stats["largest_functions"]:
            print("  0x%08X: %5d instructions (%d not supported)"
                  % (d["addr"], d["insns"], d["unsupported"]))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
    else:
        n, nt = generate(resimo, args.out, args.max_funcs,
                         trace=args.trace_flag, data=data, parts=args.parts)
        print("written: %s (%d parts, %d ARM functions, %d Thumb stubs)"
              % (args.out, args.parts, n, nt))


if __name__ == "__main__":
    main()
