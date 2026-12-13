"""Function and block discovery for ARM11 code (ARM + Thumb)."""
from dataclasses import dataclass, field
import capstone.arm as A

from . import isa


@dataclass
class Block:
    addr: int
    insns: list = field(default_factory=list)


@dataclass
class Function:
    addr: int
    thumb: bool = False
    source: str = ""
    blocks: list = field(default_factory=list)
    calls: set = field(default_factory=set)      # (addr, thumb)
    # ARM-mode position-independent addresses (`ldr rX,[pc]; add rX,pc,rX`) that
    # decode as code: weak function candidates, used only with seed_relative.
    pic_arm: set = field(default_factory=set)


@dataclass
class ScanResult:
    functions: dict
    visited: set


LDM_IDS = (A.ARM_INS_LDM, A.ARM_INS_LDMDA, A.ARM_INS_LDMDB, A.ARM_INS_LDMIB)
STUB_IDS = (A.ARM_INS_B, A.ARM_INS_BX, A.ARM_INS_BLX, A.ARM_INS_CBZ, A.ARM_INS_CBNZ)
TBB_IDS = tuple(getattr(A, n) for n in ("ARM_INS_TBB", "ARM_INS_TBH")
                if getattr(A, n, None) is not None)


def _rd32(data, addr):
    off = addr - isa.ARM_BASE
    if off < 0 or off + 4 > len(data):
        return None
    return int.from_bytes(data[off:off + 4], "little")


def _code_ok(data, addr, thumb=False):
    addr &= ~1
    if addr < isa.ARM_BASE or addr >= isa.ARM_BASE + len(data):
        return False
    return isa.decode(data, addr, thumb=thumb) is not None


def ldr_pc_table(data, ins, thumb):
    """Targets and table end for `ldr pc, [pc, rN, lsl #2]`.

    The table sits directly after the instruction (ARM: pc+8,
    Thumb: Align(pc+4,4)). Entries are absolute code pointers; the table
    ends at the first word that does not point to decodable code.
    """
    op = ins.op_str.replace(" ", "").lower()
    if "pc" not in op or "lsl#2" not in op:
        return [], None
    base = (ins.address + 8) if not thumb else ((ins.address + 4) & ~3)
    targets = []
    end = base
    for i in range(256):
        v = _rd32(data, base + 4 * i)
        if v is None or not _code_ok(data, v):
            break
        targets.append((v & ~1, bool(v & 1) if thumb else thumb))
        end = base + 4 * (i + 1)
    return (targets, end) if targets else ([], None)


def offset_table_targets(data, base, thumb):
    """Targets of a table built from relative offsets: `ldr rX,[rB,rI,lsl #2]`
    with `rB = pc - imm`, directly followed by `add pc, rX, rB`.

    Such tables (e.g. format handlers of an image decoder) are stored in the
    image as 32-bit offsets relative to the table start; the entries are
    often code fragments BEFORE the function start. Without its own function
    seed, the dynamic jump ends in the no-op or in arm_call_guest without a
    target. Reading continues up to the first entry that does not point to
    decodable code.
    """
    out = []
    for i in range(128):
        off = base + 4 * i
        v = _rd32(data, off)
        if v is None:
            break
        tgt = (base + v) & 0xFFFFFFFF
        if tgt < isa.ARM_BASE or not _code_ok(data, tgt, thumb):
            break
        # Entries that point into the table itself are data (e.g. two default
        # slots before the actual handlers). They must not end the search: in
        # the image decoder, the two self-references are followed by the 8-/16-bit
        # handlers 0x16AA08/0x16AA20 and 0x16AF84/0x16AF9C respectively.
        if base <= tgt < base + 4 * i + 4:
            continue
        out.append((tgt & ~1, thumb))
    return out


def tbb_table(data, ins):
    """Targets and table end for Thumb tbb/tbh [pc, rN]."""
    base = (ins.address + 4) & ~3
    half = ins.id == getattr(A, "ARM_INS_TBH", -1)
    unit = 2 if half else 1
    targets = []
    end = base
    for i in range(512):
        off = base + unit * i
        o = off - isa.ARM_BASE
        if o < 0 or o + unit > len(data):
            break
        raw = int.from_bytes(data[o:o + unit], "little")
        tgt = base + 2 * raw
        if not _code_ok(data, tgt, thumb=True):
            break
        targets.append((tgt & ~1, True))
        end = off + unit
    return (targets, end) if targets else ([], None)



def op0_is_pc(ins) -> bool:
    try:
        ops = isa.split_operands(ins.op_str)
        return bool(ops) and isa.is_pc(ops[0])
    except Exception:
        return False


def reg_operand(ins, idx=0) -> bool:
    try:
        return ins.operands[idx].type == A.ARM_OP_REG
    except Exception:
        return False


def pc_relative_const(ins, addr, thumb):
    """(target register, value) for `add/sub rN, pc, #imm` or `adr rN, #imm`.

    ARM uses PC = addr + 8; Thumb Align(addr + 4, 4) (ADR).
    """
    try:
        if ins.id == A.ARM_INS_ADR and len(ins.operands) >= 2:
            d, i = ins.operands[0], ins.operands[1]
            if d.type == A.ARM_OP_REG and i.type == A.ARM_OP_IMM:
                return d.reg, i.imm & 0xFFFFFFFF
        if ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and len(ins.operands) >= 3:
            d, s, i = ins.operands[0], ins.operands[1], ins.operands[2]
            if (d.type == A.ARM_OP_REG and s.type == A.ARM_OP_REG
                    and s.reg == A.ARM_REG_PC and i.type == A.ARM_OP_IMM):
                base = addr + (4 if thumb else 8)
                if thumb:
                    base &= ~3
                if ins.id == A.ARM_INS_SUB:
                    return d.reg, (base - i.imm) & 0xFFFFFFFF
                return d.reg, (base + i.imm) & 0xFFFFFFFF
    except Exception:
        return None
    return None


def pc_literal_target(ins, addr, thumb, data, image_base=0x100000):
    """Value of a static `ldr pc, [pc, #imm]` stub (ARM/Thumb).

    The linker creates such stubs as jump tables (e.g.
    0x24CCEC: `ldr pc,[pc,#-4]`, literal 0x00100373). Only the pure
    PC-base case without an index register; `ldr pc,[pc,rN,lsl#2]` is
    handled by cli.py as a switch table.
    """
    try:
        if ins.id != A.ARM_INS_LDR or len(ins.operands) < 2:
            return None
        d, m = ins.operands[0], ins.operands[1]
        if d.type != A.ARM_OP_REG or d.reg != A.ARM_REG_PC:
            return None
        if m.type != A.ARM_OP_MEM or m.mem.base != A.ARM_REG_PC or m.mem.index != 0:
            return None
        base = addr + (4 if thumb else 8)
        if thumb:
            base &= ~3
        off = base + m.mem.disp - image_base
        if off < 0 or off + 4 > len(data):
            return None
        return int.from_bytes(data[off:off + 4], "little")
    except Exception:
        return None


def is_terminator(ins) -> bool:
    if ins.id == A.ARM_INS_B:
        return True
    if ins.id in (A.ARM_INS_BX, A.ARM_INS_CBZ, A.ARM_INS_CBNZ):
        return True
    # BLX (register and immediate) is always a call (sets LR), not a block end.
    if ins.id == A.ARM_INS_POP:
        return "pc" in ins.op_str
    if ins.id in LDM_IDS:
        return "pc" in ins.op_str
    if ins.id in (A.ARM_INS_LDR, A.ARM_INS_MOV) and op0_is_pc(ins):
        return True
    if ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and op0_is_pc(ins):
        return True
    if ins.id in TBB_IDS:
        return True
    return False


def direct_target(ins):
    if ins.id in (A.ARM_INS_B, A.ARM_INS_BL, A.ARM_INS_BLX, A.ARM_INS_CBZ, A.ARM_INS_CBNZ):
        try:
            # CBZ/CBNZ: operand 0 is the register, operand 1 the target.
            idx = 1 if ins.id in (A.ARM_INS_CBZ, A.ARM_INS_CBNZ) else 0
            if len(ins.operands) > idx and ins.operands[idx].type == A.ARM_OP_IMM:
                return ins.operands[idx].imm
        except Exception:
            return None
    return None


def ldrpc_literal_target(ins, caller_thumb, data):
    """Static target of a `ldr pc, [pc, #imm]` (veneer/tail branch).

    The loaded address is a jump target; bit 0 selects the instruction set,
    as with bx (e.g. ARM veneer 0x24CCEC -> Thumb 0x100373).
    Returns: (target, thumb) or None.
    """
    if ins.id != A.ARM_INS_LDR or not ins.operands:
        return None
    if (ins.operands[0].type != A.ARM_OP_REG
            or ins.operands[0].reg != A.ARM_REG_PC):
        return None
    if len(ins.operands) < 2 or ins.operands[1].type != A.ARM_OP_MEM:
        return None
    mem = ins.operands[1].mem
    if mem.base != A.ARM_REG_PC or mem.index != 0:
        return None
    pc = (ins.address + 4) & ~3 if caller_thumb else ins.address + 8
    off = pc + mem.disp - isa.ARM_BASE
    if off < 0 or off + 4 > len(data):
        return None
    value = int.from_bytes(data[off:off + 4], "little")
    target = value & ~1
    thumb = bool(value & 1)
    if target < isa.ARM_BASE or target - isa.ARM_BASE >= len(data):
        return None
    if isa.decode(data, target, thumb=thumb) is None:
        return None
    return target, thumb


def call_target_thumb(ins, caller_thumb):
    """Mode of the call target: BL keeps the mode, BLX switches it.

    (Thumb BLX jumps into ARM code and vice versa; emit.py sets c->t
    accordingly. Previously every BLX target was seeded as Thumb, which
    caused ARM functions in the 0x29xxxx range to be decoded as Thumb.)
    """
    if ins.id == A.ARM_INS_BLX:
        return not caller_thumb
    return caller_thumb


def lr_const_after(ins, lr_const, thumb):
    """Propagation of a statically known LR value across one instruction.

    `add lr, pc, #imm` / `sub lr, pc, #imm` (also `adr lr`) set LR to a
    constant; any other instruction that writes LR (mov, ldr, pop, bl ...)
    makes the value unknown (None).
    """
    try:
        ops = isa.split_operands(ins.op_str)
    except Exception:
        ops = []
    if (ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and len(ops) >= 3
            and isa.reg_num(ops[0]) == 14 and isa.reg_num(ops[1]) == 15
            and ins.cc == A.ARM_CC_AL):
        imm = isa.imm_value(ops[2])
        if imm is not None:
            base = ((ins.address + 4) & ~3) if thumb else (ins.address + 8)
            return (base + (imm if ins.id == A.ARM_INS_ADD else -imm)) & 0xFFFFFFFF
    if (ins.id == A.ARM_INS_MOV and len(ops) == 2 and isa.reg_num(ops[0]) == 14
            and isa.reg_num(ops[1]) == 15 and ins.cc == A.ARM_CC_AL):
        # `mov lr, pc` (classic pre-BLX call idiom, e.g. `mov lr, pc;
        # mov pc, rN` in compiler-generated array-constructor helpers):
        # LR = PC as read by the instruction (ARM +8, Thumb +4).
        return (ins.address + (4 if thumb else 8)) & 0xFFFFFFFF
    if (lr_const is not None and ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB)
            and len(ops) >= 3 and isa.reg_num(ops[0]) == 14
            and isa.reg_num(ops[1]) == 14 and ins.cc == A.ARM_CC_AL):
        # Two-step address formation: `add lr, pc, #hi; add lr, lr, #lo`.
        imm = isa.imm_value(ops[2])
        if imm is not None:
            return (lr_const + (imm if ins.id == A.ARM_INS_ADD else -imm)) & 0xFFFFFFFF
    try:
        _, written = ins.regs_access()
    except Exception:
        written = ()
    if A.ARM_REG_LR in written or ins.id in (A.ARM_INS_BL, A.ARM_INS_BLX):
        return None
    return lr_const


def is_pseudo_call(ins, lr_const):
    """`add lr, pc, #k ... b<cond> target` with LR = nearby continuation after the `b`.

    Hand-written assembly (e.g. the Mobiclip video decoder) builds calls this
    way: LR is set to a continuation (often with an additional stack frame),
    then `b` (also conditional) jumps to a routine that returns to the
    continuation via `pop {..., pc}` or `bx lr`. Semantically this is a
    (conditional) call; if treated as a jump, the return of the target would
    leave the recompiled C function and skip the continuation. The
    continuation must lie after the `b` (at most 0x100 bytes), otherwise LR
    is only a data register.
    """
    if ins.id != A.ARM_INS_B or lr_const is None:
        return False
    if direct_target(ins) is None:
        return False
    nxt = ins.address + ins.size
    return nxt <= (lr_const & ~1) <= nxt + 0x100


def pseudo_call_info(blk, thumb):
    """{address: continuation} for pseudo calls (`b`) and computed
    jumps (`add/ldr/mov pc, ...`) with a known LR continuation in the block."""
    out = {}
    lr = None
    for ins in blk.insns:
        if is_pseudo_call(ins, lr):
            out[ins.address] = lr & ~1
            if ins.cc == A.ARM_CC_AL:
                lr = None
            continue
        if lr is not None and ins.id == A.ARM_INS_BX:
            # `add lr, pc, #k; bx rN` (Mobiclip 0x16BD84/0x165784/0x15F184):
            # computed call; the target returns via LR to the instruction after the jump.
            try:
                reg = isa.reg_num(isa.split_operands(ins.op_str)[0])
            except Exception:
                reg = None
            nxt = ins.address + ins.size
            if reg is not None and reg != 14 and nxt <= (lr & ~1) <= nxt + 0x100:
                out[ins.address] = lr & ~1
        elif (lr is not None and op0_is_pc(ins)
                and ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB, A.ARM_INS_LDR, A.ARM_INS_MOV)):
            src = None
            try:
                ops = isa.split_operands(ins.op_str)
                src = isa.reg_num(ops[1]) if len(ops) > 1 else None
            except Exception:
                pass
            if src != 14:
                nxt = ins.address + ins.size
                if nxt <= (lr & ~1) <= nxt + 0x100:
                    out[ins.address] = lr & ~1
        lr = lr_const_after(ins, lr, thumb)
    return out


def pseudo_calls_in_block(blk, thumb):
    """Addresses of the `b` instructions in a block that are pseudo calls."""
    return {a for a, _ in pseudo_call_info(blk, thumb).items()}


def decode_function(data, fn, visited, modes=None):
    # Detect the mode automatically in case the seed was guessed wrong
    if isa.decode(data, fn.addr, thumb=fn.thumb) is None:
        if isa.decode(data, fn.addr, thumb=not fn.thumb) is not None:
            fn.thumb = not fn.thumb
    todo = [fn.addr]
    seen = set()
    while todo:
        baddr = todo.pop(0)
        if baddr in seen:
            continue
        seen.add(baddr)
        blk = Block(addr=baddr)
        fn.blocks.append(blk)
        cur = baddr
        const_reg = {}
        # Track the IT state (Thumb-2) as in emit.it_conditions: a terminator
        # in an IT block is conditionally executed, even if its encoding
        # carries no condition field itself.
        itstate = 0
        # PC-relative constants in the block (interworking veneer):
        #   add rN, pc, #imm  /  adr rN, #imm   ->  rN = target address
        pc_const = {}
        # Literal via `ldr rX, [pc, #imm]` (for PIC address formation, see below)
        lit_reg = {}
        # `ldr rX,[rB,rI,lsl #2]` with a PC-relative base rB: offset table.
        off_tbl = {}
        lr_known = None
        while True:
            ins = isa.decode(data, cur, thumb=fn.thumb)
            if ins is None:
                break
            blk.insns.append(ins)
            visited[cur] = ins.size
            if modes is not None:
                modes[cur] = fn.thumb
            in_it = False
            if itstate:
                in_it = True
                if (itstate & 7) == 0:
                    itstate = 0
                else:
                    itstate = (itstate & 0xE0) | ((itstate << 1) & 0x1F)
            elif fn.thumb:
                m = ins.mnemonic.lower().split(".")[0]
                if (m.startswith("it") and len(m) <= 5
                        and set(m[1:]) <= set("te")):
                    b = ins.bytes
                    if len(b) >= 2:
                        hw = int.from_bytes(b[:2], "little")
                        firstcond = (hw >> 4) & 0xF
                        mask = hw & 0xF
                        if mask:
                            itstate = (firstcond << 4) | mask
            if is_pseudo_call(ins, lr_known):
                # `add lr, pc, #k; ...; b<cond> target` = call: seed the target
                # as a function and continue decoding after the `b`; the
                # continuation (LR) is already queued as a block.
                fn.calls.add((direct_target(ins), fn.thumb))
                if ins.cc == A.ARM_CC_AL:
                    lr_known = None
                cur += ins.size
                continue
            new_lr = lr_const_after(ins, lr_known, fn.thumb)
            if new_lr is not None and new_lr != lr_known:
                # `add lr, pc, #k` sets a return address for a following
                # (often computed) call. The continuation must be a block
                # start, otherwise the dispatch finds no target after the
                # return and the C function ends prematurely.
                tgt = new_lr & ~1
                if tgt not in seen and isa.ARM_BASE <= tgt < isa.ARM_BASE + len(data):
                    todo.append(tgt)
            lr_known = new_lr
            ldrpc = ldrpc_literal_target(ins, fn.thumb, data)
            if ldrpc is not None:
                fn.calls.add(ldrpc)
            try:
                ops = isa.split_operands(ins.op_str)
            except Exception:
                ops = []
            # Depending on the mode, capstone decodes `adr rX, target` as
            # `add rX, pc, #imm`; for `mov pc, rX` the target is static.
            if (ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and len(ops) >= 3
                    and isa.reg_num(ops[1]) == 15):
                rd = isa.reg_num(ops[0])
                imm = isa.imm_value(ops[2])
                if rd is not None and imm is not None:
                    d = imm if ins.id == A.ARM_INS_ADD else -imm
                    pcbase = ((cur + 4) & ~3) if fn.thumb else (cur + 8)
                    const_reg[rd] = pcbase + d
            elif (ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB) and len(ops) >= 3
                    and isa.reg_num(ops[0]) is not None
                    and isa.reg_num(ops[0]) == isa.reg_num(ops[1])):
                # Two-step address formation: `add r4, pc, #hi` followed by
                # `add r4, r4, #lo` (e.g. 0x16C3B0 -> `movle pc, r4`). Without
                # propagation the target stays 0x16E3B8 instead of 0x16E70C and
                # the handler is never decoded.
                rd = isa.reg_num(ops[0])
                imm = isa.imm_value(ops[2])
                if rd in const_reg and imm is not None:
                    d = imm if ins.id == A.ARM_INS_ADD else -imm
                    const_reg[rd] = (const_reg[rd] + d) & 0xFFFFFFFF
            if ins.id == A.ARM_INS_MOV and len(ops) >= 2 and isa.is_pc(ops[0]):
                src = isa.reg_num(ops[1])
                if src in const_reg and const_reg[src] not in seen:
                    todo.append(const_reg[src])
            value = pc_relative_const(ins, cur, fn.thumb)
            if value is not None:
                pc_const[value[0]] = value[1]
            # Position-independent function pointers: `ldr rX, [pc, #imm]`
            # (literal = offset) + `add rX, pc` yields a code address that is
            # e.g. stored as a callback and invoked later via blx (0x1009A2 ->
            # read callback 0x100999 in the formatter after name input). Without
            # a seed the call ended in the no-op and the loop never terminated.
            # Only odd results (Thumb bit) inside the code range count as
            # function pointers.
            if (ins.id == A.ARM_INS_LDR and len(ins.operands) >= 2
                    and ins.operands[0].type == A.ARM_OP_REG
                    and ins.operands[0].reg != A.ARM_REG_PC
                    and ins.operands[1].type == A.ARM_OP_MEM
                    and ins.operands[1].mem.base == A.ARM_REG_PC
                    and ins.operands[1].mem.index == 0):
                pcb = ((cur + 4) & ~3) if fn.thumb else (cur + 8)
                off = pcb + ins.operands[1].mem.disp - isa.ARM_BASE
                if 0 <= off and off + 4 <= len(data):
                    lit_reg[ins.operands[0].reg] = int.from_bytes(data[off:off + 4], "little")
            elif (ins.id == A.ARM_INS_ADD and ins.operands
                    and ins.operands[0].type == A.ARM_OP_REG
                    and ins.operands[0].reg in lit_reg
                    and all(o.type == A.ARM_OP_REG for o in ins.operands)
                    and A.ARM_REG_PC in [o.reg for o in ins.operands[1:]]
                    and sorted([o.reg for o in ins.operands[1:]] + ([ins.operands[0].reg] if len(ins.operands) == 2 else []))
                        == sorted([A.ARM_REG_PC, ins.operands[0].reg])):
                rd = ins.operands[0].reg
                pcv = (cur + 4) if fn.thumb else (cur + 8)
                val = (lit_reg.pop(rd) + pcv) & 0xFFFFFFFF
                tgt = val & ~1
                if (val & 1) and tgt >= isa.ARM_BASE and tgt - isa.ARM_BASE < len(data) \
                        and isa.decode(data, tgt, thumb=True) is not None:
                    fn.calls.add((tgt, True))
                elif (not val & 3 and not fn.thumb and tgt >= isa.ARM_BASE
                      and tgt - isa.ARM_BASE < len(data)):
                    d = isa.decode(data, tgt, thumb=False)
                    if d is not None and d.cc == A.ARM_CC_AL:
                        fn.pic_arm.add(tgt)
            elif ins.operands and ins.operands[0].type == A.ARM_OP_REG:
                lit_reg.pop(ins.operands[0].reg, None)
            if (ins.id == A.ARM_INS_LDR and len(ins.operands) >= 2
                    and ins.operands[0].type == A.ARM_OP_REG
                    and ins.operands[1].type == A.ARM_OP_MEM):
                mem = ins.operands[1].mem
                if (mem.base in pc_const and mem.index != 0):
                    opn = ins.op_str.replace(" ", "")
                    # Word index (lsl #2) or an index already scaled to bytes
                    # (`ldr rX,[rB,rI]`); both are offset tables.
                    if "lsl#2" in opn or "lsl" not in opn:
                        off_tbl[ins.operands[0].reg] = pc_const[mem.base]
            if (ins.id == A.ARM_INS_ADD and op0_is_pc(ins)
                    and len(ins.operands) >= 3
                    and ins.operands[1].type == A.ARM_OP_REG
                    and ins.operands[2].type == A.ARM_OP_REG):
                # `add pc, rX, rB` with an offset table: entries as function
                # seeds so that the dynamic jump has a target. Base and offset
                # may appear in either order.
                a = ins.operands[1].reg
                b = ins.operands[2].reg
                base = pc_const.get(b)
                if base is None or off_tbl.get(a) != base:
                    base = pc_const.get(a)
                    if base is None or off_tbl.get(b) != base:
                        base = None
                if base is not None:
                    for tgt, tthumb in offset_table_targets(data, base, fn.thumb):
                        fn.calls.add((tgt, tthumb))
            if ins.id in (A.ARM_INS_BL, A.ARM_INS_BLX):
                tgt = direct_target(ins)
                if tgt is not None:
                    fn.calls.add((tgt, call_target_thumb(ins, fn.thumb)))
            if ins.id in (A.ARM_INS_BX, A.ARM_INS_BLX) and reg_operand(ins):
                # Jump via a computed PC constant: the address is statically
                # fixed. The linker builds ARM->Thumb veneers this way
                # (`add r12, pc, #1; bx r12`); the Thumb target needs its own
                # function seed, otherwise the call ends in the no-op.
                val = pc_const.get(ins.operands[0].reg)
                if val is not None and (val & ~1) >= isa.ARM_BASE:
                    fn.calls.add((val & ~1, bool(val & 1)))
            if ins.id == A.ARM_INS_LDR and op0_is_pc(ins):
                # Linker stub `ldr pc, [pc, #imm]`: the literal sits next to it.
                # An odd target is Thumb code (0x24CCEC -> 0x100373) and needs
                # its own function seed, because the emitter executes it via
                # arm_call_guest.
                lit = pc_literal_target(ins, cur, fn.thumb, data)
                if lit is not None and (lit & 1) and (lit & ~1) >= isa.ARM_BASE:
                    fn.calls.add((lit & ~1, True))
            nxt = cur + ins.size
            if is_terminator(ins):
                tgt = direct_target(ins)
                if tgt is not None and tgt not in seen:
                    todo.append(tgt)
                # Conditionally executed terminators (bxeq lr, popeq {pc},
                # ldrne pc, bne, cbz ...) always have a fall-through; otherwise
                # the following block is missing and the function ends prematurely.
                cond = (ins.id in (A.ARM_INS_CBZ, A.ARM_INS_CBNZ)
                        or ins.cc != A.ARM_CC_AL or in_it)
                if cond and complementary_branch_pair(data, ins, fn.thumb, in_it):
                    # `bne X; beq Y`: together the two branches are
                    # unconditional, so nothing falls through. Decoding on
                    # would run through the literal pool into the next
                    # function and hide its entry from pointer seeds.
                    cond = False
                fall = nxt
                extra = []
                if ins.id == A.ARM_INS_LDR and op0_is_pc(ins):
                    # Jump table from pc+8 (ARM) or Align(pc+4) (Thumb).
                    # For the conditional ARM switch `ldrls pc, [pc, rN, lsl #2]`
                    # the default branch (usually `b default`) sits at +4 and is
                    # executed when the condition is false: continue decoding
                    # there, not after the table.
                    extra, table_end = ldr_pc_table(data, ins, fn.thumb)
                    if table_end is not None and not (cond and not fn.thumb):
                        fall = table_end
                elif ins.id in TBB_IDS:
                    extra, table_end = tbb_table(data, ins)
                    if table_end is not None:
                        fall = table_end
                elif (ins.id in (A.ARM_INS_ADD, A.ARM_INS_SUB)
                      and op0_is_pc(ins)):
                    # `add pc, pc, rN, lsl #2`: from pc+8 a table of `b`
                    # instructions (4-byte slots) follows. Create each slot as
                    # its own block so that the dynamic jump finds a target
                    # via switch/goto.
                    if nxt not in seen:
                        todo.append(nxt)
                    slot = nxt + 4
                    for _ in range(64):
                        s = isa.decode(data, slot, fn.thumb)
                        if s is None or s.id != A.ARM_INS_B:
                            break
                        if direct_target(s) is None:
                            break
                        if slot not in seen:
                            todo.append(slot)
                        slot += 4
                for e, ethumb in extra:
                    if e not in seen:
                        todo.append(e)
                if cond and fall not in seen:
                    todo.append(fall)
                break
            cur = nxt
            if len(blk.insns) > 20000:
                break


def pointer_seeds(data, limit=40000):
    """All words in the image that point to code, as function candidates.

    Per the ARM/Thumb interworking rule, a set bit 0 means Thumb code; the
    candidate is checked in exactly this mode. The entire code range (including
    the first 4 KiB with crt0/libc) is searched, since init/constructor tables
    may reside there.
    """
    out = []
    base = isa.ARM_BASE
    end = base + len(data)
    for off in range(0, len(data) - 3, 4):   # includes the last word
        v = int.from_bytes(data[off:off + 4], "little")
        addr = v & ~1
        if addr < base or addr >= end:
            continue
        thumb = bool(v & 1)
        if not _code_ok(data, addr, thumb=thumb):
            continue
        if not thumb and isa.decode(data, addr, thumb=False).cc != A.ARM_CC_AL:
            # Flags are undefined on function entry (AAPCS), so real code
            # never starts with a conditional instruction. Such a "pointer"
            # is a data word that happens to hit a literal pool; accepting
            # it would swallow the real function behind the pool.
            continue
        out.append((addr, "pointer@%06X" % (off + base), thumb))
        if len(out) >= limit:
            break
    return out


def relative_table_seeds(data, min_run=8):
    """Function candidates from tables of self-relative offsets.

    armcc's static-initializer table (SHT$$INIT_ARRAY) holds one word per
    entry, the offset from that word's own address to the function; the
    start-up code walks it with `ldr r0, [r4]; add r0, r0, r4; mov pc, r0`. No
    word equals the target address, so pointer_seeds() cannot see them.

    A run of at least `min_run` consecutive words that all resolve (own address
    + word) to a decodable, unconditional ARM instruction and mostly to
    different, word-aligned addresses outside the run itself is such a table.
    Random data practically never produces a long run: the offset must hit
    aligned code every time and a conditional first instruction (zero words
    resolve to themselves, `andeq`) is rejected as for pointer seeds. The
    candidates are weak seeds like pointer seeds.
    """
    out = []
    base = isa.ARM_BASE
    n = len(data) // 4
    run = []                      # [(entry address, target)]

    def flush():
        if len(run) >= min_run:
            lo, hi = run[0][0], run[-1][0] + 4
            tgts = [t for _, t in run if not lo <= t < hi]
            if len(set(tgts)) * 5 >= len(run) * 4:
                for ea, t in run:
                    if not lo <= t < hi:
                        out.append((t, "reltable@%06X" % ea, False))
        run.clear()

    for i in range(n):
        ea = base + 4 * i
        v = int.from_bytes(data[4 * i:4 * i + 4], "little")
        t = (ea + v) & 0xFFFFFFFF
        ok = (v != 0 and t & 3 == 0 and base <= t < base + len(data)
              and _code_ok(data, t)
              and isa.decode(data, t, thumb=False).cc == A.ARM_CC_AL)
        if ok:
            run.append((ea, t))
        else:
            flush()
    flush()
    return out


_INVERSE_CC = {
    A.ARM_CC_EQ: A.ARM_CC_NE, A.ARM_CC_NE: A.ARM_CC_EQ,
    A.ARM_CC_HS: A.ARM_CC_LO, A.ARM_CC_LO: A.ARM_CC_HS,
    A.ARM_CC_MI: A.ARM_CC_PL, A.ARM_CC_PL: A.ARM_CC_MI,
    A.ARM_CC_VS: A.ARM_CC_VC, A.ARM_CC_VC: A.ARM_CC_VS,
    A.ARM_CC_HI: A.ARM_CC_LS, A.ARM_CC_LS: A.ARM_CC_HI,
    A.ARM_CC_GE: A.ARM_CC_LT, A.ARM_CC_LT: A.ARM_CC_GE,
    A.ARM_CC_GT: A.ARM_CC_LE, A.ARM_CC_LE: A.ARM_CC_GT,
}


def complementary_branch_pair(data, ins, thumb, in_it):
    """True for an ARM `b<cc>` directly preceded by `b<!cc>`.

    A branch does not change the flags, so exactly one of the two is taken
    and the instruction after the pair is unreachable by fall-through
    (armcc emits this for two-way tail jumps, followed by a literal pool).
    Limited to ARM mode outside IT blocks.
    """
    if thumb or in_it or ins.id != A.ARM_INS_B or ins.cc not in _INVERSE_CC:
        return False
    if direct_target(ins) is None or ins.address - 4 < isa.ARM_BASE:
        return False
    prev = isa.decode(data, ins.address - 4, thumb=False)
    return (prev is not None and prev.id == A.ARM_INS_B
            and direct_target(prev) is not None
            and prev.cc == _INVERSE_CC[ins.cc])


def looks_like_entry(data, addr, thumb):
    """Rough function start: a prologue that saves LR.

    Intended only for weak seeds (pointer/prologue candidates): if such a
    candidate lies in already decoded code, it is still a real function start
    if a prologue is present there (a linearly decoded block may have run
    past the start of the next function).
    """
    ins = isa.decode(data, addr, thumb=thumb)
    if ins is None:
        return False
    return ins.id in (A.ARM_INS_PUSH, A.ARM_INS_STMDB) and "lr" in ins.op_str


def scan(data, entries, follow_prologues=False, seed_pointers=False,
         seed_relative=False):
    functions = {}
    visited = {}
    # Decode mode per visited address. A bogus Thumb pointer (a data word
    # with bit 0 set) decodes ARM code as Thumb; that must not hide real
    # ARM entries in the same bytes, so the 'already decoded' checks below
    # only count code decoded in the seed's own mode.
    modes = {}
    queue = list(entries)
    block_starts = set()
    rejected = []

    def drain():
        while queue:
            addr, source, thumb = queue.pop(0)
            if addr in functions or addr < isa.ARM_BASE:
                continue
            # Pointer/prologue seeds are only candidates: if the address lies
            # in the middle of already decoded code and no prologue starts
            # there, it is not a function start (wrong seed). Direct call
            # targets (`bl@`), on the other hand, remain authoritative.
            weak = (source.startswith(("pointer@", "reltable@")) or source == "prologue")
            if (weak and modes.get(addr) == thumb and not looks_like_entry(data, addr, thumb)
                    and not source.endswith("+jumptarget")):
                if source.startswith("pointer@"):
                    rejected.append((addr, source, thumb))
                continue
            fn = Function(addr=addr, thumb=thumb, source=source)
            functions[addr] = fn
            decode_function(data, fn, visited, modes)
            block_starts.update(b.addr for b in fn.blocks)
            for call, is_thumb in sorted(fn.calls):
                if call not in functions and call >= isa.ARM_BASE:
                    queue.append((call, f"bl@{addr:08X}", is_thumb))
            if seed_relative:
                for p in sorted(fn.pic_arm):
                    if p not in functions:
                        queue.append((p, f"pointer@PIC{addr:08X}", False))

    drain()

    if seed_pointers:
        extra = pointer_seeds(data)
        for e in extra:
            if e[0] not in functions:
                queue.append(e)
        drain()

    if seed_relative:
        for e in relative_table_seeds(data):
            if e[0] not in functions:
                queue.append(e)
        drain()

    if follow_prologues:
        seeds = []
        for off in range(0, len(data) - 4, 4):
            addr = isa.ARM_BASE + off
            if addr in functions or modes.get(addr) is False:
                continue
            ins = isa.decode(data, addr)
            if ins is None:
                continue
            m = ins.mnemonic
            if (m == "push" or m == "stmdb") and "lr" in ins.op_str:
                seeds.append(addr)
        for addr in seeds:
            if addr not in functions and modes.get(addr) is not False:
                queue.append((addr, "prologue", False))
        drain()

    # A pointer into decoded code is still a function entry when control
    # flow also enters there (a block start, i.e. a jump target), e.g. an
    # empty virtual method `bx lr` right behind a `mov r0, r0` that is
    # itself an entry. Pointers into straight-line code stay rejected.
    # Repeat until stable: new functions add new block starts.
    while seed_pointers:
        retry = [(a, src + "+jumptarget", t) for a, src, t in rejected
                 if a in block_starts and a not in functions]
        rejected.clear()
        if not retry:
            break
        queue.extend(retry)
        drain()

    return ScanResult(functions=functions, visited=visited)
