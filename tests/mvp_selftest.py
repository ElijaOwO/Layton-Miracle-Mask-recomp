"""Self-test: assembles ARM snippets, recompiles them and checks the result.

  python tests/mvp_selftest.py
"""
import os
import subprocess
import sys

from keystone import Ks, KS_ARCH_ARM, KS_MODE_ARM, KS_MODE_THUMB, KS_MODE_LITTLE_ENDIAN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from recomp import isa, emit, cli  # noqa: E402

OUT = os.path.join(ROOT, "out", "selftest")


def assemble(blocks, thumb=False, raw=None):
    """blocks: [(addr, asm_text)] -> bytearray starting at 0x100000."""
    img = bytearray(0x4000)
    mode = KS_MODE_THUMB if thumb else KS_MODE_ARM
    ks = Ks(KS_ARCH_ARM, mode | KS_MODE_LITTLE_ENDIAN)
    for addr, text in blocks:
        encoding, count = ks.asm(text, addr)
        off = addr - isa.ARM_BASE
        img[off:off + len(encoding)] = bytes(encoding)
    for addr, blob in (raw or []):
        off = addr - isa.ARM_BASE
        img[off:off + len(blob)] = blob
    # Flush the instruction cache (otherwise the ARM11 self-modification problem)
    return img, ks


CASES = [
    {
        "name": "loop_sum",
        "asm": """
            mov r0, #0
            mov r1, #10
        loop:
            add r0, r0, r1
            subs r1, r1, #1
            bne loop
            bx lr
        """,
        "regs": {},
        "expect": {"r0": 55, "r1": 0, "z": 1},
    },
    {
        "name": "memory",
        "asm": """
            ldr r0, [r1]
            add r0, r0, #1
            str r0, [r1, #4]
            ldr r2, [r1, #4]
            ldrb r3, [r1, #4]
            bx lr
        """,
        "regs": {"r1": 0x1000},
        "mem": [(0x1000, 41)],
        "expect": {"r0": 42, "r2": 42, "r3": 42},
    },
    {
        "name": "call",
        "asm": """
            mov r0, #7
            bl 0x100100
            add r0, r0, #1
            bx lr
        """,
        "extra": {
            0x100100: """
                add r0, r0, r0
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 15},
    },
    {
        # Pseudo-call from hand-written assembler (Mobiclip decoder):
        # LR is set to the continuation via `add lr, pc, #k`, the caller
        # builds the target's stack frame itself and jumps with `b` past its
        # prolog. The target returns to the continuation with `pop {r4, pc}`.
        # Previously the `b` was a plain jump, the return left the C function
        # and `add r0, #10` was missing (r0 = 3 instead of 13).
        "name": "pseudo_call_b_with_lr",
        "asm": """
            push {lr}
            mov r0, #1
            add lr, pc, #4
            push {r4, lr}
            b 0x100104
            add r0, r0, #10
            pop {pc}
        """,
        "extra": {
            0x100100: """
                push {r4, lr}
                add r0, r0, #2
                pop {r4, pc}
            """,
        },
        "regs": {},
        "expect": {"r0": 13, "r13": 0x8000},
    },
    {
        # A rotated immediate operand sets the carry to bit 31 of the value
        # for logical S-instructions (tst r3, #0x80000000 in the Mobiclip
        # bit reader). Previously C remained unchanged.
        "name": "tst_rotated_immediate_carry",
        "asm": """
            mov r3, #0x40000000
            mov r0, #0
            cmp r0, #1
            tst r3, #0x80000000
            movcs r1, #1
            movcc r1, #2
            mov r2, #0
            cmp r2, #1
            ands r4, r3, #0xFF
            movcs r5, #1
            movcc r5, #2
            bx lr
        """,
        "regs": {},
        "expect": {"r1": 1, "r5": 2},
    },
    {
        # Computed call via `add pc, ip, r2` with LR pointing to a continuation
        # that is NOT directly behind the jump (Mobiclip 0x16C31C ->
        # 0x16C340). The continuation must be a block start; previously the
        # C function ended after the return (r0 = 3 instead of 13).
        "name": "computed_call_lr_continuation",
        "asm": """
            push {lr}
            mov r0, #1
            cmp r0, r0
            blne 0x100100
            mov r2, #0
            mov ip, #0x100000
            orr ip, ip, #0x100
            add lr, pc, #4
            add pc, ip, r2
            add r0, r0, #100
            add r0, r0, #10
            pop {pc}
        """,
        "extra": {
            0x100100: """
                add r0, r0, #2
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 13, "r13": 0x8000},
    },
    {
        # Computed call via bx (Mobiclip 0x16BD84: `add lr, pc, #0;
        # bx r4`): the target returns via LR, afterwards execution continues
        # behind the bx (previously the C function ended after the first call).
        "name": "computed_call_bx_reg",
        "asm": """
            push {lr}
            mov r0, #1
            cmp r0, r0
            blne 0x100100
            mov r4, #0x100000
            orr r4, r4, #0x100
            add lr, pc, #0
            bx r4
            add r0, r0, #10
            pop {pc}
        """,
        "extra": {
            0x100100: """
                add r0, r0, #2
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 13, "r13": 0x8000},
    },
    {
        # Conditional pseudo-call (Mobiclip 0x16BE84: `add lr, pc, #0xc;
        # bne 0x16C308`): the target returns to the LR continuation behind the
        # jump; the instruction in between is skipped.
        "name": "conditional_pseudo_call",
        "asm": """
            push {lr}
            mov r0, #1
            cmp r0, #0
            add lr, pc, #4
            bne 0x100100
            add r0, r0, #100
            add r0, r0, #10
            pop {pc}
        """,
        "extra": {
            0x100100: """
                add r0, r0, #2
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 13, "r13": 0x8000},
    },
    {
        # LR continuation computed in two steps (Mobiclip 0x16C42C:
        # `add lr, pc, #0x80; add lr, lr, #0x38`) before a computed call.
        "name": "computed_call_lr_two_step",
        "asm": """
            push {lr}
            mov r0, #1
            cmp r0, r0
            blne 0x100100
            mov r2, #0
            mov ip, #0x100000
            orr ip, ip, #0x100
            add lr, pc, #0
            add lr, lr, #8
            add pc, ip, r2
            add r0, r0, #100
            add r0, r0, #10
            pop {pc}
        """,
        "extra": {
            0x100100: """
                add r0, r0, #2
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 13, "r13": 0x8000},
    },
    {
        # ARM switch `ldrls pc, [pc, rN, lsl #2]; b default; .word ...`:
        # PC reads as +8, the default branch is at +4. Previously the default
        # was never decoded (fallthrough behind the table), e.g. the success
        # path of 0x38FBB0 (vstmia of the Y2R image description).
        "name": "arm_switch_default_branch",
        "asm": """
            cmp r1, #2
            ldrls pc, [pc, r1, lsl #2]
            b 0x100030
            .word 0x100018
            .word 0x100020
            .word 0x100028
            mov r0, #10
            bx lr
            mov r0, #11
            bx lr
            mov r0, #12
            bx lr
            mov r0, #99
            bx lr
        """,
        "regs": {"r1": 7},
        "expect": {"r0": 99},
    },
    {
        "name": "arm_switch_fall",
        "asm": """
            cmp r1, #2
            ldrls pc, [pc, r1, lsl #2]
            b 0x100030
            .word 0x100018
            .word 0x100020
            .word 0x100028
            mov r0, #10
            bx lr
            mov r0, #11
            bx lr
            mov r0, #12
            bx lr
            mov r0, #99
            bx lr
        """,
        "regs": {"r1": 1},
        # The harness only places code; the table must be readable in guest memory.
        "mem_bytes": [(0x10000C, bytes.fromhex("18001000" "20001000" "28001000"))],
        "expect": {"r0": 11},
    },
    {
        # Thumb `add rD, pc` (register form) reads PC = address + 4 WITHOUT
        # alignment (Azahar CHECK_READ_REG15, only masks bit 0; only
        # adr/literal loads align). In the game's printf (0x1000FA) the format
        # table would otherwise appear 2 bytes too early, `%03d` was formatted
        # with spaces instead of zeros and file names like `15_   999.xs`
        # resulted.
        "name": "thumb_add_reg_pc_unaligned",
        "asm": """
            mov r0, #0
            blx 0x100200
            bx lr
        """,
        "thumb_raw": {
            0x100200: """
                nop
                add r0, pc
                bx lr
            """,
        },
        "regs": {},
        "expect": {"r0": 0x100206},
    },
    {
        "name": "push_pop_cond",
        "asm": """
            push {r4, lr}
            mov r4, #5
            cmp r4, #5
            moveq r0, #100
            movne r0, #200
            pop {r4, pc}
        """,
        "regs": {},
        "expect": {"r0": 100, "r4": 0},
    },
    {
        "name": "shifts",
        "asm": """
            mov r0, r1, lsl #2
            add r2, r1, r1, lsr #1
            and r3, r0, #0xff
            lsl r3, r3, #1
            bx lr
        """,
        "regs": {"r1": 5},
        "expect": {"r0": 20, "r2": 7, "r3": 40},
    },
    {
        "name": "vfp_float",
        "asm": """
            mov r0, #0x3f800000
            vmov s0, r0
            vmov s1, r0
            vadd.f32 s2, s0, s1
            vmov r0, s2
            bx lr
        """,
        "regs": {},
        "expect": {"r0": 0x40000000},
    },

    {
        "name": "simd_uadd8_sel",
        "asm": """
            uadd8 r0, r1, r2
            sel r3, r1, r2
            bx lr
        """,
        "regs": {"r1": 0x04030201, "r2": 0xFFFFFFFF},
        "expect": {"r0": 0x03020100, "r3": 0x04030201},
    },
    {
        "name": "simd_saturation",
        "asm": """
            uqadd8 r0, r1, r2
            uqsub8 r3, r1, r2
            bx lr
        """,
        "regs": {"r1": 0xF0F0F0F0, "r2": 0x20202020},
        "expect": {"r0": 0xFFFFFFFF, "r3": 0xD0D0D0D0},
    },
    {
        "name": "dsp_smlabb",
        "asm": """
            smlabb r0, r1, r2, r3
            smulbb r4, r1, r2
            bx lr
        """,
        "regs": {"r1": 3, "r2": 4, "r3": 10},
        "expect": {"r0": 22, "r4": 12},
    },
    {
        "name": "pack_and_extend",
        "asm": """
            pkhbt r0, r1, r2, lsl #8
            uxtb16 r3, r4
            bx lr
        """,
        "regs": {"r1": 0xAAAAAAAA, "r2": 0xBBBBBBBB, "r4": 0x11223344},
        "expect": {"r0": 0xBBBBAAAA, "r3": 0x00220044},
    },
    {
        "name": "rotated_immediate",
        "asm": """
            mov r0, #0
            bx lr
        """,
        "raw": [(0x100000, bytes.fromhex("b06f8fe2"))],
        "regs": {},
        "expect": {"r0": 0, "r6": 0x1002C8},
    },
    {
        "name": "thumb_loop",
        "thumb": True,
        "asm": """
            movs r0, #0
            movs r1, #5
        loop:
            adds r0, r0, r1
            subs r1, #1
            bne loop
            bx lr
        """,
        "regs": {},
        "expect": {"r0": 15, "r1": 0},
    },
    {
        "name": "ldm_stm",
        "asm": """
            sub sp, sp, #16
            mov r0, #11
            mov r1, #22
            stmia sp, {r0, r1}
            mov r0, #0
            mov r1, #0
            ldmia sp, {r2, r3}
            add sp, sp, #16
            bx lr
        """,
        "regs": {},
        "expect": {"r2": 11, "r3": 22},
    },
    {
        # ARM return via a register that was loaded from the stack:
        # `pop {r3}; bx r3` is a return idiom (Thumb interworking), not an
        # indirect call. Previously the target was started as a new guest
        # function via arm_call_guest -> prolog skipped, SP drifted (+0x50).
        "name": "bx_rN_return_thumb",
        "asm": """
            mov r0, #2
            blx 0x100200
            add r0, r0, #1
            bx lr
        """,
        "thumb_raw": {
            0x100200: """
                push {lr}
                movs r0, #7
                pop {r3}
                bx r3
            """,
        },
        "regs": {},
        "expect": {"r0": 8, "r13": 0x8000},
    },
    {
        # PIC epilog: return via a register that was previously loaded from LR
        # (`mov rN, lr; ... mov pc, rN`). This is a return into the C caller;
        # an arm_call_guest at the return target would otherwise start a guest
        # function at an address in the middle of the calling function
        # (Mobiclip decoder chain 0x16C230 -> LR 0x16C340).
        "name": "mov_pc_lr_return_arm",
        "asm": """
            mov r0, #2
            bl 0x100200
            add r0, r0, #1
            bx lr
        """,
        "extra": {
            0x100200: """
                mov r4, lr
                mov r0, #5
                mov pc, r4
            """,
        },
        "regs": {},
        "expect": {"r0": 6},
    },
    {
        # Conditional terminators (bx<cond> lr, pop<cond> {pc}) have a
        # fallthrough. If the following block was not created, the function
        # ended immediately after `bxne lr`; during boot this skipped the FS
        # session init (fn_00291C64 -> 0x291C74).
        "name": "bx_cond_fallthrough",
        "asm": """
            mov r0, #1
            cmp r0, #2
            bxeq lr
            mov r0, #42
            cmp r0, #41
            popeq {pc}
            bx lr
        """,
        "regs": {},
        "expect": {"r0": 42},
    },
    {
        # strlen (fn_0028F5E8) as a re-written original sequence: word-wise
        # loop over uqsub8 (0x01010101 - word) and an lsls cascade that
        # determines the null-byte index. Must return 8 for an 8-character name.
        # As in the original, the literal pool lies 0x40 bytes behind the
        # `ldreq r2,[pc,#0x38]` (here 0x10005C) and is placed in the guest buffer.
        "name": "strlen_word_loop",
        "asm": """
            add r3, r0, #1
            b check
        byte_loop:
            ldrb r1, [r0], #1
            cmp r1, #0
            subeq r0, r0, r3
            bxeq lr
        check:
            tst r0, #3
            ldreq r2, [pc, #0x38]
            bne byte_loop
        word_loop:
            ldr r1, [r0], #4
            uqsub8 r1, r2, r1
            cmp r1, #0
            beq word_loop
            lsls r2, r1, #24
            sub r0, r0, r3
            subne r0, r0, #3
            bxne lr
            lsls r2, r1, #16
            subne r0, r0, #2
            bxne lr
            lsls r1, r1, #8
            subne r0, r0, #1
            bx lr
            .word 0x01010101
        """,
        "regs": {"r0": 0x200},
        "mem_bytes": [(0x200, b"gsp::Gpu\x00"), (0x10005C, b"\x01\x01\x01\x01")],
        "expect": {"r0": 8},
    },
    {
        # SBC computes -NOT(C): after cmp the C flag enters as "no borrow".
        # Previously cin = C was used (result 1 too small).
        "name": "sbc_borrow",
        "asm": """
            cmp r2, #0
            sbc r0, r1, r4
            bx lr
        """,
        "regs": {"r1": 100, "r4": 1, "r2": 0},
        "expect": {"r0": 99, "c": 1},
    },
    {
        # LSR/ASR #32: the encoding means the special case (amount 0).
        "name": "shift_32",
        "asm": """
            mov r0, #-1
            mov r1, r0, lsr #32
            mov r2, #0x80000000
            mov r3, r2, asr #32
            bx lr
        """,
        "regs": {},
        "expect": {"r1": 0, "r3": 0xFFFFFFFF},
    },
    {
        # RRX needs the incoming C flag (shifter carry is output only).
        "name": "rrx_carry_in",
        "asm": """
            cmp r2, #0
            mov r3, #2
            mov r0, r3, rrx
            bx lr
        """,
        "regs": {"r2": 0},
        "expect": {"r0": 0x80000001},
    },
    {
        # UXTAH extends 16 bits, UXTAB extends 8 bits (and optionally ROR).
        "name": "uxtab_uxtah",
        "asm": """
            uxtab r0, r1, r2
            uxtah r3, r1, r2
            uxtab r4, r5, r2, ror #16
            bx lr
        """,
        "regs": {"r1": 0x100, "r2": 0x01FF01FF, "r5": 0},
        "expect": {"r0": 0x1FF, "r3": 0x2FF, "r4": 0xFF},
    },
    {
        # UBFX/SBFX/BFI/BFC (bit fields) were not implemented.
        "name": "bitfield",
        "asm": """
            ubfx r0, r1, #4, #8
            sbfx r2, r1, #4, #8
            mvn r3, #0
            bfi r3, r1, #4, #8
            mvn r4, #0
            bfc r4, #4, #8
            bx lr
        """,
        "regs": {"r1": 0x12345678},
        "expect": {"r0": 0x67, "r2": 0x67, "r3": 0xFFFFF78F, "r4": 0xFFFFF00F},
    },
    {
        # PKHBT without shift: rn[15:0] | rm[31:16].
        "name": "pkhbt_shift0",
        "asm": """
            pkhbt r0, r1, r2
            bx lr
        """,
        "regs": {"r1": 0x11223344, "r2": 0xAABBCCDD},
        "expect": {"r0": 0xAABB3344},
    },
    {
        # 16-bit Thumb inside an IT block does not set flags (ARM ARM A7.7.3).
        "name": "thumb_it_flags",
        "thumb": True,
        "asm": """
            push {lr}
            movs r0, #0
            itt eq
            moveq r1, #1
            addeq r2, r3, #1
            pop {pc}
        """,
        "regs": {"r3": 41},
        "expect": {"r1": 1, "r2": 42, "z": 1},
    },
    {
        # QDADD: Rd = sat(Rm + sat(2*Rn)); the second source operand is
        # doubled, and the doubling saturates by itself (Q).
        "name": "qdadd_saturation",
        "asm": """
            qdadd r0, r1, r2
            bx lr
        """,
        "regs": {"r1": 3, "r2": 0x40000000},
        "expect": {"r0": 0x7FFFFFFF, "q": 1},
    },
    {
        # `mov<cond> pc, lr` is a conditional return: if the condition is
        # false, the following block must run.
        "name": "movcond_pc_lr",
        "asm": """
            push {r4, lr}
            mov r4, r0
            cmp r1, #0
            moveq pc, lr
            add r0, r4, r1
            pop {r4, pc}
        """,
        "regs": {"r0": 7, "r1": 5},
        "expect": {"r0": 12},
    },
    {
        # VCMP: equal -> Z=1,C=1 (C was previously missing). Comparison via VMRS.
        "name": "vfp_vcmp_equal",
        "asm": """
            vmov s0, r0
            vmov s1, r1
            vcmp.f32 s0, s1
            vmrs APSR_nzcv, fpscr
            bx lr
        """,
        "regs": {"r0": 0x3FC00000, "r1": 0x3FC00000},
        "expect": {"n": 0, "z": 1, "c": 1, "v": 0},
    },
    {
        # VCMP: greater -> C=1 (C was previously missing).
        "name": "vfp_vcmp_greater",
        "asm": """
            vmov s0, r0
            vmov s1, r1
            vcmp.f32 s0, s1
            vmrs APSR_nzcv, fpscr
            bx lr
        """,
        "regs": {"r0": 0x40000000, "r1": 0x3FC00000},
        "expect": {"n": 0, "z": 0, "c": 1, "v": 0},
    },
    {
        # VCMP: less -> N=1, C=0.
        "name": "vfp_vcmp_less",
        "asm": """
            vmov s0, r0
            vmov s1, r1
            vcmp.f32 s0, s1
            vmrs APSR_nzcv, fpscr
            bx lr
        """,
        "regs": {"r0": 0x3FC00000, "r1": 0x40000000},
        "expect": {"n": 1, "z": 0, "c": 0, "v": 0},
    },
    {
        # VCMP: NaN -> unordered (C=1,V=1).
        "name": "vfp_vcmp_unordered",
        "asm": """
            vmov s0, r0
            vmov s1, r1
            vcmp.f32 s0, s1
            vmrs APSR_nzcv, fpscr
            bx lr
        """,
        "regs": {"r0": 0x7FC00000, "r1": 0x3FC00000},
        "expect": {"n": 0, "z": 0, "c": 1, "v": 1},
    },
    {
        # The 3DS default FPSCR rounds int->f32 towards zero:
        # 16777219 -> 16777218.0 (0x4B800001), not 16777220 (nearest).
        "name": "vfp_vcvt_i2f_round_zero",
        "asm": """
            vmov s0, r0
            vcvt.f32.s32 s0, s0
            vmov r0, s0
            bx lr
        """,
        "regs": {"r0": 16777219},
        "expect": {"r0": 0x4B800001},
    },
    {
        # f32->s32 always rounds towards zero (also with FPSCR=nearest).
        "name": "vfp_vcvt_f2i_trunc",
        "asm": """
            vmov s0, r0
            vcvt.s32.f32 s0, s0
            vmov r0, s0
            bx lr
        """,
        "regs": {"r0": 0xC02CCCCD},  # -2.7f
        "expect": {"r0": 0xFFFFFFFE},
    },
    {
        # Overflow/NaN in f32->s32 saturates: 3e9 -> INT_MAX, NaN -> 0.
        "name": "vfp_vcvt_f2i_sat",
        "asm": """
            vmov s0, r0
            vcvt.s32.f32 s0, s0
            vmov r0, s0
            vmov s1, r1
            vcvt.s32.f32 s1, s1
            vmov r1, s1
            bx lr
        """,
        "regs": {"r0": 0x4F32D05E, "r1": 0x7FC00000},  # 3e9f, NaN
        "expect": {"r0": 0x7FFFFFFF, "r1": 0},
    },
    {
        # Flush-to-zero (default FPSCR): denormal results become zero
        # with the sign preserved.
        "name": "vfp_ftz_signed_zero",
        "asm": """
            vmov s0, r0
            vmov s1, r0
            vadd.f32 s2, s0, s1
            vmov r0, s2
            vmov s3, r1
            vmul.f32 s4, s3, s3
            vmov r1, s4
            bx lr
        """,
        "regs": {"r0": 0x80000001, "r1": 0x00000001},
        "expect": {"r0": 0x80000000, "r1": 0x00000000},
    },
    {
        # Default NaN mode (FPSCR.DN): NaN result is canonicalized to 0x7FC00000.
        "name": "vfp_default_nan",
        "asm": """
            vmov s0, r0
            vadd.f32 s2, s0, s0
            vmov r0, s2
            bx lr
        """,
        "regs": {"r0": 0x7FC00001},
        "expect": {"r0": 0x7FC00000},
    },
    {
        # VMOV between core and double register (two words).
        "name": "vfp_vmov_d_pair",
        "asm": """
            vmov d0, r0, r1
            vmov r2, r3, d0
            bx lr
        """,
        "regs": {"r0": 0x11223344, "r1": 0x55667788},
        "expect": {"r2": 0x11223344, "r3": 0x55667788},
    },
    {
        # VMLA rounds the product before the addition (VFPv2/Unicorn):
        # -1 + (1+2^-12)^2 -> 2^-11 = 0x3A000000.
        "name": "vfp_vmla_separate_round",
        "asm": """
            vmov s0, r0
            vmov s1, r1
            vmov s3, r2
            vmla.f32 s3, s0, s1
            vmov r0, s3
            bx lr
        """,
        "regs": {"r0": 0x3F800800, "r1": 0x3F800800, "r2": 0xBF800000},
        "expect": {"r0": 0x3A000000},
    },
    {
        # Fixed-point variants: s32 -> f32 with #16 and back.
        "name": "vfp_vcvt_fixed",
        "asm": """
            vmov s0, r0
            vcvt.f32.s32 s0, s0, #16
            vmov r0, s0
            vcvt.s32.f32 s0, s0, #16
            vmov r1, s0
            bx lr
        """,
        "regs": {"r0": 0x18000},
        "expect": {"r0": 0x3FC00000, "r1": 0x18000},
    },
    {
        # VPush/VPOP and VSTR/VLDR with double register.
        "name": "vfp_stack_mem",
        "asm": """
            vmov d0, r0, r1
            vpush {d0}
            vpop {d1}
            vmov r2, r3, d1
            vstr d1, [r4]
            vldr d2, [r4]
            vmov r0, r1, d2
            bx lr
        """,
        "regs": {"r0": 0xDEADBEEF, "r1": 0x12345678, "r4": 0x2000},
        "expect": {"r2": 0xDEADBEEF, "r3": 0x12345678,
                   "r0": 0xDEADBEEF, "r1": 0x12345678},
    },
    {
        # f64: vadd, vsqrt, vneg/vabs and f64->s32.
        "name": "vfp_double_ops",
        "asm": """
            vmov d0, r0, r1
            vadd.f64 d1, d0, d0
            vmov r2, r3, d1
            vsqrt.f64 d2, d0
            vmov r0, r1, d2
            vcvt.s32.f64 s0, d1
            vmov r4, s0
            bx lr
        """,
        # d0 = 9.0
        "regs": {"r0": 0x00000000, "r1": 0x40220000},
        "expect": {"r2": 0x00000000, "r3": 0x40320000,
                   "r0": 0x00000000, "r1": 0x40080000, "r4": 18},
    },
    {
        # LDREX/STREX without thread switch: reservation holds, STREX writes.
        "name": "ldrex_strex_success",
        "asm": """
            ldrex r0, [r1]
            strex r2, r3, [r1]
            ldr r4, [r1]
            bx lr
        """,
        "regs": {"r1": 0x1000, "r3": 0x55667788},
        "mem": [(0x1000, 0x44), (0x1001, 0x33), (0x1002, 0x22), (0x1003, 0x11)],
        "expect": {"r0": 0x11223344, "r2": 0, "r4": 0x55667788},
    },
    {
        # CLREX clears the local monitor; STREX must fail and must not
        # write the memory.
        "name": "ldrex_clrex_strex_failure",
        "asm": """
            ldrex r0, [r1]
            clrex
            strex r2, r3, [r1]
            ldr r4, [r1]
            bx lr
        """,
        "regs": {"r1": 0x1000, "r3": 0x55667788},
        "mem": [(0x1000, 0x44), (0x1001, 0x33), (0x1002, 0x22), (0x1003, 0x11)],
        "expect": {"r0": 0x11223344, "r2": 1, "r4": 0x11223344},
    },
    {
        # A normal store to the monitored address invalidates the
        # reservation (ARMv6K); STREX fails.
        "name": "ldrex_store_strex_failure",
        "asm": """
            ldrex r0, [r1]
            str r5, [r1]
            strex r2, r3, [r1]
            ldr r4, [r1]
            bx lr
        """,
        "regs": {"r1": 0x1000, "r3": 0x55667788, "r5": 0x0A0B0C0D},
        "mem": [(0x1000, 0x44), (0x1001, 0x33), (0x1002, 0x22), (0x1003, 0x11)],
        "expect": {"r0": 0x11223344, "r2": 1, "r4": 0x0A0B0C0D},
    },
    {
        # SWP: temp = [Rn]; [Rn] = Rm; Rd = temp.
        "name": "swp",
        "asm": """
            swp r0, r1, [r2]
            ldr r4, [r2]
            bx lr
        """,
        "regs": {"r1": 0x55667788, "r2": 0x1000},
        "mem": [(0x1000, 0x44), (0x1001, 0x33), (0x1002, 0x22), (0x1003, 0x11)],
        "expect": {"r0": 0x11223344, "r4": 0x55667788},
    },
    {
        "name": "swpb",
        "asm": """
            swpb r0, r1, [r2]
            ldrb r4, [r2]
            bx lr
        """,
        "regs": {"r1": 0xAB, "r2": 0x1000},
        "mem": [(0x1000, 0x44)],
        "expect": {"r0": 0x44, "r4": 0xAB},
    },
    {
        # ^-form (S bit) in user mode: r0-r12 are unbanked.
        "name": "ldmia_user_form",
        "asm": """
            ldmia r1, {r2, r3} ^
            bx lr
        """,
        "regs": {"r1": 0x1000},
        "mem_bytes": [(0x1000, b"\x44\x33\x22\x11\x88\x77\x66\x55")],
        "expect": {"r2": 0x11223344, "r3": 0x55667788},
    },
    {
        # Negative register offsets are modular (U=0).
        "name": "ldr_neg_register",
        "asm": """
            ldr r0, [r1, -r2]
            bx lr
        """,
        "regs": {"r1": 0x1010, "r2": 8},
        "mem_bytes": [(0x1008, b"\x0A\x0B\x0C\x0D")],
        "expect": {"r0": 0x0D0C0B0A},
    },
    {
        # SMMUL: upper 32 bits of the 64-bit product.
        "name": "smmul",
        "asm": """
            smmul r0, r2, r3
            bx lr
        """,
        "regs": {"r2": 0xFFFF0000, "r3": 0x00020000},
        "expect": {"r0": 0xFFFFFFFE},
    },
    {
        # SMUADX: second operand with its halfwords swapped.
        "name": "smuadx",
        "asm": """
            smuadx r0, r2, r3
            bx lr
        """,
        "regs": {"r2": 0x00040003, "r3": 0x00020001},
        "expect": {"r0": 10},
    },
    {
        # SMUSD: lo*lo - hi*hi.
        "name": "smusd",
        "asm": """
            smusd r0, r2, r3
            bx lr
        """,
        "regs": {"r2": 0x00040003, "r3": 0x00020001},
        "expect": {"r0": 0xFFFFFFFB},
    },
    {
        # SMUAD sets CPSR.Q on overflow of the product sum.
        "name": "smuad_q",
        "asm": """
            smuad r0, r2, r3
            bx lr
        """,
        "regs": {"r2": 0x80008000, "r3": 0x80008000},
        "expect": {"r0": 0x80000000, "q": 1},
    },
    {
        # SMLAD: accumulator overflow sets Q, the result stays 32 bit.
        "name": "smlad_q",
        "asm": """
            smlad r0, r2, r3, r1
            bx lr
        """,
        "regs": {"r1": 0x7FFFFFFF, "r2": 0x7FFF7FFF, "r3": 0x7FFF7FFF},
        "expect": {"r0": 0xFFFE0001, "q": 1},
    },
    {
        # SMLALD: 64-bit accumulator + (lo*lo + hi*hi).
        "name": "smlald",
        "asm": """
            smlald r0, r1, r2, r3
            bx lr
        """,
        "regs": {"r0": 0x100, "r1": 1, "r2": 0x00040003, "r3": 0x00020001},
        "expect": {"r0": 0x10B, "r1": 1},
    },
    {
        # UMAAL: RdLo:RdHi = Rn*Rm + RdLo + RdHi.
        "name": "umaal",
        "asm": """
            umaal r0, r1, r2, r3
            bx lr
        """,
        "regs": {"r0": 1, "r1": 2, "r2": 3, "r3": 4},
        "expect": {"r0": 15, "r1": 0},
    },
    {
        # SXTAB16 with ROR #16: adds two sign-extended bytes.
        "name": "sxtab16_ror",
        "asm": """
            sxtab16 r0, r1, r2, ror #16
            bx lr
        """,
        "regs": {"r1": 0x00010002, "r2": 0x0000FF80},
        "expect": {"r0": 0xFF810002},
    },
    {
        # MRS/MSR only APSR fields: NZCVQ and GE separate, T/Mode 0x10.
        "name": "mrs_msr_apsr",
        "asm": """
            msr apsr_nzcvq, r3
            mrs r0, apsr
            msr apsr_g, r4
            mrs r1, apsr
            bx lr
        """,
        "regs": {"r3": 0xA8000000, "r4": 0x000A0000},
        "expect": {"r0": 0xA8000010, "r1": 0xA80A0010},
    },
    {
        # 16-bit shift in an IT block: executed, but without flag effect
        # (ARM ARM A7.7.3). The earlier code used capstone update_flags
        # and set Z/C.
        "name": "thumb_it_lsls_no_flags",
        "thumb": True,
        "asm": """
            movs r0, #0
            it eq
            lsreq r1, r2, #1
            bx lr
        """,
        "regs": {"r2": 0x80000001},
        "expect": {"r0": 0, "r1": 0x40000000, "z": 1, "c": 0, "n": 0},
    },
    {
        # 16-bit MUL in an IT block also sets no flags.
        "name": "thumb_it_muls_no_flags",
        "thumb": True,
        "asm": """
            movs r0, #0
            it eq
            muleq r1, r2, r1
            bx lr
        """,
        "regs": {"r1": 5, "r2": 3},
        "expect": {"r0": 0, "r1": 15, "z": 1},
    },
    {
        # Conditional branch in an IT block: target taken -> no add.
        "name": "thumb_it_branch_taken",
        "thumb": True,
        "asm": """
            movs r0, #0
            cmp r1, #0
            it eq
            beq skip
            adds r0, #5
        skip:
            bx lr
        """,
        "regs": {"r1": 0},
        "expect": {"r0": 0},
    },
    {
        # Same block without the condition taken: the following block must
        # exist (the scanner did not create it for IT terminators).
        "name": "thumb_it_branch_fallthrough",
        "thumb": True,
        "asm": """
            movs r0, #0
            cmp r1, #0
            it eq
            beq skip
            adds r0, #5
        skip:
            bx lr
        """,
        "regs": {"r1": 1},
        "expect": {"r0": 5},
    },
    {
        # MLS (Thumb-2): Rd = Ra - Rn*Rm.
        "name": "thumb_mls",
        "thumb": True,
        "asm": """
            mls r0, r1, r2, r3
            bx lr
        """,
        "regs": {"r1": 7, "r2": 9, "r3": 100},
        "expect": {"r0": 37},
    },
    {
        # RRXS (32-bit Thumb): Rotate Right with Extend; the earlier code
        # confused the form with a plain register move.
        "name": "thumb_rrxs",
        "thumb": True,
        "asm": """
            movs r0, #0
            rrxs r1, r2
            bx lr
        """,
        "regs": {"r2": 0x80000001},
        "expect": {"r1": 0x40000000, "z": 0, "n": 0, "c": 1},
    },
]


def build_case(case, idx):
    raw = list(case.get("raw") or [])
    if case.get("thumb_raw"):
        ks_t = Ks(KS_ARCH_ARM, KS_MODE_THUMB | KS_MODE_LITTLE_ENDIAN)
        for addr, text in case["thumb_raw"].items():
            encoding, count = ks_t.asm(text, addr)
            raw.append((addr, bytes(encoding)))
    img, ks = assemble([(isa.ARM_BASE, case["asm"])] +
                       sorted((case.get("extra") or {}).items()),
                       thumb=case.get("thumb", False), raw=raw)
    data = bytes(img)
    res = cli.scanmod.scan(data, [(isa.ARM_BASE, "entry", case.get("thumb", False))])
    c_path = os.path.join(OUT, "gen_%d.c" % idx)
    n_arm, n_thumb = cli.generate(res, c_path)

    regs = {"r0": 0, "r1": 0, "r2": 0, "r3": 0}
    regs.update(case.get("regs", {}))
    mem = case.get("mem", [])
    checks = []
    for name, val in case["expect"].items():
        if name in ("n", "z", "c", "v", "q"):
            field = "qflag" if name == "q" else name
            checks.append('  if (c.%s != %du) { printf("FAIL %s: %%u\\n", c.%s); return 1; }'
                          % (field, val, name, field))
        else:
            idx_r = int(name[1:])
            checks.append('  if (c.r[%d] != 0x%08Xu) { printf("FAIL %s: 0x%%08X (expected 0x%08X)\\n", c.r[%d]); return 1; }'
                          % (idx_r, val, name, val, idx_r))

    main = ['#include "arm_cpu.h"', '#include <stdio.h>', '#include <string.h>',
            'void fn_00100000(ArmCpu *c);', 'int main(void) {',
            '  static uint8_t mem[0x140000];  /* must hold the text range from 0x100000 */', '  ArmCpu c;',
            '  arm_cpu_init(&c, mem, sizeof(mem));',
            '  c.r[13] = 0x8000;  /* Stack */']
    for k, v in regs.items():
        main.append('  c.r[%d] = 0x%08Xu;' % (int(k[1:]), v))
    for addr, val in mem:
        main.append('  mem[0x%X] = 0x%02Xu;' % (addr, val))
    for addr, blob in (case.get("mem_bytes") or []):
        for i, b in enumerate(blob):
            main.append('  mem[0x%X] = 0x%02Xu;' % (addr + i, b))
    main.append('  fn_00100000(&c);')
    main.append('  if (c.aborted) { printf("FAIL aborted\\n"); return 1; }')
    main += checks
    main.append('  printf("OK\\n");')
    main.append('  return 0;')
    main.append('}')
    main_path = os.path.join(OUT, "main_%d.c" % idx)
    with open(main_path, "w", encoding="utf-8") as f:
        f.write("\n".join(main))
    return c_path, main_path


def exclusive_monitor_test():
    """Checks the exclusive monitor directly: thread switch, store and clrex
    invalidate the reservation; matching LDREX/STREX sequences succeed."""
    src = r'''
#include "arm_cpu.h"
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(cond, msg) do { if (!(cond)) { \
    printf("FAIL %s\n", msg); fails++; } } while (0)

int main(void) {
    static uint8_t mem[0x4000];
    ArmCpu a, b;
    uint64_t d;
    memset(mem, 0, sizeof mem);
    mem[0x40] = 0x44; mem[0x41] = 0x33; mem[0x42] = 0x22; mem[0x43] = 0x11;
    mem[0x48] = 0x08; mem[0x49] = 0x07; mem[0x4A] = 0x06; mem[0x4B] = 0x05;
    mem[0x4C] = 0x04; mem[0x4D] = 0x03; mem[0x4E] = 0x02; mem[0x4F] = 0x01;
    arm_cpu_init(&a, mem, sizeof mem);
    arm_cpu_init(&b, mem, sizeof mem);

    /* 1. LDREX/STREX without a switch succeeds. */
    CHECK(arm_excl_load(&a, 0x40, 4) == 0x11223344u, "ldrex reads word");
    CHECK(arm_excl_store(&a, 0x40, 4, 0xAABBCCDDu) == 0, "strex succeeds");
    CHECK(arm_mem_read(&a, 0x40, 4) == 0xAABBCCDDu, "strex writes");

    /* 2. A store by another thread invalidates the reservation. */
    arm_excl_load(&a, 0x40, 4);
    arm_mem_write(&b, 0x40, 4, 0x01020304u);
    CHECK(arm_excl_store(&a, 0x40, 4, 0xDEADBEEFu) == 1, "strex after foreign store fails");
    CHECK(arm_mem_read(&a, 0x40, 4) == 0x01020304u, "strex does not write after failure");

    /* 3. A thread switch (arm_excl_clear_all) invalidates all monitors. */
    arm_excl_load(&a, 0x40, 4);
    arm_excl_clear_all();
    CHECK(arm_excl_store(&a, 0x40, 4, 0xDEADBEEFu) == 1, "strex after thread switch fails");

    /* 4. CLREX invalidates the local monitor. */
    arm_excl_load(&a, 0x40, 4);
    arm_excl_clear(&a);
    CHECK(arm_excl_store(&a, 0x40, 4, 0xDEADBEEFu) == 1, "strex after clrex fails");

    /* 5. A foreign LDREX on the same address invalidates the first reservation. */
    arm_excl_load(&a, 0x40, 4);
    arm_excl_load(&b, 0x40, 4);
    CHECK(arm_excl_store(&a, 0x40, 4, 0xDEADBEEFu) == 1, "old reservation invalidated");

    /* 6. Size must match (STREXB after LDREX word fails). */
    arm_excl_load(&a, 0x40, 4);
    CHECK(arm_excl_store(&a, 0x40, 1, 0x5Au) == 1, "wrong size fails");

    /* 7. LDREXB/STREXB. */
    arm_excl_load(&a, 0x40, 1);
    CHECK(arm_excl_store(&a, 0x40, 1, 0x5Au) == 0, "strexb succeeds");
    CHECK(arm_mem_read(&a, 0x40, 1) == 0x5Au, "strexb writes byte");

    /* 8. LDREXD/STREXD (address must be 8-byte aligned). */
    d = arm_excl_load64(&a, 0x48);
    CHECK(d == 0x0102030405060708ull, "ldrexd reads doubleword");
    CHECK(arm_excl_store64(&a, 0x48, 0x11223344u, 0x55667788u) == 0, "strexd succeeds");
    CHECK(arm_mem_read(&a, 0x48, 4) == 0x11223344u, "strexd writes lo");
    CHECK(arm_mem_read(&a, 0x4C, 4) == 0x55667788u, "strexd writes hi");

    if (fails) { printf("%d errors\n", fails); return 1; }
    printf("OK\n");
    return 0;
}
'''
    os.makedirs(OUT, exist_ok=True)
    src_path = os.path.join(OUT, "exclusive_monitor.c")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(src)
    exe = os.path.join(OUT, "exclusive_monitor.exe")
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), "zig.exe")
    runtime = os.path.join(ROOT, "runtime")
    cmd = [zig, "cc", "-std=c11", "-O1", "-I", os.path.join(runtime, "cpu"),
           src_path, os.path.join(runtime, "cpu", "arm_cpu.c"),
           os.path.join(runtime, "cpu", "arm_trace.c"),
           os.path.join(runtime, "workarounds.c"), "-o", exe]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("[exclusive-monitor] COMPILE ERROR\n%s\n%s" % (p.stdout, p.stderr))
        return False
    r = subprocess.run([exe], capture_output=True, text=True)
    if r.returncode == 0:
        print("[exclusive-monitor] OK")
        return True
    print("[exclusive-monitor] ERROR: %s" % (r.stdout.strip() or r.stderr.strip()))
    return False


HOOK_ASM = {
    # Caller: double(5) + fact(3)
    0x100000: """
        push {r4, lr}
        mov r0, #5
        bl 0x100100
        mov r4, r0
        mov r0, #3
        bl 0x100200
        add r0, r0, r4
        pop {r4, pc}
    """,
    # double: r0 *= 2, counter in [0x1000] (side effect of the body)
    0x100100: """
        add r0, r0, r0
        mov r2, #0x1000
        ldr r3, [r2]
        add r3, r3, #1
        str r3, [r2]
        bx lr
    """,
    # fact (recursive)
    0x100200: """
        push {r4, lr}
        mov r4, r0
        cmp r0, #1
        movle r0, #1
        pople {r4, pc}
        sub r0, r0, #1
        bl 0x100200
        mul r0, r4, r0
        pop {r4, pc}
    """,
}

HOOK_MAIN = r'''
#include "arm_cpu.h"
#include "arm_hooks.h"
#include <stdio.h>
#include <string.h>

void fn_00100000(ArmCpu *c);
static uint8_t mem[0x140000];
static int fails, n_before, n_after, mode;
static uint32_t entries[8];
static uint32_t i_double, i_fact;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } } while (0)

static void h_before(ArmCpu *c, uint32_t idx, uint32_t addr) {
    n_before++;
    if (idx == i_double && addr == 0x00100100u && mode == 1) c->r[0] = 6;
}
static int h_replace(ArmCpu *c, uint32_t idx, uint32_t addr) {
    (void)idx; (void)addr;
    if (mode == 2) { c->r[0] = 100; return 1; }
    return 0;   /* declines: body runs */
}
static void h_after(ArmCpu *c, uint32_t idx, uint32_t addr, const uint32_t e[16]) {
    (void)idx; (void)addr;
    if (n_after < 8) entries[n_after] = e[0];
    n_after++;
    if (mode == 4) c->r[0] += 1;
}

static uint32_t run(int m, uint32_t *counter, uint32_t *sp, uint32_t *r4) {
    ArmCpu c;
    memset(mem, 0, sizeof(mem));
    arm_cpu_init(&c, mem, sizeof(mem));
    c.r[13] = 0x8000;
    c.r[4] = 0xA4A4A4A4u;
    mode = m;
    n_before = n_after = 0;
    fn_00100000(&c);
    if (c.aborted) { printf("FAIL aborted\n"); fails++; }
    memcpy(counter, mem + 0x1000, 4);
    *sp = c.r[13];
    *r4 = c.r[4];
    return c.r[0];
}

int main(void) {
    static const ArmHookOps ops = {h_before, h_replace, h_after};
    uint32_t cnt, sp, r4, prev, idx, r;
    arm_hooks_set_ops(&ops);
    CHECK(arm_hook_lookup(0x00100100u, &i_double, &prev) == 1, "lookup double");
    CHECK(arm_hook_lookup(0x00100200u, &i_fact, &prev) == 1, "lookup fact");
    CHECK(arm_hook_lookup(0x00100104u, &idx, &prev) == 0 && prev == 0x00100100u, "lookup in the middle of a function");
    CHECK(arm_hook_lookup(0x000FFFF0u, &idx, &prev) == 0 && prev == 0, "lookup before the first function");

    r = run(0, &cnt, &sp, &r4);
    CHECK(r == 16 && cnt == 1 && n_before == 0 && n_after == 0, "unchanged without flags");
    CHECK(sp == 0x8000u && r4 == 0xA4A4A4A4u, "without flags: SP/r4 preserved");

    arm_hook_set_flags(i_double, ARM_HOOK_BEFORE);
    r = run(1, &cnt, &sp, &r4);
    CHECK(r == 18 && cnt == 1 && n_before == 1 && n_after == 0, "before changes argument");
    arm_hook_set_flags(i_double, ARM_HOOK_BEFORE | ARM_HOOK_REPLACE);
    r = run(2, &cnt, &sp, &r4);
    CHECK(r == 106 && cnt == 0 && n_before == 1, "replace replaces the body (no side effect)");
    CHECK(sp == 0x8000u && r4 == 0xA4A4A4A4u, "replace: SP/r4 preserved");
    r = run(3, &cnt, &sp, &r4);
    CHECK(r == 16 && cnt == 1, "replace declines: body runs");
    arm_hook_set_flags(i_double, 0);

    arm_hook_set_flags(i_fact, ARM_HOOK_AFTER);
    r = run(0, &cnt, &sp, &r4);
    CHECK(r == 16 && n_after == 3, "after per recursive call");
    CHECK(entries[0] == 1 && entries[1] == 2 && entries[2] == 3, "after: entry.r0 from inside to outside");
    r = run(4, &cnt, &sp, &r4);
    CHECK(r == 26 && n_after == 3, "after changes the result at every level");
    CHECK(sp == 0x8000u && r4 == 0xA4A4A4A4u, "after: SP/r4 preserved");
    arm_hook_set_flags(i_fact, 0);

    r = run(0, &cnt, &sp, &r4);
    CHECK(r == 16 && cnt == 1 && n_before == 0 && n_after == 0, "flags back: as without hooks");
    if (fails) return 1;
    printf("OK\n");
    return 0;
}
'''

HOOK_LUA_MAIN = r'''
#include "arm_cpu.h"
#include "lua_host.h"
#include "mod_hooks.h"
#include <stdio.h>
#include <string.h>

void fn_00100000(ArmCpu *c);
static uint8_t mem[0x140000];

static int rd(void *ctx, uint32_t a, int size, uint32_t *out) {
    (void)ctx;
    if ((uint64_t)a + (uint64_t)size > sizeof(mem)) return 0;
    *out = 0;
    memcpy(out, mem + a, (size_t)size);
    return 1;
}
static int wr(void *ctx, uint32_t a, int size, uint32_t v) {
    (void)ctx;
    if ((uint64_t)a + (uint64_t)size > sizeof(mem)) return 0;
    memcpy(mem + a, &v, (size_t)size);
    return 1;
}

int main(int argc, char **argv) {
    static const MluaMemOps mops = {NULL, rd, wr};
    ArmCpu c;
    uint32_t cnt;
    (void)argc;
    mod_hooks_install();
    if (mlua_init(argv[1], &mops) != 1) { printf("FAIL init\n"); return 1; }
    arm_cpu_init(&c, mem, sizeof(mem));
    c.r[13] = 0x8000;
    fn_00100000(&c);
    memcpy(&cnt, mem + 0x1000, 4);
    printf("[test] r0=%u cnt=%u sp=%X\n", c.r[0], cnt, c.r[13]);
    mlua_shutdown();
    memset(mem, 0, 0x2000);
    arm_cpu_init(&c, mem, sizeof(mem));
    c.r[13] = 0x8000;
    fn_00100000(&c);
    printf("[test] after shutdown r0=%u\n", c.r[0]);
    return 0;
}
'''

HOOK_LUA_SCRIPT = r'''
local ok, e = pcall(hook.before, 0x00100104, function() end)
log("middle", ok, tostring(e):find("0x00100100", 1, true) ~= nil)
hook.before(0x00100100, function(r) r.r0 = r.r0 + 1 end)
hook.after(0x00100200, function(r, entry)
  if entry.r0 == 3 then r.r0 = r.r0 + 100 end
end)
hook.replace(0x00100100, function(r)
  mem.write_u32(0x1000, 41)
  return r.r0 * 2
end)
'''


def hook_tests(zig, runtime):
    """Function hooks (modding stage C): generated hook check,
    arm_hook_enter (before/replace/after, recursion, flags 0 = unchanged)
    with C callbacks, and once throughout with Lua (lua_host + mod_hooks)."""
    img, _ = assemble(sorted(HOOK_ASM.items()))
    res = cli.scanmod.scan(bytes(img), [(isa.ARM_BASE, "entry", False)])
    gen = os.path.join(OUT, "gen_hooks.c")
    cli.generate(res, gen)
    src = open(gen, encoding="utf-8").read()
    ok = True
    if src.count("arm_hook_enter(c, ") != 3:
        print("[hooks] ERROR: hook check not in every function")
        ok = False
    main_c = os.path.join(OUT, "hooks_main.c")
    with open(main_c, "w", encoding="utf-8") as f:
        f.write(HOOK_MAIN)
    exe = os.path.join(OUT, "hooks.exe")
    base = [zig, "cc", "-std=c11", "-O1", "-I", os.path.join(runtime, "cpu"), gen,
            os.path.join(runtime, "cpu", "arm_cpu.c"), os.path.join(runtime, "cpu", "arm_trace.c"),
            os.path.join(runtime, "cpu", "arm_hooks.c"), os.path.join(runtime, "workarounds.c")]
    p = subprocess.run(base + [main_c, "-o", exe], capture_output=True, text=True)
    if p.returncode != 0:
        print("[hooks] COMPILE ERROR\n%s\n%s" % (p.stdout, p.stderr))
        return False
    r = subprocess.run([exe], capture_output=True, text=True)
    if r.returncode != 0:
        print("[hooks] ERROR: %s" % (r.stdout.strip() or r.stderr.strip()))
        ok = False

    # Throughout with Lua
    import build as portbuild
    import shutil
    mods = os.path.join(OUT, "hooks_mods")
    shutil.rmtree(mods, ignore_errors=True)
    os.makedirs(os.path.join(mods, "h", "scripts"))
    with open(os.path.join(mods, "h", "scripts", "main.lua"), "w", encoding="utf-8") as f:
        f.write(HOOK_LUA_SCRIPT)
    main_l = os.path.join(OUT, "hooks_lua_main.c")
    with open(main_l, "w", encoding="utf-8") as f:
        f.write(HOOK_LUA_MAIN)
    exe_l = os.path.join(OUT, "hooks_lua.exe")
    cmd = (base + ["-I", os.path.join(runtime, "modding"), "-I", os.path.join(runtime, "platform")]
           + portbuild.lua_flags() + [os.path.join(runtime, "modding", "lua_host.c"),
                                      os.path.join(runtime, "modding", "mod_hooks.c"), main_l]
           + portbuild.lua_sources() + ["-o", exe_l])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("[hooks-lua] COMPILE ERROR\n%s\n%s" % (p.stdout, p.stderr[-3000:]))
        return False
    r = subprocess.run([exe_l, mods], capture_output=True, text=True)
    out = r.stdout
    # before: 5+1=6, replace: 6*2=12 (body omitted, counter 41 from the hook),
    # after: fact(3)=6+100 -> 12+106 = 118; after mlua_shutdown again 16.
    want = ["[mod:h] middle false true", "[test] r0=118 cnt=41 sp=8000", "[test] after shutdown r0=16"]
    for w in want:
        if w not in out:
            print("[hooks-lua] ERROR: '%s' missing\n%s" % (w, out))
            ok = False
    if ok:
        print("[hooks] OK")
    return ok


def discovery_tests():
    """Recompiler discovery: interworking mode and pointer seeds.

    Checks three rules that previously let whole Thumb regions land in the
    ARM decoder:
      * Thumb `blx #imm` switches to ARM (and ARM `blx #imm` to Thumb),
      * a pointer word with bit 0 set is seeded as a Thumb function, also in
        the first 4 KiB (init/constructor tables),
      * a pointer into the middle of an already decoded function is discarded.
    """
    from recomp import scan as scanmod
    img = bytearray(0x4000)
    ks_a = Ks(KS_ARCH_ARM, KS_MODE_ARM | KS_MODE_LITTLE_ENDIAN)
    ks_t = Ks(KS_ARCH_ARM, KS_MODE_THUMB | KS_MODE_LITTLE_ENDIAN)

    def put(ks, addr, text):
        enc, _ = ks.asm(text, addr)
        off = addr - isa.ARM_BASE
        img[off:off + len(enc)] = bytes(enc)

    def word(addr, val):
        off = addr - isa.ARM_BASE
        img[off:off + 4] = val.to_bytes(4, "little")

    put(ks_a, 0x100000, "blx 0x100100\nnop\nnop\npush {r4, lr}\nbx lr")
    put(ks_t, 0x100100, "push {r4, lr}\nblx 0x100200\npop {r4, pc}")
    put(ks_a, 0x100200, "push {r4, lr}\nbx lr")
    put(ks_t, 0x100300, "push {r4, lr}\nbx lr")
    word(0x100400, 0x100301)   # Thumb pointer into the first 4 KiB
    word(0x100404, 0x100008)   # in the middle of fn_00100000 (no prolog)
    word(0x100408, 0x10000C)   # linearly overflowing prolog (real start)
    # A data word with bit 0 set that points into ARM code makes the scanner
    # decode that ARM code as Thumb. An ARM pointer to a thunk inside the
    # same bytes must still become an ARM function (Miracle Mask: Rabbit
    # Show vtable entry 0x308D80 behind a bogus Thumb pointer).
    put(ks_t, 0x100800, "movs r0, #0\nmovs r1, #1")
    put(ks_a, 0x100804, "mov r0, r0\nbx lr")   # both halves decode as Thumb
    word(0x10040C, 0x100801)   # bogus Thumb pointer (seeded first)
    word(0x100410, 0x100804)   # real ARM pointer to the thunk

    res = scanmod.scan(bytes(img), [(isa.ARM_BASE, "entry", False)],
                       seed_pointers=True)
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    f_thumb = res.functions.get(0x100100)
    check(f_thumb is not None and f_thumb.thumb,
          "Thumb target of ARM blx not seeded as Thumb")
    f_arm = res.functions.get(0x100200)
    check(f_arm is not None and not f_arm.thumb,
          "ARM target of Thumb blx not seeded as ARM")
    f_ptr = res.functions.get(0x100300)
    check(f_ptr is not None and f_ptr.thumb
          and f_ptr.source.startswith("pointer@"),
          "Thumb pointer in the first 4 KiB not used as a seed")
    check(0x100008 not in res.functions,
          "pointer into the middle of a function was seeded as a function")
    f_over = res.functions.get(0x10000C)
    check(f_over is not None,
          "overflowing prolog seed (push with lr) was discarded")
    f_bogus = res.functions.get(0x100800)
    check(f_bogus is not None and f_bogus.thumb and any(
              i.address == 0x100804 for b in f_bogus.blocks for i in b.insns),
          "test setup: Thumb decoding did not reach the ARM thunk")
    f_thunk = res.functions.get(0x100804)
    check(f_thunk is not None and not f_thunk.thumb,
          "ARM pointer into code decoded only as Thumb was discarded")
    if fails:
        for m in fails:
            print("[discovery] FAIL %s" % m)
        return False
    print("[discovery] OK")
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    import ziglang
    zig = os.path.join(os.path.dirname(ziglang.__file__), "zig.exe")
    runtime = os.path.join(ROOT, "runtime")

    failed = 0
    for idx, case in enumerate(CASES):
        c_path, main_path = build_case(case, idx)
        exe = os.path.join(OUT, "case_%d.exe" % idx)
        cmd = [zig, "cc", "-std=c11", "-O1", "-I", os.path.join(runtime, "cpu"), main_path, c_path,
               os.path.join(runtime, "cpu", "arm_cpu.c"), os.path.join(runtime, "cpu", "arm_trace.c"), os.path.join(runtime, "cpu", "arm_hooks.c"),
               os.path.join(runtime, "workarounds.c"), "-o", exe]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("[%s] COMPILE ERROR\n%s\n%s" % (case["name"], p.stdout, p.stderr))
            failed += 1
            continue
        r = subprocess.run([exe], capture_output=True, text=True)
        status = r.stdout.strip() or r.stderr.strip()
        if r.returncode == 0:
            print("[%s] OK" % case["name"])
        else:
            print("[%s] ERROR: %s" % (case["name"], status))
            failed += 1

    if not exclusive_monitor_test():
        failed += 1
    if not discovery_tests():
        failed += 1
    if not hook_tests(zig, runtime):
        failed += 1
    # Scheduler/kernel decisions (pure logic, without OS threads).
    print("[sched] checking priorities/ticks/wait index ...")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "sched_selftest.py")],
                       capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stdout.write(r.stderr)
        failed += 1
    total = len(CASES) + 4
    print("\n%d/%d tests incl. exclusive monitor, discovery, hooks and scheduler passed" % (total - failed, total))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
