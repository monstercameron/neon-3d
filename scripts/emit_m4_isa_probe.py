#!/usr/bin/env python3
"""
Pure-Python macOS ARM64 (Apple M4) Exhaustive ISA & Instruction Matrix Probe Emitter.

Emits a standalone, ad-hoc signed ARM64 Mach-O binary (`build/m4_isa_probe`) with
ZERO Xcode, ZERO Clang, ZERO assembler, ZERO linker.

Measures directly on bare Apple M4 silicon (macOS Darwin ARM64):
  1. EL0 system registers (CNTFRQ_EL0, DCZID_EL0, FPCR writable mask)
  2. Exact FRECPE/FRSQRTE precision (0-NR & 1-NR, FPCR.AH=0 vs AH=1 -> RPRES check!)
  3. Live fork()-guarded EL0 execution probes for 26 ARMv8/v9/SME/SME2 extensions
  4. Exact sustained P-core (QOS_CLASS_USER_INTERACTIVE) & E-core (QOS_CLASS_BACKGROUND)
     clock calibration via 1-cycle serial EOR dependency chains + clock_gettime_nsec_np
  5. Complete ~72-instruction Latency (cycles) + Throughput (ops/cycle) Matrix on BOTH
     Apple M4 P-core and E-core (Scalar, Atomics, FP32, NEON .4S, FP16 .8H, FHM,
     DotProd, I8MM, BF16, RDM, FCMA, Permutes, Crypto, L1 Load/Store/Struct, DC ZVA 128B,
     512-bit SME/SSVE/FMOPA/SMOPA, plus multi-core concurrent SME scaling 1P/2P/4P!)
"""
import os
import struct
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
BUILD_DIR = os.path.join(REPO_ROOT, "build")
sys.path.insert(0, SCRIPTS_DIR)

from macho_builder import (
    DYLIB_SYSTEM, PAGE_SIZE, TEXT_VMADDR,
    MachODataBuilder, align_up, emit_macho_binary,
)

# Darwin constants
CLOCK_UPTIME_RAW = 8
QOS_USER_INTERACTIVE = 0x21
QOS_BACKGROUND = 0x09
PRIO_DARWIN_THREAD = 3
PRIO_DARWIN_BG = 0x1000


class Asm:
    """Minimal clean AArch64 assembler with local labels & Mach-O GOT/data fixups."""
    def __init__(self, base_va):
        self.base_va = base_va
        self.pc = base_va
        self.items = []   # (va, word_or_bytes, fixup)
        self.labels = {}

    def label(self, name):
        assert name not in self.labels, f"dup label {name}"
        self.labels[name] = self.pc

    def align(self, n):
        rem = self.pc % n
        if rem:
            pad = n - rem
            assert pad % 4 == 0
            for _ in range(pad // 4):
                self.nop()

    def emit(self, word, fixup=None):
        self.items.append((self.pc, word, fixup))
        self.pc += 4

    def nop(self): self.emit(0xD503201F)
    def ret(self): self.emit(0xD65F03C0)
    def blr(self, rn): self.emit(0xD63F0000 | (rn << 5))
    def bl(self, lbl): self.emit(0x94000000, ("b26", lbl))
    def b(self, lbl): self.emit(0x14000000, ("b26", lbl))
    def bcc(self, cond, lbl):
        cc = {"eq":0,"ne":1,"cs":2,"hs":2,"cc":3,"lo":3,"mi":4,"pl":5,"vs":6,"vc":7,
              "hi":8,"ls":9,"ge":10,"lt":11,"gt":12,"le":13}[cond]
        self.emit(0x54000000 | cc, ("b19", lbl))
    def cbz(self, rt, lbl, w=False): self.emit((0x34000000 if w else 0xB4000000) | rt, ("b19", lbl))
    def cbnz(self, rt, lbl, w=False): self.emit((0x35000000 if w else 0xB5000000) | rt, ("b19", lbl))
    def adr(self, rd, lbl): self.emit(0x10000000 | rd, ("adr", lbl))

    def movz(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b10100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd)
    def movk(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b11100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd)
    def movn(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b00100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd)
    def mov_imm64(self, rd, val):
        val &= 0xFFFFFFFFFFFFFFFF
        if val <= 0xFFFF:
            self.movz(rd, val); return
        first = True
        for sh in (0, 16, 32, 48):
            c = (val >> sh) & 0xFFFF
            if c != 0 or (first and sh == 48):
                if first: self.movz(rd, c, sh); first = False
                else: self.movk(rd, c, sh)
    def mov(self, rd, rm, w=False):
        if rd == 31 or rm == 31: self.add_imm(rd, rm, 0, w=w)
        else: self.emit(((0 if w else 1) << 31) | (0b0101010000 << 21) | (rm << 16) | (31 << 5) | rd)

    def add_imm(self, rd, rn, imm, w=False, s=False):
        assert 0 <= imm <= 0xFFF
        self.emit(((0 if w else 1) << 31) | ((1 if s else 0) << 29) | (0b100010 << 23) | (imm << 10) | (rn << 5) | rd)
    def sub_imm(self, rd, rn, imm, w=False, s=False):
        assert 0 <= imm <= 0xFFF
        self.emit(((0 if w else 1) << 31) | (1 << 30) | ((1 if s else 0) << 29) | (0b100010 << 23) | (imm << 10) | (rn << 5) | rd)
    def cmp_imm(self, rn, imm, w=False): self.sub_imm(31, rn, imm, w=w, s=True)
    def add_reg(self, rd, rn, rm, w=False): self.emit(((0 if w else 1) << 31) | (0b01011000 << 21) | (rm << 16) | (rn << 5) | rd)
    def sub_reg(self, rd, rn, rm, w=False, s=False):
        self.emit(((0 if w else 1) << 31) | (1 << 30) | ((1 if s else 0) << 29) | (0b01011000 << 21) | (rm << 16) | (rn << 5) | rd)
    def cmp_reg(self, rn, rm, w=False): self.sub_reg(31, rn, rm, w=w, s=True)
    def eor_reg(self, rd, rn, rm, w=False): self.emit(((0 if w else 1) << 31) | (0b1001010000 << 21) | (rm << 16) | (rn << 5) | rd)
    def orr_reg(self, rd, rn, rm, w=False): self.emit(((0 if w else 1) << 31) | (0b0101010000 << 21) | (rm << 16) | (rn << 5) | rd)
    def and_reg(self, rd, rn, rm, w=False): self.emit(((0 if w else 1) << 31) | (0b0001010000 << 21) | (rm << 16) | (rn << 5) | rd)
    def lsr_imm(self, rd, rn, sh, w=False):
        if w: self.emit(0x53000000 | (sh << 16) | (31 << 10) | (rn << 5) | rd)
        else: self.emit(0xD3400000 | (sh << 16) | (63 << 10) | (rn << 5) | rd)
    def lsl_imm(self, rd, rn, sh, w=False):
        if w: self.emit(0x53000000 | (((-sh) & 31) << 16) | ((31 - sh) << 10) | (rn << 5) | rd)
        else: self.emit(0xD3400000 | (((-sh) & 63) << 16) | ((63 - sh) << 10) | (rn << 5) | rd)
    def udiv(self, rd, rn, rm, w=False): self.emit(((0 if w else 1) << 31) | 0x1AC00800 | (rm << 16) | (rn << 5) | rd)
    def msub(self, rd, rn, rm, ra, w=False): self.emit(((0 if w else 1) << 31) | 0x1B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)
    def csel(self, rd, rn, rm, cond, w=False): self.emit(((0 if w else 1) << 31) | (0b0011010100 << 21) | (rm << 16) | (cond << 12) | (rn << 5) | rd)

    def ldr_u(self, rt, rn, off=0, w=False):
        if w: assert off % 4 == 0; self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)
        else: assert off % 8 == 0; self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)
    def str_u(self, rt, rn, off=0, w=False):
        if w: assert off % 4 == 0; self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)
        else: assert off % 8 == 0; self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)
    def ldrb_u(self, rt, rn, off=0): self.emit(0x39400000 | (off << 10) | (rn << 5) | rt)
    def strb_u(self, rt, rn, off=0): self.emit(0x39000000 | (off << 10) | (rn << 5) | rt)
    def stp_pre(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA9800000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1)
    def ldp_post(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA8C00000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1)
    def stp_off(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA9000000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1)
    def ldp_off(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA9400000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1)
    def stp_d(self, dt1, dt2, rn, off): assert off % 8 == 0; self.emit(0x6D000000 | (((off // 8) & 0x7F) << 15) | (dt2 << 10) | (rn << 5) | dt1)
    def ldp_d(self, dt1, dt2, rn, off): assert off % 8 == 0; self.emit(0x6D400000 | (((off // 8) & 0x7F) << 15) | (dt2 << 10) | (rn << 5) | dt1)
    def ldr_q(self, qt, rn, off=0): assert off % 16 == 0; self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | qt)
    def str_q(self, qt, rn, off=0): assert off % 16 == 0; self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | qt)

    def lea(self, rd, sym):
        self.emit(0x90000000 | rd, ("adrp_data", sym))
        self.emit(0x91000000 | (rd << 5) | rd, ("add_data", sym))

    def call_got(self, sym):
        self.emit(0x90000000 | 16, ("adrp_got", sym))
        self.emit(0xF9400000 | (16 << 5) | 16, ("ldr_got", sym))
        self.blr(16)

    def assemble(self, data_builder):
        total = self.pc - self.base_va
        buf = bytearray(total)
        for va, item, fixup in self.items:
            off = va - self.base_va
            if isinstance(item, bytes):
                buf[off:off + len(item)] = item
            else:
                word = item
                if fixup:
                    kind, lbl = fixup
                    if kind == "b26":
                        d = self.labels[lbl] - va
                        assert d % 4 == 0 and -(1 << 27) <= d < (1 << 27), f"b26 {lbl} {d}"
                        word |= ((d // 4) & 0x03FFFFFF)
                    elif kind == "b19":
                        d = self.labels[lbl] - va
                        assert d % 4 == 0 and -(1 << 20) <= d < (1 << 20), f"b19 {lbl} {d}"
                        word |= (((d // 4) & 0x7FFFF) << 5)
                    elif kind == "adr":
                        d = self.labels[lbl] - va
                        assert -(1 << 20) <= d < (1 << 20), f"adr {lbl} {d}"
                        imm = d & 0x1FFFFF
                        word |= ((imm & 3) << 29) | (((imm >> 2) & 0x7FFFF) << 5)
                    elif kind == "adrp_data":
                        t = data_builder.syms[lbl]
                        dp = (t >> 12) - (va >> 12)
                        word |= ((dp & 3) << 29) | (((dp >> 2) & 0x7FFFF) << 5)
                    elif kind == "add_data":
                        t = data_builder.syms[lbl]
                        word |= ((t & 0xFFF) << 10)
                    elif kind == "adrp_got":
                        t = data_builder.got_syms[lbl]
                        dp = (t >> 12) - (va >> 12)
                        word |= ((dp & 3) << 29) | (((dp >> 2) & 0x7FFFF) << 5)
                    elif kind == "ldr_got":
                        t = data_builder.got_syms[lbl]
                        lo = t & 0xFFF
                        assert lo % 8 == 0
                        word |= ((lo // 8) << 10)
                struct.pack_into("<I", buf, off, word)
        return bytes(buf)


# =============================================================================
# Instruction encoding helpers for the 70+ instruction Apple M4 matrix
# =============================================================================
def e_add_r(d, n, m): return 0x8B000000 | (m << 16) | (n << 5) | d
def e_add_i(d, n, i=1): return 0x91000000 | ((i & 0xFFF) << 10) | (n << 5) | d
def e_eor_r(d, n, m): return 0xCA000000 | (m << 16) | (n << 5) | d
def e_mul_64(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def e_madd_64(d, n, m, a): return 0x9B000000 | (m << 16) | (a << 10) | (n << 5) | d
def e_udiv_32(d, n, m): return 0x1AC00800 | (m << 16) | (n << 5) | d
def e_udiv_64(d, n, m): return 0x9AC00800 | (m << 16) | (n << 5) | d
def e_clz_64(d, n): return 0xDAC01000 | (n << 5) | d
def e_rbit_64(d, n): return 0xDAC00000 | (n << 5) | d
def e_rev_64(d, n): return 0xDAC00C00 | (n << 5) | d
def e_bfi_64(d, n): return 0xB3503C00 | (n << 5) | d   # bfi xd, xn, #16, #16
def e_csel_64(d, n, m): return 0x9A800000 | (m << 16) | (n << 5) | d  # csel eq
def e_crc32cx(d, n, m): return 0x9AC05C00 | (m << 16) | (n << 5) | d
def e_crc32cb(d, n, m): return 0x1AC05000 | (m << 16) | (n << 5) | d

# FP32 Scalar
def e_fadd_s(d, n, m): return 0x1E202800 | (m << 16) | (n << 5) | d
def e_fmul_s(d, n, m): return 0x1E200800 | (m << 16) | (n << 5) | d
def e_fmadd_s(d, n, m, a): return 0x1F000000 | (m << 16) | (a << 10) | (n << 5) | d
def e_fcsel_s(d, n, m): return 0x1E200C00 | (m << 16) | (n << 5) | d
def e_fdiv_s(d, n, m): return 0x1E201800 | (m << 16) | (n << 5) | d
def e_fsqrt_s(d, n): return 0x1E21C000 | (n << 5) | d
def e_frint32z_s(d, n): return 0x1E284000 | (n << 5) | d

# NEON FP32 .4S
def e_vfadd_4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def e_vfmul_4s(d, n, m): return 0x6E20DC00 | (m << 16) | (n << 5) | d
def e_vfmla_4s(d, n, m): return 0x4E20CC00 | (m << 16) | (n << 5) | d
def e_vfmaxnm_4s(d, n, m): return 0x4E20C400 | (m << 16) | (n << 5) | d
def e_vfaddp_4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def e_vfmaxv_4s(d, n): return 0x6E30F800 | (n << 5) | d
def e_vfdiv_4s(d, n, m): return 0x6E20FC00 | (m << 16) | (n << 5) | d
def e_vfsqrt_4s(d, n): return 0x6EA1F800 | (n << 5) | d
def e_vfrecpe_4s(d, n): return 0x4EA1D800 | (n << 5) | d
def e_vfrsqrte_4s(d, n): return 0x6EA1D800 | (n << 5) | d
def e_vfrecps_4s(d, n, m): return 0x4E20FC00 | (m << 16) | (n << 5) | d
def e_vfrsqrts_4s(d, n, m): return 0x4EA0FC00 | (m << 16) | (n << 5) | d
def e_vfcvtzs_4s(d, n): return 0x4EA1B800 | (n << 5) | d
def e_vscvtf_4s(d, n): return 0x4E21D800 | (n << 5) | d
def e_vfrintn_4s(d, n): return 0x4E218800 | (n << 5) | d

# NEON FP16 .8H & FHM
def e_vfadd_8h(d, n, m): return 0x4E401400 | (m << 16) | (n << 5) | d
def e_vfmul_8h(d, n, m): return 0x6E401C00 | (m << 16) | (n << 5) | d
def e_vfmla_8h(d, n, m): return 0x4E400C00 | (m << 16) | (n << 5) | d
def e_vfdiv_8h(d, n, m): return 0x6E403C00 | (m << 16) | (n << 5) | d
def e_vfsqrt_8h(d, n): return 0x6EF9F800 | (n << 5) | d
def e_vfrecpe_8h(d, n): return 0x4EF9D800 | (n << 5) | d
def e_vfrsqrte_8h(d, n): return 0x6EF9D800 | (n << 5) | d
def e_vfcvtn_4h(d, n): return 0x0E216800 | (n << 5) | d
def e_vfcvtl_4s(d, n): return 0x0E217800 | (n << 5) | d
def e_vfmlal_4s(d, n, m): return 0x4E20EC00 | (m << 16) | (n << 5) | d

# DotProd / I8MM / BF16 / RDM / FCMA
def e_udot_4s(d, n, m): return 0x6E809400 | (m << 16) | (n << 5) | d
def e_sdot_4s(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def e_usdot_4s(d, n, m): return 0x4E809C00 | (m << 16) | (n << 5) | d
def e_smmla_4s(d, n, m): return 0x4E80A400 | (m << 16) | (n << 5) | d
def e_ummla_4s(d, n, m): return 0x6E80A400 | (m << 16) | (n << 5) | d
def e_bfdot_4s(d, n, m): return 0x6E40FC00 | (m << 16) | (n << 5) | d
def e_bfmmla_4s(d, n, m): return 0x6E40EC00 | (m << 16) | (n << 5) | d
def e_sqrdmlah_8h(d, n, m): return 0x6E408400 | (m << 16) | (n << 5) | d
def e_fcmla_4s(d, n, m): return 0x6E80C400 | (m << 16) | (n << 5) | d

# NEON Int / Permute / Crypto / Xfer
def e_vadd_16b(d, n, m): return 0x4E208400 | (m << 16) | (n << 5) | d
def e_vuhadd_16b(d, n, m): return 0x6E200400 | (m << 16) | (n << 5) | d
def e_vurhadd_16b(d, n, m): return 0x6E201400 | (m << 16) | (n << 5) | d
def e_vcnt_16b(d, n): return 0x4E205800 | (n << 5) | d
def e_vmul_4s(d, n, m): return 0x4EA09C00 | (m << 16) | (n << 5) | d
def e_vmla_4s(d, n, m): return 0x4EA09400 | (m << 16) | (n << 5) | d
def e_vumaxv_16b(d, n): return 0x6E30A800 | (n << 5) | d
def e_vuminv_4s(d, n): return 0x6EB1A800 | (n << 5) | d
def e_vtbl1(d, n, m): return 0x4E000000 | (m << 16) | (n << 5) | d
def e_vtbl2(d, n, m): return 0x4E002000 | (m << 16) | (n << 5) | d
def e_vtbl3(d, n, m): return 0x4E004000 | (m << 16) | (n << 5) | d
def e_vtbl4(d, n, m): return 0x4E006000 | (m << 16) | (n << 5) | d
def e_vext_16b(d, n, m): return 0x6E002000 | (m << 16) | (n << 5) | d  # imm4=4
def e_vzip1_16b(d, n, m): return 0x4E003800 | (m << 16) | (n << 5) | d
def e_veor3(d, n, m, a): return 0xCE000000 | (m << 16) | (a << 10) | (n << 5) | d
def e_vaese(d, n): return 0x4E284800 | (n << 5) | d
def e_vaesmc(d, n): return 0x4E286800 | (n << 5) | d
def e_vpmull_8h(d, n, m): return 0x0E20E000 | (m << 16) | (n << 5) | d
def e_vpmull_1q(d, n, m): return 0x0EE0E000 | (m << 16) | (n << 5) | d
def e_umov_s(wd, vn): return 0x0E043C00 | (vn << 5) | wd
def e_ins_s(vd, wn): return 0x4E041C00 | (wn << 5) | vd
def e_dup_4s(vd, wn): return 0x4E040C00 | (wn << 5) | vd

# SME / SSVE (512-bit, SM=1)
E_SMSTART = 0xD503477F
E_SMSTOP = 0xD503467F
E_PTRUE_B = 0x2518E3E0
E_PTRUE_H = 0x2558E3E0
E_PTRUE_S = 0x2598E3E0
def e_sve_fadd_s(d, n, m): return 0x65800000 | (m << 16) | (n << 5) | d
def e_sve_fmla_s(d, n, m): return 0x65A00000 | (m << 16) | (n << 5) | d  # fmla zd.s, p0/m, zn.s, zm.s
def e_sve_fmla_h(d, n, m): return 0x65600000 | (m << 16) | (n << 5) | d  # fmla zd.h, p0/m, zn.h, zm.h
def e_fmopa_s(za, n, m): return 0x80800000 | (m << 16) | (n << 5) | za
def e_fmopa_hs(za, n, m): return 0x81A00000 | (m << 16) | (n << 5) | za
def e_bfmopa_s(za, n, m): return 0x81800000 | (m << 16) | (n << 5) | za
def e_smopa_s(za, n, m): return 0xA0800000 | (m << 16) | (n << 5) | za


def build_isa_probe():
    TEXT_OFF = 0x1000
    # Estimate __TEXT size generously (up to 64 KiB = 4 pages) so data_vmaddr is fixed
    TEXT_SEG_PAGES = 6  # 96 KiB
    DATA_VMADDR = TEXT_VMADDR + TEXT_SEG_PAGES * PAGE_SIZE

    imports = [(DYLIB_SYSTEM, [
        "write", "exit", "_exit", "fork", "waitpid",
        "clock_gettime_nsec_np", "pthread_set_qos_class_self_np",
        "pthread_create", "pthread_join", "usleep", "setpriority",
    ])]
    db = MachODataBuilder(DATA_VMADDR, imports)

    # Probe table: list of (key_name, probe_kind, params)
    # 1. Extension SIGILL probes (run in fork() child!)
    ext_probes = [
        ("EXT_CNTFRQ",  [0xD53BE000]),                        # mrs x0, cntfrq_el0
        ("EXT_CNTVCT",  [0xD53BE040]),                        # mrs x0, cntvct_el0
        ("EXT_DCZID",   [0xD53B00E0]),                        # mrs x0, dczid_el0
        ("EXT_CTR_EL0", [0xD53B0020]),                        # mrs x0, ctr_el0
        ("EXT_MIDR_EL1",[0xD5380000]),                        # mrs x0, midr_el1
        ("EXT_FP16",    [e_vfmla_8h(0, 1, 2)]),
        ("EXT_FHM",     [e_vfmlal_4s(0, 1, 2)]),
        ("EXT_DOTPROD", [e_udot_4s(0, 1, 2)]),
        ("EXT_I8MM",    [e_smmla_4s(0, 1, 2)]),
        ("EXT_BF16",    [e_bfmmla_4s(0, 1, 2)]),
        ("EXT_RDM",     [e_sqrdmlah_8h(0, 1, 2)]),
        ("EXT_FCMA",    [e_fcmla_4s(0, 1, 2)]),
        ("EXT_AES",     [e_vaese(0, 1), e_vaesmc(0, 0)]),
        ("EXT_PMULL",   [e_vpmull_1q(0, 1, 2)]),
        ("EXT_SHA3",    [e_veor3(0, 1, 2, 3)]),
        ("EXT_CRC32",   [e_crc32cx(0, 1, 2)]),
        ("EXT_LSE",     [0xF8E00022]),                        # ldaddal x0, x2, [x1] -> x1=&scratch
        ("EXT_LRCPC",   [0xB8BFC020]),                        # ldapr w0, [x1]
        ("EXT_LRCPC2",  [0x99400020]),                        # ldapur x0, [x1]
        ("EXT_LRCPC3",  [0xD9431820]),                        # ldiapp x0, x3, [x1]
        ("EXT_DC_ZVA",  [0xD50B7421]),                        # dc zva, x1
        ("EXT_DC_CVAU", [0xD50B7B21]),                        # dc cvau, x1
        ("EXT_IC_IVAU", [0xD50B7522]),                        # ic ivau, x2 (valid code addr!)
        ("EXT_WFET",    [0xD5031000]),                        # wfet x0 (x0=0 -> immediate!)
        ("EXT_RNDR",    [0xD53B2400]),                        # mrs x0, rndr
        ("EXT_SVE_RDVL",[0x04BF5020]),                        # rdvl x0, #1
        ("EXT_SME_RDSVL",[0x04BF5820]),                       # rdsvl x0, #1
        ("EXT_SME_FMOPA",[E_SMSTART, E_PTRUE_S, e_fmopa_s(0, 0, 1), E_SMSTOP]),
        ("EXT_SME_F16", [E_SMSTART, E_PTRUE_H, e_fmopa_hs(0, 0, 1), E_SMSTOP]),
        ("EXT_SME_BF16",[E_SMSTART, E_PTRUE_H, e_bfmopa_s(0, 0, 1), E_SMSTOP]),
        ("EXT_SME_I8",  [E_SMSTART, E_PTRUE_B, e_smopa_s(0, 0, 1), E_SMSTOP]),
        ("EXT_SME2_ZERO",[E_SMSTART, 0xC00800FF, E_SMSTOP]),  # zero {za}: first SME, says nothing about SME2
        ("EXT_SME2_LUTI2",[E_SMSTART, 0xC0CC0000, E_SMSTOP]), # luti2 z0.b, zt0, z0[0]
        ("EXT_CSSC",    [0x9AC06020]),                        # smax x0, x1, x0
        ("EXT_HBC",     [0x54000030]),                        # bc.eq +4
    ]

    # 2. Latency & Throughput benchmark specs
    # Each entry: (name, mode, ops_per_iter, iters_p, iters_e, emit_body_fn)
    # Registers available in loops:
    #   x0 = loop counter (decremented with subs x0, x0, #1; b.ne loop)
    #   x1 = scratch_buf (4 KiB 128B-aligned RW buffer in BSS!)
    #   x2 = const 0x9e3779b97f4a7c15
    #   x3 = const 0x00000000000f4243 (999983-like prime)
    #   x9..x16 = 8 independent GP accumulators (initialized to non-zero odd primes)
    #   v0..v7, v16..v23 = 16 NEON regs initialized to safe finite FP32/FP16 values (~1.0001..1.001)
    #   v24..v27 = constant NEON operands (~0.9999 / small ints / TBL indices 0..15)
    #   v28..v31 = extra constant NEON regs (for 4-reg TBL table {v28..v31}!)
    def rep(word, n): return [word] * n
    def tp_gp8(fn, reps=4):
        out = []
        for _ in range(reps):
            for r in range(9, 17):
                out.append(fn(r))
        return out
    def tp_vec12(fn, reps=2):
        regs = [0,1,2,3,4,5,6,7,16,17,18,19]
        out = []
        for _ in range(reps):
            for r in regs:
                out.append(fn(r))
        return out

    IT_FAST = 400000    # * 32 or 24 ops = ~10-12M ops (~2-3 ms on 4.4 GHz!)
    IT_MED  = 150000
    IT_SLOW = 40000

    benches = [
        # Clock calibration (1-cycle serial EOR + ADD #1 to detect imm-add folding!)
        ("CAL_EOR",      64, 500000, rep(e_eor_r(9, 9, 2), 64)),
        ("LAT_ADD_R",    64, 500000, rep(e_add_r(9, 9, 2), 64)),
        ("LAT_ADD_I",    64, 500000, rep(e_add_i(9, 9, 1), 64)),
        ("TP_ADD_R",     32, IT_FAST, tp_gp8(lambda r: e_add_r(r, r, 2))),
        ("TP_ADD_I",     32, IT_FAST, tp_gp8(lambda r: e_add_i(r, r, 1))),
        ("TP_EOR_R",     32, IT_FAST, tp_gp8(lambda r: e_eor_r(r, r, 2))),
        ("LAT_MUL64",    32, IT_MED,  rep(e_mul_64(9, 9, 3), 32)),
        ("TP_MUL64",     32, IT_FAST, tp_gp8(lambda r: e_mul_64(r, r, 3))),
        ("LAT_MADD64",   32, IT_MED,  rep(e_madd_64(9, 3, 2, 9), 32)),
        ("TP_MADD64",    32, IT_FAST, tp_gp8(lambda r: e_madd_64(r, 3, 2, r))),
        ("LAT_UDIV32",   16, IT_SLOW, rep(e_udiv_32(9, 9, 3), 16)),
        ("TP_UDIV32",    16, IT_SLOW, tp_gp8(lambda r: e_udiv_32(r, 2, 3), 2)),
        ("LAT_UDIV64",   16, IT_SLOW, rep(e_udiv_64(9, 9, 3), 16)),
        ("TP_UDIV64",    16, IT_SLOW, tp_gp8(lambda r: e_udiv_64(r, 2, 3), 2)),
        ("LAT_CLZ",      32, IT_MED,  rep(e_clz_64(9, 9), 32)),
        ("TP_CLZ",       32, IT_FAST, tp_gp8(lambda r: e_clz_64(r, r))),
        ("LAT_RBIT",     32, IT_MED,  rep(e_rbit_64(9, 9), 32)),
        ("TP_RBIT",      32, IT_FAST, tp_gp8(lambda r: e_rbit_64(r, r))),
        ("LAT_BFI",      32, IT_MED,  rep(e_bfi_64(9, 9), 32)),
        ("TP_BFI",       32, IT_FAST, tp_gp8(lambda r: e_bfi_64(r, 2))),
        ("LAT_CSEL",     32, IT_MED,  rep(e_csel_64(9, 9, 2), 32)),
        ("TP_CSEL",      32, IT_FAST, tp_gp8(lambda r: e_csel_64(r, r, 2))),
        ("LAT_CRC32CX",  32, IT_MED,  rep(e_crc32cx(9, 9, 2), 32)),
        ("TP_CRC32CX",   32, IT_FAST, tp_gp8(lambda r: e_crc32cx(r, r, 2))),

        # Atomics & Barriers (L1-hot at [x1])
        ("LAT_LDADD",    16, IT_SLOW, rep(0xF8220029, 16)),   # ldadd x2, x9, [x1]
        ("LAT_LDADDAL",  16, IT_SLOW, rep(0xF8E20029, 16)),   # ldaddal x2, x9, [x1]
        ("LAT_CASAL",    16, IT_SLOW, rep(0xC8E9FC29, 16)),   # casal x9, x9, [x1]
        ("LAT_LDXR_STXR", 8, IT_SLOW, [0xC85F7C29, 0x91000529, 0xC80A7C29] * 8), # ldxr+add+stxr
        ("LAT_STLR",     32, IT_MED,  rep(0xC89FFC29, 32)),   # stlr x9, [x1]
        ("LAT_DMB_ISH",  16, IT_SLOW, rep(0xD5033BBF, 16)),   # dmb ish
        ("LAT_ISB",      16, IT_SLOW, rep(0xD5033FDF, 16)),   # isb

        # FP32 Scalar (v24=1.0, v25=0.0 -> FADD/FMUL/FMADD stay finite = 1.0 forever!)
        ("LAT_FADD_S",   32, IT_MED,  rep(e_fadd_s(0, 0, 25), 32)),
        ("TP_FADD_S",    24, IT_FAST, tp_vec12(lambda r: e_fadd_s(r, r, 25))),
        ("LAT_FMUL_S",   32, IT_MED,  rep(e_fmul_s(0, 0, 24), 32)),
        ("TP_FMUL_S",    24, IT_FAST, tp_vec12(lambda r: e_fmul_s(r, r, 24))),
        ("LAT_FMADD_S",  32, IT_MED,  rep(e_fmadd_s(0, 24, 25, 0), 32)),
        ("TP_FMADD_S",   24, IT_FAST, tp_vec12(lambda r: e_fmadd_s(r, 24, 25, r))),
        ("LAT_FCSEL_S",  32, IT_MED,  rep(e_fcsel_s(0, 0, 24), 32)),
        ("TP_FCSEL_S",   24, IT_FAST, tp_vec12(lambda r: e_fcsel_s(r, r, 24))),
        ("LAT_FDIV_S",   16, IT_SLOW, rep(e_fdiv_s(0, 0, 24), 16)),
        ("TP_FDIV_S",    24, IT_SLOW, tp_vec12(lambda r: e_fdiv_s(r, 24, 24))),
        ("LAT_FSQRT_S",  16, IT_SLOW, rep(e_fsqrt_s(0, 0), 16)),
        ("TP_FSQRT_S",   24, IT_SLOW, tp_vec12(lambda r: e_fsqrt_s(r, 24))),

        # NEON FP32 .4S
        ("LAT_FADD_4S",  32, IT_MED,  rep(e_vfadd_4s(0, 0, 25), 32)),
        ("TP_FADD_4S",   24, IT_FAST, tp_vec12(lambda r: e_vfadd_4s(r, r, 25))),
        ("LAT_FMUL_4S",  32, IT_MED,  rep(e_vfmul_4s(0, 0, 24), 32)),
        ("TP_FMUL_4S",   24, IT_FAST, tp_vec12(lambda r: e_vfmul_4s(r, r, 24))),
        ("LAT_FMLA_4S_A",32, IT_MED,  rep(e_vfmla_4s(0, 24, 25), 32)),
        ("LAT_FMLA_4S_M",32, IT_MED,  rep(e_vfmla_4s(0, 0, 25), 32)),
        ("TP_FMLA_4S",   24, IT_FAST, tp_vec12(lambda r: e_vfmla_4s(r, 24, 25))),
        ("LAT_FMAXNM_4S",32, IT_MED,  rep(e_vfmaxnm_4s(0, 0, 24), 32)),
        ("TP_FMAXNM_4S", 24, IT_FAST, tp_vec12(lambda r: e_vfmaxnm_4s(r, r, 24))),
        ("LAT_FADDP_4S", 32, IT_MED,  rep(e_vfaddp_4s(0, 0, 25), 32)),
        ("TP_FADDP_4S",  24, IT_FAST, tp_vec12(lambda r: e_vfaddp_4s(r, r, 25))),
        ("LAT_FMAXV_4S", 32, IT_MED,  rep(e_vfmaxv_4s(0, 0), 32)),
        ("TP_FMAXV_4S",  24, IT_MED,  tp_vec12(lambda r: e_vfmaxv_4s(r, 24))),
        ("LAT_FDIV_4S",  16, IT_SLOW, rep(e_vfdiv_4s(0, 0, 24), 16)),
        ("TP_FDIV_4S",   24, IT_SLOW, tp_vec12(lambda r: e_vfdiv_4s(r, 24, 24))),
        ("LAT_FSQRT_4S", 16, IT_SLOW, rep(e_vfsqrt_4s(0, 0), 16)),
        ("TP_FSQRT_4S",  24, IT_SLOW, tp_vec12(lambda r: e_vfsqrt_4s(r, 24))),
        ("LAT_FRECPE_4S",32, IT_MED,  rep(e_vfrecpe_4s(0, 0), 32)),
        ("TP_FRECPE_4S", 24, IT_FAST, tp_vec12(lambda r: e_vfrecpe_4s(r, 24))),
        ("LAT_FRSQRTE_4S",32,IT_MED,  rep(e_vfrsqrte_4s(0, 0), 32)),
        ("TP_FRSQRTE_4S",24, IT_FAST, tp_vec12(lambda r: e_vfrsqrte_4s(r, 24))),
        ("LAT_FRECPS_4S",32, IT_MED,  rep(e_vfrecps_4s(0, 0, 24), 32)),
        ("TP_FRECPS_4S", 24, IT_FAST, tp_vec12(lambda r: e_vfrecps_4s(r, 24, 24))),
        ("LAT_FCVTZS_4S",32, IT_MED,  rep(e_vfcvtzs_4s(0, 0), 32)),
        ("TP_FCVTZS_4S", 24, IT_FAST, tp_vec12(lambda r: e_vfcvtzs_4s(r, 24))),
        ("LAT_SCVTF_4S", 32, IT_MED,  rep(e_vscvtf_4s(0, 0), 32)),
        ("TP_SCVTF_4S",  24, IT_FAST, tp_vec12(lambda r: e_vscvtf_4s(r, 24))),

        # NEON FP16 .8H & FHM (v26=1.0h, v25=0.0h)
        ("LAT_FADD_8H",  32, IT_MED,  rep(e_vfadd_8h(0, 0, 25), 32)),
        ("TP_FADD_8H",   24, IT_FAST, tp_vec12(lambda r: e_vfadd_8h(r, r, 25))),
        ("LAT_FMLA_8H",  32, IT_MED,  rep(e_vfmla_8h(0, 26, 25), 32)),
        ("TP_FMLA_8H",   24, IT_FAST, tp_vec12(lambda r: e_vfmla_8h(r, 26, 25))),
        ("LAT_FDIV_8H",  16, IT_SLOW, rep(e_vfdiv_8h(0, 0, 26), 16)),
        ("TP_FDIV_8H",   24, IT_SLOW, tp_vec12(lambda r: e_vfdiv_8h(r, 26, 26))),
        ("LAT_FSQRT_8H", 16, IT_SLOW, rep(e_vfsqrt_8h(0, 0), 16)),
        ("TP_FSQRT_8H",  24, IT_SLOW, tp_vec12(lambda r: e_vfsqrt_8h(r, 26))),
        ("LAT_FRECPE_8H",32, IT_MED,  rep(e_vfrecpe_8h(0, 0), 32)),
        ("TP_FRECPE_8H", 24, IT_FAST, tp_vec12(lambda r: e_vfrecpe_8h(r, 26))),
        ("LAT_FCVTN_4H", 32, IT_MED,  rep(e_vfcvtn_4h(0, 0), 32)),
        ("TP_FCVTN_4H",  24, IT_FAST, tp_vec12(lambda r: e_vfcvtn_4h(r, 24))),
        ("LAT_FCVTL_4S", 32, IT_MED,  rep(e_vfcvtl_4s(0, 0), 32)),
        ("TP_FCVTL_4S",  24, IT_FAST, tp_vec12(lambda r: e_vfcvtl_4s(r, 26))),
        ("LAT_FMLAL_4S", 32, IT_MED,  rep(e_vfmlal_4s(0, 26, 26), 32)),
        ("TP_FMLAL_4S",  24, IT_FAST, tp_vec12(lambda r: e_vfmlal_4s(r, 26, 26))),

        # DotProd / I8MM / BF16 / RDM / FCMA
        ("LAT_UDOT_4S",  32, IT_MED,  rep(e_udot_4s(0, 27, 27), 32)),
        ("TP_UDOT_4S",   24, IT_FAST, tp_vec12(lambda r: e_udot_4s(r, 27, 27))),
        ("LAT_USDOT_4S", 32, IT_MED,  rep(e_usdot_4s(0, 27, 27), 32)),
        ("TP_USDOT_4S",  24, IT_FAST, tp_vec12(lambda r: e_usdot_4s(r, 27, 27))),
        ("LAT_SMMLA_4S", 32, IT_MED,  rep(e_smmla_4s(0, 27, 27), 32)),
        ("TP_SMMLA_4S",  24, IT_FAST, tp_vec12(lambda r: e_smmla_4s(r, 27, 27))),
        ("LAT_BFDOT_4S", 32, IT_MED,  rep(e_bfdot_4s(0, 26, 26), 32)),
        ("TP_BFDOT_4S",  24, IT_FAST, tp_vec12(lambda r: e_bfdot_4s(r, 26, 26))),
        ("LAT_BFMMLA",   32, IT_MED,  rep(e_bfmmla_4s(0, 26, 26), 32)),
        ("TP_BFMMLA",    24, IT_FAST, tp_vec12(lambda r: e_bfmmla_4s(r, 26, 26))),
        ("LAT_SQRDMLAH", 32, IT_MED,  rep(e_sqrdmlah_8h(0, 27, 27), 32)),
        ("TP_SQRDMLAH",  24, IT_FAST, tp_vec12(lambda r: e_sqrdmlah_8h(r, 27, 27))),
        ("LAT_FCMLA_4S", 32, IT_MED,  rep(e_fcmla_4s(0, 24, 25), 32)),
        ("TP_FCMLA_4S",  24, IT_FAST, tp_vec12(lambda r: e_fcmla_4s(r, 24, 25))),

        # NEON Int / Permute / Xfer / Crypto
        ("LAT_URHADD",   32, IT_MED,  rep(e_vurhadd_16b(0, 0, 27), 32)),
        ("TP_URHADD",    24, IT_FAST, tp_vec12(lambda r: e_vurhadd_16b(r, r, 27))),
        ("LAT_CNT_16B",  32, IT_MED,  rep(e_vcnt_16b(0, 0), 32)),
        ("TP_CNT_16B",   24, IT_FAST, tp_vec12(lambda r: e_vcnt_16b(r, 27))),
        ("LAT_VMUL_4S",  32, IT_MED,  rep(e_vmul_4s(0, 0, 27), 32)),
        ("TP_VMUL_4S",   24, IT_FAST, tp_vec12(lambda r: e_vmul_4s(r, r, 27))),
        ("LAT_UMAXV_16B",32, IT_MED,  rep(e_vumaxv_16b(0, 0), 32)),
        ("TP_UMAXV_16B", 24, IT_MED,  tp_vec12(lambda r: e_vumaxv_16b(r, 27))),
        ("LAT_TBL1",     32, IT_MED,  rep(e_vtbl1(0, 28, 0), 32)),
        ("TP_TBL1",      24, IT_FAST, tp_vec12(lambda r: e_vtbl1(r, 28, 27))),
        ("LAT_TBL2",     32, IT_MED,  rep(e_vtbl2(0, 28, 0), 32)),
        ("TP_TBL2",      24, IT_FAST, tp_vec12(lambda r: e_vtbl2(r, 28, 27))),
        ("LAT_TBL3",     32, IT_MED,  rep(e_vtbl3(0, 28, 0), 32)),
        ("TP_TBL3",      24, IT_MED,  tp_vec12(lambda r: e_vtbl3(r, 28, 27))),
        ("LAT_TBL4",     32, IT_MED,  rep(e_vtbl4(0, 28, 0), 32)),
        ("TP_TBL4",      24, IT_MED,  tp_vec12(lambda r: e_vtbl4(r, 28, 27))),
        ("TP_EXT_16B",   24, IT_FAST, tp_vec12(lambda r: e_vext_16b(r, r, 27))),
        ("TP_ZIP1_16B",  24, IT_FAST, tp_vec12(lambda r: e_vzip1_16b(r, r, 27))),
        ("TP_UMOV_S",    32, IT_MED,  tp_gp8(lambda r: e_umov_s(r, 27))),
        ("TP_INS_S",     24, IT_MED,  tp_vec12(lambda r: e_ins_s(r, 9))),
        ("TP_DUP_4S",    24, IT_MED,  tp_vec12(lambda r: e_dup_4s(r, 9))),
        ("LAT_EOR3",     32, IT_MED,  rep(e_veor3(0, 0, 27, 28), 32)),
        ("TP_EOR3",      24, IT_FAST, tp_vec12(lambda r: e_veor3(r, r, 27, 28))),
        ("LAT_AESE_MC",  16, IT_MED,  [e_vaese(0, 27), e_vaesmc(0, 0)] * 16),
        ("TP_AESE_MC",   12, IT_FAST, [w for r in [0,1,2,3,4,5,6,7,16,17,18,19] for w in (e_vaese(r, 27), e_vaesmc(r, r))]),
        ("LAT_PMULL_8H", 32, IT_MED,  rep(e_vpmull_8h(0, 0, 27), 32)),
        ("TP_PMULL_8H",  24, IT_FAST, tp_vec12(lambda r: e_vpmull_8h(r, r, 27))),
        ("TP_PMULL_1Q",  24, IT_FAST, tp_vec12(lambda r: e_vpmull_1q(r, r, 27))),

        # L1d Load/Store/Struct/DC ZVA (128B!)
        ("TP_LDR_Q",     24, IT_FAST, [0x3DC00020 | ((i % 8) << 10) | r for _ in range(2) for i, r in enumerate([0,1,2,3,4,5,6,7,16,17,18,19])]),
        ("TP_STR_Q",     24, IT_FAST, [0x3D800020 | ((i % 8) << 10) | r for _ in range(2) for i, r in enumerate([0,1,2,3,4,5,6,7,16,17,18,19])]),
        ("TP_LD2_16B",   16, IT_MED,  [0x4C408020, 0x4C408022, 0x4C408024, 0x4C408026] * 4),
        ("TP_LD3_16B",   12, IT_MED,  [0x4C404020, 0x4C404023, 0x4C404026] * 4),
        ("TP_LD4_16B",   12, IT_MED,  [0x4C400020, 0x4C400024, 0x4C400030] * 4),
        ("TP_ST2_16B",   16, IT_MED,  [0x4C008020, 0x4C008022, 0x4C008024, 0x4C008026] * 4),
        ("TP_ST3_16B",   12, IT_MED,  [0x4C004020, 0x4C004023, 0x4C004026] * 4),
        ("TP_ST4_16B",   12, IT_MED,  [0x4C000020, 0x4C000024, 0x4C000030] * 4),
        ("TP_DCZVA_128", 16, IT_MED,  [0xD50B7421] * 16),  # 16x dc zva [x1] (128B each!)
    ]

    # 3. SME / SSVE 512-bit benchmarks (run inside SMSTART .. SMSTOP)
    sme_benches = [
        ("SME_SMSTART_STOP", 16, 20000, [E_SMSTART, E_SMSTOP] * 16, False),
        ("SME_SSVE_FMLA_S_LAT", 32, 100000, rep(e_sve_fmla_s(0, 0, 24), 32), True),
        ("SME_SSVE_FMLA_S_TP",  24, 150000, tp_vec12(lambda r: e_sve_fmla_s(r, 24, 25)), True),
        ("SME_SSVE_FMLA_H_TP",  24, 150000, tp_vec12(lambda r: e_sve_fmla_h(r, 26, 26)), True),
        ("SME_FMOPA_S_TP",      16, 150000, [e_fmopa_s(z, 24, 25) for _ in range(4) for z in range(4)], True),
        ("SME_FMOPA_HS_TP",     16, 150000, [e_fmopa_hs(z, 26, 26) for _ in range(4) for z in range(4)], True),
        ("SME_BFMOPA_S_TP",     16, 150000, [e_bfmopa_s(z, 26, 26) for _ in range(4) for z in range(4)], True),
        ("SME_SMOPA_I8_TP",     16, 150000, [e_smopa_s(z, 27, 27) for _ in range(4) for z in range(4)], True),
    ]

    # Register data strings (use 1.0 and 0.0 / -0.0-free 1.0000 so repeated FADD/FMUL/FMLA never overflow to INF!)
    db.add_bytes("const_f32", struct.pack("<4f", 1.0, 1.0, 1.0, 1.0), align=16)
    db.add_bytes("const_f32b", struct.pack("<4f", 0.0, 0.0, 0.0, 0.0), align=16)
    db.add_bytes("const_f16", struct.pack("<8H", 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00), align=16)
    db.add_bytes("const_f16b", struct.pack("<8H", 0, 0, 0, 0, 0, 0, 0, 0), align=16)
    db.add_bytes("const_u8",  bytes(range(16)), align=16)
    db.add_bytes("const_rcp_in", struct.pack("<4f", 1.375, 2.7182818, 3.1415926, 7.654321), align=16)

    db.add_cstr("s_hdr_sys", "=== SYSREG ===\n")
    db.add_cstr("s_hdr_ext", "=== EXTENSIONS ===\n")
    db.add_cstr("s_hdr_p",   "=== PCORE ===\n")
    db.add_cstr("s_hdr_e",   "=== ECORE ===\n")
    db.add_cstr("s_hdr_sme", "=== SME_SCALE ===\n")
    db.add_cstr("s_eq",      "=")
    db.add_cstr("s_sp",      " ")
    db.add_cstr("s_nl",      "\n")
    db.add_cstr("s_cntfrq",  "CNTFRQ_EL0=")
    db.add_cstr("s_dczid",   "DCZID_EL0=")
    db.add_cstr("s_fpcr0",   "FPCR_ORIG=")
    db.add_cstr("s_fpcr1",   "FPCR_WR=")
    db.add_cstr("s_rcp0_0",  "FRECPE_AH0_0NR=")
    db.add_cstr("s_rcp1_0",  "FRECPE_AH0_1NR=")
    db.add_cstr("s_rcp0_1",  "FRECPE_AH1_0NR=")
    db.add_cstr("s_rcp1_1",  "FRECPE_AH1_1NR=")
    db.add_cstr("s_rsq0_0",  "FRSQRTE_AH0_0NR=")
    db.add_cstr("s_rsq1_0",  "FRSQRTE_AH0_1NR=")
    db.add_cstr("s_rsq0_1",  "FRSQRTE_AH1_0NR=")
    db.add_cstr("s_rsq1_1",  "FRSQRTE_AH1_1NR=")
    db.add_cstr("s_ok",      "OK")
    db.add_cstr("s_trap",    "TRAP")
    db.add_cstr("s_sme1p",   "SME_FMOPA_1P")
    db.add_cstr("s_sme2p",   "SME_FMOPA_2P")
    db.add_cstr("s_sme4p",   "SME_FMOPA_4P")
    db.add_cstr("s_sme1e",   "SME_FMOPA_1E")

    for name, _ in ext_probes:
        db.add_cstr("sn_" + name, name)
    for name, _, _, _ in benches:
        db.add_cstr("sb_" + name, name)
    for name, _, _, _, _ in sme_benches:
        db.add_cstr("sb_" + name, name)

    db.freeze_data_and_start_bss()
    db.add_bss("g_scratch", 4096, align=128)
    db.add_bss("g_pbuf", 64, align=16)
    db.add_bss("g_tids", 64, align=16)
    db.add_bss("g_barrier", 128, align=128)
    db.add_bss("g_sme_ns", 64, align=16)

    a = Asm(TEXT_VMADDR + TEXT_OFF)

    # -------------------------------------------------------------------------
    # Helper: write_cstr(x0 = cstr)
    # -------------------------------------------------------------------------
    a.label("write_cstr")
    a.stp_pre(29, 30, 31, -16)
    a.mov(1, 0)
    a.movz(2, 0)
    a.label("wcs_lp")
    a.ldrb_u(3, 1, 0)
    a.cbz(3, "wcs_go", w=True)
    a.add_imm(1, 1, 1); a.add_imm(2, 2, 1)
    a.b("wcs_lp")
    a.label("wcs_go")
    a.mov(1, 0)
    a.movz(0, 1)
    a.call_got("write")
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # Helper: write_u64(x0 = val) -> prints decimal uint64
    # -------------------------------------------------------------------------
    a.label("write_u64")
    a.stp_pre(29, 30, 31, -16)
    a.lea(1, "g_pbuf")
    a.add_imm(1, 1, 40)
    a.mov(2, 1)
    a.movz(3, 10)
    a.cbnz(0, "wu_lp")
    a.sub_imm(1, 1, 1); a.movz(4, ord('0'), w=True); a.strb_u(4, 1, 0); a.b("wu_go")
    a.label("wu_lp")
    a.cbz(0, "wu_go")
    a.udiv(4, 0, 3)
    a.msub(5, 4, 3, 0)
    a.add_imm(5, 5, ord('0'), w=True)
    a.sub_imm(1, 1, 1); a.strb_u(5, 1, 0)
    a.mov(0, 4)
    a.b("wu_lp")
    a.label("wu_go")
    a.sub_reg(2, 2, 1)
    a.movz(0, 1)
    a.call_got("write")
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # Helper: write_hex64(x0 = val) -> prints 0x<16 hex digits>
    # -------------------------------------------------------------------------
    a.label("write_hex64")
    a.stp_pre(29, 30, 31, -16)
    a.lea(1, "g_pbuf")
    a.movz(2, ord('0'), w=True); a.strb_u(2, 1, 0)
    a.movz(2, ord('x'), w=True); a.strb_u(2, 1, 1)
    a.add_imm(2, 1, 2)
    a.movz(3, 16)
    a.label("wh_lp")
    a.lsr_imm(4, 0, 60)
    a.lsl_imm(0, 0, 4)
    a.cmp_imm(4, 10, w=True)
    a.add_imm(5, 4, ord('0'), w=True)
    a.add_imm(6, 4, ord('a') - 10, w=True)
    a.csel(4, 5, 6, 3, w=True)
    a.strb_u(4, 2, 0); a.add_imm(2, 2, 1)
    a.sub_imm(3, 3, 1); a.cbnz(3, "wh_lp")
    a.movz(0, 1); a.movz(2, 18)
    a.call_got("write")
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # Helper: init_vec_regs() — initializes v0..v31 with safe finite values
    # -------------------------------------------------------------------------
    a.label("init_vec_regs")
    a.lea(8, "const_f32")
    a.ldr_q(24, 8, 0)
    a.lea(8, "const_f32b")
    a.ldr_q(25, 8, 0)
    a.lea(8, "const_f16")
    a.ldr_q(26, 8, 0)
    a.lea(8, "const_u8")
    a.ldr_q(27, 8, 0)
    for r in [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]:
        a.emit(0x4EA01C00 | (24 << 16) | (24 << 5) | r)  # mov vr.16b, v24.16b
    for r in [28,29,30,31]:
        a.emit(0x4EA01C00 | (27 << 16) | (27 << 5) | r)
    a.ret()

    # -------------------------------------------------------------------------
    # Helper: run_timed_bench(x0=fn, x1=iters, x2=name_cstr, x3=ops_per_iter)
    # Runs fn 4 times, keeps MIN elapsed ns, prints "<name> <iters> <ops> <min_ns>\n"
    # -------------------------------------------------------------------------
    a.label("run_timed_bench")
    a.stp_pre(29, 30, 31, -16)
    a.stp_pre(19, 20, 31, -16)
    a.stp_pre(21, 22, 31, -16)
    a.stp_pre(23, 24, 31, -16)
    a.stp_pre(25, 26, 31, -16)
    a.mov(19, 0)  # fn
    a.mov(20, 1)  # iters
    a.mov(21, 2)  # name_cstr
    a.mov(22, 3)  # ops_per_iter
    a.movn(23, 0) # best_ns = UINT64_MAX
    a.movz(24, 4) # 4 reps

    a.label("rtb_rep")
    a.movz(0, CLOCK_UPTIME_RAW, w=True)
    a.call_got("clock_gettime_nsec_np")
    a.mov(25, 0)
    a.mov(0, 20)  # x0 = iters
    a.blr(19)
    a.movz(0, CLOCK_UPTIME_RAW, w=True)
    a.call_got("clock_gettime_nsec_np")
    a.sub_reg(0, 0, 25)
    a.cmp_reg(0, 23)
    a.csel(23, 0, 23, 3) # lo -> min
    a.sub_imm(24, 24, 1); a.cbnz(24, "rtb_rep")

    a.mov(0, 21); a.bl("write_cstr")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov(0, 20); a.bl("write_u64")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov(0, 22); a.bl("write_u64")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov(0, 23); a.bl("write_u64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    a.ldp_post(25, 26, 31, 16)
    a.ldp_post(23, 24, 31, 16)
    a.ldp_post(21, 22, 31, 16)
    a.ldp_post(19, 20, 31, 16)
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # Emit each benchmark kernel function: fn(x0 = iters)
    # -------------------------------------------------------------------------
    def emit_bench_fn(name, words, is_sme=False, wrap_sm=False):
        a.align(16)
        a.label("bfn_" + name)
        a.stp_pre(29, 30, 31, -16)
        a.sub_imm(31, 31, 64)
        a.stp_d(8, 9, 31, 0); a.stp_d(10, 11, 31, 16)
        a.stp_d(12, 13, 31, 32); a.stp_d(14, 15, 31, 48)
        a.mov(7, 0) # save iters across init_vec_regs (which uses x8)
        a.bl("init_vec_regs")
        a.mov(0, 7)
        a.lea(1, "g_scratch")
        a.mov_imm64(2, 0x9E3779B97F4A7C15)
        a.mov_imm64(3, 0x00000000000F4243)
        for i, r in enumerate(range(9, 17)):
            a.mov_imm64(r, 999983 + i * 17)
        if wrap_sm:
            a.emit(E_SMSTART)
            a.emit(E_PTRUE_B)  # works for .b/.h/.s!
            # Actually set p0 for .s/.h/.b appropriately
            if "_H_" in name or "_HS_" in name or "BFMOPA" in name:
                a.emit(E_PTRUE_H)
            elif "_I8_" in name:
                a.emit(E_PTRUE_B)
            else:
                a.emit(E_PTRUE_S)
        a.align(16)
        a.label("blp_" + name)
        for w in words:
            a.emit(w)
        a.sub_imm(0, 0, 1, s=True)
        a.bcc("ne", "blp_" + name)
        if wrap_sm:
            a.emit(E_SMSTOP)
        a.ldp_d(14, 15, 31, 48); a.ldp_d(12, 13, 31, 32)
        a.ldp_d(10, 11, 31, 16); a.ldp_d(8, 9, 31, 0)
        a.add_imm(31, 31, 64)
        a.ldp_post(29, 30, 31, 16)
        a.ret()

    for name, ops, iters, words in benches:
        emit_bench_fn(name, words, False, False)
    for name, ops, iters, words, wrap_sm in sme_benches:
        emit_bench_fn(name, words, True, wrap_sm)

    # -------------------------------------------------------------------------
    # Emit fork()-guarded extension probes
    # -------------------------------------------------------------------------
    for name, words in ext_probes:
        a.align(16)
        a.label("pfn_" + name)
        a.stp_pre(29, 30, 31, -16)
        a.bl("init_vec_regs")
        a.lea(1, "g_scratch")
        a.adr(2, "pfn_" + name)  # valid code address for ic ivau
        a.movz(0, 0)
        for w in words:
            a.emit(w)
        a.ldp_post(29, 30, 31, 16)
        a.ret()

    # -------------------------------------------------------------------------
    # run_suite_thread(x0 = qos_class) — runs full ISA matrix on P-core or E-core!
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("run_suite_thread")
    a.stp_pre(29, 30, 31, -16)
    a.stp_pre(19, 20, 31, -16)
    a.mov(19, 0) # qos_class
    # pthread_set_qos_class_self_np(qos, 0); if qos == QOS_BACKGROUND, pin strictly to E-core via PRIO_DARWIN_BG!
    a.movz(1, 0, w=True)
    a.call_got("pthread_set_qos_class_self_np")
    a.cmp_imm(19, QOS_BACKGROUND); a.bcc("ne", "rst_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True)
    a.call_got("setpriority")
    a.label("rst_nobg")
    a.movz(0, 5000, w=True)
    a.call_got("usleep")

    # Warmup ~5ms to ramp clock
    a.mov_imm64(0, 300000)
    a.bl("bfn_CAL_EOR")

    for name, ops, iters, _ in benches:
        a.adr(0, "bfn_" + name)
        a.mov_imm64(1, iters)
        a.lea(2, "sb_" + name)
        a.mov_imm64(3, ops)
        a.bl("run_timed_bench")

    for name, ops, iters, _, _ in sme_benches:
        a.adr(0, "bfn_" + name)
        a.mov_imm64(1, iters)
        a.lea(2, "sb_" + name)
        a.mov_imm64(3, ops)
        a.bl("run_timed_bench")

    a.movz(0, 0)
    a.ldp_post(19, 20, 31, 16)
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # sme_scale_worker(x0 = arg: (qos << 32) | nthreads)
    # Syncs on g_barrier, then runs 300,000 * 16 FMOPA.S ops and stores elapsed ns
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("sme_scale_worker")
    a.stp_pre(29, 30, 31, -16)
    a.stp_pre(19, 20, 31, -16)
    a.mov(19, 0)
    a.lsr_imm(0, 19, 32)
    a.movz(1, 0, w=True)
    a.call_got("pthread_set_qos_class_self_np")
    a.lsr_imm(0, 19, 32)
    a.cmp_imm(0, QOS_BACKGROUND); a.bcc("ne", "ssw_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True)
    a.call_got("setpriority")
    a.label("ssw_nobg")
    a.movz(0, 3000, w=True)
    a.call_got("usleep")
    # Atomic barrier arrival: ldaddal w1, w2, [g_barrier]
    a.lea(2, "g_barrier")
    a.movz(1, 1, w=True)
    a.emit(0xB8E10043)  # ldaddal w1, w3, [x2]
    a.and_reg(20, 19, 19)
    a.movz(4, 0xFF, w=True); a.and_reg(20, 19, 4, w=True) # w20 = nthreads
    a.label("ssw_wait")
    a.emit(0x88DFFC43)  # ldar w3, [x2]
    a.cmp_reg(3, 20, w=True)
    a.bcc("lo", "ssw_wait")

    a.movz(0, CLOCK_UPTIME_RAW, w=True)
    a.call_got("clock_gettime_nsec_np")
    a.mov(20, 0)
    a.mov_imm64(0, 300000)
    a.bl("bfn_SME_FMOPA_S_TP")
    a.movz(0, CLOCK_UPTIME_RAW, w=True)
    a.call_got("clock_gettime_nsec_np")
    a.sub_reg(0, 0, 20)
    # Record max elapsed ns at g_sme_ns (simple atomic CAS max or store)
    a.lea(2, "g_sme_ns")
    a.str_u(0, 2, 0)
    a.movz(0, 0)
    a.ldp_post(19, 20, 31, 16)
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # run_sme_scale(x0 = nthreads, x1 = qos, x2 = label_cstr)
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("run_sme_scale")
    a.stp_pre(29, 30, 31, -16)
    a.stp_pre(19, 20, 31, -16)
    a.stp_pre(21, 22, 31, -16)
    a.mov(19, 0) # nthreads
    a.mov(20, 1) # qos
    a.mov(21, 2) # label
    a.lea(3, "g_barrier"); a.str_u(31, 3, 0, w=True)
    a.lsl_imm(22, 20, 32); a.orr_reg(22, 22, 19)

    a.movz(20, 0) # i = 0
    a.label("rss_sp")
    a.cmp_reg(20, 19); a.bcc("hs", "rss_jn")
    a.lea(0, "g_tids"); a.add_reg(0, 0, 20); # fix stride 8!
    # compute &g_tids[i]
    a.lea(0, "g_tids"); a.lsl_imm(4, 20, 3); a.add_reg(0, 0, 4)
    a.movz(1, 0)
    a.adr(2, "sme_scale_worker")
    a.mov(3, 22)
    a.call_got("pthread_create")
    a.add_imm(20, 20, 1); a.b("rss_sp")

    a.label("rss_jn")
    a.movz(20, 0)
    a.label("rss_jlp")
    a.cmp_reg(20, 19); a.bcc("hs", "rss_pr")
    a.lea(4, "g_tids"); a.lsl_imm(5, 20, 3); a.add_reg(4, 4, 5)
    a.ldr_u(0, 4, 0)
    a.movz(1, 0)
    a.call_got("pthread_join")
    a.add_imm(20, 20, 1); a.b("rss_jlp")

    a.label("rss_pr")
    a.mov(0, 21); a.bl("write_cstr")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov_imm64(0, 300000); a.bl("write_u64")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.movz(0, 16); a.bl("write_u64")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.lea(4, "g_sme_ns"); a.ldr_u(0, 4, 0); a.bl("write_u64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    a.ldp_post(21, 22, 31, 16)
    a.ldp_post(19, 20, 31, 16)
    a.ldp_post(29, 30, 31, 16)
    a.ret()

    # =========================================================================
    # MAIN ENTRY POINT
    # =========================================================================
    a.align(16)
    a.label("main_entry")
    a.stp_pre(29, 30, 31, -16)
    a.stp_pre(19, 20, 31, -16)
    a.stp_pre(21, 22, 31, -16)

    # --- 1. SYSREG + FPCR + FRECPE/FRSQRTE precision ---
    a.lea(0, "s_hdr_sys"); a.bl("write_cstr")

    a.lea(0, "s_cntfrq"); a.bl("write_cstr")
    a.emit(0xD53BE000) # mrs x0, cntfrq_el0
    a.bl("write_u64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    a.lea(0, "s_dczid"); a.bl("write_cstr")
    a.emit(0xD53B00E0) # mrs x0, dczid_el0
    a.bl("write_hex64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    # Test FPCR writable bits
    a.emit(0xD53B4413) # mrs x19, fpcr
    a.lea(0, "s_fpcr0"); a.bl("write_cstr")
    a.mov(0, 19); a.bl("write_hex64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    a.mov_imm64(0, 0x03080007) # DN|FZ|FZ16|NEP|AH|FIZ
    a.orr_reg(0, 0, 19)
    a.emit(0xD51B4400) # msr fpcr, x0
    a.emit(0xD53B4414) # mrs x20, fpcr
    a.emit(0xD51B4413) # msr fpcr, x19 (restore)
    a.lea(0, "s_fpcr1"); a.bl("write_cstr")
    a.mov(0, 20); a.bl("write_hex64")
    a.lea(0, "s_nl"); a.bl("write_cstr")

    # Test FRECPE & FRSQRTE on 1.375f (hex IEEE754 bits printed for AH=0 and AH=1!)
    def emit_rcp_test(ah_bit, lbl_rcp0, lbl_rcp1, lbl_rsq0, lbl_rsq1):
        if ah_bit:
            a.movz(0, 2); a.orr_reg(0, 19, 0); a.emit(0xD51B4400)
        else:
            a.mov(0, 19); a.emit(0xD51B4400)
        a.lea(8, "const_rcp_in"); a.ldr_q(0, 8, 0)
        # 0-NR FRECPE: v1 = frecpe(v0)
        a.emit(e_vfrecpe_4s(1, 0))
        a.emit(0x0E043C00 | (1 << 5) | 21) # umov w21, v1.s[0]
        # 1-NR FRECPE: v2 = frecps(v0, v1); v2 = fmul(v1, v2)
        a.emit(e_vfrecps_4s(2, 0, 1))
        a.emit(e_vfmul_4s(2, 1, 2))
        a.emit(0x0E043C00 | (2 << 5) | 22) # umov w22, v2.s[0]
        a.lea(0, lbl_rcp0); a.bl("write_cstr"); a.mov(0, 21); a.bl("write_hex64"); a.lea(0, "s_nl"); a.bl("write_cstr")
        a.lea(0, lbl_rcp1); a.bl("write_cstr"); a.mov(0, 22); a.bl("write_hex64"); a.lea(0, "s_nl"); a.bl("write_cstr")
        # 0-NR & 1-NR FRSQRTE:
        a.lea(8, "const_rcp_in"); a.ldr_q(0, 8, 0)
        a.emit(e_vfrsqrte_4s(1, 0))
        a.emit(0x0E043C00 | (1 << 5) | 21)
        a.emit(e_vfmul_4s(2, 1, 1))
        a.emit(e_vfrsqrts_4s(2, 0, 2))
        a.emit(e_vfmul_4s(2, 1, 2))
        a.emit(0x0E043C00 | (2 << 5) | 22)
        a.lea(0, lbl_rsq0); a.bl("write_cstr"); a.mov(0, 21); a.bl("write_hex64"); a.lea(0, "s_nl"); a.bl("write_cstr")
        a.lea(0, lbl_rsq1); a.bl("write_cstr"); a.mov(0, 22); a.bl("write_hex64"); a.lea(0, "s_nl"); a.bl("write_cstr")
        a.mov(0, 19); a.emit(0xD51B4400)

    emit_rcp_test(0, "s_rcp0_0", "s_rcp1_0", "s_rsq0_0", "s_rsq1_0")
    emit_rcp_test(1, "s_rcp0_1", "s_rcp1_1", "s_rsq0_1", "s_rsq1_1")

    # --- 2. Fork-guarded Extension Probes ---
    a.lea(0, "s_hdr_ext"); a.bl("write_cstr")
    for name, _ in ext_probes:
        a.call_got("fork")
        a.cbnz(0, "ext_par_" + name, w=True)
        # Child: run probe and _exit(0)
        a.bl("pfn_" + name)
        a.movz(0, 0, w=True)
        a.call_got("_exit")
        # Parent: waitpid(pid, &g_pbuf, 0)
        a.label("ext_par_" + name)
        a.lea(1, "g_pbuf")
        a.movz(2, 0, w=True)
        a.call_got("waitpid")
        a.lea(0, "sn_" + name); a.bl("write_cstr")
        a.lea(0, "s_eq"); a.bl("write_cstr")
        a.lea(1, "g_pbuf"); a.ldr_u(2, 1, 0, w=True)
        a.cbnz(2, "ext_tr_" + name, w=True)
        a.lea(0, "s_ok"); a.bl("write_cstr"); a.b("ext_nl_" + name)
        a.label("ext_tr_" + name)
        a.lea(0, "s_trap"); a.bl("write_cstr")
        a.label("ext_nl_" + name)
        a.lea(0, "s_nl"); a.bl("write_cstr")

    # --- 3. P-Core Suite (dedicated thread with QOS_CLASS_USER_INTERACTIVE) ---
    a.lea(0, "s_hdr_p"); a.bl("write_cstr")
    a.lea(0, "g_tids"); a.movz(1, 0); a.adr(2, "run_suite_thread"); a.movz(3, QOS_USER_INTERACTIVE)
    a.call_got("pthread_create")
    a.lea(1, "g_tids"); a.ldr_u(0, 1, 0); a.movz(1, 0)
    a.call_got("pthread_join")

    # --- 4. E-Core Suite (dedicated thread with QOS_CLASS_BACKGROUND) ---
    a.lea(0, "s_hdr_e"); a.bl("write_cstr")
    a.lea(0, "g_tids"); a.movz(1, 0); a.adr(2, "run_suite_thread"); a.movz(3, QOS_BACKGROUND)
    a.call_got("pthread_create")
    a.lea(1, "g_tids"); a.ldr_u(0, 1, 0); a.movz(1, 0)
    a.call_got("pthread_join")

    # --- 5. Multi-Core SME Scaling (1P vs 2P vs 4P vs 1E) ---
    a.lea(0, "s_hdr_sme"); a.bl("write_cstr")
    a.movz(0, 1); a.movz(1, QOS_USER_INTERACTIVE); a.lea(2, "s_sme1p"); a.bl("run_sme_scale")
    a.movz(0, 2); a.movz(1, QOS_USER_INTERACTIVE); a.lea(2, "s_sme2p"); a.bl("run_sme_scale")
    a.movz(0, 4); a.movz(1, QOS_USER_INTERACTIVE); a.lea(2, "s_sme4p"); a.bl("run_sme_scale")
    a.movz(0, 1); a.movz(1, QOS_BACKGROUND);       a.lea(2, "s_sme1e"); a.bl("run_sme_scale")

    a.movz(0, 0, w=True)
    a.call_got("exit")

    text_bytes = a.assemble(db)
    assert align_up(TEXT_OFF + len(text_bytes), PAGE_SIZE) <= TEXT_SEG_PAGES * PAGE_SIZE, (
        f"text too big ({len(text_bytes)} B), bump TEXT_SEG_PAGES!"
    )
    # Pad text_bytes so __TEXT segment matches TEXT_SEG_PAGES exactly
    need_text = TEXT_SEG_PAGES * PAGE_SIZE - TEXT_OFF
    text_bytes = text_bytes + b"\x00" * (need_text - len(text_bytes))

    entry_off = a.labels["main_entry"] - TEXT_VMADDR
    macho = emit_macho_binary(text_bytes, TEXT_OFF, entry_off, db, ident="m4_isa_probe")

    os.makedirs(BUILD_DIR, exist_ok=True)
    out_path = os.path.join(BUILD_DIR, "m4_isa_probe")
    with open(out_path, "wb") as f:
        f.write(macho)
    os.chmod(out_path, 0o755)
    print(f"Emitted Apple M4 ISA probe: {out_path} ({len(macho):,} bytes, code={a.pc - (TEXT_VMADDR + TEXT_OFF):,} B)")


if __name__ == "__main__":
    build_isa_probe()
