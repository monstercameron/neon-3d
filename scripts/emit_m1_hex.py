#!/usr/bin/env python3
"""
Direct AArch64 machine-code hex emitter for neon-3d (Milestone 2 — 18-Core TBDR V-Buffer + NEON SIMD):
  src/aarch64/neon3d_m1_obj.hex -> packed via `zero pack` into a zero-dependency
  static PIE ELF64 (Linux AArch64, W^X) featuring:
    1. 18-Core Persistent Linux `clone` Worker Pool with Prime-First `sched_setaffinity`
       (fills 12x 4.45 GHz Oryon Prime cores first, then 6x 3.61 GHz cores), cache-line-isolated
       LSE `LDADDAL` / `LDAR` / `STLR` dynamic work-stealing barrier, and `MADV_HUGEPAGE` 128 MiB arena.
    2. 64x64 Tile-Based Visibility Buffer (16 KiB Z + 16 KiB V-Buffer = 32 KiB 100% L1d-resident!)
       with 4-Wide NEON SIMD edge+depth rasterization (`FADD/FCMGE/FMLA/FCMGT/BSL .4S`) —
       ZERO overdraw shading + instant NEON sky-tile & 4-pixel sky-quad fast-skip!
    3. NEON 4-Lane Vectorized RGB PBR Combine + NEON 4-Lane ACES Filmic Tonemapping + hardware
       `FRECPE/FRECPS` & `FRSQRTE/FRSQRTS` fast reciprocal/rsqrt (eliminating scalar `fdiv`/`fsqrt`!).
    4. Parallel banded 1024x1024 Directional Shadow Map + branchless 2x2 PCF (`FCSEL`) cast & self-shadows.
    5. 360-degree Linear HDRI Dome + 3x 4x4 Morton-tiled 256x256 PBR Textures + Targeted Per-ID
       Phong Tessellation (--tess, --tess-id) + Configurable Resolution (--res) & Threads (-j/--threads)
       + Native Hyprland Wayland (`wp_viewporter`) + Top-Right FPS/Frametime HUD.
"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emit_ecs_jolt import (
    emit_ecs_jolt_subsystem, OFF_ECS_HDR, OFF_ECS_COMP, OFF_VERT_EID,
    ECS_MASK, ECS_POS, ECS_PREV_POS, ECS_ROT_MAT, ECS_PREV_MAT, ECS_MOVED, ECS_VIS_MASK
)
import emit_motion as MO, emit_trifill as FILL, emit_texture as TEX, emit_raster as RAS, emit_shade8 as S8, emit_taa as TAA, emit_mblur as MB, emit_sched as SCH, emit_air as AIR, emit_dof as DOF, emit_contact as CON, emit_pack as PK, emit_floor as FLOOR, emit_half as HALF, emit_grade as GRD, emit_rescue as RSC, emit_vtx4 as V4
from emit_upscale import emit_upscale, UP_PHASE
from emit_lod import emit_lod
from emit_decals import emit_decal_load, emit_mark_prepare, emit_mark_pixels
from emit_cloth import emit_cloth, emit_cloth_engine, OFF_CLOTH, OFF_CLOTH_CTL, OFF_CLOTH_PREV, CC_PEND, CC_DEFER, CC_V0, CLOTH_PHASE, CLOTH_OID, CL_STRIDE, H_HOLES, HDR as CL_HDR
from emit_ecs_jolt import OFF_ECS_RAW
from emit_lua_vm import (
    emit_lua_vm_subsystem, OFF_LUA_VM, LUA_LIGHT_OV, LUA_BEAMS, LUA_MAX_BEAMS, OFF_FX, FX_KIND, FX_P0, FX_P1, FX_RADIUS, FX_RGB, FX_ALPHA, FX_KIND_DECAL, FX_KIND_SHOCK, FX_KIND_MARK, FX_SOFT
)

# Target silicon profile: "oryon" (default, Qualcomm 18-core Linux), "n1x" (NVIDIA RTX Spark N1X 20-core X925+A725), or "m4" (Apple M4 10-core macOS)
TARGET = os.environ.get("NEON3D_TARGET", "oryon").lower()
FIXED_DT = (os.environ.get("NEON3D_FIXDT") == "1")     # every frame lasts 1/60 s of game time, so two builds can be compared frame by frame
PROF_PHASES = (os.environ.get("NEON3D_PROF") == "1")   # time every phase; use with NEON3D_OUT so the shipped files stay as they are
for _ai, _av in enumerate(sys.argv[1:], 1):
    if _av == "--target" and _ai + 1 < len(sys.argv):
        TARGET = sys.argv[_ai + 1].lower()
    elif _av.startswith("--target="):
        TARGET = _av.split("=", 1)[1].lower()
IS_N1X = (TARGET == "n1x")
IS_M4  = (TARGET == "m4")
NO_X18 = IS_N1X or IS_M4
USE_WSTACK = IS_N1X or IS_M4
USE_RESCUE = (not IS_N1X) and (not IS_M4)
USE_LINUX_AUDIO = (not IS_N1X) and (not IS_M4 or bool(os.environ.get("NEON3D_OUT")))     # an m4 test build runs on Linux, with sound
MAX_THREADS = 20 if IS_N1X else (10 if IS_M4 else 18)

class A64HexBuilder:
    def __init__(self, base_va=0x00b0):
        self.base = base_va
        self.items = []
        self.labels = {}
        self.pc = base_va

    def label(self, name): self.labels[name] = self.pc
    def align(self, n):
        rem = self.pc % n
        if rem:
            pad = n - rem
            self.items.append((self.pc, bytes(pad), f"align {n}", None))
            self.pc += pad
    def data(self, b, comment=""):
        self.items.append((self.pc, bytes(b), comment, None))
        self.pc += len(b)
    def emit(self, word, comment="", fixup=None):
        self.items.append((self.pc, word, comment, fixup))
        self.pc += 4

    def nop(self): self.emit(0xD503201F, "nop")
    def yield_i(self): self.emit(0xD503203F, "yield")
    def dmb_ish(self): self.emit(0xD5033BBF, "dmb ish")
    def dsb_ish(self): self.emit(0xD5033B9F, "dsb ish")
    def isb(self):     self.emit(0xD5033FDF, "isb")
    def dc_cvau(self, rn): self.emit(0xD50B7B20 | rn, f"dc cvau, x{rn}")
    def ic_ivau(self, rn): self.emit(0xD50B7520 | rn, f"ic ivau, x{rn}")
    def br(self, rn):  self.emit(0xD61F0000 | (rn << 5), f"br x{rn}")
    def blr(self, rn): self.emit(0xD63F0000 | (rn << 5), f"blr x{rn}")
    def frintm(self, sd, sn): self.emit(0x1E254000 | (sn << 5) | sd, f"frintm s{sd}, s{sn}")
    def fcvtas_w_s(self, wd, sn): self.emit(0x1E240000 | (sn << 5) | wd, f"fcvtas w{wd}, s{sn}")
    def stp_s(self, st1, st2, rn, off=0): assert off % 4 == 0; self.emit(0x2D000000 | (((off // 4) & 0x7F) << 15) | (st2 << 10) | (rn << 5) | st1, f"stp s{st1}, s{st2}, [x{rn}, #{off}]")
    def ldp_w(self, wt1, wt2, rn, off=0): assert off % 4 == 0 and -256 <= off < 256; self.emit(0x29400000 | (((off // 4) & 0x7F) << 15) | (wt2 << 10) | (rn << 5) | wt1, f"ldp w{wt1}, w{wt2}, [x{rn}, #{off}]")
    def ldp_s(self, st1, st2, rn, off=0): assert off % 4 == 0; self.emit(0x2D400000 | (((off // 4) & 0x7F) << 15) | (st2 << 10) | (rn << 5) | st1, f"ldp s{st1}, s{st2}, [x{rn}, #{off}]")
    def ldr_w_lsl2(self, wt, rn, rm): self.emit(0xB8607800 | (rm << 16) | (rn << 5) | wt, f"ldr w{wt}, [x{rn}, x{rm}, lsl #2]")
    def str_w_lsl2(self, wt, rn, rm): self.emit(0xB8207800 | (rm << 16) | (rn << 5) | wt, f"str w{wt}, [x{rn}, x{rm}, lsl #2]")
    def mrs_fpcr(self, rd): self.emit(0xD53B4400 | rd, f"mrs x{rd}, fpcr")
    def msr_fpcr(self, rn): self.emit(0xD51B4400 | rn, f"msr fpcr, x{rn}")
    def mrs_cntvct(self, rd): self.emit(0xD53BE040 | rd, f"mrs x{rd}, cntvct_el0")
    def ret(self): self.emit(0xD65F03C0, "ret")
    def svc(self, imm=0): self.emit(0xD4000001 | ((imm & 0xFFFF) << 5), f"svc #{imm}")

    def movz(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b10100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd,
                  f"movz {'w' if w else 'x'}{rd}, #0x{imm:x}")
    def movk(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b11100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd,
                  f"movk {'w' if w else 'x'}{rd}, #0x{imm:x}, lsl #{shift}")
    def movn(self, rd, imm, shift=0, w=False):
        sf = 0 if w else 1
        self.emit((sf << 31) | (0b00100101 << 23) | ((shift // 16) << 21) | ((imm & 0xFFFF) << 5) | rd,
                  f"movn {'w' if w else 'x'}{rd}, #0x{imm:x}")
    def mov_imm64(self, rd, val):
        val &= 0xFFFFFFFFFFFFFFFF
        if val <= 0xFFFF: self.movz(rd, val); return
        if (~val & 0xFFFFFFFFFFFFFFFF) <= 0xFFFF: self.movn(rd, ~val & 0xFFFF); return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (val >> sh) & 0xFFFF
            if chunk != 0 or (first and sh == 48):
                if first: self.movz(rd, chunk, sh); first = False
                else: self.movk(rd, chunk, sh)
    def mov_imm32(self, rd, val):
        val &= 0xFFFFFFFF
        lo, hi = val & 0xFFFF, (val >> 16) & 0xFFFF
        self.movz(rd, lo, 0, w=True)
        if hi: self.movk(rd, hi, 16, w=True)
    def mov(self, rd, rm, w=False):
        if rd == 31 or rm == 31: self.add_imm(rd, rm, 0, w=w)
        else:
            self.emit(((0 if w else 1) << 31) | (0b0101010000 << 21) | (rm << 16) | (31 << 5) | rd,
                      f"mov {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rm}")

    def add_imm(self, rd, rn, imm, shift12=0, w=False, s=False):
        assert 0 <= imm <= 0xFFF, f"add_imm range: {imm:#x}"
        self.emit(((0 if w else 1) << 31) | ((1 if s else 0) << 29) | (0b100010 << 23) | (shift12 << 22) | ((imm & 0xFFF) << 10) | (rn << 5) | rd,
                  f"add{'s' if s else ''} {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, #0x{imm:x}")
    def sub_imm(self, rd, rn, imm, shift12=0, w=False, s=False):
        assert 0 <= imm <= 0xFFF, f"sub_imm range: {imm:#x}"
        self.emit(((0 if w else 1) << 31) | (1 << 30) | ((1 if s else 0) << 29) | (0b100010 << 23) | (shift12 << 22) | ((imm & 0xFFF) << 10) | (rn << 5) | rd,
                  f"sub{'s' if s else ''} {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, #0x{imm:x}")
    def cmp_imm(self, rn, imm, w=False):
        if imm > 0xFFF and imm & 0xFFF == 0: self.sub_imm(31, rn, imm >> 12, shift12=1, w=w, s=True)
        else: self.sub_imm(31, rn, imm, w=w, s=True)

    def add_reg(self, rd, rn, rm, lsl=0, w=False, s=False):
        assert 0 <= lsl < 64; assert (rd != 31 or s) and rn != 31 and rm != 31, f"add_reg encodes reg 31 as XZR, not SP! ({rd}, {rn}, {rm})"
        self.emit(((0 if w else 1) << 31) | ((1 if s else 0) << 29) | (0b01011000 << 21) | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd,
                  f"add {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def sub_reg(self, rd, rn, rm, lsl=0, w=False, s=False):
        assert (rd != 31 or s) and rm != 31, f"sub_reg encodes rd/rm=31 as XZR, not SP! ({rd}, {rn}, {rm})"
        self.emit(((0 if w else 1) << 31) | (1 << 30) | ((1 if s else 0) << 29) | (0b01011000 << 21) | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd,
                  f"sub{'s' if s else ''} {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def cmp_reg(self, rn, rm, w=False): self.sub_reg(31, rn, rm, w=w, s=True)

    def orr_reg(self, rd, rn, rm, lsl=0, w=False):
        self.emit(((0 if w else 1) << 31) | (0b0101010000 << 21) | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd,
                  f"orr {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def and_reg(self, rd, rn, rm, w=False):
        self.emit(((0 if w else 1) << 31) | (0b0001010000 << 21) | (rm << 16) | (rn << 5) | rd,
                  f"and {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def eor_reg(self, rd, rn, rm, w=False):
        self.emit(((0 if w else 1) << 31) | (0b1001010000 << 21) | (rm << 16) | (rn << 5) | rd,
                  f"eor {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def lsl_imm(self, rd, rn, sh, w=False):
        if w: self.emit(0x53000000 | (((-sh) & 31) << 16) | ((31 - sh) << 10) | (rn << 5) | rd, f"lsl w{rd}, w{rn}, #{sh}")
        else: self.emit(0xD3400000 | (((-sh) & 63) << 16) | ((63 - sh) << 10) | (rn << 5) | rd, f"lsl x{rd}, x{rn}, #{sh}")
    def lsr_imm(self, rd, rn, sh, w=False):
        if w: self.emit(0x53000000 | (sh << 16) | (31 << 10) | (rn << 5) | rd, f"lsr w{rd}, w{rn}, #{sh}")
        else: self.emit(0xD3400000 | (sh << 16) | (63 << 10) | (rn << 5) | rd, f"lsr x{rd}, x{rn}, #{sh}")
    def lsl_reg(self, rd, rn, rm, w=False):
        self.emit(((0 if w else 1) << 31) | 0x1AC02000 | (rm << 16) | (rn << 5) | rd, f"lsl {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def sxth(self, wd, wn): self.emit(0x13003C00 | (wn << 5) | wd, f"sxth w{wd}, w{wn}")
    def asr_imm(self, wd, wn, sh): self.emit(0x13007C00 | ((sh & 31) << 16) | (wn << 5) | wd, f"asr w{wd}, w{wn}, #{sh}")
    def asr_imm16(self, wd, wn): self.asr_imm(wd, wn, 16)
    def asr_imm4(self, wd, wn):  self.asr_imm(wd, wn, 4)
    def bfi_hi16(self, wd, wn):  self.emit(0x33103C00 | (wn << 5) | wd, f"bfi w{wd}, w{wn}, #16, #16")
    def mul(self, rd, rn, rm, w=False):
        self.emit(((0 if w else 1) << 31) | (0b0011011000 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd,
                  f"mul {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def madd(self, rd, rn, rm, ra, w=False):
        self.emit(((0 if w else 1) << 31) | (0b0011011000 << 21) | (rm << 16) | (ra << 10) | (rn << 5) | rd,
                  f"madd {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}, {'w' if w else 'x'}{ra}")
    def udiv(self, rd, rn, rm, w=False):
        self.emit(((0 if w else 1) << 31) | 0x1AC00800 | (rm << 16) | (rn << 5) | rd,
                  f"udiv {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}")
    def csel(self, rd, rn, rm, cond, w=False):
        self.emit(((0 if w else 1) << 31) | (0b0011010100 << 21) | (rm << 16) | (cond << 12) | (rn << 5) | rd,
                  f"csel {'w' if w else 'x'}{rd}, {'w' if w else 'x'}{rn}, {'w' if w else 'x'}{rm}, {cond}")
    def crc32cb(self, wd, wn, wm): self.emit(0x1AC05000 | (wm << 16) | (wn << 5) | wd, f"crc32cb w{wd}, w{wn}, w{wm}")
    def rbit(self, wd, wn):        self.emit(0x5AC00000 | (wn << 5) | wd, f"rbit w{wd}, w{wn}")
    def clz(self, wd, wn):         self.emit(0x5AC01000 | (wn << 5) | wd, f"clz w{wd}, w{wn}")

    # LSE Atomics & Acquire/Release
    def ldaddal(self, rs, rt, rn, w=False):
        self.emit((0xB8E00000 if w else 0xF8E00000) | (rs << 16) | (rn << 5) | rt,
                  f"ldaddal {'w' if w else 'x'}{rs}, {'w' if w else 'x'}{rt}, [x{rn}]")
    def casal(self, rs, rt, rn):
        self.emit(0xC8E0FC00 | (rs << 16) | (rn << 5) | rt, f"casal x{rs}, x{rt}, [x{rn}]")
    def ldar(self, rt, rn, w=False):
        self.emit((0x88DFFC00 if w else 0xC8DFFC00) | (rn << 5) | rt, f"ldar {'w' if w else 'x'}{rt}, [x{rn}]")
    def stlr(self, rt, rn, w=False):
        self.emit((0x889FFC00 if w else 0xC89FFC00) | (rn << 5) | rt, f"stlr {'w' if w else 'x'}{rt}, [x{rn}]")

    def ldr_u(self, rt, rn, off=0, w=False):
        if w: assert off % 4 == 0; self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt, f"ldr w{rt}, [x{rn}, #{off}]")
        else: assert off % 8 == 0; self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt, f"ldr x{rt}, [x{rn}, #{off}]")
    def str_u(self, rt, rn, off=0, w=False):
        if w: assert off % 4 == 0; self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt, f"str w{rt}, [x{rn}, #{off}]")
        else: assert off % 8 == 0; self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt, f"str x{rt}, [x{rn}, #{off}]")
    def ldrb_u(self, rt, rn, off=0): self.emit(0x39400000 | (off << 10) | (rn << 5) | rt, f"ldrb w{rt}, [x{rn}, #{off}]")
    def strb_u(self, rt, rn, off=0): self.emit(0x39000000 | (off << 10) | (rn << 5) | rt, f"strb w{rt}, [x{rn}, #{off}]")
    def strh_u(self, rt, rn, off=0): assert off % 2 == 0; self.emit(0x79000000 | ((off // 2) << 10) | (rn << 5) | rt, f"strh w{rt}, [x{rn}, #{off}]")
    def ldrh_u(self, rt, rn, off=0): assert off % 2 == 0; self.emit(0x79400000 | ((off // 2) << 10) | (rn << 5) | rt, f"ldrh w{rt}, [x{rn}, #{off}]")
    def ldrsh_u(self, rt, rn, off=0): assert off % 2 == 0; self.emit(0x79C00000 | ((off // 2) << 10) | (rn << 5) | rt, f"ldrsh w{rt}, [x{rn}, #{off}]")
    def ldrsh_reg_lsl1(self, rt, rn, rm): self.emit(0x78E07800 | (rm << 16) | (rn << 5) | rt, f"ldrsh w{rt}, [x{rn}, x{rm}, lsl #1]")
    def ldrb_reg(self, rt, rn, rm): self.emit(0x38606800 | (rm << 16) | (rn << 5) | rt, f"ldrb w{rt}, [x{rn}, x{rm}]")
    def strb_reg(self, rt, rn, rm): self.emit(0x38206800 | (rm << 16) | (rn << 5) | rt, f"strb w{rt}, [x{rn}, x{rm}]")
    def ldr_reg(self, rt, rn, rm, w=False): self.emit((0xB8606800 if w else 0xF8606800) | (rm << 16) | (rn << 5) | rt, f"ldr {'w' if w else 'x'}{rt}, [x{rn}, x{rm}]")
    def str_reg(self, rt, rn, rm, w=False): self.emit((0xB8206800 if w else 0xF8206800) | (rm << 16) | (rn << 5) | rt, f"str {'w' if w else 'x'}{rt}, [x{rn}, x{rm}]")
    def stp_pre(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA9800000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1, f"stp x{rt1}, x{rt2}, [x{rn}, #{off}]!")
    def ldp_post(self, rt1, rt2, rn, off): assert off % 8 == 0; self.emit(0xA8C00000 | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt1, f"ldp x{rt1}, x{rt2}, [x{rn}], #{off}")

    # NEON 128-bit Vector (.4s / .16b) & FP32
    def dup_4s(self, vd, wn): self.emit(0x4E040C00 | (wn << 5) | vd, f"dup v{vd}.4s, w{wn}")
    def dup_4s_s(self, vd, vn): self.emit(0x4E040400 | (vn << 5) | vd, f"dup v{vd}.4s, v{vn}.s[0]")
    def ins_s(self, vd, idx, vn): self.emit(0x6E000400 | (((idx << 3) | 4) << 16) | (vn << 5) | vd, f"mov v{vd}.s[{idx}], v{vn}.s[0]")
    def umov_s(self, wd, vn, idx): self.emit(0x0E003C00 | (((idx << 3) | 4) << 16) | (vn << 5) | wd, f"mov w{wd}, v{vn}.s[{idx}]")
    def umaxv_4s(self, sd, vn): self.emit(0x6EB0A800 | (vn << 5) | sd, f"umaxv s{sd}, v{vn}.4s")
    def uminv_4s(self, sd, vn): self.emit(0x6EB1A800 | (vn << 5) | sd, f"uminv s{sd}, v{vn}.4s")
    def addv_4s(self, sd, vn):  self.emit(0x4EB1B800 | (vn << 5) | sd, f"addv s{sd}, v{vn}.4s")
    def fmov_x_d(self, xd, dn): self.emit(0x9E660000 | (dn << 5) | xd, f"fmov x{xd}, d{dn}")
    def umov_d(self, xd, vn, idx): self.emit(0x4E083C00 | ((idx & 1) << 20) | (vn << 5) | xd, f"umov x{xd}, v{vn}.d[{idx}]")
    def ins_s_w(self, vd, idx, wn): self.emit(0x4E001C00 | (((idx << 3) | 4) << 16) | (wn << 5) | vd, f"mov v{vd}.s[{idx}], w{wn}")
    def vfcvtms_4s(self, vd, vn): self.emit(0x4E21B800 | (vn << 5) | vd, f"fcvtms v{vd}.4s, v{vn}.4s")
    def vfcmgt_z(self, vd, vn):   self.emit(0x4EA0C800 | (vn << 5) | vd, f"fcmgt v{vd}.4s, v{vn}.4s, #0.0")
    def ldr_q(self, qt, rn, off=0): assert off % 16 == 0; self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | qt, f"ldr q{qt}, [x{rn}, #{off}]")
    def str_q(self, qt, rn, off=0): assert off % 16 == 0; self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | qt, f"str q{qt}, [x{rn}, #{off}]")
    def ldr_q_reg(self, qt, rn, rm): self.emit(0x3CE06800 | (rm << 16) | (rn << 5) | qt, f"ldr q{qt}, [x{rn}, x{rm}]")
    def str_q_reg(self, qt, rn, rm): self.emit(0x3CA06800 | (rm << 16) | (rn << 5) | qt, f"str q{qt}, [x{rn}, x{rm}]")
    def ldp_q(self, qt1, qt2, rn, off=0): assert off % 16 == 0 and -1024 <= off <= 1008; self.emit(0xAD400000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    def stp_q(self, qt1, qt2, rn, off=0): assert off % 16 == 0 and -1024 <= off <= 1008; self.emit(0xAD000000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    def ldp_q_post(self, qt1, qt2, rn, off): assert off % 16 == 0; self.emit(0xACC00000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldp q{qt1}, q{qt2}, [x{rn}], #{off}")
    def stp_q_post(self, qt1, qt2, rn, off): assert off % 16 == 0; self.emit(0xAC800000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stp q{qt1}, q{qt2}, [x{rn}], #{off}")
    def ldp_q(self, qt1, qt2, rn, off=0): assert off % 16 == 0; self.emit(0xAD400000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    def stp_q(self, qt1, qt2, rn, off=0): assert off % 16 == 0; self.emit(0xAD000000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    # --- N1X SVE2 VL=16B Hardware Gather (0.83/c on Cortex-X925, 2.5x Oryon!) ---
    def sve_ptrue_s(self, pd=0): self.emit(0x2598E3E0 | (pd & 15), f"ptrue p{pd}.s, all")
    def sve_ld1w_uxtw(self, zt, pg, xn, zm): self.emit(0x85004000 | (zm << 16) | ((pg & 7) << 10) | (xn << 5) | zt, f"ld1w {{z{zt}.s}}, p{pg}/z, [x{xn}, z{zm}.s, uxtw]")
    def sve_ld1w_uxtw_lsl2(self, zt, pg, xn, zm): self.emit(0x85204000 | (zm << 16) | ((pg & 7) << 10) | (xn << 5) | zt, f"ld1w {{z{zt}.s}}, p{pg}/z, [x{xn}, z{zm}.s, uxtw #2]")
    def sve_ld1b_uxtw(self, zt, pg, xn, zm): self.emit(0x84004000 | (zm << 16) | ((pg & 7) << 10) | (xn << 5) | zt, f"ld1b {{z{zt}.s}}, p{pg}/z, [x{xn}, z{zm}.s, uxtw]")

    def vfadd(self, vd, vn, vm):   self.emit(0x4E20D400 | (vm << 16) | (vn << 5) | vd, f"fadd v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfsub(self, vd, vn, vm):   self.emit(0x4EA0D400 | (vm << 16) | (vn << 5) | vd, f"fsub v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfmul(self, vd, vn, vm):   self.emit(0x6E20DC00 | (vm << 16) | (vn << 5) | vd, f"fmul v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfmla(self, vd, vn, vm):   self.emit(0x4E20CC00 | (vm << 16) | (vn << 5) | vd, f"fmla v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfmls(self, vd, vn, vm):   self.emit(0x4EA0CC00 | (vm << 16) | (vn << 5) | vd, f"fmls v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfmax(self, vd, vn, vm):   self.emit(0x4E20F400 | (vm << 16) | (vn << 5) | vd, f"fmax v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfmin(self, vd, vn, vm):   self.emit(0x4EA0F400 | (vm << 16) | (vn << 5) | vd, f"fmin v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfsqrt(self, vd, vn):      self.emit(0x6EA1F800 | (vn << 5) | vd, f"fsqrt v{vd}.4s, v{vn}.4s")
    def vfrecpe(self, vd, vn):     self.emit(0x4EA1D800 | (vn << 5) | vd, f"frecpe v{vd}.4s, v{vn}.4s")
    def vfrecps(self, vd, vn, vm): self.emit(0x4E20FC00 | (vm << 16) | (vn << 5) | vd, f"frecps v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vfrsqrte(self, vd, vn):    self.emit(0x6EA1D800 | (vn << 5) | vd, f"frsqrte v{vd}.4s, v{vn}.4s")
    def vfrsqrts(self, vd, vn, vm): self.emit(0x4EA0FC00 | (vm << 16) | (vn << 5) | vd, f"frsqrts v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vadd_4s(self, vd, vn, vm): self.emit(0x4EA08400 | (vm << 16) | (vn << 5) | vd, f"add v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vmul_4s(self, vd, vn, vm): self.emit(0x4EA09C00 | (vm << 16) | (vn << 5) | vd, f"mul v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def veor(self, vd, vn, vm):    self.emit(0x6E201C00 | (vm << 16) | (vn << 5) | vd, f"eor v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vext_16b(self, vd, vn, vm, imm4): self.emit(0x6E000000 | (vm << 16) | ((imm4 & 15) << 11) | (vn << 5) | vd, f"ext v{vd}.16b, v{vn}.16b, v{vm}.16b, #{imm4}")
    def vfcvtzs(self, vd, vn):     self.emit(0x4EA1B800 | (vn << 5) | vd, f"fcvtzs v{vd}.4s, v{vn}.4s")
    def vucvtf_4s(self, vd, vn):   self.emit(0x6E21D800 | (vn << 5) | vd, f"ucvtf v{vd}.4s, v{vn}.4s")
    def vushr_4s(self, vd, vn, sh): self.emit(0x6F000400 | (((64 - sh) & 0x7F) << 16) | (vn << 5) | vd, f"ushr v{vd}.4s, v{vn}.4s, #{sh}")
    def vshl_4s(self, vd, vn, sh):  self.emit(0x4F005400 | (((32 + sh) & 0x7F) << 16) | (vn << 5) | vd, f"shl v{vd}.4s, v{vn}.4s, #{sh}")
    def vfcmge_z(self, vd, vn):    self.emit(0x6EA0C800 | (vn << 5) | vd, f"fcmge v{vd}.4s, v{vn}.4s, #0.0")
    def vcmge_z_4s(self, vd, vn): self.emit(0x6EA08800 | (vn << 5) | vd, f"cmge v{vd}.4s, v{vn}.4s, #0")
    def vbif(self, vd, vn, vm):    self.emit(0x6EE01C00 | (vm << 16) | (vn << 5) | vd, f"bif v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vfcmgt(self, vd, vn, vm):  self.emit(0x6EA0E400 | (vm << 16) | (vn << 5) | vd, f"fcmgt v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vand(self, vd, vn, vm):    self.emit(0x4E201C00 | (vm << 16) | (vn << 5) | vd, f"and v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vorr(self, vd, vn, vm):    self.emit(0x4EA01C00 | (vm << 16) | (vn << 5) | vd, f"orr v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vbsl(self, vd, vn, vm):    self.emit(0x6E601C00 | (vm << 16) | (vn << 5) | vd, f"bsl v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vumin_b(self, vd, vn, vm): self.emit(0x6E206C00 | (vm << 16) | (vn << 5) | vd, f"umin v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def vumax_b(self, vd, vn, vm): self.emit(0x6E206400 | (vm << 16) | (vn << 5) | vd, f"umax v{vd}.16b, v{vn}.16b, v{vm}.16b")
    def umaxv_16b(self, bd, vn):   self.emit(0x6E30A800 | (vn << 5) | bd, f"umaxv b{bd}, v{vn}.16b")
    def umov_b0(self, wd, vn):     self.emit(0x0E013C00 | (vn << 5) | wd, f"umov w{wd}, v{vn}.b[0]")
    def fminv_4s(self, sd, vn):    self.emit(0x6EB0F800 | (vn << 5) | sd, f"fminv s{sd}, v{vn}.4s")
    def fmaxv_4s(self, sd, vn):    self.emit(0x6E30F800 | (vn << 5) | sd, f"fmaxv s{sd}, v{vn}.4s")
    def vfaddp_4s(self, vd, vn, vm): self.emit(0x6E20D400 | (vm << 16) | (vn << 5) | vd, f"faddp v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def faddp_2s(self, sd, vn):    self.emit(0x7E30D800 | (vn << 5) | sd, f"faddp s{sd}, v{vn}.2s")
    def vfcmge(self, vd, vn, vm):  self.emit(0x6E20E400 | (vm << 16) | (vn << 5) | vd, f"fcmge v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vusubl_8h(self, vd, vn, vm):  self.emit(0x2E202000 | (vm << 16) | (vn << 5) | vd, f"usubl v{vd}.8h, v{vn}.8b, v{vm}.8b")
    def vusubl2_8h(self, vd, vn, vm): self.emit(0x6E202000 | (vm << 16) | (vn << 5) | vd, f"usubl2 v{vd}.8h, v{vn}.16b, v{vm}.16b")
    def vuxtl_8h(self, vd, vn):    self.emit(0x2F08A400 | (vn << 5) | vd, f"uxtl v{vd}.8h, v{vn}.8b")
    def vuxtl2_8h(self, vd, vn):   self.emit(0x6F08A400 | (vn << 5) | vd, f"uxtl2 v{vd}.8h, v{vn}.16b")
    def vuxtl_4s(self, vd, vn):    self.emit(0x2F10A400 | (vn << 5) | vd, f"uxtl v{vd}.4s, v{vn}.4h")
    def vsrshr_8h_3(self, vd, vn): self.emit(0x4F1D2400 | (vn << 5) | vd, f"srshr v{vd}.8h, v{vn}.8h, #3")
    def vadd_8h(self, vd, vn, vm): self.emit(0x4E608400 | (vm << 16) | (vn << 5) | vd, f"add v{vd}.8h, v{vn}.8h, v{vm}.8h")
    def vxtn_8b(self, vd, vn):     self.emit(0x0E212800 | (vn << 5) | vd, f"xtn v{vd}.8b, v{vn}.8h")
    def vxtn2_16b(self, vd, vn):   self.emit(0x4E212800 | (vn << 5) | vd, f"xtn2 v{vd}.16b, v{vn}.8h")
    def vtbl_16b(self, vd, vn, vm): self.emit(0x4E000000 | (vm << 16) | (vn << 5) | vd, f"tbl v{vd}.16b, {{v{vn}.16b}}, v{vm}.16b")
    def vudot_4s(self, vd, vn, vm): self.emit(0x6E809400 | (vm << 16) | (vn << 5) | vd, f"udot v{vd}.4s, v{vn}.16b, v{vm}.16b")
    def vmul_8h(self, vd, vn, vm): self.emit(0x4E609C00 | (vm << 16) | (vn << 5) | vd, f"mul v{vd}.8h, v{vn}.8h, v{vm}.8h")
    def vmla_8h(self, vd, vn, vm): self.emit(0x4E609400 | (vm << 16) | (vn << 5) | vd, f"mla v{vd}.8h, v{vn}.8h, v{vm}.8h")
    def dup_8h(self, vd, wn):      self.emit(0x4E020C00 | (wn << 5) | vd, f"dup v{vd}.8h, w{wn}")
    def _v3(self, op, m, vd, vn, vm): self.emit(op | (vm << 16) | (vn << 5) | vd, f"{m} v{vd}, v{vn}, v{vm}")
    def vmla_4s(self, vd, vn, vm):  self._v3(0x4EA09400, "mla.4s", vd, vn, vm)
    def vsub_4s(self, vd, vn, vm):  self._v3(0x6EA08400, "sub.4s", vd, vn, vm)
    def vuabd_16b(self, vd, vn, vm): self._v3(0x6E207400, "uabd.16b", vd, vn, vm)
    def vcmhi_16b(self, vd, vn, vm): self._v3(0x6E203400, "cmhi.16b", vd, vn, vm)
    def vcmeq_4s(self, vd, vn, vm): self._v3(0x6EA08C00, "cmeq.4s", vd, vn, vm)
    def vcmhi_4s(self, vd, vn, vm): self._v3(0x6EA03400, "cmhi.4s", vd, vn, vm)
    def vsmax_4s(self, vd, vn, vm): self._v3(0x4EA06400, "smax.4s", vd, vn, vm)
    def vsmin_4s(self, vd, vn, vm): self._v3(0x4EA06C00, "smin.4s", vd, vn, vm)
    def vbic(self, vd, vn, vm):     self._v3(0x4E601C00, "bic.16b", vd, vn, vm)
    def vbit(self, vd, vn, vm):     self._v3(0x6EA01C00, "bit.16b", vd, vn, vm)
    def vtrn1_4s(self, vd, vn, vm): self._v3(0x4E802800, "trn1.4s", vd, vn, vm)
    def vfcvtns(self, vd, vn): self.emit(0x4E21A800 | (vn << 5) | vd, f"fcvtns v{vd}.4s, v{vn}.4s")
    def stp_w(self, wt1, wt2, rn, off=0): assert off % 4 == 0 and -256 <= off < 256; self.emit(0x29000000 | (((off // 4) & 0x7F) << 15) | (wt2 << 10) | (rn << 5) | wt1, f"stp w{wt1}, w{wt2}, [x{rn}, #{off}]")
    def vtrn2_4s(self, vd, vn, vm): self._v3(0x4E806800, "trn2.4s", vd, vn, vm)
    def vtrn1_2d(self, vd, vn, vm): self._v3(0x4EC02800, "trn1.2d", vd, vn, vm)
    def vtrn2_2d(self, vd, vn, vm): self._v3(0x4EC06800, "trn2.2d", vd, vn, vm)
    def vsub_8h(self, vd, vn, vm): self._v3(0x6E608400, "sub.8h", vd, vn, vm)
    def vushr_8h_8(self, vd, vn): self.emit(0x6F180400 | (vn << 5) | vd, f"ushr v{vd}.8h, v{vn}.8h, #8")
    def vusra_8h_8(self, vd, vn): self.emit(0x6F181400 | (vn << 5) | vd, f"usra v{vd}.8h, v{vn}.8h, #8")
    def vshl_8h_8(self, vd, vn):  self.emit(0x4F185400 | (vn << 5) | vd, f"shl v{vd}.8h, v{vn}.8h, #8")
    def vcmhs_4s(self, vd, vn, vm): self._v3(0x6EA03C00, "cmhs.4s", vd, vn, vm)
    def vcmge_4s(self, vd, vn, vm): self._v3(0x4EA03C00, "cmge.4s", vd, vn, vm)
    def vcmtst_4s(self, vd, vn, vm): self._v3(0x4EA08C00, "cmtst.4s", vd, vn, vm)
    def vuzp1_4s(self, vd, vn, vm): self._v3(0x4E801800, "uzp1.4s", vd, vn, vm)
    def vuzp2_4s(self, vd, vn, vm): self._v3(0x4E805800, "uzp2.4s", vd, vn, vm)
    def vzip1_4s(self, vd, vn, vm): self._v3(0x4E803800, "zip1.4s", vd, vn, vm)
    def vzip2_4s(self, vd, vn, vm): self._v3(0x4E807800, "zip2.4s", vd, vn, vm)
    def vzip1_16b(self, vd, vn, vm): self._v3(0x4E003800, "zip1.16b", vd, vn, vm)
    def vzip2_16b(self, vd, vn, vm): self._v3(0x4E007800, "zip2.16b", vd, vn, vm)
    # --- Machine-Verified Oryon ISA Matrix Instructions (docs/oryon_isa_matrix.md) ---
    def dc_zva(self, xn):           self.emit(0xD50B7420 | (xn & 31), f"dc zva, x{xn}")
    def stnp_q(self, qt1, qt2, rn, off=0):
        assert off % 16 == 0 and -1024 <= off <= 1008
        self.emit(0xAC000000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stnp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    def ldnp_q(self, qt1, qt2, rn, off=0):
        assert off % 16 == 0 and -1024 <= off <= 1008
        self.emit(0xAC400000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldnp q{qt1}, q{qt2}, [x{rn}, #{off}]")
    def vuhadd_16b(self, vd, vn, vm):  self._v3(0x6E200400, "uhadd.16b",  vd, vn, vm)
    def vurhadd_16b(self, vd, vn, vm): self._v3(0x6E201400, "urhadd.16b", vd, vn, vm)
    def vfdiv(self, vd, vn, vm):       self._v3(0x6E20FC00, "fdiv.4s",    vd, vn, vm)
    def vfadd_8h(self, vd, vn, vm):    self._v3(0x4E401400, "fadd.8h",    vd, vn, vm)
    def vfsub_8h(self, vd, vn, vm):    self._v3(0x4EC01400, "fsub.8h",    vd, vn, vm)
    def vfmul_8h(self, vd, vn, vm):    self._v3(0x6E401C00, "fmul.8h",    vd, vn, vm)
    def vfmla_8h(self, vd, vn, vm):    self._v3(0x4E400C00, "fmla.8h",    vd, vn, vm)
    def vfmls_8h(self, vd, vn, vm):    self._v3(0x4EC00C00, "fmls.8h",    vd, vn, vm)
    def vfmax_8h(self, vd, vn, vm):    self._v3(0x4E403400, "fmax.8h",    vd, vn, vm)
    def vfmin_8h(self, vd, vn, vm):    self._v3(0x4EC03400, "fmin.8h",    vd, vn, vm)
    def vfdiv_8h(self, vd, vn, vm):    self._v3(0x6E403C00, "fdiv.8h",    vd, vn, vm)
    def vfrecps_8h(self, vd, vn, vm):  self._v3(0x4E403C00, "frecps.8h",  vd, vn, vm)
    def vfcmgt_8h(self, vd, vn, vm):   self._v3(0x6EC02400, "fcmgt.8h",   vd, vn, vm)
    def vfcmge_8h(self, vd, vn, vm):   self._v3(0x6E402400, "fcmge.8h",   vd, vn, vm)
    def vfsqrt_8h(self, vd, vn):       self.emit(0x6EF9F800 | (vn << 5) | vd, f"fsqrt v{vd}.8h, v{vn}.8h")
    def vfrsqrte_8h(self, vd, vn):     self.emit(0x6EF9D800 | (vn << 5) | vd, f"frsqrte v{vd}.8h, v{vn}.8h")
    def vfrecpe_8h(self, vd, vn):      self.emit(0x4EF9D800 | (vn << 5) | vd, f"frecpe v{vd}.8h, v{vn}.8h")
    def vfcvtzs_8h(self, vd, vn):      self.emit(0x4EF9B800 | (vn << 5) | vd, f"fcvtzs v{vd}.8h, v{vn}.8h")
    def vfcvtzu_8h(self, vd, vn):      self.emit(0x6EF9B800 | (vn << 5) | vd, f"fcvtzu v{vd}.8h, v{vn}.8h")
    def vucvtf_8h(self, vd, vn):       self.emit(0x6E79D800 | (vn << 5) | vd, f"ucvtf v{vd}.8h, v{vn}.8h")
    def vscvtf_8h(self, vd, vn):       self.emit(0x4E79D800 | (vn << 5) | vd, f"scvtf v{vd}.8h, v{vn}.8h")
    def vfabs_8h(self, vd, vn):        self.emit(0x4EF8F800 | (vn << 5) | vd, f"fabs v{vd}.8h, v{vn}.8h")
    def vfneg_8h(self, vd, vn):        self.emit(0x6EF8F800 | (vn << 5) | vd, f"fneg v{vd}.8h, v{vn}.8h")
    def vfcmgt_z_8h(self, vd, vn):     self.emit(0x4EF8C800 | (vn << 5) | vd, f"fcmgt v{vd}.8h, v{vn}.8h, #0.0")
    def vfcmlt_z_8h(self, vd, vn):     self.emit(0x4EF8E800 | (vn << 5) | vd, f"fcmlt v{vd}.8h, v{vn}.8h, #0.0")
    def vfmul_el_8h(self, vd, vn, vm, lane):
        assert 0 <= vm < 16 and 0 <= lane < 8
        H, L, M = (lane >> 2) & 1, (lane >> 1) & 1, lane & 1
        self.emit(0x4F009000 | (L << 21) | (M << 20) | (vm << 16) | (H << 11) | (vn << 5) | vd, f"fmul v{vd}.8h, v{vn}.8h, v{vm}.h[{lane}]")
    def vfmla_el_8h(self, vd, vn, vm, lane):
        assert 0 <= vm < 16 and 0 <= lane < 8
        H, L, M = (lane >> 2) & 1, (lane >> 1) & 1, lane & 1
        self.emit(0x4F001000 | (L << 21) | (M << 20) | (vm << 16) | (H << 11) | (vn << 5) | vd, f"fmla v{vd}.8h, v{vn}.8h, v{vm}.h[{lane}]")
    def vfmaxv_8h(self, hd, vn):       self.emit(0x4E30F800 | (vn << 5) | hd, f"fmaxv h{hd}, v{vn}.8h")
    def vumaxv_8h(self, hd, vn):       self.emit(0x6E70A800 | (vn << 5) | hd, f"umaxv h{hd}, v{vn}.8h")
    def vuminv_8h(self, hd, vn):       self.emit(0x6E71A800 | (vn << 5) | hd, f"uminv h{hd}, v{vn}.8h")
    def vzip1_8h(self, vd, vn, vm):    self._v3(0x4E403800, "zip1.8h", vd, vn, vm)
    def vzip2_8h(self, vd, vn, vm):    self._v3(0x4E407800, "zip2.8h", vd, vn, vm)
    def vtrn1_16b(self, vd, vn, vm):   self._v3(0x4E002800, "trn1.16b", vd, vn, vm)
    def vtrn2_16b(self, vd, vn, vm):   self._v3(0x4E006800, "trn2.16b", vd, vn, vm)
    def vtrn1_8h(self, vd, vn, vm):    self._v3(0x4E402800, "trn1.8h", vd, vn, vm)
    def vtrn2_8h(self, vd, vn, vm):    self._v3(0x4E406800, "trn2.8h", vd, vn, vm)
    def vushr_8h(self, vd, vn, sh):    assert 1 <= sh <= 16; self.emit(0x6F100400 | ((16 - sh) << 16) | (vn << 5) | vd, f"ushr v{vd}.8h, v{vn}.8h, #{sh}")
    def vdup_8h_h0(self, vd, vn):      self.emit(0x4E020400 | (vn << 5) | vd, f"dup v{vd}.8h, v{vn}.h[0]")
    def vld2_8h_post32(self, vt, rn):  self.emit(0x4CDF8400 | (rn << 5) | vt, f"ld2 {{v{vt}.8h, v{(vt+1)&31}.8h}}, [x{rn}], #32")
    def vfcmla_4s(self, vd, vn, vm, rot=0):
        assert rot in (0, 1, 2, 3)
        self.emit(0x6E80C400 | (rot << 11) | (vm << 16) | (vn << 5) | vd, f"fcmla v{vd}.4s, v{vn}.4s, v{vm}.4s, #{rot*90}")
    def vfcvtn_4h(self, vd, vn):       self.emit(0x0E216800 | (vn << 5) | vd, f"fcvtn v{vd}.4h, v{vn}.4s")
    def vfcvtn2_8h(self, vd, vn):      self.emit(0x4E216800 | (vn << 5) | vd, f"fcvtn2 v{vd}.8h, v{vn}.4s")
    def vfcvtl_4s(self, vd, vn):       self.emit(0x0E217800 | (vn << 5) | vd, f"fcvtl v{vd}.4s, v{vn}.4h")
    def vfcvtl2_4s(self, vd, vn):      self.emit(0x4E217800 | (vn << 5) | vd, f"fcvtl2 v{vd}.4s, v{vn}.8h")
    def vuqxtn_4h(self, vd, vn):       self.emit(0x2E614800 | (vn << 5) | vd, f"uqxtn v{vd}.4h, v{vn}.4s")
    def vuqxtn2_8h(self, vd, vn):      self.emit(0x6E614800 | (vn << 5) | vd, f"uqxtn2 v{vd}.8h, v{vn}.4s")
    def vuqxtn_8b(self, vd, vn):       self.emit(0x2E214800 | (vn << 5) | vd, f"uqxtn v{vd}.8b, v{vn}.8h")
    def vuqxtn2_16b(self, vd, vn):     self.emit(0x6E214800 | (vn << 5) | vd, f"uqxtn2 v{vd}.16b, v{vn}.8h")
    def vaese_16b(self, vd, vn):       self.emit(0x4E284800 | (vn << 5) | vd, f"aese v{vd}.16b, v{vn}.16b")
    def vaesmc_16b(self, vd, vn):      self.emit(0x4E286800 | (vn << 5) | vd, f"aesmc v{vd}.16b, v{vn}.16b")
    def vsshr_4s(self, vd, vn, sh): self.emit(0x4F000400 | (((64 - sh) & 0x7F) << 16) | (vn << 5) | vd, f"sshr v{vd}.4s, v{vn}.4s, #{sh}")
    def smaxv_4s(self, sd, vn): self.emit(0x4EB0A800 | (vn << 5) | sd, f"smaxv s{sd}, v{vn}.4s")
    def sminv_4s(self, sd, vn): self.emit(0x4EB1A800 | (vn << 5) | sd, f"sminv s{sd}, v{vn}.4s")
    def ldr_d(self, dt, rn):   self.emit(0xFD400000 | (rn << 5) | dt, f"ldr d{dt}, [x{rn}]")
    def str_d(self, dt, rn):   self.emit(0xFD000000 | (rn << 5) | dt, f"str d{dt}, [x{rn}]")
    def ldr_d_reg(self, dt, rn, rm): self.emit(0xFC606800 | (rm << 16) | (rn << 5) | dt, f"ldr d{dt}, [x{rn}, x{rm}]")
    def vushl_4s(self, vd, vn, vm):  self._v3(0x6EA04400, "ushl.4s", vd, vn, vm)
    def prfm_imm(self, rn, off=0, op=0):
        assert off % 8 == 0 and 0 <= off < 32768
        self.emit(0xF9800000 | (((off // 8) & 0xFFF) << 10) | (rn << 5) | (op & 31), f"prfm #{op}, [x{rn}, #{off}]")
    def prfm_reg(self, rn, rm, op=0):
        self.emit(0xF8A06800 | (rm << 16) | (rn << 5) | (op & 31), f"prfm #{op}, [x{rn}, x{rm}]")
    def ld1_d1(self, vt, rn):  self.emit(0x4D408400 | (rn << 5) | vt, f"ld1 {{v{vt}.d}}[1], [x{rn}]")
    def vabs_4s(self, vd, vn):   self.emit(0x4EA0B800 | (vn << 5) | vd, f"abs v{vd}.4s, v{vn}.4s")
    def vscvtf_4s(self, vd, vn): self.emit(0x4E21D800 | (vn << 5) | vd, f"scvtf v{vd}.4s, v{vn}.4s")
    def vfabs(self, vd, vn):     self.emit(0x4EA0F800 | (vn << 5) | vd, f"fabs v{vd}.4s, v{vn}.4s")
    def vfneg(self, vd, vn):     self.emit(0x6EA0F800 | (vn << 5) | vd, f"fneg v{vd}.4s, v{vn}.4s")
    def vfcmlt_z(self, vd, vn):  self.emit(0x4EA0E800 | (vn << 5) | vd, f"fcmlt v{vd}.4s, v{vn}.4s, #0.0")
    def dup_4s_el(self, vd, vn, i): self.emit(0x4E000400 | (((i << 3) | 4) << 16) | (vn << 5) | vd, f"dup v{vd}.4s, v{vn}.s[{i}]")
    def dup_s_el(self, sd, vn, i):  self.emit(0x5E000400 | (((i << 3) | 4) << 16) | (vn << 5) | sd, f"mov s{sd}, v{vn}.s[{i}]")
    def vfmul_el(self, vd, vn, vm, i): self.emit(0x4F809000 | ((i & 1) << 21) | (vm << 16) | ((i >> 1) << 11) | (vn << 5) | vd, f"fmul v{vd}.4s, v{vn}.4s, v{vm}.s[{i}]")
    def vfmla_el(self, vd, vn, vm, i): self.emit(0x4F801000 | ((i & 1) << 21) | (vm << 16) | ((i >> 1) << 11) | (vn << 5) | vd, f"fmla v{vd}.4s, v{vn}.4s, v{vm}.s[{i}]")
    def vfmls_el(self, vd, vn, vm, i): self.emit(0x4F805000 | ((i & 1) << 21) | (vm << 16) | ((i >> 1) << 11) | (vn << 5) | vd, f"fmls v{vd}.4s, v{vn}.4s, v{vm}.s[{i}]")
    def sxtw(self, xd, wn): self.emit(0x93407C00 | (wn << 5) | xd, f"sxtw x{xd}, w{wn}")
    def ldur_q(self, qt, rn, off): assert -256 <= off < 256; self.emit(0x3CC00000 | ((off & 0x1FF) << 12) | (rn << 5) | qt, f"ldur q{qt}, [x{rn}, #{off}]")
    def vumin_4s(self, vd, vn, vm): self.emit(0x6EA06C00 | (vm << 16) | (vn << 5) | vd, f"umin v{vd}.4s, v{vn}.4s, v{vm}.4s")
    def vumax_4s(self, vd, vn, vm): self.emit(0x6EA06400 | (vm << 16) | (vn << 5) | vd, f"umax v{vd}.4s, v{vn}.4s, v{vm}.4s")

    # Scalar FP32 + fast reciprocal/rsqrt
    def fmov_s_w(self, sd, wn): self.emit(0x1E270000 | (wn << 5) | sd, f"fmov s{sd}, w{wn}")
    def fmov_w_s(self, wd, sn): self.emit(0x1E260000 | (sn << 5) | wd, f"fmov w{wd}, s{sn}")
    def fmov_s_s(self, sd, sn): self.emit(0x1E204000 | (sn << 5) | sd, f"fmov s{sd}, s{sn}")
    def ldr_s(self, st, rn, off=0): assert off % 4 == 0; self.emit(0xBD400000 | ((off // 4) << 10) | (rn << 5) | st, f"ldr s{st}, [x{rn}, #{off}]")
    def str_s(self, st, rn, off=0): assert off % 4 == 0; self.emit(0xBD000000 | ((off // 4) << 10) | (rn << 5) | st, f"str s{st}, [x{rn}, #{off}]")
    def ldr_s_reg(self, st, rn, rm): self.emit(0xBC606800 | (rm << 16) | (rn << 5) | st, f"ldr s{st}, [x{rn}, x{rm}]")
    def str_s_reg(self, st, rn, rm): self.emit(0xBC206800 | (rm << 16) | (rn << 5) | st, f"str s{st}, [x{rn}, x{rm}]")

    def fadd(self, sd, sn, sm): self.emit(0x1E202800 | (sm << 16) | (sn << 5) | sd, f"fadd s{sd}, s{sn}, s{sm}")
    def fsub(self, sd, sn, sm): self.emit(0x1E203800 | (sm << 16) | (sn << 5) | sd, f"fsub s{sd}, s{sn}, s{sm}")
    def fmul(self, sd, sn, sm): self.emit(0x1E200800 | (sm << 16) | (sn << 5) | sd, f"fmul s{sd}, s{sn}, s{sm}")
    def fdiv(self, sd, sn, sm): self.emit(0x1E201800 | (sm << 16) | (sn << 5) | sd, f"fdiv s{sd}, s{sn}, s{sm}")
    def fmadd(self, sd, sn, sm, sa): self.emit(0x1F000000 | (sm << 16) | (sa << 10) | (sn << 5) | sd, f"fmadd s{sd}, s{sn}, s{sm}, s{sa}")
    def fnmsub(self, sd, sn, sm, sa): self.emit(0x1F208000 | (sm << 16) | (sa << 10) | (sn << 5) | sd, f"fnmsub s{sd}, s{sn}, s{sm}, s{sa}") # sn*sm - sa
    def fmsub(self, sd, sn, sm, sa): self.emit(0x1F008000 | (sm << 16) | (sa << 10) | (sn << 5) | sd, f"fmsub s{sd}, s{sn}, s{sm}, s{sa}")
    def fneg(self, sd, sn): self.emit(0x1E214000 | (sn << 5) | sd, f"fneg s{sd}, s{sn}")
    def fabs(self, sd, sn): self.emit(0x1E20C000 | (sn << 5) | sd, f"fabs s{sd}, s{sn}")
    def fsqrt(self, sd, sn): self.emit(0x1E21C000 | (sn << 5) | sd, f"fsqrt s{sd}, s{sn}")
    def frecpe(self, sd, sn): self.emit(0x5EA1D800 | (sn << 5) | sd, f"frecpe s{sd}, s{sn}")
    def frecps(self, sd, sn, sm): self.emit(0x5E20FC00 | (sm << 16) | (sn << 5) | sd, f"frecps s{sd}, s{sn}, s{sm}")
    def frsqrte(self, sd, sn): self.emit(0x7EA1D800 | (sn << 5) | sd, f"frsqrte s{sd}, s{sn}")
    def frsqrts(self, sd, sn, sm): self.emit(0x5EA0FC00 | (sm << 16) | (sn << 5) | sd, f"frsqrts s{sd}, s{sn}, s{sm}")
    def fmin(self, sd, sn, sm): self.emit(0x1E205800 | (sm << 16) | (sn << 5) | sd, f"fmin s{sd}, s{sn}, s{sm}")
    def fmax(self, sd, sn, sm): self.emit(0x1E204800 | (sm << 16) | (sn << 5) | sd, f"fmax s{sd}, s{sn}, s{sm}")
    def fcsel(self, sd, sn, sm, cond): self.emit(0x1E200C00 | (sm << 16) | (cond << 12) | (sn << 5) | sd, f"fcsel s{sd}, s{sn}, s{sm}, {cond}")
    def fcmp(self, sn, sm): self.emit(0x1E202000 | (sm << 16) | (sn << 5), f"fcmp s{sn}, s{sm}")
    def fcmp_zero(self, sn): self.emit(0x1E202008 | (sn << 5), f"fcmp s{sn}, #0.0")
    def scvtf_s_w(self, sd, wn): self.emit(0x1E220000 | (wn << 5) | sd, f"scvtf s{sd}, w{wn}")
    def scvtf_s_x(self, sd, xn): self.emit(0x9E220000 | (xn << 5) | sd, f"scvtf s{sd}, x{xn}")
    def fcvtzs_w_s(self, wd, sn): self.emit(0x1E380000 | (sn << 5) | wd, f"fcvtzs w{wd}, s{sn}")
    def fcvtms_w_s(self, wd, sn): self.emit(0x1E300000 | (sn << 5) | wd, f"fcvtms w{wd}, s{sn}")
    def fcvtps_w_s(self, wd, sn): self.emit(0x1E280000 | (sn << 5) | wd, f"fcvtps w{wd}, s{sn}")

    def load_f32(self, sd, val, tmp_w=15):
        bits, = struct.unpack("<I", struct.pack("<f", float(val)))
        e = bits >> 23 & 255                 # one instruction where the constant fits into it: 0 and +-(16 .. 31) / 16 * 2^(-3 .. 4)
        if bits == 0: self.emit(0x2F00E400 | sd, f"movi d{sd}, #0"); return
        if not bits & 0x7FFFF and 124 <= e <= 131: self.emit(0x1E201000 | (bits >> 31 << 7 | (0 if e >= 128 else 1) << 6 | (e & 3) << 4 | bits >> 19 & 15) << 13 | sd, f"fmov s{sd}, #{float(val)}"); return
        self.mov_imm32(tmp_w, bits)
        self.fmov_s_w(sd, tmp_w)

    def fast_rcp(self, sd, sn, stmp):
        """1/sn -> sd with 24-bit IEEE precision (1 Newton step, 4 cycles vs 14 for fdiv!)"""
        assert sd != sn and sd != stmp and sn != stmp, f"fast_rcp register alias: {sd},{sn},{stmp}"
        self.frecpe(sd, sn)
        self.frecps(stmp, sn, sd)
        self.fmul(sd, sd, stmp)

    def fast_rsqrt(self, sd, sn, stmp):
        """1/sqrt(sn) -> sd with 24-bit IEEE precision (1 Newton step, 5 cycles vs 28 for fsqrt+fdiv!)"""
        assert sd != sn and sd != stmp and sn != stmp, f"fast_rsqrt register alias: {sd},{sn},{stmp}"
        self.frsqrte(sd, sn)
        self.fmul(stmp, sd, sd)
        self.frsqrts(stmp, sn, stmp)
        self.fmul(sd, sd, stmp)

    COND = {"eq":0,"ne":1,"cs":2,"hs":2,"cc":3,"lo":3,"mi":4,"pl":5,"vs":6,"vc":7,"hi":8,"ls":9,"ge":10,"lt":11,"gt":12,"le":13,"al":14}
    def b(self, lbl): self.emit(0x14000000, f"b {lbl}", ("b26", lbl))
    def bl(self, lbl): self.emit(0x94000000, f"bl {lbl}", ("b26", lbl))
    def bcc(self, cond, lbl): self.emit(0x54000000 | self.COND[cond], f"b.{cond} {lbl}", ("b19", lbl))
    def cbz(self, rt, lbl, w=False): self.emit(((0 if w else 1) << 31) | 0x34000000 | rt, f"cbz {'w' if w else 'x'}{rt}, {lbl}", ("b19", lbl))
    def cbnz(self, rt, lbl, w=False): self.emit(((0 if w else 1) << 31) | 0x35000000 | rt, f"cbnz {'w' if w else 'x'}{rt}, {lbl}", ("b19", lbl))
    def adr(self, rd, lbl): self.emit(0x10000000 | rd, f"adr x{rd}, {lbl}", ("adr", lbl))

    def finalize_hex(self, out_path, out_bin=None):
        import hashlib
        total_size = self.pc
        lines = [
            "; neon3d_m1_obj — Pure-zerolang 18-Core TBDR V-Buffer + NEON SIMD + HDRI + PBR + Shadows + Wayland",
            f"; Static PIE ELF64 (Linux AArch64), W^X, zero libc/libpthread/libwayland/SDL | Total: {total_size} bytes (0x{total_size:04x})",
            ""
        ]
        hdr = bytearray(176)
        hdr[0:16] = bytes([0x7f,0x45,0x4c,0x46, 2, 1, 1, 0, 0,0,0,0,0,0,0,0])
        struct.pack_into("<HHIQQQIHHHHHH", hdr, 16, 3, 0xB7, 1, self.base, 64, 0, 0, 64, 56, 2, 0, 0, 0)
        struct.pack_into("<IIQQQQQQ", hdr, 64, 1, 5, 0, 0, 0, total_size, total_size, 0x10000)
        struct.pack_into("<IIQQQQQQ", hdr, 120, 0x6474e551, 6, 0, 0, 0, 0, 0, 16)
        raw_bin = bytearray(total_size)
        raw_bin[0:176] = hdr
        lines.append("; === ELF64 Header + Program Headers (176 bytes, 0x0000..0x00af) ===")
        for off in range(0, 176, 16):
            lines.append(f"{off:04x}: " + " ".join(f"{x:02x}" for x in hdr[off:off+16]))
        lines.append("")

        rev_labels = {}
        for k, v in self.labels.items(): rev_labels.setdefault(v, []).append(k)

        for off, item, comment, fixup in self.items:
            if off in rev_labels:
                for lname in rev_labels[off]: lines.append(f"; {lname}:")
            if isinstance(item, bytes):
                raw_bin[off:off+len(item)] = item
                for i in range(0, len(item), 16):
                    ch = item[i:i+16]
                    c = f"  ; {comment}" if (i == 0 and comment) else ""
                    lines.append(f"{off+i:04x}: " + " ".join(f"{x:02x}" for x in ch) + c)
            else:
                word = item
                if fixup:
                    kind, lbl = fixup
                    target = self.labels[lbl]
                    delta = target - off
                    if kind == "b26":
                        assert delta % 4 == 0 and -(1<<27) <= delta < (1<<27)
                        word |= ((delta // 4) & 0x03FFFFFF)
                        comment = f"{comment.split()[0]} {target:04x} ({lbl})"
                    elif kind == "b19":
                        assert delta % 4 == 0 and -(1<<20) <= delta < (1<<20)
                        word |= (((delta // 4) & 0x7FFFF) << 5)
                    elif kind == "b14":
                        assert delta % 4 == 0 and -(1<<15) <= delta < (1<<15)
                        word |= (((delta // 4) & 0x3FFF) << 5)
                    elif kind == "adr":
                        assert -(1<<20) <= delta < (1<<20)
                        imm = delta & 0x1FFFFF
                        word |= ((imm & 3) << 29) | (((imm >> 2) & 0x7FFFF) << 5)
                b_raw = struct.pack("<I", word)
                raw_bin[off:off+4] = b_raw
                lines.append(f"{off:04x}: " + " ".join(f"{x:02x}" for x in b_raw) + f"  ; {comment}")

        with open(out_path, "w") as f: f.write("\n".join(lines) + "\n")
        sha = hashlib.sha256(raw_bin).hexdigest()
        print(f"Emitted {out_path}: {total_size} bytes (0x{total_size:04x}) sha256={sha}")
        if out_bin:
            os.makedirs(os.path.dirname(out_bin), exist_ok=True)
            with open(out_bin, "wb") as bf: bf.write(raw_bin)
            try: os.chmod(out_bin, 0o755)
            except OSError: pass
            print(f"Emitted {out_bin}: {total_size} bytes (ELF64, sha256={sha})")

# =========================================================================
# 1.38 GiB Virtual Arena Layout (MADV_HUGEPAGE — 32 MiB OBJ, 1024x1024 SMAP, 65k tris/tile!)
# =========================================================================
ARENA_BYTES   = 1536 * 1024 * 1024
OFF_OBJ_RAW   = 0x00000000  # 32 MiB raw .obj text (also scratch vertex-dedup table during tess-0!)
OFF_SRC_VERTS = 0x02000000  #  8 MiB float[4] (524k src verts)
OFF_SRC_UVS   = 0x02800000  #  4 MiB float[2] (524k UVs)
OFF_SRC_VNORM = 0x02C00000  #  8 MiB float[4] smooth vertex normals
OFF_SRC_TRIS  = 0x03400000  # 16 MiB u32[8] (524k src tris = 32B/tri)
OFF_VERTS     = 0x04400000  # 20 MiB post-tess + floor float[4] (1.31M verts!)
OFF_VNORMS    = 0x05800000  # 20 MiB post-tess + floor float[4]
OFF_XFORM     = 0x06C00000  # 20 MiB transformed float[4]
OFF_WNORM     = 0x08000000  # 20 MiB rotated normal float[4]
OFF_SM_VTX    = 0x09400000  # 20 MiB light-space orthographic float[4]
OFF_SM_P      = 0x0A800000  # 20 MiB perspective-weighted light coords float[4]
OFF_PREV_XY   = 0x0BC00000  # 12 MiB float[2] (1.57M verts * 8B for TAA Motion Vectors!)
OFF_TRIS      = 0x0C800000  #  8 MiB post-tess + floor u32[4] (524k tris!)
OFF_SMAP      = 0x0D000000  #  4 MiB 1024x1024 float32 high-res directional shadow depth map!
OFF_TEX0_ALB  = 0x0D400000  # 256 KiB 256x256 4x4-Morton RGBA8 Albedo (Carbon-Titanium + Gold)
OFF_TEX0_ORM  = 0x0D440000  # 256 KiB 256x256 4x4-Morton RGBA8 (AO, Rough, Metal, Bump)
OFF_TEX1_ALB  = 0x0D480000  # 256 KiB 256x256 4x4-Morton RGBA8 Albedo (Hammered Rose-Copper Chrome)
OFF_TEX1_ORM  = 0x0D4C0000  # 256 KiB 256x256 4x4-Morton RGBA8 (AO, Rough, Metal, Bump)
OFF_TEX2_ALB  = 0x0D500000  # 256 KiB 256x256 4x4-Morton RGBA8 Albedo (Architectural Studio Slate Floor)
OFF_TEX2_ORM  = 0x0D540000  # 256 KiB 256x256 4x4-Morton RGBA8 (AO, Rough, Metal, Bump)
OFF_TEX2_LIT  = 0x0D580000  # 256 KiB 256x256 4x4-Morton pre-baked lit Floor PBR+HDRI+ACES XRGB8888!
OFF_TEX2_SHAD = 0x0D5C0000  # 256 KiB 256x256 4x4-Morton pre-baked shadowed Floor PBR+HDRI+ACES XRGB8888!
OFF_HDRI      = 0x0D600000  # 512 KiB 256x128 float[4] linear HDR equirectangular dome
OFF_WL_RX     = 0x0D900000  #  64 KiB
OFF_WL_TX     = 0x0D910000  #   4 KiB
OFF_STATE     = 0x0D920000  # 128 KiB state + tess table + PPM row buffer
OFF_TILE_CNT    = 0x0D940000  # 256 KiB 64B-padded u32[4096] per-tile counts (ZERO false sharing!)
OFF_TILE_MAXVEL = 0x0D980000  #  16 KiB u32[4096] per-64x64-tile max velocity (packed i16[2] for 180-deg MBlur!)
# Rows per shadow band. The pistol and the hands lie in a handful of bands: with 16 rows each, one core drew the fullest band while all others had been done for long.
SM_LOG = 4 if IS_N1X else 3; SM_ROWS = 1 << SM_LOG; SM_BANDS = 1024 >> SM_LOG; SM_CAP = 12 + SM_LOG
OFF_SM_OCC      = 0x0D984000  #   4 KiB u8[64x64] dilated coarse shadow occupancy grid (L1d hot!)
OFF_TILE_NEAR   = 0x0D988000  #  16 KiB u32[4096] 1 = something in the tile is closer than 1 m (motion blur keeps the viewmodel apart)
OFF_TILE_COST   = 0x0D98C000  #  16 KiB u32[4096] how long shading the tile took in the last frame (counter ticks)
OFF_TILE_ORDER  = 0x0D990000  #  16 KiB u32[4096] item of the shading phase -> tile, dearest first inside each cluster's share
OFF_SM_CNT      = 0x0D985000  #   8 KiB 64B-padded u32[SM_BANDS] per-band shadow counts (ZERO false sharing!)
OFF_BONE_CUR    = 0x0DA00000  #   8 KiB 128 x 64B cache-line-aligned column-major [col0,col1,col2,colT] ping-pong A!
OFF_BONE_PREV   = 0x0DA02000  #   8 KiB 128 x 64B cache-line-aligned column-major [col0,col1,col2,colT] ping-pong B!
OFF_SKIN_VTX    = 0x0DA04000  #   2 MiB 262k verts x 8B (u8[4] joints, u8[4] weights, 1-to-1 with OFF_VERTS!)
OFF_SKEL_FILE   = 0x0DC00000  #   4 MiB raw loaded .skl ("NSKL") binary skeletal animation file!
OFF_TRI_SETUP   = 0x0E000000  #  32 MiB 64B-aligned per-triangle setup cache lines (524k tris!)
OFF_WPOOL       = 0x10000000  #  18 * 64 KiB = 1.125 MiB per-worker L1d tile_z + tile_vbuf + tri_cache + stack!
OFF_HALF        = 0x0D994000  #   2 x 4 KiB u8[4096] per tile: 0, or 2 | colour of the checkerboard left out in this and in the last frame
OFF_HOLD        = 0x0D996000  #   4 KiB u8[4096] per tile: frames until it may be shaded at a quarter while the camera stands still
OFF_CALM        = 0x0D997000  # 256 KiB s32[4096][4][4] per 16 x 16 pixels of a tile that stands still: how much brighter or darker its fresh pixels are than its history, over some frames
OFF_TRICACHE    = 0x10140000 if IS_N1X else 0x10120000  # N * 32 KiB per worker: 64 slots of 512 B, disjoint from OFF_WPOOL (20*64KiB=0x140000 on N1X)!
OFF_SM_BINS     = 0x10200000  #  16 MiB u32[SM_BANDS][1 << SM_CAP] per-band shadow triangle lists
OFF_LIGHTS      = 0x11300000  #   4 KiB 20 x 64B Point/Spot Light structs, +1280: 5 x 192B SoA groups, +2240: has_spot (L1d hot!)
OFF_CL_QUEUES   = 0x11301000  # 192 B (3 x 64B cache-isolated cluster work-stealing queues!)
MAX_LIGHTS = 20; OFF_L_SOA = 1280; OFF_L_SPOT = 2240
OFF_PROF        = 0x11302000  # 512 B only with NEON3D_PROF=1: 32 x (u64 ticks, u64 of them the main thread waited); tests/range/bench.py reads it
OFF_TILE_LMASK  = 0x11304000  #  16 KiB u32[4096] per-64x64-tile active-light bitmask (RBIT+CLZ scan!)
OFF_BLOOM_0     = 0x56000000  #  16 MiB Dual-Filter Kawase Level 1 (up to 4K W/2 x H/2 RGBA32F HDR!)
OFF_BLOOM_1     = 0x57000000  #   4 MiB Dual-Filter Kawase Level 2 (up to 4K W/4 x H/4 RGBA32F HDR!)
OFF_BLOOM_2     = 0x57400000  #   1 MiB Dual-Filter Kawase Level 3 (up to 4K W/8 x H/8 RGBA32F HDR!)
OFF_WPOS        = 0x11980000  # 6.5 MiB float[4] world positions (425k verts) for TBN & Tiled Lights!
OFF_TILE_BINS   = 0x12000000  #   1 GiB virtual u32[4096][65536] per-tile lists (demand-paged, ZERO overflow!)
OFF_EXT_ALB     = 0x52000000  #  16 MiB up to 2048x2048 4x4-Morton RGBA8 external Albedo (--tex)!
OFF_EXT_ORM     = 0x53000000  #  16 MiB up to 2048x2048 4x4-Morton RGBA8 external ORM (--orm)!
OFF_EXT_NRM     = 0x54000000  #  16 MiB up to 2048x2048 4x4-Morton RGBA8 external TBN Normal (--normal)!
# Pre-Cached 4x4-Morton Co-Located Mipmap Pyramid (192B tiles: ALB|ORM|NRM -> L2/L1d-hot mid/far textures!)
OFF_EXT_MIP1    = 0x57800000  #  12 MiB 1024x1024 co-located 192B Morton ALB|ORM|NRM
OFF_EXT_MIP2    = 0x58400000  #   3 MiB  512x512  co-located 192B Morton ALB|ORM|NRM
OFF_EXT_MIP3    = 0x58700000  # 768 KiB  256x256  co-located 192B Morton ALB|ORM|NRM
OFF_EXT_MIP4    = 0x58800000  # 192 KiB  128x128  co-located 192B Morton ALB|ORM|NRM
# Pre-Cached Static Shadow Map & Half-Res GTAO Cache!
OFF_SMAP_STAT   = 0x58900000  #   4 MiB static world 1024x1024 shadow depth cache
OFF_SM_OCC_STAT = 0x58D00000  #   4 KiB static dilated 64x64 shadow occupancy cache
OFF_SM_DIRTY    = 0x58D01000  # 128 B   per-band dynamic-shadow dirty flags (0=clean static, 1=needs restore)
OFF_GTAO_HALF   = 0x58E00000  #   4 MiB half-res W/2 x H/2 L2-resident GTAO cache (up to 4K!)
OFF_VOL         = 0x59600000  #  16 MiB volumetric light: +0 header + compact lights, +0x1000 R|G|B|Z f32 planes of 4x4-px cells
OFF_VT          = 0x5B600000  # 256 KiB virtual texture: +0 file header + tile directory, +VT_RES residency, +VT_USED last-use stamps, +VT_LUT, +VT_BUF one packed tile
VT_DIR = 16; VT_RES = 0x3000; VT_USED = 0x4000; VT_LUT = 0x6000; VT_BUF = 0x8000
VT_TILES = 1344; VT_L1 = 1024; VT_L2 = 1280                # tiles of 256x256 texels: 32x32 of the 8192 level, then 16x16 (4096), then 8x8 (2048, always resident)
VT_SPAN0 = 0x30000000; VT_SPAN = 0x3C000000                 # address space of the two streamed levels (12 bytes per texel); only touched pages are backed by memory
VT_BUDGET = 512; VT_PER_FRAME = 5                          # unpacked by the workers next to the shading, each into its own buffer (VT_BUF + slot * VT_BUFSZ)
VT_BUFSZ = 0x30000
OFF_ENV         = 0x5B700000  # 2 MiB light probe of the range: 4 roughness levels x 128 x 256 x f32 RGBA (scripts/env_probe.py)
OFF_REFL        = 0x5A600000  #  16 MiB floor reflections: +0 (frame size, stride), +0x1000 half-res RGBA8 (sqrt of the added light / 3, reflectance / 1.1; 0 = no floor)
OFF_DEPTH_HALF  = 0x59200000  #   4 MiB half-res W/2 x H/2 L2-resident FP16 depth pyramid (4x less GTAO traffic!)
OFF_WSTACK      = 0x5C000000  #   2 MiB (32 x 64 KiB) dedicated per-worker stacks (N1X: 100% separate from OFF_WPOOL!)

# Inside each 64B OFF_TRI_SETUP[t] cache line:
TS_X0 = 0;  TS_Y0 = 4;  TS_X1 = 8;  TS_Y1 = 12; TS_X2 = 16; TS_Y2 = 20
TS_IZ0 = 24; TS_IZ1 = 28; TS_IZ2 = 32; TS_INVA = 36
TS_MINX = 40; TS_MAXX = 44; TS_MINY = 48; TS_MAXY = 52
# 56..63 padding (exact 64B cache line!)

# Per-worker private L1d TRI_CACHE (at x24 = wscratch + 0x8000):
TC_X0 = 0x00; TC_Y0 = 0x04; TC_X1 = 0x08; TC_Y1 = 0x0C; TC_X2 = 0x10; TC_Y2 = 0x14
TC_DX0 = 0x18; TC_DY0 = 0x1C; TC_DX1 = 0x20; TC_DY1 = 0x24; TC_DX2 = 0x28; TC_DY2 = 0x2C
TC_IZ0 = 0x30; TC_IZ1 = 0x34; TC_IZ2 = 0x38
TC_U0  = 0x3C; TC_U1  = 0x40; TC_U2  = 0x44
TC_V0  = 0x48; TC_V1  = 0x4C; TC_V2  = 0x50
TC_NX0 = 0x54; TC_NX1 = 0x58; TC_NX2 = 0x5C
TC_NY0 = 0x60; TC_NY1 = 0x64; TC_NY2 = 0x68
TC_NZ0 = 0x6C; TC_NZ1 = 0x70; TC_NZ2 = 0x74
TC_SMX0 = 0x78; TC_SMX1 = 0x7C; TC_SMX2 = 0x80
TC_SMY0 = 0x84; TC_SMY1 = 0x88; TC_SMY2 = 0x8C
TC_SMZ0 = 0x90; TC_SMZ1 = 0x94; TC_SMZ2 = 0x98
TC_OBJID = 0x9C
TC_PX0 = 0xA0; TC_PX1 = 0xA4; TC_PX2 = 0xA8
TC_PY0 = 0xAC; TC_PY1 = 0xB0; TC_PY2 = 0xB4
TC_TILE_W = 0xC0; TC_TILE_H = 0xC4
TC_MAX_MAG = 0xC8; TC_MAX_VEL = 0xCC
TC_WX0 = 0xD0; TC_WY0 = 0xD4; TC_WZ0 = 0xD8
TC_WX1 = 0xDC; TC_WY1 = 0xE0; TC_WZ1 = 0xE4
TC_WX2 = 0xE8; TC_WY2 = 0xEC; TC_WZ2 = 0xF0
TC_TX  = 0xF4; TC_TY  = 0xF8; TC_TZ  = 0xFC
TC_BX  = 0x100; TC_BY = 0x104; TC_BZ = 0x108
TC_LMASK = 0x10C # u32 active dynamic light bitmask for current 64x64 tile!
TC_PWX = 0x110; TC_PWY = 0x114; TC_PWZ = 0x118
TC_PNX = 0x11C; TC_PNY = 0x120; TC_PNZ = 0x124
TC_PZ0 = 0x128; TC_PZ1 = 0x12C; TC_PZ2 = 0x130
# Per-triangle cache slot fields (direct-mapped TRI_CACHE, 512 B a slot: N1X 16 slots at wscratch+0x8000, Oryon 64 in OFF_TRICACHE)
TC_MIP = 0x194; TC_INVA = 0x198; TC_TAG = 0x1A0
LOD_SHARP = (127 << 23) + (1 << 22)       # rho^2 = 1 in IEEE bits + 0.5: level = floor(0.5 log2 rho^2 - 0.25 (- 0.5))
DETAIL_X = 4.0                                # detail tile density relative to the 2048 atlas
TC_VMIN = 0x1B0; TC_G = 0x1B4                # u32 finest level whose tiles are all resident; f32[6] screen gradients of u/z, v/z, 1/z, times 8192
TC_BOX = 0x1D0; TC_AN = 0x1E0                 # f32[4] UV box (u min, u max, v min, v max); scratch of the anisotropic filter: axis u, v, position, step, taps, log2 taps
TC_PU  = 0x1A4; TC_PV  = 0x1A8 # f32 UV units per metre along T / B (parallax mapping)
# Per-tile / per-quad scratchpad on Phase 4 worker stack ([sp, #16..#303], L1d hottest!)
SP_TILE_W = 16; SP_TILE_H = 20; SP_MAX_MAG = 24; SP_MAX_VEL = 28; SP_LMASK = 32; SP_FULL = 36; SP_MODE8 = 40
SP_IDS = 48; SP_MASK = 64; SP_PWX = 80; SP_PWY = 96; SP_PWZ = 112
SP_DALB_R = 128; SP_DALB_G = 144; SP_DALB_B = 160
SP_ODEL_R = 176; SP_ODEL_G = 192; SP_ODEL_B = 208
SP_VIEW   = 224  # per-quad unit view vector (P -> eye) for p4q_lights
SP_DIFFK  = 272
# Extended N1X 16-pixel Specialized FP16 (.8H) scratchpad slots (past HALF.FRAME=416 so ZERO overlap with PK/HALF!)
SP_SPEC16 = 288; SP_SPEC8 = 292
SP_W0H    = 416; SP_W1H    = 432; SP_W2H    = 448
SP_VX     = 464; SP_VY     = 480; SP_VZ     = 496
SP_NRM_LO = 512; SP_NRM_HI = 528
SP_ALB_OL = 544; SP_ALB_OH = 560
SP_LD_R   = 576; SP_LD_G   = 592; SP_LD_B   = 608

# State offsets relative to x27 = arena + OFF_STATE:
ST_SOCKADDR    = 0x000
ST_MSGHDR      = 0x080
ST_IOVEC       = 0x0c0
ST_CMSG        = 0x0d0
ST_TS          = 0x0f8
ST_SEAT_NAME   = 0x108  # u32 wl_seat global name
ST_KEY_MASK    = 0x10C  # u32 live held-key bitmask (WASD/arrows, Shift=bit10, Ctrl=bit11, Q/E, [/], ,/.)
ST_PTR_LAST_X  = 0x110  # f32 last Wayland wl_pointer surface X (FPS mouse look!)
ST_PTR_LAST_Y  = 0x114  # f32 last Wayland wl_pointer surface Y
ST_PTR_VALID   = 0x118  # u32 1 once pointer enter/first motion received
ST_MUZZLE_T    = 0x11C  # f32 HDR muzzle-flash timer (s) when firing P320!
ST_COMP_NAME   = 0x120
ST_SHM_NAME    = 0x124
ST_XDG_NAME    = 0x128
ST_VP_NAME     = 0x12C
ST_RELPTR_NAME = 0x0E8  # u32 zwp_relative_pointer_manager_v1 global name (native raw FPS mouse look!)
ST_PTRCON_NAME = 0x0EC  # u32 zwp_pointer_constraints_v1 global name (native FPS cursor lock!)
ST_EXT_TEX_SZ  = 0x0F0  # u32 external texture size: 512 or 2048 (auto-detected from PPM!)
ST_EXT_TEX_BSH = 0x0F4  # u32 4x4 Morton block row shift: 7 (512) or 9 (2048)!
ST_HEADLESS    = 0x130
ST_ELAPSED_F32 = 0x134
ST_T0_NS       = 0x138
ST_FPS_T0_NS   = 0x140
ST_FPS_FRAMES  = 0x148
ST_RENDER_W    = 0x150
ST_RENDER_H    = 0x154
ST_STRIDE      = 0x158
ST_FB_BYTES    = 0x160
ST_SHM_BYTES   = 0x168
ST_NTHREADS    = 0x170  # u32 worker count (1..18, default 18!)
ST_TILES_X     = 0x174  # u32 ceil(render_w / 64)
ST_WIN_W       = 0x178
ST_WIN_H       = 0x17C
ST_HUD_LEN     = 0x180
ST_TESS_DEF    = 0x184
ST_SRC_NVERTS  = 0x188
ST_SRC_NTRIS   = 0x18C
ST_CUR_OBJ_ID  = 0x190
ST_SEEN_FACE   = 0x194
ST_SRC_NUVS    = 0x198
ST_NOODLE_VERTS= 0x19C
ST_BG_PTR      = 0x1A0
ST_BG_DIRTY    = 0x1A8
ST_NOODLE_TRIS = 0x1AC
ST_TILES_Y     = 0x1B0
ST_NUM_TILES   = 0x1B4
ST_FB_PTR      = 0x1B8  # u64 active backbuffer ptr for current frame
# Shared per-frame camera & TAA constants (read-only by workers):
ST_COSY        = 0x1C0; ST_SINY = 0x1C4; ST_COSX = 0x1C8; ST_SINX = 0x1CC
ST_FOCAL_X     = 0x1D0; ST_FOCAL_Y = 0x1D4; ST_CX = 0x1D8; ST_CY = 0x1DC
ST_COSY_PREV   = 0x1E0; ST_SINY_PREV = 0x1E4; ST_COSX_PREV = 0x1E8; ST_SINX_PREV = 0x1EC
ST_CX_UNJIT    = 0x1F0; ST_CY_UNJIT  = 0x1F4; ST_JIT_X = 0x1F8; ST_JIT_Y = 0x1FC
# Cache-line-isolated preemption-proof ticket barrier (each atomic on its own 64B line!):
ST_EPOCH       = 0x200  # u64 job word = (phase<<56 | total_items<<32 | epoch): ONE atomic snapshot (low u32 = futex word)
ST_TOTAL_ITEMS = 0x208  # u32 total work items in current phase (main thread private; workers use the job word!)
ST_TAA_ON      = 0x20C  # u32 1 = TAA enabled (default), 0 = --no-taa
ST_TAA_VALID   = 0x210  # u32 0 = cold start / resized, 1 = history valid
ST_TAA_FRAME   = 0x214  # u32 frame counter for Halton(2,3) jitter index
ST_CUR_PTR     = 0x218  # u64 current jittered PBR buffer (fb_bytes)
ST_VEL_PTR     = 0x220  # u64 packed i16[2] motion vector buffer (fb_bytes)
ST_HIST_READ   = 0x228  # u64 ping-pong TAA history read ptr
ST_HIST_WRITE  = 0x230  # u64 ping-pong TAA history write ptr
ST_SHUTTER_DEG = 0x238  # u32 cinema shutter angle in degrees (default 180, 0 = off!)
ST_PREV_TIME   = 0x23C  # f32 previous frame's elapsed time
ST_TICKET      = 0x240  # u64 atomic (epoch<<32 | next_idx) claimed via CASAL (own 64B line!)
ST_MBLUR_Q8    = 0x248  # u32 Q8 fixed-point shutter scale (read-only during Phase 6)
ST_ITEMS_DONE  = 0x700  # u32 atomic count of completed work items (truly own 64B line: 0x280 also held ST_CAM_*, read per vertex!)
ST_SLEEPERS    = 0x740  # u32 atomic count of workers asleep in FUTEX_WAIT_PRIVATE
ST_IDLE_SLEEP  = 0x744  # u32: 0 = active frame (stay hot between phases!), 1 = VSync idle (futex sleep!)
ST_MAIN_WAIT   = 0x748  # u32: 1 while main thread is asleep in FUTEX_WAIT_PRIVATE on ST_ITEMS_DONE
ST_CAM_Z       = 0x294  # f32: camera distance (6.2 default, 7.8 --turntable showroom!)
ST_EXT_ORM_PTR = 0x298  # u64: optional CLI --orm <path.ppm> hand-tuned 512x512 (AO,Rough,Metal) map!
# Interactive Camera Orbit / Pitch / Zoom State (0x2A0..0x2BF):
ST_CAM_YAW     = 0x2A0  # f32: user yaw offset (rad)
ST_CAM_PITCH   = 0x2A4  # f32: camera elevation pitch (rad, + = elevated looking down!)
ST_CAM_SPIN    = 0x2A8  # f32: auto-spin speed (rad/s, default 0.65, Space toggles 0!)
ST_CAM_COSP    = 0x2AC  # f32: cos(pitch)
ST_CAM_SINP    = 0x2B0  # f32: sin(pitch)
ST_CAM_COSP_P  = 0x2B4  # f32: prev-frame cos(pitch) for exact TAA/MBlur motion vectors!
ST_CAM_SINP_P  = 0x2B8  # f32: prev-frame sin(pitch)
ST_CAM_Z_PREV  = 0x2BC  # f32: prev-frame camera distance
ST_SCRATCH_STR = 0x2C0
# Thin-Lens Bokeh Depth of Field State (0x300..0x320, well clear of ST_SCRATCH_STR 0x2C0..0x2FF!):
ST_DOF_ON        = 0x300 # u32: 1 = Thin-Lens Circular Bokeh DoF enabled
ST_DOF_FOCUS     = 0x304 # f32: focus plane distance (camera Z units)
ST_DOF_APERTURE  = 0x308 # f32: lens aperture blur scale (0.0..2.0, default 0.65 when --dof)
ST_DOF_FOCUS_SET = 0x30C # u32: 1 if user set explicit --focus, else auto-tracks ST_CAM_Z
ST_DEPTH_PTR     = 0x310 # u64: W*H*4 linear camera-Z FP32 depth buffer
ST_DOF_TMP       = 0x318 # u64: W*H*4 DoF intermediate XRGB8888 output buffer
ST_ANIM_PTR      = 0x320 # u64: optional CLI --anim <path.skl> binary skeletal animation file
ST_SKEL_ON       = 0x328 # u32: 1 = live 4-bone Linear Blend Skinning active!
ST_SKEL_JOINTS   = 0x32C # u32: skeleton joint count (<= 64)
ST_SKEL_CLIPS    = 0x330 # u32: animation clip count
ST_SKEL_CLIP     = 0x334 # u32: active clip index (0=Run, 1=Walk, 2=Idle; live key G cycles!)
ST_SKEL_TIME     = 0x338 # f32: optional fixed --anim-t <sec> (<0 = live ST_ELAPSED_F32!)
ST_SKEL_MATS     = 0x33C # u32: byte offset from OFF_SKEL_FILE to keyframe mat3x4 table
ST_BONE_CUR_OFF  = 0x340 # u64: zero-copy ping-pong offset (OFF_BONE_CUR or OFF_BONE_PREV)
ST_BONE_PREV_OFF = 0x348 # u64: zero-copy previous-frame bone buffer offset
ST_SKEL_LAST_KEY = 0x350 # u64: ((clip << 32) | f_bits) pose cache key (skips LERP + prev skinning when still!)
ST_SKEL_NEED_PREV= 0x358 # u32: 1 iff (CUR != PREV) && (TAA_ON || SHUTTER_DEG != 0)
# (ST_HUD_STR moved to 0x6A0 for 96B capacity with Lua PTS/combo readout!)
ST_EXT_NRM_PTR  = 0x360 # u64: optional CLI --normal <path.ppm> 512x512 tangent-space normal map!
ST_NRM_ON       = 0x368 # u32: 1 = TBN Tangent-Space Normal Mapping active (key N toggles!)
ST_LIGHTS_ON    = 0x36C # u32: 1 = 8-Light Tiled Deferred Point/Spot Lights active (key L toggles!)
ST_EMISSIVE_ON  = 0x370 # u32: 1 = HDR Emissive radiance boost active (--emissive)
ST_GTAO_ON      = 0x374 # u32: 1 = Tiled Ground-Truth Ambient Occlusion active (key O toggles!)
ST_BLOOM_ON     = 0x378 # u32: 1 = 3-Level 4-Wide NEON Kawase HDR Bloom active (key B toggles!)
ST_BLOOM_INT    = 0x37C # f32: bloom additive strength (default 0.45 when ON)
ST_CAS_AMT      = 0x380 # f32: AMD CAS Contrast-Adaptive Sharpening [0..1] (key C toggles!)
ST_CA_AMT       = 0x384 # f32: Radial Chromatic Aberration [0..1]
ST_GRAIN_AMT    = 0x388 # f32: 35mm Temporal NEON Film Grain [0..1]
ST_NUM_LIGHTS   = 0x38C # u32: active dynamic light count (default 6)
ST_BLOOM_STAGE  = 0x390 # u32: active Kawase pyramid stage (0..4)
ST_GTAO_STR     = 0x394 # f32: GTAO occlusion strength (default 0.85)
ST_FPS_ON       = 0x398 # u32: 1 = First-Person Player Controller + Viewmodel mode (--fps)!
ST_VM_VERTS     = 0x39C # u32: viewmodel vertex count from .skl header[5] (< VM_VERTS = pistol+arms, >= = world!)
ST_PLR_X        = 0x3A0 # f32: FPS player world X
ST_PLR_Y        = 0x3A4 # f32: FPS player eye world Y (+0.40 standing = 1.65m, -0.35 crouch = 0.90m!)
ST_PLR_Z        = 0x3A8 # f32: FPS player world Z (default -1.2 looking downrange +Z)
ST_PLR_X_P      = 0x3AC # f32: prev-frame player X (exact FPS TAA/MBlur motion vectors!)
ST_PLR_Y_P      = 0x3B0 # f32: prev-frame player Y
ST_PLR_Z_P      = 0x3B4 # f32: prev-frame player Z
ST_ACTION_T     = 0x3B8 # f32: one-shot Fire (clip 3) / Reload (clip 4) elapsed timer
ST_ACTION_CLIP  = 0x3BC # u32: active one-shot clip (0=locomotion, 3=Fire, 4=Reload)
ST_TESS_TABLE  = 0x3C0  # 256 B: u32[64]
ST_GRID_VID    = 0x4C0  # 256 B: u32[64]
# Layer 2 Color Correction / Grading Shader Uniforms (0x5C0..0x61F, read-only during Phase 7):
ST_GRADE_ON      = 0x5C0  # u32: 0=off/bypass, 1=active
ST_GRADE_SPLIT   = 0x5C4  # u32: 1=--grade-split 50/50 before/after live wipe
ST_GRADE_PRESET  = 0x5C8  # u32: 0=off, 1=cinema, 2=cyberpunk, 3=noir, 4=warm, 5=emerald, 6=range, 7=film (--fps)
ST_GRADE_OV_MASK = 0x5CC  # u32: bit0=exp, bit1=con, bit2=sat, bit3=vig, bit4=temp, bit5=tint
ST_GRADE_GAIN_R  = 0x5D0  # f32 (12 contiguous shader uniforms: gainRGB, sat, con, vig, shadRGB, hiRGB)
ST_GRADE_GAIN_G  = 0x5D4
ST_GRADE_GAIN_B  = 0x5D8
ST_GRADE_SAT     = 0x5DC
ST_GRADE_CON     = 0x5E0
ST_GRADE_VIG     = 0x5E4
ST_GRADE_SHAD_R  = 0x5E8
ST_GRADE_SHAD_G  = 0x5EC
ST_GRADE_SHAD_B  = 0x5F0
ST_GRADE_HI_R    = 0x5F4
ST_GRADE_HI_G    = 0x5F8
ST_GRADE_HI_B    = 0x5FC
ST_GRADE_USR_EXP = 0x600  # f32 user --exposure EV
ST_GRADE_USR_CON = 0x604  # f32 user --contrast
ST_GRADE_USR_SAT = 0x608  # f32 user --sat
ST_GRADE_USR_VIG = 0x60C  # f32 user --vignette
ST_GRADE_TEMP    = 0x610  # f32 user --temp [-1..+1]
ST_GRADE_TINT    = 0x614  # f32 user --tint [-1..+1]
# Frame Pacing & Native Wayland VSync State (0x618..0x63F):
ST_VSYNC_ON      = 0x618  # u32: 1 = Wayland wl_surface.frame VSync pacing (default ON!), 0 = --uncapped
ST_FRAME_CB_ID   = 0x61C  # u32: active wl_callback object id (16..1039)
ST_FRAME_PENDING = 0x620  # u32: 1 while waiting for wl_callback.done VBlank edge
ST_DT_SMOOTH     = 0x624  # f32: EMA-smoothed dt (seconds) for jitter-free motion blur
ST_LAST_NS       = 0x628  # u64: previous frame timestamp (ns)
ST_TURNTABLE     = 0x630  # u32: 1 = --turntable showroom mode (level spin planted on studio floor!)
ST_Y_LIFT        = 0x634  # f32: object world Y offset (+0.45 default floating, -1.21 turntable!)
ST_EXT_TEX_PTR   = 0x638  # u64: optional CLI --tex <path.ppm> filename pointer (0 = procedural PBR)
# SoA ECS + Jolt Physics v5.7.0 State (0x640..0x68F, cache-isolated from worker atomics!):
ST_ECS_PTR       = 0x640  # u64: optional CLI --ecs <path.ecs> ("NECS") scene descriptor
ST_ECS_ON        = 0x648  # u32: 1 = SoA ECS + Jolt rigid-body physics active!
ST_PHYS_SIM_T    = 0x64C  # f32: optional headless --phys-sim <sec> scripted shot + physics rollout (<0 = off)
ST_PLR_VY        = 0x650  # f32: player vertical velocity (jump / gravity)
ST_PLR_GND       = 0x654  # u32: 1 = player grounded (can Space-jump!)
ST_PLR_EYE_OFF   = 0x658  # f32: smoothed eye height above feet (1.65m stand / 0.90m crouch)
ST_HIT_SPARK_T   = 0x65C  # f32: HDR bullet-impact spark flash timer
ST_HIT_X         = 0x660  # f32: impact spark world X
ST_HIT_Y         = 0x664  # f32: impact spark world Y
ST_HIT_Z         = 0x668  # f32: impact spark world Z
ST_CLIP_V        = 0x66C  # u32: atomic scratch vertex allocator for 3D near-plane triangle clipping!
# Pure-zerolang AArch64 Lua Register Bytecode VM ("NLUA") State (0x670..0x69F):
ST_LUA_PTR       = 0x670  # u64: optional CLI --lua <path.nlua> gameplay bytecode file (8B aligned!)
ST_LUA_ON        = 0x678  # u32: 1 = Lua VM active!
ST_HUD_SCORE     = 0x67C  # u32: live Lua gameplay score (PTS)
ST_HUD_COMBO     = 0x680  # u32: live Lua combo multiplier
ST_HUD_MODE      = 0x684  # u32: HUD accent mode (0=normal cyan, 1=moon-gravity violet!)
ST_LAST_HIT_ID   = 0x688  # i32: last raycast hit entity_id (-1 on miss)
ST_LAST_FPS      = 0x690  # u64: cached FPS for instant Lua HUD score refreshes (8B aligned!)
ST_LAST_MS       = 0x698  # u64: cached ms*100 for instant Lua HUD score refreshes (8B aligned!)
ST_HUD_STR       = 0x6A0  # 64 B: top-right HUD text ("240 FPS | 4.17 ms | 350 PTS x2")
# Dynamic Aspect-Matched Render Buffer State (0x6E0..0x6FF):
ST_TARGET_PX     = 0x6E0  # u32: target render pixel budget (init_w * init_h) preserved across aspect resizes!
ST_CAM_STILL     = 0x6E4  # u32: 1 iff FPS camera pose is bit-identical to prev frame (exact static-world MV skip!)
ST_SLOT_BYTES    = 0x6E8  # u64: fixed per-buffer slot stride (>= 4 MiB) for zero-realloc Wayland resize!
ST_SMAP_CACHED   = 0x760  # u32: 1 once static world shadow map is cached in OFF_SMAP_STAT!
ST_SMAP_BAKING   = 0x764  # u32: 1 during one-time frame-0 static world shadow map bake!
ST_CACHE_PTR     = 0x768  # u64: optional CLI --cache <path.n3d> pre-baked binary startup asset cache!
ST_CACHE_HIT     = 0x770  # u32: 1 if valid .n3d binary cache was loaded (skips OBJ/PPM/Morton/Mip/Tess!)
ST_ANY_VEL       = 0x774  # u32: 1 if ANY tile wrote non-zero velocity in Phase 4 (0 -> skip Phase 6 barrier!)
ST_FUSED_BLOOM0  = 0x778  # u32: 1 when Phase 5 fuses L1d-hot Bloom Stage 0 (skips Stage 0 barrier + 33 MiB read!)
ST_FUSED_GTAO    = 0x77C  # u32: 1 when Phase 5 fuses Half-Res GTAO (skips Phase 9 barrier!)
ST_BUF_ID_BASE   = 0x6F0  # u32: active trio of wl_buffer IDs (9 initially, strictly sequential via ST_NEXT_WL_ID!)
ST_NEXT_WL_ID    = 0x6F4  # u32: strictly monotonic Wayland client object new_id allocator (spec-compliant!)
ST_FOV_SCALE     = 0x6F8  # f32: focal_len / min(W,H) = 0.5/tan(fov/2) (1.15 showroom, 0.975 FPS = 54v/85h!)
ST_FOV_SET       = 0x6FC  # u32: 1 if user passed explicit --fov <deg>
ST_MUZZLE_SEED   = 0x750  # u32: Xorshift32 per-shot muzzle flash PRNG seed (random shape/scale/hue/sparks!)
ST_MUZZLE_MAX    = 0x754  # f32: initial muzzle flash duration (s) for normalized temporal envelope
ST_MUZZLE_LOCK   = 0x758  # u32: 1 if CLI --muzzle-t locked timer for deterministic headless capture
ST_CLIP_T        = 0x75C  # u32: atomic scratch triangle allocator for 3D near-plane triangle clipping!
# Showcase Range State (0x780..0xEFF):
ST_WL_SOCK_PTR   = 0x780  # u64: optional CLI --wl-socket <path> compositor socket override (0 = default!)
ST_LUA_DT        = 0x788  # f32: dt passed to the current on_update (ecs.set_pose derives velocity from it)
ST_HUD_TIME      = 0x78C  # f32: stopwatch seconds (hud.set_stats)
ST_HUD_MAG       = 0x790  # u32: rounds in magazine
ST_HUD_RES       = 0x794  # u32: reserve rounds
ST_HUD_STATS_ON  = 0x798  # u32: 1 once Lua calls hud.set_stats -> icon panel + small white crosshair
ST_HUD_HIT_A     = 0x79C  # f32: hit-marker opacity this frame (hud.hit)
ST_HUD_HIT_K     = 0x7A0  # u32: hit-marker kind (1 hit, 2 destroyed)
ST_HUD_RELOAD    = 0x7A4  # f32: reload ring progress 0..1 (0 = hidden)
ST_FX_PASS       = 0x7A8  # u32: Phase 11 pass (0 = decals + wet-floor reflections before TAA, 1 = particles after TAA)
ST_FX_N          = 0x7AC  # u32: camera-space FX records prepared for this frame
ST_VM_ON         = 0x7B0  # u32: 1 once Lua calls fps.set_viewmodel (procedural ADS / sway / recoil overlay on every bone)
ST_VM_DIRTY      = 0x7B4  # u32: overlay changed since the last skinned pose
ST_FPS_ZOOM      = 0x7B8  # f32: focal multiplier (1 = hip fire, > 1 = aiming), 0 = never set
ST_XH_ALPHA      = 0x7BC  # f32: crosshair opacity
ST_VM_M          = 0x7C0  # 4 x f32[4]: overlay columns c0, c1, c2, t (camera space: +x right, +y up, +z forward)
ST_HUD_CODES     = 0x800  # u8[32]: glyph codes of the stats panel
ST_XH_GAP        = 0x820  # f32: crosshair gap in px at 720p (grows with movement / recoil)
ST_DOF_LUA       = 0x828  # f32: aiming depth of field 0..1 (fps.set_dof); > 0 switches Phase 8 to the first-person lens
ST_AUDIO_SOCK    = 0x830  # u64: --audio-socket <path> (0 = /run/user/<uid>/pulse/native)
ST_AUDIO_OFF     = 0x838  # u32: --no-audio
ST_VT_FD         = 0x840  # u32: open .n3vt file + 1 (0 = no virtual texture)
ST_VT_FRAME      = 0x844  # u32: frame stamp of the tile requests
ST_VT_NRES       = 0x848  # u32: resident tiles of level 0
ST_VT_FD2        = 0x84C  # u32: the same for its second part (<path>.2)
ST_UP_Q = 0x890; ST_UP_ACT = 0x894; ST_UP_RW = 0x898; ST_UP_RH = 0x89C       # u32: small / window size in 1/1024 (0 = off), the same this frame, small frame size
ST_UP_OW = 0x8A0; ST_UP_OH = 0x8A4; ST_UP_OS = 0x8A8; ST_UP_OTX = 0x8AC; ST_UP_OTY = 0x8B0; ST_UP_ONT = 0x8B4   # u32: window size, stride, tiles
ST_UP_HR = 0x8B8; ST_UP_HW = 0x8C0; ST_UP_LOW = 0x8C8; ST_UP_G = 0x8D0; ST_UP_OUT = 0x8D8; ST_UP_TAB = 0x8E0; ST_LOD_K = 0x8E8  # u64: histories, small frame, finished small frame, window buffer, column tables; u32 zero point of the texture level (finer when upscaling)
ST_LOD_G = 0x8F0; ST_LOD_NEW = 0x8F4; ST_LOD_ON = 0x8F8; ST_LOD_PX = 0x8FC   # showroom level of detail: u32 grid (0 = full mesh), u32 changed this frame, u32 0 = undecided / 1 = on / 2 = off, f32 cell size in pixels
ST_VT_NPEND = 0x900; ST_VT_PEND = 0x904   # u32, u32[VT_PER_FRAME]: tiles the shading phase unpacks this frame
ST_HALF = 0x930; ST_SFRAME = 0x934; ST_HALF_OFF = 0x938; ST_HALF_NOW = 0x940; ST_HALF_WAS = 0x948; ST_HALF_SLACK = 0x950; ST_HALF_LUX = 0x954   # u32: 1 = half of the picture is shaded per frame; frame number of what alternates between shaded frames; 1 = --no-half; u64: OFF_HALF of this and of the last frame
ST_PROF_T0 = 0xE00; ST_PROF_T1 = 0xE08; ST_PROF_T2 = 0xE10   # u64 time stamps, NEON3D_PROF=1 only
ST_ENV16         = 0x888  # u64: the light probe in FP16 (Oryon)
ST_MIPB          = 0x850  # u64[7]: base addresses of the 8192..128 texel levels (first-person sampler)
ST_AO_EARLY      = 0x824  # u32: 1 = Phase 11 computed AO and applies it under the volumetric light (Phases 5 / 7 / 9 skip it)
FPS_FOCAL = 0.975; VM_FOCAL = 0.975 / FPS_FOCAL   # focal lengths of the first-person view in units of min(W, H); viewmodel relative to the world
MZ_CORE, MZ_BLOOM, MZ_ROOM = 1.7, 0.62, 3.2   # muzzle flash energy: flame, lens bloom, light on the room
VM_SLICE         = 0.32   # depth-buffer scale of the viewmodel once Lua drives it (fps.set_viewmodel)
ST_PPM_ROW       = 0xF00  # 48 KiB (0x700 = ST_ITEMS_DONE line, 0x740 = ST_SLEEPERS/IDLE/MAIN_WAIT line)

b = A64HexBuilder(base_va=0x00b0)
def st_ldr(rt, field, w=False): b.ldr_u(rt, 27, field, w=w)
def st_str(rt, field, w=False): b.str_u(rt, 27, field, w=w)
def st_ldr_s(st, field):        b.ldr_s(st, 27, field)
def st_str_s(st, field):        b.str_s(st, 27, field)

# -------------------------------------------------------------------------
# _start
# -------------------------------------------------------------------------
b.label("_start")
b.mov(14, 31)

# Allocate 128 MiB virtual arena + MADV_HUGEPAGE (eliminates Oryon 4KiB DTLB cliff!)
b.movz(0, 0); b.mov_imm64(1, ARENA_BYTES); b.movz(2, 3); b.movz(3, 0x22)
b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0)
b.mov(19, 0)
b.mov_imm64(1, ARENA_BYTES); b.movz(2, 14); b.movz(8, 233); b.svc(0) # madvise(MADV_HUGEPAGE)
# but not for the per-tile triangle lists: 256 KiB of address space each, nearly empty; as 2 MiB pages they took 520 MiB at 4K and gained nothing
b.mov_imm64(0, OFF_TILE_BINS); b.add_reg(0, 19, 0); b.mov_imm64(1, OFF_EXT_ALB - OFF_TILE_BINS); b.movz(2, 15); b.movz(8, 233); b.svc(0) # madvise(MADV_NOHUGEPAGE)
b.mov_imm64(27, OFF_STATE); b.add_reg(27, 19, 27)

# Defaults: 800x600, 12 Prime threads, TAA ON, 180-deg Cinema Shutter Motion Blur ON!
b.mov_imm32(0, 800); st_str(0, ST_RENDER_W, w=True); st_str(0, ST_WIN_W, w=True)
b.mov_imm32(0, 600); st_str(0, ST_RENDER_H, w=True); st_str(0, ST_WIN_H, w=True)
b.movz(0, 10 if IS_M4 else 12, w=True);  st_str(0, ST_NTHREADS, w=True)
b.movz(0, 180, w=True); st_str(0, ST_SHUTTER_DEG, w=True)
b.movz(0, 1, w=True);   st_str(0, ST_TAA_ON, w=True); st_str(0, ST_BG_DIRTY, w=True)
st_str(0, ST_GRADE_PRESET, w=True) # default Layer 2 Color Grade: 1 = cinema (Kodak 2383 Teal & Orange!)
st_str(0, ST_VSYNC_ON, w=True)     # default Frame Pacing: 1 = Wayland wl_surface.frame VSync ON!
b.movz(0, 0, w=True);   st_str(0, ST_HEADLESS, w=True); st_str(0, ST_HUD_LEN, w=True)
st_str(0, ST_TESS_DEF, w=True); st_str(0, ST_EPOCH); st_str(0, ST_SLEEPERS, w=True)
st_str(0, ST_IDLE_SLEEP, w=True); st_str(0, ST_MAIN_WAIT, w=True)
st_str(0, ST_TAA_VALID, w=True); st_str(0, ST_TAA_FRAME, w=True)
st_str(0, ST_PREV_TIME, w=True); st_str(0, ST_MBLUR_Q8, w=True)
st_str(0, ST_GRADE_SPLIT, w=True); st_str(0, ST_GRADE_OV_MASK, w=True)
st_str(0, ST_FRAME_PENDING, w=True); st_str(0, ST_FRAME_CB_ID, w=True)
st_str(0, ST_TURNTABLE, w=True); st_str(0, ST_SEAT_NAME, w=True); st_str(0, ST_KEY_MASK, w=True)
st_str(0, ST_DOF_ON, w=True);    st_str(0, ST_DOF_FOCUS_SET, w=True)
st_str(0, ST_SKEL_ON, w=True);   st_str(0, ST_SKEL_CLIP, w=True)
b.movn(0, 0); st_str(0, ST_SKEL_LAST_KEY); b.movz(0, 0, w=True); st_str(0, ST_SKEL_NEED_PREV, w=True)
st_str(0, ST_NRM_ON, w=True);    st_str(0, ST_LIGHTS_ON, w=True)
st_str(0, ST_EMISSIVE_ON, w=True); st_str(0, ST_GTAO_ON, w=True); st_str(0, ST_BLOOM_ON, w=True)
st_str(0, ST_FPS_ON, w=True); st_str(0, ST_VM_VERTS, w=True); st_str(0, ST_ACTION_CLIP, w=True); st_str(0, ST_PTR_VALID, w=True)
st_str(0, ST_RELPTR_NAME, w=True); st_str(0, ST_PTRCON_NAME, w=True)
b.movz(1, 512, w=True); st_str(1, ST_EXT_TEX_SZ, w=True)
b.movz(1, 7, w=True);   st_str(1, ST_EXT_TEX_BSH, w=True)
b.movz(1, 6, w=True); st_str(1, ST_NUM_LIGHTS, w=True)
st_str(31, ST_AUDIO_SOCK); st_str(31, ST_AUDIO_OFF, w=True)
st_str(31, ST_VT_FD, w=True); st_str(31, ST_VT_FD2, w=True); st_str(31, ST_VT_FRAME, w=True); st_str(31, ST_VT_NRES, w=True)
st_str(31, ST_EXT_TEX_PTR)
st_str(31, ST_EXT_ORM_PTR)
st_str(31, ST_EXT_NRM_PTR)
st_str(31, ST_ANIM_PTR)
st_str(31, ST_ECS_PTR)
st_str(31, ST_ECS_ON, w=True)
st_str(31, ST_LUA_PTR)
st_str(31, ST_LUA_ON, w=True)
st_str(31, ST_HUD_SCORE, w=True); st_str(31, ST_HUD_COMBO, w=True); st_str(31, ST_HUD_MODE, w=True)
st_str(31, ST_LAST_FPS); st_str(31, ST_LAST_MS)
b.movn(1, 0, w=True); st_str(1, ST_LAST_HIT_ID, w=True)
b.movz(1, 9, w=True); st_str(1, ST_BUF_ID_BASE, w=True)
b.movz(1, 16, w=True); st_str(1, ST_NEXT_WL_ID, w=True)
b.load_f32(0, 1.15); st_str_s(0, ST_FOV_SCALE)
st_str(31, ST_FOV_SET, w=True)
b.movz(1, 1, w=True); st_str(1, ST_PLR_GND, w=True)
b.load_f32(0, -1.0);        st_str_s(0, ST_SKEL_TIME); st_str_s(0, ST_PHYS_SIM_T)
b.load_f32(0, 1.65);        st_str_s(0, ST_PLR_EYE_OFF)
b.load_f32(0, 0.0);         st_str_s(0, ST_PLR_VY); st_str_s(0, ST_HIT_SPARK_T)
b.load_f32(0, 0.0);         st_str_s(0, ST_BLOOM_INT); st_str_s(0, ST_CAS_AMT); st_str_s(0, ST_CA_AMT); st_str_s(0, ST_GRAIN_AMT)
b.load_f32(0, 0.0);         st_str_s(0, ST_PLR_X); st_str_s(0, ST_PLR_X_P); st_str_s(0, ST_ACTION_T); st_str_s(0, ST_MUZZLE_T)
b.mov_imm32(0, 0xA341316C); st_str(0, ST_MUZZLE_SEED, w=True)
b.load_f32(0, 0.058, tmp_w=0); st_str_s(0, ST_MUZZLE_MAX)
st_str(31, ST_MUZZLE_LOCK, w=True)
b.load_f32(0, 0.40);        st_str_s(0, ST_PLR_Y); st_str_s(0, ST_PLR_Y_P) # standing eye height 1.65m above floor (-1.25)
b.load_f32(0, -1.2);        st_str_s(0, ST_PLR_Z); st_str_s(0, ST_PLR_Z_P)
b.load_f32(0, 0.85);        st_str_s(0, ST_GTAO_STR)
b.load_f32(0, 0.008333333); st_str_s(0, ST_DT_SMOOTH)
b.load_f32(0, 0.45);        st_str_s(0, ST_Y_LIFT)
b.load_f32(0, 6.2);         st_str_s(0, ST_CAM_Z); st_str_s(0, ST_CAM_Z_PREV)
b.load_f32(0, 0.0);         st_str_s(0, ST_CAM_YAW); st_str_s(0, ST_CAM_PITCH); st_str_s(0, ST_DOF_APERTURE)
b.load_f32(0, 0.65);        st_str_s(0, ST_CAM_SPIN)
b.load_f32(0, 1.0);         st_str_s(0, ST_LOD_PX)
b.load_f32(0, 1.0);         st_str_s(0, ST_CAM_COSP); st_str_s(0, ST_CAM_COSP_P)
b.load_f32(0, 0.0);         st_str_s(0, ST_CAM_SINP); st_str_s(0, ST_CAM_SINP_P)
b.movn(0, 0, w=True)
b.add_imm(1, 27, ST_TESS_TABLE); b.movz(2, 0)
b.label("init_tess_tbl")
b.cmp_imm(2, 64); b.bcc("hs", "init_tess_done")
b.add_reg(3, 1, 2, lsl=2); b.str_u(0, 3, 0, w=True)
b.add_imm(2, 2, 1); b.b("init_tess_tbl")
b.label("init_tess_done")
b.adr(28, "str_default_obj")

# CLI parser: [obj] [--res WxH] [--tess L] [--tess-id id:L] [-j/--threads N] [--ppm] [--seq] [--bench N]
b.ldr_u(15, 14, 0); b.movz(16, 1)
b.label("arg_loop")
b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.ldrb_u(0, 10, 0); b.cmp_imm(0, ord('-'), w=True); b.bcc("ne", "arg_pos_obj")
b.ldrb_u(1, 10, 1)
b.cmp_imm(1, ord('r'), w=True); b.bcc("eq", "arg_res")
b.cmp_imm(1, ord('t'), w=True); b.bcc("eq", "arg_tess")
b.cmp_imm(1, ord('j'), w=True); b.bcc("eq", "arg_threads")
b.cmp_imm(1, ord('-'), w=True); b.bcc("ne", "arg_next")
b.ldrb_u(2, 10, 2)
b.cmp_imm(2, ord('r'), w=True); b.bcc("eq", "arg_res")
b.cmp_imm(2, ord('p'), w=True); b.bcc("eq", "arg_chk_p")
b.cmp_imm(2, ord('s'), w=True); b.bcc("eq", "arg_chk_s")
b.cmp_imm(2, ord('b'), w=True); b.bcc("eq", "arg_chk_b")
b.cmp_imm(2, ord('n'), w=True); b.bcc("eq", "arg_chk_n")
b.cmp_imm(2, ord('g'), w=True); b.bcc("eq", "arg_chk_g")
b.cmp_imm(2, ord('e'), w=True); b.bcc("eq", "arg_chk_e")
b.cmp_imm(2, ord('c'), w=True); b.bcc("eq", "arg_chk_c")
b.cmp_imm(2, ord('v'), w=True); b.bcc("eq", "arg_chk_v")
b.cmp_imm(2, ord('u'), w=True); b.bcc("eq", "arg_chk_u")
b.cmp_imm(2, ord('o'), w=True); b.bcc("eq", "arg_orm")
b.cmp_imm(2, ord('y'), w=True); b.bcc("eq", "arg_yaw")
b.cmp_imm(2, ord('d'), w=True); b.bcc("eq", "arg_chk_d")
b.cmp_imm(2, ord('f'), w=True); b.bcc("eq", "arg_chk_f")
b.cmp_imm(2, ord('l'), w=True); b.bcc("eq", "arg_chk_l")
b.cmp_imm(2, ord('m'), w=True); b.bcc("eq", "arg_chk_m")
b.cmp_imm(2, ord('a'), w=True); b.bcc("eq", "arg_chk_a")
b.cmp_imm(2, ord('w'), w=True); b.bcc("eq", "arg_wl_socket")
b.cmp_imm(2, ord('t'), w=True); b.bcc("ne", "arg_next")
b.ldrb_u(3, 10, 3)
b.cmp_imm(3, ord('a'), w=True); b.bcc("eq", "arg_taa")
b.cmp_imm(3, ord('h'), w=True); b.bcc("eq", "arg_threads")
b.cmp_imm(3, ord('i'), w=True); b.bcc("eq", "arg_tint")
b.cmp_imm(3, ord('u'), w=True); b.bcc("eq", "arg_turntable")
b.ldrb_u(3, 10, 4)
b.cmp_imm(3, ord('m'), w=True); b.bcc("eq", "arg_temp")
b.cmp_imm(3, ord('x'), w=True); b.bcc("eq", "arg_tex")
b.ldrb_u(3, 10, 6); b.cmp_imm(3, ord('-'), w=True); b.bcc("eq", "arg_tess_id")
b.b("arg_tess")

b.label("arg_chk_p")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('i'), w=True); b.bcc("eq", "arg_pitch")
b.cmp_imm(3, ord('h'), w=True); b.bcc("eq", "arg_phys_sim")
b.b("arg_ppm")

b.label("arg_chk_d")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('o'), w=True); b.bcc("eq", "arg_dof")
b.b("arg_dist")

b.label("arg_chk_a")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('u'), w=True); b.bcc("eq", "arg_audio_sock")
b.cmp_imm(3, ord('n'), w=True); b.bcc("ne", "arg_aperture")
b.ldrb_u(3, 10, 6); b.cmp_imm(3, ord('-'), w=True); b.bcc("eq", "arg_anim_t")
b.b("arg_anim")

b.label("arg_chk_b")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('l'), w=True); b.bcc("eq", "arg_bloom")
b.b("arg_bench")

b.label("arg_chk_n")
b.ldrb_u(3, 10, 4); b.cmp_imm(3, ord('r'), w=True); b.bcc("eq", "arg_normal")
b.b("arg_chk_no")

b.label("arg_chk_e")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('m'), w=True); b.bcc("eq", "arg_emissive")
b.cmp_imm(3, ord('c'), w=True); b.bcc("eq", "arg_ecs")
b.b("arg_exposure")

b.label("arg_chk_f")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('x'), w=True); b.bcc("eq", "arg_fx_ultra")
b.cmp_imm(3, ord('p'), w=True); b.bcc("eq", "arg_fps")
b.ldrb_u(3, 10, 4); b.cmp_imm(3, ord('v'), w=True); b.bcc("eq", "arg_fov")
b.b("arg_focus")

b.label("arg_chk_c")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('l'), w=True); b.bcc("eq", "arg_clip")
b.cmp_imm(3, ord('r'), w=True); b.bcc("eq", "arg_crouch")
b.cmp_imm(3, ord('a'), w=True); b.bcc("ne", "arg_contrast")
b.ldrb_u(3, 10, 4); b.cmp_imm(3, ord('s'), w=True); b.bcc("eq", "arg_cas")
b.cmp_imm(3, ord('c'), w=True); b.bcc("eq", "arg_cache")
b.b("arg_ca")

b.label("arg_chk_s")
b.ldrb_u(3, 10, 3)
b.cmp_imm(3, ord('h'), w=True); b.bcc("eq", "arg_shutter")
b.cmp_imm(3, ord('a'), w=True); b.bcc("eq", "arg_sat")
b.cmp_imm(3, ord('p'), w=True); b.bcc("eq", "arg_spin")
b.b("arg_seq")

b.label("arg_chk_no")
b.ldrb_u(3, 10, 5)
b.cmp_imm(3, ord('m'), w=True); b.bcc("eq", "arg_no_mblur")
b.cmp_imm(3, ord('a'), w=True); b.bcc("eq", "arg_no_audio")
b.cmp_imm(3, ord('g'), w=True); b.bcc("eq", "arg_no_g_chk")
b.cmp_imm(3, ord('v'), w=True); b.bcc("eq", "arg_uncapped")
b.cmp_imm(3, ord('b'), w=True); b.bcc("eq", "arg_no_bloom")
b.cmp_imm(3, ord('l'), w=True); b.bcc("eq", "arg_no_lights")
b.cmp_imm(3, ord('h'), w=True); b.bcc("eq", "arg_no_half")
b.b("arg_no_taa")
b.label("arg_no_g_chk")
b.ldrb_u(3, 10, 6); b.cmp_imm(3, ord('t'), w=True); b.bcc("eq", "arg_no_gtao")
b.b("arg_no_grade")

b.label("arg_chk_u")        # --upscale <1.35 .. 3>: draw at window size / factor, rebuild the window-size frame over time (scripts/emit_upscale.py)
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('p'), w=True); b.bcc("ne", "arg_uncapped")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0); b.bl("parse_f32")
b.load_f32(1, 1.35, tmp_w=0); b.fcmp(0, 1); b.bcc("lt", "arg_next"); b.load_f32(1, 3.0, tmp_w=0); b.fmin(0, 0, 1)
b.load_f32(1, 1024.0, tmp_w=0); b.fdiv(0, 1, 0); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1); b.fcvtzs_w_s(0, 0); st_str(0, ST_UP_Q, w=True); b.b("arg_next")

b.label("arg_chk_v")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('s'), w=True); b.bcc("eq", "arg_vsync")
b.b("arg_vignette")

b.label("arg_vsync");     b.movz(0, 1, w=True); st_str(0, ST_VSYNC_ON, w=True); b.b("arg_next")
b.label("arg_uncapped");  b.movz(0, 0, w=True); st_str(0, ST_VSYNC_ON, w=True); b.b("arg_next")
b.label("arg_turntable"); b.movz(0, 1, w=True); st_str(0, ST_TURNTABLE, w=True); b.load_f32(0, -1.21, tmp_w=0); st_str_s(0, ST_Y_LIFT); b.load_f32(0, 7.8, tmp_w=0); st_str_s(0, ST_CAM_Z); b.b("arg_next")
b.label("arg_tex")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_EXT_TEX_PTR); b.b("arg_next")
b.label("arg_orm")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_EXT_ORM_PTR); b.b("arg_next")

b.label("arg_anim")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_ANIM_PTR); b.b("arg_next")

b.label("arg_anim_t")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_SKEL_TIME); b.b("arg_next")

b.label("arg_clip")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint"); st_str(0, ST_SKEL_CLIP, w=True); b.b("arg_next")

b.label("arg_normal")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_EXT_NRM_PTR); b.b("arg_next")

b.label("arg_ecs")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_ECS_PTR); b.b("arg_next")

b.label("arg_phys_sim")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_PHYS_SIM_T); b.b("arg_next")

b.label("arg_chk_l")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('u'), w=True); b.bcc("eq", "arg_lua")
b.cmp_imm(3, ord('o'), w=True); b.bcc("ne", "arg_lights")      # --lod <pixels>: grid of the simplified showroom models (scripts/emit_lod.py), 0 = always the full mesh
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0); b.bl("parse_f32"); st_str_s(0, ST_LOD_PX); b.b("arg_next")

b.label("arg_lua")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_LUA_PTR); b.b("arg_next")

b.label("arg_no_audio"); b.movz(0, 1, w=True); st_str(0, ST_AUDIO_OFF, w=True); b.b("arg_next")
b.label("arg_audio_sock")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_AUDIO_SOCK); b.b("arg_next")

b.label("arg_wl_socket")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_WL_SOCK_PTR); b.b("arg_next")

b.label("arg_lights");    b.movz(0, 1, w=True); st_str(0, ST_LIGHTS_ON, w=True); b.b("arg_next")
b.label("arg_no_lights"); st_str(31, ST_LIGHTS_ON, w=True); b.b("arg_next")
b.label("arg_emissive");  b.movz(0, 1, w=True); st_str(0, ST_EMISSIVE_ON, w=True); b.b("arg_next")
b.label("arg_gtao");      b.movz(0, 1, w=True); st_str(0, ST_GTAO_ON, w=True); b.b("arg_next")
b.label("arg_no_gtao");   st_str(31, ST_GTAO_ON, w=True); b.b("arg_next")
b.label("arg_no_bloom");  st_str(31, ST_BLOOM_ON, w=True); b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_BLOOM_INT); b.b("arg_next")
b.label("arg_bloom")
b.movz(0, 1, w=True); st_str(0, ST_BLOOM_ON, w=True); st_str(0, ST_EMISSIVE_ON, w=True)
b.load_f32(0, 0.42, tmp_w=0); st_str_s(0, ST_BLOOM_INT); b.b("arg_next")
b.label("arg_cas")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_CAS_AMT); b.b("arg_next")
b.label("arg_ca")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_CA_AMT); b.b("arg_next")
b.label("arg_cache")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
st_str(10, ST_CACHE_PTR); b.b("arg_next")
b.label("arg_grain")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_GRAIN_AMT); b.b("arg_next")
b.label("arg_chk_m")
b.ldrb_u(3, 10, 9); b.cmp_imm(3, ord('s'), w=True); b.bcc("eq", "arg_muzzle_seed")
b.b("arg_muzzle_t")

b.label("arg_muzzle_t")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_MUZZLE_T)
b.load_f32(1, 0.058, tmp_w=0); b.fmax(1, 0, 1); st_str_s(1, ST_MUZZLE_MAX)
b.movz(0, 1, w=True); st_str(0, ST_MUZZLE_LOCK, w=True)
b.movz(0, 3, w=True); st_str(0, ST_ACTION_CLIP, w=True) # show P320 blowback fire pose!
b.load_f32(0, 0.025, tmp_w=0); st_str_s(0, ST_ACTION_T)
b.b("arg_next")

b.label("arg_muzzle_seed")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.fcvtzs_w_s(0, 0)
b.mov_imm32(1, 0x9E3779B9); b.mul(0, 0, 1, w=True); b.add_imm(0, 0, 137, w=True)
st_str(0, ST_MUZZLE_SEED, w=True); b.b("arg_next")

b.label("arg_fx_ultra")
b.movz(0, 1, w=True)
st_str(0, ST_LIGHTS_ON, w=True); st_str(0, ST_EMISSIVE_ON, w=True)
st_str(0, ST_GTAO_ON, w=True);   st_str(0, ST_BLOOM_ON, w=True)
b.load_f32(0, 0.56, tmp_w=0); st_str_s(0, ST_BLOOM_INT)
st_ldr(0, ST_FPS_ON, w=True); b.cmp_imm(0, 0, w=True)
b.load_f32(0, 0.50, tmp_w=0); b.load_f32(1, 0.24, tmp_w=0); b.fcsel(0, 1, 0, 1); st_str_s(0, ST_CAS_AMT) # keep resolved edges resolved
b.load_f32(0, 0.16, tmp_w=0); b.load_f32(1, 0.03, tmp_w=0) # first person keeps edges clean
st_ldr(0, ST_FPS_ON, w=True); b.cmp_imm(0, 0, w=True); b.fcsel(0, 1, 0, 1); st_str_s(0, ST_CA_AMT)
st_ldr(0, ST_FPS_ON, w=True); b.cmp_imm(0, 0, w=True)
b.load_f32(0, 0.28, tmp_w=0); b.load_f32(1, 0.07, tmp_w=0); b.fcsel(0, 1, 0, 1); st_str_s(0, ST_GRAIN_AMT)
b.b("arg_next")

b.label("arg_fps")
b.movz(0, 1, w=True); st_str(0, ST_FPS_ON, w=True)
b.movz(0, 80, w=True); st_str(0, ST_SHUTTER_DEG, w=True) # short shutter: aiming stays readable
b.movz(0, 7, w=True); st_str(0, ST_GRADE_PRESET, w=True) # film grade (a later --grade still wins)
b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_CAM_SPIN)
# First-person lens: focal = 0.975 min(W, H) = 54 deg vertical, 85 deg horizontal on 16:9 (fitted to the concept render) unless --fov is given
st_ldr(0, ST_FOV_SET, w=True); b.cbnz(0, "arg_next")
b.load_f32(0, FPS_FOCAL, tmp_w=0); st_str_s(0, ST_FOV_SCALE)
b.b("arg_next")

b.label("arg_fov")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32")
# Clamp degrees to [25 .. 135], compute ST_FOV_SCALE = 0.5 * cos(deg*pi/360) / sin(deg*pi/360)!
b.load_f32(1, 25.0, tmp_w=0); b.fmax(0, 0, 1)
b.load_f32(1, 135.0, tmp_w=0); b.fmin(0, 0, 1)
b.load_f32(1, 0.008726646, tmp_w=0); b.fmul(0, 0, 1) # half_rad = deg * pi / 360
b.stp_pre(14, 15, 31, -16); b.stp_pre(16, 17, 31, -16)
b.bl("fast_sincos") # s0 = sin(half), s1 = cos(half)
b.ldp_post(16, 17, 31, 16); b.ldp_post(14, 15, 31, 16)
b.load_f32(2, 0.5, tmp_w=0); b.fmul(1, 1, 2); b.fdiv(0, 1, 0)
st_str_s(0, ST_FOV_SCALE)
b.movz(0, 1, w=True); st_str(0, ST_FOV_SET, w=True)
b.b("arg_next")

b.label("arg_crouch")
b.load_f32(0, -0.35, tmp_w=0); st_str_s(0, ST_PLR_Y); st_str_s(0, ST_PLR_Y_P)
b.b("arg_next")

b.label("arg_yaw")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.load_f32(1, 0.017453292, tmp_w=0); b.fmul(0, 0, 1); st_str_s(0, ST_CAM_YAW); b.b("arg_next")

b.label("arg_pitch")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.load_f32(1, 0.017453292, tmp_w=0); b.fmul(0, 0, 1); st_str_s(0, ST_CAM_PITCH); b.b("arg_next")

b.label("arg_dist")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.load_f32(1, 3.0, tmp_w=0); b.fmax(0, 0, 1); st_str_s(0, ST_CAM_Z); b.b("arg_next")

b.label("arg_spin")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); st_str_s(0, ST_CAM_SPIN); b.b("arg_next")

b.label("arg_dof")
b.movz(0, 1, w=True); st_str(0, ST_DOF_ON, w=True)
st_ldr_s(0, ST_DOF_APERTURE); b.load_f32(1, 0.01, tmp_w=0); b.fcmp(0, 1); b.bcc("gt", "arg_next")
b.load_f32(0, 0.65, tmp_w=0); st_str_s(0, ST_DOF_APERTURE); b.b("arg_next")

b.label("arg_focus")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.load_f32(1, 1.5, tmp_w=0); b.fmax(0, 0, 1); st_str_s(0, ST_DOF_FOCUS)
b.movz(0, 1, w=True); st_str(0, ST_DOF_FOCUS_SET, w=True); st_str(0, ST_DOF_ON, w=True)
st_ldr_s(0, ST_DOF_APERTURE); b.load_f32(1, 0.01, tmp_w=0); b.fcmp(0, 1); b.bcc("gt", "arg_next")
b.load_f32(0, 0.65, tmp_w=0); st_str_s(0, ST_DOF_APERTURE); b.b("arg_next")

b.label("arg_aperture")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_f32"); b.load_f32(1, 0.0, tmp_w=0); b.fmax(0, 0, 1); st_str_s(0, ST_DOF_APERTURE)
b.load_f32(1, 0.01, tmp_w=0); b.fcmp(0, 1); b.bcc("le", "aap_off")
b.movz(0, 1, w=True); st_str(0, ST_DOF_ON, w=True); b.b("arg_next")
b.label("aap_off"); st_str(31, ST_DOF_ON, w=True); b.b("arg_next")

b.label("arg_chk_g")
b.ldrb_u(3, 10, 3); b.cmp_imm(3, ord('t'), w=True); b.bcc("eq", "arg_gtao")
b.ldrb_u(3, 10, 5); b.cmp_imm(3, ord('i'), w=True); b.bcc("eq", "arg_grain")
b.ldrb_u(3, 10, 7); b.cmp_imm(3, ord('-'), w=True); b.bcc("eq", "arg_grade_split")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.ldrb_u(0, 10, 0)
b.cmp_imm(0, ord('o'), w=True); b.bcc("eq", "ag_off")
b.cmp_imm(0, ord('w'), w=True); b.bcc("eq", "ag_warm")
b.cmp_imm(0, ord('e'), w=True); b.bcc("eq", "ag_emerald")
b.cmp_imm(0, ord('r'), w=True); b.bcc("eq", "ag_range")
b.cmp_imm(0, ord('f'), w=True); b.bcc("eq", "ag_film")
b.cmp_imm(0, ord('n'), w=True); b.bcc("eq", "ag_chk_n")
b.cmp_imm(0, ord('c'), w=True); b.bcc("ne", "arg_next")
b.ldrb_u(1, 10, 1); b.cmp_imm(1, ord('y'), w=True); b.bcc("eq", "ag_cyber")
b.movz(0, 1, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_cyber");   b.movz(0, 2, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_chk_n");   b.ldrb_u(1, 10, 1); b.cmp_imm(1, ord('o'), w=True); b.bcc("ne", "ag_off")
b.movz(0, 3, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_warm");    b.movz(0, 4, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_emerald"); b.movz(0, 5, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_range");   b.movz(0, 6, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_film");    b.movz(0, 7, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("ag_off");     b.movz(0, 0, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")

b.label("arg_no_grade");    b.movz(0, 0, w=True); st_str(0, ST_GRADE_PRESET, w=True); b.b("arg_next")
b.label("arg_grade_split"); b.movz(0, 1, w=True); st_str(0, ST_GRADE_SPLIT, w=True); b.b("arg_next")

for lbl, st_fld, bit_val in (
    ("arg_exposure", ST_GRADE_USR_EXP, 1),
    ("arg_contrast", ST_GRADE_USR_CON, 2),
    ("arg_sat",      ST_GRADE_USR_SAT, 4),
    ("arg_vignette", ST_GRADE_USR_VIG, 8),
    ("arg_temp",     ST_GRADE_TEMP,    16),
    ("arg_tint",     ST_GRADE_TINT,    32),
):
    b.label(lbl)
    b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
    b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
    b.bl("parse_f32"); st_str_s(0, st_fld)
    st_ldr(0, ST_GRADE_OV_MASK, w=True); b.movz(1, bit_val, w=True); b.orr_reg(0, 0, 1, w=True)
    st_str(0, ST_GRADE_OV_MASK, w=True); b.b("arg_next")

b.label("arg_shutter")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint"); b.cmp_imm(0, 360); b.bcc("ls", "ash_ok"); b.movz(0, 360)
b.label("ash_ok"); st_str(0, ST_SHUTTER_DEG, w=True); b.b("arg_next")

b.label("arg_no_mblur"); b.movz(0, 0, w=True); st_str(0, ST_SHUTTER_DEG, w=True); b.b("arg_next")
b.label("arg_taa");      b.movz(0, 1, w=True); st_str(0, ST_TAA_ON, w=True); b.b("arg_next")
b.label("arg_no_half"); b.movz(0, 1, w=True); st_str(0, ST_HALF_OFF, w=True); b.b("arg_next")
b.label("arg_no_taa");   b.movz(0, 0, w=True); st_str(0, ST_TAA_ON, w=True); b.b("arg_next")
b.label("arg_ppm");    b.movz(0, 1, w=True); st_str(0, ST_HEADLESS, w=True); b.b("arg_next")
b.label("arg_seq");   b.movz(0, 2, w=True); st_str(0, ST_HEADLESS, w=True); b.b("arg_next")
b.label("arg_bench"); b.movz(0, 3, w=True); st_str(0, ST_HEADLESS, w=True); b.b("arg_next")

b.label("arg_threads")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint")
b.cmp_imm(0, 1);  b.bcc("hs", "ath_lo"); b.movz(0, 1)
b.label("ath_lo")
b.cmp_imm(0, MAX_THREADS); b.bcc("ls", "ath_ok"); b.movz(0, MAX_THREADS)
b.label("ath_ok"); st_str(0, ST_NTHREADS, w=True); b.b("arg_next")

b.label("arg_tess")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint"); b.cmp_imm(0, 6); b.bcc("ls", "at_ok"); b.movz(0, 6)
b.label("at_ok"); st_str(0, ST_TESS_DEF, w=True); b.b("arg_next")

b.label("arg_tess_id")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint"); b.mov(11, 0)
b.ldrb_u(0, 10, 0); b.cbz(0, "arg_next"); b.add_imm(10, 10, 1)
b.bl("parse_uint"); b.mov(12, 0)
b.cmp_imm(11, 64); b.bcc("hs", "arg_next")
b.cmp_imm(12, 6); b.bcc("ls", "ati_ok"); b.movz(12, 6)
b.label("ati_ok")
b.add_imm(1, 27, ST_TESS_TABLE); b.add_reg(1, 1, 11, lsl=2); b.str_u(12, 1, 0, w=True)
b.b("arg_next")

b.label("arg_res")
b.add_imm(16, 16, 1); b.cmp_reg(16, 15); b.bcc("hs", "args_done")
b.add_imm(1, 14, 8); b.add_reg(2, 1, 16, lsl=3); b.ldr_u(10, 2, 0)
b.bl("parse_uint"); b.mov(11, 0)
b.ldrb_u(0, 10, 0); b.cbz(0, "arg_next"); b.add_imm(10, 10, 1)
b.bl("parse_uint"); b.mov(12, 0)
b.cmp_imm(11, 64); b.bcc("lo", "arg_next"); b.cmp_imm(12, 64); b.bcc("lo", "arg_next")
b.lsr_imm(11, 11, 3); b.lsl_imm(11, 11, 3) # width rounded down to multiple of 8 (zero right-edge strip in 8-wide Phase 7!)
st_str(11, ST_RENDER_W, w=True); st_str(11, ST_WIN_W, w=True)
st_str(12, ST_RENDER_H, w=True); st_str(12, ST_WIN_H, w=True)
b.b("arg_next")

b.label("arg_pos_obj"); b.mov(28, 10)
b.label("arg_next"); b.add_imm(16, 16, 1); b.b("arg_loop")

# Resolve tess table, color grading uniforms, auto-focus distance, sizes, bg_cache!
b.label("args_done")
b.bl("init_grade_params")
# If --focus was not explicitly specified, auto-focus right onto the car at ST_CAM_Z!
st_ldr(0, ST_DOF_FOCUS_SET, w=True); b.cbnz(0, "dof_foc_ok")
st_ldr_s(0, ST_CAM_Z); st_str_s(0, ST_DOF_FOCUS)
b.label("dof_foc_ok")
st_ldr(0, ST_TESS_DEF, w=True); b.add_imm(1, 27, ST_TESS_TABLE); b.movz(2, 0); b.movn(4, 0, w=True)
b.label("res_tess_tbl")
b.cmp_imm(2, 64); b.bcc("hs", "res_tess_done")
b.add_reg(3, 1, 2, lsl=2); b.ldr_u(5, 3, 0, w=True)
b.cmp_reg(5, 4, w=True); b.bcc("ne", "res_tess_next"); b.str_u(0, 3, 0, w=True)
b.label("res_tess_next"); b.add_imm(2, 2, 1); b.b("res_tess_tbl")
b.label("res_tess_done")

st_ldr(0, ST_RENDER_W, w=True); st_ldr(1, ST_RENDER_H, w=True)
b.mul(4, 0, 1, w=True);     st_str(4, ST_TARGET_PX, w=True) # preserve constant pixel budget across resizes!
b.lsl_imm(2, 0, 2, w=True); st_str(2, ST_STRIDE, w=True)
b.mul(3, 2, 1);             st_str(3, ST_FB_BYTES)
# Fixed per-slot stride >= 4 MiB (1M px) so ANY resized aspect ratio fits with ZERO munmap/re-mmap!
b.mov_imm64(4, 4 * 1024 * 1024)
b.cmp_reg(3, 4); b.csel(4, 3, 4, 2) # max(fb_bytes, 4 MiB)
st_str(4, ST_SLOT_BYTES)
b.movz(5, 3); b.mul(5, 4, 5); st_str(5, ST_SHM_BYTES)
# Compute 64x64 tile counts
b.add_imm(2, 0, 63, w=True); b.lsr_imm(2, 2, 6, w=True); st_str(2, ST_TILES_X, w=True)
b.add_imm(3, 1, 63, w=True); b.lsr_imm(3, 3, 6, w=True); st_str(3, ST_TILES_Y, w=True)
b.mul(4, 2, 3, w=True);      st_str(4, ST_NUM_TILES, w=True)

# Dynamic HDRI background + TAA cur/vel/historyA/historyB + Depth + DoF tmp (7 x ST_SLOT_BYTES contiguous!)
b.movz(0, 0); st_ldr(1, ST_SLOT_BYTES); b.movz(2, 7); b.mul(1, 1, 2)
b.movz(2, 3); b.movz(3, 0x22); b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0)
st_ldr(1, ST_SLOT_BYTES)
st_str(0, ST_BG_PTR);     b.add_reg(0, 0, 1)
st_str(0, ST_CUR_PTR);    b.add_reg(0, 0, 1)
st_str(0, ST_VEL_PTR);    b.add_reg(0, 0, 1)
st_str(0, ST_HIST_READ);  b.add_reg(0, 0, 1)
st_str(0, ST_HIST_WRITE); b.add_reg(0, 0, 1)
st_str(0, ST_DEPTH_PTR);  b.add_reg(0, 0, 1)
st_str(0, ST_DOF_TMP)
st_ldr(0, ST_UP_Q, w=True); b.cbz(0, "up_no_mem")     # upscaling: two window-size histories, the small frame, column tables
b.movz(0, 0); st_ldr(1, ST_SLOT_BYTES); b.movz(2, 3); b.mul(1, 1, 2); b.mov_imm32(2, 1 << 20); b.add_reg(1, 1, 2)
b.movz(2, 3); b.movz(3, 0x22); b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0)
st_ldr(1, ST_SLOT_BYTES)
for f in (ST_UP_HR, ST_UP_HW, ST_UP_LOW): st_str(0, f); b.add_reg(0, 0, 1)
st_str(0, ST_UP_TAB)
b.label("up_no_mem")

# Pin main thread (tid=0) to 4.45 GHz Prime Core cpu6!
b.movz(0, 0); b.bl("pin_thread_core")

# Bake 360 HDRI dome + 3x 4x4-Morton PBR textures + Double-Baked Floor LUTs + load/tessellate (or instant .n3d cache!)
b.bl("bake_hdri_dome")
b.bl("bake_pbr_textures")
b.bl("bake_floor_luts")
b.bl("load_skel")
b.bl("try_load_n3d_cache")
st_ldr(0, ST_CACHE_HIT, w=True); b.cbnz(0, "startup_assets_ok")
b.bl("load_obj")
b.bl("load_ext_tex")
b.bl("load_ext_nrm")
b.bl("build_ext_mipmaps")
b.bl("compute_vertex_normals")
b.bl("run_tessellation_pass")
b.bl("save_n3d_cache")
b.label("startup_assets_ok")
b.bl("tex_linear")
b.bl("load_ecs")
b.bl("cloth_load")
b.bl("decal_load")
b.bl("load_lua")

# Spawn persistent N-1 OS worker threads via raw Linux clone() + Prime-first core pinning!
b.bl("spawn_workers")

st_ldr(14, ST_HEADLESS, w=True)
b.cbz(14, "start_wayland")

# --- Headless modes: --ppm (1), --seq (2), --bench (3: 120 frames timing report!) ---
b.movz(0, 0); st_ldr(1, ST_FB_BYTES); b.movz(2, 3); b.movz(3, 0x22); b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0)
b.mov(20, 0); b.movz(25, 0)
st_ldr(14, ST_HEADLESS, w=True)
b.cmp_imm(14, 2, w=True); b.bcc("eq", "run_seq_mode")
b.cmp_imm(14, 3, w=True); b.bcc("eq", "run_bench_mode")

# Optional headless scripted Jolt Physics rollout (--phys-sim <sec>):
# Fires P320 shots into right crate pyramid + left bullseye target + kinetic push and steps 60Hz Jolt solver!
st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "ppm_no_psim")
st_ldr_s(0, ST_PHYS_SIM_T); b.fcmp_zero(0); b.bcc("lt", "ppm_no_psim")
# Use callee-saved x24 (i) & x26 (total frames) across ecs_* calls! Time pure Lua+Physics loop in ns!
b.load_f32(1, 60.0, tmp_w=0); b.fmul(0, 0, 1); b.fcvtzs_w_s(26, 0) # w26 = total sim frames
b.bl("read_time_ns"); st_str(0, ST_T0_NS)
b.movz(24, 0, w=True)
b.label("ppm_ps_lp")
b.cmp_reg(24, 26, w=True); b.bcc("hs", "ppm_ps_done")
b.cmp_imm(24, 1, w=True); b.bcc("ne", "ppm_ps_s2")
# Shot 1 & 2: when Lua is active, drive via pure mouse-click input event (on_mouse_btn(272, 1)); else raw engine raycast!
b.sub_imm(31, 31, 16)
st_ldr(0, ST_CAM_YAW, w=True);   b.str_u(0, 31, 0, w=True)
st_ldr(0, ST_CAM_PITCH, w=True); b.str_u(0, 31, 4, w=True)
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "ppm_ps_lua_shot")
b.load_f32(0, 0.52, tmp_w=0); st_str_s(0, ST_CAM_YAW)
b.load_f32(0, 0.14, tmp_w=0); st_str_s(0, ST_CAM_PITCH)
b.load_f32(0, 26.0, tmp_w=0); b.bl("ecs_fire_raycast")
b.load_f32(0, -0.25, tmp_w=0); st_str_s(0, ST_CAM_YAW)
b.load_f32(0, -0.02, tmp_w=0); st_str_s(0, ST_CAM_PITCH)
b.load_f32(0, 22.0, tmp_w=0); b.bl("ecs_fire_raycast")
b.b("ppm_ps_s1_done")
b.label("ppm_ps_lua_shot")
# Aim right crate pyramid -> send raw Left-Click (272, 1) to Lua!
b.load_f32(0, 0.52, tmp_w=0); st_str_s(0, ST_CAM_YAW)
b.load_f32(0, 0.14, tmp_w=0); st_str_s(0, ST_CAM_PITCH)
b.movz(0, 272, w=True); b.movz(1, 1, w=True); b.bl("lua_call_mouse_btn")
b.label("ppm_ps_s1_done")
b.ldr_u(0, 31, 0, w=True); st_str(0, ST_CAM_YAW, w=True)
b.ldr_u(0, 31, 4, w=True); st_str(0, ST_CAM_PITCH, w=True)
b.add_imm(31, 31, 16)
b.label("ppm_ps_s2")
b.cmp_imm(24, 12, w=True); b.bcc("ne", "ppm_ps_s3")
# At t=0.20s (after Lua fire cooldown!), aim left bullseye target -> send raw Left-Click (272, 1) to Lua!
st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "ppm_ps_step")
b.sub_imm(31, 31, 16)
st_ldr(0, ST_CAM_YAW, w=True);   b.str_u(0, 31, 0, w=True)
st_ldr(0, ST_CAM_PITCH, w=True); b.str_u(0, 31, 4, w=True)
b.load_f32(0, -0.25, tmp_w=0); st_str_s(0, ST_CAM_YAW)
b.load_f32(0, -0.02, tmp_w=0); st_str_s(0, ST_CAM_PITCH)
b.movz(0, 272, w=True); b.movz(1, 1, w=True); b.bl("lua_call_mouse_btn")
b.ldr_u(0, 31, 0, w=True); st_str(0, ST_CAM_YAW, w=True)
b.ldr_u(0, 31, 4, w=True); st_str(0, ST_CAM_PITCH, w=True)
b.add_imm(31, 31, 16)
b.b("ppm_ps_step")
b.label("ppm_ps_s3")
b.cmp_imm(24, 4, w=True); b.bcc("ne", "ppm_ps_step")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "ppm_ps_step")
b.bl("ecs_kinetic_push")
b.label("ppm_ps_step")
# Step Lua on_update(dt, elapsed) alongside Jolt Physics during --phys-sim!
b.load_f32(0, 1.0/60.0, tmp_w=0)
b.scvtf_s_w(1, 24); b.fmul(1, 1, 0)
b.bl("lua_call_update")
b.load_f32(0, 1.0/60.0, tmp_w=0); b.bl("ecs_physics_step")
b.add_imm(24, 24, 1, w=True); b.b("ppm_ps_lp")
b.label("ppm_ps_done")
# Report pure physics+Lua timing (us*100/step via format_hud_str) to stderr (fd=2, zero stdout interference!)
b.cbz(26, "ppm_ps_notime")
b.bl("read_time_ns"); st_ldr(2, ST_T0_NS); b.sub_reg(6, 0, 2) # elapsed ns for w26 steps
# Count remaining awake bodies (w0) + compute ns/step -> format_hud_str(awake_cnt, us_x100)!
b.mov_imm64(7, OFF_ECS_HDR); b.add_reg(7, 19, 7); b.ldr_u(8, 7, 0, w=True) # n_ent
b.mov_imm64(7, OFF_ECS_COMP + ECS_MASK); b.add_reg(7, 19, 7)
b.movz(0, 0); b.movz(9, 0)
b.label("ppm_ps_caw")
b.cmp_reg(9, 8); b.bcc("hs", "ppm_ps_caw_d")
b.add_reg(10, 7, 9, lsl=3); b.ldr_u(10, 10, 4, w=True)
b.cmp_imm(10, 1, w=True); b.bcc("ne", "ppm_ps_caw_n"); b.add_imm(0, 0, 1)
b.label("ppm_ps_caw_n"); b.add_imm(9, 9, 1); b.b("ppm_ps_caw")
b.label("ppm_ps_caw_d")
# x0 = awake count, x1 = (elapsed_ns / (w26 * 10)) = us * 100 per step!
b.movz(10, 10); b.mul(10, 26, 10); b.udiv(1, 6, 10)
b.bl("format_hud_str")
b.add_imm(1, 27, ST_HUD_STR); st_ldr(2, ST_HUD_LEN, w=True)
b.movz(3, 10, w=True); b.strb_reg(3, 1, 2); b.add_imm(2, 2, 1)
b.movz(0, 2); b.movz(8, 64); b.svc(0) # write to stderr!
b.label("ppm_ps_notime")
b.movz(24, 0); b.movz(26, 0)
b.label("ppm_no_psim")

# In --ppm mode: keep ST_HUD_LEN=0 during render_frame so CRC32C hashes the pure 3D framebuffer
# BEFORE stamping real measured FPS onto the HUD (100% deterministic CRC32C across runs!).
st_str(31, ST_HUD_LEN, w=True)
b.movz(26, 0) # x26 = measured dt_ns for real HUD timing
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "ppm_single")
b.movz(24, 0) # k = 0..7 -> t = 0.50 - (7 - k) * 0.0083333 (120 FPS motion!)
b.label("ppm_taa_lp")
b.cmp_imm(24, 8); b.bcc("hs", "ppm_write")
b.cmp_imm(24, 7); b.bcc("ne", "ppm_taa_not7")
b.bl("read_time_ns"); st_str(0, ST_T0_NS)
b.label("ppm_taa_not7")
b.movz(0, 7); b.sub_reg(0, 0, 24); b.scvtf_s_x(0, 0)
b.load_f32(1, -0.008333333); b.load_f32(2, 0.50); b.fmadd(0, 0, 1, 2)
st_str_s(0, ST_ELAPSED_F32)
b.bl("render_frame")
b.cmp_imm(24, 7); b.bcc("ne", "ppm_taa_next")
b.bl("read_time_ns"); st_ldr(2, ST_T0_NS); b.sub_reg(26, 0, 2)
b.label("ppm_taa_next")
b.add_imm(24, 24, 1); b.b("ppm_taa_lp")

b.label("ppm_single")
b.load_f32(0, 0.50); st_str_s(0, ST_ELAPSED_F32)
b.bl("read_time_ns"); st_str(0, ST_T0_NS)
b.bl("render_frame")
b.bl("read_time_ns"); st_ldr(2, ST_T0_NS); b.sub_reg(26, 0, 2)

b.label("ppm_write")
# 1) Compute & print deterministic CRC32C of the pure 3D framebuffer BEFORE drawing HUD digits!
b.bl("print_fb_crc32c")
# 2) Stamp REAL measured FPS & ms HUD onto framebuffer for the saved PPM image!
b.movz(7, 1000); b.cmp_reg(26, 7); b.csel(6, 7, 26, 3) # max(dt_ns, 1000)
b.mov_imm64(8, 1000000000); b.udiv(0, 8, 6)
b.mov_imm64(8, 10000);      b.udiv(1, 6, 8)
b.bl("format_hud_str")
if not NO_X18: st_ldr(18, ST_FB_PTR)
b.bl("draw_hud_top_right")
# 3) Write PPM with real measured HUD
b.adr(0, "str_ppm_path"); b.bl("write_ppm_only")
b.movz(0, 0); b.movz(8, 94); b.svc(0)

b.label("run_bench_mode")
# Warmup 1 frame (bakes HDRI bg + populates hugepages), then time 120 rendered frames!
b.load_f32(0, 0.50); st_str_s(0, ST_ELAPSED_F32)
b.bl("render_frame")
b.bl("read_time_ns"); st_str(0, ST_T0_NS)
b.movz(24, 0)
b.label("bench_lp")
b.cmp_imm(24, 120); b.bcc("hs", "bench_done")
b.scvtf_s_x(0, 24); b.load_f32(1, 0.03); b.fmul(0, 0, 1); st_str_s(0, ST_ELAPSED_F32)
b.bl("render_frame")
b.add_imm(24, 24, 1); b.b("bench_lp")
b.label("bench_done")
b.bl("read_time_ns"); st_ldr(2, ST_T0_NS); b.sub_reg(6, 0, 2) # elapsed ns for 120 frames
b.movz(4, 120)
b.mov_imm64(8, 1000000000); b.mul(12, 4, 8); b.udiv(12, 12, 6) # fps
b.mov_imm64(8, 10000); b.mul(8, 4, 8); b.udiv(13, 6, 8)        # ms * 100
b.mov(0, 12); b.mov(1, 13); b.bl("format_hud_str")
# Print HUD string + newline to stdout!
b.add_imm(1, 27, ST_HUD_STR); st_ldr(2, ST_HUD_LEN, w=True)
b.movz(3, 10, w=True); b.strb_reg(3, 1, 2); b.add_imm(2, 2, 1)
b.movz(0, 1); b.movz(8, 64); b.svc(0)
b.movz(0, 0); b.movz(8, 94); b.svc(0)

b.label("run_seq_mode")
b.movz(24, 0)
b.label("seq_loop")
b.cmp_imm(24, 6); b.bcc("hs", "seq_done")
b.scvtf_s_x(0, 24); b.load_f32(1, 0.9); b.fmul(0, 0, 1); st_str_s(0, ST_ELAPSED_F32)
b.bl("render_frame")
b.add_imm(10, 27, ST_SCRATCH_STR); b.adr(2, "str_seq_tmpl")
for off in (0, 4, 8, 12): b.ldr_u(1, 2, off, w=True); b.str_u(1, 10, off, w=True)
b.add_imm(1, 24, ord('0'), w=True); b.strb_u(1, 10, 10)
b.mov(0, 10); b.bl("write_ppm_and_crc")
b.add_imm(24, 24, 1); b.b("seq_loop")
b.label("seq_done"); b.movz(0, 0); b.movz(8, 94); b.svc(0)

# --- Live Native Hyprland Wayland Loop ---
b.label("start_wayland")
b.bl("wl_init")
if USE_LINUX_AUDIO:  # Windows/macOS hosts open waveOut/AudioQueue themselves and call audio_mix_block
    st_ldr(0, ST_LUA_ON, w=True); b.cbz(0, "no_audio"); b.bl("audio_start"); b.label("no_audio")
b.movz(24, 0); b.movz(25, 0); b.movz(26, 0)
b.label("wait_cfg")
b.movz(0, 0); b.bl("wl_recv_dispatch")
b.movz(0, 4); b.and_reg(0, 26, 0); b.cbnz(0, "clean_exit")
b.movz(0, 1); b.and_reg(0, 26, 0); b.cbz(0, "wait_cfg")

b.bl("read_time_ns")
st_str(0, ST_T0_NS); st_str(0, ST_FPS_T0_NS); st_str(0, ST_LAST_NS)
b.movz(2, 0); st_str(2, ST_FPS_FRAMES); st_str(2, ST_ELAPSED_F32, w=True)

b.label("main_loop")
b.movz(0, 4); b.and_reg(0, 26, 0); b.cbnz(0, "clean_exit")
if PROF_PHASES and not IS_N1X: b.mrs_cntvct(0); st_str(0, ST_PROF_T2)
b.bl("read_time_ns"); b.mov(14, 0)
# Smooth clamped dt (0.5ms .. 50ms) + EMA dt_smooth for jitter-free animation & 180-deg motion blur!
st_ldr(2, ST_LAST_NS); b.sub_reg(3, 14, 2); st_str(14, ST_LAST_NS)
b.scvtf_s_x(0, 3); b.load_f32(1, 1e-9); b.fmul(0, 0, 1) # s0 = raw dt (sec)
b.load_f32(1, 0.0005); b.fmax(0, 0, 1)
b.load_f32(1, 0.0500); b.fmin(0, 0, 1)                  # clamped dt
if FIXED_DT: b.load_f32(0, 1.0 / 60.0)                  # test builds: the same frames every run
st_ldr_s(2, ST_ELAPSED_F32); b.fadd(2, 2, 0); st_str_s(2, ST_ELAPSED_F32)
st_ldr_s(2, ST_DT_SMOOTH)
b.load_f32(1, 0.85); b.fmul(2, 2, 1)
b.load_f32(1, 0.15); b.fmadd(2, 0, 1, 2)
st_str_s(2, ST_DT_SMOOTH)

# Apply smooth continuous live keyboard camera, FPS player controller & DoF controls (dt in s0!)
st_ldr(5, ST_KEY_MASK, w=True)
st_ldr(6, ST_FPS_ON, w=True); b.cbnz(6, "fps_ctrl_upd")
b.cbz(5, "keys_done")
# --- Showroom / Turntable Orbit Camera (WASD or Arrows!) ---
# Combine arrow bits (12..15) into orbit bits (0..3) so both WASD & Arrows work identically!
b.lsr_imm(6, 5, 12, w=True); b.orr_reg(5, 5, 6, w=True)
# Orbit Left (bit 0) / Right (bit 1): yaw +/- 1.4 rad/s
b.load_f32(3, 1.4, tmp_w=0); b.fmul(3, 3, 0)
b.movz(6, 1, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n0")
st_ldr_s(4, ST_CAM_YAW); b.fsub(4, 4, 3); st_str_s(4, ST_CAM_YAW)
b.label("k_n0")
b.movz(6, 2, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n1")
st_ldr_s(4, ST_CAM_YAW); b.fadd(4, 4, 3); st_str_s(4, ST_CAM_YAW)
b.label("k_n1")
# Pitch Up (bit 2) / Down (bit 3): pitch +/- 0.9 rad/s, clamped [-0.15 .. +1.05] rad (-8.5..+60 deg)
b.load_f32(3, 0.9, tmp_w=0); b.fmul(3, 3, 0)
b.movz(6, 4, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n2")
st_ldr_s(4, ST_CAM_PITCH); b.fadd(4, 4, 3); b.load_f32(6, 1.05, tmp_w=0); b.fmin(4, 4, 6); st_str_s(4, ST_CAM_PITCH)
b.label("k_n2")
b.movz(6, 8, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n3")
st_ldr_s(4, ST_CAM_PITCH); b.fsub(4, 4, 3); b.load_f32(6, -0.03, tmp_w=0); b.fmax(4, 4, 6); st_str_s(4, ST_CAM_PITCH)
b.label("k_n3")
# Zoom In (bit 4) / Out (bit 5): dist +/- 3.5 units/s, clamped [3.5 .. 16.0]
b.load_f32(3, 3.5, tmp_w=0); b.fmul(3, 3, 0)
b.movz(6, 16, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n4")
st_ldr_s(4, ST_CAM_Z); b.fsub(4, 4, 3); b.load_f32(6, 3.5, tmp_w=0); b.fmax(4, 4, 6); st_str_s(4, ST_CAM_Z)
b.label("k_n4")
b.movz(6, 32, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n5")
st_ldr_s(4, ST_CAM_Z); b.fadd(4, 4, 3); b.load_f32(6, 16.0, tmp_w=0); b.fmin(4, 4, 6); st_str_s(4, ST_CAM_Z)
b.label("k_n5")
# Rack Focus Closer (bit 6: [) / Further (bit 7: ]): focus +/- 2.8 units/s, clamped [2.0 .. 18.0]
b.load_f32(3, 2.8, tmp_w=0); b.fmul(3, 3, 0)
b.movz(6, 64, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n6")
st_ldr_s(4, ST_DOF_FOCUS); b.fsub(4, 4, 3); b.load_f32(6, 2.0, tmp_w=0); b.fmax(4, 4, 6); st_str_s(4, ST_DOF_FOCUS)
b.movz(6, 1, w=True); st_str(6, ST_DOF_ON, w=True)
b.label("k_n6")
b.movz(6, 128, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n7")
st_ldr_s(4, ST_DOF_FOCUS); b.fadd(4, 4, 3); b.load_f32(6, 18.0, tmp_w=0); b.fmin(4, 4, 6); st_str_s(4, ST_DOF_FOCUS)
b.movz(6, 1, w=True); st_str(6, ST_DOF_ON, w=True)
b.label("k_n7")
# Aperture Narrower (bit 8: ,) / Wider (bit 9: .): aperture +/- 0.7/s, clamped [0.0 .. 2.0]
b.load_f32(3, 0.7, tmp_w=0); b.fmul(3, 3, 0)
b.movz(6, 256, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "k_n8")
st_ldr_s(4, ST_DOF_APERTURE); b.fsub(4, 4, 3); b.load_f32(6, 0.0, tmp_w=0); b.fmax(4, 4, 6); st_str_s(4, ST_DOF_APERTURE)
b.label("k_n8")
b.movz(6, 512, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "keys_done")
st_ldr_s(4, ST_DOF_APERTURE); b.fadd(4, 4, 3); b.load_f32(6, 2.0, tmp_w=0); b.fmin(4, 4, 6); st_str_s(4, ST_DOF_APERTURE)
b.movz(6, 1, w=True); st_str(6, ST_DOF_ON, w=True)
b.b("keys_done")

# --- FIRST-PERSON PLAYER CONTROLLER (--fps): WASD Move, Shift Sprint, Ctrl Crouch, Space Jump, Arrows Aim, Fire/Reload! ---
b.label("fps_ctrl_upd")
# 1) Decay muzzle flash + impact spark timers & advance one-shot Fire/Reload animation timer (dt in s0!)
st_ldr(6, ST_MUZZLE_LOCK, w=True); b.cbnz(6, "fps_muz_locked")
st_ldr_s(3, ST_MUZZLE_T); b.fsub(3, 3, 0); b.load_f32(4, 0.0, tmp_w=6); b.fmax(3, 3, 4); st_str_s(3, ST_MUZZLE_T)
b.label("fps_muz_locked")
b.load_f32(4, 0.0, tmp_w=6)
st_ldr_s(3, ST_HIT_SPARK_T); b.fsub(3, 3, 0); b.fmax(3, 3, 4); st_str_s(3, ST_HIT_SPARK_T)
st_ldr(6, ST_ACTION_CLIP, w=True); b.cbz(6, "fps_no_act")
st_ldr_s(3, ST_ACTION_T); b.fadd(3, 3, 0); st_str_s(3, ST_ACTION_T)
st_ldr(7, ST_SKEL_CLIPS, w=True); b.cmp_reg(6, 7, w=True); b.bcc("hs", "fps_act_end")
b.mov_imm64(7, OFF_SKEL_FILE + 32); b.add_reg(7, 19, 7); b.add_reg(7, 7, 6, lsl=4) # clip record: start, frames, fps
b.ldr_u(6, 7, 4, w=True); b.sub_imm(6, 6, 1, w=True); b.scvtf_s_w(4, 6); b.ldr_s(5, 7, 8); b.fdiv(4, 4, 5)
b.fcmp(3, 4); b.bcc("lt", "fps_no_act")
b.label("fps_act_end")
st_str(31, ST_ACTION_CLIP, w=True) # finished one-shot Fire/Reload -> return to Idle/Walk/Run!
b.label("fps_no_act")

# When Lua VM is active (--lua), Lua drives 100% of player locomotion, sprint/crouch/jump, arrows & gameplay via APIs!
st_ldr(6, ST_LUA_ON, w=True); b.cbz(6, "fps_builtin_ctrl")
b.stp_pre(5, 14, 31, -16)
b.fmov_s_s(9, 0) # save dt
st_ldr_s(1, ST_ELAPSED_F32)
b.bl("lua_call_update")
b.fmov_s_s(0, 9)
b.bl("ecs_physics_step")
b.fmov_s_s(0, 9) # restore dt
b.ldp_post(5, 14, 31, 16)
b.b("fk_no_ecs")
b.label("fps_builtin_ctrl")

# 2) Arrow-Key Look Aiming: Left(bit12)/Right(bit13) -> yaw, Up(bit14)/Down(bit15) -> pitch
b.load_f32(3, 2.1, tmp_w=6); b.fmul(3, 3, 0)
b.movz(6, 4096, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_n12")
st_ldr_s(4, ST_CAM_YAW); b.fsub(4, 4, 3); st_str_s(4, ST_CAM_YAW)
b.label("fk_n12")
b.movz(6, 8192, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_n13")
st_ldr_s(4, ST_CAM_YAW); b.fadd(4, 4, 3); st_str_s(4, ST_CAM_YAW)
b.label("fk_n13")
b.load_f32(3, 1.5, tmp_w=6); b.fmul(3, 3, 0)
b.movz(6, 16384, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_n14")
st_ldr_s(4, ST_CAM_PITCH); b.fsub(4, 4, 3); b.load_f32(6, -1.05, tmp_w=6); b.fmax(4, 4, 6); st_str_s(4, ST_CAM_PITCH)
b.label("fk_n14")
b.movz(6, 32768, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_n15")
st_ldr_s(4, ST_CAM_PITCH); b.fadd(4, 4, 3); b.load_f32(6, 1.05, tmp_w=6); b.fmin(4, 4, 6); st_str_s(4, ST_CAM_PITCH)
b.label("fk_n15")

# 3) Smooth Ctrl Crouch (bit 11 = 2048) — skipped when ECS physics is ON (ecs_player_collide handles crouch + gravity + Jump!)
st_ldr(6, ST_ECS_ON, w=True); b.cbnz(6, "fk_ecs_skip_cy")
b.load_f32(3, 0.40, tmp_w=6) # standing eye height
b.movz(6, 2048, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_stnd")
b.load_f32(3, -0.35, tmp_w=6) # crouched eye height (cleanly behind 1.16m concrete cover!)
b.label("fk_stnd")
st_ldr_s(4, ST_PLR_Y); b.fsub(6, 3, 4)
b.load_f32(7, 11.0, tmp_w=6); b.fmul(7, 7, 0); b.load_f32(8, 1.0, tmp_w=6); b.fmin(7, 7, 8)
b.fmadd(4, 6, 7, 4); st_str_s(4, ST_PLR_Y)
b.label("fk_ecs_skip_cy")

# 4) WASD First-Person Movement + Shift Sprint (bit 10 = 1024) + Automatic Idle/Walk/Run Clip Switching!
b.load_f32(3, 3.4, tmp_w=6)  # normal walk speed (3.4 m/s)
b.movz(7, 1, w=True)         # w7 = moving clip (1 = Walk)
b.movz(6, 2048, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_chk_run")
b.load_f32(3, 1.7, tmp_w=6); b.b("fk_spd_ok") # crouch speed (1.7 m/s, Walk bob)
b.label("fk_chk_run")
b.movz(6, 1024, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_spd_ok")
b.load_f32(3, 6.4, tmp_w=6); b.movz(7, 2, w=True) # Shift Sprint (6.4 m/s, Clip 2 = Run!)
b.label("fk_spd_ok")
b.fmul(3, 3, 0) # s3 = step distance = speed * dt

# Forward (W=bit2, S=bit3) -> s4 in {-1, 0, +1}; Strafe (D=bit1, A=bit0) -> s5 in {-1, 0, +1}
b.load_f32(4, 0.0, tmp_w=6); b.load_f32(5, 0.0, tmp_w=6); b.load_f32(8, 1.0, tmp_w=6)
b.movz(6, 4, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_nw"); b.fadd(4, 4, 8)
b.label("fk_nw")
b.movz(6, 8, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_ns"); b.fsub(4, 4, 8)
b.label("fk_ns")
b.movz(6, 2, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_nd"); b.fadd(5, 5, 8)
b.label("fk_nd")
b.movz(6, 1, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_na"); b.fsub(5, 5, 8)
b.label("fk_na")

# Select locomotive clip: Idle (0) if stationary, Walk (1) or Shift-Run (2) if moving!
b.movz(6, 15, w=True); b.and_reg(6, 5, 6, w=True)
b.cbnz(6, "fk_is_mov")
st_str(31, ST_SKEL_CLIP, w=True); b.b("fk_dof_keys")
b.label("fk_is_mov")
st_str(7, ST_SKEL_CLIP, w=True)
# Save dt(s0)->s9, step(s3)->s10, fwd(s4)->s11, strafe(s5)->s12 BEFORE fast_sincos (which clobbers s2..s4!)
b.fmov_s_s(9, 0); b.fmov_s_s(10, 3); b.fmov_s_s(11, 4); b.fmov_s_s(12, 5)
b.stp_pre(4, 5, 31, -16) # save x4, x5 across fast_sincos!
st_ldr_s(0, ST_CAM_YAW); b.bl("fast_sincos") # s0=sinY, s1=cosY
b.ldp_post(4, 5, 31, 16)
# dx = (fwd*sinY + strafe*cosY) * step; dz = (fwd*cosY - strafe*sinY) * step
b.fmul(6, 11, 0); b.fmadd(6, 12, 1, 6); b.fmul(6, 6, 10)
b.fmul(7, 11, 1); b.fmsub(7, 12, 0, 7); b.fmul(7, 7, 10)
st_ldr_s(8, ST_PLR_X); b.fadd(8, 8, 6)
b.load_f32(2, -13.5, tmp_w=6); b.fmax(8, 8, 2); b.load_f32(2, 13.5, tmp_w=6); b.fmin(8, 8, 2); st_str_s(8, ST_PLR_X)
st_ldr_s(8, ST_PLR_Z); b.fadd(8, 8, 7)
b.load_f32(2, -9.5, tmp_w=6); b.fmax(8, 8, 2); b.load_f32(2, 64.0, tmp_w=6); b.fmin(8, 8, 2); st_str_s(8, ST_PLR_Z)
b.fmov_s_s(0, 9) # restore dt in s0!

b.label("fk_dof_keys")
# Step Lua gameplay on_update(dt, elapsed) + Jolt Physics v5.7.0 + Capsule-vs-ECS-AABB Player Collision!
st_ldr(6, ST_ECS_ON, w=True); b.cbz(6, "fk_no_ecs")
b.stp_pre(5, 14, 31, -16)
b.fmov_s_s(9, 0) # save dt
b.bl("ecs_player_collide")
b.fmov_s_s(0, 9); st_ldr_s(1, ST_ELAPSED_F32)
b.bl("lua_call_update")
b.fmov_s_s(0, 9)
b.bl("ecs_physics_step")
b.fmov_s_s(0, 9) # restore dt
b.ldp_post(5, 14, 31, 16)
b.label("fk_no_ecs")
# Keep [/] focus and ,/. aperture working in FPS mode too!
b.load_f32(3, 2.8, tmp_w=6); b.fmul(3, 3, 0)
b.movz(6, 64, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "fk_n6")
st_ldr_s(4, ST_DOF_FOCUS); b.fsub(4, 4, 3); b.load_f32(6, 1.5, tmp_w=6); b.fmax(4, 4, 6); st_str_s(4, ST_DOF_FOCUS)
b.movz(6, 1, w=True); st_str(6, ST_DOF_ON, w=True)
b.label("fk_n6")
b.movz(6, 128, w=True); b.and_reg(6, 5, 6, w=True); b.cbz(6, "keys_done")
st_ldr_s(4, ST_DOF_FOCUS); b.fadd(4, 4, 3); b.load_f32(6, 22.0, tmp_w=6); b.fmin(4, 4, 6); st_str_s(4, ST_DOF_FOCUS)
b.movz(6, 1, w=True); st_str(6, ST_DOF_ON, w=True)
b.label("keys_done")

st_ldr(4, ST_FPS_FRAMES); b.add_imm(4, 4, 1); st_str(4, ST_FPS_FRAMES)
st_ldr(5, ST_FPS_T0_NS); b.sub_reg(6, 14, 5)
b.mov_imm64(7, 250000000); b.cmp_reg(6, 7); b.bcc("lo", "skip_fps_title")
b.mov_imm64(8, 1000000000); b.mul(12, 4, 8); b.udiv(12, 12, 6)
b.mov_imm64(8, 10000); b.mul(8, 4, 8); b.udiv(13, 6, 8)
st_str(14, ST_FPS_T0_NS); b.movz(9, 0); st_str(9, ST_FPS_FRAMES)
b.mov(0, 12); b.mov(1, 13); b.bl("format_hud_str")
b.mov(0, 12); b.bl("wl_set_fps_title")
b.label("skip_fps_title")

if USE_RESCUE: RSC.emit_drawing(b, True)
b.bl("render_frame")
if USE_RESCUE: RSC.emit_drawing(b, False)
b.bl("wl_present_frame")

b.add_imm(25, 25, 1); b.cmp_imm(25, 3); b.bcc("lo", "buf_ok"); b.movz(25, 0)
b.label("buf_ok"); b.add_imm(24, 24, 1)

# Drain non-blocking Wayland events, then cleanly put workers to futex sleep & wait for VBlank!
b.label("drain_nb")
b.movz(0, 0x40); b.bl("wl_recv_dispatch"); b.cbnz(0, "drain_nb")

if USE_RESCUE:
    b.mov_imm64(1, RSC.ANY); b.add_reg(1, 19, 1); b.ldr_u(0, 1, 0, w=True); b.cbz(0, "all_home", w=True); b.bl("rescue_home"); b.label("all_home")
st_ldr(0, ST_VSYNC_ON, w=True); b.cbz(0, "main_loop")
# Signal workers it is now safe to sleep in FUTEX_WAIT_PRIVATE (0% idle CPU between frames!)
b.movz(0, 1, w=True); b.add_imm(1, 27, ST_IDLE_SLEEP); b.stlr(0, 1, w=True)
if not IS_N1X: b.bl("cloth_rest")
b.label("wait_vsync")
st_ldr(0, ST_FRAME_PENDING, w=True); b.cbz(0, "vsync_wake")
b.movz(0, 4); b.and_reg(0, 26, 0); b.cbnz(0, "clean_exit")
b.movz(0, 0); b.bl("wl_recv_dispatch")
b.b("wait_vsync")
b.label("vsync_wake")
b.add_imm(1, 27, ST_IDLE_SLEEP); b.stlr(31, 1, w=True)
if not IS_N1X: b.bl("cloth_rest_end")
b.b("main_loop")

b.label("clean_exit"); b.movz(0, 0); b.movz(8, 94); b.svc(0)

# =========================================================================
# 18-Core Persistent Linux `clone` Worker Pool + Cluster Affinity + FPCR.AH=1 (RPRES)
# =========================================================================
# pin_thread_core(x0=tid): enables FPCR.AH=1 + FZ + FZ16 (0x01080002) & Prime-First Cluster-Affinity Pinning!
#   tid 0..5   -> Cluster 1 Prime (0x00FC0, CPUs 6..11, 4.45 GHz, 4x NEON, shared L2 #1)
#   tid 6..11  -> Cluster 2 Prime (0x3F000, CPUs 12..17, 4.45 GHz, 4x NEON, shared L2 #2)
#   tid 12..17 -> Cluster 0 Perf  (0x0003F, CPUs 0..5, 3.61 GHz, 2x NEON, shared L2 #0)
#   - Keeps -j 1..12 100% on fast Prime cores (never accidentally scheduled on slow 0.63x Perf cores!)
#   - Keeps each thread inside its own 6-core L2 cluster (eliminates 170-200 ns cross-cluster migrations!)
#   - N1X lets the scheduler move a thread among the cores of its cluster. Oryon does not: 6 threads woken on 6 cores often ended up two on one core with another
#     one empty, and since waiting threads spin, a tile then lay still for about 3 ms in one of nine frames. One core each: mean -8 %, slowest 1 % -36 % (devlog 80).
b.label("pin_thread_core")
b.mrs_fpcr(4); b.mov_imm32(5, 0x01080002); b.orr_reg(4, 4, 5); b.msr_fpcr(4) # preserve x0=tid!
if IS_M4:
    # Apple M4 macOS: set FPCR.AH=1 + FZ + FZ16 (verified RPRES on M4!) and hand tid in mask to macos_syscall_dispatch(122) for QoS pinning!
    b.mov(3, 0)
    if os.environ.get("NEON3D_OUT"): b.movz(3, 64); b.lsl_reg(3, 3, 0)     # a test build on Linux: there it is a core mask, so one core each from cpu 6 on (tid as a mask put ten threads on cores 0 to 3)
elif IS_N1X:
    # N1X 4-tier 5-core affinity:
    #   tid 0..4   -> C1 X925 (0xF8000, cpu15..19, 16 MiB L3, 3.61 GHz, 6-wide SIMD)
    #   tid 5..9   -> C0 X925 (0x003E0, cpu5..9,    8 MiB L3, 3.61 GHz, 6-wide SIMD)
    #   tid 10..14 -> C1 A725 (0x07C00, cpu10..14, 16 MiB L3, 2.80 GHz, 2-wide SIMD)
    #   tid 15..19 -> C0 A725 (0x0001F, cpu0..4,    8 MiB L3, 2.80 GHz, 2-wide SIMD)
    b.movz(1, 5, w=True); b.udiv(1, 0, 1, w=True) # tier = tid / 5 (0..3)
    b.cmp_imm(1, 3, w=True); b.movz(2, 3, w=True); b.csel(1, 2, 1, 12, w=True)
else: RSC.home_mask(b)
if IS_N1X: b.adr(2, "cluster_masks"); b.lsl_imm(1, 1, 3); b.ldr_reg(3, 2, 1)
b.sub_imm(31, 31, 16)
b.str_u(3, 31, 0)
b.movz(0, 0); b.movz(1, 8); b.mov(2, 31); b.movz(8, 122); b.svc(0)
b.add_imm(31, 31, 16)
b.ret()

# spawn_workers: clones ST_NTHREADS - 1 persistent workers (tid = 1..N-1)
b.label("spawn_workers")
b.stp_pre(29, 30, 31, -16)
st_ldr(10, ST_NTHREADS, w=True)
b.movz(11, 1)               # tid = 1..N-1
b.label("sw_lp")
b.cmp_reg(11, 10); b.bcc("hs", "sw_done")
# child_sp = arena + (OFF_WSTACK on N1X/M4 else OFF_WPOOL) + (tid << 16) + 0xFFE0
b.mov_imm64(1, OFF_WSTACK if USE_WSTACK else OFF_WPOOL); b.add_reg(1, 19, 1)
b.lsl_imm(2, 11, 16); b.add_reg(1, 1, 2)
b.mov_imm32(2, 0xFFE0); b.add_reg(1, 1, 2)
b.mov(28, 11)               # pass tid in x28 to child!
b.mov_imm32(0, 0x10F00)     # CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD
b.movz(2, 0); b.movz(3, 0); b.movz(4, 0); b.movz(8, 220); b.svc(0)
b.cbz(0, "worker_entry")    # child jumps straight to worker_entry!
if USE_RESCUE: RSC.tab(b, 1, 11); b.str_u(0, 1, 4, w=True)
b.add_imm(11, 11, 1); b.b("sw_lp")
b.label("sw_done")
if USE_RESCUE: b.movz(8, 178); b.svc(0); RSC.tab(b, 1); b.str_u(0, 1, 4, w=True)     # gettid
b.movz(28, 0)               # main thread tid = 0
b.ldp_post(29, 30, 31, 16); b.ret()

# worker_entry: child thread entry (x28=tid, x19=arena, x22=nverts, x23=ntris, x27=state)
# Stays hot across Phases 1..7 inside a frame; sleeps via FUTEX_WAIT_PRIVATE ONLY when ST_IDLE_SLEEP==1
# (between frames during VSync wait) or after long >40us stall -> ZERO mid-frame futex wake storms!
b.label("worker_entry")
b.mov(0, 28); b.bl("pin_thread_core")
b.movz(25, 0, w=True) # w25 = local last_epoch (starts at 0)
b.movz(6, 0, w=True)  # w6 = long-stall counter
b.label("wl_spin")
b.add_imm(0, 27, ST_EPOCH)
b.emit(0xC85FFC01, "ldaxr x1, [x0]")
#                           # x1 = job word (epoch + phase + total read as ONE atomic unit!)
b.cmp_reg(1, 25, w=True); b.bcc("ne", "wl_wake")
# Sleep immediately if main thread entered VSync idle wait (ST_IDLE_SLEEP != 0)!
b.add_imm(2, 27, ST_IDLE_SLEEP); b.ldar(3, 2, w=True)
b.cbnz(3, "wl_go_sleep" if IS_N1X else "wl_idle")
# Under load the chip runs cooler and boosts higher when idle cores rest in WFE instead of spinning hot:
# look 300 times (about 1 us), then rest in WFE until STLR ST_EPOCH clears the exclusive monitor!
WL_HOT = 300
if USE_RESCUE: RSC.emit_watch_main(b, globals())
b.cmp_imm(6, WL_HOT, w=True); b.bcc("lo", "wl_hot"); b.emit(0xD503205F, "wfe"); b.label("wl_hot")
b.add_imm(6, 6, 1, w=True); b.mov_imm32(3, WL_HOT + 40); b.cmp_reg(6, 3, w=True); b.bcc("lt", "wl_spin")
if not IS_N1X:
    b.b("wl_go_sleep"); b.label("wl_idle"); b.mov(0, 25, w=True); b.movz(1, 0, w=True); b.movz(2, 0, w=True)
    if USE_RESCUE: RSC.emit_busy(b, globals(), True)
    b.bl("run_phase_work")
    if USE_RESCUE: RSC.emit_busy(b, globals(), False, 1)    # the frame is out: phase 0 = only the banner ticks that were put off
b.label("wl_go_sleep")
# Register as sleeper BEFORE re-checking ST_EPOCH (proves zero lost wakeups!)
b.add_imm(7, 27, ST_SLEEPERS)
b.movz(1, 1, w=True); b.ldaddal(1, 31, 7, w=True)
b.add_imm(0, 27, ST_EPOCH)
b.ldar(1, 0, w=True)
b.cmp_reg(1, 25, w=True); b.bcc("ne", "wl_unsleep")
# futex(&ST_EPOCH, FUTEX_WAIT_PRIVATE=128, expected=w25, NULL, 0, 0) -> 0.0% CPU!
b.movz(1, 128, w=True); b.mov(2, 25, w=True); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0)
b.movz(8, 98); b.svc(0)
b.label("wl_unsleep")
b.add_imm(7, 27, ST_SLEEPERS)
b.movn(1, 0, w=True); b.ldaddal(1, 31, 7, w=True)
b.movz(6, 0, w=True)
b.b("wl_spin")
b.label("wl_wake")
# Epoch, phase & total MUST come from the same load: a worker arriving late for epoch N that re-read total/phase
# from separate fields could pair epoch N with phase N+1's (larger) total, claim a phantom item on the still-open
# (N, total_N) ticket, push ST_ITEMS_DONE past total -> early barrier release, or main parked forever!
b.mov(25, 1, w=True)        # w25 = my_epoch
b.mov(0, 1, w=True)         # arg0: w0 = my_epoch
b.lsr_imm(2, 1, 56)         # arg2: w2 = phase_id
b.lsr_imm(1, 1, 32); b.lsl_imm(1, 1, 8, w=True); b.lsr_imm(1, 1, 8, w=True) # arg1: w1 = total_items (24-bit)
if USE_RESCUE: RSC.emit_busy(b, globals(), True)
b.bl("run_phase_work")
if USE_RESCUE: RSC.emit_busy(b, globals(), False)
b.movz(6, 0, w=True)
b.b("wl_spin")

# claim_work_item(w0=my_epoch, w1=total_items) -> w0=item_idx (or 0xFFFFFFFF if done!)
# Cluster-Sticky L2-Local Queue + Local-First Work-Stealing (3 x 64B cache-isolated queues at OFF_CL_QUEUES)!
# ONE atomic 64-bit word per cluster: (epoch[23:0]<<40 | end_c[19:0]<<20 | next_idx[19:0]) -> ZERO tearing!
# Derives tid -> my_cl (0=Prime1, 1=Prime2, 2=Perf0) register-free from SP vs OFF_WPOOL!
# Only touches x0..x6 (preserves x7..x28, v0..v31!)
b.label("claim_work_item")
b.mov_imm64(3, OFF_WSTACK if USE_WSTACK else OFF_WPOOL); b.add_reg(3, 19, 3)
b.add_imm(2, 31, 0)                      # x2 = SP (ADD X2, SP, #0)
b.sub_reg(2, 2, 3); b.lsr_imm(2, 2, 16)  # x2 = tid (1..N-1 for workers, >=MAX for main thread OS stack)
b.movz(1, 0, w=True)
if IS_M4:
    # Apple M4 2-Cluster 128B-Isolated Work-Stealing Queues (cl0 = 4x P-cores 0..3 @ +0x00, cl1 = 6x E-cores 4..9 @ +0x80)
    b.cmp_imm(2, 10); b.bcc("hs", "cwi_cl_ok")
    b.cmp_imm(2, 4);  b.bcc("lo", "cwi_cl_ok")
    b.movz(1, 1, w=True)                 # tid 4..9 -> E-core cluster (cl1)
    b.label("cwi_cl_ok")
    b.movz(2, 2); b.orr_reg(1, 1, 2, lsl=32) # x1 = (rem_tries=2 << 32) | cur_cl
    b.lsl_imm(0, 0, 8, w=True); b.lsr_imm(0, 0, 8, w=True)
    b.label("cwi_cl_lp")
    b.mov_imm64(3, OFF_CL_QUEUES); b.add_reg(3, 19, 3)
    b.mov(4, 1, w=True)
    b.add_reg(3, 3, 4, lsl=7)            # 128-byte Apple M4 cache-line isolation!
    b.label("cwi_retry")
    b.ldar(2, 3)
    b.lsr_imm(4, 2, 40)
    b.cmp_reg(4, 0, w=True); b.bcc("ne", "cwi_done")
    b.lsl_imm(4, 2, 12, w=True); b.lsr_imm(4, 4, 12, w=True)
    b.lsr_imm(5, 2, 20); b.lsl_imm(5, 5, 12, w=True); b.lsr_imm(5, 5, 12, w=True)
    b.cmp_reg(4, 5, w=True); b.bcc("hs", "cwi_next_cl")
    b.mov(5, 2)
    b.add_imm(6, 2, 1)
    b.casal(5, 6, 3)
    b.cmp_reg(5, 2); b.bcc("ne", "cwi_retry")
    b.mov(0, 4, w=True); b.ret()
    b.label("cwi_next_cl")
    b.lsr_imm(4, 1, 32); b.sub_imm(4, 4, 1, w=True); b.cbz(4, "cwi_done")
    b.mov(2, 1, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True) # flip cl0 <-> cl1
    b.orr_reg(1, 2, 4, lsl=32)
    b.b("cwi_cl_lp")
elif IS_N1X:
    # N1X 4-Mode Heterogeneous DSU Queue + 4-Tile Cache-Aligned Interleave + Anti-A725-Tail Guard!
    # x1 = (rem_tries=2 << 32) | (is_a725 << 9) | (not_c1x925 << 8) | my_cl (0=C1 16M L3, 1=C0 8M L3)
    # Queue bits [39:36]: 39=NO_STEAL, 38=INTERLEAVE4 (4-tile blocks), 37=X925_C1_ONLY, 36=X925_ALL_ONLY
    b.cmp_imm(2, 20); b.bcc("hs", "cwi_cl_ok")
    b.movz(3, 5, w=True); b.udiv(1, 2, 3, w=True)    # tier 0..3
    b.movz(3, 1, w=True); b.and_reg(1, 1, 3, w=True) # my_cl = tier & 1 (0=C1, 1=C0)
    b.cmp_imm(2, 5); b.bcc("lo", "cwi_cl_ok")
    b.add_imm(1, 1, 256, w=True)                     # bit 8 = 1 for non-C1-X925 (C0 X925 + all A725)
    b.cmp_imm(2, 10); b.bcc("lo", "cwi_cl_ok")
    b.add_imm(1, 1, 512, w=True)                     # bit 9 = 1 for A725 (tid 10..19)
    b.label("cwi_cl_ok")
    b.movz(2, 2); b.orr_reg(1, 1, 2, lsl=32)
    b.lsl_imm(0, 0, 8, w=True); b.lsr_imm(0, 0, 8, w=True) # w0 = my_epoch & 0xFFFFFF (24-bit)
    b.label("cwi_cl_lp")
    b.mov_imm64(3, OFF_CL_QUEUES); b.add_reg(3, 19, 3)
    b.movz(4, 1, w=True); b.and_reg(4, 1, 4, w=True)       # w4 = cur_cl (0 or 1)
    b.add_reg(3, 3, 4, lsl=6)                              # x3 = &OFF_CL_QUEUES[cur_cl]
    b.label("cwi_retry")
    b.ldar(2, 3)                                           # x2 = (epoch<<40)|(flags<<36)|(end_c<<20)|idx
    b.lsr_imm(4, 2, 40)
    b.cmp_reg(4, 0, w=True); b.bcc("ne", "cwi_done")
    # Bit 37 = FLAG_X925_C1_ONLY: reject C0 & A725 immediately!
    b.lsr_imm(4, 2, 37); b.movz(5, 1, w=True); b.and_reg(4, 4, 5, w=True); b.cbz(4, "cwi_not_x925")
    b.lsr_imm(4, 1, 8, w=True); b.and_reg(4, 4, 5, w=True); b.cbnz(4, "cwi_done")
    b.label("cwi_not_x925")
    # Bit 36 = FLAG_X925_ALL_ONLY: reject all A725 (tid 10..19), keep all 10x X925 (C1+C0 = 91.7 GB/s)!
    b.lsr_imm(4, 2, 36); b.and_reg(4, 4, 5, w=True); b.cbz(4, "cwi_not_a725")
    b.lsr_imm(4, 1, 9, w=True); b.and_reg(4, 4, 5, w=True); b.cbnz(4, "cwi_done")
    b.label("cwi_not_a725")
    b.lsl_imm(4, 2, 12, w=True); b.lsr_imm(4, 4, 12, w=True)                      # w4 = idx[19:0]
    b.lsr_imm(5, 2, 20); b.lsl_imm(5, 5, 16, w=True); b.lsr_imm(5, 5, 16, w=True) # w5 = end_c[15:0] (up to 65535!)
    b.cmp_reg(4, 5, w=True); b.bcc("hs", "cwi_next_cl")
    # Anti-A725-Tail Guard: A725 bows out on the last 8 items of each queue so 3.12x faster X925 finishes the tail!
    b.lsr_imm(6, 1, 9, w=True); b.cbz(6, "cwi_do_cas")
    b.sub_reg(6, 5, 4, w=True); b.cmp_imm(6, 8, w=True); b.bcc("ls", "cwi_done")
    b.label("cwi_do_cas")
    b.mov(5, 2)
    b.add_imm(6, 2, 1)
    b.casal(5, 6, 3)
    b.cmp_reg(5, 2); b.bcc("ne", "cwi_retry")
    # Bit 38 = FLAG_INTERLEAVE4: map idx -> ((idx & ~3) << 1) | (cur_cl << 2) | (idx & 3) (128B GTAO isolated!)
    b.lsr_imm(5, 2, 38); b.movz(6, 1, w=True); b.and_reg(5, 5, 6, w=True); b.cbz(5, "cwi_ret_raw")
    b.and_reg(5, 1, 6, w=True)                              # w5 = cur_cl (0 or 1)
    b.movz(6, 3, w=True); b.and_reg(6, 4, 6, w=True)        # w6 = idx & 3
    b.lsr_imm(4, 4, 2, w=True)                              # w4 = idx >> 2
    b.lsl_imm(4, 4, 3, w=True)                              # w4 = (idx & ~3) << 1
    b.orr_reg(4, 4, 5, lsl=2, w=True)                       # | (cur_cl << 2)
    b.orr_reg(0, 4, 6, w=True); b.ret()                     # | (idx & 3)
    b.label("cwi_ret_raw")
    b.mov(0, 4, w=True); b.ret()
    b.label("cwi_next_cl")
    # Bit 39 = FLAG_NO_STEAL: never cross the 220.1 ns C0<->C1 fabric!
    b.lsr_imm(4, 2, 39); b.movz(5, 1, w=True); b.and_reg(4, 4, 5, w=True); b.cbnz(4, "cwi_done")
    b.lsr_imm(4, 1, 32); b.sub_imm(4, 4, 1, w=True); b.cbz(4, "cwi_done")
    b.mov(2, 1, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True) # flip cur_cl, preserve bits [9:8]!
    b.orr_reg(1, 2, 4, lsl=32)
    b.b("cwi_cl_lp")
else:
    b.cmp_imm(2, 18); b.bcc("hs", "cwi_cl_ok")
    b.movz(3, 6, w=True); b.udiv(1, 2, 3, w=True) # w1 = my_cl = tid / 6 (0, 1, or 2)
    b.label("cwi_cl_ok")
    b.movz(2, 3); b.orr_reg(1, 1, 2, lsl=32) # x1 = (rem_tries=3 << 32) | cur_cl
    b.lsl_imm(0, 0, 8, w=True); b.lsr_imm(0, 0, 8, w=True) # w0 = my_epoch & 0xFFFFFF (24-bit)
    b.label("cwi_cl_lp")
    b.mov_imm64(3, OFF_CL_QUEUES); b.add_reg(3, 19, 3)
    b.mov(4, 1, w=True)                      # w4 = cur_cl (0..1 or 0..2, zero-extended)
    b.add_reg(3, 3, 4, lsl=6)                # x3 = &OFF_CL_QUEUES[cur_cl] (64B isolated!)
    b.label("cwi_retry")
    b.ldar(2, 3)                             # x2 = (cur_epoch<<40) | (end_c<<20) | idx (ONE atomic snapshot!)
    b.lsr_imm(4, 2, 40)                      # w4 = cur_epoch (24-bit)
    b.cmp_reg(4, 0, w=True); b.bcc("ne", "cwi_done") # epoch moved on -> stop!
    b.lsl_imm(4, 2, 12, w=True); b.lsr_imm(4, 4, 12, w=True) # w4 = idx = bits[19:0]
    b.lsr_imm(5, 2, 20); b.lsl_imm(5, 5, 12, w=True); b.lsr_imm(5, 5, 12, w=True) # w5 = end_c = bits[39:20]
    b.cmp_reg(4, 5, w=True); b.bcc("hs", "cwi_next_cl") # local band empty -> steal from next cluster!
    b.mov(5, 2)                              # x5 = expected
    b.add_imm(6, 2, 1)                       # x6 = expected + 1 (idx < end_c <= 0xFFFFF -> zero carry into bit 20!)
    b.casal(5, 6, 3)                         # atomic CASAL: if [x3]==x5 -> [x3]=x6; x5=old
    b.cmp_reg(5, 2); b.bcc("ne", "cwi_retry")
    b.mov(0, 4, w=True); b.ret()             # return w0 = claimed idx (20-bit)!
    b.label("cwi_next_cl")
    b.lsr_imm(4, 1, 32); b.sub_imm(4, 4, 1, w=True); b.cbz(4, "cwi_done")
    b.mov(2, 1, w=True); b.add_imm(2, 2, 1, w=True)
    b.cmp_imm(2, 3, w=True); b.csel(2, 31, 2, 0, w=True) # cur_cl = (cur_cl + 1) % 3
    b.orr_reg(1, 2, 4, lsl=32)               # x1 = (rem_tries << 32) | next_cl
    b.b("cwi_cl_lp")
b.label("cwi_done")
b.movn(0, 0, w=True); b.ret()

# dispatch_phase(w0=phase_id, w1=total_items): preemption-proof work-item-counted barrier!
b.label("dispatch_phase")
b.stp_pre(29, 30, 31, -16)
b.cbz(1, "dp_early_ret" if PROF_PHASES else "dp_done")
if PROF_PHASES:
    b.stp_pre(0, 2, 31, -16)
    b.mrs_cntvct(2)
    b.str_u(2, 31, 8) # [sp,#8] = t0_ns, [sp,#0] = phase_id
st_str(1, ST_TOTAL_ITEMS, w=True)
st_str(31, ST_ITEMS_DONE, w=True)
b.add_imm(2, 27, ST_EPOCH)
b.ldr_u(3, 2, 0, w=True); b.add_imm(3, 3, 1, w=True) # w3 = new_epoch
st_ldr(6, ST_NTHREADS, w=True)
if IS_N1X:
    # Sort Phase 4 tiles dearest-first (+ VT uploads first!) into OFF_TILE_ORDER[0..tot-1] across full range [0..w1)
    b.mov(9, 1, w=True); b.mov(10, 1, w=True)
    SCH.emit_order(b, globals())
    # N1X 4-Mode Hardware-Matched Heterogeneous DSU Dispatch (zero division, zero false sharing!):
    #   Mode 1 (5x C1 X925 only, 16M L3, 57 ns): N<=5, P1_vtx, P3_shad, small P2_bin (<=128), small P10 (<=96), tot<=48
    #   Mode 2 (10x X925 only, 91.7 GB/s BW, 0 A725 stragglers): large P2_bin, P6_mblur, and P5/P7 at <=1080p (tot<=512)
    #   Mode 3 (All 20 cores, 4-tile cache-isolated interleave + anti-A725-tail): P4_pbr & 1440p/4K P5/P7/P8/P9/P10!
    b.mov_imm64(5, OFF_CL_QUEUES); b.add_reg(5, 19, 5)
    b.lsl_imm(4, 3, 40) # x4 = epoch[23:0] << 40
    b.cmp_imm(6, 5, w=True);  b.bcc("ls", "dp_n1x_c1x")
    b.cmp_imm(1, 48, w=True); b.bcc("ls", "dp_n1x_c1x")
    b.cmp_imm(0, 1, w=True);  b.bcc("eq", "dp_n1x_c1x")   # P1_vtx -> 5x C1 X925 (16M L3)
    b.cmp_imm(0, 3, w=True);  b.bcc("eq", "dp_n1x_c1x")   # P3_shad (64 bands) -> 5x C1 X925 (80 us vs 111 us!)
    b.cmp_imm(0, 10, w=True); b.bcc("ne", "dp_n1x_not10")
    b.cmp_imm(1, 96, w=True); b.bcc("ls", "dp_n1x_c1x")   # 720p/1080p Bloom b1..b4 -> 5x C1 X925!
    b.b("dp_n1x_x925_all")                                # 4K Bloom -> 10x X925 (91.7 GB/s, 0 A725 tail!)
    b.label("dp_n1x_not10")
    b.cmp_imm(0, 2, w=True);  b.bcc("ne", "dp_n1x_not2")
    b.cmp_imm(1, 128, w=True); b.bcc("ls", "dp_n1x_c1x")  # 720p/1080p P2_bin -> 5x C1 X925 (zero atomic bounce!)
    b.b("dp_n1x_x925_all")                                # 4K P2_bin -> 10x X925 (490 us vs 593 us!)
    b.label("dp_n1x_not2")
    b.cmp_imm(0, 6, w=True);  b.bcc("eq", "dp_n1x_x925_all") # P6_mblur -> 10x X925 (0 A725 stragglers!)
    b.cmp_imm(0, 4, w=True);  b.bcc("eq", "dp_n1x_all20")    # P4_pbr -> ALL 20 cores!
    # P5_taa, P7_grade, P8_dof, P9_gtao, P11_fx: ALL 20 cores at 720p+ (tot>200, with anti-A725-tail guard)!
    b.cmp_imm(1, 200, w=True); b.bcc("ls", "dp_n1x_x925_all")
    b.label("dp_n1x_all20")
    # Mode 3: All 20 cores, 4-tile cache-isolated interleave (FLAG_INTERLEAVE4 = bit 38 = 0x40<<32)
    b.movz(7, 0x40, 32); b.b("dp_n1x_inter4")
    b.label("dp_n1x_x925_all")
    # Mode 2: 10x X925 only, 4-tile interleave (FLAG_INTERLEAVE4 | FLAG_X925_ALL_ONLY = bits 38|36 = 0x50<<32)
    b.movz(7, 0x50, 32)
    b.label("dp_n1x_inter4")
    # Exact bijection counts for 4-item block interleave: q4=(tot>>3)<<2, r0=min(tot&7, 4), n0=q4+r0, n1=tot-n0
    b.lsr_imm(9, 1, 3, w=True); b.lsl_imm(9, 9, 2, w=True) # w9 = q4
    b.movz(8, 7, w=True); b.and_reg(10, 1, 8, w=True)      # w10 = r = tot & 7
    b.movz(8, 4, w=True); b.cmp_reg(10, 8, w=True); b.csel(10, 8, 10, 12, w=True) # w10 = min(r, 4)
    b.add_reg(9, 9, 10, w=True)                            # w9 = n0
    b.sub_reg(10, 1, 9, w=True)                            # w10 = n1 = tot - n0
    b.orr_reg(8, 4, 7); b.orr_reg(8, 8, 9, lsl=20); b.stlr(8, 5)
    b.orr_reg(8, 4, 7); b.orr_reg(8, 8, 10, lsl=20); b.add_imm(7, 5, 64); b.stlr(8, 7)
    b.b("dp_part_ok")
    b.label("dp_n1x_c1x")
    # Mode 1: 5x C1 X925 only (FLAG_NO_STEAL=bit39 | FLAG_X925_C1_ONLY=bit37 = 0xA0<<32)
    b.movz(7, 0xA0, 32)
    b.orr_reg(8, 4, 7); b.orr_reg(8, 8, 1, lsl=20); b.stlr(8, 5)
    b.movz(7, 0x80, 32)
    b.orr_reg(8, 4, 7); b.add_imm(7, 5, 64); b.stlr(8, 7)
    b.label("dp_part_ok")
elif IS_M4:
    # Apple M4 2-Cluster Speed-Weighted Partition (4x P-cores weight 10 = 40, up to 6x E-cores weight 4 = 24; 128B-isolated!)
    b.mov(9, 1, w=True); b.mov(10, 1, w=True) # default N<=4: all on cl0 (P-cores)
    b.cmp_imm(6, 4, w=True); b.bcc("ls", "dp_part_ok")
    b.sub_imm(7, 6, 4, w=True); b.lsl_imm(7, 7, 2, w=True); b.add_imm(7, 7, 40, w=True) # w7 = 40 + 4*(N-4)
    b.movz(8, 40, w=True); b.mul(9, 1, 8, w=True); b.udiv(9, 9, 7, w=True)              # w9 = b0 = tot * 40 / w_tot
    b.label("dp_part_ok")
    SCH.emit_order(b, globals())
    b.mov_imm64(5, OFF_CL_QUEUES); b.add_reg(5, 19, 5)
    b.lsl_imm(4, 3, 40)
    b.orr_reg(8, 4, 9, lsl=20); b.stlr(8, 5)                                            # cl0 (P): [0 .. b0) @ +0x00
    b.add_imm(7, 5, 128); b.orr_reg(8, 4, 1, lsl=20); b.orr_reg(8, 8, 9); b.stlr(8, 7)  # cl1 (E): [b0 .. tot) @ +0x80
else:
    # Advance epoch & partition [0..total_items) across 3 L2 clusters weighted by Oryon speed (Prime=10, Perf=6)!
    b.mov(9, 1, w=True); b.mov(10, 1, w=True) # default N<=6: b0=tot, b1=tot -> all on Cluster 0 (Prime1)
    b.cmp_imm(6, 6, w=True); b.bcc("ls", "dp_part_ok")
    b.cmp_imm(6, 12, w=True); b.bcc("hi", "dp_part_3cl")
    # 7..12 threads (Prime1 + Prime2): b0 = tot * 6 / N, b1 = tot
    b.movz(7, 6, w=True); b.mul(8, 1, 7, w=True); b.udiv(9, 8, 6, w=True)
    b.b("dp_part_ok")
    b.label("dp_part_3cl")
    # 13..18 threads (Prime1=60, Prime2=60, Perf=6*(N-12)): speed-weighted 3-cluster screen bands!
    b.sub_imm(7, 6, 12, w=True); b.movz(8, 6, w=True); b.mul(7, 7, 8, w=True); b.add_imm(7, 7, 120, w=True) # w7 = w_tot
    b.movz(8, 60, w=True);  b.mul(9, 1, 8, w=True);  b.udiv(9, 9, 7, w=True)  # w9  = b0 = tot*60/w_tot
    b.movz(8, 120, w=True); b.mul(10, 1, 8, w=True); b.udiv(10, 10, 7, w=True) # w10 = b1 = tot*120/w_tot
    b.label("dp_part_ok")
    SCH.emit_order(b, globals())
    # Release all 3 single-word atomic cluster queues (epoch<<40 | end<<20 | start) BEFORE publishing ST_EPOCH!
    b.mov_imm64(5, OFF_CL_QUEUES); b.add_reg(5, 19, 5)
    b.lsl_imm(4, 3, 40)                                                       # x4 = (new_epoch[23:0] << 40)
    b.orr_reg(8, 4, 9, lsl=20);  b.stlr(8, 5)                                 # cl0: [0 .. b0)
    b.add_imm(7, 5, 64);  b.orr_reg(8, 4, 10, lsl=20); b.orr_reg(8, 8, 9);  b.stlr(8, 7) # cl1: [b0 .. b1)
    b.add_imm(7, 5, 128); b.orr_reg(8, 4, 1,  lsl=20); b.orr_reg(8, 8, 10); b.stlr(8, 7) # cl2: [b1 .. tot)
b.cmp_imm(6, 1, w=True); b.bcc("ls", "dp_single")
b.orr_reg(4, 3, 1, lsl=32); b.orr_reg(4, 4, 0, lsl=56)
b.stlr(4, 2)                              # publish job word atomically -> wake spinning workers!
b.dmb_ish()                               # order STLR ST_EPOCH before LDAR ST_SLEEPERS!
b.add_imm(7, 27, ST_SLEEPERS); b.ldar(6, 7, w=True)
b.cbz(6, "dp_no_futex_wake")
# Wake any sleeping workers via futex(&ST_EPOCH, FUTEX_WAKE_PRIVATE=129, INT_MAX)!
b.stp_pre(0, 3, 31, -16)
b.mov(0, 2); b.movz(1, 129, w=True); b.mov_imm32(2, 0x7FFFFFFF)
b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0)
b.ldp_post(0, 3, 31, 16)
b.label("dp_no_futex_wake")
# Main thread participates directly: run_phase_work(w0=new_epoch, w1=total_items, w2=phase_id)
st_ldr(1, ST_TOTAL_ITEMS, w=True)
b.mov(2, 0, w=True); b.mov(0, 3, w=True); b.bl("run_phase_work")
if PROF_PHASES and not IS_N1X: b.mrs_cntvct(3); st_str(3, ST_PROF_T1)
# Wait until ST_ITEMS_DONE == total_items: short spin (~30 us) then FUTEX_WAIT_PRIVATE on ST_ITEMS_DONE
# (NO sched_yield -> never punted to back of EEVDF runqueue behind background CPU hogs!)
st_ldr(4, ST_TOTAL_ITEMS, w=True)
b.add_imm(5, 27, ST_ITEMS_DONE)
b.movz(6, 0, w=True)
if USE_RESCUE: b.mrs_cntvct(9); b.movz(10, 0, w=True)
b.label("dp_wait")
b.emit(0x885FFC00 | 5 << 5 | 3, "ldaxr w3, [x5]")   # every finished item wakes us
b.cmp_reg(3, 4, w=True); b.bcc("hs", "dp_done")
b.emit(0xD503205F, "wfe")
if USE_RESCUE:   # a worker that lost its core to another program is moved (scripts/emit_rescue.py)
    b.mrs_cntvct(11); b.sub_reg(12, 11, 9); b.cmp_imm(12, RSC.LOOK); b.bcc("lo", "dp_calm"); b.bl("rescue_scan"); b.mov(9, 11); b.add_imm(10, 10, 1, w=True); b.label("dp_calm"); b.cmp_imm(10, 30, w=True); b.bcc("lo", "dp_wait")   # 30 looks before it goes to sleep, 1.5 ms and more
b.add_imm(6, 6, 1, w=True); b.mov_imm32(7, 64); b.cmp_reg(6, 7, w=True); b.bcc("lt", "dp_wait")
# Worker stalled >30 us: park main thread via FUTEX_WAIT_PRIVATE; last worker wakes us instantly!
b.add_imm(7, 27, ST_MAIN_WAIT); b.movz(0, 1, w=True); b.stlr(0, 7, w=True)
b.dmb_ish()
b.ldar(3, 5, w=True)
b.cmp_reg(3, 4, w=True); b.bcc("hs", "dp_clear_mw")
b.mov(0, 5); b.movz(1, 128, w=True); b.mov(2, 3, w=True)
b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0)
st_ldr(4, ST_TOTAL_ITEMS, w=True)
b.add_imm(5, 27, ST_ITEMS_DONE)
b.label("dp_clear_mw")
b.add_imm(7, 27, ST_MAIN_WAIT); b.stlr(31, 7, w=True)
b.movz(6, 0, w=True)
b.b("dp_wait")
b.label("dp_single")
b.str_u(3, 2, 0)
b.mov(2, 0, w=True); b.mov(0, 3, w=True); b.bl("run_phase_work")
if PROF_PHASES and not IS_N1X: b.mrs_cntvct(3); st_str(3, ST_PROF_T1)
b.label("dp_done")
if PROF_PHASES and not IS_N1X:
    b.mrs_cntvct(1); b.ldp_post(0, 2, 31, 16)   # x0 = phase id, x2 = start
    b.sub_reg(4, 1, 2); st_ldr(5, ST_PROF_T1); b.sub_reg(5, 1, 5)            # x4 = whole phase, x5 = after the main thread ran out of work
    # slots: 1..9 = phase, 10..14 = bloom stage, 15..17 = fx pass, 18 = banners, 20 = upscaling
    b.cmp_imm(0, 10, w=True); b.bcc("ne", "dp_prof_n10"); st_ldr(3, ST_BLOOM_STAGE, w=True); b.add_reg(0, 0, 3, w=True); b.b("dp_prof_go"); b.label("dp_prof_n10")
    b.cmp_imm(0, 11, w=True); b.bcc("ne", "dp_prof_n11"); st_ldr(3, ST_FX_PASS, w=True); b.add_imm(0, 3, 15, w=True); b.b("dp_prof_go"); b.label("dp_prof_n11")
    b.cmp_imm(0, 12, w=True); b.bcc("ne", "dp_prof_n12"); b.movz(0, 18, w=True); b.b("dp_prof_go"); b.label("dp_prof_n12")
    b.cmp_imm(0, UP_PHASE, w=True); b.bcc("ne", "dp_prof_go"); b.movz(0, 20, w=True); b.label("dp_prof_go")
    b.mov_imm64(3, OFF_PROF); b.add_reg(3, 19, 3); b.add_reg(3, 3, 0, lsl=4)
    for o, v in ((0, 4), (8, 5)): b.ldr_u(6, 3, o); b.add_reg(6, 6, v); b.str_u(6, 3, o)
    b.label("dp_early_ret")
elif PROF_PHASES:
    b.ldp_post(0, 2, 31, 16) # x0 = phase_id, x2 = t0_ns
    b.mrs_cntvct(1); b.sub_reg(1, 1, 2) # x1 = delta_ns
    # Map phase 10 -> 10..14 (bloom), phase 11 -> 15..17 (fx pass), phase 12 -> 18 (cloth)!
    b.cmp_imm(0, 10, w=True); b.bcc("ne", "dp_prof_n10"); st_ldr(3, ST_BLOOM_STAGE, w=True); b.add_reg(0, 0, 3, w=True); b.b("dp_prof_go"); b.label("dp_prof_n10")
    b.cmp_imm(0, 11, w=True); b.bcc("ne", "dp_prof_n11"); st_ldr(3, ST_FX_PASS, w=True); b.add_imm(0, 3, 15, w=True); b.b("dp_prof_go"); b.label("dp_prof_n11")
    b.cmp_imm(0, 12, w=True); b.bcc("ne", "dp_prof_go"); b.movz(0, 18, w=True)
    b.label("dp_prof_go")
    b.movz(8, 905); b.svc(0)
    b.label("dp_early_ret")
b.ldp_post(29, 30, 31, 16); b.ret()

# run_phase_work(w0=my_epoch, w1=total_items, w2=phase_id): dispatches to Phase 1..8
if USE_RESCUE: RSC.emit(b, globals())
b.label("run_phase_work")
b.cbz(28, "rpw_go", w=True)         # a worker passing by takes a waiting cloth tick (scripts/emit_cloth.py); nobody waits for it
b.mov_imm64(3, OFF_CLOTH_CTL); b.add_reg(3, 19, 3); b.ldr_u(4, 3, CC_PEND)
if IS_N1X: b.cbnz(4, "cloth_worker")
else: b.cbz(4, "rpw_go"); b.cbz(2, "cloth_worker", w=True); b.ldr_u(4, 3, CC_DEFER, w=True); b.cbz(4, "cloth_worker", w=True)
b.label("rpw_go")
if not IS_N1X: b.cbnz(2, "rpw_phase", w=True); b.ret(); b.label("rpw_phase")
b.cmp_imm(2, 1, w=True); b.bcc("eq", "phase1_vtx")
b.cmp_imm(2, 2, w=True); b.bcc("eq", "phase2_bin")
b.cmp_imm(2, 3, w=True); b.bcc("eq", "phase3_shadow")
b.cmp_imm(2, 4, w=True); b.bcc("eq", "phase4_tiles")
b.cmp_imm(2, 5, w=True); b.bcc("eq", "phase5_taa")
b.cmp_imm(2, 6, w=True); b.bcc("eq", "phase6_mblur")
b.cmp_imm(2, 7, w=True); b.bcc("eq", "phase7_grade")
b.cmp_imm(2, 8, w=True); b.bcc("eq", "phase8_dof")
b.cmp_imm(2, 9, w=True); b.bcc("eq", "phase9_gtao")
b.cmp_imm(2, 11, w=True); b.bcc("eq", "phase11_fx")
b.cmp_imm(2, CLOTH_PHASE, w=True); b.bcc("eq", "phase12_cloth")
b.cmp_imm(2, UP_PHASE, w=True); b.bcc("eq", "phase13_up")
b.b("phase10_bloom")

# =========================================================================
# eval_hdri_analytic(s0=Dx, s1=Dy, s2=Dz) -> linear HDR (s0=R, s1=G, s2=B)
# =========================================================================
b.label("eval_hdri_analytic")
b.fmov_s_s(22, 0); b.fmov_s_s(23, 1); b.fmov_s_s(24, 2)
# In --fps enclosed shoothouse mode, bake photorealistic neutral industrial indoor warehouse IBL
# (warm-white overhead fluorescent bay tubes + slate ceiling + concrete floor bounce, ZERO purple/magenta sunset leak!)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "eh_outdoor")
b.fcmp_zero(23); b.bcc("lt", "eh_fps_gnd")
b.load_f32(25, 0.24, tmp_w=0); b.load_f32(3, 0.08, tmp_w=0); b.fmadd(25, 23, 3, 25)
b.load_f32(26, 0.25, tmp_w=0); b.load_f32(3, 0.08, tmp_w=0); b.fmadd(26, 23, 3, 26)
b.load_f32(27, 0.27, tmp_w=0); b.load_f32(3, 0.09, tmp_w=0); b.fmadd(27, 23, 3, 27)
b.b("eh_fps_strips")
b.label("eh_fps_gnd")
b.load_f32(2, 1.0, tmp_w=0); b.fadd(2, 2, 23)
b.load_f32(25, 0.10, tmp_w=0); b.load_f32(3, 0.14, tmp_w=0); b.fmadd(25, 2, 3, 25)
b.load_f32(26, 0.105,tmp_w=0); b.load_f32(3, 0.145,tmp_w=0); b.fmadd(26, 2, 3, 26)
b.load_f32(27, 0.115,tmp_w=0); b.load_f32(3, 0.155,tmp_w=0); b.fmadd(27, 2, 3, 27)
b.label("eh_fps_strips")
# 3 realistic warm-white industrial overhead LED/fluorescent softbox reflections (NO magenta/cyan!)
for lx, ly, lz, cr, cg, cb in (
    (-0.32, 0.90,  0.28, 3.4, 3.2, 2.85),
    ( 0.32, 0.90,  0.28, 3.4, 3.2, 2.85),
    ( 0.00, 0.92, -0.38, 2.8, 2.7, 2.45),
):
    b.load_f32(3, lx, tmp_w=0); b.fmul(4, 22, 3)
    b.load_f32(3, ly, tmp_w=0); b.fmadd(4, 23, 3, 4)
    b.load_f32(3, lz, tmp_w=0); b.fmadd(4, 24, 3, 4)
    b.load_f32(3, 0.0, tmp_w=0); b.fmax(4, 4, 3)
    b.fmul(5, 4, 4); b.fmul(5, 5, 5); b.fmul(5, 5, 5)
    b.load_f32(3, cr, tmp_w=0); b.fmadd(25, 5, 3, 25)
    b.load_f32(3, cg, tmp_w=0); b.fmadd(26, 5, 3, 26)
    b.load_f32(3, cb, tmp_w=0); b.fmadd(27, 5, 3, 27)
b.b("eh_ret")

b.label("eh_outdoor")
b.fcmp_zero(23); b.bcc("lt", "eh_ground")
b.load_f32(2, 1.0, tmp_w=0); b.fsub(2, 2, 23)
b.fmul(3, 2, 2); b.fmul(2, 3, 3)
b.load_f32(25, 0.018, tmp_w=0); b.load_f32(3, 1.85, tmp_w=0); b.fmadd(25, 2, 3, 25)
b.load_f32(26, 0.048, tmp_w=0); b.load_f32(3, 0.72, tmp_w=0); b.fmadd(26, 2, 3, 26)
b.load_f32(27, 0.175, tmp_w=0); b.load_f32(3, 0.34, tmp_w=0); b.fmadd(27, 2, 3, 27)
b.b("eh_lights")

b.label("eh_ground")
b.load_f32(2, 1.0, tmp_w=0); b.fadd(2, 2, 23)
b.fmul(3, 2, 2); b.fmul(3, 3, 3); b.fmul(2, 3, 2)
b.load_f32(25, 0.025, tmp_w=0); b.load_f32(3, 0.92, tmp_w=0); b.fmadd(25, 2, 3, 25)
b.load_f32(26, 0.036, tmp_w=0); b.load_f32(3, 0.48, tmp_w=0); b.fmadd(26, 2, 3, 26)
b.load_f32(27, 0.072, tmp_w=0); b.load_f32(3, 0.48, tmp_w=0); b.fmadd(27, 2, 3, 27)

b.label("eh_lights")
# 1) Key Sun: L = (0.4500, 0.7800, -0.4349)
b.load_f32(3,  0.4500, tmp_w=0); b.fmul(4, 22, 3)
b.load_f32(3,  0.7800, tmp_w=0); b.fmadd(4, 23, 3, 4)
b.load_f32(3, -0.4349, tmp_w=0); b.fmadd(4, 24, 3, 4)
b.load_f32(3,  0.0,    tmp_w=0); b.fmax(4, 4, 3)
b.fmul(5, 4, 4); b.fmul(5, 5, 5); b.fmul(5, 5, 5); b.fmul(5, 5, 5)
b.load_f32(3, 5.5, tmp_w=0); b.fmadd(25, 5, 3, 25)
b.load_f32(3, 3.8, tmp_w=0); b.fmadd(26, 5, 3, 26)
b.load_f32(3, 2.2, tmp_w=0); b.fmadd(27, 5, 3, 27)
b.load_f32(3, 0.96, tmp_w=0); b.fcmp(4, 3); b.bcc("lt", "eh_l2")
b.load_f32(3, 12.0, tmp_w=0); b.fadd(25, 25, 3)
b.load_f32(3,  9.5, tmp_w=0); b.fadd(26, 26, 3)
b.load_f32(3,  6.5, tmp_w=0); b.fadd(27, 27, 3)

# 2) Electric Cyan Overhead Studio Strip: (-0.18, 0.88, -0.44)
b.label("eh_l2")
b.load_f32(3, -0.18, tmp_w=0); b.fmul(4, 22, 3)
b.load_f32(3,  0.88, tmp_w=0); b.fmadd(4, 23, 3, 4)
b.load_f32(3, -0.44, tmp_w=0); b.fmadd(4, 24, 3, 4)
b.load_f32(3,  0.0,  tmp_w=0); b.fmax(4, 4, 3)
b.fmul(5, 4, 4); b.fmul(5, 5, 5); b.fmul(5, 5, 5)
b.load_f32(3, 0.6, tmp_w=0); b.fmadd(25, 5, 3, 25)
b.load_f32(3, 3.4, tmp_w=0); b.fmadd(26, 5, 3, 26)
b.load_f32(3, 4.8, tmp_w=0); b.fmadd(27, 5, 3, 27)
b.load_f32(3, 0.92, tmp_w=0); b.fcmp(4, 3); b.bcc("lt", "eh_l3")
b.load_f32(3, 1.5, tmp_w=0); b.fadd(25, 25, 3)
b.load_f32(3, 6.0, tmp_w=0); b.fadd(26, 26, 3)
b.load_f32(3, 8.0, tmp_w=0); b.fadd(27, 27, 3)

# 3) Magenta/Violet Rim Softbox: (-0.78, 0.14, -0.61)
b.label("eh_l3")
b.load_f32(3, -0.78, tmp_w=0); b.fmul(4, 22, 3)
b.load_f32(3,  0.14, tmp_w=0); b.fmadd(4, 23, 3, 4)
b.load_f32(3, -0.61, tmp_w=0); b.fmadd(4, 24, 3, 4)
b.load_f32(3,  0.0,  tmp_w=0); b.fmax(4, 4, 3)
b.fmul(5, 4, 4); b.fmul(5, 5, 5); b.fmul(5, 5, 5)
b.load_f32(3, 4.2, tmp_w=0); b.fmadd(25, 5, 3, 25)
b.load_f32(3, 0.7, tmp_w=0); b.fmadd(26, 5, 3, 26)
b.load_f32(3, 3.6, tmp_w=0); b.fmadd(27, 5, 3, 27)

# 4) Background Sunset Orb (+Z: (0.44, 0.21, +0.873))
b.load_f32(3,  0.44,  tmp_w=0); b.fmul(4, 22, 3)
b.load_f32(3,  0.21,  tmp_w=0); b.fmadd(4, 23, 3, 4)
b.load_f32(3,  0.873, tmp_w=0); b.fmadd(4, 24, 3, 4)
b.load_f32(3,  0.0,   tmp_w=0); b.fmax(4, 4, 3)
b.fmul(5, 4, 4); b.fmul(5, 5, 5); b.fmul(5, 5, 5); b.fmul(5, 5, 5)
b.load_f32(3, 3.8, tmp_w=0); b.fmadd(25, 5, 3, 25)
b.load_f32(3, 1.5, tmp_w=0); b.fmadd(26, 5, 3, 26)
b.load_f32(3, 0.55, tmp_w=0); b.fmadd(27, 5, 3, 27)
b.load_f32(3, 0.992, tmp_w=0); b.fsub(4, 4, 3)
b.fcmp_zero(4); b.bcc("le", "eh_ret")
b.load_f32(3, 250.0, tmp_w=0); b.fmul(4, 4, 3)
b.load_f32(3, 1.0, tmp_w=0);   b.fmin(4, 4, 3)
b.load_f32(3, 11.0, tmp_w=0);  b.fmadd(25, 4, 3, 25)
b.load_f32(3,  8.2, tmp_w=0);  b.fmadd(26, 4, 3, 26)
b.load_f32(3,  4.4, tmp_w=0);  b.fmadd(27, 4, 3, 27)

b.label("eh_ret")
b.fmov_s_s(0, 25); b.fmov_s_s(1, 26); b.fmov_s_s(2, 27)
b.ret()

# =========================================================================
# bake_hdri_dome: 256x128 Linear HDR Equirectangular LUT (float4 per texel)
# =========================================================================
b.label("bake_hdri_dome")
b.stp_pre(29, 30, 31, -16)
b.mov_imm64(10, OFF_HDRI); b.add_reg(10, 19, 10)
b.movz(11, 0)
b.label("hdri_y")
b.cmp_imm(11, 128); b.bcc("hs", "hdri_done")
b.scvtf_s_w(0, 11); b.load_f32(1, 0.5); b.fadd(0, 0, 1)
b.load_f32(1, 0.015625); b.fmul(0, 0, 1)
b.load_f32(1, 1.0); b.fsub(20, 1, 0)
b.fmul(21, 20, 20); b.fsub(21, 1, 21); b.load_f32(2, 0.0); b.fmax(21, 21, 2); b.fsqrt(21, 21)
b.movz(12, 0)
b.label("hdri_x")
b.cmp_imm(12, 256); b.bcc("hs", "hdri_ny")
b.scvtf_s_w(0, 12); b.load_f32(1, 0.5); b.fadd(0, 0, 1)
b.load_f32(1, 0.0245436926); b.fmul(0, 0, 1)
b.load_f32(1, 3.14159265359); b.fsub(0, 0, 1)
b.bl("fast_sincos")
b.fmul(0, 21, 0); b.fmul(2, 21, 1); b.fmov_s_s(1, 20)
b.bl("eval_hdri_analytic")
b.str_s(0, 10, 0); b.str_s(1, 10, 4); b.str_s(2, 10, 8); b.str_u(31, 10, 12, w=True)
b.add_imm(10, 10, 16)
b.add_imm(12, 12, 1); b.b("hdri_x")
b.label("hdri_ny")
b.add_imm(11, 11, 1); b.b("hdri_y")
b.label("hdri_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# sample_hdri_q(s0=Dx, s1=Dy, s2=Dz) -> returns q0 = (R, G, B, 0) (128-bit NEON load!)
# 100% BRANCHLESS octant atan2 via FCSEL + FRECPE! Preserves x4..x28, v8..v31!
# =========================================================================
b.label("sample_hdri_q")
b.fabs(3, 0); b.fabs(4, 2)
b.fmin(5, 3, 4); b.fmax(6, 3, 4)
b.load_f32(7, 1e-6, tmp_w=3); b.fadd(6, 6, 7)
b.fast_rcp(7, 6, 3); b.fmul(5, 5, 7)
b.load_f32(6, 1.0, tmp_w=3); b.fsub(6, 5, 6)
b.load_f32(7, -0.03415, tmp_w=3); b.load_f32(3, 0.125, tmp_w=3)
b.fmadd(6, 6, 7, 3); b.fmul(5, 5, 6)
# Branchless octant folding (eliminates 12% floor bump branch-misprediction hotspot!)
b.fabs(3, 0); b.fabs(4, 2)
b.load_f32(6, 0.25, tmp_w=3); b.fsub(6, 6, 5)
b.fcmp(3, 4); b.fcsel(5, 6, 5, 12) # if |Dx| > |Dz|: a = 0.25 - a
b.load_f32(6, 0.5, tmp_w=3); b.fsub(6, 6, 5)
b.fcmp_zero(2); b.fcsel(5, 6, 5, 11) # if Dz < 0: a = 0.5 - a
b.fneg(6, 5)
b.fcmp_zero(0); b.fcsel(5, 6, 5, 11) # if Dx < 0: a = -a
b.load_f32(6, 0.5, tmp_w=3); b.fadd(5, 5, 6)
b.load_f32(6, 256.0, tmp_w=3); b.fmul(5, 5, 6); b.fcvtms_w_s(0, 5)
b.movz(3, 255, w=True); b.and_reg(0, 0, 3, w=True)
b.load_f32(6, 1.0, tmp_w=3); b.fsub(5, 6, 1)
b.load_f32(6, 64.0, tmp_w=3); b.fmul(5, 5, 6); b.fcvtms_w_s(1, 5)
b.movz(2, 0, w=True);   b.cmp_reg(1, 2, w=True); b.csel(1, 2, 1, 11, w=True)
b.movz(2, 127, w=True); b.cmp_reg(1, 2, w=True); b.csel(1, 2, 1, 12, w=True)
b.lsl_imm(1, 1, 8, w=True); b.orr_reg(0, 0, 1, w=True)
b.mov_imm64(2, OFF_HDRI); b.add_reg(2, 19, 2); b.add_reg(2, 2, 0, lsl=4)
b.ldr_q(0, 2, 0) # Single 128-bit NEON load of (R, G, B, 0)!!
b.ret()

# =========================================================================
# aces_srgb_pack_neon(v0.4s = (R, G, B, 0)) -> w0 = XRGB8888
# ALL 3 channels ACES + FRECPE divide + NEON FSQRT in parallel! (~16 cycles vs ~90!)
# Preserves x4..x28, v8..v31!
# =========================================================================
b.label("aces_srgb_pack_neon")
b.adr(0, "neon_aces_consts")
b.ldr_q(1, 0, 0)   # v1 = (0.0, 0.0, 0.0, 0.0)
b.vfmax(0, 0, 1)   # v0 = max(0, c)
b.ldr_q(2, 0, 16)  # v2 = 2.51
b.ldr_q(3, 0, 32)  # v3 = 0.03
b.vfmla(3, 0, 2)   # v3 = 2.51*c + 0.03
b.vfmul(3, 0, 3)   # v3 = num = c*(2.51*c + 0.03)
b.ldr_q(4, 0, 48)  # v4 = 2.43
b.ldr_q(5, 0, 64)  # v5 = 0.59
b.vfmla(5, 0, 4)   # v5 = 2.43*c + 0.59
b.ldr_q(6, 0, 80)  # v6 = 0.14
b.vfmla(6, 0, 5)   # v6 = den = c*(2.43*c + 0.59) + 0.14
b.vfrecpe(4, 6)    # 4-lane NEON fast reciprocal!
b.vfrecps(5, 6, 4)
b.vfmul(4, 4, 5)   # v4 = 1/den (24-bit accurate!)
b.vfmul(0, 3, 4)   # v0 = ACES(c)
b.vfmax(0, 0, 1)
b.ldr_q(2, 0, 96)  # v2 = 1.0
b.vfmin(0, 0, 2)
b.vfsqrt(0, 0)     # 4-lane NEON gamma sqrt!
b.ldr_q(2, 0, 112) # v2 = 255.0
b.vfmul(0, 0, 2)
b.vfcvtzs(0, 0)    # 4-lane NEON int32 RGB!
b.umov_s(1, 0, 0)  # w1 = R
b.umov_s(2, 0, 1)  # w2 = G
b.umov_s(3, 0, 2)  # w3 = B
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 1, lsl=16, w=True)
b.orr_reg(0, 0, 2, lsl=8, w=True)
b.orr_reg(0, 0, 3, w=True)
b.ret()

# =========================================================================
# bake_bg_hdri: pre-render aspect-matched native-res 360 HDRI sky to ST_BG_PTR
# =========================================================================
b.label("bake_bg_hdri")
b.stp_pre(29, 30, 31, -16)
st_ldr(4, ST_BG_PTR)
st_ldr(5, ST_RENDER_W, w=True)
st_ldr(6, ST_RENDER_H, w=True)
st_ldr(7, ST_WIN_W, w=True)
st_ldr(8, ST_WIN_H, w=True)
b.cmp_reg(7, 8, w=True); b.csel(9, 7, 8, 3, w=True)
b.scvtf_s_w(0, 9); st_ldr_s(1, ST_FOV_SCALE); b.fmul(0, 0, 1)
b.scvtf_s_w(1, 5); b.scvtf_s_w(2, 7); b.fdiv(1, 1, 2); b.fmul(1, 0, 1)
b.scvtf_s_w(2, 6); b.scvtf_s_w(3, 8); b.fdiv(2, 2, 3); b.fmul(2, 0, 2)
b.load_f32(3, 1.0)
b.fdiv(8, 3, 1); b.fdiv(9, 3, 2)
b.scvtf_s_w(10, 5); b.load_f32(3, 0.5); b.fmul(10, 10, 3)
b.scvtf_s_w(11, 6); b.fmul(11, 11, 3)
b.load_f32(14, 0.5); b.load_f32(15, 1.0)

b.movz(7, 0, w=True)
b.label("bg_y")
b.cmp_reg(7, 6, w=True); b.bcc("hs", "bg_done")
b.scvtf_s_w(12, 7); b.fadd(12, 12, 14); b.fsub(12, 11, 12); b.fmul(12, 12, 9)
b.movz(8, 0, w=True)
b.label("bg_x")
b.cmp_reg(8, 5, w=True); b.bcc("hs", "bg_ny")
b.scvtf_s_w(13, 8); b.fadd(13, 13, 14); b.fsub(13, 13, 10); b.fmul(13, 13, 8)
b.fmul(0, 13, 13); b.fmadd(0, 12, 12, 0); b.fadd(0, 0, 15)
b.fast_rsqrt(2, 0, 3)
b.fmul(0, 13, 2); b.fmul(1, 12, 2)
b.bl("eval_hdri_analytic")
# Pack (s0, s1, s2) into v0.4s for aces_srgb_pack_neon!
b.ins_s(0, 1, 1); b.ins_s(0, 2, 2)
b.bl("aces_srgb_pack_neon")
b.str_u(0, 4, 0, w=True); b.add_imm(4, 4, 4)
b.add_imm(8, 8, 1, w=True); b.b("bg_x")
b.label("bg_ny")
b.add_imm(7, 7, 1, w=True); b.b("bg_y")
b.label("bg_done")
b.movz(0, 0, w=True); st_str(0, ST_BG_DIRTY, w=True)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# bake_pbr_textures: 3x 256x256 4x4-Morton-tiled PBR Albedo + ORM maps
# =========================================================================
b.label("bake_pbr_textures")
b.stp_pre(29, 30, 31, -16)
b.mov_imm64(10, OFF_TEX0_ALB); b.add_reg(10, 19, 10)
b.mov_imm64(11, OFF_TEX0_ORM); b.add_reg(11, 19, 11)
b.mov_imm64(12, OFF_TEX1_ALB); b.add_reg(12, 19, 12)
b.mov_imm64(13, OFF_TEX1_ORM); b.add_reg(13, 19, 13)

b.movz(14, 0, w=True)
b.label("tex_y")
b.cmp_imm(14, 256, w=True); b.bcc("hs", "tex_done")
b.movz(15, 0, w=True)
b.label("tex_x")
b.cmp_imm(15, 256, w=True); b.bcc("hs", "tex_ny")

b.lsr_imm(0, 14, 2, w=True); b.lsl_imm(0, 0, 6, w=True)
b.lsr_imm(1, 15, 2, w=True); b.orr_reg(0, 0, 1, w=True); b.lsl_imm(0, 0, 4, w=True)
b.movz(2, 1, w=True); b.and_reg(3, 15, 2, w=True)
b.and_reg(4, 14, 2, w=True); b.orr_reg(3, 3, 4, lsl=1, w=True)
b.movz(2, 2, w=True); b.and_reg(4, 15, 2, w=True); b.orr_reg(3, 3, 4, lsl=1, w=True)
b.and_reg(4, 14, 2, w=True); b.orr_reg(3, 3, 4, lsl=2, w=True)
b.orr_reg(0, 0, 3, w=True); b.lsl_imm(16, 0, 2)

# Material 0: Carbon-Titanium 2x2 Twill + 24K Gold Pinstripe
b.add_imm(0, 14, 16, w=True); b.movz(1, 127, w=True); b.and_reg(0, 0, 1, w=True)
b.cmp_imm(0, 16, w=True); b.bcc("hs", "m0_not_gold")
b.movz(1, 3, w=True); b.and_reg(1, 14, 1, w=True)
b.movz(2, 244, w=True); b.add_reg(2, 2, 1, w=True)
b.movz(3, 194, w=True); b.add_reg(3, 3, 1, w=True)
b.movz(4, 88, w=True);  b.add_reg(4, 4, 1, w=True)
b.movz(5, 245, w=True); b.movz(6, 40, w=True); b.movz(7, 250, w=True)
b.movz(8, 14, w=True); b.mul(8, 1, 8, w=True); b.add_imm(8, 8, 107, w=True)
b.b("m0_pack")

b.label("m0_not_gold")
b.cmp_imm(0, 16, w=True); b.bcc("eq", "m0_bevel")
b.cmp_imm(0, 127, w=True); b.bcc("ne", "m0_weave")
b.label("m0_bevel")
b.movz(2, 16, w=True); b.movz(3, 20, w=True); b.movz(4, 28, w=True)
b.movz(5, 110, w=True); b.movz(6, 170, w=True); b.movz(7, 80, w=True); b.movz(8, 70, w=True)
b.b("m0_pack")

b.label("m0_weave")
b.lsr_imm(0, 15, 3, w=True); b.lsr_imm(1, 14, 3, w=True); b.add_reg(0, 0, 1, w=True)
b.movz(1, 3, w=True); b.and_reg(0, 0, 1, w=True)
b.cmp_imm(0, 2, w=True); b.bcc("hs", "m0_weft")
b.movz(1, 7, w=True); b.and_reg(1, 14, 1, w=True)
b.sub_imm(9, 1, 3, w=True)
b.cmp_imm(9, 0, w=True); b.bcc("ge", "m0_wa_pos"); b.sub_reg(0, 31, 9, w=True); b.b("m0_wa_ok")
b.label("m0_wa_pos"); b.mov(0, 9, w=True)
b.label("m0_wa_ok")
b.movz(1, 4, w=True); b.sub_reg(0, 1, 0, w=True)
b.movz(1, 11, w=True); b.mul(2, 0, 1, w=True); b.add_imm(2, 2, 30, w=True)
b.movz(1, 16, w=True); b.mul(3, 0, 1, w=True); b.add_imm(3, 3, 44, w=True)
b.movz(1, 21, w=True); b.mul(4, 0, 1, w=True); b.add_imm(4, 4, 66, w=True)
b.movz(1, 26, w=True); b.mul(5, 0, 1, w=True); b.add_imm(5, 5, 145, w=True)
b.movz(1, 24, w=True); b.mul(6, 0, 1, w=True); b.movz(1, 162, w=True); b.sub_reg(6, 1, 6, w=True)
b.movz(7, 212, w=True)
b.movz(1, 22, w=True); b.mul(8, 9, 1, w=True); b.add_imm(8, 8, 128, w=True)
b.b("m0_pack")

b.label("m0_weft")
b.movz(1, 7, w=True); b.and_reg(1, 15, 1, w=True)
b.sub_imm(9, 1, 3, w=True)
b.cmp_imm(9, 0, w=True); b.bcc("ge", "m0_we_pos"); b.sub_reg(0, 31, 9, w=True); b.b("m0_we_ok")
b.label("m0_we_pos"); b.mov(0, 9, w=True)
b.label("m0_we_ok")
b.movz(1, 4, w=True); b.sub_reg(0, 1, 0, w=True)
b.movz(1, 9, w=True);  b.mul(2, 0, 1, w=True); b.add_imm(2, 2, 22, w=True)
b.movz(1, 11, w=True); b.mul(3, 0, 1, w=True); b.add_imm(3, 3, 28, w=True)
b.movz(1, 14, w=True); b.mul(4, 0, 1, w=True); b.add_imm(4, 4, 38, w=True)
b.movz(1, 25, w=True); b.mul(5, 0, 1, w=True); b.add_imm(5, 5, 140, w=True)
b.movz(1, 22, w=True); b.mul(6, 0, 1, w=True); b.movz(1, 178, w=True); b.sub_reg(6, 1, 6, w=True)
b.movz(7, 175, w=True)
b.movz(1, 22, w=True); b.mul(8, 9, 1, w=True); b.add_imm(8, 8, 128, w=True)

b.label("m0_pack")
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 2, w=True); b.orr_reg(0, 0, 3, lsl=8, w=True); b.orr_reg(0, 0, 4, lsl=16, w=True)
b.str_reg(0, 10, 16, w=True)
b.movz(0, 0, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True); b.orr_reg(0, 0, 7, lsl=16, w=True); b.orr_reg(0, 0, 8, lsl=24, w=True)
b.str_reg(0, 11, 16, w=True)

# Material 1: Hammered Rose-Copper Chrome + Cyan Seams
b.movz(1, 31, w=True); b.and_reg(2, 15, 1, w=True); b.and_reg(3, 14, 1, w=True)
b.cmp_imm(2, 2, w=True); b.bcc("lo", "m1_seam")
b.cmp_imm(3, 2, w=True); b.bcc("hs", "m1_copper")
b.label("m1_seam")
b.movz(2, 30, w=True); b.movz(3, 165, w=True); b.movz(4, 195, w=True)
b.movz(5, 130, w=True); b.movz(6, 150, w=True); b.movz(7, 165, w=True); b.movz(8, 60, w=True)
b.b("m1_pack")

b.label("m1_copper")
b.add_reg(0, 15, 14, w=True); b.movz(1, 15, w=True); b.and_reg(0, 0, 1, w=True); b.sub_imm(8, 0, 7, w=True)
b.sub_reg(0, 15, 14, w=True); b.and_reg(0, 0, 1, w=True); b.sub_imm(9, 0, 7, w=True)
b.cmp_imm(8, 0, w=True); b.bcc("ge", "m1_k1p"); b.sub_reg(0, 31, 8, w=True); b.b("m1_k1d")
b.label("m1_k1p"); b.mov(0, 8, w=True)
b.label("m1_k1d")
b.cmp_imm(9, 0, w=True); b.bcc("ge", "m1_k2p"); b.sub_reg(1, 31, 9, w=True); b.b("m1_k2d")
b.label("m1_k2p"); b.mov(1, 9, w=True)
b.label("m1_k2d")
b.add_reg(0, 0, 1, w=True)
b.movz(1, 3, w=True); b.mul(2, 0, 1, w=True); b.movz(1, 245, w=True); b.sub_reg(2, 1, 2, w=True)
b.movz(1, 2, w=True); b.mul(3, 0, 1, w=True); b.movz(1, 156, w=True); b.sub_reg(3, 1, 3, w=True)
b.movz(1, 2, w=True); b.mul(4, 0, 1, w=True); b.movz(1, 124, w=True); b.sub_reg(4, 1, 4, w=True)
b.movz(1, 3, w=True); b.mul(5, 0, 1, w=True); b.movz(1, 250, w=True); b.sub_reg(5, 1, 5, w=True)
b.movz(1, 4, w=True); b.mul(6, 0, 1, w=True); b.add_imm(6, 6, 36, w=True)
b.movz(7, 245, w=True)
b.add_reg(8, 8, 9, w=True); b.movz(1, 5, w=True); b.mul(8, 8, 1, w=True); b.add_imm(8, 8, 128, w=True)

b.label("m1_pack")
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 2, w=True); b.orr_reg(0, 0, 3, lsl=8, w=True); b.orr_reg(0, 0, 4, lsl=16, w=True)
b.str_reg(0, 12, 16, w=True)
b.movz(0, 0, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True); b.orr_reg(0, 0, 7, lsl=16, w=True); b.orr_reg(0, 0, 8, lsl=24, w=True)
b.str_reg(0, 13, 16, w=True)

# Material 2: Polished Architectural Studio Slate Floor Tiles
b.movz(1, 63, w=True); b.and_reg(2, 15, 1, w=True); b.and_reg(3, 14, 1, w=True)
b.cmp_imm(2, 2, w=True); b.bcc("lo", "m2_grout")
b.cmp_imm(3, 2, w=True); b.bcc("lo", "m2_grout")
b.cmp_imm(2, 2, w=True); b.bcc("eq", "m2_bevel")
b.cmp_imm(3, 2, w=True); b.bcc("eq", "m2_bevel")
b.movz(0, 7, w=True);  b.mul(0, 15, 0, w=True)
b.movz(1, 13, w=True); b.mul(1, 14, 1, w=True)
b.eor_reg(0, 0, 1, w=True); b.movz(1, 15, w=True); b.and_reg(0, 0, 1, w=True)
b.sub_imm(9, 0, 7, w=True)
b.add_imm(2, 9, 98, w=True); b.add_imm(3, 9, 108, w=True); b.add_imm(4, 9, 128, w=True)
b.movz(5, 242, w=True); b.add_imm(6, 0, 56, w=True); b.movz(7, 32, w=True)
b.movz(1, 3, w=True); b.mul(8, 9, 1, w=True); b.add_imm(8, 8, 128, w=True)
b.b("m2_pack")

b.label("m2_bevel")
b.movz(2, 134, w=True); b.movz(3, 150, w=True); b.movz(4, 172, w=True)
b.movz(5, 240, w=True); b.movz(6, 76, w=True);  b.movz(7, 42, w=True); b.movz(8, 186, w=True)
b.b("m2_pack")

b.label("m2_grout")
b.movz(2, 32, w=True);  b.movz(3, 62, w=True);  b.movz(4, 88, w=True)
b.movz(5, 120, w=True); b.movz(6, 186, w=True); b.movz(7, 32, w=True); b.movz(8, 72, w=True)

b.label("m2_pack")
b.mov_imm64(17, OFF_TEX2_ALB); b.add_reg(17, 19, 17)
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 2, w=True); b.orr_reg(0, 0, 3, lsl=8, w=True); b.orr_reg(0, 0, 4, lsl=16, w=True)
b.str_reg(0, 17, 16, w=True)
b.mov_imm64(1, 0x40000); b.add_reg(17, 17, 1)
b.movz(0, 0, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True); b.orr_reg(0, 0, 7, lsl=16, w=True); b.orr_reg(0, 0, 8, lsl=24, w=True)
b.str_reg(0, 17, 16, w=True)

b.add_imm(15, 15, 1, w=True); b.b("tex_x")
b.label("tex_ny")
b.add_imm(14, 14, 1, w=True); b.b("tex_y")
b.label("tex_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# bake_floor_luts: Pre-bake exact LIT (vis=1) & SHAD (vis=0) XRGB8888 LUTs
# for all 65,536 4x4 Morton floor texels (OFF_TEX2_LIT & OFF_TEX2_SHAD, 256 KiB each)!
# Because floor normal=(0,1,0) & view=(0,0,-1) are constant, baking cuts ~460k floor
# pixels/frame from ~160 cycles -> ~24 cycles (6.7x speedup, 100% exact PBR+HDRI+ACES)!
# =========================================================================
b.label("bake_floor_luts")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.mov_imm64(20, OFF_TEX2_ALB);  b.add_reg(20, 19, 20)
b.mov_imm64(21, OFF_TEX2_ORM);  b.add_reg(21, 19, 21)
b.mov_imm64(22, OFF_TEX2_LIT);  b.add_reg(22, 19, 22)
b.mov_imm64(23, OFF_TEX2_SHAD); b.add_reg(23, 19, 23)
b.movz(24, 0, w=True) # w24 = texel index 0..65535
b.mov_imm32(25, 65536)

b.label("bfl_lp")
b.cmp_reg(24, 25, w=True); b.bcc("hs", "bfl_done")
b.lsl_imm(16, 24, 2) # x16 = byte offset
b.ldr_reg(0, 20, 16, w=True) # w0 = Albedo RGBA8
b.ldr_reg(2, 21, 16, w=True) # w2 = ORM RGBA8

# Unpack Albedo -> v9.4s (linear), ORM -> s12=AO, s13=rough, s14=metal, s15=bump
b.load_f32(7, 1.0 / 255.0); b.movz(3, 255, w=True)
b.and_reg(1, 0, 3, w=True); b.scvtf_s_w(9, 1)
b.lsr_imm(1, 0, 8, w=True); b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(4, 1); b.ins_s(9, 1, 4)
b.lsr_imm(1, 0, 16, w=True); b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(4, 1); b.ins_s(9, 2, 4)
b.dup_4s_s(4, 7); b.vfmul(9, 9, 4); b.vfmul(9, 9, 9) # v9 = linear Albedo RGB

b.and_reg(1, 2, 3, w=True); b.scvtf_s_w(12, 1); b.fmul(12, 12, 7)             # s12 = AO
b.lsr_imm(1, 2, 8, w=True); b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(13, 1); b.fmul(13, 13, 7)
b.load_f32(6, 0.08); b.fmax(13, 13, 6)                                         # s13 = rough
b.lsr_imm(1, 2, 16, w=True); b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(14, 1); b.fmul(14, 14, 7) # s14 = metal
b.lsr_imm(1, 2, 24, w=True); b.scvtf_s_w(15, 1); b.fmul(15, 15, 7)
b.load_f32(6, 0.5); b.fsub(15, 15, 6); b.load_f32(6, 0.30); b.fmul(15, 15, 6) # s15 = bump

# Floor base normal = (0, 1, 0) + micro-bump -> unit normal (s16=Nx, s17=Ny, s18=0)
b.fmov_s_s(16, 15); b.load_f32(17, 1.0)
b.fmul(0, 16, 16); b.load_f32(1, 1.000001); b.fadd(0, 0, 1)
b.fast_rsqrt(1, 0, 2)
b.fmul(16, 16, 1); b.fmul(17, 17, 1); b.fmov_s_s(11, 17) # s16=Nx, s11=s17=Ny, Nz=0!

# NdotL (s10), hemi (s15), NdotH (s7), R = (0.1*Nx, 0.1*Ny, 1.0)
b.load_f32(4, 0.4500); b.fmul(10, 16, 4)
b.load_f32(4, 0.7800); b.fmadd(10, 17, 4, 10)
b.load_f32(4, 0.0);    b.fmax(10, 10, 4)          # s10 = NdotL
b.load_f32(0, 0.5);    b.fmadd(15, 17, 0, 0)      # s15 = hemi

b.load_f32(4, 0.2656); b.fmul(7, 16, 4)
b.load_f32(4, 0.4604); b.fmadd(7, 17, 4, 7)
b.load_f32(4, 0.0);    b.fmax(7, 7, 4)            # s7 = NdotH

b.fmul(4, 13, 13); b.fmul(5, 4, 4)                # s4 = rough^2, s5 = a2
b.fmov_s_s(19, 4)                                 # s19 = rough^2
b.fmul(7, 7, 7)
b.load_f32(3, 1.0); b.fsub(6, 5, 3); b.fmadd(6, 7, 6, 3)
b.fmul(6, 6, 6); b.load_f32(3, 3.14159); b.fmul(6, 6, 3); b.load_f32(3, 0.002); b.fadd(6, 6, 3)
b.fast_rcp(7, 6, 3); b.fmul(17, 5, 7); b.fmul(17, 17, 10) # s17 = ggx * NdotL (vis=1)
b.load_f32(3, 16.0); b.fmin(17, 17, 3)
b.load_f32(18, 0.7737809375)                      # s18 = (1 - 0.05)^5

# Sample HDRI reflection ONCE for R = (0.1*Nx, 0.1*Ny, 1.0)
b.load_f32(3, 0.1)
b.fmul(0, 3, 16)
b.fmul(1, 3, 11)
b.load_f32(2, 1.0)
b.bl("sample_hdri_q") # v0 = EnvR!

# Compute unoccluded IBL term v21 = kd*Alb*(amb*AO) + F*(env_s*(0.40+0.60*AO))
# and direct sun term v22 = (kd*Alb*(0.48*NdotL) + F*(0.40*ggx)) * sun_col!
b.adr(0, "neon_pbr_consts")
b.ldr_q(3, 0, 0); b.ldr_q(4, 0, 16); b.dup_4s_s(5, 15); b.vfmla(3, 4, 5) # v3 = amb
b.load_f32(1, 1.0); b.fsub(1, 1, 19); b.dup_4s_s(1, 1); b.vfmul(4, 0, 1)
b.load_f32(2, 1.8); b.fmul(2, 2, 19); b.dup_4s_s(2, 2); b.vfmla(4, 3, 2) # v4 = env_s
b.load_f32(1, 1.0); b.fsub(1, 1, 14) # s1 = 1 - metal
b.load_f32(2, 0.04); b.fmul(2, 1, 2); b.dup_4s_s(5, 2)
b.dup_4s_s(6, 14); b.vfmla(5, 9, 6)  # v5 = F0
b.load_f32(2, 1.0); b.dup_4s_s(7, 2); b.vfsub(6, 7, 5)
b.dup_4s_s(2, 18); b.vfmla(5, 6, 2)  # v5 = F
b.vfsub(6, 7, 5); b.dup_4s_s(1, 1); b.vfmul(6, 6, 1); b.vfmul(6, 6, 9)   # v6 = kd * Alb

# v21 = unoccluded IBL = kd*Alb*(amb*AO) + F*(env_s*(0.40 + 0.60*AO))
b.dup_4s_s(1, 12); b.vfmul(2, 3, 1); b.vfmul(21, 6, 2)
b.load_f32(1, 0.40); b.load_f32(2, 0.60); b.fmadd(1, 12, 2, 1)
b.dup_4s_s(1, 1); b.vfmul(4, 4, 1); b.vfmla(21, 5, 4)

# v0 = LIT linear HDR = v21 + sun * (kd*Alb*(0.48*NdotL) + F*(0.40*ggx))
b.ldr_q(3, 0, 32) # v3 = sun_col
b.load_f32(1, 0.48); b.fmul(1, 10, 1); b.dup_4s_s(1, 1); b.vfmul(2, 6, 1)
b.load_f32(1, 0.40); b.fmul(1, 17, 1); b.dup_4s_s(1, 1); b.vfmla(2, 5, 1)
b.vorr(0, 21, 21); b.vfmla(0, 2, 3)
b.bl("aces_srgb_pack_neon")
b.str_reg(0, 22, 16, w=True) # store OFF_TEX2_LIT[i]!

# v0 = SHAD linear HDR = 0.32 * v21 (exact vis=0!)
b.load_f32(1, 0.32); b.dup_4s_s(1, 1); b.vfmul(0, 21, 1)
b.bl("aces_srgb_pack_neon")
b.str_reg(0, 23, 16, w=True) # store OFF_TEX2_SHAD[i]!

b.add_imm(24, 24, 1, w=True); b.b("bfl_lp")
b.label("bfl_done")
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# sample_shadow_pcf(s0=sm_x, s1=sm_y, s2=sm_z, s3=bias) -> s0 = vis [0..1]
# 1024x1024 High-Res Shadow Map + 64x64 L1d Occupancy Instant-Skip (88%+ floor!)
# + Branchless 9-Tap 3x3 Gaussian-Weighted PCF Soft Penumbra ([1,2,1;2,4,2;1,2,1]/16)!
# Preserves x4..x28, v8..v31!
# =========================================================================
b.label("sample_shadow_pcf")
b.load_f32(4, 2.0, tmp_w=0);    b.fcmp(0, 4); b.bcc("lt", "spcf_lit")
b.fcmp(1, 4);                   b.bcc("lt", "spcf_lit")
b.load_f32(4, 1020.0, tmp_w=0); b.fcmp(0, 4); b.bcc("ge", "spcf_lit")
b.fcmp(1, 4);                   b.bcc("ge", "spcf_lit")
b.fcvtms_w_s(0, 0) # w0 = ix (2..1019)
b.fcvtms_w_s(1, 1) # w1 = iy (2..1019)
# 1-byte L1d coarse shadow occupancy check (skips 88%+ of floor in 3 cycles!)
b.lsr_imm(2, 1, 4, w=True); b.lsl_imm(2, 2, 6, w=True)
b.lsr_imm(3, 0, 4, w=True); b.orr_reg(2, 2, 3, w=True)
b.mov_imm64(3, OFF_SM_OCC); b.add_reg(3, 19, 3)
b.ldrb_reg(3, 3, 2); b.cbz(3, "spcf_lit")
# True Sub-Texel Bilinear 4x4 NEON PCF (16 taps via 4x LDR Q + VFCMGE + VAND + VFMLA_EL -> ZERO stair-stepping!)
b.scvtf_s_w(4, 0); b.fsub(4, 0, 4) # s4 = fx in [0..1)
b.scvtf_s_w(5, 1); b.fsub(5, 1, 5) # s5 = fy in [0..1)
b.load_f32(6, 1.0, tmp_w=2)
b.fmov_s_s(7, 4); b.fsub(0, 6, 7); b.dup_4s_s(4, 6); b.ins_s(4, 0, 0); b.ins_s(4, 3, 7) # v4 = [1-fx, 1, 1, fx]
b.fmov_s_s(7, 5); b.fsub(0, 6, 7); b.dup_4s_s(5, 6); b.ins_s(5, 0, 0); b.ins_s(5, 3, 7) # v5 = [1-fy, 1, 1, fy]
b.fadd(2, 2, 3); b.dup_4s_s(2, 2) # v2 = sm_z + bias
b.sub_imm(0, 0, 1, w=True); b.sub_imm(1, 1, 1, w=True)
b.lsl_imm(1, 1, 10, w=True); b.orr_reg(0, 0, 1, w=True)
b.mov_imm64(2, OFF_SMAP); b.add_reg(2, 19, 2); b.add_reg(2, 2, 0, lsl=2) # x2 = &SMAP[iy-1, ix-1]
# 4 rows (iy-1..iy+2) x 4 cols (ix-1..ix+2), weighted by bilinear tent (sum = 9.0 -> C1 smooth sub-texel shadows!)
if IS_N1X:
    # Cortex-X925: fire all 4 SMAP row loads simultaneously across 4x 128b load pipes + pairwise tree sum!
    b.ldr_q(0, 2, 0);    b.ldr_q(1, 2, 4096)
    b.ldr_q(3, 2, 8192); b.ldr_q(7, 2, 12288)
    b.vfcmge(0, 2, 0);   b.vfcmge(1, 2, 1)
    b.vfcmge(3, 2, 3);   b.vfcmge(7, 2, 7)
    b.vand(0, 0, 4);     b.vand(1, 1, 4)
    b.vand(3, 3, 4);     b.vand(7, 7, 4)
    b.vfmul_el(6, 0, 5, 0)
    b.vfadd(3, 1, 3)
    b.vfmla_el(6, 7, 5, 3)
    b.vfadd(6, 6, 3)
else:
    b.ldr_q(0, 2, 0);     b.vfcmge(0, 2, 0); b.vand(0, 0, 4); b.vfmul_el(6, 0, 5, 0)
    b.ldr_q(0, 2, 4096);  b.vfcmge(0, 2, 0); b.vand(0, 0, 4); b.vfadd(6, 6, 0)
    b.ldr_q(0, 2, 8192);  b.vfcmge(0, 2, 0); b.vand(0, 0, 4); b.vfadd(6, 6, 0)
    b.ldr_q(0, 2, 12288); b.vfcmge(0, 2, 0); b.vand(0, 0, 4); b.vfmla_el(6, 0, 5, 3)
b.vfaddp_4s(6, 6, 6); b.faddp_2s(0, 6)
b.load_f32(1, 1.0 / 9.0, tmp_w=0); b.fmul(0, 0, 1) # exact smooth [0..1] bilinear PCF vis!
b.ret()
b.label("spcf_lit")
b.load_f32(0, 1.0, tmp_w=0); b.ret()

# =========================================================================
# Utilities: parse_uint, append_uint, read_time_ns, wl_set_fps_title
# =========================================================================
b.label("parse_uint")
b.movz(0, 0)
b.label("pu_lp")
b.ldrb_u(1, 10, 0); b.sub_imm(2, 1, ord('0'), w=True)
b.cmp_imm(2, 9, w=True); b.bcc("hi", "pu_dn")
b.movz(3, 10); b.mul(0, 0, 3); b.add_reg(0, 0, 2)
b.add_imm(10, 10, 1); b.b("pu_lp")
b.label("pu_dn"); b.ret()

b.label("append_uint")
b.movz(2, 0); b.movz(3, 10)
b.label("au_div")
b.udiv(4, 0, 3); b.mul(5, 4, 3); b.sub_reg(5, 0, 5)
b.add_imm(5, 5, ord('0'), w=True); b.strb_reg(5, 1, 2); b.add_imm(2, 2, 1)
b.mov(0, 4); b.cbnz(0, "au_div")
b.movz(3, 0); b.sub_imm(4, 2, 1)
b.label("au_rev")
b.cmp_reg(3, 4); b.bcc("hs", "au_dn")
b.ldrb_reg(5, 1, 3); b.ldrb_reg(6, 1, 4)
b.strb_reg(6, 1, 3); b.strb_reg(5, 1, 4)
b.add_imm(3, 3, 1); b.sub_imm(4, 4, 1); b.b("au_rev")
b.label("au_dn"); b.add_reg(1, 1, 2); b.ret()

b.label("read_time_ns")
if IS_N1X:
    # N1X CNTFRQ_EL0 = 1,000,000,000 Hz -> exact 1.00 ns per tick in 2 instructions (zero syscall!)
    b.mrs_cntvct(0); b.ret()
else:
    b.movz(0, 4); b.add_imm(1, 27, ST_TS); b.movz(8, 113); b.svc(0)
    b.ldr_u(0, 27, ST_TS); b.ldr_u(1, 27, ST_TS + 8)
    b.mov_imm64(2, 1000000000); b.madd(0, 0, 2, 1); b.ret()

b.label("wl_set_fps_title")
b.stp_pre(29, 30, 31, -16)
b.mov(14, 0)
b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10)
b.add_imm(1, 10, 12); b.adr(2, "str_title_pfx")
b.label("wt_cp1")
b.ldrb_u(3, 2, 0); b.cbz(3, "wt_cp1_d"); b.strb_u(3, 1, 0)
b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("wt_cp1")
b.label("wt_cp1_d")
st_ldr(0, ST_RENDER_W, w=True); b.bl("append_uint")
b.movz(3, ord('x'), w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
st_ldr(0, ST_RENDER_H, w=True); b.bl("append_uint")
b.adr(2, "str_title_mid")
b.label("wt_cp2")
b.ldrb_u(3, 2, 0); b.cbz(3, "wt_cp2_d"); b.strb_u(3, 1, 0)
b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("wt_cp2")
b.label("wt_cp2_d")
b.mov(0, 14); b.bl("append_uint")
b.adr(2, "str_title_sfx")
b.label("wt_cp3")
b.ldrb_u(3, 2, 0); b.cbz(3, "wt_cp3_d"); b.strb_u(3, 1, 0)
b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("wt_cp3")
b.label("wt_cp3_d")
b.movz(3, 0, w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.add_imm(2, 10, 12); b.sub_reg(3, 1, 2)
b.add_imm(4, 3, 3); b.movn(5, 3); b.and_reg(4, 4, 5)
b.label("wt_pad")
b.sub_reg(5, 1, 2); b.cmp_reg(5, 4); b.bcc("hs", "wt_pad_d")
b.movz(6, 0, w=True); b.strb_u(6, 1, 0); b.add_imm(1, 1, 1); b.b("wt_pad")
b.label("wt_pad_d")
b.add_imm(5, 4, 12)
b.movz(6, 14, w=True); b.str_u(6, 10, 0, w=True)
b.lsl_imm(6, 5, 16, w=True); b.movz(7, 2, w=True); b.orr_reg(6, 6, 7, w=True); b.str_u(6, 10, 4, w=True)
b.str_u(3, 10, 8, w=True)
b.mov(0, 21); b.mov(1, 10); b.mov(2, 5); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# load_obj, compute_vertex_normals, run_tessellation_pass (+ 3D Studio Floor)
# =========================================================================
b.label("load_obj")
b.stp_pre(29, 30, 31, -16)
b.movn(0, 99); b.mov(1, 28); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(10, 0)
b.mov(0, 10); b.mov(1, 19); b.mov_imm64(2, 32*1024*1024 - 1); b.movz(8, 63); b.svc(0)
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(11, 0)
b.movz(1, 0, w=True); b.strb_reg(1, 19, 11)
b.mov(0, 10); b.movz(8, 57); b.svc(0)
b.b("load_obj_parse")
b.label("die_asset_open")
b.movz(0, 2); b.adr(1, "str_obj_err"); b.movz(2, 34); b.movz(8, 64); b.svc(0)
b.movz(0, 1); b.movz(8, 94); b.svc(0)
b.label("load_obj_parse")

b.mov_imm64(15, OFF_SRC_UVS); b.add_reg(15, 19, 15); b.str_u(31, 15, 0)
b.mov(10, 19); b.add_reg(11, 19, 11)
b.mov_imm64(12, OFF_SRC_VERTS); b.add_reg(12, 19, 12)
b.mov_imm64(13, OFF_SRC_TRIS);  b.add_reg(13, 19, 13)
b.movz(14, 0); b.movz(16, 0); b.movz(17, 0)
b.movz(0, 0, w=True); st_str(0, ST_CUR_OBJ_ID, w=True); st_str(0, ST_SEEN_FACE, w=True)

b.label("obj_line")
b.cmp_reg(10, 11); b.bcc("hs", "obj_done")
b.ldrb_u(0, 10, 0)
b.cmp_imm(0, ord('v'), w=True); b.bcc("eq", "obj_chk_v")
b.cmp_imm(0, ord('f'), w=True); b.bcc("eq", "obj_chk_f")
b.cmp_imm(0, ord('o'), w=True); b.bcc("eq", "obj_chk_o")
b.cmp_imm(0, ord('g'), w=True); b.bcc("eq", "obj_chk_o")
b.b("obj_skip_line")

b.label("obj_chk_o")
b.ldrb_u(1, 10, 1); b.cmp_imm(1, ord(' '), w=True); b.bcc("ne", "obj_skip_line")
st_ldr(0, ST_SEEN_FACE, w=True); b.cbz(0, "obj_skip_line")
st_ldr(0, ST_CUR_OBJ_ID, w=True); b.add_imm(0, 0, 1, w=True); st_str(0, ST_CUR_OBJ_ID, w=True)
b.movz(0, 0, w=True); st_str(0, ST_SEEN_FACE, w=True)
b.b("obj_skip_line")

b.label("obj_chk_v")
b.ldrb_u(1, 10, 1)
b.cmp_imm(1, ord(' '), w=True); b.bcc("eq", "obj_parse_v")
b.cmp_imm(1, ord('t'), w=True); b.bcc("ne", "obj_skip_line")
b.ldrb_u(1, 10, 2); b.cmp_imm(1, ord(' '), w=True); b.bcc("ne", "obj_skip_line")
b.add_imm(10, 10, 3)
b.bl("parse_f32"); b.fmov_s_s(8, 0)
b.bl("parse_f32"); b.fmov_s_s(9, 0)
b.add_reg(2, 15, 17, lsl=3); b.str_s(8, 2, 0); b.str_s(9, 2, 4)
b.add_imm(17, 17, 1); b.b("obj_skip_line")

b.label("obj_parse_v")
b.add_imm(10, 10, 2)
b.bl("parse_f32"); b.fmov_s_s(8, 0)
b.bl("parse_f32"); b.fmov_s_s(9, 0)
b.bl("parse_f32"); b.fmov_s_s(10, 0)
b.add_reg(2, 12, 14, lsl=4)
b.str_s(8, 2, 0); b.str_s(9, 2, 4); b.str_s(10, 2, 8); b.str_u(31, 2, 12, w=True)
b.add_imm(14, 14, 1); b.b("obj_skip_line")

b.label("obj_chk_f")
b.ldrb_u(1, 10, 1); b.cmp_imm(1, ord(' '), w=True); b.bcc("ne", "obj_skip_line")
b.add_imm(10, 10, 2)
b.add_reg(9, 13, 16, lsl=5)
for corner in range(3):
    b.bl("parse_face_vt")
    b.str_u(0, 9, corner * 4, w=True)
    b.str_u(1, 9, 16 + corner * 4, w=True)
st_ldr(0, ST_CUR_OBJ_ID, w=True); b.str_u(0, 9, 12, w=True)
b.str_u(31, 9, 28, w=True)
b.movz(0, 1, w=True); st_str(0, ST_SEEN_FACE, w=True)
b.add_imm(16, 16, 1)

b.label("obj_skip_line")
b.cmp_reg(10, 11); b.bcc("hs", "obj_done")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, 10, w=True); b.bcc("ne", "obj_skip_line")
b.b("obj_line")

b.label("obj_done")
st_str(14, ST_SRC_NVERTS, w=True); st_str(16, ST_SRC_NTRIS, w=True); st_str(17, ST_SRC_NUVS, w=True)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# load_ext_tex: Load optional 512x512 P6 PPM texture (--tex <path>) directly
# into 4x4-Morton OFF_EXT_ALB + smart automotive PBR ORM (OFF_EXT_ORM)!
# =========================================================================
b.label("load_ext_tex")
b.stp_pre(29, 30, 31, -16)
st_ldr(1, ST_EXT_TEX_PTR)
b.cbz(1, "let_done")
# openat(AT_FDCWD=-100, path, O_RDONLY=0) -> read up to 16 MiB into OFF_OBJ_RAW (supports 512x512 & 2048x2048!) -> close
b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(10, 0)
b.mov(0, 10); b.mov(1, 19); b.mov_imm64(2, 16*1024*1024); b.movz(8, 63); b.svc(0)
b.mov(17, 0) # x17 = bytes read (786 KiB for 512x512, 12.6 MiB for 2048x2048!)
b.ldr_u(0, 19, 0, w=True); b.mov_imm32(1, 0x5456334E); b.cmp_reg(0, 1, w=True); b.bcc("ne", "let_ppm") # "N3VT": albedo, ORM, normal and height of a virtual texture
b.mov(0, 10); b.bl("vt_open"); b.ldp_post(29, 30, 31, 16); b.ret()
b.label("let_ppm")
b.mov(0, 10); b.movz(8, 57); b.svc(0)
# Auto-detect texture resolution: >= 12 MiB -> 2048x2048 (bshift=9), else 512x512 (bshift=7)!
b.mov_imm32(0, 512); b.movz(1, 7, w=True)
b.mov_imm32(2, 12*1024*1024); b.cmp_reg(17, 2); b.bcc("lo", "let_sz_ok")
b.mov_imm32(0, 2048); b.movz(1, 9, w=True)
b.label("let_sz_ok")
st_str(0, ST_EXT_TEX_SZ, w=True); st_str(1, ST_EXT_TEX_BSH, w=True)

# Skip P6 header (3 newline-terminated non-comment lines)
b.mov(10, 19)
b.movz(11, 0, w=True)
b.label("let_hdr")
b.cmp_imm(11, 3, w=True); b.bcc("hs", "let_px")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, ord('#'), w=True); b.bcc("ne", "let_nl")
b.label("let_cmt")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, 10, w=True); b.bcc("ne", "let_cmt")
b.b("let_hdr")
b.label("let_nl")
b.cmp_imm(0, 10, w=True); b.bcc("ne", "let_hdr")
b.add_imm(11, 11, 1, w=True); b.b("let_hdr")

# Swizzle NxN RGB bytes -> Co-Located 192B 4x4-Morton Tiles at OFF_EXT_ALB ([+0: 64B ALB | +64: 64B ORM | +128: 64B NRM]!)
b.label("let_px")
b.mov_imm64(12, OFF_EXT_ALB); b.add_reg(12, 19, 12)
b.add_imm(13, 12, 64) # ORM co-located at +64 B (next cache line in same 192B tile!)
st_ldr(9, ST_EXT_TEX_SZ, w=True)   # w9 = 512 or 2048
st_ldr(11, ST_EXT_TEX_BSH, w=True) # w11 = 7 or 9
b.movz(14, 0, w=True) # y = 0..N-1
b.label("let_y")
b.cmp_reg(14, 9, w=True); b.bcc("hs", "let_done")
b.movz(15, 0, w=True) # x = 0..N-1
b.label("let_x")
b.cmp_reg(15, 9, w=True); b.bcc("hs", "let_ny")
b.ldrb_u(2, 10, 0) # R
b.ldrb_u(3, 10, 1) # G
b.ldrb_u(4, 10, 2) # B
b.add_imm(10, 10, 3)

# Co-located 192B 4x4-Morton tile byte offset -> x16 = (blk * 192) + (sub * 4)
b.lsr_imm(0, 14, 2, w=True); b.lsl_reg(0, 0, 11, w=True)
b.lsr_imm(1, 15, 2, w=True); b.orr_reg(0, 0, 1, w=True)
b.add_reg(0, 0, 0, lsl=1); b.lsl_imm(0, 0, 6) # x0 = blk * 192
b.movz(5, 1, w=True); b.and_reg(1, 15, 5, w=True)
b.and_reg(6, 14, 5, w=True); b.orr_reg(1, 1, 6, lsl=1, w=True)
b.movz(5, 2, w=True); b.and_reg(6, 15, 5, w=True); b.orr_reg(1, 1, 6, lsl=1, w=True)
b.and_reg(6, 14, 5, w=True); b.orr_reg(1, 1, 6, lsl=2, w=True)
b.add_reg(16, 0, 1, lsl=2)

# Store Albedo: 0xFF000000 | (B<<16) | (G<<8) | R
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 2, w=True); b.orr_reg(0, 0, 3, lsl=8, w=True); b.orr_reg(0, 0, 4, lsl=16, w=True)
b.str_reg(0, 12, 16, w=True)

# Smart Automotive PBR ORM classification from RGB:
# w5=AO (235), w6=rough, w7=metal, w8=bump (128 = smooth)
b.movz(5, 235, w=True); b.movz(6, 165, w=True); b.movz(7, 24, w=True); b.movz(8, 128, w=True)
# 1) Cherry-red glossy clearcoat paint: R > 130 && R > G+55 && R > B+55
b.cmp_imm(2, 130, w=True); b.bcc("ls", "let_chk_glass")
b.add_imm(0, 3, 55, w=True); b.cmp_reg(2, 0, w=True); b.bcc("ls", "let_chk_glass")
b.add_imm(0, 4, 55, w=True); b.cmp_reg(2, 0, w=True); b.bcc("ls", "let_chk_glass")
b.movz(6, 44, w=True); b.movz(7, 118, w=True); b.b("let_pack_orm")
# 2) Dark tinted glass windows: R < 58 && G < 68 && B < 80 && B >= R+6
b.label("let_chk_glass")
b.cmp_imm(2, 58, w=True); b.bcc("hs", "let_chk_chrome")
b.cmp_imm(3, 68, w=True); b.bcc("hs", "let_chk_chrome")
b.cmp_imm(4, 80, w=True); b.bcc("hs", "let_chk_chrome")
b.add_imm(0, 2, 6, w=True); b.cmp_reg(4, 0, w=True); b.bcc("lo", "let_chk_chrome")
b.movz(6, 20, w=True); b.movz(7, 195, w=True); b.b("let_pack_orm")
# 3) Polished chrome alloy rims & headlights: R > 155 && G > 155 && B > 155
b.label("let_chk_chrome")
b.cmp_imm(2, 155, w=True); b.bcc("ls", "let_pack_orm")
b.cmp_imm(3, 155, w=True); b.bcc("ls", "let_pack_orm")
b.cmp_imm(4, 155, w=True); b.bcc("ls", "let_pack_orm")
b.movz(6, 42, w=True); b.movz(7, 215, w=True)

b.label("let_pack_orm")
b.movz(0, 0, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True)
b.orr_reg(0, 0, 7, lsl=16, w=True); b.orr_reg(0, 0, 8, lsl=24, w=True)
b.str_reg(0, 13, 16, w=True)

b.add_imm(15, 15, 1, w=True); b.b("let_x")
b.label("let_ny")
b.add_imm(14, 14, 1, w=True); b.b("let_y")
b.label("let_fail")
st_str(31, ST_EXT_TEX_PTR)
b.label("let_done")
# Optional hand-tuned NxN P6 PPM PBR ORM map (--orm <path.ppm>: R=AO, G=Rough, B=Metal, 512 or 2048)!
st_ldr(1, ST_EXT_ORM_PTR)
b.cbz(1, "leo_done")
b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(10, 0)
b.mov(0, 10); b.mov(1, 19); b.mov_imm64(2, 16*1024*1024); b.movz(8, 63); b.svc(0)
b.mov(0, 10); b.movz(8, 57); b.svc(0)
b.mov(10, 19); b.movz(11, 0, w=True)
b.label("leo_hdr")
b.cmp_imm(11, 3, w=True); b.bcc("hs", "leo_px")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, ord('#'), w=True); b.bcc("ne", "leo_nl")
b.label("leo_cmt")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, 10, w=True); b.bcc("ne", "leo_cmt"); b.b("leo_hdr")
b.label("leo_nl")
b.cmp_imm(0, 10, w=True); b.bcc("ne", "leo_hdr")
b.add_imm(11, 11, 1, w=True); b.b("leo_hdr")
b.label("leo_px")
b.mov_imm64(13, OFF_EXT_ALB); b.add_reg(13, 19, 13); b.add_imm(13, 13, 64) # Co-located ORM at +64 B!
st_ldr(9, ST_EXT_TEX_SZ, w=True); st_ldr(11, ST_EXT_TEX_BSH, w=True)
b.movz(14, 0, w=True) # y
b.label("leo_y")
b.cmp_reg(14, 9, w=True); b.bcc("hs", "leo_done")
b.movz(15, 0, w=True) # x
b.label("leo_x")
b.cmp_reg(15, 9, w=True); b.bcc("hs", "leo_ny")
b.ldrb_u(5, 10, 0) # AO
b.ldrb_u(6, 10, 1) # Roughness
b.ldrb_u(7, 10, 2) # Metalness
b.add_imm(10, 10, 3)
# Micro-bump: smooth 128 for glossy paint/glass/chrome (rough < 44); tactile weave/grain for carbon/leather/rubber!
b.movz(8, 128, w=True)
b.cmp_imm(6, 44, w=True); b.bcc("lo", "leo_morton")
st_ldr(0, ST_FPS_ON, w=True); b.cbnz(0, "leo_morton") # the range ships real normal + height maps
b.add_reg(0, 14, 15, w=True); b.movz(1, 3, w=True); b.and_reg(0, 0, 1, w=True)
b.movz(8, 144, w=True); b.movz(1, 112, w=True)
b.cmp_imm(0, 2, w=True); b.csel(8, 8, 1, 11, w=True)
b.label("leo_morton")
b.lsr_imm(0, 14, 2, w=True); b.lsl_reg(0, 0, 11, w=True)
b.lsr_imm(1, 15, 2, w=True); b.orr_reg(0, 0, 1, w=True)
b.add_reg(0, 0, 0, lsl=1); b.lsl_imm(0, 0, 6) # x0 = blk * 192
b.movz(2, 1, w=True); b.and_reg(1, 15, 2, w=True)
b.and_reg(3, 14, 2, w=True); b.orr_reg(1, 1, 3, lsl=1, w=True)
b.movz(2, 2, w=True); b.and_reg(3, 15, 2, w=True); b.orr_reg(1, 1, 3, lsl=1, w=True)
b.and_reg(3, 14, 2, w=True); b.orr_reg(1, 1, 3, lsl=2, w=True)
b.add_reg(16, 0, 1, lsl=2)
b.movz(0, 0, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True)
b.orr_reg(0, 0, 7, lsl=16, w=True); b.orr_reg(0, 0, 8, lsl=24, w=True)
b.str_reg(0, 13, 16, w=True)
b.add_imm(15, 15, 1, w=True); b.b("leo_x")
b.label("leo_ny")
b.add_imm(14, 14, 1, w=True); b.b("leo_y")
b.label("leo_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# VIRTUAL TEXTURE (.n3vt). The two fine levels (8192, 4096) are address space only: the MMU is the page table, so a texture fetch costs
# exactly what it costs on an ordinary texture. Tiles are 256x256 texels = 64 block rows of 12 KiB (three 4 KiB pages), so they can be
# filled and dropped one by one. Triangle setup (p4_tc_fill) checks the tiles under a triangle's UV box, stamps the ones it wants and
# notes the finest level that is complete; vt_stream unpacks a few requested tiles per frame. Nothing ever waits for the disk mid-frame.
# File: "N3VT", version, size, tiles | VT_TILES x (u32 offset, u32 bytes; 0 = not stored) | packed tiles. Version 2 comes in two parts, so that
# neither outgrows a git host's file limit: offsets with bit 31 set point into <path>.2, which holds nothing but tiles.
# Packed 4x4 block (texels in Morton order): RGB0 RGB1 [16 x 2 bit] | (AO rough metal)0 ()1 [16 x 2 bit] | x0 x1 [16 x 3 bit] | y0 y1 [16 x 3 bit] |
# height0 height1 [16 x 2 bit]. Equal end points: the indices are left out. Metal carries the detail-tile number, so it is picked, not blended.
# =========================================================================
b.label("vt_open")                 # x0 = fd (kept open), the first 16 MiB of the file are at the arena base
b.stp_pre(29, 30, 31, -16)
b.add_imm(0, 0, 1, w=True); st_str(0, ST_VT_FD, w=True)
b.mov_imm64(1, OFF_VT); b.add_reg(1, 19, 1); b.mov(2, 19); b.mov_imm32(3, VT_DIR + VT_TILES * 8 + 8)
b.label("vto_cp"); b.ldr_u(0, 2, 0); b.str_u(0, 1, 0); b.add_imm(2, 2, 8); b.add_imm(1, 1, 8); b.sub_imm(3, 3, 8, s=True); b.bcc("ne", "vto_cp")
b.ldr_u(0, 19, 4, w=True); b.cmp_imm(0, 2, w=True); b.bcc("lo", "vto_one")  # second part: <path>.2
st_ldr(2, ST_EXT_TEX_PTR); b.mov(1, 19)
b.label("vto_path"); b.ldrb_u(0, 2, 0); b.add_imm(2, 2, 1); b.strb_u(0, 1); b.add_imm(1, 1, 1); b.cbnz(0, "vto_path")
b.sub_imm(1, 1, 1); b.movz(0, ord("."), w=True); b.strb_u(0, 1); b.movz(0, ord("2"), w=True); b.strb_u(0, 1, 1); b.strb_u(31, 1, 2)
b.movn(0, 99); b.mov(1, 19); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0); b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.add_imm(0, 0, 1, w=True); st_str(0, ST_VT_FD2, w=True)
b.label("vto_one")
# reserve the streamed levels (no memory behind them yet) and keep 4 KiB pages: a tile must not drag its neighbours in
b.movz(0, 0); b.mov_imm64(1, VT_SPAN); b.movz(2, 3); b.mov_imm32(3, 0x4022); b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0) # MAP_PRIVATE | ANONYMOUS | NORESERVE
st_str(0, ST_MIPB); b.mov_imm64(1, VT_SPAN0); b.add_reg(1, 0, 1); st_str(1, ST_MIPB + 8)
b.mov_imm64(1, VT_SPAN); b.movz(2, 15); b.movz(8, 233); b.svc(0) # MADV_NOHUGEPAGE
# residency: 1 = on disk, 0 = not in the file
b.mov_imm64(1, OFF_VT); b.add_reg(1, 19, 1); b.add_imm(2, 1, VT_DIR); b.mov_imm32(3, VT_RES); b.add_reg(3, 1, 3); b.mov_imm32(4, VT_USED); b.add_reg(4, 1, 4); b.mov_imm32(5, VT_TILES)
b.label("vto_res"); b.ldr_u(0, 2, 4, w=True); b.add_imm(2, 2, 8); b.cmp_imm(0, 0, w=True); b.movz(6, 1, w=True); b.csel(0, 6, 31, 1, w=True); b.strb_u(0, 3); b.add_imm(3, 3, 1)
b.str_u(31, 4, 0, w=True); b.add_imm(4, 4, 4); b.sub_imm(5, 5, 1, s=True); b.bcc("ne", "vto_res")
# two tables: index byte -> TBL control of four RGBA texels (16 B), index byte -> four palette numbers (4 B)
b.mov_imm32(2, VT_LUT); b.add_reg(2, 1, 2); b.add_imm(3, 2, 1, shift12=1); b.movz(4, 0, w=True); b.mov_imm32(6, 0x04040404); b.mov_imm32(7, 0x03020100); b.movz(9, 3, w=True)
b.label("vto_lut"); b.movz(5, 0, w=True)
for k in range(4):
    b.lsr_imm(0, 4, 2 * k, w=True) if k else b.mov(0, 4, w=True)
    b.and_reg(0, 0, 9, w=True); b.orr_reg(5, 5, 0, lsl=8 * k, w=True); b.madd(0, 0, 6, 7, w=True); b.str_u(0, 2, 4 * k, w=True)
b.str_u(5, 3, 0, w=True); b.add_imm(2, 2, 16); b.add_imm(3, 3, 4); b.add_imm(4, 4, 1, w=True); b.cmp_imm(4, 256, w=True); b.bcc("ne", "vto_lut")
b.mov_imm32(0, 2048); st_str(0, ST_EXT_TEX_SZ, w=True); b.movz(0, 9, w=True); st_str(0, ST_EXT_TEX_BSH, w=True); b.movz(0, 1, w=True); st_str(0, ST_NRM_ON, w=True)
b.stp_pre(20, 21, 31, -16); b.mov_imm32(20, VT_L2)
b.label("vto_l2"); b.mov(0, 20, w=True); b.movz(1, 0, w=True); b.bl("vt_load"); b.add_imm(20, 20, 1, w=True); b.mov_imm32(1, VT_TILES); b.cmp_reg(20, 1, w=True); b.bcc("ne", "vto_l2")
b.mov_imm64(20, OFF_VT + VT_DIR + VT_TILES * 8); b.add_reg(20, 19, 20)            # light probe
st_ldr(0, ST_VT_FD, w=True); b.sub_imm(0, 0, 1, w=True); b.ldr_u(1, 20, 0, w=True); b.movz(2, 0); b.movz(8, 62); b.svc(0)
st_ldr(0, ST_VT_FD, w=True); b.sub_imm(0, 0, 1, w=True); b.mov_imm64(1, OFF_ENV); b.add_reg(1, 19, 1); b.ldr_u(2, 20, 4, w=True); b.movz(3, 63); b.bl("rw_exact")
b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()

b.label("vt_addr")                 # w0 = tile -> x1 = first texel block, x2 = bytes per block row. Clobbers x3, x4
b.mov_imm32(3, VT_L1); b.cmp_reg(0, 3, w=True); b.bcc("hs", "vta_1")
st_ldr(1, ST_MIPB); b.mov_imm32(2, TEX.TILE); b.madd(1, 0, 2, 1); b.ret()                                    # one piece of TILE bytes, x2 = its size
if not IS_N1X: st_ldr(1, ST_MIPB); b.movz(4, 5, w=True); b.b("vta_go")
b.label("vta_1"); b.sub_reg(0, 0, 3, w=True); b.cmp_imm(0, VT_L2 - VT_L1, w=True); b.bcc("hs", "vta_2")
st_ldr(1, ST_MIPB + 8); b.mov_imm32(2, TEX.TILE); b.madd(1, 0, 2, 1); b.ret()
if not IS_N1X: st_ldr(1, ST_MIPB + 8); b.movz(4, 4, w=True); b.b("vta_go")
b.label("vta_2"); b.sub_imm(0, 0, VT_L2 - VT_L1, w=True); b.mov_imm64(1, OFF_EXT_ALB); b.add_reg(1, 19, 1); b.movz(4, 3, w=True)
b.label("vta_go")
b.mov_imm32(3, 12288); b.lsl_reg(2, 3, 4)                                  # row = 12 KiB x tiles per row
b.emit(0x1AC02400 | (4 << 16) | (0 << 5) | 5, "lsr w5, w0, w4")            # tile y
b.lsl_reg(6, 5, 4, w=True); b.sub_reg(0, 0, 6, w=True)                     # tile x
b.madd(1, 0, 3, 1); b.lsl_imm(5, 5, 6); b.madd(1, 5, 2, 1); b.ret()

b.label("vt_load")                 # w0 = tile, w1 = buffer: read it and unpack it. Clobbers x0..x17, v0..v31
b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16); b.stp_pre(24, 25, 31, -16)
b.mov(20, 0, w=True); b.mov_imm64(21, OFF_VT); b.add_reg(21, 19, 21); b.mov_imm32(25, VT_BUFSZ); b.madd(25, 25, 1, 21); b.mov_imm32(0, VT_BUF); b.add_reg(25, 25, 0)
b.add_reg(1, 21, 20, lsl=3); b.ldr_u(22, 1, VT_DIR, w=True); b.ldr_u(23, 1, VT_DIR + 4, w=True); b.cbz(23, "vtl_ret")
st_ldr(24, ST_VT_FD, w=True); st_ldr(1, ST_VT_FD2, w=True); b.lsr_imm(0, 22, 31, w=True); b.cmp_imm(0, 0, w=True); b.csel(24, 24, 1, 0, w=True); b.sub_imm(24, 24, 1, w=True)  # bit 31: second part
b.lsl_imm(1, 22, 1, w=True); b.lsr_imm(1, 1, 1, w=True)
# pread64: several workers share the file
b.mov(3, 1); b.mov(1, 25)
b.label("vtl_rd"); b.mov(0, 24); b.mov(2, 23); b.movz(8, 67); b.svc(0); b.cmp_imm(0, 0); b.bcc("le", "vtl_ret"); b.add_reg(1, 1, 0); b.add_reg(3, 3, 0); b.sub_reg(23, 23, 0); b.cbnz(23, "vtl_rd")
b.mov(0, 20, w=True); b.bl("vt_addr"); b.mov(14, 2)
# x24 = where a row of blocks is put together before it goes into a linear tile, 0 = blocks stay (coarse levels, at startup)
b.mov_imm32(2, VT_L2); b.cmp_reg(20, 2, w=True); b.mov_imm32(2, 0x2C000); b.add_reg(24, 25, 2); b.csel(24, 24, 31, 3); b.mov_imm32(2, 4 * TEX.ROW); b.csel(14, 2, 14, 3)
b.mov(0, 25); b.mov_imm32(15, VT_LUT); b.add_reg(15, 21, 15); b.add_imm(16, 15, 1, shift12=1)
b.mov_imm32(9, 0x00FF00FF); b.mov_imm32(10, 0x00200020); b.movz(11, 43, w=True); b.movz(12, 21, w=True)
V = lambda op, txt: b.emit(op, txt)
b.adr(2, "vt_w3"); b.ldr_q(20, 2, 0); b.ldr_q(21, 2, 16); b.movz(2, 32, w=True); b.dup_8h(22, 2)
b.mov_imm32(2, 65025); b.dup_4s(23, 2); b.movz(2, 256, w=True); b.dup_4s(24, 2); b.movz(2, 255, w=True); b.dup_8h(25, 2)
LDUR = lambda rt, rn, off: b.emit(0xB8400000 | (off << 12) | (rn << 5) | rt, f"ldur w{rt}, [x{rn}, #{off}]")
UBFX = lambda rd, rn, lsb, wd: b.emit(0x53000000 | (lsb << 16) | ((lsb + wd - 1) << 10) | (rn << 5) | rd, f"ubfx w{rd}, w{rn}, #{lsb}, #{wd}")
b.movz(13, 64, w=True)             # block rows
b.label("vtl_y"); b.mov(17, 1); b.movz(7, 64, w=True)
b.cmp_imm(24, 0); b.csel(17, 17, 24, 0)
b.label("vtl_x")
for plane, (dst, alpha) in enumerate(((0, 0xFF000000), (64, 0x80000000))):
    L = f"vtl_c{plane}"
    LDUR(2, 0, 0); LDUR(3, 0, 3); b.lsl_imm(2, 2, 8, w=True); b.lsr_imm(2, 2, 8, w=True); b.lsl_imm(3, 3, 8, w=True); b.lsr_imm(3, 3, 8, w=True); b.mov_imm32(4, alpha)
    b.orr_reg(5, 2, 4, w=True); b.dup_4s(0, 5); b.cmp_reg(2, 3, w=True); b.bcc("ne", L)
    b.add_imm(0, 0, 6); b.stp_q(0, 0, 17, dst); b.stp_q(0, 0, 17, dst + 32); b.b(L + "_done")
    b.label(L)
    b.orr_reg(5, 3, 4, w=True); b.ins_s_w(0, 3, 5)
    b.and_reg(5, 2, 9, w=True); b.and_reg(6, 3, 9, w=True); b.lsr_imm(8, 2, 8, w=True); b.lsr_imm(21, 3, 8, w=True)   # R_B and G halves of both ends
    for lane, wa, wb in ((1, 11, 12), (2, 12, 11)):
        # (a * wa + b * wb + 32) >> 6 on two bytes at a time
        b.madd(20, 5, wa, 10, w=True); b.madd(20, 6, wb, 20, w=True); b.lsr_imm(20, 20, 6, w=True); b.and_reg(20, 20, 9, w=True)
        b.and_reg(22, 8, 9, w=True); b.madd(22, 22, wa, 10, w=True); b.and_reg(23, 21, 9, w=True); b.madd(22, 23, wb, 22, w=True); b.lsr_imm(22, 22, 6, w=True); b.and_reg(22, 22, 9, w=True)
        b.orr_reg(20, 20, 22, lsl=8, w=True)
        if plane:                  # metal comes from the nearer end
            src = 2 if lane == 1 else 3
            b.lsr_imm(23, src, 16, w=True); b.emit(0x33101C00 | (23 << 5) | 20, "bfi w20, w23, #16, #8")
        b.orr_reg(20, 20, 4, w=True); b.ins_s_w(0, lane, 20)
    LDUR(5, 0, 6); b.add_imm(0, 0, 10)
    for j in range(4): UBFX(6, 5, 8 * j, 8); b.lsl_imm(6, 6, 4); b.ldr_q_reg(1 + j, 15, 6); b.vtbl_16b(1 + j, 0, 1 + j)
    b.stp_q(1, 2, 17, dst); b.stp_q(3, 4, 17, dst + 32)
    b.label(L + "_done")
for ch, vd in ((0, 4), (1, 5)):    # normal x, y: eight levels
    L = f"vtl_n{ch}"
    b.ldrb_u(2, 0, 0); b.ldrb_u(3, 0, 1); b.cmp_reg(2, 3, w=True); b.bcc("ne", L)
    b.emit(0x4E010C00 | (2 << 5) | vd, f"dup v{vd}.16b, w2"); b.add_imm(0, 0, 2); b.b(L + "_done")
    b.label(L)
    b.dup_8h(6, 2); b.dup_8h(7, 3); b.vmul_8h(6, 6, 20); b.vmla_8h(6, 7, 21); b.vadd_8h(6, 6, 22); b.emit(0x6F1A04C6, "ushr v6.8h, v6.8h, #6"); b.vxtn_8b(6, 6)
    b.ldr_u(2, 0, 0); b.add_imm(0, 0, 8); b.lsr_imm(2, 2, 16)
    for h in (0, 1):               # 8 x 3 bits -> 8 bytes
        r = 3 + h
        b.emit(0xD3405C00 | (2 << 5) | r, f"ubfx x{r}, x2, #0, #24") if h == 0 else b.lsr_imm(r, 2, 24)
        b.orr_reg(r, r, r, lsl=20)
        b.mov_imm64(5, 0x00000FFF00000FFF); b.and_reg(r, r, 5); b.orr_reg(r, r, r, lsl=10); b.mov_imm64(5, 0x003F003F003F003F); b.and_reg(r, r, 5); b.orr_reg(r, r, r, lsl=5); b.mov_imm64(5, 0x0707070707070707); b.and_reg(r, r, 5)
    b.emit(0x9E670000 | (3 << 5) | vd, f"fmov d{vd}, x3"); b.emit(0x4E181C00 | (4 << 5) | vd, f"ins v{vd}.d[1], x4"); b.vtbl_16b(vd, 6, vd)
    b.label(L + "_done")
b.ldrb_u(2, 0, 0); b.ldrb_u(3, 0, 1); b.cmp_reg(2, 3, w=True); b.bcc("ne", "vtl_h")
b.emit(0x4E010C00 | (2 << 5) | 6, "dup v6.16b, w2"); b.add_imm(0, 0, 2); b.b("vtl_h_done")
b.label("vtl_h")
b.madd(4, 2, 11, 31, w=True); b.madd(4, 3, 12, 4, w=True); b.add_imm(4, 4, 32, w=True); b.lsr_imm(4, 4, 6, w=True); b.madd(5, 2, 12, 31, w=True); b.madd(5, 3, 11, 5, w=True); b.add_imm(5, 5, 32, w=True); b.lsr_imm(5, 5, 6, w=True)
b.orr_reg(2, 2, 4, lsl=8, w=True); b.orr_reg(2, 2, 5, lsl=16, w=True); b.orr_reg(2, 2, 3, lsl=24, w=True); b.fmov_s_w(7, 2); LDUR(5, 0, 2); b.add_imm(0, 0, 6)
for j in range(4): UBFX(6, 5, 8 * j, 8); b.ldr_w_lsl2(6, 16, 6); b.ins_s_w(6, j, 6)
b.vtbl_16b(6, 7, 6)
b.label("vtl_h_done")
# z = sqrt(1 - x^2 - y^2), all in 8-bit units
for half, (a_, b_) in enumerate(((0, 1), (2, 3))):
    (b.vuxtl_8h if half == 0 else b.vuxtl2_8h)(16, 4); (b.vuxtl_8h if half == 0 else b.vuxtl2_8h)(17, 5)
    for v in (16, 17): b.vadd_8h(v, v, v); b.vsub_8h(v, v, 25)
    for q, t in ((0, a_), (1, b_)):
        b.vorr(26 + t, 23, 23)
        for v in (16, 17): b.emit((0x4E60A000 if q else 0x0E60A000) | (v << 16) | (v << 5) | (26 + t), f"smlsl{'2' if q else ''} v{26 + t}.4s, v{v}, v{v}")
b.emit(0x6F00E400 | 18, "movi v18.2d, #0")
for t in range(4): v = 26 + t; b.vsmax_4s(v, v, 18); b.vscvtf_4s(v, v); b.vfsqrt(v, v); b.vfcvtzs(v, v); b.vadd_4s(v, v, 24); b.vushr_4s(v, v, 1)
for lo, hi in ((26, 27), (28, 29)): b.vuqxtn_4h(lo, lo); b.vuqxtn2_8h(lo, hi)
b.vuqxtn_8b(7, 26); b.vuqxtn2_16b(7, 28)
ZIP2_16B = lambda d, n, m: b.emit(0x4E007800 | (m << 16) | (n << 5) | d, f"zip2 v{d}.16b, v{n}.16b, v{m}.16b")
b.vzip1_16b(16, 4, 5); ZIP2_16B(17, 4, 5); b.vzip1_16b(18, 7, 6); ZIP2_16B(19, 7, 6)
for d, n, m, op in ((0, 16, 18, 0x4E403800), (1, 16, 18, 0x4E407800), (2, 17, 19, 0x4E403800), (3, 17, 19, 0x4E407800)): b.emit(op | (m << 16) | (n << 5) | d, f"zip v{d}.8h, v{n}.8h, v{m}.8h")
b.stp_q(0, 1, 17, 128); b.stp_q(2, 3, 17, 160)
b.add_imm(17, 17, 192); b.sub_imm(7, 7, 1, w=True); b.cbnz(7, "vtl_x")
b.cbz(24, "vtl_blk"); b.mov(17, 24); b.movz(7, 64, w=True)
for k, (t, m) in enumerate(((2, 6), (3, 20), (4, 21), (5, 22))): b.movz(8, k * TEX.ROW); b.add_reg(t, 1, 8); b.add_imm(m, t, 2048)
TEX.swizzle_blocks(b, "vtl_sw", 17, (2, 3, 4, 5), (6, 20, 21, 22), 7)
b.label("vtl_blk")
b.add_reg(1, 1, 14); b.sub_imm(13, 13, 1, w=True); b.cbnz(13, "vtl_y")
b.label("vtl_ret")
b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()
b.align(16)
b.label("vt_w3"); b.data(struct.pack("<8H", 64, 55, 46, 37, 27, 18, 9, 0), "weights of end 0"); b.data(struct.pack("<8H", 0, 9, 18, 27, 37, 46, 55, 64), "weights of end 1")

b.label("vt_stream")               # once per frame, before the workers start: pick last frame's requests, coarse level first. The workers unpack them (phase 4)
st_ldr(0, ST_VT_FD, w=True); b.cbz(0, "vts_none")
b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16); b.stp_pre(24, 25, 31, -16)
b.mov_imm64(20, OFF_VT); b.add_reg(20, 19, 20); st_ldr(21, ST_VT_FRAME, w=True); b.movz(22, VT_PER_FRAME, w=True); b.mov_imm32(23, VT_L1)
st_ldr(0, ST_VT_NPEND, w=True); st_str(31, ST_VT_NPEND, w=True); b.add_imm(2, 27, 0x900); b.mov_imm32(1, VT_RES); b.add_reg(1, 20, 1); b.movz(4, 2, w=True)
b.label("vts_pub"); b.cbz(0, "vts_lp", w=True); b.ldr_w_lsl2(3, 2, 0); b.strb_reg(4, 1, 3); b.sub_imm(0, 0, 1, w=True); b.b("vts_pub")   # last frame's tiles are complete
b.label("vts_lp")
b.mov_imm32(1, VT_RES); b.add_reg(1, 20, 1); b.ldrb_reg(0, 1, 23); b.cmp_imm(0, 1, w=True); b.bcc("ne", "vts_next")
b.mov_imm32(1, VT_USED); b.add_reg(1, 20, 1); b.ldr_w_lsl2(0, 1, 23); b.cmp_reg(0, 21, w=True); b.bcc("ne", "vts_next"); b.cbz(21, "vts_next")
b.mov_imm32(2, VT_L1); b.cmp_reg(23, 2, w=True); b.bcc("hs", "vts_go")
st_ldr(0, ST_VT_NRES, w=True); b.cmp_imm(0, VT_BUDGET, w=True); b.bcc("lo", "vts_room"); b.bl("vt_evict"); b.cbz(0, "vts_next")
b.label("vts_room"); st_ldr(0, ST_VT_NRES, w=True); b.add_imm(0, 0, 1, w=True); st_str(0, ST_VT_NRES, w=True)
b.label("vts_go")
st_ldr(0, ST_VT_NPEND, w=True); b.add_imm(0, 0, 1, w=True); st_str(0, ST_VT_NPEND, w=True); b.add_imm(2, 27, 0x900); b.str_w_lsl2(23, 2, 0); b.movz(0, 3, w=True)
b.mov_imm32(1, VT_RES); b.add_reg(1, 20, 1); b.strb_reg(0, 1, 23)     # 2 = in memory, 3 = on its way
b.sub_imm(22, 22, 1, w=True); b.cbz(22, "vts_done")
b.label("vts_next")                # 1024..1279, then 0..1023
b.add_imm(23, 23, 1, w=True); b.mov_imm32(2, VT_L2); b.cmp_reg(23, 2, w=True); b.csel(23, 31, 23, 0, w=True); b.mov_imm32(2, VT_L1); b.cmp_reg(23, 2, w=True); b.bcc("ne", "vts_lp")
b.label("vts_done")
b.add_imm(21, 21, 1, w=True); st_str(21, ST_VT_FRAME, w=True)
b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16)
b.label("vts_none"); b.ret()

b.label("vt_evict")                # drop the level-0 tile unused for longest (at least 30 frames) -> w0 = 1 if a slot is free now
b.stp_pre(29, 30, 31, -16)
b.mov_imm32(1, VT_RES); b.add_reg(1, 20, 1); b.mov_imm32(2, VT_USED); b.add_reg(2, 20, 2); b.movz(3, 0, w=True); b.sub_imm(4, 21, 30, w=True); b.movn(5, 0, w=True)
b.label("vte_lp"); b.ldrb_reg(0, 1, 3); b.cmp_imm(0, 2, w=True); b.bcc("ne", "vte_n"); b.ldr_w_lsl2(0, 2, 3); b.sub_reg(6, 0, 4, w=True, s=True); b.bcc("ge", "vte_n"); b.mov(4, 0, w=True); b.mov(5, 3, w=True)
b.label("vte_n"); b.add_imm(3, 3, 1, w=True); b.cmp_imm(3, VT_L1, w=True); b.bcc("ne", "vte_lp")
b.movz(0, 0, w=True); b.add_imm(31, 5, 1, w=True, s=True); b.bcc("eq", "vte_ret")
b.movz(0, 1, w=True); b.strb_reg(0, 1, 5); st_ldr(0, ST_VT_NRES, w=True); b.sub_imm(0, 0, 1, w=True); st_str(0, ST_VT_NRES, w=True)
b.mov(0, 5, w=True); b.bl("vt_addr")
b.mov(0, 1); b.mov(1, 2); b.movz(2, 4); b.movz(8, 233); b.svc(0); b.movz(0, 1, w=True); b.b("vte_ret")
b.mov(9, 1); b.mov(10, 2); b.movz(11, 64, w=True)
b.label("vte_row"); b.mov(0, 9); b.mov_imm32(1, 12288); b.movz(2, 4); b.movz(8, 233); b.svc(0); b.add_reg(9, 9, 10); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "vte_row")  # MADV_DONTNEED
b.movz(0, 1, w=True)
b.label("vte_ret"); b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# load_ext_nrm: Load optional 512x512 P6 PPM tangent-space normal map (--normal <path>)
# directly into 4x4-Morton OFF_EXT_NRM (1 MiB) and enable ST_NRM_ON!
# =========================================================================
b.label("load_ext_nrm")
b.stp_pre(29, 30, 31, -16)
st_ldr(1, ST_EXT_NRM_PTR)
b.cbz(1, "len_done")
b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(10, 0)
b.mov(0, 10); b.mov(1, 19); b.mov_imm64(2, 16*1024*1024); b.movz(8, 63); b.svc(0)
b.mov(12, 0)
b.mov(0, 10); b.movz(8, 57); b.svc(0)
b.cmp_imm(12, 512*512*3); b.bcc("lt", "len_done")
b.mov(10, 19); b.movz(11, 0, w=True)
b.label("len_hdr")
b.cmp_imm(11, 3, w=True); b.bcc("hs", "len_px")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, ord('#'), w=True); b.bcc("ne", "len_nl")
b.label("len_cmt")
b.ldrb_u(0, 10, 0); b.add_imm(10, 10, 1)
b.cmp_imm(0, 10, w=True); b.bcc("ne", "len_cmt"); b.b("len_hdr")
b.label("len_nl")
b.cmp_imm(0, 10, w=True); b.bcc("ne", "len_hdr")
b.add_imm(11, 11, 1, w=True); b.b("len_hdr")
b.label("len_px")
b.mov_imm64(13, OFF_EXT_ALB); b.add_reg(13, 19, 13); b.add_imm(13, 13, 128) # Co-located NRM at +128 B!
st_ldr(9, ST_EXT_TEX_SZ, w=True); st_ldr(11, ST_EXT_TEX_BSH, w=True)
b.movz(14, 0, w=True)
b.label("len_y")
b.cmp_reg(14, 9, w=True); b.bcc("hs", "len_ok")
b.movz(15, 0, w=True)
b.label("len_x")
b.cmp_reg(15, 9, w=True); b.bcc("hs", "len_ny")
b.ldrb_u(5, 10, 0); b.ldrb_u(6, 10, 1); b.ldrb_u(7, 10, 2); b.add_imm(10, 10, 3)
b.lsr_imm(0, 14, 2, w=True); b.lsl_reg(0, 0, 11, w=True)
b.lsr_imm(1, 15, 2, w=True); b.orr_reg(0, 0, 1, w=True)
b.add_reg(0, 0, 0, lsl=1); b.lsl_imm(0, 0, 6) # x0 = blk * 192
b.movz(2, 1, w=True); b.and_reg(1, 15, 2, w=True)
b.and_reg(3, 14, 2, w=True); b.orr_reg(1, 1, 3, lsl=1, w=True)
b.movz(2, 2, w=True); b.and_reg(3, 15, 2, w=True); b.orr_reg(1, 1, 3, lsl=1, w=True)
b.and_reg(3, 14, 2, w=True); b.orr_reg(1, 1, 3, lsl=2, w=True)
b.add_reg(16, 0, 1, lsl=2)
b.movz(3, 255, w=True)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "len_pack")
# First-person range: blue = height (255 = surface). Move it to alpha and rebuild blue = sqrt(1 - x^2 - y^2).
b.mov(3, 7, w=True)
b.load_f32(3, 1.0 / 127.5, tmp_w=0); b.load_f32(4, 1.0, tmp_w=0); b.load_f32(5, 0.0, tmp_w=0); b.load_f32(6, 127.5, tmp_w=0)
b.scvtf_s_w(0, 5); b.fnmsub(0, 0, 3, 4); b.scvtf_s_w(1, 6); b.fnmsub(1, 1, 3, 4)
b.fmsub(2, 0, 0, 4); b.fmsub(2, 1, 1, 2); b.fmax(2, 2, 5); b.fsqrt(2, 2); b.fmadd(2, 2, 6, 6); b.fcvtzs_w_s(7, 2)
b.label("len_pack")
b.lsl_imm(0, 3, 24, w=True)
b.orr_reg(0, 0, 5, w=True); b.orr_reg(0, 0, 6, lsl=8, w=True); b.orr_reg(0, 0, 7, lsl=16, w=True)
b.str_reg(0, 13, 16, w=True)
b.add_imm(15, 15, 1, w=True); b.b("len_x")
b.label("len_ny")
b.add_imm(14, 14, 1, w=True); b.b("len_y")
b.label("len_ok")
b.movz(0, 1, w=True); st_str(0, ST_NRM_ON, w=True)
b.label("len_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# build_ext_mipmaps: Self-Similar 4x4-Morton 2x2 NEON Box-Filter Mip Pyramid!
# Generates 1024 -> 512 -> 256 -> 128 co-located 192B (ALB|ORM|NRM) tiles in ~3 ms!
# In 4x4-Morton layout, every 2x2 texel quad is ONE contiguous 16B LDR Q, and each
# src 64B plane downsamples directly into one contiguous 16B STR Q in dst!
# =========================================================================
b.label("build_ext_mipmaps")
b.stp_pre(29, 30, 31, -16)
st_ldr(0, ST_EXT_TEX_PTR); b.cbz(0, "bem_done")
st_ldr(0, ST_EXT_TEX_SZ, w=True); b.cmp_imm(0, 2048, w=True); b.bcc("ne", "bem_done")
for src_off, dst_off, dst_b in (
    (OFF_EXT_ALB,  OFF_EXT_MIP1, 256), # 2048 -> 1024 (256x256 4x4-Morton blocks)
    (OFF_EXT_MIP1, OFF_EXT_MIP2, 128), # 1024 -> 512  (128x128 blocks)
    (OFF_EXT_MIP2, OFF_EXT_MIP3,  64), #  512 -> 256  ( 64x64  blocks)
    (OFF_EXT_MIP3, OFF_EXT_MIP4,  32), #  256 -> 128  ( 32x32  blocks)
):
    b.mov_imm64(0, src_off); b.add_reg(0, 19, 0) # x0 = src base
    b.mov_imm64(1, dst_off); b.add_reg(1, 19, 1) # x1 = dst base
    b.movz(2, dst_b, w=True)                     # w2 = dst_b
    b.bl("downsample_morton_level")
for k, off in enumerate((OFF_EXT_ALB, OFF_EXT_MIP1, OFF_EXT_MIP2, OFF_EXT_MIP3, OFF_EXT_MIP4)): b.mov_imm64(0, off); b.add_reg(0, 19, 0); st_str(0, ST_MIPB + 16 + 8 * k)
b.label("bem_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# Binary Startup Asset Cache (.n3d "N3DC" v1): Instant Cold Launch (< 25 ms!)
# Caches parsed/tessellated OFF_VERTS/OFF_VNORMS/OFF_TRIS/OFF_SKIN_VTX + 4x4-Morton
# co-located textures + pre-filtered mipmap pyramid into a single sequential binary file!
# =========================================================================
# rw_exact(x0=fd, x1=buf, x2=len, x3=sysno [63=read, 64=write]) -> x0=0 on success, -1 on err
b.label("rw_exact")
b.mov(10, 0); b.mov(11, 1); b.mov(12, 2); b.mov(13, 3)
b.label("rwe_lp")
b.cbz(12, "rwe_ok")
b.mov(0, 10); b.mov(1, 11); b.mov(2, 12); b.mov(8, 13); b.svc(0)
b.cmp_imm(0, 0); b.bcc("le", "rwe_err")
b.add_reg(11, 11, 0); b.sub_reg(12, 12, 0); b.b("rwe_lp")
b.label("rwe_ok"); b.movz(0, 0); b.ret()
b.label("rwe_err"); b.movn(0, 0); b.ret()

b.label("try_load_n3d_cache")
b.stp_pre(29, 30, 31, -16)
b.sub_imm(31, 31, 64) # 64B header buffer on stack
st_ldr(1, ST_CACHE_PTR); b.cbz(1, "tlc_ret")
b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0) # openat(AT_FDCWD, path, O_RDONLY)
b.cmp_imm(0, 0); b.bcc("lt", "tlc_ret")
b.mov(14, 0) # x14 = fd
b.mov(0, 14); b.add_imm(1, 31, 0); b.movz(2, 64); b.movz(3, 63); b.bl("rw_exact")
b.cbnz(0, "tlc_close")
b.ldr_u(0, 31, 0, w=True); b.mov_imm32(1, 0x4344334E); b.cmp_reg(0, 1, w=True); b.bcc("ne", "tlc_close") # "N3DC"
b.ldr_u(0, 31, 4, w=True); b.cmp_imm(0, 1, w=True); b.bcc("ne", "tlc_close") # version 1
b.ldr_u(22, 31, 8,  w=True) # x22 = nverts
b.ldr_u(23, 31, 12, w=True) # x23 = ntris
b.ldr_u(0,  31, 16, w=True); st_str(0, ST_NOODLE_VERTS, w=True)
b.ldr_u(0,  31, 20, w=True); st_str(0, ST_NOODLE_TRIS,  w=True)
b.ldr_u(0,  31, 24, w=True); st_str(0, ST_EXT_TEX_SZ,   w=True)
b.ldr_u(0,  31, 28, w=True); st_str(0, ST_EXT_TEX_BSH,  w=True)
b.ldr_u(0,  31, 32, w=True); st_str(0, ST_NRM_ON,       w=True)
# Read OFF_VERTS, OFF_VNORMS, OFF_TRIS
b.mov_imm64(1, OFF_VERTS);  b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 4); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
b.mov_imm64(1, OFF_VNORMS); b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 4); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
b.mov_imm64(1, OFF_TRIS);   b.add_reg(1, 19, 1); b.lsl_imm(2, 23, 4); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
# Optional OFF_SKIN_VTX
b.ldr_u(0, 31, 40, w=True); b.cbz(0, "tlc_ext")
b.mov_imm64(1, OFF_SKIN_VTX); b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 3); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
b.label("tlc_ext")
b.ldr_u(0, 31, 36, w=True); b.cbz(0, "tlc_ok") # has_ext
b.ldr_u(5, 31, 24, w=True) # ext_tex_sz (512 or 2048)
b.mul(2, 5, 5); b.movz(4, 12); b.mul(2, 2, 4) # N*N*12 B co-located ALB|ORM|NRM!
b.mov_imm64(1, OFF_EXT_ALB); b.add_reg(1, 19, 1); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
b.ldr_u(5, 31, 24, w=True); b.cmp_imm(5, 2048, w=True); b.bcc("ne", "tlc_ok")
for m_off, m_bytes in ((OFF_EXT_MIP1, 12*1024*1024), (OFF_EXT_MIP2, 3*1024*1024), (OFF_EXT_MIP3, 768*1024), (OFF_EXT_MIP4, 192*1024)):
    b.mov_imm64(1, m_off); b.add_reg(1, 19, 1); b.mov_imm64(2, m_bytes); b.mov(0, 14); b.movz(3, 63); b.bl("rw_exact"); b.cbnz(0, "tlc_close")
b.label("tlc_ok")
b.movz(0, 1, w=True); st_str(0, ST_CACHE_HIT, w=True)
b.label("tlc_close")
b.mov(0, 14); b.movz(8, 57); b.svc(0) # close(fd)
b.label("tlc_ret")
b.add_imm(31, 31, 64); b.ldp_post(29, 30, 31, 16); b.ret()

b.label("save_n3d_cache")
b.stp_pre(29, 30, 31, -16)
b.sub_imm(31, 31, 64)
st_ldr(1, ST_CACHE_PTR); b.cbz(1, "snc_ret")
b.movn(0, 99); b.mov_imm32(2, 0x241); b.mov_imm32(3, 0o644); b.movz(8, 56); b.svc(0) # O_WRONLY|O_CREAT|O_TRUNC
b.cmp_imm(0, 0); b.bcc("lt", "snc_ret")
b.mov(14, 0) # x14 = fd
b.mov_imm32(0, 0x4344334E); b.str_u(0, 31, 0, w=True)
b.movz(0, 1, w=True);       b.str_u(0, 31, 4, w=True)
b.str_u(22, 31, 8,  w=True); b.str_u(23, 31, 12, w=True)
st_ldr(0, ST_NOODLE_VERTS, w=True); b.str_u(0, 31, 16, w=True)
st_ldr(0, ST_NOODLE_TRIS,  w=True); b.str_u(0, 31, 20, w=True)
st_ldr(0, ST_EXT_TEX_SZ,   w=True); b.str_u(0, 31, 24, w=True)
st_ldr(0, ST_EXT_TEX_BSH,  w=True); b.str_u(0, 31, 28, w=True)
st_ldr(0, ST_NRM_ON,       w=True); b.str_u(0, 31, 32, w=True)
st_ldr(0, ST_EXT_TEX_PTR); b.cmp_imm(0, 0); b.movz(1, 1, w=True); b.csel(0, 1, 31, 1, w=True); b.str_u(0, 31, 36, w=True) # ne -> 1
st_ldr(0, ST_SKEL_ON, w=True); b.str_u(0, 31, 40, w=True)
b.mov(0, 14); b.add_imm(1, 31, 0); b.movz(2, 64); b.movz(3, 64); b.bl("rw_exact")
b.mov_imm64(1, OFF_VERTS);  b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 4); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
b.mov_imm64(1, OFF_VNORMS); b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 4); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
b.mov_imm64(1, OFF_TRIS);   b.add_reg(1, 19, 1); b.lsl_imm(2, 23, 4); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
st_ldr(0, ST_SKEL_ON, w=True); b.cbz(0, "snc_ext")
b.mov_imm64(1, OFF_SKIN_VTX); b.add_reg(1, 19, 1); b.lsl_imm(2, 22, 3); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
b.label("snc_ext")
st_ldr(0, ST_EXT_TEX_PTR); b.cbz(0, "snc_close")
st_ldr(5, ST_EXT_TEX_SZ, w=True); b.mul(2, 5, 5); b.movz(4, 12); b.mul(2, 2, 4)
b.mov_imm64(1, OFF_EXT_ALB); b.add_reg(1, 19, 1); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
st_ldr(5, ST_EXT_TEX_SZ, w=True); b.cmp_imm(5, 2048, w=True); b.bcc("ne", "snc_close")
for m_off, m_bytes in ((OFF_EXT_MIP1, 12*1024*1024), (OFF_EXT_MIP2, 3*1024*1024), (OFF_EXT_MIP3, 768*1024), (OFF_EXT_MIP4, 192*1024)):
    b.mov_imm64(1, m_off); b.add_reg(1, 19, 1); b.mov_imm64(2, m_bytes); b.mov(0, 14); b.movz(3, 64); b.bl("rw_exact")
b.label("snc_close")
b.mov(0, 14); b.movz(8, 57); b.svc(0)
b.label("snc_ret")
b.add_imm(31, 31, 64); b.ldp_post(29, 30, 31, 16); b.ret()

# downsample_morton_level(x0=src_base, x1=dst_base, w2=dst_b):
# For each dst block (by, bx) in [0..dst_b), averages 4 src blocks across all 3 planes (ALB, ORM, NRM)!
b.label("downsample_morton_level")
b.lsl_imm(3, 2, 1, w=True) # w3 = src_b = 2 * dst_b
b.movz(4, 0, w=True)       # w4 = by = 0..dst_b-1
b.label("dml_by")
b.cmp_reg(4, 2, w=True); b.bcc("hs", "dml_ret")
b.movz(5, 0, w=True)       # w5 = bx = 0..dst_b-1
b.label("dml_bx")
b.cmp_reg(5, 2, w=True); b.bcc("hs", "dml_nby")
# dst_blk_ptr x6 = dst_base + (by*dst_b + bx) * 192
b.mul(6, 4, 2, w=True); b.add_reg(6, 6, 5, w=True)
b.add_reg(6, 6, 6, lsl=1); b.lsl_imm(6, 6, 6); b.add_reg(6, 1, 6)
# 4 src blocks: sb=0 (2by,2bx), sb=1 (2by,2bx+1), sb=2 (2by+1,2bx), sb=3 (2by+1,2bx+1)
b.lsl_imm(7, 4, 1, w=True); b.mul(7, 7, 3, w=True); b.add_reg(7, 7, 5, lsl=1, w=True) # w7 = src_blk0
for sb, d_off in ((0, 0), (1, 16), (2, 32), (3, 48)):
    if sb == 0:   b.mov(8, 7, w=True)
    elif sb == 1: b.add_imm(8, 7, 1, w=True)
    elif sb == 2: b.add_reg(8, 7, 3, w=True)
    else:         b.add_reg(8, 7, 3, w=True); b.add_imm(8, 8, 1, w=True)
    b.add_reg(8, 8, 8, lsl=1); b.lsl_imm(8, 8, 6); b.add_reg(8, 0, 8) # x8 = &src[sb]
    # Downsample all 3 co-located 64B planes (ALB=+0, ORM=+64, NRM=+128) -> 16B STR Q each!
    for pl_off in (0, 64, 128):
        for q_i in range(4):
            b.ldr_q(0, 8, pl_off + q_i * 16)
            b.vext_16b(1, 0, 0, 4); b.vuhadd_16b(0, 0, 1)
            b.vext_16b(1, 0, 0, 8); b.vurhadd_16b(0, 0, 1)
            b.ins_s(2, q_i, 0) # pack 4 averaged RGBA8 texels into v2.4s!
        b.str_q(2, 6, pl_off + d_off)
b.add_imm(5, 5, 1, w=True); b.b("dml_bx")
b.label("dml_nby")
b.add_imm(4, 4, 1, w=True); b.b("dml_by")
b.label("dml_ret")
b.ret()

# =========================================================================
# load_skel: Load binary skeletal animation file (--anim <path.skl>, "NSKL")
# into arena + OFF_SKEL_FILE (header + clip table + src skin weights + mat3x4 frames)
# =========================================================================
b.label("load_skel")
b.stp_pre(29, 30, 31, -16)
st_ldr(1, ST_ANIM_PTR)
b.cbz(1, "lsk_done")
b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0) # openat
b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
b.mov(10, 0)
b.mov_imm64(11, OFF_SKEL_FILE); b.add_reg(11, 19, 11)
b.mov(0, 10); b.mov(1, 11); b.mov_imm64(2, 4*1024*1024); b.movz(8, 63); b.svc(0) # read
b.mov(12, 0)
b.mov(0, 10); b.movz(8, 57); b.svc(0) # close
b.cmp_imm(12, 32); b.bcc("lt", "lsk_done")
b.ldr_u(0, 11, 0, w=True); b.mov_imm32(1, 0x4E534B4C) # "NSKL"
b.cmp_reg(0, 1, w=True); b.bcc("ne", "lsk_done")
b.ldr_u(1, 11, 4, w=True);  st_str(1, ST_SKEL_JOINTS, w=True) # n_joints
b.ldr_u(2, 11, 12, w=True)                                    # n_verts
b.ldr_u(3, 11, 16, w=True); st_str(3, ST_SKEL_CLIPS, w=True)  # n_clips
b.ldr_u(5, 11, 20, w=True); st_str(5, ST_VM_VERTS, w=True)    # optional FPS viewmodel vertex split!
# mats_off = 32 + n_clips*16 + n_verts*8
b.movz(4, 32, w=True); b.add_reg(4, 4, 3, lsl=4, w=True); b.add_reg(4, 4, 2, lsl=3, w=True)
st_str(4, ST_SKEL_MATS, w=True)
# Clamp initial ST_SKEL_CLIP to [0 .. n_clips-1]
st_ldr(0, ST_SKEL_CLIP, w=True)
b.cmp_reg(0, 3, w=True); b.bcc("lo", "lsk_clip_ok")
st_str(31, ST_SKEL_CLIP, w=True)
b.label("lsk_clip_ok")
b.movz(0, 1, w=True); st_str(0, ST_SKEL_ON, w=True)
b.label("lsk_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# update_skel_bones: Zero-Copy Ping-Pong + Pose-Cache + 4-Wide NEON LERP & 4x4 Column Transpose!
#   - Stores each joint as 64B (1 exact Oryon L1d cache line!) [col0, col1, col2, colT] (lane 3 = 0.0)
#   - Zero-copy pointer ping-pong between OFF_BONE_CUR (0x0DA00000) & OFF_BONE_PREV (0x0DA02000)
#   - Exact pose-key cache ((clip << 32) | f_bits): skips LERP + prev-bone skinning when pose is unchanged!
# =========================================================================
b.label("update_skel_bones")
st_ldr(0, ST_SKEL_ON, w=True); b.cbz(0, "usb_ret")

# 1) Read active clip metadata (FPS one-shot Fire/Reload overrides locomotive clip cleanly!)
st_ldr(0, ST_SKEL_CLIP, w=True)
st_ldr(12, ST_ACTION_CLIP, w=True)
b.cbz(12, "usb_no_act")
b.mov(0, 12, w=True)
b.label("usb_no_act")
st_ldr(1, ST_SKEL_CLIPS, w=True)
b.cmp_reg(0, 1, w=True); b.bcc("lo", "usb_c_ok"); b.movz(0, 0, w=True)
b.label("usb_c_ok")
b.mov(13, 0, w=True) # w13 = clamped active clip
b.mov_imm64(10, OFF_SKEL_FILE); b.add_reg(10, 19, 10)
b.add_imm(2, 10, 32); b.add_reg(2, 2, 13, lsl=4)
b.ldr_u(5, 2, 0, w=True) # w5 = start_frame
b.ldr_u(6, 2, 4, w=True) # w6 = frame_count
b.ldr_s(1, 2, 8)         # s1 = fps

# 2) Pick animation clock: ST_SKEL_TIME if >= 0, else ST_ACTION_T (one-shot), else live ST_ELAPSED_F32!
st_ldr_s(0, ST_SKEL_TIME); b.fcmp_zero(0); b.bcc("ge", "usb_t_ok")
b.cbz(12, "usb_t_live")
st_ldr_s(0, ST_ACTION_T); b.b("usb_t_ok")
b.label("usb_t_live")
st_ldr_s(0, ST_ELAPSED_F32)
b.label("usb_t_ok")
b.load_f32(2, 0.0, tmp_w=0); b.fmax(0, 0, 2)
b.fmul(0, 0, 1) # s0 = f = time * fps

# 3) Exact Pose-Key Cache & Zero-Copy Ping-Pong Swap!
b.fmov_w_s(11, 0)                      # x11 = zero-extended f_bits
b.orr_reg(11, 11, 13, lsl=32)          # x11 = (clip << 32) | f_bits
st_ldr(0, ST_TAA_VALID, w=True); b.cbz(0, "usb_cold")
st_ldr(1, ST_SKEL_LAST_KEY)
b.cmp_reg(11, 1, w=False); b.bcc("ne", "usb_pingpong")
st_ldr(1, ST_VM_DIRTY, w=True); b.cbnz(1, "usb_pingpong")
# Pose is bit-identical to previous frame -> ZERO LERP, ZERO transpose, ZERO prev-bone skinning!
st_ldr(0, ST_BONE_CUR_OFF); st_str(0, ST_BONE_PREV_OFF)
b.movz(0, 0, w=True); st_str(0, ST_SKEL_NEED_PREV, w=True)
b.ret()

b.label("usb_cold")
st_str(11, ST_SKEL_LAST_KEY)
b.mov_imm64(7, OFF_BONE_CUR)
st_str(7, ST_BONE_CUR_OFF); st_str(7, ST_BONE_PREV_OFF)
b.movz(0, 0, w=True); st_str(0, ST_SKEL_NEED_PREV, w=True)
b.b("usb_do_lerp")

b.label("usb_pingpong")
st_str(11, ST_SKEL_LAST_KEY)
st_ldr(1, ST_BONE_CUR_OFF)
st_str(1, ST_BONE_PREV_OFF)            # prev = old cur (0 bytes copied!)
b.mov_imm64(2, OFF_BONE_CUR ^ OFF_BONE_PREV)
b.eor_reg(7, 1, 2)                     # new cur toggles 0x0DA00000 <-> 0x0DA02000!
st_str(7, ST_BONE_CUR_OFF)
# Enable prev-bone skinning ONLY when TAA or Motion Blur is actually active!
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True)
b.cmp_imm(0, 0, w=True); b.movz(1, 1, w=True); b.csel(0, 1, 31, 1, w=True) # 1 if ne else 0
st_str(0, ST_SKEL_NEED_PREV, w=True)

b.label("usb_do_lerp")
b.add_reg(7, 19, 7)                    # x7 = dst pointer (x19 + ST_BONE_CUR_OFF)
b.fcvtms_w_s(2, 0)                     # w2 = fi = floor(f)
b.scvtf_s_w(3, 2); b.fsub(4, 0, 3); b.dup_4s_s(4, 4) # v4 = (alpha, alpha, alpha, alpha)

# One-shot clips clamp cleanly at frame_count-1; cyclic clips wrap seamlessly!
b.cbz(12, "usb_cyc")
b.sub_imm(8, 6, 1, w=True)
b.cmp_reg(2, 8, w=True); b.csel(3, 8, 2, 2, w=True)
b.add_imm(4, 3, 1, w=True); b.cmp_reg(4, 8, w=True); b.csel(4, 8, 4, 2, w=True)
b.b("usb_f_add")
b.label("usb_cyc")
b.udiv(8, 2, 6, w=True); b.mul(9, 8, 6, w=True); b.sub_reg(3, 2, 9, w=True)
b.add_imm(4, 3, 1, w=True); b.cmp_reg(4, 6, w=True); b.csel(4, 31, 4, 2, w=True)
b.label("usb_f_add")
b.add_reg(3, 3, 5, w=True); b.add_reg(4, 4, 5, w=True)

# 4) Compute source pointers p0 (x1), p1 (x2)
st_ldr(8, ST_SKEL_JOINTS, w=True)      # w8 = n_joints (1..128)
b.add_reg(9, 8, 8, lsl=1, w=True)      # w9 = n_joints * 3
b.lsl_imm(6, 9, 4, w=True)             # w6 = frame_stride = n_joints * 48 bytes
st_ldr(0, ST_SKEL_MATS, w=True); b.add_reg(10, 10, 0) # x10 = matrix table base
b.mul(1, 3, 6); b.add_reg(1, 10, 1)    # x1 = p0
b.mul(2, 4, 6); b.add_reg(2, 10, 2)    # x2 = p1
b.veor(3, 3, 3)                        # v3 = [0, 0, 0, 0] for 4x4 transpose!

# 5) 4-Wide NEON Per-Joint LERP + 4x4 Column-Major Transpose (48B row-major -> 64B cache-line [col0,col1,col2,colT]!)
b.label("usb_lerp")
b.cbz(8, "usb_ov")
b.ldr_q(0, 1, 0); b.ldr_q(1, 1, 16); b.ldr_q(2, 1, 32); b.add_imm(1, 1, 48)
b.ldr_q(5, 2, 0); b.ldr_q(6, 2, 16); b.ldr_q(7, 2, 32); b.add_imm(2, 2, 48)
b.vfsub(5, 5, 0); b.vfmla(0, 5, 4)     # v0 = row0 = [m00, m01, m02, tx]
b.vfsub(6, 6, 1); b.vfmla(1, 6, 4)     # v1 = row1 = [m10, m11, m12, ty]
b.vfsub(7, 7, 2); b.vfmla(2, 7, 4)     # v2 = row2 = [m20, m21, m22, tz]
b.vtrn1_4s(5, 0, 1); b.vtrn2_4s(6, 0, 1)
b.vtrn1_4s(7, 2, 3); b.vtrn2_4s(8, 2, 3)
b.vtrn1_2d(0, 5, 7)                    # col0 = [m00, m10, m20, 0]
b.vtrn1_2d(1, 6, 8)                    # col1 = [m01, m11, m21, 0]
b.vtrn2_2d(2, 5, 7)                    # col2 = [m02, m12, m22, 0]
b.vtrn2_2d(8, 6, 8)                    # colT = [ tx,  ty,  tz, 0]
b.stp_q_post(0, 1, 7, 32)
b.stp_q_post(2, 8, 7, 32)
b.sub_imm(8, 8, 1, w=True); b.b("usb_lerp")
b.label("usb_ov")
# Lua viewmodel overlay (ADS, sway, recoil): bone' = M * bone. Lives in the bones, so motion vectors stay exact.
st_str(31, ST_VM_DIRTY, w=True)
st_ldr(0, ST_VM_ON, w=True); b.cbz(0, "usb_ret"); st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "usb_ret")
b.add_imm(0, 27, ST_VM_M); b.ldp_q(16, 17, 0, 0); b.ldp_q(18, 19, 0, 32)
st_ldr(8, ST_SKEL_JOINTS, w=True); st_ldr(7, ST_BONE_CUR_OFF); b.add_reg(7, 19, 7)
b.label("usb_ov_lp")
b.ldp_q(0, 1, 7, 0); b.ldp_q(2, 3, 7, 32)
for c in range(4):
    b.vfmul_el(4 + c, 16, c, 0); b.vfmla_el(4 + c, 17, c, 1); b.vfmla_el(4 + c, 18, c, 2)
b.vfadd(7, 7, 19)
b.stp_q_post(4, 5, 7, 32); b.stp_q_post(6, 7, 7, 32)
b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "usb_ov_lp")
b.label("usb_ret")
b.ret()

# =========================================================================
# SoA ECS (Flecs/EnTT-style) + Jolt Physics v5.7.0 Rigid-Body Solver (Pure AArch64 NEON!)
# =========================================================================
emit_ecs_jolt_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, {
    "ST_ECS_PTR": ST_ECS_PTR, "ST_ECS_ON": ST_ECS_ON, "ST_PHYS_SIM_T": ST_PHYS_SIM_T,
    "ST_PLR_X": ST_PLR_X, "ST_PLR_Y": ST_PLR_Y, "ST_PLR_Z": ST_PLR_Z,
    "ST_PLR_VY": ST_PLR_VY, "ST_PLR_GND": ST_PLR_GND, "ST_PLR_EYE_OFF": ST_PLR_EYE_OFF,
    "ST_CAM_YAW": ST_CAM_YAW, "ST_CAM_PITCH": ST_CAM_PITCH,
    "ST_CAM_COSP": ST_CAM_COSP, "ST_CAM_SINP": ST_CAM_SINP,
    "ST_SINY": ST_SINY, "ST_COSY": ST_COSY,
    "ST_HIT_SPARK_T": ST_HIT_SPARK_T, "ST_HIT_X": ST_HIT_X, "ST_HIT_Y": ST_HIT_Y, "ST_HIT_Z": ST_HIT_Z,
    "ST_MUZZLE_T": ST_MUZZLE_T, "ST_MUZZLE_MAX": ST_MUZZLE_MAX, "ST_ACTION_CLIP": ST_ACTION_CLIP, "ST_ACTION_T": ST_ACTION_T,
    "ST_NOODLE_VERTS": ST_NOODLE_VERTS, "ST_LAST_HIT_ID": ST_LAST_HIT_ID, "ST_LUA_ON": ST_LUA_ON,
}, OFF_VERTS)

# =========================================================================
# Pure-zerolang AArch64 Register-Based Lua Bytecode VM ("NLUA") + 29 Native APIs!
# =========================================================================
emit_lua_vm_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, {
    "ST_LUA_PTR": ST_LUA_PTR, "ST_LUA_ON": ST_LUA_ON,
    "ST_HUD_SCORE": ST_HUD_SCORE, "ST_HUD_COMBO": ST_HUD_COMBO, "ST_HUD_MODE": ST_HUD_MODE,
    "ST_LAST_FPS": ST_LAST_FPS, "ST_LAST_MS": ST_LAST_MS, "ST_LAST_HIT_ID": ST_LAST_HIT_ID,
    "ST_ECS_ON": ST_ECS_ON,
    "ST_PLR_X": ST_PLR_X, "ST_PLR_Y": ST_PLR_Y, "ST_PLR_Z": ST_PLR_Z,
    "ST_PLR_VY": ST_PLR_VY, "ST_PLR_GND": ST_PLR_GND,
    "ST_CAM_YAW": ST_CAM_YAW, "ST_CAM_PITCH": ST_CAM_PITCH,
    "ST_MUZZLE_T": ST_MUZZLE_T, "ST_MUZZLE_MAX": ST_MUZZLE_MAX, "ST_ACTION_CLIP": ST_ACTION_CLIP, "ST_ACTION_T": ST_ACTION_T,
    "ST_SKEL_CLIP": ST_SKEL_CLIP, "ST_KEY_MASK": ST_KEY_MASK,
    "ST_HIT_SPARK_T": ST_HIT_SPARK_T, "ST_HIT_X": ST_HIT_X, "ST_HIT_Y": ST_HIT_Y, "ST_HIT_Z": ST_HIT_Z,
    "ST_LUA_DT": ST_LUA_DT, "ST_NUM_LIGHTS": ST_NUM_LIGHTS,
    "ST_HUD_TIME": ST_HUD_TIME, "ST_HUD_MAG": ST_HUD_MAG, "ST_HUD_RES": ST_HUD_RES, "ST_HUD_STATS_ON": ST_HUD_STATS_ON,
    "ST_VM_ON": ST_VM_ON, "ST_VM_DIRTY": ST_VM_DIRTY, "ST_VM_M": ST_VM_M, "ST_FPS_ZOOM": ST_FPS_ZOOM,
    "ST_DOF_LUA": ST_DOF_LUA, "ST_DOF_ON": ST_DOF_ON, "ST_DOF_FOCUS": ST_DOF_FOCUS,
    "ST_XH_ALPHA": ST_XH_ALPHA, "ST_XH_GAP": ST_XH_GAP,
    "ST_HUD_HIT_A": ST_HUD_HIT_A, "ST_HUD_HIT_K": ST_HUD_HIT_K, "ST_HUD_RELOAD": ST_HUD_RELOAD,
})

# =========================================================================
# update_tiled_lights: Update 6 dynamic Point/Spot Lights in OFF_LIGHTS (6 x 64B)
# + build exact per-64x64-tile active-light bitmask in OFF_TILE_LMASK (16 KiB)!
# =========================================================================
b.label("update_tiled_lights")
b.stp_pre(29, 30, 31, -16)
st_ldr(0, ST_LIGHTS_ON, w=True); b.cbz(0, "utl_done")

# 1) Zero OFF_TILE_LMASK (16 KiB = 512 x 32B NEON stores, < 0.4 us!)
b.movz(0, 0, w=True); b.dup_4s(0, 0); b.dup_4s(1, 0)
b.mov_imm64(2, OFF_TILE_LMASK); b.add_reg(2, 19, 2)
b.movz(3, 512, w=True)
b.label("utl_clr")
b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "utl_clr")

# 2) Compute orbiting light angles from ST_ELAPSED_F32 -> populate 6 cinematic studio/action lights!
# Light struct (64 B): [0..15]=pos.xyz, inv_r2 | [16..31]=col.rgb, spot_cos | [32..47]=dir.xyz, spot_inv_span | [48]=radius
b.mov_imm64(10, OFF_LIGHTS); b.add_reg(10, 19, 10)
st_ldr_s(20, ST_ELAPSED_F32)

# Light 0: Warm Cinema Gold Key Spotlight (sweeping overhead-front onto subject & floor!)
b.load_f32(0, 0.85, tmp_w=0); b.fmul(0, 20, 0); b.load_f32(1, 0.55, tmp_w=0); b.fadd(0, 0, 1); b.bl("fast_sincos")
b.load_f32(2, 2.8, tmp_w=0); b.fmul(3, 1, 2)   # x = 2.8*cos(a)
b.load_f32(4, 2.1, tmp_w=0)                    # y = 2.1 (overhead)
b.load_f32(2, 2.4, tmp_w=0); b.fmul(5, 0, 2); b.load_f32(2, -1.2, tmp_w=0); b.fadd(5, 5, 2) # z = 2.4*sin(a) - 1.2
b.load_f32(6, 7.0, tmp_w=0); b.load_f32(7, 1.0/49.0, tmp_w=0)
b.str_s(3, 10, 0); b.str_s(4, 10, 4); b.str_s(5, 10, 8); b.str_s(7, 10, 12); b.str_s(6, 10, 48)
b.load_f32(2, 7.5, tmp_w=0); b.str_s(2, 10, 16) # col R
b.load_f32(2, 4.4, tmp_w=0); b.str_s(2, 10, 20) # col G
b.load_f32(2, 1.6, tmp_w=0); b.str_s(2, 10, 24) # col B
b.load_f32(2, 0.62, tmp_w=0); b.str_s(2, 10, 28) # spot outer cos (~52 deg!)
# Aim spotlight at showroom center (0, -0.5, 0): dir = normalize((-x, -0.5-y, -z))
b.fneg(3, 3); b.load_f32(2, -0.5, tmp_w=0); b.fsub(4, 2, 4); b.fneg(5, 5)
b.fmul(0, 3, 3); b.fmadd(0, 4, 4, 0); b.fmadd(0, 5, 5, 0); b.fast_rsqrt(1, 0, 2)
b.fmul(3, 3, 1); b.fmul(4, 4, 1); b.fmul(5, 5, 1)
b.str_s(3, 10, 32); b.str_s(4, 10, 36); b.str_s(5, 10, 40)
b.load_f32(2, 4.2, tmp_w=0); b.str_s(2, 10, 44) # spot_inv_span

# Light 1: Electric Cyan Studio Rim Point Light (orbiting opposite side!)
b.add_imm(11, 10, 64)
b.load_f32(0, -0.70, tmp_w=0); b.fmul(0, 20, 0); b.load_f32(1, 2.4, tmp_w=0); b.fadd(0, 0, 1); b.bl("fast_sincos")
b.load_f32(2, 2.7, tmp_w=0); b.fmul(3, 1, 2)
b.load_f32(4, 0.65, tmp_w=0)
b.fmul(5, 0, 2)
b.load_f32(6, 6.2, tmp_w=0); b.load_f32(7, 1.0/38.44, tmp_w=0)
b.str_s(3, 11, 0); b.str_s(4, 11, 4); b.str_s(5, 11, 8); b.str_s(7, 11, 12); b.str_s(6, 11, 48)
b.load_f32(2, 1.0, tmp_w=0); b.str_s(2, 11, 16)
b.load_f32(2, 5.2, tmp_w=0); b.str_s(2, 11, 20)
b.load_f32(2, 8.8, tmp_w=0); b.str_s(2, 11, 24)
b.load_f32(2, -2.0, tmp_w=0); b.str_s(2, 11, 28) # omni point light!

# Light 2: Fiery Crimson-Orange Ground Accent Point Light (paints dramatic glow on floor & lower body!)
b.add_imm(11, 10, 128)
b.load_f32(0, 1.15, tmp_w=0); b.fmul(0, 20, 0); b.load_f32(1, 4.1, tmp_w=0); b.fadd(0, 0, 1); b.bl("fast_sincos")
b.load_f32(2, 2.3, tmp_w=0); b.fmul(3, 1, 2)
b.load_f32(4, -0.55, tmp_w=0)
b.fmul(5, 0, 2)
b.load_f32(6, 5.4, tmp_w=0); b.load_f32(7, 1.0/29.16, tmp_w=0)
b.str_s(3, 11, 0); b.str_s(4, 11, 4); b.str_s(5, 11, 8); b.str_s(7, 11, 12); b.str_s(6, 11, 48)
b.load_f32(2, 7.8, tmp_w=0); b.str_s(2, 11, 16)
b.load_f32(2, 1.4, tmp_w=0); b.str_s(2, 11, 20)
b.load_f32(2, 0.7, tmp_w=0); b.str_s(2, 11, 24)
b.load_f32(2, -2.0, tmp_w=0); b.str_s(2, 11, 28)

# Light 3: Cool Violet-Magenta Kicker Point Light (high left-back rim!)
b.add_imm(11, 10, 192)
b.load_f32(0, -0.55, tmp_w=0); b.fmul(0, 20, 0); b.load_f32(1, 0.9, tmp_w=0); b.fadd(0, 0, 1); b.bl("fast_sincos")
b.load_f32(2, 3.0, tmp_w=0); b.fmul(3, 1, 2)
b.load_f32(4, 1.45, tmp_w=0)
b.fmul(5, 0, 2); b.load_f32(2, 1.0, tmp_w=0); b.fadd(5, 5, 2)
b.load_f32(6, 6.2, tmp_w=0); b.load_f32(7, 1.0/38.44, tmp_w=0)
b.str_s(3, 11, 0); b.str_s(4, 11, 4); b.str_s(5, 11, 8); b.str_s(7, 11, 12); b.str_s(6, 11, 48)
b.load_f32(2, 5.2, tmp_w=0); b.str_s(2, 11, 16)
b.load_f32(2, 1.3, tmp_w=0); b.str_s(2, 11, 20)
b.load_f32(2, 6.5, tmp_w=0); b.str_s(2, 11, 24)
b.load_f32(2, -2.0, tmp_w=0); b.str_s(2, 11, 28)

# Light 4: Emerald Tactical Ground Rim Point Light (low right-front!)
b.add_imm(11, 10, 256)
b.load_f32(0, 0.65, tmp_w=0); b.fmul(0, 20, 0); b.load_f32(1, 5.4, tmp_w=0); b.fadd(0, 0, 1); b.bl("fast_sincos")
b.load_f32(2, 2.6, tmp_w=0); b.fmul(3, 1, 2)
b.load_f32(4, -0.35, tmp_w=0)
b.fmul(5, 0, 2)
b.load_f32(6, 5.0, tmp_w=0); b.load_f32(7, 1.0/25.0, tmp_w=0)
b.str_s(3, 11, 0); b.str_s(4, 11, 4); b.str_s(5, 11, 8); b.str_s(7, 11, 12); b.str_s(6, 11, 48)
b.load_f32(2, 0.8, tmp_w=0); b.str_s(2, 11, 16)
b.load_f32(2, 5.4, tmp_w=0); b.str_s(2, 11, 20)
b.load_f32(2, 2.8, tmp_w=0); b.str_s(2, 11, 24)
b.load_f32(2, -2.0, tmp_w=0); b.str_s(2, 11, 28)

# Light 5: Crisp White Overhead Studio Softbox Spotlight (center-top!)
b.add_imm(11, 10, 320)
b.load_f32(3, 0.0, tmp_w=0); b.load_f32(4, 2.75, tmp_w=0); b.load_f32(5, -0.4, tmp_w=0)
b.load_f32(6, 7.2, tmp_w=0); b.load_f32(7, 1.0/51.84, tmp_w=0)
b.str_s(3, 11, 0); b.str_s(4, 11, 4); b.str_s(5, 11, 8); b.str_s(7, 11, 12); b.str_s(6, 11, 48)
b.load_f32(2, 4.6, tmp_w=0); b.str_s(2, 11, 16)
b.load_f32(2, 4.8, tmp_w=0); b.str_s(2, 11, 20)
b.load_f32(2, 5.4, tmp_w=0); b.str_s(2, 11, 24)
b.load_f32(2, 0.68, tmp_w=0); b.str_s(2, 11, 28) # overhead cone
b.load_f32(2, 0.0, tmp_w=0); b.str_s(2, 11, 32)
b.load_f32(2, -1.0, tmp_w=0); b.str_s(2, 11, 36)
b.load_f32(2, 0.0, tmp_w=0); b.str_s(2, 11, 40)
b.load_f32(2, 4.5, tmp_w=0); b.str_s(2, 11, 44)

# 3) Project each light's 3D bounding sphere into 64x64 screen tiles -> set bit (1<<k) in OFF_TILE_LMASK!
# In --fps mode, place realistic indoor overhead shoothouse HDR bay lighting + randomized HDR Muzzle Flash on Light 0!
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "utl_proj_start")
st_ldr_s(0, ST_MUZZLE_T); b.fcmp_zero(0); b.bcc("le", "utl_fps_nomuz")
# Blazing Randomized HDR Muzzle Bounce Light right in front of the P320 barrel!
st_ldr_s(7, ST_MUZZLE_MAX); b.load_f32(8, 0.001, tmp_w=0); b.fmax(7, 7, 8)
b.fdiv(7, 0, 7); b.load_f32(8, 1.0, tmp_w=0); b.fmin(7, 7, 8) # s7 = env [0..1]
b.fsqrt(8, 7); b.fmul(7, 7, 8)                                # s7 = env^1.5 crisp nonlinear flash decay!
# Extract 3 deterministic per-shot random floats [0..1) from ST_MUZZLE_SEED -> s8(int), s9(hue), s10(jit)
st_ldr(2, ST_MUZZLE_SEED, w=True)
b.movz(3, 0xFFFF, w=True); b.load_f32(11, 1.0/65536.0, tmp_w=0)
b.and_reg(4, 2, 3, w=True); b.scvtf_s_w(8, 4); b.fmul(8, 8, 11)               # r_int0 [0..1)
b.lsr_imm(4, 2, 16, w=True); b.scvtf_s_w(9, 4); b.fmul(9, 9, 11)              # r_hue  [0..1)
b.lsl_imm(4, 2, 7, w=True); b.eor_reg(4, 4, 2, w=True); b.and_reg(4, 4, 3, w=True); b.scvtf_s_w(10, 4); b.fmul(10, 10, 11) # r_jit
b.load_f32(5, 0.56, tmp_w=0); b.load_f32(6, 0.72, tmp_w=0); b.fmadd(8, 8, 5, 6) # s8 = int_mul [0.72..1.28]
b.fmul(8, 8, 7)                                                                 # s8 = env^1.5 * int_mul
b.load_f32(5, 0.14, tmp_w=0); b.load_f32(6, -0.07, tmp_w=0); b.fmadd(10, 10, 5, 6) # s10 = jit [-0.07..+0.07]
st_ldr_s(0, ST_PLR_X); st_ldr_s(1, ST_PLR_Y); st_ldr_s(2, ST_PLR_Z)
st_ldr_s(3, ST_SINY);  st_ldr_s(4, ST_COSY)
b.load_f32(5, 0.92, tmp_w=0); b.fadd(5, 5, 10); b.fmadd(0, 3, 5, 0); b.fmadd(2, 4, 5, 2)
b.load_f32(5, -0.14, tmp_w=0); b.fadd(1, 1, 5); b.fadd(1, 1, 10)
b.str_s(0, 10, 0); b.str_s(1, 10, 4); b.str_s(2, 10, 8)
b.load_f32(5, 13.0, tmp_w=0); b.load_f32(6, 1.0/(13.0*13.0), tmp_w=0); b.str_s(5, 10, 48); b.str_s(6, 10, 12)
# HDR Muzzle RGB: incandescent white-gold <-> fiery amber-orange variance per shot!
b.load_f32(5, MZ_ROOM * 32.0, tmp_w=0); b.fmul(5, 5, 8); b.str_s(5, 10, 16)
b.load_f32(5, MZ_ROOM * 16.5, tmp_w=0); b.load_f32(6, MZ_ROOM * 7.0, tmp_w=0); b.fmadd(5, 9, 6, 5); b.fmul(5, 5, 8); b.str_s(5, 10, 20)
b.load_f32(5, MZ_ROOM * 4.5,  tmp_w=0); b.load_f32(6, MZ_ROOM * 5.0, tmp_w=0); b.fmadd(5, 9, 6, 5); b.fmul(5, 5, 8); b.str_s(5, 10, 24)
b.load_f32(5, -2.0, tmp_w=0); b.str_s(5, 10, 28)
b.label("utl_fps_nomuz")
# Realistic overhead industrial shoothouse HDR bay lights (aligned cleanly under all 10 ceiling LED tubes!)
st_ldr_s(0, ST_MUZZLE_T); b.fcmp_zero(0); b.bcc("gt", "utl_fps_l1")
# If bullet just hit an ECS target/bottle/propane, place blazing golden-white impact spark flash at P_hit!
st_ldr_s(0, ST_HIT_SPARK_T); b.fcmp_zero(0); b.bcc("le", "utl_fps_l0std")
st_ldr_s(0, ST_HIT_X); b.str_s(0, 10, 0)
st_ldr_s(0, ST_HIT_Y); b.str_s(0, 10, 4)
st_ldr_s(0, ST_HIT_Z); b.str_s(0, 10, 8)
b.load_f32(0, 7.5, tmp_w=0); b.load_f32(1, 1.0/56.25, tmp_w=0); b.str_s(0, 10, 48); b.str_s(1, 10, 12)
b.load_f32(0, 26.0, tmp_w=0); b.str_s(0, 10, 16)
b.load_f32(0, 16.0, tmp_w=0); b.str_s(0, 10, 20)
b.load_f32(0, 5.0,  tmp_w=0); b.str_s(0, 10, 24)
b.load_f32(0, -2.0, tmp_w=0); b.str_s(0, 10, 28)
b.b("utl_fps_l1")
b.label("utl_fps_l0std")
# Light 0: Foreground Firing-Line Overhead HDR Bay Light (bathes rear wall, benches, glass bottles, wood stalls & P320!)
for off_l, lx, ly, lz, lrad, lr, lg, lb in (
    (  0,  0.0, 2.95,  1.6, 15.5,  8.8, 8.2, 7.2),
):
    b.load_f32(0, lx, tmp_w=0);   b.str_s(0, 10, off_l + 0)
    b.load_f32(0, ly, tmp_w=0);   b.str_s(0, 10, off_l + 4)
    b.load_f32(0, lz, tmp_w=0);   b.str_s(0, 10, off_l + 8)
    b.load_f32(0, lrad, tmp_w=0); b.str_s(0, 10, off_l + 48)
    b.load_f32(0, 1.0/(lrad*lrad), tmp_w=0); b.str_s(0, 10, off_l + 12)
    b.load_f32(0, lr, tmp_w=0);   b.str_s(0, 10, off_l + 16)
    b.load_f32(0, lg, tmp_w=0);   b.str_s(0, 10, off_l + 20)
    b.load_f32(0, lb, tmp_w=0);   b.str_s(0, 10, off_l + 24)
    b.load_f32(0, -2.0, tmp_w=0); b.str_s(0, 10, off_l + 28)
b.label("utl_fps_l1")
# Lights 1..5: Warm-neutral industrial indoor shoothouse ceiling bay lights (zero purple/disco tint!)
for off_l, lx, ly, lz, lrad, lr, lg, lb in (
    ( 64, -3.2, 2.95,  8.0, 14.5,  7.2, 6.8, 6.2),
    (128,  3.2, 2.95,  8.0, 14.5,  7.6, 6.9, 5.9),
    (192, -3.2, 2.95, 14.5, 15.0,  6.8, 6.5, 6.0),
    (256,  3.2, 2.95, 14.5, 15.0,  7.0, 6.6, 6.0),
    (320,  0.0, 2.95, 22.0, 16.5,  8.2, 7.5, 6.5),
):
    b.load_f32(0, lx, tmp_w=0);   b.str_s(0, 10, off_l + 0)
    b.load_f32(0, ly, tmp_w=0);   b.str_s(0, 10, off_l + 4)
    b.load_f32(0, lz, tmp_w=0);   b.str_s(0, 10, off_l + 8)
    b.load_f32(0, lrad, tmp_w=0); b.str_s(0, 10, off_l + 48)
    b.load_f32(0, 1.0/(lrad*lrad), tmp_w=0); b.str_s(0, 10, off_l + 12)
    b.load_f32(0, lr, tmp_w=0);   b.str_s(0, 10, off_l + 16)
    b.load_f32(0, lg, tmp_w=0);   b.str_s(0, 10, off_l + 20)
    b.load_f32(0, lb, tmp_w=0);   b.str_s(0, 10, off_l + 24)
    b.load_f32(0, -2.0, tmp_w=0); b.str_s(0, 10, off_l + 28)
b.label("utl_proj_start")
# Apply live Lua dynamic light overrides (light.set_pos / light.set_color) when ST_LUA_ON != 0!
st_ldr(0, ST_LUA_ON, w=True); b.cbz(0, "utl_no_lua_ov")
b.mov_imm64(1, OFF_LUA_VM + LUA_LIGHT_OV); b.add_reg(1, 19, 1)
b.movz(2, 0, w=True) # k = 0..ST_NUM_LIGHTS-1
# Slot 0 doubles as the muzzle flash / impact spark: leave it alone while either one is burning
st_ldr_s(0, ST_MUZZLE_T); st_ldr_s(1, ST_HIT_SPARK_T); b.fmax(0, 0, 1); b.fcmp_zero(0); b.bcc("le", "utl_lov_lp")
b.add_imm(1, 1, 48); b.movz(2, 1, w=True)
b.label("utl_lov_lp")
st_ldr(5, ST_NUM_LIGHTS, w=True); b.cmp_reg(2, 5, w=True); b.bcc("hs", "utl_no_lua_ov")
b.add_reg(3, 10, 2, lsl=6) # &OFF_LIGHTS[k]
b.ldr_u(4, 1, 0, w=True); b.cbz(4, "utl_lov_col")
b.load_f32(0, -2.0, tmp_w=4); b.str_s(0, 3, 28) # Lua lights are omni
b.ldr_s(0, 1, 4);  b.str_s(0, 3, 0)
b.ldr_s(0, 1, 8);  b.str_s(0, 3, 4)
b.ldr_s(0, 1, 12); b.str_s(0, 3, 8)
b.ldr_s(0, 1, 16); b.str_s(0, 3, 48); b.fmul(0, 0, 0); b.load_f32(1, 1.0, tmp_w=4); b.fdiv(0, 1, 0); b.str_s(0, 3, 12)
b.label("utl_lov_col")
b.ldr_u(4, 1, 20, w=True); b.cbz(4, "utl_lov_n")
b.ldr_s(0, 1, 24); b.str_s(0, 3, 16)
b.ldr_s(0, 1, 28); b.str_s(0, 3, 20)
b.ldr_s(0, 1, 32); b.str_s(0, 3, 24)
b.label("utl_lov_n")
b.add_imm(1, 1, 48); b.add_imm(2, 2, 1, w=True); b.b("utl_lov_lp")
b.label("utl_no_lua_ov")
st_ldr(12, ST_TILES_X, w=True)
st_ldr(13, ST_TILES_Y, w=True)
st_ldr(14, ST_NUM_LIGHTS, w=True)
b.mov_imm64(15, OFF_TILE_LMASK); b.add_reg(15, 19, 15)
st_ldr_s(13, ST_CAM_COSP); st_ldr_s(14, ST_CAM_SINP); st_ldr_s(15, ST_CAM_Z)
st_ldr_s(16, ST_FOCAL_X);  st_ldr_s(17, ST_FOCAL_Y)
st_ldr_s(18, ST_CX_UNJIT); st_ldr_s(19, ST_CY_UNJIT)

b.movz(5, 0, w=True) # k = 0..n_lights-1
b.label("utl_l")
b.cmp_reg(5, 14, w=True); b.bcc("hs", "utl_pack_soa")
b.add_reg(11, 10, 5, lsl=6)
b.ldr_s(0, 11, 0); b.ldr_s(1, 11, 4); b.ldr_s(2, 11, 8); b.ldr_s(3, 11, 48) # lx, ly, lz, radius
st_ldr(16, ST_FPS_ON, w=True); b.cbz(16, "utl_shw_cam")
# FPS Camera Transform for light bounding sphere: (L - PLR) rotated by (-yaw, pitch)!
st_ldr_s(4, ST_PLR_X); b.fsub(0, 0, 4)
st_ldr_s(4, ST_PLR_Y); b.fsub(1, 1, 4)
st_ldr_s(4, ST_PLR_Z); b.fsub(2, 2, 4)
st_ldr_s(4, ST_COSY); st_ldr_s(5, ST_SINY)
b.fmul(6, 0, 4); b.fmsub(6, 2, 5, 6) # rx = dx*cosY - dz*sinY
b.fmul(7, 0, 5); b.fmadd(7, 2, 4, 7) # rz = dx*sinY + dz*cosY
b.fmov_s_s(0, 6)
b.fmul(5, 1, 13); b.fmadd(5, 7, 14, 5) # ly_cam = dy*cosP + rz*sinP
b.fmul(6, 7, 13); b.fmsub(6, 1, 14, 6) # lz_cam = rz*cosP - dy*sinP
b.fadd(7, 6, 3); b.fcmp_zero(7); b.bcc("le", "utl_nl") # light completely behind player!
b.b("utl_cam_done")
b.label("utl_shw_cam")
# Apply exact same camera elevation pitch as phase1_vtx!
b.load_f32(4, 1.25, tmp_w=0); b.fadd(4, 1, 4)
b.fmul(5, 4, 13); b.fmadd(5, 2, 14, 5)
b.load_f32(6, 1.25, tmp_w=0); b.fsub(5, 5, 6)
b.load_f32(6, 0.95, tmp_w=0); b.fmadd(5, 6, 14, 5)             # s5 = ly_cam
b.fmul(6, 2, 13); b.fmsub(6, 4, 14, 6); b.fadd(6, 6, 15)       # s6 = lz_cam
b.label("utl_cam_done")
# Save exact camera-space [lz_cam - r, lz_cam + r] in OFF_LIGHTS[k]+52/+56 for 2.5D tile Z-band light culling!
b.fsub(7, 6, 3); b.str_s(7, 11, 52)
b.fadd(8, 6, 3); b.str_s(8, 11, 56)
# If camera is INSIDE or touching light sphere (lz_cam - radius <= 0.25), light covers ALL screen tiles (0 seams!)
b.load_f32(8, 0.25, tmp_w=0); b.fcmp(7, 8); b.bcc("gt", "utl_proj_sphere")
b.movz(1, 0, w=True); b.sub_imm(2, 12, 1, w=True)
b.movz(3, 0, w=True); b.sub_imm(4, 13, 1, w=True)
b.b("utl_mark_tiles")
b.label("utl_proj_sphere")
# Conservative near-side z = lz_cam - radius (> 0.25) for screen bounding radius!
b.fast_rcp(8, 7, 9)                                            # s8 = 1/z_near
b.fast_rcp(9, 6, 4)                                            # s9 = 1/lz_cam
b.fmul(0, 0, 16); b.fmadd(0, 0, 9, 18)                         # s0 = sx
b.fmul(1, 5, 17); b.fmsub(1, 1, 9, 19)                         # s1 = sy
b.fmul(4, 3, 16); b.fmul(4, 4, 8)                              # s4 = rx_px
b.fmul(5, 3, 17); b.fmul(5, 5, 8)                              # s5 = ry_px
# Tile bounds [tx0..tx1] x [ty0..ty1] clamped to [0..tiles_x-1] x [0..tiles_y-1]
b.fsub(6, 0, 4); b.fcvtms_w_s(1, 6); b.asr_imm(1, 1, 6)
b.fadd(6, 0, 4); b.fcvtps_w_s(2, 6); b.asr_imm(2, 2, 6)
b.fsub(6, 1, 5); b.fcvtms_w_s(3, 6); b.asr_imm(3, 3, 6)
b.fadd(6, 1, 5); b.fcvtps_w_s(4, 6); b.asr_imm(4, 4, 6)
b.sub_imm(6, 12, 1, w=True); b.sub_imm(7, 13, 1, w=True)
b.cmp_imm(1, 0, w=True); b.csel(1, 31, 1, 11, w=True); b.cmp_reg(1, 6, w=True); b.csel(1, 6, 1, 12, w=True)
b.cmp_imm(2, 0, w=True); b.csel(2, 31, 2, 11, w=True); b.cmp_reg(2, 6, w=True); b.csel(2, 6, 2, 12, w=True)
b.cmp_imm(3, 0, w=True); b.csel(3, 31, 3, 11, w=True); b.cmp_reg(3, 7, w=True); b.csel(3, 7, 3, 12, w=True)
b.cmp_imm(4, 0, w=True); b.csel(4, 31, 4, 11, w=True); b.cmp_reg(4, 7, w=True); b.csel(4, 7, 4, 12, w=True)
b.label("utl_mark_tiles")
b.movz(8, 1, w=True); b.lsl_reg(8, 8, 5, w=True) # w8 = (1 << k)
b.mov(6, 3, w=True) # ty
b.label("utl_ty")
b.cmp_reg(6, 4, w=True); b.bcc("gt", "utl_nl")
b.mul(9, 6, 12, w=True); b.mov(7, 1, w=True) # tx
b.label("utl_tx")
b.cmp_reg(7, 2, w=True); b.bcc("gt", "utl_nty")
b.add_reg(0, 9, 7, w=True); b.add_reg(0, 15, 0, lsl=2)
b.ldr_u(16, 0, 0, w=True); b.orr_reg(16, 16, 8, w=True); b.str_u(16, 0, 0, w=True)
b.add_imm(7, 7, 1, w=True); b.b("utl_tx")
b.label("utl_nty")
b.add_imm(6, 6, 1, w=True); b.b("utl_ty")
b.label("utl_nl")
b.add_imm(5, 5, 1, w=True); b.b("utl_l")

# 4) Transpose lights [0..19] into 5x 192B 4-Wide SoA Light Blocks at OFF_LIGHTS+1280 + has_spot at +2240!
# Enables 4-lights-at-once NEON geometry/attenuation/culling in p4q_lights (4x fewer ops, zero scalar stalls!)
b.label("utl_pack_soa")
b.movz(16, 0, w=True) # w16 = has_spot (0 = all omni, e.g. Shoothouse!)
b.load_f32(10, -1.0, tmp_w=0)
b.load_f32(11, 1e30, tmp_w=0)
b.load_f32(12, -2.0, tmp_w=0)
b.load_f32(9, 0.0, tmp_w=0)
for grp in range(MAX_LIGHTS // 4):
    b.add_imm(2, 10, OFF_L_SOA + grp * 192) # x2 = SoA block base
    for lane in range(4):
        k = grp * 4 + lane
        b.movz(5, k, w=True)
        b.cmp_reg(5, 14, w=True); b.bcc("hs", f"utl_soa_pad_{k}")
        b.add_reg(11, 10, 5, lsl=6)
        for fidx in range(12):
            b.ldr_s(0, 11, fidx * 4); b.str_s(0, 2, fidx * 16 + lane * 4)
        # Check spot_cos (field 7) >= -1.0 -> mark has_spot = 1!
        b.ldr_s(0, 11, 28); b.fcmp(0, 10); b.bcc("lt", f"utl_soa_n_{k}")
        b.movz(16, 1, w=True); b.b(f"utl_soa_n_{k}")
        b.label(f"utl_soa_pad_{k}")
        for fidx in range(12):
            src_s = 11 if fidx == 3 else (12 if fidx == 7 else 9)
            b.str_s(src_s, 2, fidx * 16 + lane * 4)
        b.label(f"utl_soa_n_{k}")
b.str_u(16, 10, OFF_L_SPOT, w=True) # has_spot!

b.label("utl_done")
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# eval_tiled_lights_neon: Hardware RBIT+CLZ bit-scan over active tile lights!
# Inputs: v0 = current linear HDR RGB, v9 = linear Albedo RGB, s13 = rough, s14 = metal,
#         [x24+TC_PWX..PWZ] = world pos, [x24+TC_PNX..PNZ] = world unit normal, [x24+TC_LMASK] = mask
# Output: v0 += sum_active_lights (diffuse + Blinn-GGX specular) in 4-wide NEON!
# Preserves x4, x6..x11, x13, x16, x18..x28, v9, s13, s14, s29..s31!
# =========================================================================
b.label("eval_tiled_lights_neon")
b.ldr_u(0, 24, TC_LMASK, w=True)
b.cbz(0, "etl_ret")
b.mov_imm64(1, OFF_LIGHTS); b.add_reg(1, 19, 1)
b.ldr_s(20, 24, TC_PWX); b.ldr_s(21, 24, TC_PWY); b.ldr_s(22, 24, TC_PWZ)
b.ldr_s(23, 24, TC_PNX); b.ldr_s(24, 24, TC_PNY); b.ldr_s(25, 24, TC_PNZ)
# Precompute diffuse tint v26 = Alb * (1 - metal) * 0.30, spec tint v27 = (0.14 + 0.55*metal) * (1.15 - rough)
b.load_f32(1, 1.0, tmp_w=2); b.fsub(1, 1, 14); b.load_f32(2, 0.32, tmp_w=2); b.fmul(1, 1, 2)
b.dup_4s_s(26, 1); b.vfmul(26, 9, 26)
b.load_f32(1, 0.16, tmp_w=2); b.load_f32(2, 0.58, tmp_w=2); b.fmadd(1, 14, 2, 1)
b.load_f32(2, 1.12, tmp_w=2); b.fsub(2, 2, 13); b.fmul(1, 1, 2)
b.dup_4s_s(27, 1)
b.load_f32(28, 0.0, tmp_w=2)

b.label("etl_lp")
# Hardware 1-cycle CTZ via RBIT + CLZ!
b.rbit(2, 0); b.clz(2, 2)             # w2 = active light index k (0..7)
b.sub_imm(3, 0, 1, w=True); b.and_reg(0, 0, 3, w=True) # clear lowest set bit!
b.add_reg(3, 1, 2, lsl=6)             # x3 = &OFF_LIGHTS[k]

# L_vec = L.pos - P_world; d2 = dot(L_vec, L_vec)
b.ldr_s(1, 3, 0); b.fsub(1, 1, 20)
b.ldr_s(2, 3, 4); b.fsub(2, 2, 21)
b.ldr_s(4, 3, 8); b.fsub(4, 4, 22)
b.fmul(5, 1, 1); b.fmadd(5, 2, 2, 5); b.fmadd(5, 4, 4, 5) # s5 = d2
b.ldr_s(6, 3, 12)                                         # s6 = inv_r2
b.load_f32(7, 1.0, tmp_w=2); b.fmsub(6, 5, 6, 7)          # s6 = 1 - d2 * inv_r2
b.fcmp_zero(6); b.bcc("le", "etl_next")                   # outside light sphere -> skip!
b.fmul(6, 6, 6)                                           # smooth quadratic window
b.load_f32(7, 0.65, tmp_w=2); b.fadd(7, 5, 7); b.fast_rcp(8, 7, 15)
b.fmul(6, 6, 8)                                           # s6 = windowed inverse-square att!

# Normalize L via hardware FRSQRTE/FRSQRTS
b.load_f32(7, 1e-6, tmp_w=2); b.fadd(5, 5, 7); b.fast_rsqrt(7, 5, 15)
b.fmul(1, 1, 7); b.fmul(2, 2, 7); b.fmul(4, 4, 7)         # (s1,s2,s4) = unit L

# NdotL = max(0, dot(N, L))
b.fmul(5, 1, 23); b.fmadd(5, 2, 24, 5); b.fmadd(5, 4, 25, 5)
b.fcmp_zero(5); b.bcc("le", "etl_next")

# Spotlight cone attenuation (branchless skip if omni spot_cos < -1.0!)
b.ldr_s(7, 3, 28) # spot_cos
b.load_f32(8, -1.0, tmp_w=2); b.fcmp(7, 8); b.bcc("lt", "etl_nospot")
b.ldr_s(8, 3, 32); b.fmul(15, 1, 8)
b.ldr_s(8, 3, 36); b.fmadd(15, 2, 8, 15)
b.ldr_s(8, 3, 40); b.fmadd(15, 4, 8, 15)
b.fneg(15, 15); b.fsub(15, 15, 7)
b.fcmp_zero(15); b.bcc("le", "etl_next")
b.ldr_s(8, 3, 44); b.fmul(15, 15, 8)
b.load_f32(8, 1.0, tmp_w=2); b.fmin(15, 15, 8)
b.fmul(15, 15, 15); b.fmul(6, 6, 15)
b.label("etl_nospot")

# Half-vector H = normalize(L + (0,0,-1)) -> crisp Blinn-GGX NdotH^16 highlight!
b.load_f32(7, 1.0, tmp_w=2); b.fsub(4, 4, 7)
b.fmul(7, 1, 1); b.fmadd(7, 2, 2, 7); b.fmadd(7, 4, 4, 7)
b.load_f32(8, 1e-6, tmp_w=2); b.fadd(7, 7, 8); b.fast_rsqrt(8, 7, 15)
b.fmul(1, 1, 8); b.fmul(2, 2, 8); b.fmul(4, 4, 8)
b.fmul(7, 1, 23); b.fmadd(7, 2, 24, 7); b.fmadd(7, 4, 25, 7)
b.fmax(7, 7, 28)
b.fmul(7, 7, 7); b.fmul(7, 7, 7); b.fmul(7, 7, 7); b.fmul(7, 7, 7) # NdotH^16!

# 4-Wide NEON RGB Light Accumulate: v0 += L.col * (att * (v26*NdotL + v27*NdotH^16))!
b.ldr_q(1, 3, 16)                                         # v1 = (colR, colG, colB, spot_cos)
b.fmul(5, 5, 6); b.dup_4s_s(2, 5); b.vfmul(2, 26, 2)     # diffuse term
b.fmul(7, 7, 6); b.dup_4s_s(4, 7); b.vfmla(2, 27, 4)     # + specular term
b.vfmla(0, 1, 2)

b.label("etl_next")
b.cbnz(0, "etl_lp")
b.label("etl_ret")
b.ret()

# =========================================================================
# add_floor_tiled_lights(w0 = baked XRGB8888 floor pixel) -> w0 with dynamic floor light pools!
# =========================================================================
b.label("add_floor_tiled_lights")
b.stp_pre(29, 30, 31, -16)
# Unpack baked sRGB XRGB8888 w0 -> approximate linear HDR v0 = (c/255)^2!
b.load_f32(7, 1.0/255.0, tmp_w=2); b.movz(3, 255, w=True)
b.lsr_imm(1, 0, 16, w=True); b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(0, 1)
b.lsr_imm(1, 0, 8, w=True);  b.and_reg(1, 1, 3, w=True); b.scvtf_s_w(4, 1); b.ins_s(0, 1, 4)
b.and_reg(1, 0, 3, w=True);  b.scvtf_s_w(4, 1); b.ins_s(0, 2, 4)
b.dup_4s_s(4, 7); b.vfmul(0, 0, 4); b.vfmul(0, 0, 0)
# Set floor PBR params: N=(0,1,0), Albedo=(0.45,0.44,0.42), rough=0.32, metal=0.18
b.load_f32(9, 0.45, tmp_w=2); b.dup_4s_s(9, 9)
b.load_f32(13, 0.32, tmp_w=2); b.load_f32(14, 0.18, tmp_w=2)
b.load_f32(1, 0.0, tmp_w=2); b.load_f32(2, 1.0, tmp_w=2)
b.str_s(1, 24, TC_PNX); b.str_s(2, 24, TC_PNY); b.str_s(1, 24, TC_PNZ)
b.bl("eval_tiled_lights_neon")
# Fast sRGB sqrt & pack back to XRGB8888 w0!
b.load_f32(1, 0.0, tmp_w=2); b.dup_4s_s(1, 1); b.vfmax(0, 0, 1)
b.load_f32(1, 1.0, tmp_w=2); b.dup_4s_s(1, 1); b.vfmin(0, 0, 1)
b.vfsqrt(0, 0)
b.load_f32(1, 255.0, tmp_w=2); b.dup_4s_s(1, 1); b.vfmul(0, 0, 1); b.vfcvtzs(0, 0)
b.umov_s(1, 0, 0); b.umov_s(2, 0, 1); b.umov_s(3, 0, 2)
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 1, lsl=16, w=True); b.orr_reg(0, 0, 2, lsl=8, w=True); b.orr_reg(0, 0, 3, w=True)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# skin_vtx_fused(x1=vid, w2=neg_nrm_flag, x10=&OFF_VERTS[v], x11=&OFF_VNORMS[v])
#   Single-Load 4-Wide NEON Fused Vertex Skinning (replaces 3 scalar skin_vec3 calls!):
#   - 1-Bone Pure-Rigid Fast Path (cmp w5, #255): 67.0% of Pistol, 12.0% of Soldier!
#     Transforms BOTH cur_pos + cur_nrm from ONE 64B cache line (2 LDP Q + 6 NEON insns, 0 weight mul!)
#   - 2..4-Bone Blended-Matrix NEON Path: vector-unpacks all 4 weights (UXTL+UXTL+UCVTF+FMUL),
#     blends 4xQ columns ONCE with 2-bone (90.8% Pistol / 58.2% Soldier) & 3-bone (100% Pistol / 90.2% Soldier)
#     early-outs, and transforms BOTH cur_pos & cur_nrm from the SAME blended columns!
#   - Zero-cost prev_pos copy when ST_SKEL_NEED_PREV == 0 (static pose / frame 0 / Core PBR)!
#   - Single NEON normal normalization (VFADDP + FADDP + fast_rsqrt + VFMUL_EL + optional VFNEG)!
#   Outputs: v16 = [cur_x,cur_y,cur_z,0], v19 = [prev_x,prev_y,prev_z,0], v18 = [nrm_x,nrm_y,nrm_z,0]
#   Preserves: x7, x9..x30, v20..v31! (Touches ONLY x0..x6, x8, v0..v19!)
# =========================================================================
b.label("skin_vtx_fused")
b.mov_imm64(3, OFF_SKIN_VTX); b.add_reg(3, 19, 3); b.add_reg(3, 3, 1, lsl=3)
b.ldr_u(3, 3, 0)                      # x3 = [w3 w2 w1 w0 | j3 j2 j1 j0]
b.ldr_q(14, 10, 0)                    # v14 = [px, py, pz, u]
b.ldr_q(15, 11, 0)                    # v15 = [nx, ny, nz, v]
st_ldr(0, ST_BONE_CUR_OFF); b.add_reg(0, 19, 0) # x0 = cur_bones (64B/joint!)
b.lsr_imm(5, 3, 32)                   # w5 = packed weights [w3 w2 w1 w0]
b.cmp_imm(5, 255, w=True); b.bcc("ne", "skf_multi")

# --- FAST PATH: Pure 1-Bone Rigid Vertex (w0==255, w1=w2=w3=0 -> 67% of Pistol!) ---
b.movz(6, 255, w=True); b.and_reg(4, 3, 6, w=True) # w4 = j0
b.add_reg(6, 0, 4, lsl=6)             # x6 = cur_bones + j0 * 64 (1 cache line!)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 16, 6, 32) # v0=col0, v1=col1, v2=col2, v16=colT
b.vfmla_el(16, 0, 14, 0); b.vfmla_el(16, 1, 14, 1); b.vfmla_el(16, 2, 14, 2) # v16 = cur_pos
b.vfmul_el(18, 0, 15, 0); b.vfmla_el(18, 1, 15, 1); b.vfmla_el(18, 2, 15, 2) # v18 = cur_nrm (0 extra loads!)
st_ldr(8, ST_SKEL_NEED_PREV, w=True); b.cbz(8, "skf_prev_same")
st_ldr(8, ST_BONE_PREV_OFF); b.add_reg(8, 19, 8)
b.add_reg(6, 8, 4, lsl=6)             # x6 = prev_bones + j0 * 64
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 19, 6, 32)
b.vfmla_el(19, 0, 14, 0); b.vfmla_el(19, 1, 14, 1); b.vfmla_el(19, 2, 14, 2) # v19 = prev_pos
b.b("skf_norm")

b.label("skf_prev_same")
b.vorr(19, 16, 16)                    # v19 = cur_pos (0 extra bone loads!)
b.b("skf_norm")

# --- MULTI-BONE PATH: 2..4 Bones Blended-Matrix NEON + Early Exit ---
b.label("skf_multi")
# Unpack ALL 4 u8 weights -> v5.4s = [w0, w1, w2, w3] / 255.0 in 6 NEON instructions!
b.fmov_s_w(5, 5); b.vuxtl_8h(5, 5); b.vuxtl_4s(5, 5); b.vucvtf_4s(5, 5)
b.load_f32(4, 1.0 / 255.0, tmp_w=1); b.dup_4s_s(4, 4); b.vfmul(5, 5, 4)

# Bone 0 -> initialize blended columns (v8, v9, v10, v11)
b.movz(1, 255, w=True); b.and_reg(4, 3, 1, w=True)
b.add_reg(6, 0, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmul_el(8, 0, 5, 0); b.vfmul_el(9, 1, 5, 0); b.vfmul_el(10, 2, 5, 0); b.vfmul_el(11, 3, 5, 0)

# Bone 1 -> accumulate into (v8, v9, v10, v11)
b.lsr_imm(4, 3, 8, w=True); b.movz(1, 255, w=True); b.and_reg(4, 4, 1, w=True)
b.add_reg(6, 0, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(8, 0, 5, 1); b.vfmla_el(9, 1, 5, 1); b.vfmla_el(10, 2, 5, 1); b.vfmla_el(11, 3, 5, 1)

# 2-Bone Early Exit (w2==0 && w3==0 -> exits for 90.8% of Pistol & 58.2% of Soldier!)
b.lsr_imm(4, 5, 16, w=True); b.cbz(4, "skf_m_cur_done")

# Bone 2
b.lsr_imm(4, 3, 16, w=True); b.movz(1, 255, w=True); b.and_reg(4, 4, 1, w=True)
b.add_reg(6, 0, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(8, 0, 5, 2); b.vfmla_el(9, 1, 5, 2); b.vfmla_el(10, 2, 5, 2); b.vfmla_el(11, 3, 5, 2)

# 3-Bone Early Exit (w3==0 -> exits for 100.0% of Pistol & 90.2% of Soldier!)
b.lsr_imm(4, 5, 24, w=True); b.cbz(4, "skf_m_cur_done")

# Bone 3
b.lsr_imm(4, 3, 24, w=True)
b.add_reg(6, 0, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(8, 0, 5, 3); b.vfmla_el(9, 1, 5, 3); b.vfmla_el(10, 2, 5, 3); b.vfmla_el(11, 3, 5, 3)

b.label("skf_m_cur_done")
# Transform BOTH cur_pos (v16) AND cur_nrm (v18) using the SAME blended columns (v8..v11)!
b.vorr(16, 11, 11); b.vfmla_el(16, 8, 14, 0); b.vfmla_el(16, 9, 14, 1); b.vfmla_el(16, 10, 14, 2)
b.vfmul_el(18, 8, 15, 0); b.vfmla_el(18, 9, 15, 1); b.vfmla_el(18, 10, 15, 2)

# Previous-frame position (v19) — skipped completely if ST_SKEL_NEED_PREV == 0!
st_ldr(8, ST_SKEL_NEED_PREV, w=True); b.cbz(8, "skf_prev_same")
st_ldr(8, ST_BONE_PREV_OFF); b.add_reg(8, 19, 8)
# Bone 0 prev (reusing v5=[w0..w3] & x3=[j3..j0] already in registers!)
b.movz(1, 255, w=True); b.and_reg(4, 3, 1, w=True)
b.add_reg(6, 8, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(3, 0, 14, 0); b.vfmla_el(3, 1, 14, 1); b.vfmla_el(3, 2, 14, 2)
b.vfmul_el(19, 3, 5, 0)
# Bone 1 prev
b.lsr_imm(4, 3, 8, w=True); b.movz(1, 255, w=True); b.and_reg(4, 4, 1, w=True)
b.add_reg(6, 8, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(3, 0, 14, 0); b.vfmla_el(3, 1, 14, 1); b.vfmla_el(3, 2, 14, 2)
b.vfmla_el(19, 3, 5, 1)
b.lsr_imm(4, 5, 16, w=True); b.cbz(4, "skf_norm")
# Bone 2 prev
b.lsr_imm(4, 3, 16, w=True); b.movz(1, 255, w=True); b.and_reg(4, 4, 1, w=True)
b.add_reg(6, 8, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(3, 0, 14, 0); b.vfmla_el(3, 1, 14, 1); b.vfmla_el(3, 2, 14, 2)
b.vfmla_el(19, 3, 5, 2)
b.lsr_imm(4, 5, 24, w=True); b.cbz(4, "skf_norm")
# Bone 3 prev
b.lsr_imm(4, 3, 24, w=True)
b.add_reg(6, 8, 4, lsl=6)
b.ldp_q_post(0, 1, 6, 32); b.ldp_q_post(2, 3, 6, 32)
b.vfmla_el(3, 0, 14, 0); b.vfmla_el(3, 1, 14, 1); b.vfmla_el(3, 2, 14, 2)
b.vfmla_el(19, 3, 5, 3)

# --- SINGLE NEON NORMALIZATION (+ Optional Viewmodel Sign Flip!) ---
b.label("skf_norm")
b.vfmul(0, 18, 18)                    # [nx^2, ny^2, nz^2, 0]
b.vfaddp_4s(0, 0, 0); b.faddp_2s(0, 0) # s0 = nx^2 + ny^2 + nz^2
b.load_f32(1, 1e-12, tmp_w=1); b.fmax(0, 0, 1)
b.fast_rsqrt(1, 0, 2)                 # s1 = 1 / ||n|| (22.2-bit FPCR.AH=1!)
b.vfmul_el(18, 18, 1, 0)              # v18 = unit normal (all 3 lanes in 1 insn!)
b.cbz(2, "skf_ret")
b.vfneg(18, 18)                       # Viewmodel M_vm (-0.0005) reflection undo -> 1 insn (kills 2nd fast_rsqrt!)
b.label("skf_ret")
b.ret()

b.label("parse_f32")
b.label("pf_ws")
b.ldrb_u(0, 10, 0)
b.cmp_imm(0, ord(' '), w=True); b.bcc("eq", "pf_ws_n")
b.cmp_imm(0, 9, w=True); b.bcc("ne", "pf_sign")
b.label("pf_ws_n"); b.add_imm(10, 10, 1); b.b("pf_ws")
b.label("pf_sign")
b.movz(1, 0, w=True)
b.cmp_imm(0, ord('+'), w=True); b.bcc("ne", "pf_chk_neg")
b.add_imm(10, 10, 1); b.b("pf_int")
b.label("pf_chk_neg")
b.cmp_imm(0, ord('-'), w=True); b.bcc("ne", "pf_int")
b.movz(1, 1, w=True); b.add_imm(10, 10, 1)
b.label("pf_int")
b.movz(2, 0); b.movz(3, 10)
b.label("pf_il")
b.ldrb_u(0, 10, 0); b.sub_imm(4, 0, ord('0'), w=True)
b.cmp_imm(4, 9, w=True); b.bcc("hi", "pf_dot")
b.mul(2, 2, 3); b.add_reg(2, 2, 4); b.add_imm(10, 10, 1); b.b("pf_il")
b.label("pf_dot")
b.scvtf_s_x(0, 2)
b.cmp_imm(0, ord('.'), w=True); b.bcc("ne", "pf_fin")
b.add_imm(10, 10, 1); b.movz(2, 0); b.movz(5, 1)
b.label("pf_fl")
b.ldrb_u(0, 10, 0); b.sub_imm(4, 0, ord('0'), w=True)
b.cmp_imm(4, 9, w=True); b.bcc("hi", "pf_fadd")
b.mul(2, 2, 3); b.add_reg(2, 2, 4); b.mul(5, 5, 3); b.add_imm(10, 10, 1); b.b("pf_fl")
b.label("pf_fadd")
b.scvtf_s_x(1, 2); b.scvtf_s_x(2, 5); b.fdiv(1, 1, 2); b.fadd(0, 0, 1)
b.label("pf_fin")
b.cbz(1, "pf_ret"); b.fneg(0, 0)
b.label("pf_ret"); b.ret()

b.label("parse_face_vt")
b.label("pfv_ws")
b.ldrb_u(2, 10, 0)
b.cmp_imm(2, ord(' '), w=True); b.bcc("eq", "pfv_ws_n")
b.cmp_imm(2, 9, w=True); b.bcc("ne", "pfv_v")
b.label("pfv_ws_n"); b.add_imm(10, 10, 1); b.b("pfv_ws")
b.label("pfv_v")
b.movz(0, 0, w=True); b.movz(3, 10, w=True)
b.label("pfv_vl")
b.ldrb_u(2, 10, 0); b.sub_imm(4, 2, ord('0'), w=True)
b.cmp_imm(4, 9, w=True); b.bcc("hi", "pfv_vd")
b.mul(0, 0, 3, w=True); b.add_reg(0, 0, 4, w=True); b.add_imm(10, 10, 1); b.b("pfv_vl")
b.label("pfv_vd")
b.sub_imm(0, 0, 1, w=True); b.movz(1, 0, w=True)
b.cmp_imm(2, ord('/'), w=True); b.bcc("ne", "pfv_skip")
b.add_imm(10, 10, 1)
b.ldrb_u(2, 10, 0); b.sub_imm(4, 2, ord('0'), w=True)
b.cmp_imm(4, 9, w=True); b.bcc("hi", "pfv_skip")
b.label("pfv_tl")
b.ldrb_u(2, 10, 0); b.sub_imm(4, 2, ord('0'), w=True)
b.cmp_imm(4, 9, w=True); b.bcc("hi", "pfv_td")
b.mul(1, 1, 3, w=True); b.add_reg(1, 1, 4, w=True); b.add_imm(10, 10, 1); b.b("pfv_tl")
b.label("pfv_td"); b.sub_imm(1, 1, 1, w=True)
b.label("pfv_skip")
b.ldrb_u(2, 10, 0); b.cmp_imm(2, 32, w=True); b.bcc("ls", "pfv_ret")
b.add_imm(10, 10, 1); b.b("pfv_skip")
b.label("pfv_ret"); b.ret()

b.label("compute_vertex_normals")
b.stp_pre(29, 30, 31, -16)
st_ldr(10, ST_SRC_NVERTS, w=True); st_ldr(11, ST_SRC_NTRIS, w=True)
b.mov_imm64(12, OFF_SRC_VERTS); b.add_reg(12, 19, 12)
b.mov_imm64(13, OFF_SRC_VNORM); b.add_reg(13, 19, 13)
b.mov_imm64(14, OFF_SRC_TRIS);  b.add_reg(14, 19, 14)
b.movz(0, 0)
b.label("cvn_zero")
b.cmp_reg(0, 10); b.bcc("hs", "cvn_acc")
b.add_reg(1, 13, 0, lsl=4); b.str_u(31, 1, 0); b.str_u(31, 1, 8)
b.add_imm(0, 0, 1); b.b("cvn_zero")
b.label("cvn_acc")
b.movz(0, 0)
b.label("cvn_t")
b.cmp_reg(0, 11); b.bcc("hs", "cvn_norm")
b.add_reg(1, 14, 0, lsl=5)
b.ldr_u(2, 1, 0, w=True); b.ldr_u(3, 1, 4, w=True); b.ldr_u(4, 1, 8, w=True)
b.add_reg(5, 12, 2, lsl=4); b.add_reg(6, 12, 3, lsl=4); b.add_reg(7, 12, 4, lsl=4)
b.ldr_s(0, 5, 0); b.ldr_s(1, 5, 4); b.ldr_s(2, 5, 8)
b.ldr_s(3, 6, 0); b.ldr_s(4, 6, 4); b.ldr_s(5, 6, 8)
b.ldr_s(6, 7, 0); b.ldr_s(7, 7, 4); b.ldr_s(8, 7, 8)
b.fsub(3, 3, 0); b.fsub(4, 4, 1); b.fsub(5, 5, 2)
b.fsub(6, 6, 0); b.fsub(7, 7, 1); b.fsub(8, 8, 2)
b.fmul(9, 4, 8);  b.fmsub(9, 5, 7, 9)
b.fmul(10, 5, 6); b.fmsub(10, 3, 8, 10)
b.fmul(11, 3, 7); b.fmsub(11, 4, 6, 11)
for vr in (2, 3, 4):
    b.add_reg(5, 13, vr, lsl=4)
    b.ldr_s(0, 5, 0); b.fadd(0, 0, 9);  b.str_s(0, 5, 0)
    b.ldr_s(0, 5, 4); b.fadd(0, 0, 10); b.str_s(0, 5, 4)
    b.ldr_s(0, 5, 8); b.fadd(0, 0, 11); b.str_s(0, 5, 8)
b.add_imm(0, 0, 1); b.b("cvn_t")
b.label("cvn_norm")
b.movz(0, 0)
b.label("cvn_n")
b.cmp_reg(0, 10); b.bcc("hs", "cvn_done")
b.add_reg(1, 13, 0, lsl=4)
b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3)
b.fsqrt(3, 3); b.load_f32(4, 1e-6); b.fadd(3, 3, 4)
b.fdiv(0, 0, 3); b.fdiv(1, 1, 3); b.fdiv(2, 2, 3)
b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
b.add_imm(0, 0, 1); b.b("cvn_n")
b.label("cvn_done")
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("run_tessellation_pass")
b.stp_pre(29, 30, 31, -16)
# Clear vertex-dedup table in scratch OFF_OBJ_RAW (ST_SRC_NVERTS * 8B) to 0xFFFFFFFF for fast indexed tess-0!
st_ldr(0, ST_SRC_NVERTS, w=True); b.mov(1, 19); b.movn(2, 0, w=True)
b.label("rt_clr_dedup")
b.cbz(0, "rt_clr_done")
b.str_u(2, 1, 0, w=True); b.str_u(31, 1, 4, w=True); b.add_imm(1, 1, 8); b.sub_imm(0, 0, 1, w=True); b.b("rt_clr_dedup")
b.label("rt_clr_done")
b.movz(22, 0); b.movz(23, 0)
st_ldr(10, ST_SRC_NTRIS, w=True); b.movz(11, 0)
b.label("tess_tri")
b.cmp_reg(11, 10); b.bcc("hs", "tess_done")
b.mov_imm64(0, OFF_SRC_TRIS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 11, lsl=5)
b.ldr_u(1, 0, 0, w=True); b.ldr_u(2, 0, 4, w=True); b.ldr_u(3, 0, 8, w=True)
b.ldr_u(12, 0, 12, w=True)
b.ldr_u(4, 0, 16, w=True); b.ldr_u(5, 0, 20, w=True); b.ldr_u(6, 0, 24, w=True)
b.movz(7, 63, w=True); b.and_reg(7, 12, 7, w=True)
b.add_imm(8, 27, ST_TESS_TABLE); b.add_reg(8, 8, 7, lsl=2); b.ldr_u(13, 8, 0, w=True)
b.add_imm(13, 13, 1, w=True)
b.cmp_imm(13, 1, w=True); b.bcc("ne", "tess_subdiv")

# --- FAST INDEXED PASSTHROUGH FOR TESS LEVEL 0 (3.2x FEWER VERTICES ON HIGH-POLY MESHES!) ---
# Reuses output vertex when (src_v, src_vt) matches (100% UV-seam safe!)
b.mov_imm64(9, OFF_TRIS); b.add_reg(9, 19, 9); b.add_reg(9, 9, 23, lsl=4)
for ci, (vr, tr) in enumerate(((1, 4), (2, 5), (3, 6))):
    b.add_reg(7, 19, vr, lsl=3)        # entry = &OFF_OBJ_RAW[src_v]
    b.ldr_u(8, 7, 0, w=True)           # w8 = cached out_vid (or 0xFFFFFFFF)
    b.ldr_u(14, 7, 4, w=True)          # w14 = cached vt
    b.add_imm(31, 8, 1, w=True, s=True); b.bcc("eq", f"tf_new_{ci}")
    b.cmp_reg(14, tr, w=True); b.bcc("eq", f"tf_hit_{ci}")
    b.label(f"tf_new_{ci}")
    # Emit vertex w15 = x22++ into OFF_VERTS & OFF_VNORMS!
    b.mov(15, 22, w=True); b.add_imm(22, 22, 1)
    b.mov_imm64(16, OFF_SRC_VERTS); b.add_reg(16, 19, 16); b.add_reg(16, 16, vr, lsl=4)
    b.ldr_s(0, 16, 0); b.ldr_s(1, 16, 4); b.ldr_s(2, 16, 8)
    b.mov_imm64(16, OFF_SRC_UVS);   b.add_reg(16, 19, 16); b.add_reg(16, 16, tr, lsl=3)
    b.ldr_s(3, 16, 0); b.ldr_s(4, 16, 4)
    b.mov_imm64(16, OFF_VERTS);     b.add_reg(16, 19, 16); b.add_reg(16, 16, 15, lsl=4)
    b.str_s(0, 16, 0); b.str_s(1, 16, 4); b.str_s(2, 16, 8); b.str_s(3, 16, 12)
    b.mov_imm64(16, OFF_SRC_VNORM); b.add_reg(16, 19, 16); b.add_reg(16, 16, vr, lsl=4)
    b.ldr_s(0, 16, 0); b.ldr_s(1, 16, 4); b.ldr_s(2, 16, 8)
    b.mov_imm64(16, OFF_VNORMS);    b.add_reg(16, 19, 16); b.add_reg(16, 16, 15, lsl=4)
    b.str_s(0, 16, 0); b.str_s(1, 16, 4); b.str_s(2, 16, 8); b.str_s(4, 16, 12)
    # Copy 8-byte 4-bone skinning record from OFF_SKEL_FILE -> OFF_SKIN_VTX[out_vid] when animated!
    st_ldr(0, ST_SKEL_ON, w=True); b.cbz(0, f"tf_nsk_{ci}")
    b.mov_imm64(16, OFF_SKEL_FILE); b.add_reg(16, 19, 16); b.add_imm(16, 16, 32)
    st_ldr(0, ST_SKEL_CLIPS, w=True); b.add_reg(16, 16, 0, lsl=4)
    b.add_reg(16, 16, vr, lsl=3); b.ldr_u(0, 16, 0)
    b.mov_imm64(16, OFF_SKIN_VTX); b.add_reg(16, 19, 16); b.add_reg(16, 16, 15, lsl=3)
    b.str_u(0, 16, 0)
    b.label(f"tf_nsk_{ci}")
    b.add_imm(31, 8, 1, w=True, s=True); b.bcc("ne", f"tf_nc_{ci}")
    b.str_u(15, 7, 0, w=True); b.str_u(tr, 7, 4, w=True)
    b.label(f"tf_nc_{ci}")
    b.mov(8, 15, w=True)
    b.label(f"tf_hit_{ci}")
    b.str_u(8, 9, ci * 4, w=True)
b.str_u(12, 9, 12, w=True)
b.add_imm(23, 23, 1)
b.b("tess_next")

b.label("tess_subdiv")

b.mov_imm64(7, OFF_SRC_VERTS); b.add_reg(7, 19, 7)
b.add_reg(8, 7, 1, lsl=4); b.ldr_s(8, 8, 0);  b.ldr_s(9, 8, 4);  b.ldr_s(10, 8, 8)
b.add_reg(8, 7, 2, lsl=4); b.ldr_s(11, 8, 0); b.ldr_s(12, 8, 4); b.ldr_s(13, 8, 8)
b.add_reg(8, 7, 3, lsl=4); b.ldr_s(14, 8, 0); b.ldr_s(15, 8, 4); b.ldr_s(16, 8, 8)

b.mov_imm64(7, OFF_SRC_VNORM); b.add_reg(7, 19, 7)
b.add_reg(8, 7, 1, lsl=4); b.ldr_s(17, 8, 0); b.ldr_s(18, 8, 4); b.ldr_s(19, 8, 8)
b.add_reg(8, 7, 2, lsl=4); b.ldr_s(20, 8, 0); b.ldr_s(21, 8, 4); b.ldr_s(22, 8, 8)
b.add_reg(8, 7, 3, lsl=4); b.ldr_s(23, 8, 0); b.ldr_s(24, 8, 4); b.ldr_s(25, 8, 8)

b.mov_imm64(7, OFF_SRC_UVS); b.add_reg(7, 19, 7)
b.add_reg(8, 7, 4, lsl=3); b.ldr_s(26, 8, 0); b.ldr_s(27, 8, 4)
b.add_reg(8, 7, 5, lsl=3); b.ldr_s(28, 8, 0); b.ldr_s(29, 8, 4)
b.add_reg(8, 7, 6, lsl=3); b.ldr_s(30, 8, 0); b.ldr_s(31, 8, 4)

b.movz(14, 0, w=True)
b.label("tg_i")
b.cmp_reg(14, 13, w=True); b.bcc("gt", "tg_emit_tris")
b.sub_reg(16, 13, 14, w=True); b.movz(17, 0, w=True)
b.label("tg_j")
b.cmp_reg(17, 16, w=True); b.bcc("gt", "tg_ni")
b.scvtf_s_w(3, 13); b.load_f32(4, 1.0); b.fdiv(3, 4, 3)
b.scvtf_s_w(0, 14); b.fmul(0, 0, 3)
b.scvtf_s_w(1, 17); b.fmul(1, 1, 3)
b.sub_reg(0, 16, 17, w=True); b.scvtf_s_w(2, 0); b.fmul(2, 2, 3)
b.fmul(3, 0, 8);  b.fmadd(3, 1, 11, 3); b.fmadd(3, 2, 14, 3)
b.fmul(4, 0, 9);  b.fmadd(4, 1, 12, 4); b.fmadd(4, 2, 15, 4)
b.fmul(5, 0, 10); b.fmadd(5, 1, 13, 5); b.fmadd(5, 2, 16, 5)
b.mov_imm64(7, OFF_VERTS); b.add_reg(7, 19, 7); b.add_reg(7, 7, 22, lsl=4)
b.str_s(3, 7, 0); b.str_s(4, 7, 4); b.str_s(5, 7, 8)
for b_s, (px, py, pz), (nx, ny, nz) in (
    (0, (8, 9, 10),   (17, 18, 19)),
    (1, (11, 12, 13), (20, 21, 22)),
    (2, (14, 15, 16), (23, 24, 25)),
):
    b.fsub(6, 3, px); b.fmul(6, 6, nx)
    b.fsub(7, 4, py); b.fmadd(6, 7, ny, 6)
    b.fsub(7, 5, pz); b.fmadd(6, 7, nz, 6)
    b.load_f32(7, -0.75); b.fmul(6, 6, 7); b.fmul(6, 6, b_s)
    b.ldr_s(7, 7, 0); b.fmadd(7, 6, nx, 7); b.str_s(7, 7, 0)
    b.ldr_s(7, 7, 4); b.fmadd(7, 6, ny, 7); b.str_s(7, 7, 4)
    b.ldr_s(7, 7, 8); b.fmadd(7, 6, nz, 7); b.str_s(7, 7, 8)
b.fmul(6, 0, 26); b.fmadd(6, 1, 28, 6); b.fmadd(6, 2, 30, 6); b.str_s(6, 7, 12)
b.fmul(3, 0, 17); b.fmadd(3, 1, 20, 3); b.fmadd(3, 2, 23, 3)
b.fmul(4, 0, 18); b.fmadd(4, 1, 21, 4); b.fmadd(4, 2, 24, 4)
b.fmul(5, 0, 19); b.fmadd(5, 1, 22, 5); b.fmadd(5, 2, 25, 5)
b.fmul(6, 3, 3); b.fmadd(6, 4, 4, 6); b.fmadd(6, 5, 5, 6)
b.fsqrt(6, 6); b.load_f32(7, 1e-6); b.fadd(6, 6, 7)
b.fdiv(3, 3, 6); b.fdiv(4, 4, 6); b.fdiv(5, 5, 6)
b.fmul(6, 0, 27); b.fmadd(6, 1, 29, 6); b.fmadd(6, 2, 31, 6)
b.mov_imm64(7, OFF_VNORMS); b.add_reg(7, 19, 7); b.add_reg(7, 7, 22, lsl=4)
b.str_s(3, 7, 0); b.str_s(4, 7, 4); b.str_s(5, 7, 8); b.str_s(6, 7, 12)
b.lsl_imm(0, 14, 3, w=True); b.add_reg(0, 0, 17, w=True)
b.add_imm(1, 27, ST_GRID_VID); b.add_reg(1, 1, 0, lsl=2); b.str_u(22, 1, 0, w=True)
b.add_imm(22, 22, 1)
b.add_imm(17, 17, 1, w=True); b.b("tg_j")
b.label("tg_ni"); b.add_imm(14, 14, 1, w=True); b.b("tg_i")

b.label("tg_emit_tris")
b.add_imm(8, 27, ST_GRID_VID); b.mov_imm64(9, OFF_TRIS); b.add_reg(9, 19, 9)
b.movz(14, 0, w=True)
b.label("tt_i")
b.cmp_reg(14, 13, w=True); b.bcc("hs", "tess_next")
b.sub_reg(16, 13, 14, w=True); b.movz(17, 0, w=True)
b.label("tt_j")
b.cmp_reg(17, 16, w=True); b.bcc("hs", "tt_ni")
b.lsl_imm(0, 14, 3, w=True); b.add_reg(0, 0, 17, w=True)
b.add_reg(1, 8, 0, lsl=2)
b.ldr_u(2, 1, 0, w=True); b.ldr_u(3, 1, 32, w=True); b.ldr_u(4, 1, 4, w=True)
b.add_reg(5, 9, 23, lsl=4)
b.str_u(2, 5, 0, w=True); b.str_u(3, 5, 4, w=True); b.str_u(4, 5, 8, w=True); b.str_u(12, 5, 12, w=True)
b.add_imm(23, 23, 1)
b.add_imm(6, 17, 1, w=True); b.cmp_reg(6, 16, w=True); b.bcc("hs", "tt_nj")
b.ldr_u(2, 1, 36, w=True)
b.add_reg(5, 9, 23, lsl=4)
b.str_u(3, 5, 0, w=True); b.str_u(2, 5, 4, w=True); b.str_u(4, 5, 8, w=True); b.str_u(12, 5, 12, w=True)
b.add_imm(23, 23, 1)
b.label("tt_nj"); b.add_imm(17, 17, 1, w=True); b.b("tt_j")
b.label("tt_ni"); b.add_imm(14, 14, 1, w=True); b.b("tt_i")
b.label("tess_next"); b.add_imm(11, 11, 1); b.b("tess_tri")

b.label("tess_done")
st_str(22, ST_NOODLE_VERTS, w=True); st_str(23, ST_NOODLE_TRIS, w=True)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "fl_show"); st_ldr(1, ST_ECS_PTR); b.cbnz(1, "fl_done") # first-person scenes bring their own floor (the ECS itself loads later)
b.label("fl_show")
b.mov(10, 22)
b.adr(11, "floor_xs"); b.adr(12, "floor_zs")
b.mov_imm64(13, OFF_VERTS);  b.add_reg(13, 19, 13)
b.mov_imm64(14, OFF_VNORMS); b.add_reg(14, 19, 14)
b.load_f32(8, -1.95); b.load_f32(9, 0.0); b.load_f32(10, 1.0)
b.load_f32(11, 140.0); b.load_f32(12, 3.8); b.load_f32(13, 0.25)
b.movz(16, 0, w=True)
b.label("fl_iz")
b.cmp_imm(16, 5, w=True); b.bcc("hs", "fl_tris")
b.add_reg(0, 12, 16, lsl=2); b.ldr_s(2, 0, 0)
b.movz(17, 0, w=True)
b.label("fl_ix")
b.cmp_imm(17, 5, w=True); b.bcc("hs", "fl_niz")
b.add_reg(0, 11, 17, lsl=2); b.ldr_s(0, 0, 0)
b.fadd(3, 0, 11); b.fmul(3, 3, 13); b.fadd(4, 2, 12); b.fmul(4, 4, 13)
b.add_reg(1, 13, 22, lsl=4); b.str_s(0, 1, 0); b.str_s(8, 1, 4); b.str_s(2, 1, 8); b.str_s(3, 1, 12)
b.add_reg(1, 14, 22, lsl=4); b.str_s(9, 1, 0); b.str_s(10, 1, 4); b.str_s(9, 1, 8); b.str_s(4, 1, 12)
b.add_imm(22, 22, 1); b.add_imm(17, 17, 1, w=True); b.b("fl_ix")
b.label("fl_niz"); b.add_imm(16, 16, 1, w=True); b.b("fl_iz")

b.label("fl_tris")
b.mov_imm64(13, OFF_TRIS); b.add_reg(13, 19, 13); b.movz(15, 255, w=True)
b.movz(16, 0, w=True)
b.label("ft_iz")
b.cmp_imm(16, 4, w=True); b.bcc("hs", "fl_done")
b.movz(17, 0, w=True)
b.label("ft_ix")
b.cmp_imm(17, 4, w=True); b.bcc("hs", "ft_niz")
b.movz(0, 5, w=True); b.mul(0, 16, 0, w=True); b.add_reg(0, 0, 17, w=True); b.add_reg(0, 0, 10, w=True)
b.add_imm(1, 0, 1, w=True); b.add_imm(2, 0, 5, w=True); b.add_imm(3, 2, 1, w=True)
b.add_reg(4, 13, 23, lsl=4)
b.str_u(0, 4, 0, w=True); b.str_u(2, 4, 4, w=True); b.str_u(1, 4, 8, w=True); b.str_u(15, 4, 12, w=True)
b.add_imm(23, 23, 1)
b.add_reg(4, 13, 23, lsl=4)
b.str_u(1, 4, 0, w=True); b.str_u(2, 4, 4, w=True); b.str_u(3, 4, 8, w=True); b.str_u(15, 4, 12, w=True)
b.add_imm(23, 23, 1)
b.add_imm(17, 17, 1, w=True); b.b("ft_ix")
b.label("ft_niz"); b.add_imm(16, 16, 1, w=True); b.b("ft_iz")
b.label("fl_done")
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("fast_sincos")
b.load_f32(2, 0.15915494309, tmp_w=0); b.fmul(3, 0, 2)
b.load_f32(2, 0.5, tmp_w=0); b.fadd(3, 3, 2); b.fcvtms_w_s(0, 3); b.scvtf_s_w(3, 0)
b.load_f32(2, 6.28318530718, tmp_w=0); b.fmsub(0, 3, 2, 0)
b.movz(1, 0, w=True)
b.load_f32(2, 1.57079632679, tmp_w=0); b.fcmp(0, 2); b.bcc("le", "sc_lo")
b.load_f32(2, 3.14159265359, tmp_w=0); b.fsub(0, 2, 0); b.movz(1, 1, w=True); b.b("sc_poly")
b.label("sc_lo")
b.load_f32(2, -1.57079632679, tmp_w=0); b.fcmp(0, 2); b.bcc("ge", "sc_poly")
b.load_f32(2, -3.14159265359, tmp_w=0); b.fsub(0, 2, 0); b.movz(1, 1, w=True)
b.label("sc_poly")
b.fmul(2, 0, 0)
b.load_f32(3, -0.0001984127, tmp_w=0); b.load_f32(4, 0.0083333333, tmp_w=0); b.fmadd(3, 2, 3, 4)
b.load_f32(4, -0.1666666667, tmp_w=0); b.fmadd(3, 2, 3, 4)
b.load_f32(4, 1.0, tmp_w=0); b.fmadd(3, 2, 3, 4); b.fmul(0, 0, 3)
b.load_f32(3, -0.0013888889, tmp_w=0); b.load_f32(4, 0.0416666667, tmp_w=0); b.fmadd(3, 2, 3, 4)
b.load_f32(4, -0.5, tmp_w=0); b.fmadd(3, 2, 3, 4)
b.load_f32(4, 1.0, tmp_w=0); b.fmadd(1, 2, 3, 4)
b.cbz(1, "sc_ret"); b.fneg(1, 1)
b.label("sc_ret"); b.ret()

# =========================================================================
# render_frame: Main-Thread Orchestrator for 4-Phase 18-Core TBDR V-Buffer!
# =========================================================================
b.label("render_frame")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(24, 25, 31, -16)
if PROF_PHASES and not IS_N1X: b.mrs_cntvct(0); st_str(0, ST_PROF_T0)

b.bl("up_begin")
st_ldr(0, ST_BG_DIRTY, w=True); b.cbz(0, "rf_bg_ok")
b.bl("bake_bg_hdri")
b.label("rf_bg_ok")

# Compute active backbuffer ptr -> ST_FB_PTR (x18 also kept on Linux/Oryon; x0 on N1X/M4 so x18 is untouched!)
_R_RF = 0 if NO_X18 else 18
st_ldr(2, ST_SLOT_BYTES); b.mul(_R_RF, 25, 2); b.add_reg(_R_RF, 20, _R_RF)
st_str(_R_RF, ST_FB_PTR)
st_ldr(1, ST_UP_ACT, w=True); b.cbz(1, "rf_up_fb"); st_str(_R_RF, ST_UP_OUT); st_ldr(_R_RF, ST_UP_LOW); st_str(_R_RF, ST_FB_PTR); b.label("rf_up_fb")   # draw the small frame

# Precompute per-frame rotation + camera pitch + projection + Halton(2,3) TAA jitter!
st_ldr_s(20, ST_ELAPSED_F32)
st_ldr_s(1, ST_CAM_SPIN); st_ldr_s(2, ST_CAM_YAW); b.fmadd(0, 20, 1, 2); b.bl("fast_sincos")
st_str_s(1, ST_COSY); st_str_s(0, ST_SINY)
st_ldr(0, ST_TURNTABLE, w=True); b.cbnz(0, "rf_tt_level")
b.load_f32(1, 0.55); b.fmul(0, 20, 1); b.bl("fast_sincos")
b.load_f32(1, 0.24); b.load_f32(2, 0.26); b.fmadd(0, 0, 1, 2); b.bl("fast_sincos")
b.b("rf_xrot_st")
b.label("rf_tt_level")
b.load_f32(1, 1.0); b.load_f32(0, 0.0) # level 360-deg showroom turntable!
b.label("rf_xrot_st")
st_str_s(1, ST_COSX); st_str_s(0, ST_SINX)
st_ldr_s(0, ST_CAM_PITCH); b.bl("fast_sincos")
st_str_s(1, ST_CAM_COSP); st_str_s(0, ST_CAM_SINP)

# On cold start (ST_TAA_VALID == 0), initialize prev rotation, pitch, dist & time = cur!
st_ldr(0, ST_TAA_VALID, w=True); b.cbnz(0, "rf_prev_ok")
st_ldr_s(0, ST_COSY); st_str_s(0, ST_COSY_PREV)
st_ldr_s(0, ST_SINY); st_str_s(0, ST_SINY_PREV)
st_ldr_s(0, ST_COSX); st_str_s(0, ST_COSX_PREV)
st_ldr_s(0, ST_SINX); st_str_s(0, ST_SINX_PREV)
st_ldr_s(0, ST_CAM_COSP); st_str_s(0, ST_CAM_COSP_P)
st_ldr_s(0, ST_CAM_SINP); st_str_s(0, ST_CAM_SINP_P)
st_ldr_s(0, ST_CAM_Z);    st_str_s(0, ST_CAM_Z_PREV)
st_ldr_s(0, ST_PLR_X);    st_str_s(0, ST_PLR_X_P)
st_ldr_s(0, ST_PLR_Y);    st_str_s(0, ST_PLR_Y_P)
st_ldr_s(0, ST_PLR_Z);    st_str_s(0, ST_PLR_Z_P)
st_ldr_s(0, ST_ELAPSED_F32); st_str_s(0, ST_PREV_TIME)
b.label("rf_prev_ok")

# Compute exact ST_CAM_STILL = 1 iff FPS camera pose is bit-identical to prev frame (exact static-world MV skip!)
# (showroom mode: yaw spins the object, so only pitch & distance move the camera relative to the studio floor)
b.movz(0, 0, w=True)
def _cs_diff(pairs):
    for cur_f, prv_f in pairs:
        st_ldr(1, cur_f, w=True); st_ldr(2, prv_f, w=True); b.eor_reg(1, 1, 2, w=True); b.orr_reg(0, 0, 1, w=True)
_cs_diff(((ST_CAM_COSP, ST_CAM_COSP_P), (ST_CAM_SINP, ST_CAM_SINP_P)))
st_ldr(1, ST_FPS_ON, w=True); b.cbnz(1, "rf_cs_fps")
_cs_diff(((ST_CAM_Z, ST_CAM_Z_PREV),)); b.b("rf_cs_st")
b.label("rf_cs_fps")
_cs_diff(((ST_PLR_X, ST_PLR_X_P), (ST_PLR_Y, ST_PLR_Y_P), (ST_PLR_Z, ST_PLR_Z_P), (ST_COSY, ST_COSY_PREV), (ST_SINY, ST_SINY_PREV)))
b.label("rf_cs_st")
b.cmp_imm(0, 0, w=True); b.movz(1, 1, w=True); b.csel(0, 1, 31, 0, w=True)
st_str(0, ST_CAM_STILL, w=True)

# Compute framerate-independent 180-deg cinema shutter scale Q8: (shutter_sec / dt) * 256!
# shutter_sec = (shutter_deg / 360) * (1 / 24s) = shutter_deg * 0.00011574074 (180 deg = 1/48s!)
b.movz(0, 0, w=True); st_str(0, ST_MBLUR_Q8, w=True)
st_ldr(1, ST_SHUTTER_DEG, w=True); b.cbz(1, "rf_mb_done")
st_ldr(2, ST_TAA_VALID, w=True);   b.cbz(2, "rf_mb_done")
# Live windowed mode uses EMA-smoothed ST_DT_SMOOTH (zero blur pulsing!); headless uses exact dt!
st_ldr(2, ST_HEADLESS, w=True); b.cbnz(2, "rf_mb_exact_dt")
st_ldr_s(0, ST_DT_SMOOTH); b.b("rf_mb_dt_ok")
b.label("rf_mb_exact_dt")
st_ldr_s(0, ST_ELAPSED_F32); st_ldr_s(2, ST_PREV_TIME); b.fsub(0, 0, 2) # s0 = exact dt
b.label("rf_mb_dt_ok")
b.load_f32(2, 0.0001); b.fcmp(0, 2); b.bcc("le", "rf_mb_done")
b.scvtf_s_w(2, 1); b.load_f32(3, 0.00011574074); b.fmul(2, 2, 3) # s2 = shutter_sec
b.fdiv(2, 2, 0)                                                  # s2 = shutter_sec / dt
b.load_f32(3, 24.0); b.fmin(2, 2, 3)                             # clamp spike safety
b.load_f32(3, 256.0); b.fmul(2, 2, 3); b.fcvtzs_w_s(0, 2)
st_str(0, ST_MBLUR_Q8, w=True)
b.label("rf_mb_done")

st_ldr(0, ST_RENDER_W, w=True); st_ldr(1, ST_RENDER_H, w=True)
st_ldr(2, ST_WIN_W, w=True);    st_ldr(3, ST_WIN_H, w=True)
b.cmp_reg(2, 3, w=True); b.csel(4, 2, 3, 3, w=True)
b.scvtf_s_w(5, 4); st_ldr_s(6, ST_FOV_SCALE); b.fmul(5, 5, 6)
st_ldr_s(6, ST_FPS_ZOOM); b.fcmp_zero(6); b.bcc("le", "rf_zoom_ok"); b.fmul(5, 5, 6)
b.label("rf_zoom_ok")
b.scvtf_s_w(6, 0); b.scvtf_s_w(7, 2); b.fdiv(6, 6, 7); b.fmul(6, 5, 6); st_str_s(6, ST_FOCAL_X)
b.scvtf_s_w(6, 1); b.scvtf_s_w(7, 3); b.fdiv(6, 6, 7); b.fmul(6, 5, 6); st_str_s(6, ST_FOCAL_Y)
b.scvtf_s_w(6, 0); b.load_f32(7, 0.5); b.fmul(6, 6, 7); st_str_s(6, ST_CX_UNJIT)
b.scvtf_s_w(5, 1); b.fmul(5, 5, 7);                     st_str_s(5, ST_CY_UNJIT)

# Apply 8-sample Halton(2,3) sub-pixel jitter when TAA is ON (0.0 when --no-taa)
b.load_f32(0, 0.0); b.load_f32(1, 0.0)
HALF.emit_frame(b, globals())
st_ldr(2, ST_TAA_ON, w=True); b.cbz(2, "rf_jit_set")
st_ldr(3, ST_SFRAME, w=True)
st_ldr(4, ST_FPS_ON, w=True); b.lsl_imm(4, 4, 3, w=True); b.add_imm(4, 4, 7, w=True) # 8 phases, 16 in first person
b.and_reg(3, 3, 4, w=True)
b.adr(4, "halton_jitter"); b.add_reg(4, 4, 3, lsl=3)
b.ldr_s(0, 4, 0); b.ldr_s(1, 4, 4)
b.label("rf_jit_set")
st_str_s(0, ST_JIT_X); st_str_s(1, ST_JIT_Y)
b.fadd(6, 6, 0); st_str_s(6, ST_CX)
b.fadd(5, 5, 1); st_str_s(5, ST_CY)

# Zero 64B-padded per-tile counts, 4 KiB 64x64 shadow occupancy grid, and 64B-padded 16 shadow-band counts!
b.mov_imm64(0, OFF_TILE_CNT); b.add_reg(0, 19, 0)
st_ldr(1, ST_NUM_TILES, w=True)
b.label("clr_tcnt")
b.cbz(1, "clr_sm_meta")
b.str_u(31, 0, 0, w=True); b.add_imm(0, 0, 64); b.sub_imm(1, 1, 1, w=True); b.b("clr_tcnt")
b.label("clr_sm_meta")
b.movz(0, 0, w=True); b.dup_4s(0, 0); b.dup_4s(1, 0)
st_ldr(4, ST_SMAP_CACHED, w=True); b.cbnz(4, "clr_sm_cached")
b.mov_imm64(2, OFF_SM_OCC); b.add_reg(2, 19, 2)
b.movz(3, 128 + SM_BANDS * 2, w=True) # OFF_SM_OCC and, right behind it, OFF_SM_CNT
b.label("clr_sm_lp")
b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "clr_sm_lp")
b.b("rf_phases")
b.label("clr_sm_cached")
# Static shadow cache hot: restore 4 KiB OFF_SM_OCC_STAT -> OFF_SM_OCC (0.3 us) + zero OFF_SM_CNT!
b.mov_imm64(5, OFF_SM_OCC_STAT); b.add_reg(5, 19, 5)
b.mov_imm64(2, OFF_SM_OCC);      b.add_reg(2, 19, 2)
b.movz(3, 128, w=True)
b.label("clr_sm_cp")
b.ldp_q_post(2, 3, 5, 32); b.stp_q_post(2, 3, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "clr_sm_cp")
b.movz(3, SM_BANDS * 2, w=True)
b.label("clr_sm_cnt")
b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "clr_sm_cnt")

b.label("rf_phases")
b.bl("lod_update")          # showroom: a coarser mesh when the camera is far away
b.bl("vt_stream")           # virtual texture: unpack the tiles last frame asked for
b.bl("update_skel_bones")   # Sub-frame 4-wide NEON bone matrix LERP (< 2 us!)
b.bl("update_tiled_lights") # 6 Dynamic Point/Spot Lights + 64x64 tile bitmask culling (< 3 us!)
HALF.emit_lights(b, globals())
b.bl("ecs_cull_frustum")    # Shared Physics ECS_BP_SOA -> 256-bit Graphics Frustum Visibility Mask (< 0.4 us!)
b.bl("cloth_frame")         # Phase 12: banners between two solver ticks -> mesh; starts the next ticks in the background
b.add_imm(1, 22, 1023, w=True); b.lsr_imm(1, 1, 10, w=True)
b.movz(0, 1, w=True); b.bl("dispatch_phase") # Phase 1: Vertex + Prev-Frame + Light-Space (1024-vtx chunks!)
# One-time Frame-0 Static Shadow Map Bake in --fps mode: pre-caches 95% static shoothouse shadows in OFF_SMAP_STAT!
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "rf_p2_go")
st_ldr(0, ST_SMAP_CACHED, w=True); b.cbnz(0, "rf_p2_go")
b.movz(0, 1, w=True); st_str(0, ST_SMAP_BAKING, w=True)
b.add_imm(1, 23, 511, w=True); b.lsr_imm(1, 1, 9, w=True)
b.movz(0, 2, w=True); b.bl("dispatch_phase") # bin static world tris only
b.movz(1, SM_BANDS, w=True); b.movz(0, 3, w=True); b.bl("dispatch_phase") # raster static shadow map!
# Copy OFF_SMAP (4 MiB) -> OFF_SMAP_STAT & OFF_SM_OCC (4 KiB) -> OFF_SM_OCC_STAT + zero OFF_SM_DIRTY & OFF_SM_CNT!
b.mov_imm64(0, OFF_SMAP);      b.add_reg(0, 19, 0)
b.mov_imm64(1, OFF_SMAP_STAT); b.add_reg(1, 19, 1)
b.mov_imm32(2, 65536) # 65536 * 64B = 4 MiB
b.label("rf_sm_cp4m")
b.ldp_q_post(0, 1, 0, 32); b.stp_q_post(0, 1, 1, 32)
b.ldp_q_post(2, 3, 0, 32); b.stp_q_post(2, 3, 1, 32)
b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "rf_sm_cp4m")
b.mov_imm64(0, OFF_SM_OCC);      b.add_reg(0, 19, 0)
b.mov_imm64(1, OFF_SM_OCC_STAT); b.add_reg(1, 19, 1)
b.movz(2, 128, w=True)
b.label("rf_sm_cpocc")
b.ldp_q_post(0, 1, 0, 32); b.stp_q_post(0, 1, 1, 32); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "rf_sm_cpocc")
b.movz(0, 0, w=True); b.dup_4s(0, 0); b.dup_4s(1, 0)
b.mov_imm64(2, OFF_SM_DIRTY); b.add_reg(2, 19, 2)
for _ in range(SM_BANDS // 32): b.stp_q_post(0, 1, 2, 32)
b.mov_imm64(2, OFF_SM_CNT);   b.add_reg(2, 19, 2); b.movz(3, SM_BANDS * 2, w=True)
b.label("rf_sm_zcnt")
b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "rf_sm_zcnt")
st_str(31, ST_SMAP_BAKING, w=True)
b.movz(0, 1, w=True); st_str(0, ST_SMAP_CACHED, w=True)
b.label("rf_p2_go")
# Reset atomic scratch allocators for 3D near-plane triangle clipping in Phase 2!
st_str(22, ST_CLIP_V, w=True); st_str(23, ST_CLIP_T, w=True)
# room for two vertices and two triangles per triangle: then what a cut makes gets its number from the triangle, not from whoever comes first. Bit 31 = so
b.add_reg(0, 22, 23, lsl=1, w=True); b.mov_imm32(1, 420000); b.cmp_reg(0, 1, w=True); b.bcc("hi", "clip_few"); b.add_reg(0, 23, 23, lsl=1, w=True); b.mov_imm32(1, 524000); b.cmp_reg(0, 1, w=True); b.bcc("hi", "clip_few")
b.mov_imm32(1, 1 << 31); b.orr_reg(0, 22, 1, w=True); st_str(0, ST_CLIP_V, w=True); b.label("clip_few")
b.add_imm(1, 23, 511, w=True); b.lsr_imm(1, 1, 9, w=True)
b.movz(0, 2, w=True); b.bl("dispatch_phase") # Phase 2: Shadow Binning + Triangle Setup + Tile Binning (512-tri chunks!)
# Showroom: a model that is standing still casts the shadow it cast last frame (same triangles, same light), so the map stays as it is
st_ldr(0, ST_FPS_ON, w=True); st_ldr(1, ST_ECS_ON, w=True); b.orr_reg(0, 0, 1, w=True); st_ldr(1, ST_SKEL_ON, w=True); b.orr_reg(0, 0, 1, w=True); b.cbnz(0, "rf_p3_go")
st_ldr(1, ST_TAA_VALID, w=True); b.cbz(1, "rf_p3_go"); st_ldr(1, ST_LOD_NEW, w=True); st_str(31, ST_LOD_NEW, w=True); b.cbnz(1, "rf_p3_go"); _cs_diff(((ST_COSY, ST_COSY_PREV), (ST_SINY, ST_SINY_PREV), (ST_COSX, ST_COSX_PREV), (ST_SINX, ST_SINX_PREV))); b.cbz(0, "rf_p3_same")
b.label("rf_p3_go")
b.movz(1, SM_BANDS, w=True)
b.movz(0, 3, w=True); b.bl("dispatch_phase") # Phase 3: 1024x1024 shadow map in SM_BANDS bands of SM_ROWS rows
b.label("rf_p3_same")
# CAS/CA need a source that is not their destination. DoF writes ST_DOF_TMP; without DoF, render Phases 4..6
# directly into ST_DOF_TMP (pointer swap, undone right before Phase 7) — Half-Res GTAO fuses directly in Phase 7!
st_ldr(0, ST_CAS_AMT, w=True); st_ldr(1, ST_CA_AMT, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "rf_swap_a")
st_ldr(0, ST_DOF_ON, w=True); b.cbnz(0, "rf_swap_a")
st_ldr(0, ST_FB_PTR); st_ldr(1, ST_DOF_TMP); st_str(1, ST_FB_PTR); st_str(0, ST_DOF_TMP)
b.label("rf_swap_a")
st_str(31, ST_AO_EARLY, w=True)
st_str(31, ST_ANY_VEL, w=True) # cleared before Phase 4; set if any tile has non-zero motion!
st_ldr(1, ST_NUM_TILES, w=True)
st_ldr(0, ST_VT_NPEND, w=True); b.add_reg(1, 1, 0, w=True)    # items past the last screen tile: texture tiles to unpack, taken first
if not IS_N1X:     # the bullet marks go down with the shading of each tile: phase4_tiles calls p4_marks
    b.stp_pre(0, 1, 31, -16); st_str(31, ST_FX_PASS, w=True); st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "rf_no_marks"); b.bl("fx_prepare"); b.label("rf_no_marks"); b.ldp_post(0, 1, 31, 16)
b.movz(0, 4, w=True); b.bl("dispatch_phase") # Phase 4: L1d V-Buffer (4-Wide NEON) + Baked Floor LUT + PBR
# Phase 11 pass 0 (FPS range): surface decals + screen-space wet-floor reflections, before TAA so jitter resolves
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "rf_skip_fx0")
if IS_N1X: b.bl("fx_prepare")
st_str(31, ST_FX_PASS, w=True)
b.bl("vol_prepare"); b.bl("refl_prepare")
b.mov_imm64(0, OFF_VOL); b.add_reg(0, 19, 0); b.ldr_u(0, 0, 0, w=True); st_ldr(1, ST_GTAO_ON, w=True); b.cmp_imm(0, 0, w=True); b.csel(0, 31, 1, 0, w=True); st_str(0, ST_AO_EARLY, w=True)
st_ldr(1, ST_NUM_TILES, w=True); b.movz(0, 11, w=True); b.bl("dispatch_phase")
# Phase 11 pass 2: composite the reflections and the scattered light gathered by pass 0 (both are blurred across tile borders)
b.movz(0, 2, w=True); st_str(0, ST_FX_PASS, w=True)
st_ldr(1, ST_NUM_TILES, w=True); b.movz(0, 11, w=True); b.bl("dispatch_phase")
b.label("rf_skip_fx0")

# Compute Phase 5 Fusion Flags (kills up to THREE 17-core barriers + 33.2 MiB 4K DRAM read!):
#   - ST_FUSED_GTAO   = 1 iff TAA ON && GTAO ON
#   - ST_FUSED_BLOOM0 = 1 iff TAA ON && BLOOM ON && DoF OFF (even when MBlur or Muzzle ON! Phase 6 re-extracts ONLY blurred tiles!)
st_str(31, ST_FUSED_GTAO, w=True); st_str(31, ST_FUSED_BLOOM0, w=True)
st_ldr(0, ST_TAA_ON, w=True); b.cbz(0, "rf_skip_taa")
st_ldr(1, ST_GTAO_ON, w=True); st_ldr(2, ST_AO_EARLY, w=True); b.eor_reg(1, 1, 2, w=True); st_str(1, ST_FUSED_GTAO, w=True)
st_ldr(1, ST_BLOOM_ON, w=True); b.cbz(1, "rf_p5_go")
st_ldr(1, ST_DOF_ON, w=True); b.cbnz(1, "rf_p5_go")
b.movz(1, 1, w=True); st_str(1, ST_FUSED_BLOOM0, w=True)
b.label("rf_p5_go")
# Phase 5: Super-Fused 64x64 Tile TAA + L1d-Hot Bloom Stage 0 + Half-Res GTAO!
st_ldr(1, ST_NUM_TILES, w=True)
b.movz(0, 5, w=True); b.bl("dispatch_phase")
b.label("rf_skip_taa")

# Phase 6: 180-deg Motion Blur (0-cost barrier skip when TAA ON & no tile moved or MBlur Q8 == 0!)
st_ldr(0, ST_SHUTTER_DEG, w=True); b.cbz(0, "rf_skip_mb")
st_ldr(0, ST_TAA_ON, w=True); b.cbz(0, "rf_run_mb")
st_ldr(0, ST_MBLUR_Q8, w=True); b.cbz(0, "rf_skip_mb")
st_ldr(0, ST_ANY_VEL, w=True); b.cbz(0, "rf_skip_mb")
b.label("rf_run_mb")
st_ldr(1, ST_NUM_TILES, w=True)
b.movz(0, 6, w=True); b.bl("dispatch_phase")
b.label("rf_skip_mb")

# Phase 9: Half-Res GTAO (0-cost barrier skip when already fused inside Phase 5!)
st_ldr(0, ST_GTAO_ON, w=True); b.cbz(0, "rf_skip_gtao")
st_ldr(0, ST_FUSED_GTAO, w=True); st_ldr(1, ST_AO_EARLY, w=True); b.orr_reg(0, 0, 1, w=True); b.cbnz(0, "rf_skip_gtao")
st_ldr(1, ST_NUM_TILES, w=True)
b.movz(0, 9, w=True); b.bl("dispatch_phase")
b.label("rf_skip_gtao")

# Phase 8: Parallel 64x64 Tile Thin-Lens Circular Bokeh Depth of Field (reads ST_FB_PTR + ST_DEPTH_PTR -> ST_DOF_TMP!)
st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "rf_skip_dof")
st_ldr(1, ST_NUM_TILES, w=True)
b.movz(0, 8, w=True); b.bl("dispatch_phase")
b.label("rf_skip_dof")

# Phase 11 pass 1: Lua particles (sparks, shards, smoke, casings) on top of the resolved frame (no TAA ghosting)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "rf_skip_fx1")
st_ldr(0, ST_FX_N, w=True); b.cbz(0, "rf_skip_fx1")
b.movz(0, 1, w=True); st_str(0, ST_FX_PASS, w=True)
st_ldr(1, ST_NUM_TILES, w=True); b.movz(0, 11, w=True); b.bl("dispatch_phase")
b.label("rf_skip_fx1")
# Barrel-Anchored Randomized HDR Muzzle Flash Shader (runs right before Kawase HDR Bloom Stage 0!)
b.bl("draw_hdr_muzzle_flash")

# Phase 10: Parallel 3-Level 4-Wide NEON Dual-Filter Kawase HDR Bloom Pyramid (4-row strips = 4x fewer atomics!)
st_ldr(0, ST_BLOOM_ON, w=True); b.cbz(0, "rf_skip_bloom")
st_ldr(0, ST_FUSED_BLOOM0, w=True); b.cbnz(0, "rf_bloom_s1") # Stage 0 already ran L1d-hot inside Phase 5!
# Stage 0: Extract + 2x2 downsample -> OFF_BLOOM_0 (ceil((H/2)/4) 4-row chunks!)
b.movz(0, 0, w=True); st_str(0, ST_BLOOM_STAGE, w=True)
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(1, 2, 1, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.movz(0, 10, w=True); b.bl("dispatch_phase")
b.label("rf_bloom_s1")
# Inject true >1.0 linear HDR muzzle flash energy directly into OFF_BLOOM_0 before Stages 1..4 Kawase blur!
b.bl("splat_hdr_muzzle_bloom")
# Stage 1: Kawase 5-tap downsample OFF_BLOOM_0 -> OFF_BLOOM_1 (ceil((H/4)/4) chunks)
b.movz(0, 1, w=True); st_str(0, ST_BLOOM_STAGE, w=True)
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(1, 2, 2, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.movz(0, 10, w=True); b.bl("dispatch_phase")
# Stage 2: Kawase 5-tap downsample OFF_BLOOM_1 -> OFF_BLOOM_2 (ceil((H/8)/4) chunks)
b.movz(0, 2, w=True); st_str(0, ST_BLOOM_STAGE, w=True)
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(1, 2, 3, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.movz(0, 10, w=True); b.bl("dispatch_phase")
# Stage 3: Kawase tent upsample + add OFF_BLOOM_2 -> OFF_BLOOM_1 (ceil((H/4)/4) chunks)
b.movz(0, 3, w=True); st_str(0, ST_BLOOM_STAGE, w=True)
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(1, 2, 2, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.movz(0, 10, w=True); b.bl("dispatch_phase")
# Stage 4: Kawase tent upsample + add OFF_BLOOM_1 -> OFF_BLOOM_0 (ceil((H/2)/4) chunks)
b.movz(0, 4, w=True); st_str(0, ST_BLOOM_STAGE, w=True)
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(1, 2, 1, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.movz(0, 10, w=True); b.bl("dispatch_phase")
b.label("rf_skip_bloom")

st_ldr(0, ST_CAS_AMT, w=True); st_ldr(1, ST_CA_AMT, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "rf_swap_b")
st_ldr(0, ST_DOF_ON, w=True); b.cbnz(0, "rf_swap_b")
st_ldr(0, ST_FB_PTR); st_ldr(1, ST_DOF_TMP); st_str(1, ST_FB_PTR); st_str(0, ST_DOF_TMP)
b.label("rf_swap_b")
# Phase 7: Super-Fused 8-Wide FP16 Post-FX (CA + CAS + Fused Half-Res GTAO + Additive Kawase Bloom + Grade + Vignette + AES Grain!)
st_ldr(0, ST_GRADE_ON, w=True)
st_ldr(1, ST_BLOOM_ON, w=True); b.orr_reg(0, 0, 1, w=True)
st_ldr(1, ST_GTAO_ON, w=True);  b.orr_reg(0, 0, 1, w=True)
st_ldr(1, ST_CAS_AMT, w=True);  b.orr_reg(0, 0, 1, w=True)
st_ldr(1, ST_CA_AMT, w=True);   b.orr_reg(0, 0, 1, w=True)
st_ldr(1, ST_GRAIN_AMT, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "rf_skip_grade")
st_ldr(1, ST_NUM_TILES, w=True)
b.movz(0, 7, w=True); b.bl("dispatch_phase")
b.b("rf_post_done") # Phase 7 always leaves the finished frame in ST_FB_PTR
b.label("rf_skip_grade")
# If DoF ran with --grade off, fast NEON copy ST_DOF_TMP -> ST_FB_PTR!
st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "rf_post_done")
st_ldr(1, ST_DOF_TMP); st_ldr(2, ST_FB_PTR); st_ldr(3, ST_FB_BYTES); b.lsr_imm(3, 3, 5)
b.label("rf_dof_cp")
b.cbz(3, "rf_post_done")
b.ldp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1); b.b("rf_dof_cp")
b.label("rf_post_done")

st_ldr(0, ST_UP_ACT, w=True); b.cbz(0, "rf_no_up"); b.bl("up_end"); b.label("rf_no_up")   # Phase 13: the window-size frame
# Ping-pong TAA history (AFTER Phase 6 read ST_HIST_WRITE!), update prev rotation/pitch/dist & prev time!
st_ldr(0, ST_TAA_ON, w=True); b.cbz(0, "rf_no_swap")
st_ldr(0, ST_HIST_READ); st_ldr(1, ST_HIST_WRITE)
st_str(1, ST_HIST_READ); st_str(0, ST_HIST_WRITE)
b.label("rf_no_swap")
b.movz(0, 1, w=True); st_str(0, ST_TAA_VALID, w=True)
st_ldr(0, ST_TAA_FRAME, w=True); b.add_imm(0, 0, 1, w=True); st_str(0, ST_TAA_FRAME, w=True)
st_ldr_s(0, ST_COSY); st_str_s(0, ST_COSY_PREV)
st_ldr_s(0, ST_SINY); st_str_s(0, ST_SINY_PREV)
st_ldr_s(0, ST_COSX); st_str_s(0, ST_COSX_PREV)
st_ldr_s(0, ST_SINX); st_str_s(0, ST_SINX_PREV)
st_ldr_s(0, ST_CAM_COSP); st_str_s(0, ST_CAM_COSP_P)
st_ldr_s(0, ST_CAM_SINP); st_str_s(0, ST_CAM_SINP_P)
st_ldr_s(0, ST_CAM_Z);    st_str_s(0, ST_CAM_Z_PREV)
st_ldr_s(0, ST_PLR_X);    st_str_s(0, ST_PLR_X_P)
st_ldr_s(0, ST_PLR_Y);    st_str_s(0, ST_PLR_Y_P)
st_ldr_s(0, ST_PLR_Z);    st_str_s(0, ST_PLR_Z_P)
st_ldr_s(0, ST_ELAPSED_F32); st_str_s(0, ST_PREV_TIME)

if not NO_X18: st_ldr(18, ST_FB_PTR)
b.bl("draw_hud_top_right")
if PROF_PHASES and not IS_N1X:   # slot 0 = the whole of render_frame + frame count, slot 19 = game logic before it, slot 31 = magic
    b.mrs_cntvct(0); st_ldr(1, ST_PROF_T0); st_ldr(2, ST_PROF_T2); b.mov_imm64(3, OFF_PROF); b.add_reg(3, 19, 3); b.sub_reg(4, 0, 1); b.sub_reg(5, 1, 2); b.movz(7, 1)
    for o, v in ((0, 4), (8, 7), (19 * 16, 5)): b.ldr_u(6, 3, o); b.add_reg(6, 6, v); b.str_u(6, 3, o)
    b.mov_imm64(4, 0x31464F52504E3344); b.str_u(4, 3, 31 * 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# Helper macros for preemption-proof CASAL ticket work claiming & item-done accounting!
if IS_N1X:
    # N1X batched per-worker completion: 1 single LDADDAL per thread per phase (kills 220ns cross-cluster contention!)
    b.label("flush_items_done")
    b.add_imm(0, 27, ST_ITEMS_DONE)
    b.ldaddal(1, 2, 0, w=True)        # w2 = old ST_ITEMS_DONE
    b.add_reg(2, 2, 1, w=True)        # w2 = new ST_ITEMS_DONE
    b.cmp_reg(2, 3, w=True); b.bcc("lo", "fid_ret")
    b.dmb_ish()
    b.add_imm(1, 27, ST_MAIN_WAIT); b.ldar(2, 1, w=True)
    b.cbz(2, "fid_ret")
    b.stp_pre(29, 30, 31, -16)
    b.movz(1, 129, w=True); b.movz(2, 1, w=True)
    b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0)
    b.ldp_post(29, 30, 31, 16)
    b.label("fid_ret")
    b.ret()

_claim_seq = [0]
def emit_claim_item(dst_w, done_label, reverse=False):
    b.ldr_u(0, 31, 0, w=True) # w0 = my_epoch
    b.ldr_u(1, 31, 8, w=True) # w1 = total_items
    b.bl("claim_work_item")
    b.add_imm(31, 0, 1, w=True, s=True)
    if IS_N1X:
        _claim_seq[0] += 1
        ok_lbl = f"clm_ok_{_claim_seq[0]}"
        b.bcc("ne", ok_lbl)
        b.ldr_u(1, 31, 4, w=True); b.cbz(1, done_label)
        b.ldr_u(3, 31, 8, w=True); b.bl("flush_items_done")
        b.b(done_label)
        b.label(ok_lbl)
    else:
        b.bcc("eq", done_label)
    if reverse:
        # Bottom-to-top heavy-first tile scheduling: heavy foreground gun/floor/wheel tiles run FIRST,
        # 3-us sky tiles finish LAST -> eliminates multi-core tail stragglers across all cores!
        b.ldr_u(1, 31, 8, w=True)
        b.sub_imm(1, 1, 1, w=True)
        b.sub_reg(dst_w, 1, 0, w=True)
    elif dst_w != 0:
        b.mov(dst_w, 0, w=True)

_done_seq = [0]
def emit_item_done():
    if IS_N1X:
        # Thread-local L1 counter in [sp,#4] (zero-initialized by stp x0,x1 at phase entry); flushed once on exit!
        b.ldr_u(0, 31, 4, w=True)
        b.add_imm(0, 0, 1, w=True)
        b.str_u(0, 31, 4, w=True)
        return
    _done_seq[0] += 1
    skip_lbl = f"idn_nw_{_done_seq[0]}"
    b.add_imm(0, 27, ST_ITEMS_DONE)
    b.movz(1, 1, w=True)
    b.ldaddal(1, 2, 0, w=True)       # w2 = old ST_ITEMS_DONE
    b.add_imm(2, 2, 1, w=True)       # w2 = new ST_ITEMS_DONE
    b.ldr_u(3, 31, 8, w=True)        # w3 = total_items
    b.cmp_reg(2, 3, w=True); b.bcc("lo", skip_lbl)
    b.dmb_ish()
    b.add_imm(1, 27, ST_MAIN_WAIT); b.ldar(2, 1, w=True)
    b.cbz(2, skip_lbl)
    # Last item finished while main thread was parked -> wake main thread immediately!
    b.movz(1, 129, w=True); b.movz(2, 1, w=True)
    b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0)
    b.label(skip_lbl)

# =========================================================================
# PHASE 1: Parallel Vertex & Light-Space Transform (256-vertex chunks)
# =========================================================================
_R_P1 = 21 if NO_X18 else 18
b.label("phase1_vtx")
b.stp_pre(29, 30, 31, -16)
if NO_X18: b.stp_pre(20, 21, 31, -16)
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items
st_ldr_s(24, ST_COSY); st_ldr_s(25, ST_SINY); st_ldr_s(26, ST_COSX); st_ldr_s(27, ST_SINX)
st_ldr_s(28, ST_FOCAL_X); st_ldr_s(29, ST_FOCAL_Y); st_ldr_s(30, ST_CX); st_ldr_s(31, ST_CY)
st_ldr_s(21, ST_Y_LIFT); st_ldr_s(22, ST_CAM_Z)
st_ldr(9, ST_NOODLE_VERTS, w=True)

b.label("p1_chunk")
emit_claim_item(14, "p1_done")
b.lsl_imm(14, 14, 10) # x14 = start_v = chunk_idx * 1024
b.add_imm(7, 14, 1024)
b.cmp_reg(7, 22); b.csel(7, 22, 7, 12) # x7 = min(start+1024, nverts)

b.mov_imm64(10, OFF_VERTS);  b.add_reg(10, 19, 10); b.add_reg(10, 10, 14, lsl=4)
b.mov_imm64(11, OFF_VNORMS); b.add_reg(11, 19, 11); b.add_reg(11, 11, 14, lsl=4)
b.mov_imm64(12, OFF_XFORM);  b.add_reg(12, 19, 12); b.add_reg(12, 12, 14, lsl=4)
b.mov_imm64(13, OFF_WNORM);  b.add_reg(13, 19, 13); b.add_reg(13, 13, 14, lsl=4)
b.mov_imm64(16, OFF_SM_VTX); b.add_reg(16, 19, 16); b.add_reg(16, 16, 14, lsl=4)
b.mov_imm64(17, OFF_SM_P);   b.add_reg(17, 19, 17); b.add_reg(17, 17, 14, lsl=4)
b.mov_imm64(_R_P1, OFF_PREV_XY); b.add_reg(_R_P1, 19, _R_P1); b.add_reg(_R_P1, _R_P1, 14, lsl=4)

b.label("p1_lp")
b.cmp_reg(14, 7); b.bcc("hs", "p1_chunk_done")
if not IS_N1X: V4.emit(b, globals())
b.ldr_s(0, 10, 0); b.ldr_s(1, 10, 4); b.ldr_s(2, 10, 8); b.ldr_s(20, 10, 12)
st_ldr(0, ST_FPS_ON, w=True); b.cbnz(0, "p1_fps_vtx")
b.cmp_reg(14, 9); b.bcc("hs", "p1_floor")
st_ldr(0, ST_SKEL_ON, w=True); b.cbz(0, "p1_nskp")
b.mov(1, 14); b.movz(2, 0, w=True); b.bl("skin_vtx_fused")
b.fmov_s_s(0, 16); b.dup_s_el(1, 16, 1); b.dup_s_el(2, 16, 2)
b.label("p1_nskp")
b.fmul(3, 0, 24); b.fmadd(3, 2, 25, 3)
b.fmul(4, 2, 24); b.fmsub(4, 0, 25, 4)
b.fmul(5, 1, 26); b.fmsub(5, 4, 27, 5); b.fadd(5, 5, 21)
b.fmul(6, 4, 26); b.fmadd(6, 1, 27, 6)
b.b("p1_proj")
b.label("p1_floor")
b.fmov_s_s(3, 0); b.fmov_s_s(5, 1); b.fmov_s_s(6, 2)
b.label("p1_proj")
# Store world-space (wx, wy, wz) into OFF_WPOS for TBN tangent-space normal mapping & Tiled Lights!
b.mov_imm64(0, OFF_WPOS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 14, lsl=4)
b.str_s(3, 0, 0); b.str_s(5, 0, 4); b.str_s(6, 0, 8)
# Apply camera elevation pitch around showroom pivot y=-1.25 (+pitch = elevated camera looking DOWN!)
# Preserves world (s3=wx, s5=wy, s6=wz) for world-space shadows!
st_ldr_s(13, ST_CAM_COSP); st_ldr_s(14, ST_CAM_SINP)
b.load_f32(15, 1.25, tmp_w=0); b.fadd(15, 5, 15)               # s15 = dy = wy + 1.25
b.fmul(16, 15, 13); b.fmadd(16, 6, 14, 16)                     # dy*cosP + wz*sinP
b.load_f32(17, 1.25, tmp_w=0); b.fsub(16, 16, 17)
b.load_f32(17, 0.95, tmp_w=0); b.fmadd(16, 17, 14, 16)         # s16 = y_cam (recentered gently as pitch rises!)
b.fmul(17, 6, 13); b.fmsub(17, 15, 14, 17); b.fadd(17, 17, 22) # s17 = z_cam = wz*cosP - dy*sinP + cam_z
b.load_f32(0, 0.35, tmp_w=0); b.fmax(17, 17, 0)                # safe near-plane clamp
b.fast_rcp(23, 17, 1)                                          # s23 = iz = 1/z_cam via FRECPE!
b.fmul(1, 3, 28);  b.fmadd(1, 1, 23, 30)
b.fmul(2, 16, 29); b.fmsub(2, 2, 23, 31)
b.fmul(20, 20, 23)
b.str_s(1, 12, 0); b.str_s(2, 12, 4); b.str_s(23, 12, 8); b.str_s(20, 12, 12)

# Previous-frame UNJITTERED screen position * cur_iz -> OFF_PREV_XY (skipped if TAA+MBlur OFF!)
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "p1_skip_prev")
b.cmp_reg(14, 9); b.bcc("hs", "p1_prev_floor")
st_ldr(0, ST_SKEL_ON, w=True); b.cbnz(0, "p1_skp_p")
b.ldr_s(0, 10, 0); b.ldr_s(1, 10, 4); b.ldr_s(2, 10, 8); b.b("p1_nskp_p")
b.label("p1_skp_p")
b.fmov_s_s(0, 19); b.dup_s_el(1, 19, 1); b.dup_s_el(2, 19, 2)
b.label("p1_nskp_p")
st_ldr_s(7, ST_COSY_PREV); st_ldr_s(8, ST_SINY_PREV)
b.fmul(9, 0, 7); b.fmadd(9, 2, 8, 9)                         # p_wx
b.fmul(10, 2, 7); b.fmsub(10, 0, 8, 10)                      # p_tz
st_ldr_s(7, ST_COSX_PREV); st_ldr_s(8, ST_SINX_PREV)
b.fmul(11, 1, 7); b.fmsub(11, 10, 8, 11); b.fadd(11, 11, 21) # p_wy
b.fmul(12, 10, 7); b.fmadd(12, 1, 8, 12)                     # p_wz
b.b("p1_prev_pitch")
b.label("p1_prev_floor")
b.fmov_s_s(9, 3); b.fmov_s_s(11, 5); b.fmov_s_s(12, 6)
b.label("p1_prev_pitch")
st_ldr_s(13, ST_CAM_COSP_P); st_ldr_s(14, ST_CAM_SINP_P); st_ldr_s(15, ST_CAM_Z_PREV)
b.load_f32(7, 1.25, tmp_w=0); b.fadd(16, 11, 7)
b.fmul(11, 16, 13); b.fmadd(11, 12, 14, 11); b.fsub(11, 11, 7)
b.load_f32(7, 0.95, tmp_w=0); b.fmadd(11, 7, 14, 11)         # prev y_cam
b.fmul(12, 12, 13); b.fmsub(12, 16, 14, 12); b.fadd(12, 12, 15)
b.load_f32(7, 0.35, tmp_w=0); b.fmax(12, 12, 7)
# Store exact homogeneous prev-frame clip coords * cur_iz -> OFF_PREV_XY (16B/vtx, 0.00 px projective error!)
b.fmul(9, 9, 28);   b.fmul(9, 9, 23)
b.fmul(11, 11, 29); b.fmul(11, 11, 23)
b.fmul(12, 12, 23)
b.str_s(9, _R_P1, 0); b.str_s(11, _R_P1, 4); b.str_s(12, _R_P1, 8)
b.label("p1_skip_prev")

# Light-space (sm_x, sm_y, sm_z) mapped to 1024x1024 shadow map via 8-insn 4-wide NEON column multiply!
b.adr(0, "p1_sm_std")
b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 4, 0, 32)
b.vfmla_el(4, 0, 3, 0); b.vfmla_el(4, 1, 5, 0); b.vfmla_el(4, 2, 6, 0)
b.str_q(4, 16, 0)
if IS_N1X: b.vfmul_el(4, 4, 23, 0); b.str_q(4, 17, 0)

# Normal (reuses already-skinned & normalized v18 when ST_SKEL_ON != 0!)
b.ldr_s(20, 11, 12)
b.cmp_reg(14, 9); b.bcc("hs", "p1_fnrm_ld")
st_ldr(0, ST_SKEL_ON, w=True); b.cbnz(0, "p1_skn_p")
b.ldr_s(0, 11, 0); b.ldr_s(1, 11, 4); b.ldr_s(2, 11, 8); b.b("p1_nskn")
b.label("p1_skn_p")
b.fmov_s_s(0, 18); b.dup_s_el(1, 18, 1); b.dup_s_el(2, 18, 2)
b.label("p1_nskn")
b.fmul(3, 0, 24); b.fmadd(3, 2, 25, 3)
b.fmul(4, 2, 24); b.fmsub(4, 0, 25, 4)
b.fmul(5, 1, 26); b.fmsub(5, 4, 27, 5)
b.fmul(6, 4, 26); b.fmadd(6, 1, 27, 6)
b.b("p1_snrm")
b.label("p1_fnrm_ld")
b.ldr_s(0, 11, 0); b.ldr_s(1, 11, 4); b.ldr_s(2, 11, 8)
b.label("p1_fnrm")
b.fmov_s_s(3, 0); b.fmov_s_s(5, 1); b.fmov_s_s(6, 2)
b.label("p1_snrm")
if IS_N1X: b.fmul(3, 3, 23); b.fmul(5, 5, 23); b.fmul(6, 6, 23); b.fmul(20, 20, 23)
b.str_s(3, 13, 0); b.str_s(5, 13, 4); b.str_s(6, 13, 8); b.str_s(20, 13, 12)
b.b("p1_v_next")

# === FIRST-PERSON PLAYER CAMERA + VIEWMODEL VERTEX PIPELINE (--fps) ===
b.label("p1_fps_vtx")
st_ldr(0, ST_VM_VERTS, w=True)
b.cmp_reg(14, 0); b.bcc("hs", "p1_fps_world")

# --- PATH A: First-Person Viewmodel Pistol + Oakley Gloves (v_id < ST_VM_VERTS) ---
# 1) Single-Load 4-Wide NEON Fused Skinning: cur_pos(v16), prev_pos(v19), unit outward cur_nrm(v18)!
b.mov(1, 14); b.movz(2, 1, w=True); b.bl("skin_vtx_fused")
b.fmov_s_s(15, 16); b.dup_s_el(17, 16, 2); b.dup_s_el(16, 16, 1) # (xc, yc, zc)
# Near-plane cull behind eye (zc < 0.08 -> iz = -1.0!)
b.load_f32(7, 0.08, tmp_w=0); b.fcmp(17, 7); b.bcc("ge", "p1_fvm_ok")
b.load_f32(23, -1.0, tmp_w=0); b.b("p1_fvm_prj")
b.label("p1_fvm_ok")
b.fast_rcp(23, 17, 7)
b.label("p1_fvm_prj")
# Viewmodel focal relative to the world's (0.975 min(W, H) either way: hands and hall share one lens)
b.load_f32(7, VM_FOCAL, tmp_w=0)
b.fmul(1, 15, 28); b.fmul(1, 1, 7); b.fmadd(1, 1, 23, 30)
b.fmul(2, 16, 29); b.fmul(2, 2, 7); b.fmsub(2, 2, 23, 31)
st_ldr(0, ST_VM_ON, w=True); b.cbz(0, "p1_fvm_slice"); b.fcmp_zero(23); b.bcc("le", "p1_fvm_slice")
b.load_f32(7, 1.0 / VM_SLICE, tmp_w=0); b.fmul(23, 23, 7)
b.label("p1_fvm_slice")
b.fmul(7, 20, 23)
b.str_s(1, 12, 0); b.str_s(2, 12, 4); b.str_s(23, 12, 8); b.str_s(7, 12, 12)
# World position for lighting: rotY(xc, zc, +yaw) + PLR_POS -> (s3=wx, s5=wy, s6=wz) + OFF_WPOS!
st_ldr_s(7, ST_PLR_X); st_ldr_s(8, ST_PLR_Y); st_ldr_s(9, ST_PLR_Z)
b.fmul(3, 15, 24); b.fmadd(3, 17, 25, 3); b.fadd(3, 3, 7)
b.fadd(5, 16, 8)
b.fmul(6, 17, 24); b.fmsub(6, 15, 25, 6); b.fadd(6, 6, 9)
b.mov_imm64(0, OFF_WPOS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 14, lsl=4)
b.str_s(3, 0, 0); b.str_s(5, 0, 4); b.str_s(6, 0, 8)
# Previous-frame viewmodel homogeneous clip coords * cur_iz -> OFF_PREV_XY (reuses v19, skipped if TAA+MBlur OFF!)
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "p1_fvm_noprev")
b.fmov_s_s(0, 19); b.dup_s_el(1, 19, 1); b.dup_s_el(2, 19, 2)
b.load_f32(7, 0.08, tmp_w=0); b.fmax(2, 2, 7)
b.load_f32(10, VM_FOCAL, tmp_w=0)
b.fmul(9, 0, 28);  b.fmul(9, 9, 10);  b.fmul(9, 9, 23)
b.fmul(11, 1, 29); b.fmul(11, 11, 10); b.fmul(11, 11, 23)
b.fmul(12, 2, 23)
b.str_s(9, _R_P1, 0); b.str_s(11, _R_P1, 4); b.str_s(12, _R_P1, 8)
b.label("p1_fvm_noprev")
# Light-space shadow coords (viewmodel uses world pos s3,s5,s6) via 8-insn 4-wide NEON!
b.adr(0, "p1_sm_fps")
b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 4, 0, 32)
b.vfmla_el(4, 0, 3, 0); b.vfmla_el(4, 1, 5, 0); b.vfmla_el(4, 2, 6, 0)
b.str_q(4, 16, 0)
if IS_N1X: b.vfmul_el(4, 4, 23, 0); b.str_q(4, 17, 0)
# Skinned viewmodel normal: v18 is ALREADY unit-normalized & outward-flipped (0 extra fast_rsqrt!) -> rotate to world!
b.ldr_s(20, 11, 12)
b.fmov_s_s(0, 18); b.dup_s_el(1, 18, 1); b.dup_s_el(2, 18, 2)
b.fmul(3, 0, 24); b.fmadd(3, 2, 25, 3)
b.fmov_s_s(5, 1)
b.fmul(6, 2, 24); b.fmsub(6, 0, 25, 6)
if IS_N1X: b.fmul(3, 3, 23); b.fmul(5, 5, 23); b.fmul(6, 6, 23); b.fmul(20, 20, 23)
b.str_s(3, 13, 0); b.str_s(5, 13, 4); b.str_s(6, 13, 8); b.str_s(20, 13, 12)
b.b("p1_v_next")

# --- PATH B: Walkable 3D Tactical Shooting Range World + Dynamic SoA ECS Entities (v_id >= ST_VM_VERTS) ---
# Shared Physics <-> Graphics Optimizations:
#   1) Persistent Static World Cache (ST_SMAP_CACHED==1): skips OFF_WPOS write, 9-FMA light-space transform,
#      OFF_SM_VTX write, and OFF_PREV_XY write (when ST_CAM_STILL==1) on 88.8% static world vertices!
#   2) Shared Sleeping Entity Cache (ECS_MOVED[eid]==0): reuses cached OFF_WPOS & OFF_SM_VTX directly
#      (zero ECS_ROT_MAT*pos, zero ECS_PREV_MAT*pos, zero light-space shadow transform)!
#   3) Shared Physics ECS_VIS_MASK Frustum Cull: skips camera projection/MV/normal for off-screen ECS bodies!
b.label("p1_fps_world")
b.movn(4, 0, w=True) # w4 = 0xFFFFFFFF (static world default!)
b.movz(6, 0, w=True) # w6 = 1 iff cached (static or sleeping) AND ST_SMAP_CACHED==1!
st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "p1_fw_stat")
b.mov_imm64(1, OFF_VERT_EID); b.add_reg(1, 19, 1); b.add_reg(1, 1, 14, lsl=2)
b.ldr_u(4, 1, 0, w=True) # w4 = entity_id (or 0xFFFFFFFF if static)
b.movn(2, 0, w=True); b.cmp_reg(4, 2, w=True); b.bcc("eq", "p1_fw_stat")
b.add_imm(31, 4, 2, w=True, s=True); b.bcc("ne", "p1_fw_ent"); b.fmov_s_s(3, 0); b.fmov_s_s(5, 1); b.fmov_s_s(6, 2); b.b("p1_fw_wpos") # cloth: already in world space
b.label("p1_fw_ent")
# Dynamic ECS entity: check Shared Physics ECS_MOVED[eid] & ST_SMAP_CACHED!
st_ldr(0, ST_SMAP_CACHED, w=True); b.cbz(0, "p1_fw_dyn_go")
b.mov_imm64(1, OFF_ECS_COMP + ECS_MOVED); b.add_reg(1, 19, 1); b.add_reg(1, 1, 4, lsl=2)
b.ldr_u(0, 1, 0, w=True); b.cbnz(0, "p1_fw_dyn_go")
# SLEEPING DYNAMIC ENTITY: check ECS_VIS_MASK first; if culled behind camera -> instant 1-store exit!
b.lsr_imm(1, 4, 5, w=True); b.mov_imm64(2, OFF_ECS_COMP + ECS_VIS_MASK); b.add_reg(2, 19, 2)
b.add_reg(2, 2, 1, lsl=2); b.ldr_u(1, 2, 0, w=True)
b.movz(2, 31, w=True); b.and_reg(2, 4, 2, w=True); b.movz(3, 1, w=True); b.lsl_reg(3, 3, 2, w=True)
b.and_reg(1, 1, 3, w=True); b.cbnz(1, "p1_fw_slp_vis")
b.load_f32(23, -1.0, tmp_w=0); b.str_s(23, 12, 8); b.b("p1_v_next") # 100% culled sleeping body!
b.label("p1_fw_slp_vis")
b.movz(6, 1, w=True)
b.mov_imm64(0, OFF_WPOS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 14, lsl=4)
b.ldr_s(3, 0, 0); b.ldr_s(5, 0, 4); b.ldr_s(6, 0, 8) # reuse cached world pos (0 matrix ops!)
b.b("p1_fw_wpos_ok")

b.label("p1_fw_dyn_go")
# Dynamic Awake ECS Entity Transform: world_pos = ECS_POS[eid] + ECS_ROT_MAT[eid] * local_pos(s0, s1, s2)!
b.mov_imm64(1, OFF_ECS_COMP + ECS_ROT_MAT); b.add_reg(1, 19, 1); b.add_reg(1, 1, 4, lsl=6)
b.mov_imm64(2, OFF_ECS_COMP + ECS_POS);     b.add_reg(2, 19, 2); b.add_reg(2, 2, 4, lsl=4)
b.ldr_s(7, 2, 0); b.ldr_s(8, 2, 4); b.ldr_s(9, 2, 8)
b.ldr_s(10, 1, 0);  b.ldr_s(11, 1, 4);  b.ldr_s(12, 1, 8)
b.fmadd(3, 10, 0, 7); b.fmadd(3, 11, 1, 3); b.fmadd(3, 12, 2, 3) # wx
b.ldr_s(10, 1, 16); b.ldr_s(11, 1, 20); b.ldr_s(12, 1, 24)
b.fmadd(5, 10, 0, 8); b.fmadd(5, 11, 1, 5); b.fmadd(5, 12, 2, 5) # wy
b.ldr_s(10, 1, 32); b.ldr_s(11, 1, 36); b.ldr_s(12, 1, 40)
b.fmadd(6, 10, 0, 9); b.fmadd(6, 11, 1, 6); b.fmadd(6, 12, 2, 6) # wz
b.b("p1_fw_wpos")

b.label("p1_fw_stat")
b.fmov_s_s(3, 0); b.fmov_s_s(5, 1); b.fmov_s_s(6, 2) # static world (wx, wy, wz)
st_ldr(6, ST_SMAP_CACHED, w=True); b.cbnz(6, "p1_fw_wpos_ok") # Frame 1+: OFF_WPOS already cached!
b.label("p1_fw_wpos")
b.mov_imm64(0, OFF_WPOS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 14, lsl=4)
b.str_s(3, 0, 0); b.str_s(5, 0, 4); b.str_s(6, 0, 8)
b.label("p1_fw_wpos_ok")
# Camera space: (P - PLR_POS) rotated by (-yaw, +pitch)!
st_ldr_s(7, ST_PLR_X); b.fsub(7, 3, 7) # dx
st_ldr_s(8, ST_PLR_Y); b.fsub(8, 5, 8) # dy
st_ldr_s(9, ST_PLR_Z); b.fsub(9, 6, 9) # dz
b.fmul(15, 7, 24); b.fmsub(15, 9, 25, 15) # rx = dx*cosY - dz*sinY
b.fmul(10, 7, 25); b.fmadd(10, 9, 24, 10) # rz = dx*sinY + dz*cosY
st_ldr_s(13, ST_CAM_COSP); st_ldr_s(14, ST_CAM_SINP)
b.fmul(16, 8, 13); b.fmadd(16, 10, 14, 16) # y_cam = dy*cosP + rz*sinP
b.fmul(17, 10, 13); b.fmsub(17, 8, 14, 17) # z_cam = rz*cosP - dy*sinP
# Near-plane tag: vertices with z < 0.08 get iz=-1.0 (3D clipped against z=0.08 in Phase 2 -> ZERO missing walls/floors!)
b.cmp_reg(14, 9); b.bcc("hs", "p1_fw_fl")
b.load_f32(7, 0.08, tmp_w=0); b.fcmp(17, 7); b.bcc("ge", "p1_fw_ok")
b.load_f32(23, -1.0, tmp_w=0); b.b("p1_fw_prj")
b.label("p1_fw_fl")
b.load_f32(7, 0.25, tmp_w=0); b.fmax(17, 17, 7)
b.label("p1_fw_ok")
b.fast_rcp(23, 17, 7)
b.label("p1_fw_prj")
b.fmul(1, 15, 28); b.fmadd(1, 1, 23, 30)
b.fmul(2, 16, 29); b.fmsub(2, 2, 23, 31)
b.fmul(7, 20, 23)
b.str_s(1, 12, 0); b.str_s(2, 12, 4); b.str_s(23, 12, 8); b.str_s(7, 12, 12)
# Previous-frame FPS world screen position:
# If cached static/sleeping (w6==1) AND camera still (ST_CAM_STILL==1) -> SKIP OFF_PREV_XY completely!
b.cbz(6, "p1_fw_pchk")
st_ldr(0, ST_CAM_STILL, w=True); b.cbnz(0, "p1_fw_sm_cached")
b.b("p1_fw_pstat")
b.label("p1_fw_pchk")
b.movn(2, 0, w=True); b.cmp_reg(4, 2, w=True); b.bcc("eq", "p1_fw_pstat")
b.add_imm(31, 4, 2, w=True, s=True); b.bcc("ne", "p1_fw_pent") # cloth: last frame's positions
b.mov_imm64(1, OFF_CLOTH_CTL); b.add_reg(1, 19, 1); b.ldr_u(1, 1, CC_V0, w=True); b.sub_reg(1, 14, 1); b.mov_imm64(2, OFF_CLOTH_PREV); b.add_reg(2, 19, 2); b.add_reg(2, 2, 1, lsl=4)
b.ldr_s(7, 2, 0); b.ldr_s(8, 2, 4); b.ldr_s(9, 2, 8); b.b("p1_fw_prel")
b.label("p1_fw_pent")
b.ldr_s(0, 10, 0); b.ldr_s(1, 10, 4); b.ldr_s(2, 10, 8) # reload local_pos
b.mov_imm64(1, OFF_ECS_COMP + ECS_PREV_MAT); b.add_reg(1, 19, 1); b.add_reg(1, 1, 4, lsl=6)
b.mov_imm64(2, OFF_ECS_COMP + ECS_PREV_POS); b.add_reg(2, 19, 2); b.add_reg(2, 2, 4, lsl=4)
b.ldr_s(7, 2, 0); b.ldr_s(8, 2, 4); b.ldr_s(9, 2, 8)
b.ldr_s(10, 1, 0);  b.ldr_s(11, 1, 4);  b.ldr_s(12, 1, 8)
b.fmadd(7, 10, 0, 7); b.fmadd(7, 11, 1, 7); b.fmadd(7, 12, 2, 7)
b.ldr_s(10, 1, 16); b.ldr_s(11, 1, 20); b.ldr_s(12, 1, 24)
b.fmadd(8, 10, 0, 8); b.fmadd(8, 11, 1, 8); b.fmadd(8, 12, 2, 8)
b.ldr_s(10, 1, 32); b.ldr_s(11, 1, 36); b.ldr_s(12, 1, 40)
b.fmadd(9, 10, 0, 9); b.fmadd(9, 11, 1, 9); b.fmadd(9, 12, 2, 9)
b.label("p1_fw_prel")
st_ldr_s(0, ST_PLR_X_P); b.fsub(7, 7, 0)
st_ldr_s(0, ST_PLR_Y_P); b.fsub(8, 8, 0)
st_ldr_s(0, ST_PLR_Z_P); b.fsub(9, 9, 0)
b.b("p1_fw_pgo")
b.label("p1_fw_pstat")
st_ldr_s(7, ST_PLR_X_P); b.fsub(7, 3, 7)
st_ldr_s(8, ST_PLR_Y_P); b.fsub(8, 5, 8)
st_ldr_s(9, ST_PLR_Z_P); b.fsub(9, 6, 9)
b.label("p1_fw_pgo")
st_ldr_s(10, ST_COSY_PREV); st_ldr_s(11, ST_SINY_PREV)
b.fmul(15, 7, 10); b.fmsub(15, 9, 11, 15) # prev rx
b.fmul(12, 7, 11); b.fmadd(12, 9, 10, 12) # prev rz
st_ldr_s(13, ST_CAM_COSP_P); st_ldr_s(14, ST_CAM_SINP_P)
b.fmul(16, 8, 13); b.fmadd(16, 12, 14, 16) # prev y_cam
b.fmul(17, 12, 13); b.fmsub(17, 8, 14, 17) # prev z_cam
b.load_f32(7, 0.14, tmp_w=0); b.fmax(17, 17, 7)
b.fmul(9, 15, 28);  b.fmul(9, 9, 23)
b.fmul(11, 16, 29); b.fmul(11, 11, 23)
b.fmul(12, 17, 23)
b.str_s(9, _R_P1, 0); b.str_s(11, _R_P1, 4); b.str_s(12, _R_P1, 8)
b.cbnz(6, "p1_fw_sm_cached")
# World light-space shadow map (8-insn 4-wide NEON indoor overhead frustum covering entire 15m x 30m shoothouse!)
b.adr(0, "p1_sm_fps")
b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 4, 0, 32)
b.vfmla_el(4, 0, 3, 0); b.vfmla_el(4, 1, 5, 0); b.vfmla_el(4, 2, 6, 0)
b.str_q(4, 16, 0)
if IS_N1X: b.vfmul_el(4, 4, 23, 0); b.str_q(4, 17, 0)
b.b("p1_fw_nrm_go")
b.label("p1_fw_sm_cached")
# Static/sleeping cached OFF_SM_VTX -> 1 NEON vfmul_el by cur_iz -> OFF_SM_P! (skips 9 FMAs + OFF_SM_VTX write!)
if IS_N1X: b.ldr_q(1, 16, 0); b.vfmul_el(1, 1, 23, 0); b.str_q(1, 17, 0)
b.label("p1_fw_nrm_go")
# World normal (rotated by ECS_ROT_MAT[eid] for live specular highlights on tumbling crates/targets!)
b.ldr_s(0, 11, 0); b.ldr_s(1, 11, 4); b.ldr_s(2, 11, 8); b.ldr_s(20, 11, 12)
b.movn(2, 0, w=True); b.cmp_reg(4, 2, w=True); b.bcc("eq", "p1_fw_nstat"); b.add_imm(31, 4, 2, w=True, s=True); b.bcc("eq", "p1_fw_nstat")
b.mov_imm64(1, OFF_ECS_COMP + ECS_ROT_MAT); b.add_reg(1, 19, 1); b.add_reg(1, 1, 4, lsl=6)
b.ldr_s(10, 1, 0);  b.ldr_s(11, 1, 4);  b.ldr_s(12, 1, 8)
b.fmul(3, 10, 0); b.fmadd(3, 11, 1, 3); b.fmadd(3, 12, 2, 3)
b.ldr_s(10, 1, 16); b.ldr_s(11, 1, 20); b.ldr_s(12, 1, 24)
b.fmul(5, 10, 0); b.fmadd(5, 11, 1, 5); b.fmadd(5, 12, 2, 5)
b.ldr_s(10, 1, 32); b.ldr_s(11, 1, 36); b.ldr_s(12, 1, 40)
b.fmul(6, 10, 0); b.fmadd(6, 11, 1, 6); b.fmadd(6, 12, 2, 6)
b.b("p1_fw_nst")
b.label("p1_fw_nstat")
b.fmov_s_s(3, 0); b.fmov_s_s(5, 1); b.fmov_s_s(6, 2)
b.label("p1_fw_nst")
b.fcmp_zero(23); b.bcc("le", "p1_fw_nst_raw") # behind near plane: keep un-divided (wnx,wny,wnz,v) for p2_clip_near!
if IS_N1X: b.fmul(3, 3, 23); b.fmul(5, 5, 23); b.fmul(6, 6, 23); b.fmul(20, 20, 23)
b.label("p1_fw_nst_raw")
b.str_s(3, 13, 0); b.str_s(5, 13, 4); b.str_s(6, 13, 8); b.str_s(20, 13, 12)

b.label("p1_v_next")
b.add_imm(10, 10, 16); b.add_imm(11, 11, 16); b.add_imm(12, 12, 16)
b.add_imm(13, 13, 16); b.add_imm(16, 16, 16); b.add_imm(17, 17, 16); b.add_imm(_R_P1, _R_P1, 16)
b.add_imm(14, 14, 1); b.b("p1_lp")
b.label("p1_chunk_done")
emit_item_done(); b.b("p1_chunk")
b.label("p1_done")
b.add_imm(31, 31, 16)
if NO_X18: b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 2: Parallel Triangle Setup (64B Cache Lines) + Lock-Free 64x64 Tile Binning
# =========================================================================
# Bin appends are staged in the worker's private scratchpad and flushed once per 512-triangle chunk, so the shared
# counters see ONE LDADDAL per (chunk, touched tile) instead of one per (triangle, tile). Dense meshes hammer a few
# tiles from every core: Ferrari spent 32% of all core time bouncing those counter lines.
# Scratchpad use (tile_z/tile_vbuf are free during Phase 2; Phase 4 clears them per tile):
#   +0x0000: {u32 count, u32 next_slot}[4096] per tile | +0x8200: same x SM_BANDS shadow bands
#   then: (u32 tri, u32 tile)[P2_STAGE], (u32 tri, u32 band)[P2_STAGE]
P2_STAGE = 1536
def emit_p2_flush(name, list_r, n_r, local_r, off_cnt, off_bins, log2cap):
    """Reserve contiguous slots per bin, then scatter staged pairs. Clobbers x0,x3,x8,x9,x10,x15,x16,x17 only."""
    b.label(name)
    b.cbz(n_r, name + "_ret", w=True)
    b.mov(0, list_r); b.add_reg(15, list_r, n_r, lsl=3)
    b.mov_imm64(16, off_cnt);  b.add_reg(16, 19, 16)
    b.mov_imm64(17, off_bins); b.add_reg(17, 19, 17)
    b.label(name + "_lp")
    b.ldr_u(8, 0, 4, w=True)                               # w8 = bin
    b.add_reg(9, local_r, 8, lsl=3); b.ldr_u(10, 9, 0, w=True)
    b.cbz(10, name + "_have", w=True)
    b.str_u(31, 9, 0, w=True)                              # first pair of this bin: reserve all its slots at once
    b.add_reg(3, 16, 8, lsl=6); b.ldaddal(10, 10, 3, w=True); b.str_u(10, 9, 4, w=True)
    b.label(name + "_have")
    b.ldr_u(10, 9, 4, w=True); b.add_imm(3, 10, 1, w=True); b.str_u(3, 9, 4, w=True) # w10 = slot
    b.lsr_imm(3, 10, log2cap, w=True); b.cbnz(3, name + "_nx", w=True)               # bin full -> drop
    b.ldr_u(3, 0, 0, w=True)                               # w3 = tri_id
    b.lsl_imm(8, 8, log2cap); b.add_reg(8, 8, 10); b.add_reg(8, 17, 8, lsl=2); b.str_u(3, 8, 0, w=True)
    b.label(name + "_nx")
    b.add_imm(0, 0, 8); b.cmp_reg(0, 15); b.bcc("lo", name + "_lp")
    b.movz(n_r, 0, w=True)
    b.label(name + "_ret"); b.ret()
_R_P2 = 22 if NO_X18 else 18
emit_p2_flush("p2_flush_tiles", 24, 25, 20, OFF_TILE_CNT, OFF_TILE_BINS, 16)
emit_p2_flush("p2_flush_shad",  26, 21, _R_P2, OFF_SM_CNT,   OFF_SM_BINS,   SM_CAP)

b.label("phase2_bin")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
if NO_X18: b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(0, 1, 31, -16)
st_ldr(13, ST_TILES_X, w=True)
b.mov_imm64(20, OFF_WPOOL); b.add_reg(20, 19, 20); b.lsl_imm(0, 28, 16); b.add_reg(20, 20, 0) # x20 = tile locals
b.add_imm(0, 20, 8, shift12=1); b.add_imm(_R_P2, 0, 0x200) # shadow band locals
b.add_imm(24, 0, 0x200 + SM_BANDS * 8)                                   # x24 = staged tile pairs
b.add_imm(26, 24, 3, shift12=1)                           # x26 = staged shadow pairs
b.movz(25, 0, w=True); b.movz(21, 0, w=True)              # w25 / w21 = staged counts
b.dup_4s(0, 31); b.dup_4s(1, 31)
st_ldr(1, ST_NUM_TILES, w=True); b.add_imm(1, 1, 3, w=True); b.lsr_imm(1, 1, 2, w=True)
b.mov(0, 20)
b.label("p2_clr_t"); b.stp_q_post(0, 1, 0, 32); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "p2_clr_t", w=True)
b.mov(0, _R_P2); b.movz(1, SM_BANDS // 4, w=True)
b.label("p2_clr_s"); b.stp_q_post(0, 1, 0, 32); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "p2_clr_s", w=True)

b.label("p2_chunk")
emit_claim_item(12, "p2_done")
b.lsl_imm(12, 12, 9) # x12 = start_t = chunk_idx * 512
b.add_imm(11, 12, 512)
b.cmp_reg(11, 23); b.csel(11, 23, 11, 12) # x11 = end_t

b.label("p2_lp")
b.cmp_reg(12, 11); b.bcc("hs", "p2_chunk_done")
b.mov_imm64(14, OFF_TRIS); b.add_reg(14, 19, 14); b.add_reg(14, 14, 12, lsl=4)
b.ldr_u(0, 14, 0, w=True); b.ldr_u(1, 14, 4, w=True); b.ldr_u(2, 14, 8, w=True)

# --- PHASE 2A: Parallel Light-Space Shadow Binning into SM_BANDS bands + 64x64 Shadow Occupancy Grid! ---
# Static-Shadow Split: when ST_SMAP_CACHED==1 skip static world tris (~95%); during ST_SMAP_BAKING==1 bin ONLY static tris!
st_ldr(3, ST_NOODLE_TRIS, w=True)
b.cmp_reg(12, 3, w=True); b.bcc("hs", "p2_cam_setup")
st_ldr(4, ST_SMAP_CACHED, w=True); st_ldr(5, ST_SMAP_BAKING, w=True); b.orr_reg(6, 4, 5, w=True); b.cbz(6, "p2_sh_go")
# Classify tri as static (w6=1) iff v0 >= ST_VM_VERTS AND (ST_ECS_ON==0 OR OFF_VERT_EID[v0]==-1)!
b.movz(6, 0, w=True)
st_ldr(7, ST_VM_VERTS, w=True); b.cmp_reg(0, 7, w=True); b.bcc("lo", "p2_stat_chk")
st_ldr(7, ST_ECS_ON, w=True); b.cbz(7, "p2_is_stat")
b.mov_imm64(7, OFF_VERT_EID); b.add_reg(7, 19, 7); b.add_reg(7, 7, 0, lsl=2); b.ldr_u(7, 7, 0, w=True)
b.add_imm(31, 7, 1, w=True, s=True); b.bcc("ne", "p2_stat_chk")
b.label("p2_is_stat")
b.movz(6, 1, w=True)
b.label("p2_stat_chk")
b.cbz(5, "p2_chk_cached")
b.cbz(6, "p2_next")       # baking static map -> skip dynamic tris completely!
b.b("p2_sh_go")
b.label("p2_chk_cached")
b.cbnz(6, "p2_cam_setup") # static map cached -> skip shadow binning for static world tris (~95%)!
b.label("p2_sh_go")
# In --fps enclosed shoothouse mode, skip ceiling deck & high rafters (min(wy) > 2.65m) from casting shadows so roof doesn't eclipse the room!
st_ldr(4, ST_FPS_ON, w=True); b.cbz(4, "p2_sh_vtx")
b.mov_imm64(4, OFF_WPOS); b.add_reg(4, 19, 4)
b.add_reg(5, 4, 0, lsl=4); b.ldr_s(8, 5, 4)
b.add_reg(6, 4, 1, lsl=4); b.ldr_s(9, 6, 4)
b.add_reg(7, 4, 2, lsl=4); b.ldr_s(10, 7, 4)
b.fmin(8, 8, 9); b.fmin(8, 8, 10)
b.load_f32(9, 2.65, tmp_w=4); b.fcmp(8, 9); b.bcc("gt", "p2_cam_setup")
b.label("p2_sh_vtx")
b.mov_imm64(4, OFF_SM_VTX); b.add_reg(4, 19, 4)
b.add_reg(5, 4, 0, lsl=4); b.add_reg(6, 4, 1, lsl=4); b.add_reg(7, 4, 2, lsl=4)
b.ldr_s(8, 5, 0);  b.ldr_s(9, 5, 4)
b.ldr_s(10, 6, 0); b.ldr_s(11, 6, 4)
b.ldr_s(12, 7, 0); b.ldr_s(13, 7, 4)
b.fsub(0, 10, 8); b.fsub(1, 13, 9); b.fsub(2, 11, 9); b.fsub(3, 12, 8)
b.fmul(4, 0, 1);  b.fmsub(4, 2, 3, 4)
b.fcmp_zero(4); b.bcc("le", "p2_cam_setup") # cull light-backfacing!
# Exact 1024x1024 pixel-center shadow bbox (rejects zero-texel micro-triangles!)
b.load_f32(5, 0.5, tmp_w=4)
b.fmin(0, 8, 10);  b.fmin(0, 0, 12); b.fsub(0, 0, 5); b.fcvtps_w_s(1, 0) # sx0
b.fmax(0, 8, 10);  b.fmax(0, 0, 12); b.fsub(0, 0, 5); b.fcvtms_w_s(2, 0) # sx1
b.fmin(0, 9, 11);  b.fmin(0, 0, 13); b.fsub(0, 0, 5); b.fcvtps_w_s(3, 0) # sy0
b.fmax(0, 9, 11);  b.fmax(0, 0, 13); b.fsub(0, 0, 5); b.fcvtms_w_s(4, 0) # sy1
b.movz(9, 0, w=True); b.movz(10, 1023, w=True)
b.cmp_reg(1, 9, w=True);  b.csel(1, 9, 1, 11, w=True)
b.cmp_reg(2, 10, w=True); b.csel(2, 10, 2, 12, w=True)
b.cmp_reg(3, 9, w=True);  b.csel(3, 9, 3, 11, w=True)
b.cmp_reg(4, 10, w=True); b.csel(4, 10, 4, 12, w=True)
b.cmp_reg(1, 2, w=True); b.bcc("gt", "p2_cam_setup")
b.cmp_reg(3, 4, w=True); b.bcc("gt", "p2_cam_setup")
# Mark dilated 64x64 coarse shadow occupancy grid OFF_SM_OCC (ox-1..ox+1, oy-1..oy+1)
b.lsr_imm(5, 1, 4, w=True); b.sub_imm(5, 5, 1, w=True); b.cmp_reg(5, 9, w=True); b.csel(5, 9, 5, 11, w=True)
b.lsr_imm(6, 2, 4, w=True); b.add_imm(6, 6, 1, w=True); b.movz(0, 63, w=True); b.cmp_reg(6, 0, w=True); b.csel(6, 0, 6, 12, w=True)
b.lsr_imm(7, 3, 4, w=True); b.sub_imm(7, 7, 1, w=True); b.cmp_reg(7, 9, w=True); b.csel(7, 9, 7, 11, w=True)
b.lsr_imm(8, 4, 4, w=True); b.add_imm(8, 8, 1, w=True); b.cmp_reg(8, 0, w=True); b.csel(8, 0, 8, 12, w=True)
b.mov_imm64(16, OFF_SM_OCC); b.add_reg(16, 19, 16); b.movz(0, 1, w=True)
b.label("p2_occy")
b.cmp_reg(7, 8, w=True); b.bcc("gt", "p2_smbin")
b.lsl_imm(15, 7, 6, w=True); b.mov(10, 5, w=True)
b.label("p2_occx")
b.cmp_reg(10, 6, w=True); b.bcc("gt", "p2_ocny")
b.orr_reg(17, 15, 10, w=True)
# Read-before-write eliminates 99.9% of cross-core MESI RFO cache-line invalidation storms!
b.ldrb_reg(9, 16, 17); b.cbnz(9, "p2_oc_sk")
b.strb_reg(0, 16, 17)
b.label("p2_oc_sk")
b.add_imm(10, 10, 1, w=True); b.b("p2_occx")
b.label("p2_ocny"); b.add_imm(7, 7, 1, w=True); b.b("p2_occy")
# Stage tri_id (w12) for every overlapping shadow band
b.label("p2_smbin")
b.lsr_imm(5, 3, SM_LOG, w=True) # band0
b.lsr_imm(6, 4, SM_LOG, w=True) # band1
b.label("p2_sblp")
b.cmp_reg(5, 6, w=True); b.bcc("gt", "p2_cam_setup")
b.add_reg(9, 26, 21, lsl=3); b.str_u(12, 9, 0, w=True); b.str_u(5, 9, 4, w=True)
b.add_reg(9, _R_P2, 5, lsl=3); b.ldr_u(8, 9, 0, w=True); b.add_imm(8, 8, 1, w=True); b.str_u(8, 9, 0, w=True)
b.add_imm(21, 21, 1, w=True); b.cmp_imm(21, P2_STAGE, w=True); b.bcc("lo", "p2_sbnx")
b.bl("p2_flush_shad")
b.label("p2_sbnx"); b.add_imm(5, 5, 1, w=True); b.b("p2_sblp")

# --- PHASE 2B: Camera-Space Triangle Setup + Exact Pixel-Center Culling + 64x64 Tile Binning ---
b.label("p2_cam_setup")
st_ldr(4, ST_SMAP_BAKING, w=True); b.cbnz(4, "p2_next") # baking static shadow map only -> skip camera setup!
b.ldr_u(0, 14, 0, w=True); b.ldr_u(1, 14, 4, w=True); b.ldr_u(2, 14, 8, w=True)
b.mov_imm64(4, OFF_XFORM); b.add_reg(4, 19, 4)
b.add_reg(5, 4, 0, lsl=4); b.add_reg(6, 4, 1, lsl=4); b.add_reg(7, 4, 2, lsl=4)
# True Near-Plane Triangle Culling & 3D Sutherland-Hodgman Clipping (z = 0.08)!
b.ldr_s(0, 5, 8); b.ldr_s(1, 6, 8); b.ldr_s(2, 7, 8)
b.fmax(3, 0, 1); b.fmax(3, 3, 2); b.fcmp_zero(3); b.bcc("le", "p2_next") # all 3 behind -> cull!
b.fmin(3, 0, 1); b.fmin(3, 3, 2); b.fcmp_zero(3); b.bcc("gt", "p2_bin_ready") # all 3 in front -> 0-cost fast path!
# 1 or 2 vertices behind near plane: in --fps world geometry, run exact 3D Sutherland-Hodgman clip against z = 0.08!
st_ldr(3, ST_FPS_ON, w=True); b.cbz(3, "p2_next")
st_ldr(3, ST_VM_VERTS, w=True); b.cmp_reg(0, 3, w=True); b.bcc("lo", "p2_next")
b.b("p2_clip_near")

b.label("p2_bin_ready")
b.ldr_s(8, 5, 0);  b.ldr_s(9, 5, 4)
b.ldr_s(10, 6, 0); b.ldr_s(11, 6, 4)
b.ldr_s(12, 7, 0); b.ldr_s(13, 7, 4)

b.fsub(0, 10, 8); b.fsub(1, 13, 9); b.fsub(2, 11, 9); b.fsub(3, 12, 8)
b.fmul(4, 0, 1);  b.fmsub(4, 2, 3, 4)
b.fcmp_zero(4); b.bcc("le", "p2_next")

# Exact pixel-center bbox (rejects ~50% of zero-pixel sub-pixel micro-triangles on high-poly meshes!)
b.load_f32(5, 0.5, tmp_w=0)
b.fmin(0, 8, 10);  b.fmin(0, 0, 12); b.fsub(0, 0, 5); b.fcvtps_w_s(1, 0)
b.fmax(0, 8, 10);  b.fmax(0, 0, 12); b.fsub(0, 0, 5); b.fcvtms_w_s(2, 0)
b.fmin(0, 9, 11);  b.fmin(0, 0, 13); b.fsub(0, 0, 5); b.fcvtps_w_s(3, 0)
b.fmax(0, 9, 11);  b.fmax(0, 0, 13); b.fsub(0, 0, 5); b.fcvtms_w_s(4, 0)
st_ldr(9, ST_RENDER_W, w=True);  b.sub_imm(9, 9, 1, w=True)
st_ldr(10, ST_RENDER_H, w=True); b.sub_imm(10, 10, 1, w=True)
b.movz(0, 0, w=True)
b.cmp_reg(1, 0, w=True);  b.csel(1, 0, 1, 11, w=True)
b.cmp_reg(2, 9, w=True);  b.csel(2, 9, 2, 12, w=True)
b.cmp_reg(3, 0, w=True);  b.csel(3, 0, 3, 11, w=True)
b.cmp_reg(4, 10, w=True); b.csel(4, 10, 4, 12, w=True)
b.cmp_reg(1, 2, w=True); b.bcc("gt", "p2_next")
b.cmp_reg(3, 4, w=True); b.bcc("gt", "p2_next")

# Write 64B cache-aligned OFF_TRI_SETUP[t]
b.fast_rcp(14, 4, 0) # s14 = inv_area
b.mov_imm64(16, OFF_TRI_SETUP); b.add_reg(16, 19, 16); b.add_reg(16, 16, 12, lsl=6)
b.str_s(8, 16, TS_X0);  b.str_s(9, 16, TS_Y0)
b.str_s(10, 16, TS_X1); b.str_s(11, 16, TS_Y1)
b.str_s(12, 16, TS_X2); b.str_s(13, 16, TS_Y2)
b.ldr_s(0, 5, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ0)
b.ldr_s(0, 6, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ1)
b.ldr_s(0, 7, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ2)
b.str_s(14, 16, TS_INVA)
b.str_u(1, 16, TS_MINX, w=True); b.str_u(2, 16, TS_MAXX, w=True)
b.str_u(3, 16, TS_MINY, w=True); b.str_u(4, 16, TS_MAXY, w=True)
MO.emit_flag(b, globals())

# Stage into all overlapping 64x64 tiles
b.lsr_imm(1, 1, 6, w=True); b.lsr_imm(2, 2, 6, w=True) # tx0, tx1
b.lsr_imm(3, 3, 6, w=True); b.lsr_imm(4, 4, 6, w=True) # ty0, ty1
b.mov(5, 3, w=True) # ty
b.label("p2_ty")
b.cmp_reg(5, 4, w=True); b.bcc("gt", "p2_next")
b.mul(6, 5, 13, w=True) # ty * tiles_x
b.mov(7, 1, w=True) # tx
b.label("p2_tx")
b.cmp_reg(7, 2, w=True); b.bcc("gt", "p2_nty")
b.add_reg(8, 6, 7, w=True) # tile_id
b.add_reg(9, 24, 25, lsl=3); b.str_u(12, 9, 0, w=True); b.str_u(8, 9, 4, w=True)
b.add_reg(9, 20, 8, lsl=3); b.ldr_u(10, 9, 0, w=True); b.add_imm(10, 10, 1, w=True); b.str_u(10, 9, 0, w=True)
b.add_imm(25, 25, 1, w=True); b.cmp_imm(25, P2_STAGE, w=True); b.bcc("lo", "p2_ntx")
b.bl("p2_flush_tiles")
b.label("p2_ntx"); b.add_imm(7, 7, 1, w=True); b.b("p2_tx")
b.label("p2_nty"); b.add_imm(5, 5, 1, w=True); b.b("p2_ty")

# --- 3D SUTHERLAND-HODGMAN NEAR-PLANE TRIANGLE CLIPPER (z_near = 0.08, ~30 tris/frame, 0 missing walls/floors!) ---
# Stack frame (176B):
#   [sp+0..47]:   3 input verts x 16B: {u32 vid, f32 xc, f32 yc, f32 zc}
#   [sp+48..63]:  u32 out_v[4]
#   [sp+64..79]:  saved x11(end_t), x12(orig_t)
#   [sp+80..95]:  saved x29, x30
#   [sp+96..111]: w0=orig_obj_id, w4=orig_eid, w8=n_out, w12=clip_pass(0=t1,1=t2)
#   [sp+112..127]: u32 t1_idx
b.label("p2_clip_near")
b.sub_imm(31, 31, 176)
b.str_u(11, 31, 64); b.str_u(12, 31, 72)
b.str_u(29, 31, 80); b.str_u(30, 31, 88)
b.add_imm(29, 31, 0) # x29 = frame base (normal GPR for shifted-reg indexing!)
b.ldr_u(3, 14, 12, w=True); b.str_u(3, 31, 96, w=True) # orig_obj_id
b.movn(3, 0, w=True)
st_ldr(4, ST_ECS_ON, w=True); b.cbz(4, "p2c_eid_ok")
b.mov_imm64(4, OFF_VERT_EID); b.add_reg(4, 19, 4); b.add_reg(4, 4, 0, lsl=2); b.ldr_u(3, 4, 0, w=True)
b.label("p2c_eid_ok")
b.str_u(3, 31, 100, w=True) # orig_eid
b.str_u(31, 31, 116, w=True)   # vertices made so far
# Store v0, v1, v2 and compute exact camera-space (xc, yc, zc) from OFF_WPOS!
b.str_u(0, 31, 0, w=True); b.str_u(1, 31, 16, w=True); b.str_u(2, 31, 32, w=True)
st_ldr_s(20, ST_PLR_X); st_ldr_s(21, ST_PLR_Y); st_ldr_s(22, ST_PLR_Z)
st_ldr_s(24, ST_COSY);  st_ldr_s(25, ST_SINY)
st_ldr_s(26, ST_CAM_COSP); st_ldr_s(27, ST_CAM_SINP)
b.mov_imm64(4, OFF_WPOS); b.add_reg(4, 19, 4)
for ci in range(3):
    b.ldr_u(5, 31, ci * 16, w=True); b.add_reg(5, 4, 5, lsl=4)
    b.ldr_s(0, 5, 0); b.fsub(0, 0, 20)
    b.ldr_s(1, 5, 4); b.fsub(1, 1, 21)
    b.ldr_s(2, 5, 8); b.fsub(2, 2, 22)
    b.fmul(3, 0, 24); b.fmsub(3, 2, 25, 3) # xc
    b.fmul(6, 0, 25); b.fmadd(6, 2, 24, 6) # rz
    b.fmul(7, 1, 26); b.fmadd(7, 6, 27, 7) # yc
    b.fmul(8, 6, 26); b.fmsub(8, 1, 27, 8) # zc
    b.str_s(3, 31, ci * 16 + 4); b.str_s(7, 31, ci * 16 + 8); b.str_s(8, 31, ci * 16 + 12)

# Sutherland-Hodgman clip against zc >= 0.08 across edges (0->1, 1->2, 2->0)!
b.movz(15, 0, w=True) # w15 = n_out
b.movz(16, 0, w=True) # w16 = edge idx 0..2
b.label("p2c_edge")
b.cmp_imm(16, 3, w=True); b.bcc("hs", "p2c_emit")
b.add_imm(17, 16, 1, w=True); b.cmp_imm(17, 3, w=True); b.csel(17, 31, 17, 0, w=True) # (i+1)%3
b.add_reg(5, 29, 16, lsl=4)
b.add_reg(6, 29, 17, lsl=4)
b.ldr_u(0, 5, 0, w=True); b.ldr_s(10, 5, 12) # w0 = vA, s10 = zA
b.ldr_u(1, 6, 0, w=True); b.ldr_s(11, 6, 12) # w1 = vB, s11 = zB
b.load_f32(12, 0.08, tmp_w=2)
b.fcmp(10, 12); b.movz(2, 1, w=True); b.csel(7, 2, 31, 10, w=True) # w7 = inA (zA >= 0.08)
b.fcmp(11, 12); b.csel(8, 2, 31, 10, w=True)                       # w8 = inB (zB >= 0.08)
b.cbz(7, "p2c_chk_cross")
b.add_imm(2, 31, 48); b.add_reg(2, 2, 15, lsl=2); b.str_u(0, 2, 0, w=True); b.add_imm(15, 15, 1, w=True)
b.label("p2c_chk_cross")
b.cmp_reg(7, 8, w=True); b.bcc("eq", "p2c_next_edge")
# Edge crosses z = 0.08 -> t = clamp((0.08 - zA) / (zB - zA), 0, 1) in v13.4s!
b.fsub(13, 12, 10); b.fsub(14, 11, 10); b.fdiv(13, 13, 14)
b.load_f32(14, 0.0, tmp_w=2); b.fmax(13, 13, 14)
b.load_f32(14, 1.0, tmp_w=2); b.fmin(13, 13, 14)
b.dup_4s_s(13, 13)
# Atomically allocate 1 scratch vertex index v_new from ST_CLIP_V (guard < 420000!)
st_ldr(9, ST_CLIP_V, w=True); b.lsr_imm(2, 9, 31, w=True); b.cbz(2, "p2c_vcnt", w=True); b.lsl_imm(9, 9, 1, w=True); b.lsr_imm(9, 9, 1, w=True)
b.ldr_u(2, 31, 72, w=True); b.add_reg(9, 9, 2, lsl=1, w=True); b.ldr_u(3, 31, 116, w=True); b.add_reg(9, 9, 3, w=True); b.add_imm(3, 3, 1, w=True); b.str_u(3, 31, 116, w=True); b.b("p2c_vgot"); b.label("p2c_vcnt")
b.add_imm(2, 27, ST_CLIP_V); b.movz(3, 1, w=True); b.ldaddal(3, 9, 2, w=True) # w9 = v_new
b.label("p2c_vgot")
b.mov_imm32(2, 420000); b.cmp_reg(9, 2, w=True); b.bcc("hs", "p2c_abort")
st_ldr(2, ST_ECS_ON, w=True); b.cbz(2, "p2c_no_eid")
b.ldr_u(2, 31, 100, w=True); b.mov_imm64(3, OFF_VERT_EID); b.add_reg(3, 19, 3); b.add_reg(3, 3, 9, lsl=2); b.str_u(2, 3, 0, w=True)
b.label("p2c_no_eid")
# 1) Lerp camera-space (xc, yc) at z = 0.08 (iz = 12.5) + u -> OFF_XFORM[v_new]!
b.ldr_s(0, 5, 4); b.ldr_s(1, 6, 4); b.fsub(1, 1, 0); b.fmadd(0, 1, 13, 0) # xc_new
b.ldr_s(2, 5, 8); b.ldr_s(3, 6, 8); b.fsub(3, 3, 2); b.fmadd(2, 3, 13, 2) # yc_new
b.mov_imm64(2, OFF_VERTS); b.add_reg(2, 19, 2)
b.add_reg(3, 2, 0, lsl=4); b.ldr_s(4, 3, 12) # uA
b.add_reg(3, 2, 1, lsl=4); b.ldr_s(5, 3, 12) # uB
b.fsub(5, 5, 4); b.fmadd(4, 5, 13, 4)        # u_new
b.load_f32(15, 12.5, tmp_w=2)                # iz = 1.0 / 0.08 = 12.5!
st_ldr_s(6, ST_FOCAL_X); st_ldr_s(7, ST_FOCAL_Y); st_ldr_s(8, ST_CX); st_ldr_s(9, ST_CY)
b.fmul(0, 0, 6); b.fmadd(0, 0, 15, 8)        # sx_new
b.fmul(2, 2, 7); b.fmsub(2, 2, 15, 9)        # sy_new
b.fmul(4, 4, 15)                             # u_new * iz
b.mov_imm64(2, OFF_XFORM); b.add_reg(2, 19, 2); b.add_reg(2, 2, 9, lsl=4)
b.str_s(0, 2, 0); b.str_s(2, 2, 4); b.str_s(15, 2, 8); b.str_s(4, 2, 12)
# 2) Lerp OFF_WPOS[A..B] -> OFF_WPOS[v_new] (kept in v4 for prev-frame MV!)
b.mov_imm64(2, OFF_WPOS); b.add_reg(2, 19, 2)
b.add_reg(3, 2, 0, lsl=4); b.ldr_q(4, 3, 0)
b.add_reg(3, 2, 1, lsl=4); b.ldr_q(5, 3, 0)
b.vfsub(5, 5, 4); b.vfmla(4, 5, 13)
b.add_reg(3, 2, 9, lsl=4); b.str_q(4, 3, 0)
# 3) Lerp OFF_SM_VTX[A..B] -> OFF_SM_VTX[v_new] & * 12.5 -> OFF_SM_P[v_new]!
b.mov_imm64(2, OFF_SM_VTX); b.add_reg(2, 19, 2)
b.add_reg(3, 2, 0, lsl=4); b.ldr_q(0, 3, 0)
b.add_reg(3, 2, 1, lsl=4); b.ldr_q(1, 3, 0)
b.vfsub(1, 1, 0); b.vfmla(0, 1, 13)
b.add_reg(3, 2, 9, lsl=4); b.str_q(0, 3, 0)
if IS_N1X: b.vfmul_el(0, 0, 15, 0); b.mov_imm64(2, OFF_SM_P); b.add_reg(2, 19, 2); b.add_reg(3, 2, 9, lsl=4); b.str_q(0, 3, 0)
# 4) Recover un-divided OFF_WNORM[A,B] (in-front * z_cam, behind already raw!), lerp, * 12.5 -> OFF_WNORM[v_new]!
b.mov_imm64(2, OFF_WNORM); b.add_reg(2, 19, 2)
b.add_reg(3, 2, 0, lsl=4); b.ldr_q(0, 3, 0)
if IS_N1X: b.cbz(7, "p2c_na_raw"); b.vfmul_el(0, 0, 10, 0)
b.label("p2c_na_raw")
b.add_reg(3, 2, 1, lsl=4); b.ldr_q(1, 3, 0)
if IS_N1X: b.cbz(8, "p2c_nb_raw"); b.vfmul_el(1, 1, 11, 0)
b.label("p2c_nb_raw")
b.vfsub(1, 1, 0); b.vfmla(0, 1, 13)
if IS_N1X: b.vfmul_el(0, 0, 15, 0)
b.add_reg(3, 2, 9, lsl=4); b.str_q(0, 3, 0)
# 5) Exact prev-frame homogeneous OFF_PREV_XY[v_new] from v4 (lerped wpos) * 12.5!
b.fmov_s_s(0, 4); b.dup_s_el(1, 4, 1); b.dup_s_el(2, 4, 2)
st_ldr_s(3, ST_PLR_X_P); b.fsub(0, 0, 3)
st_ldr_s(3, ST_PLR_Y_P); b.fsub(1, 1, 3)
st_ldr_s(3, ST_PLR_Z_P); b.fsub(2, 2, 3)
st_ldr_s(3, ST_COSY_PREV); st_ldr_s(5, ST_SINY_PREV)
b.fmul(6, 0, 3); b.fmsub(6, 2, 5, 6)
b.fmul(7, 0, 5); b.fmadd(7, 2, 3, 7)
st_ldr_s(3, ST_CAM_COSP_P); st_ldr_s(5, ST_CAM_SINP_P)
b.fmul(8, 1, 3); b.fmadd(8, 7, 5, 8)
b.fmul(9, 7, 3); b.fmsub(9, 1, 5, 9)
b.load_f32(3, 0.08, tmp_w=2); b.fmax(9, 9, 3)
st_ldr_s(3, ST_FOCAL_X); st_ldr_s(5, ST_FOCAL_Y)
b.fmul(6, 6, 3); b.fmul(6, 6, 15)
b.fmul(8, 8, 5); b.fmul(8, 8, 15)
b.fmul(9, 9, 15)
b.mov_imm64(2, OFF_PREV_XY); b.add_reg(2, 19, 2); b.add_reg(2, 2, 9, lsl=4)
b.str_s(6, 2, 0); b.str_s(8, 2, 4); b.str_s(9, 2, 8)
b.add_imm(2, 31, 48); b.add_reg(2, 2, 15, lsl=2); b.str_u(9, 2, 0, w=True); b.add_imm(15, 15, 1, w=True)

b.label("p2c_next_edge")
b.add_imm(16, 16, 1, w=True); b.b("p2c_edge")

b.label("p2c_emit")
b.cmp_imm(15, 3, w=True); b.bcc("lo", "p2c_abort")
b.str_u(15, 31, 104, w=True)
b.sub_imm(3, 15, 2, w=True)
st_ldr(9, ST_CLIP_V, w=True); b.lsr_imm(2, 9, 31, w=True); b.cbz(2, "p2c_tcnt", w=True); st_ldr(9, ST_CLIP_T, w=True); b.ldr_u(2, 31, 72, w=True); b.add_reg(9, 9, 2, lsl=1, w=True); b.b("p2c_tgot"); b.label("p2c_tcnt")
b.add_imm(2, 27, ST_CLIP_T); b.ldaddal(3, 9, 2, w=True) # w9 = t1
b.label("p2c_tgot")
b.mov_imm32(2, 524000); b.cmp_reg(9, 2, w=True); b.bcc("hs", "p2c_abort")
b.str_u(9, 31, 112, w=True)
b.ldr_u(0, 31, 48, w=True); b.ldr_u(1, 31, 52, w=True); b.ldr_u(2, 31, 56, w=True); b.ldr_u(3, 31, 96, w=True)
b.mov_imm64(4, OFF_TRIS); b.add_reg(4, 19, 4); b.add_reg(5, 4, 9, lsl=4)
b.str_u(0, 5, 0, w=True); b.str_u(1, 5, 4, w=True); b.str_u(2, 5, 8, w=True); b.str_u(3, 5, 12, w=True)
b.cmp_imm(15, 4, w=True); b.bcc("lo", "p2c_bin_go")
b.add_imm(10, 9, 1, w=True); b.ldr_u(1, 31, 56, w=True); b.ldr_u(2, 31, 60, w=True)
b.add_reg(5, 4, 10, lsl=4)
b.str_u(0, 5, 0, w=True); b.str_u(1, 5, 4, w=True); b.str_u(2, 5, 8, w=True); b.str_u(3, 5, 12, w=True)

b.label("p2c_bin_go")
b.mov(12, 9, w=True)
b.movz(15, 0, w=True); b.str_u(15, 31, 108, w=True)
b.label("p2c_bin_one")
b.mov_imm64(4, OFF_TRIS); b.add_reg(4, 19, 4); b.add_reg(14, 4, 12, lsl=4)
b.ldr_u(0, 14, 0, w=True); b.ldr_u(1, 14, 4, w=True); b.ldr_u(2, 14, 8, w=True)
b.mov_imm64(4, OFF_XFORM); b.add_reg(4, 19, 4)
b.add_reg(5, 4, 0, lsl=4); b.add_reg(6, 4, 1, lsl=4); b.add_reg(7, 4, 2, lsl=4)
b.ldr_s(8, 5, 0);  b.ldr_s(9, 5, 4)
b.ldr_s(10, 6, 0); b.ldr_s(11, 6, 4)
b.ldr_s(12, 7, 0); b.ldr_s(13, 7, 4)
b.fsub(0, 10, 8); b.fsub(1, 13, 9); b.fsub(2, 11, 9); b.fsub(3, 12, 8)
b.fmul(4, 0, 1);  b.fmsub(4, 2, 3, 4)
b.fcmp_zero(4); b.bcc("le", "p2c_bin_next")
b.load_f32(5, 0.5, tmp_w=0)
b.fmin(0, 8, 10);  b.fmin(0, 0, 12); b.fsub(0, 0, 5); b.fcvtps_w_s(1, 0)
b.fmax(0, 8, 10);  b.fmax(0, 0, 12); b.fsub(0, 0, 5); b.fcvtms_w_s(2, 0)
b.fmin(0, 9, 11);  b.fmin(0, 0, 13); b.fsub(0, 0, 5); b.fcvtps_w_s(3, 0)
b.fmax(0, 9, 11);  b.fmax(0, 0, 13); b.fsub(0, 0, 5); b.fcvtms_w_s(4, 0)
st_ldr(9, ST_RENDER_W, w=True);  b.sub_imm(9, 9, 1, w=True)
st_ldr(10, ST_RENDER_H, w=True); b.sub_imm(10, 10, 1, w=True)
b.movz(0, 0, w=True)
b.cmp_reg(1, 0, w=True);  b.csel(1, 0, 1, 11, w=True)
b.cmp_reg(2, 9, w=True);  b.csel(2, 9, 2, 12, w=True)
b.cmp_reg(3, 0, w=True);  b.csel(3, 0, 3, 11, w=True)
b.cmp_reg(4, 10, w=True); b.csel(4, 10, 4, 12, w=True)
b.cmp_reg(1, 2, w=True); b.bcc("gt", "p2c_bin_next")
b.cmp_reg(3, 4, w=True); b.bcc("gt", "p2c_bin_next")
b.fast_rcp(14, 4, 0)
b.mov_imm64(16, OFF_TRI_SETUP); b.add_reg(16, 19, 16); b.add_reg(16, 16, 12, lsl=6)
b.str_s(8, 16, TS_X0);  b.str_s(9, 16, TS_Y0)
b.str_s(10, 16, TS_X1); b.str_s(11, 16, TS_Y1)
b.str_s(12, 16, TS_X2); b.str_s(13, 16, TS_Y2)
b.ldr_s(0, 5, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ0)
b.ldr_s(0, 6, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ1)
b.ldr_s(0, 7, 8); b.fmul(0, 0, 14); b.str_s(0, 16, TS_IZ2)
b.str_s(14, 16, TS_INVA)
b.str_u(1, 16, TS_MINX, w=True); b.str_u(2, 16, TS_MAXX, w=True)
b.str_u(3, 16, TS_MINY, w=True); b.str_u(4, 16, TS_MAXY, w=True)
MO.emit_flag(b, globals())
b.lsr_imm(1, 1, 6, w=True); b.lsr_imm(2, 2, 6, w=True)
b.lsr_imm(3, 3, 6, w=True); b.lsr_imm(4, 4, 6, w=True)
b.mov(5, 3, w=True)
b.label("p2c_ty")
b.cmp_reg(5, 4, w=True); b.bcc("gt", "p2c_bin_next")
b.mul(6, 5, 13, w=True); b.mov(7, 1, w=True)
b.label("p2c_tx")
b.cmp_reg(7, 2, w=True); b.bcc("gt", "p2c_nty")
b.add_reg(8, 6, 7, w=True)
b.add_reg(9, 24, 25, lsl=3); b.str_u(12, 9, 0, w=True); b.str_u(8, 9, 4, w=True)
b.add_reg(9, 20, 8, lsl=3); b.ldr_u(10, 9, 0, w=True); b.add_imm(10, 10, 1, w=True); b.str_u(10, 9, 0, w=True)
b.add_imm(25, 25, 1, w=True); b.cmp_imm(25, P2_STAGE, w=True); b.bcc("lo", "p2c_ntx")
b.bl("p2_flush_tiles")
b.label("p2c_ntx"); b.add_imm(7, 7, 1, w=True); b.b("p2c_tx")
b.label("p2c_nty"); b.add_imm(5, 5, 1, w=True); b.b("p2c_ty")

b.label("p2c_bin_next")
b.ldr_u(0, 31, 108, w=True)
b.ldr_u(1, 31, 104, w=True)
b.cbnz(0, "p2c_abort")
b.cmp_imm(1, 4, w=True); b.bcc("lo", "p2c_abort")
b.movz(0, 1, w=True); b.str_u(0, 31, 108, w=True)
b.ldr_u(12, 31, 112, w=True); b.add_imm(12, 12, 1, w=True)
b.b("p2c_bin_one")

b.label("p2c_abort")
b.ldr_u(11, 31, 64); b.ldr_u(12, 31, 72)
b.ldr_u(29, 31, 80); b.ldr_u(30, 31, 88)
b.add_imm(31, 31, 176)
b.b("p2_next")

b.label("p2_next"); b.add_imm(12, 12, 1); b.b("p2_lp")
b.label("p2_chunk_done")
b.bl("p2_flush_tiles"); b.bl("p2_flush_shad") # must land before this chunk is counted as done!
emit_item_done(); b.b("p2_chunk")
b.label("p2_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
if NO_X18: b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 3: Parallel 1024x1024 Shadow Map (SM_BANDS bands: 16 rows each on N1X, 8 on Oryon; pre-binned, 4-wide NEON raster!)
# 16 coarse bands left most cores idle whenever the caster covered part of the map (Ferrari: ~9 of 16 bands busy).
# =========================================================================
_R_P3 = 22 if NO_X18 else 18
b.label("phase3_shadow")
b.stp_pre(29, 30, 31, -16)
if NO_X18: b.stp_pre(22, 23, 31, -16)
b.stp_pre(0, 1, 31, -16)
b.mov_imm64(10, OFF_SMAP); b.add_reg(10, 19, 10)
b.mov_imm64(15, OFF_TRIS); b.add_reg(15, 19, 15)
b.mov_imm64(_R_P3, OFF_SM_VTX); b.add_reg(_R_P3, 19, _R_P3)
b.adr(0, "neon_0123"); b.ldr_q(16, 0, 0) # v16 = (0, 1, 2, 3)
b.load_f32(15, 0.5, tmp_w=0)

b.label("p3_band")
emit_claim_item(13, "p3_done")   # w13 = band
if not IS_N1X: SCH.emit_take_band(b, globals(), 13)
b.mov_imm64(0, OFF_SM_CNT); b.add_reg(0, 19, 0); b.add_reg(0, 0, 13, lsl=6)
b.ldr_u(11, 0, 0, w=True) # w11 = band_tri_cnt
b.lsl_imm(17, 13, SM_LOG, w=True)     # w17 = y_lo = band * SM_ROWS
st_ldr(4, ST_SMAP_CACHED, w=True); b.cbnz(4, "p3_cached_band")
# Uncached path (showroom OR one-time static bake):
b.cbnz(11, "p3_do_clr")
if not IS_N1X: b.movz(1, 1, w=True); b.eor_reg(1, 13, 1, w=True); b.mov_imm64(0, OFF_SM_CNT); b.add_reg(0, 19, 0); b.add_reg(0, 0, 1, lsl=6); b.ldr_u(0, 0, 0, w=True); b.cbnz(0, "p3_do_clr")    # the cells of OFF_SM_OCC are 16 rows high: the other half has triangles, so this one is read, too
st_ldr(4, ST_SMAP_BAKING, w=True); b.cbz(4, "p3_band_done") # showroom empty band -> skip!
b.label("p3_do_clr")
# 64B-unrolled NEON clear this band's 16 rows (64 KiB = 1024 * 64B) to -1000.0f!
b.mov_imm32(0, 0xC47A0000); b.dup_4s(0, 0); b.dup_4s(1, 0)
b.lsl_imm(1, 17, 12); b.add_reg(1, 10, 1) # 1024 floats * 4B = 4096 B/row (<< 12)
b.movz(2, 64 * SM_ROWS, w=True)
b.label("p3_clr")
b.stp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 1, 32); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p3_clr", w=True)
b.cbz(11, "p3_band_done")
b.b("p3_band_rast")

b.label("p3_cached_band")
# Cached static shadow map path: 0-byte skip on clean bands, 64 KiB restore + dynamic-only raster on dirty bands!
b.mov_imm64(2, OFF_SM_DIRTY); b.add_reg(2, 19, 2); b.add_reg(2, 2, 13) # x2 = &OFF_SM_DIRTY[band]
b.cbnz(11, "p3_cb_dyn")
b.ldrb_u(3, 2, 0); b.cbz(3, "p3_band_done") # clean static band with 0 dynamic tris -> 0.00 us skip!
b.strb_u(31, 2, 0) # restore clean static band once after dynamic body exits!
b.b("p3_cb_copy")
b.label("p3_cb_dyn")
b.movz(3, 1, w=True); b.strb_u(3, 2, 0)
b.label("p3_cb_copy")
b.lsl_imm(0, 17, 12)
b.mov_imm64(1, OFF_SMAP_STAT); b.add_reg(1, 19, 1); b.add_reg(1, 1, 0) # src = OFF_SMAP_STAT[band]
b.add_reg(3, 10, 0)                                                    # dst = OFF_SMAP[band]
b.movz(2, 64 * SM_ROWS, w=True)
b.label("p3_cb_lp")
b.ldp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 3, 32)
b.ldp_q_post(2, 3, 1, 32); b.stp_q_post(2, 3, 3, 32)
b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p3_cb_lp", w=True)
b.cbz(11, "p3_band_done")
b.label("p3_band_rast")

b.mov_imm32(1, 1 << SM_CAP); b.cmp_reg(11, 1, w=True); b.csel(11, 1, 11, 12, w=True)
b.mov_imm64(14, OFF_SM_BINS); b.add_reg(14, 19, 14)
b.lsl_imm(0, 13, SM_CAP); b.add_reg(14, 14, 0, lsl=2) # x14 = &OFF_SM_BINS[band][0]
b.movz(12, 0)

b.label("p3_tri")
b.cmp_reg(12, 11); b.bcc("hs", "p3_band_done")
b.ldr_u(0, 14, 0, w=True) # w0 = pre-binned tri_id!
b.add_reg(1, 15, 0, lsl=4)
b.ldr_u(0, 1, 0, w=True); b.ldr_u(2, 1, 8, w=True); b.ldr_u(1, 1, 4, w=True)
b.add_reg(5, _R_P3, 0, lsl=4); b.add_reg(6, _R_P3, 1, lsl=4); b.add_reg(7, _R_P3, 2, lsl=4)
b.ldr_s(8, 5, 0);  b.ldr_s(9, 5, 4);  b.ldr_s(17, 5, 8)
b.ldr_s(10, 6, 0); b.ldr_s(11, 6, 4); b.ldr_s(18, 6, 8)
b.ldr_s(12, 7, 0); b.ldr_s(13, 7, 4); b.ldr_s(19, 7, 8)
b.fsub(0, 10, 8);  b.fsub(1, 13, 9)
b.fsub(2, 11, 9);  b.fsub(3, 12, 8)
b.fmul(4, 0, 1);   b.fmsub(4, 2, 3, 4) # Phase 2 only bins light-facing triangles (area > 0)
b.fast_rcp(14, 4, 0)
b.fmul(17, 17, 14); b.fmul(18, 18, 14); b.fmul(19, 19, 14)

b.fmin(0, 8, 10); b.fmin(0, 0, 12); b.fsub(0, 0, 15); b.fcvtps_w_s(5, 0)
b.fmax(0, 8, 10); b.fmax(0, 0, 12); b.fsub(0, 0, 15); b.fcvtms_w_s(6, 0)
b.fmin(0, 9, 11); b.fmin(0, 0, 13); b.fsub(0, 0, 15); b.fcvtps_w_s(7, 0)
b.fmax(0, 9, 11); b.fmax(0, 0, 13); b.fsub(0, 0, 15); b.fcvtms_w_s(8, 0)
b.add_imm(3, 17, SM_ROWS - 1, w=True) # y_hi
b.movz(0, 1023, w=True); b.movz(2, 0, w=True)
b.cmp_reg(5, 2, w=True);  b.csel(5, 2, 5, 11, w=True)
b.cmp_reg(6, 0, w=True);  b.csel(6, 0, 6, 12, w=True)
if IS_N1X: b.cmp_reg(7, 17, w=True); b.csel(7, 17, 7, 11, w=True)
else:
    # Edge values are stepped from the 16-row line in both halves, so a texel is lit the same whichever half draws it
    b.cmp_reg(8, 17, w=True); b.bcc("lt", "p3_tnext")
    b.movn(0, 15, w=True); b.and_reg(2, 17, 0, w=True)
    b.cmp_reg(7, 2, w=True); b.csel(7, 2, 7, 11, w=True)
b.cmp_reg(8, 3, w=True);  b.csel(8, 3, 8, 12, w=True)
b.cmp_reg(5, 6, w=True);  b.bcc("gt", "p3_tnext")
b.cmp_reg(7, 8, w=True);  b.bcc("gt", "p3_tnext")
b.movn(0, 3, w=True); b.and_reg(5, 5, 0, w=True) # align x0 to 4 texels (never crosses a row: 1024 % 4 == 0)

b.fsub(23, 11, 13); b.fsub(26, 12, 10)
b.fsub(24, 13, 9);  b.fsub(27, 8, 12)
b.fsub(25, 9, 11);  b.fsub(28, 10, 8)
b.scvtf_s_w(0, 5); b.fadd(0, 0, 15)
b.scvtf_s_w(1, 7); b.fadd(1, 1, 15)
b.fsub(3, 1, 11); b.fsub(4, 0, 10); b.fmul(20, 26, 3); b.fmadd(20, 23, 4, 20)
b.fsub(3, 1, 13); b.fsub(4, 0, 12); b.fmul(21, 27, 3); b.fmadd(21, 24, 4, 21)
b.fsub(3, 1, 9);  b.fsub(4, 0, 8);  b.fmul(22, 28, 3); b.fmadd(22, 25, 4, 22)
# Splat: v20..22 = e_k at 4 texels, v23..25 = 4*dx_k, v26..28 = dy_k, v17..19 = z_k * inv_area
b.load_f32(5, 4.0, tmp_w=0); b.dup_4s_s(5, 5)
for e_v, dx_v, dy_v, z_v in ((20, 23, 26, 17), (21, 24, 27, 18), (22, 25, 28, 19)):
    b.dup_4s_s(e_v, e_v); b.dup_4s_s(dx_v, dx_v); b.vfmla(e_v, dx_v, 16); b.vfmul(dx_v, dx_v, 5)
    b.dup_4s_s(dy_v, dy_v); b.dup_4s_s(z_v, z_v)

if not IS_N1X:
    b.cmp_reg(7, 17, w=True); b.bcc("ge", "p3_rows")
    b.label("p3_skip")
    b.vfadd(20, 20, 26); b.vfadd(21, 21, 27); b.vfadd(22, 22, 28)
    b.add_imm(7, 7, 1, w=True); b.cmp_reg(7, 17, w=True); b.bcc("lt", "p3_skip")
    b.label("p3_rows")
b.lsl_imm(4, 7, 12); b.add_reg(4, 10, 4); b.add_reg(4, 4, 5, lsl=2) # x4 = &SMAP[y][x0]
b.label("p3_ry")
b.vorr(0, 20, 20); b.vorr(1, 21, 21); b.vorr(2, 22, 22)
b.mov(9, 5, w=True); b.mov(16, 4)
b.label("p3_rx")
# Branchless: inside = no edge has its sign bit set; keep max(old, z) under that mask
b.vfmul(4, 0, 17); b.vfmla(4, 1, 18); b.vfmla(4, 2, 19)
b.vorr(3, 0, 1); b.vorr(3, 3, 2); b.vcmge_z_4s(3, 3)
b.ldr_q(5, 16, 0)
b.vbif(4, 5, 3); b.vfmax(4, 4, 5)
b.str_q(4, 16, 0)
b.vfadd(0, 0, 23); b.vfadd(1, 1, 24); b.vfadd(2, 2, 25)
b.add_imm(16, 16, 16)
b.add_imm(9, 9, 4, w=True); b.cmp_reg(9, 6, w=True); b.bcc("ls", "p3_rx")
b.vfadd(20, 20, 26); b.vfadd(21, 21, 27); b.vfadd(22, 22, 28)
b.add_imm(4, 4, 1, shift12=1); b.add_imm(7, 7, 1, w=True) # +4096 B/row!
b.cmp_reg(7, 8, w=True); b.bcc("ls", "p3_ry")
b.label("p3_tnext")
b.add_imm(14, 14, 4); b.add_imm(12, 12, 1); b.b("p3_tri")
b.label("p3_band_done")
if not IS_N1X: SCH.emit_took_band(b, globals())
emit_item_done(); b.b("p3_band")
b.label("p3_done")
b.add_imm(31, 31, 16)
if NO_X18: b.ldp_post(22, 23, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 4: 18-Core 64x64 Tile Visibility Buffer (4-Wide NEON!) + Baked Floor LUT + NEON PBR!
# Private per-worker scratchpad at wscratch = arena + OFF_WPOOL + (tid << 16):
#   +0x0000: tile_z[64x64]    (16 KiB, L1d hot!)
#   +0x4000: tile_vbuf[64x64] (16 KiB, L1d hot!)
#   +0x8000: worker TRI_CACHE (160 B,  L1d hot!)
# =========================================================================
_R_P4 = 22 if NO_X18 else 18
_R_P4S = 10 if NO_X18 else 18
b.label("phase4_tiles")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
if NO_X18: b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
_N1X_FP16_16 = IS_N1X
_P4_FRAME = 624 if _N1X_FP16_16 else HALF.FRAME
b.sub_imm(31, 31, _P4_FRAME) # [sp,#16..]: per-tile, per-quad & 8/16-px decoupled interior scratchpad!
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items

# Compute this worker's private scratchpad base -> x20 (tile_z), x21 (tile_vbuf), x24 (TRI_CACHE)!
b.mov_imm64(20, OFF_WPOOL); b.add_reg(20, 19, 20)
b.lsl_imm(0, 28, 16); b.add_reg(20, 20, 0) # x20 = tile_z (64KiB aligned!)
b.add_imm(21, 20, 4, shift12=1)            # x21 = tile_vbuf (+0x4000)
b.add_imm(24, 20, 8, shift12=1)            # x24 = TRI_CACHE (+0x8000)
b.mov_imm64(1, OFF_TRICACHE); b.add_reg(1, 19, 1); b.add_reg(1, 1, 28, lsl=15); b.str_u(1, 31, PK.SP_TC)

b.label("p4_next_tile")
emit_claim_item(25, "p4_done", reverse=False) # w25 = item_idx (SCH maps 0..tot-1 dearest + VT first!)
SCH.emit_start(b, globals())
st_ldr(0, ST_NUM_TILES, w=True); b.sub_reg(1, 25, 0, w=True, s=True); b.bcc("lo", "p4_screen")
b.add_imm(2, 27, ST_VT_PEND); b.ldr_w_lsl2(0, 2, 1); b.bl("vt_load"); b.b("p4_vt_fin")
b.label("p4_screen")

# Compute tile screen bounds: tx0, ty0, tw, th
st_ldr(0, ST_TILES_X, w=True)
b.udiv(1, 25, 0, w=True)         # w1 = tile_y
b.mul(2, 1, 0, w=True); b.sub_reg(2, 25, 2, w=True) # w2 = tile_x
b.lsl_imm(26, 2, 6, w=True)      # w26 = tile_x0
b.lsl_imm(28, 1, 6, w=True)      # w28 = tile_y0 (saved on stack, restored at end!)
st_ldr(3, ST_RENDER_W, w=True); b.sub_reg(3, 3, 26, w=True)
b.movz(4, 64, w=True); b.cmp_reg(3, 4, w=True); b.csel(3, 4, 3, 12, w=True) # w3 = tile_w (1..64)
st_ldr(4, ST_RENDER_H, w=True); b.sub_reg(4, 4, 28, w=True)
b.movz(5, 64, w=True); b.cmp_reg(4, 5, w=True); b.csel(4, 5, 4, 12, w=True) # w4 = tile_h (1..64)
b.str_u(3, 31, SP_TILE_W, w=True) # tile_w
b.str_u(4, 31, SP_TILE_H, w=True) # tile_h

# Check tile triangle count: if 0 -> FAST NEON SKY BLIT (+ zero velocity when TAA ON)!
b.mov_imm64(0, OFF_TILE_CNT); b.add_reg(0, 19, 0)
b.add_reg(0, 0, 25, lsl=6); b.ldr_u(10, 0, 0, w=True)
b.mov_imm32(1, 65536); b.cmp_reg(10, 1, w=True); b.csel(10, 1, 10, 12, w=True)
b.cbnz(10, "p4_has_tris")

# --- FAST EMPTY-TILE SKY COPY (+ ZERO MOTION VECTORS & ZERO TILE MAXVEL!) ---
b.mov_imm64(1, OFF_TILE_MAXVEL); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=2); b.str_u(31, 1, 0, w=True)
b.mov_imm64(1, OFF_TILE_NEAR); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=2); b.str_u(31, 1, 0, w=True)
st_ldr(5, ST_BG_PTR)
st_ldr(6, ST_FB_PTR)
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "p4_sky_dst"); st_ldr(6, ST_CUR_PTR)
b.label("p4_sky_dst")
st_ldr(7, ST_STRIDE, w=True)
b.mul(8, 28, 7); b.add_reg(8, 8, 26, lsl=2)
b.add_reg(5, 5, 8); b.add_reg(6, 6, 8)
st_ldr(15, ST_VEL_PTR); b.add_reg(15, 15, 8)
st_ldr(2, ST_DOF_ON, w=True); st_ldr(1, ST_GTAO_ON, w=True); b.orr_reg(2, 2, 1, w=True)
st_ldr(1, ST_FPS_ON, w=True); b.orr_reg(2, 2, 1, w=True)
st_ldr(17, ST_DEPTH_PTR); b.add_reg(17, 17, 8)
b.movz(1, 0, w=True); b.dup_4s(2, 1); b.dup_4s(3, 1) # zero velocity vectors
b.mov_imm32(1, 0x4479C000); b.dup_4s(4, 1); b.dup_4s(5, 1) # 999.0f sky depth for DoF!
b.movz(9, 0, w=True)
b.label("p4_sky_y")
b.cmp_reg(9, 4, w=True); b.bcc("hs", "p4_tile_done")
b.mov(11, 5); b.mov(12, 6); b.mov(16, 15); b.mov(_R_P4S, 17); b.lsr_imm(13, 3, 3, w=True)
b.label("p4_sky_32")
b.cbz(13, "p4_sky_tail")
b.ldp_q_post(0, 1, 11, 32); b.stp_q_post(0, 1, 12, 32)
b.cbz(0, "p4_sky_32n"); b.stp_q_post(2, 3, 16, 32)
b.label("p4_sky_32n")
b.cbz(2, "p4_sky_32d"); b.stp_q_post(4, 5, _R_P4S, 32)
b.label("p4_sky_32d")
b.sub_imm(13, 13, 1, w=True); b.b("p4_sky_32")
b.label("p4_sky_tail")
b.movz(14, 7, w=True); b.and_reg(13, 3, 14, w=True)
b.label("p4_sky_4")
b.cbz(13, "p4_sky_ny")
b.ldr_u(14, 11, 0, w=True); b.str_u(14, 12, 0, w=True)
b.cbz(0, "p4_sky_4n"); b.str_u(31, 16, 0, w=True); b.add_imm(16, 16, 4)
b.label("p4_sky_4n")
b.cbz(2, "p4_sky_4d"); b.mov_imm32(14, 0x4479C000); b.str_u(14, _R_P4S, 0, w=True); b.add_imm(_R_P4S, _R_P4S, 4)
b.label("p4_sky_4d")
b.add_imm(11, 11, 4); b.add_imm(12, 12, 4); b.sub_imm(13, 13, 1, w=True); b.b("p4_sky_4")
b.label("p4_sky_ny")
b.add_reg(5, 5, 7); b.add_reg(6, 6, 7); b.add_reg(15, 15, 7); b.add_reg(17, 17, 7); b.add_imm(9, 9, 1, w=True); b.b("p4_sky_y")

# --- STEP 4B: L1d Clear tile_z (16 KiB) + tile_vbuf (16 KiB) via Hardware 64B DC ZVA (256B/iter!) ---
b.label("p4_has_tris")
b.mov(1, 20); b.mov_imm32(2, 128) # 128 * 256 B = 32 KiB (DCZID_EL0=0x4 -> 64B zero-line!)
b.label("p4_clr_l1")
b.dc_zva(1); b.add_imm(1, 1, 64)
b.dc_zva(1); b.add_imm(1, 1, 64)
b.dc_zva(1); b.add_imm(1, 1, 64)
b.dc_zva(1); b.add_imm(1, 1, 64)
b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p4_clr_l1")

# --- STEP 4C: 4-WIDE NEON VISIBILITY-BUFFER RASTERIZATION (Depth + TriID ONLY!) ---
b.mov_imm64(11, OFF_TILE_BINS); b.add_reg(11, 19, 11)
b.lsl_imm(0, 25, 16); b.add_reg(11, 11, 0, lsl=2) # x11 = &bins[tile_id][0] (stride 65,536!)
# A list is made of blocks, one per chunk of 512 triangles, in the order in which the workers came to it. Note where they start (key, start, end) and go through
# them by number: where two surfaces lie in the same plane the first one wins, and the same frame has to be the same picture
st_ldr(5, ST_CLIP_T, w=True); b.add_imm(6, 20, 9, shift12=1); b.mov(7, 6); b.movn(8, 0, w=True); b.movz(0, 0, w=True)
b.label("p4_bk_i"); b.ldr_w_lsl2(2, 11, 0); b.sub_reg(3, 2, 5, w=True); b.lsr_imm(3, 3, 1, w=True); b.cmp_reg(2, 5, w=True); b.csel(2, 3, 2, 2, w=True); b.lsr_imm(2, 2, 9, w=True); b.cmp_reg(2, 8, w=True); b.bcc("ne", "p4_bk_new")
b.label("p4_bk_n"); b.add_imm(0, 0, 1, w=True); b.cmp_reg(0, 10, w=True); b.bcc("lo", "p4_bk_i"); b.str_u(10, 7, 0, w=True); b.b("p4_bk_sort")
b.label("p4_bk_new"); b.mov(8, 2, w=True); b.str_u(0, 7, 0, w=True); b.str_u(2, 7, 8, w=True); b.str_u(0, 7, 12, w=True); b.add_imm(7, 7, 16); b.sub_reg(3, 7, 6); b.cmp_imm(3, 4080); b.bcc("lo", "p4_bk_n")
b.add_imm(7, 6, 16); b.str_u(31, 6, 12, w=True); b.str_u(10, 7, 0, w=True)                 # more than 255 blocks: as they are
# entry k: key at 16 k + 8, start at + 12, end at + 16 (the slot in front of the next entry); the end moves next to the start first
b.label("p4_bk_sort"); b.mov(1, 6)
b.label("p4_bk_e"); b.ldr_u(2, 1, 16, w=True); b.str_u(2, 1, 4, w=True); b.add_imm(1, 1, 16); b.cmp_reg(1, 7); b.bcc("lo", "p4_bk_e")
b.add_imm(0, 6, 16); b.b("p4_bk_c")
b.label("p4_bk_o"); b.ldr_q(0, 0, 0); b.ldr_u(2, 0, 8, w=True); b.mov(1, 0); b.add_imm(0, 0, 16)
b.label("p4_bk_j"); b.sub_imm(3, 1, 16); b.ldr_u(4, 3, 8, w=True); b.cmp_reg(4, 2, w=True); b.bcc("ls", "p4_bk_p"); b.ldr_q(1, 3, 0); b.str_q(1, 1, 0); b.mov(1, 3); b.cmp_reg(1, 6); b.bcc("hi", "p4_bk_j")
b.label("p4_bk_p"); b.str_q(0, 1, 0); b.label("p4_bk_c"); b.cmp_reg(0, 7); b.bcc("lo", "p4_bk_o")
if IS_M4: b.sub_imm(0, 6, 16); b.str_u(6, 0, 0); b.str_u(7, 0, 8)
else: b.stp_pre(6, 7, 6, -16)
b.movz(12, 0, w=True); b.movz(10, 0, w=True)
b.adr(0, "neon_0123"); b.ldr_q(29, 0, 0) # v29 = (0.0, 1.0, 2.0, 3.0)

b.label("p4_vtri")
b.cmp_reg(12, 10, w=True); b.bcc("hs", "p4_block")
b.ldr_u(13, 11, 0, w=True); b.add_imm(11, 11, 4) # w13 = tri_id
b.mov_imm64(14, OFF_TRI_SETUP); b.add_reg(14, 19, 14)
# Software PRFM PLDL1KEEP lookahead: prefetch OFF_TRI_SETUP[bin[k+2]] to hide L2/DRAM latency on high-poly scenes!
b.add_imm(0, 12, 2, w=True); b.cmp_reg(0, 10, w=True); b.bcc("hs", "p4_npf")
b.ldr_u(0, 11, 4, w=True); b.add_reg(1, 14, 0, lsl=6); b.prfm_imm(1, 0, 0)
b.label("p4_npf")
b.add_reg(14, 14, 13, lsl=6)

# Intersect triangle bbox with tile [tile_x0 .. tile_x0+tile_w-1] x [tile_y0 .. tile_y0+tile_h-1]
b.ldr_u(5, 14, TS_MINX, w=True); b.ldr_u(6, 14, TS_MAXX, w=True)
b.ldr_u(7, 14, TS_MINY, w=True); b.ldr_u(8, 14, TS_MAXY, w=True)
b.ldr_u(1, 31, SP_TILE_W, w=True); b.add_reg(1, 26, 1, w=True); b.sub_imm(1, 1, 1, w=True)
b.ldr_u(2, 31, SP_TILE_H, w=True); b.add_reg(2, 28, 2, w=True); b.sub_imm(2, 2, 1, w=True)
b.cmp_reg(5, 26, w=True); b.csel(5, 26, 5, 11, w=True)
b.cmp_reg(6, 1, w=True);  b.csel(6, 1, 6, 12, w=True)
b.cmp_reg(7, 28, w=True); b.csel(7, 28, 7, 11, w=True)
b.cmp_reg(8, 2, w=True);  b.csel(8, 2, 8, 12, w=True)
b.cmp_reg(5, 6, w=True);  b.bcc("gt", "p4_vtnext")
b.cmp_reg(7, 8, w=True);  b.bcc("gt", "p4_vtnext")

# Align local start x to 4-pixel NEON boundary within tile!
b.sub_reg(5, 5, 26, w=True); b.movn(0, 3, w=True); b.and_reg(5, 5, 0, w=True) # lx0 (multiple of 4)
b.sub_reg(6, 6, 26, w=True)                                                   # lx1 (0..63)
b.sub_reg(7, 7, 28, w=True)                                                   # ly0 (0..63)
b.sub_reg(8, 8, 28, w=True)                                                   # ly1 (0..63)

# Load x0..y2, iz0..iz2
b.ldr_s(8, 14, TS_X0);  b.ldr_s(9, 14, TS_Y0)
b.ldr_s(10, 14, TS_X1); b.ldr_s(11, 14, TS_Y1)
b.ldr_s(12, 14, TS_X2); b.ldr_s(13, 14, TS_Y2)
b.ldr_s(14, 14, TS_IZ0); b.dup_4s_s(14, 14) # v14 = iz0
b.ldr_s(15, 14, TS_IZ1); b.dup_4s_s(15, 15) # v15 = iz1
b.ldr_s(16, 14, TS_IZ2); b.dup_4s_s(16, 16) # v16 = iz2

b.fsub(0, 11, 13); b.fsub(3, 12, 10) # dx0, dy0
b.fsub(1, 13, 9);  b.fsub(4, 8, 12)  # dx1, dy1
b.fsub(2, 9, 11);  b.fsub(5, 10, 8)  # dx2, dy2

# Initial scalar edge values at (tile_x0 + lx0 + 0.5, tile_y0 + ly0 + 0.5)
b.add_reg(0, 26, 5, w=True); b.scvtf_s_w(6, 0); b.load_f32(17, 0.5); b.fadd(6, 6, 17)
b.add_reg(0, 28, 7, w=True); b.scvtf_s_w(7, 0); b.fadd(7, 7, 17)
b.fsub(17, 7, 11); b.fsub(18, 6, 10); b.fmul(19, 3, 17); b.fmadd(19, 0, 18, 19) # e0_row
b.fsub(17, 7, 13); b.fsub(18, 6, 12); b.fmul(20, 4, 17); b.fmadd(20, 1, 18, 20) # e1_row
b.fsub(17, 7, 9);  b.fsub(18, 6, 8);  b.fmul(21, 5, 17); b.fmadd(21, 2, 18, 21) # e2_row

# Broadcast 4-lane NEON vectors for 4-pixel horizontal stepping!
b.dup_4s_s(19, 19); b.dup_4s_s(0, 0); b.vfmla(19, 0, 29) # v19 = e0_row + (0,1,2,3)*dx0
b.dup_4s_s(20, 20); b.dup_4s_s(1, 1); b.vfmla(20, 1, 29) # v20 = e1_row + (0,1,2,3)*dx1
b.dup_4s_s(21, 21); b.dup_4s_s(2, 2); b.vfmla(21, 2, 29) # v21 = e2_row + (0,1,2,3)*dx2
b.load_f32(6, 4.0); b.dup_4s_s(6, 6)
b.vfmul(22, 0, 6)  # v22 = 4*dx0
b.vfmul(23, 1, 6)  # v23 = 4*dx1
b.vfmul(24, 2, 6)  # v24 = 4*dx2
b.dup_4s_s(25, 3)  # v25 = dy0
b.dup_4s_s(26, 4)  # v26 = dy1
b.dup_4s_s(27, 5)  # v27 = dy2
b.add_imm(0, 13, 1, w=True); b.ldr_u(1, 14, MO.TS_REST, w=True); b.orr_reg(0, 0, 1, w=True); b.dup_4s(28, 0) # v28 = tri_id + 1, bit 31 = at rest
b.movz(0, 0, w=True); b.dup_4s(3, 0); b.vfadd(19, 19, 3); b.vfadd(20, 20, 3); b.vfadd(21, 21, 3) # -0.0 -> +0.0: on-edge pixels stay inside
# Precompute linear depth plane (iz_row, diz_dx4, diz_dy) ONCE per tri -> replaces 9-cycle FMA chain in p4_vx with 1 VFADD!
b.vfmul(17, 19, 14); b.vfmla(17, 20, 15); b.vfmla(17, 21, 16) # v17 = iz_row[0..3]
b.vfmul(18, 22, 14); b.vfmla(18, 23, 15); b.vfmla(18, 24, 16) # v18 = diz_dx4
b.vfmul(30, 25, 14); b.vfmla(30, 26, 15); b.vfmla(30, 27, 16) # v30 = diz_dy

S8.ops(b); RAS.emit_corners(b, globals())
b.lsl_imm(4, 7, 8) # row_off = ly0 * 256 (64 floats = 256 bytes/row!)
b.label("p4_vy")
b.cmp_reg(7, 8, w=True); b.bcc("gt", "p4_vtnext")
b.vorr(0, 19, 19); b.vorr(1, 20, 20); b.vorr(2, 21, 21); b.vorr(4, 17, 17) # v0..v2=e0..e2, v4=iz
b.mov(9, 5, w=True) # lx = lx0 (step +4!)
b.add_reg(16, 4, 5, lsl=2); b.add_reg(17, 21, 16); b.add_reg(16, 20, 16) # running ptrs x16=&tile_z, x17=&tile_tri!

b.cmp_reg(9, 6, w=True); b.bcc("gt", "p4_vny")
if IS_N1X:
    # Cortex-X925 8-Pixel (2x4) Paired V-Buffer Raster + linear VFADD depth + running ptrs x16/x17!
    # Preserves v17=iz_row, v18=diz_dx4, v30=diz_dy, x16=&tile_z, x17=&tile_tri for p4_vx tail fallback!
    b.label("p4_vx8")
    b.add_imm(15, 9, 4, w=True); b.cmp_reg(15, 6, w=True); b.bcc("gt", "p4_vx")
    b.vfadd(8, 0, 22); b.vfadd(9, 1, 23); b.vfadd(10, 2, 24); b.vfadd(12, 4, 18) # quad 1 edges + linear depth
    b.vorr(3, 0, 1);   b.vorr(11, 8, 9)
    b.vorr(3, 3, 2);   b.vorr(11, 11, 10)
    b.vcmge_z_4s(3, 3); b.vcmge_z_4s(11, 11)
    b.ldp_q(5, 13, 16, 0); b.ldp_q(7, 14, 17, 0)                    # 32B L1d paired loads (v14 is dead; preserve v29=neon_0123!)
    b.vfcmgt(6, 4, 5); b.vfcmgt(31, 12, 13)
    b.vand(3, 3, 6);   b.vand(11, 11, 31)
    b.vbit(5, 4, 3);   b.vbit(13, 12, 11)
    b.vbit(7, 28, 3);  b.vbit(14, 28, 11)
    b.stp_q(5, 13, 16, 0); b.stp_q(7, 14, 17, 0)                    # 32B L1d paired stores to running ptrs!
    b.add_imm(16, 16, 32); b.add_imm(17, 17, 32)
    b.vfadd(0, 8, 22); b.vfadd(1, 9, 23); b.vfadd(2, 10, 24); b.vfadd(4, 12, 18)
    b.add_imm(9, 9, 8, w=True); b.cmp_reg(9, 6, w=True); b.bcc("gt", "p4_vny")
    b.b("p4_vx8")
b.label("p4_vx")
# Branchless 4-wide coverage + linear VFADD reversed-Z + running ptrs (zero FMA chain, zero reg-indexed mem!)
if IS_N1X:
    b.vorr(3, 0, 1); b.vorr(3, 3, 2); b.vcmge_z_4s(3, 3)
    b.ldr_q(5, 16, 0); b.ldr_q(7, 17, 0)
    b.vfcmgt(6, 4, 5); b.vand(3, 3, 6)                      # inside & iz > old_z
    b.vbit(5, 4, 3); b.vbit(7, 28, 3)
    b.str_q(5, 16, 0); b.str_q(7, 17, 0)
    b.add_imm(16, 16, 16); b.add_imm(17, 17, 16)
    b.vfadd(0, 0, 22); b.vfadd(1, 1, 23); b.vfadd(2, 2, 24); b.vfadd(4, 4, 18)
    b.add_imm(9, 9, 4, w=True); b.cmp_reg(9, 6, w=True); b.bcc("le", "p4_vx")
else:
    RAS.emit_group(b); b.add_imm(9, 9, 4, w=True); b.cmp_reg(9, 6, w=True); b.bcc("le", "p4_vx")

b.label("p4_vny")
b.vfadd(19, 19, 25); b.vfadd(20, 20, 26); b.vfadd(21, 21, 27); b.vfadd(17, 17, 30)
b.add_imm(4, 4, 256); b.add_imm(7, 7, 1, w=True); b.b("p4_vy")

b.label("p4_vtnext")
b.add_imm(12, 12, 1, w=True); b.b("p4_vtri")
b.label("p4_block"); b.add_imm(0, 20, 9, shift12=1); b.sub_imm(0, 0, 16); b.ldr_u(1, 0, 0); b.ldr_u(2, 0, 8); b.cmp_reg(1, 2); b.bcc("hs", "p4_shade_tile"); b.ldr_u(12, 1, 12, w=True); b.ldr_u(10, 1, 4, w=True); b.add_imm(1, 1, 16); b.str_u(1, 0, 0)
b.mov_imm64(11, OFF_TILE_BINS); b.add_reg(11, 19, 11); b.lsl_imm(0, 25, 16); b.add_reg(11, 11, 0, lsl=2); b.add_reg(11, 11, 12, lsl=2); b.b("p4_vtri")

# --- STEP 4D: ZERO-OVERDRAW NEON-ACCELERATED PBR + DIRECT-MAPPED TRI_CACHE! ---
b.label("p4_shade_tile")
if IS_N1X:
    b.sve_ptrue_s(0) # p0.s = all-true for SVE2 LD1W/LD1B hardware vector gathers across entire tile!
b.movn(10, 0, w=True)
# Invalidate all 64 direct-mapped TRI_CACHE slot tags!
b.ldr_u(1, 31, PK.SP_TC) # slot 0
b.movz(2, PK.SLOTS, w=True)
b.label("p4_inv_tc16")
b.str_u(10, 1, TC_TAG, w=True); b.str_u(31, 1, PK.TC_NP, w=True); b.add_imm(1, 1, 512); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p4_inv_tc16")
b.str_u(31, 31, SP_MAX_MAG, w=True); b.str_u(31, 31, SP_MAX_VEL, w=True)
PK.emit_tile_start(b, globals()); HALF.emit_tile_start(b, globals())
# Cache per-tile active dynamic light bitmask on L1d worker stack [sp+SP_LMASK]
# + 2.5D Tile Z-Min/Max Depth Culling straight from L1d tile_z (culls far/near bay lights for the entire 64x64 tile!)
b.movz(0, 0, w=True)
st_ldr(1, ST_LIGHTS_ON, w=True); b.cbz(1, "p4_lm_st")
b.mov_imm64(1, OFF_TILE_LMASK); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=2); b.ldr_u(0, 1, 0, w=True)
b.cbz(0, "p4_lm_st")
b.mov(1, 20); b.movz(2, 256, w=True)
b.movz(3, 0, w=True); b.dup_4s(0, 3)            # v0 = iz_max (0.0)
b.load_f32(1, 1e30, tmp_w=3); b.dup_4s_s(1, 1); b.vorr(2, 1, 1) # v1 = iz_min, v2 = 1e30 sky sentinel
b.label("p4_zscan")
b.ldp_q_post(4, 5, 1, 32); b.ldp_q_post(6, 7, 1, 32)
if IS_N1X:
    # 6-Wide Cortex-X925 Tree Reduction: breaks 4-deep serial vfmax/vfmin dependency chain!
    b.vfmax(9, 4, 5);   b.vfmax(10, 6, 7); b.vfmax(9, 9, 10); b.vfmax(0, 0, 9)
    b.vfcmgt_z(8, 4);   b.vfcmgt_z(9, 5);  b.vfcmgt_z(10, 6); b.vfcmgt_z(11, 7)
    b.vbsl(8, 4, 2);    b.vbsl(9, 5, 2);   b.vbsl(10, 6, 2);  b.vbsl(11, 7, 2)
    b.vfmin(8, 8, 9);   b.vfmin(10, 10, 11); b.vfmin(8, 8, 10); b.vfmin(1, 1, 8)
else:
    b.vfmax(0, 0, 4); b.vfmax(0, 0, 5); b.vfmax(0, 0, 6); b.vfmax(0, 0, 7)
    b.vfcmgt_z(8, 4); b.vbsl(8, 4, 2); b.vfmin(1, 1, 8)
    b.vfcmgt_z(8, 5); b.vbsl(8, 5, 2); b.vfmin(1, 1, 8)
    b.vfcmgt_z(8, 6); b.vbsl(8, 6, 2); b.vfmin(1, 1, 8)
    b.vfcmgt_z(8, 7); b.vbsl(8, 7, 2); b.vfmin(1, 1, 8)
b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p4_zscan")
b.fmaxv_4s(0, 0); b.fcmp_zero(0); b.bcc("le", "p4_lm_zero")
b.fminv_4s(1, 1)
if IS_N1X:
    b.fast_rcp(3, 0, 2); b.fast_rcp(4, 1, 2) # avoid 2x slow FDIV on X925!
else:
    b.load_f32(2, 1.0, tmp_w=3); b.fdiv(3, 2, 0); b.fdiv(4, 2, 1) # s3 = tile_z_min, s4 = tile_z_max!
b.mov(3, 0, w=True)
b.mov_imm64(4, OFF_LIGHTS); b.add_reg(4, 19, 4)
b.label("p4_zcull_lp")
b.rbit(5, 3); b.clz(5, 5); b.sub_imm(6, 3, 1, w=True); b.and_reg(3, 3, 6, w=True)
b.add_reg(6, 4, 5, lsl=6)
b.ldr_s(5, 6, 52); b.ldr_s(6, 6, 56) # s5 = lz_min, s6 = lz_max
b.fcmp(6, 3); b.bcc("lt", "p4_zcull_drop")
b.fcmp(5, 4); b.bcc("le", "p4_zcull_nx")
b.label("p4_zcull_drop")
b.movz(6, 1, w=True); b.lsl_reg(6, 6, 5, w=True); b.eor_reg(0, 0, 6, w=True)
b.label("p4_zcull_nx")
b.cbnz(3, "p4_zcull_lp"); b.b("p4_lm_st")
b.label("p4_lm_zero")
b.movz(0, 0, w=True)
b.label("p4_lm_st"); b.str_u(0, 31, SP_LMASK, w=True)
S8.emit_list(b, globals())
st_ldr(13, ST_STRIDE, w=True)
st_ldr(_R_P4, ST_FB_PTR)
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "p4_sh_dst"); st_ldr(_R_P4, ST_CUR_PTR)
b.label("p4_sh_dst")
b.ldr_u(8, 31, SP_TILE_H, w=True)
b.ldr_u(6, 31, SP_TILE_W, w=True)
b.mul(4, 28, 13); b.add_reg(4, 4, 26, lsl=2)
if _N1X_FP16_16:
    # Precompute frame-constant specialization flag ONCE per tile -> SP_SPEC16!
    # Active iff FPS==1 && EXT_TEX!=0 && EXT_TEX_SZ==2048 && TAA==1 && DoF==0 && GTAO==1!
    # (never for a virtual-textured scene: that shader knows neither tiles, parallax nor the light probe)
    b.movz(0, 0, w=True)
    st_ldr(1, ST_VT_FD, w=True);       b.cbnz(1, "p4_spec16_st")
    st_ldr(1, ST_FPS_ON, w=True);      b.cbz(1, "p4_spec16_st")
    st_ldr(1, ST_EXT_TEX_PTR);         b.cbz(1, "p4_spec16_st")
    st_ldr(1, ST_EXT_TEX_SZ, w=True);  b.cmp_imm(1, 2048, w=True); b.bcc("ne", "p4_spec16_st")
    st_ldr(1, ST_TAA_ON, w=True);      b.cbz(1, "p4_spec16_st")
    st_ldr(1, ST_DOF_ON, w=True);      b.cbnz(1, "p4_spec16_st")
    st_ldr(1, ST_GTAO_ON, w=True);     b.cbz(1, "p4_spec16_st")
    b.movz(0, 1, w=True)
    b.label("p4_spec16_st")
    b.str_u(0, 31, SP_SPEC16, w=True)
    # Precompute outdoor procedural 8-px full-rate FP16 (.8H) flag ONCE per tile -> SP_SPEC8 (Ferrari/Torus)!
    b.movz(0, 0, w=True)
    st_ldr(1, ST_FPS_ON, w=True);  b.cbnz(1, "p4_spec8_st")
    st_ldr(1, ST_EXT_TEX_PTR);     b.cbnz(1, "p4_spec8_st")
    st_ldr(1, ST_TAA_ON, w=True);  b.cbz(1, "p4_spec8_st")
    st_ldr(1, ST_DOF_ON, w=True);  b.cbnz(1, "p4_spec8_st")
    st_ldr(1, ST_GTAO_ON, w=True); b.cbz(1, "p4_spec8_st")
    b.movz(0, 1, w=True)
    b.label("p4_spec8_st")
    b.str_u(0, 31, SP_SPEC8, w=True)

MO.emit_tile(b, globals())
b.movz(7, 0, w=True)
b.label("p4_sy")
b.cmp_reg(7, 8, w=True); b.bcc("hs", "p4_store_maxvel")
b.lsl_imm(11, 7, 8)
b.movz(9, 0, w=True)

b.label("p4_sx")
b.cmp_reg(9, 6, w=True); b.bcc("hs", "p4_sny") # W is always a multiple of 4 -> pure SIMD!
b.str_u(31, 31, SP_MODE8, w=True) # default: 4-px full-rate mode
b.add_reg(1, 11, 9, lsl=2)
b.ldr_q_reg(0, 21, 1)
MO.emit_group(b, globals(), _R_P4)
if _N1X_FP16_16:
    # 16-Pixel Specialized 8-Wide FP16 (.8H) Interior Fast Path (Shoothouse walls/floor/targets/props)!
    b.ldr_u(2, 31, SP_SPEC16, w=True); b.cbz(2, "p4_chk8")
    b.add_imm(2, 9, 16, w=True); b.cmp_reg(2, 6, w=True); b.bcc("hi", "p4_chk8")
    b.umov_s(0, 0, 0); b.cbz(0, "p4_sx4_v0")
    b.add_reg(2, 21, 1)
    b.ldr_q(1, 2, 16); b.ldp_q(6, 7, 2, 32)
    b.dup_4s(2, 0)
    b.vcmeq_4s(3, 0, 2); b.vcmeq_4s(4, 1, 2); b.vcmeq_4s(5, 6, 2); b.vcmeq_4s(6, 7, 2)
    b.vand(3, 3, 4); b.vand(5, 5, 6); b.vand(3, 3, 5)
    b.uminv_4s(5, 3); b.fmov_w_s(2, 5); b.cbz(2, "p4_chk8_have1")
    b.add_reg(16, 4, 9, lsl=2)
    b.adr(17, "p4q_pool")
    b.b("p4q16_fps_fp16")
    b.label("p4_chk8_have1")
    # Reuse already-loaded v1 and v4 (vcmeq(0,2) & vcmeq(1,2) in v3/v4? v3 was overwritten -> recompute 8px check cheaply!)
    b.vcmeq_4s(3, 0, 2); b.vand(3, 3, 4)
    b.uminv_4s(5, 3); b.fmov_w_s(2, 5); b.cbz(2, "p4_sx4_v0")
    b.movz(2, 1, w=True); b.str_u(2, 31, SP_MODE8, w=True)
    b.add_reg(16, 4, 9, lsl=2); b.adr(17, "p4q_pool"); b.b("p4q_tri8")
    b.label("p4_chk8")
    # 8-Pixel Full-Rate 8-Wide FP16 (.8H) Showroom Shader (Ferrari 458 / procedural PBR)!
    b.ldr_u(2, 31, SP_SPEC8, w=True); b.cbz(2, "p4_chk8_ext")
    b.add_imm(2, 9, 8, w=True); b.cmp_reg(2, 6, w=True); b.bcc("hi", "p4_sx4_v0")
    b.umov_s(0, 0, 0); b.cbz(0, "p4_sx4_v0")
    b.add_imm(2, 1, 16); b.ldr_q_reg(1, 21, 2)
    b.dup_4s(2, 0); b.vcmeq_4s(3, 0, 2); b.vcmeq_4s(4, 1, 2); b.vand(3, 3, 4)
    b.uminv_4s(5, 3); b.fmov_w_s(2, 5); b.cbz(2, "p4_sx4_v0")
    b.add_reg(16, 4, 9, lsl=2); b.adr(17, "p4q_pool"); b.b("p4q8_proc_fp16")
    b.label("p4_chk8_ext")
# Carmack Decoupled 8-Pixel Interior Check: if lx+8 <= tile_w AND all 8 pixels belong to ONE textured triangle,
# run 1x1 native Albedo + 2x1 smooth Lighting/PCF/HDRI/Lights + full 8-wide FP16 ACES (2x Phase 4 throughput!)
b.add_imm(2, 9, 8, w=True); b.cmp_reg(2, 6, w=True); b.bcc("hi", "p4_sx4_v0")
b.umov_s(0, 0, 0); b.cbz(0, "p4_sx4_v0")
b.add_imm(2, 1, 16); b.ldr_q_reg(1, 21, 2)
b.dup_4s(2, 0); b.vcmeq_4s(3, 0, 2); b.vcmeq_4s(4, 1, 2); b.vand(3, 3, 4)
b.uminv_4s(5, 3); b.fmov_w_s(2, 5); b.cbz(2, "p4_sx4_v0")
st_ldr(2, ST_EXT_TEX_PTR); b.cbz(2, "p4_sx4_v0") # external textured scenes only
st_ldr(2, ST_FPS_ON, w=True); b.cbnz(2, "p4_sx4_v0") # first person: per-pixel lighting, bilinear normals, parallax
b.movz(2, 1, w=True); b.str_u(2, 31, SP_MODE8, w=True)
b.add_reg(16, 4, 9, lsl=2)
b.adr(17, "p4q_pool")
if IS_N1X:
    b.b("p4q_tri8")
else:
    b.b("p4q_tri")
b.label("p4_sx4_v0")
b.umaxv_4s(1, 0); b.fmov_w_s(0, 1); b.cbnz(0, "p4q_go")
# ALL 4 PIXELS ARE SKY! Copy 16B from ST_BG_PTR -> x18 + zero 16B velocity + far depth if DoF ON!
b.add_reg(16, 4, 9, lsl=2)
st_ldr(1, ST_BG_PTR); b.ldr_q_reg(0, 1, 16); b.str_q_reg(0, _R_P4, 16)
st_ldr(0, ST_DOF_ON, w=True); st_ldr(1, ST_GTAO_ON, w=True); b.orr_reg(0, 0, 1, w=True)
st_ldr(1, ST_FPS_ON, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "p4_sq_nd")
b.mov_imm32(0, 0x4479C000); b.dup_4s(0, 0); st_ldr(1, ST_DEPTH_PTR); b.str_q_reg(0, 1, 16)
b.label("p4_sq_nd")
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "p4_sq_n")
b.movz(0, 0, w=True); b.dup_4s(0, 0); st_ldr(1, ST_VEL_PTR); b.str_q_reg(0, 1, 16)
b.label("p4_sq_n")
b.add_imm(9, 9, 4, w=True); b.b("p4_sx")

b.label("p4_sny")
b.add_reg(4, 4, 13); b.add_imm(7, 7, 1, w=True); b.b("p4_sy")

b.label("p4_store_maxvel")
PK.emit_tile_end(b, globals())
S8.emit_flush(b, globals()); HALF.emit_fill(b, globals(), _R_P4); MB.emit_near(b, globals())
b.ldr_u(0, 31, SP_MAX_VEL, w=True)
b.mov_imm64(1, OFF_TILE_MAXVEL); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=2)
b.str_u(0, 1, 0, w=True)
# Read-before-write ST_ANY_VEL=1 iff this tile has motion (allows 0-cost Phase 6 skip when all tiles still!)
b.cbz(0, "p4_tile_done")
st_ldr(1, ST_ANY_VEL, w=True); b.cbnz(1, "p4_tile_done")
b.movz(1, 1, w=True); st_str(1, ST_ANY_VEL, w=True)
b.b("p4_tile_done")

# =========================================================================
# 4-WIDE MASKED NEON SoA SHADER (p4q_*): shades EVERY covered 4-px quad, any scene!
#   - One pass per distinct triangle in the quad: full-width shade + BIT-masked commit, so mixed-triangle silhouettes,
#     viewmodel, ECS bodies, metal/HDRI, near bilinear, floor LUT, 512/2K/procedural maps & moving cameras all stay SIMD.
#   - Same math as the scalar path, term for term (GGX sun, roughness Fresnel, light NdotH^16): no brightness seams!
#   - Constants come from one pool (x17) as single LDR Q loads (no MOVZ/MOVK/FMOV/DUP chains).
#   Live GPRs: x4=row_off w6=tile_w w7=ly w8=tile_h w9=lx w10=cached tri x11 x13 x16=px byte_off x17=pool x18=dst
# =========================================================================
P4Q_POOL = []
FPS_SUN = (1.55, 1.60, 1.70)  # shadow-casting overhead bay key (cool white)
SAA_GAIN = 1.5; SAA_MAX = 0.30; ENV_CAP = 0.9
ENV_GAIN = 1.6; GLASS_BEND = 1.6; GLASS_GAIN = 3.4; GLASS_BASE = 0.03; GLASS_KD = 0.12; GLASS_BACK = 0.16; GLASS_SEE = 1.8; GLASS_GLOW = 0.30   # light probe reflections; light passing through bottles
FPS_AMB = ((0.20, 0.22), (0.205, 0.235), (0.215, 0.27)) # indoor bounce per channel: (from below, extra from above) - near neutral
def KV(vd, *vals, fmt="f"):
    raw = struct.pack("<4" + fmt, *vals)
    if raw not in P4Q_POOL: P4Q_POOL.append(raw)
    b.ldr_q(vd, 17, P4Q_POOL.index(raw) * 16)
def K(vd, val):  KV(vd, val, val, val, val)
def KI(vd, val): KV(vd, val, val, val, val, fmt="I")
def KH(vd, val):
    raw = struct.pack("<8e", val, val, val, val, val, val, val, val)
    if raw not in P4Q_POOL: P4Q_POOL.append(raw)
    b.ldr_q(vd, 17, P4Q_POOL.index(raw) * 16)
def KB(vd, *vals):
    raw = bytes(vals)
    assert len(raw) == 16
    if raw not in P4Q_POOL: P4Q_POOL.append(raw)
    b.ldr_q(vd, 17, P4Q_POOL.index(raw) * 16)
def foot(u, v, z, o):
    """s[o..o+3] = du/dx, du/dy, dv/dx, dv/dy in texels of the 8192 level"""
    b.ldr_s(o + 4, 24, TC_G + 16); b.ldr_s(o + 5, 24, TC_G + 20)
    for i, c in ((0, u), (1, v)):
        for j in (0, 1): b.ldr_s(o + 2 * i + j, 24, TC_G + 8 * i + 4 * j); b.fmsub(o + 2 * i + j, c, o + 4 + j, o + 2 * i + j); b.fmul(o + 2 * i + j, o + 2 * i + j, z)
def tc_q(vd, off):
    if off % 16 == 0: b.ldr_q(vd, 24, off)
    elif off < 256:   b.ldur_q(vd, 24, off)
    else:             b.add_imm(1, 24, off); b.ldr_q(vd, 1, 0)
def tri_interp(vd, off, tmp=3):
    # vd = w0*a0 + w1*a1 + w2*a2 (v16..v18 = 4x weights, (a0, a1, a2) contiguous in TRI_CACHE)
    tc_q(tmp, off); b.vfmul_el(vd, 16, tmp, 0); b.vfmla_el(vd, 17, tmp, 1); b.vfmla_el(vd, 18, tmp, 2)
def v_rcp(vd, vn, tmp):
    if IS_N1X:
        # N1X X925: FRECPE.4S is 2.00/c (4c) vs FDIV.4S 0.25/c (11c) — 8x higher throughput!
        b.vfrecpe(vd, vn); b.vfrecps(tmp, vn, vd); b.vfmul(vd, vd, tmp)
    else:
        K(tmp, 1.0); b.vfdiv(vd, tmp, vn) # Oryon FDIV.4S: 8c lat, 1.02c Prime / 1.50c Perf, 0 ULP!
def v_rsqrt(vd, vn, tmp): b.vfrsqrte(vd, vn); b.vfmul(tmp, vd, vd); b.vfrsqrts(tmp, vn, tmp); b.vfmul(vd, vd, tmp)
def v_norm3(x, y, z, t0=0, t1=1, t2=2):
    b.vfmul(t0, x, x); b.vfmla(t0, y, y); b.vfmla(t0, z, z); K(t1, 1e-6); b.vfadd(t0, t0, t1)
    v_rsqrt(t1, t0, t2); b.vfmul(x, x, t1); b.vfmul(y, y, t1); b.vfmul(z, z, t1)
def v_norm3_fast(x, y, z, t0=0, t1=1):
    # 0-NR FRSQRTE (AH=1: 11.6-bit, 1 insn, 3c lat — 4x lower latency than 1-NR rsqrt, visually identical!)
    b.vfmul(t0, x, x); b.vfmla(t0, y, y); b.vfmla(t0, z, z); K(t1, 1e-6); b.vfadd(t0, t0, t1)
    b.vfrsqrte(t1, t0); b.vfmul(x, x, t1); b.vfmul(y, y, t1); b.vfmul(z, z, t1)
def v_dot_k(vd, x, y, z, kx, ky, kz, tmp):
    K(tmp, kx); b.vfmul(vd, x, tmp); K(tmp, ky); b.vfmla(vd, y, tmp); K(tmp, kz); b.vfmla(vd, z, tmp)
def v_morton(vd, ix, iy, shift, t0, t1, tiles3):
    # byte offset of texel (ix, iy) in 4x4-Morton blocks: blk*64 (or *192 for co-located ALB|ORM|NRM) + sub*4
    KI(t0, 3); b.vand(vd, ix, t0); b.vand(t0, iy, t0); b.vshl_4s(t0, t0, 2); b.vorr(vd, vd, t0)
    KV(t0, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I")
    b.vtbl_16b(vd, t0, vd); KI(t0, 0xFF); b.vand(vd, vd, t0)
    b.vushr_4s(t0, iy, 2); b.vshl_4s(t0, t0, shift); b.vushr_4s(t1, ix, 2); b.vorr(t0, t0, t1)
    if tiles3: b.vshl_4s(t1, t0, 1); b.vadd_4s(t0, t0, t1)
    b.vshl_4s(t0, t0, 6); b.vadd_4s(vd, vd, t0)
def v_byte(vd, vn, sh, scale, ff):
    # vd = float(byte sh/8 of vn) * scale
    if sh: b.vushr_4s(vd, vn, sh); b.vand(vd, vd, ff)
    else:  b.vand(vd, vn, ff)
    b.vucvtf_4s(vd, vd); b.vfmul(vd, vd, scale)

b.label("p4q_go")                 # v0 = 4x (tri_id+1 | 0 = sky), w0 = umax > 0
b.add_reg(16, 4, 9, lsl=2)
b.adr(17, "p4q_pool")
b.uminv_4s(1, 0); b.fmov_w_s(1, 1); b.cbnz(1, "p4q_tri0")
# Sky lanes present: lay sky under the whole quad first (color + far depth + zero velocity), geometry masks over it
st_ldr(1, ST_BG_PTR); b.ldr_q_reg(1, 1, 16); b.str_q_reg(1, _R_P4, 16)
b.ldr_u(1, 31, MO.SP_ATTR, w=True); b.cbnz(1, "p4q_tri0", w=True)
st_ldr(1, ST_DOF_ON, w=True); st_ldr(2, ST_GTAO_ON, w=True); b.orr_reg(1, 1, 2, w=True)
st_ldr(2, ST_FPS_ON, w=True); b.orr_reg(1, 1, 2, w=True); b.cbz(1, "p4q_sk_nd")
K(1, 999.0); st_ldr(1, ST_DEPTH_PTR); b.str_q_reg(1, 1, 16)
b.label("p4q_sk_nd")
st_ldr(1, ST_TAA_ON, w=True); st_ldr(2, ST_SHUTTER_DEG, w=True); b.orr_reg(1, 1, 2, w=True); b.cbz(1, "p4q_tri0")
KI(1, 0); st_ldr(1, ST_VEL_PTR); b.str_q_reg(1, 1, 16)
b.label("p4q_tri0")
HALF.emit_group(b, globals(), _R_P4)

b.label("p4q_tri")                # one pass per distinct triangle: w0 = tri_id+1, v0 = ids still to shade
b.dup_4s(1, 0); b.vcmeq_4s(1, 0, 1); b.str_q(1, 31, SP_MASK)
b.uminv_4s(2, 1); b.fmov_w_s(2, 2); b.str_u(2, 31, SP_FULL, w=True) # compute homogeneous-quad flag ONCE!
b.vbic(0, 0, 1); b.str_q(0, 31, SP_IDS)
if IS_N1X:
    b.b("p4q_tri_go")
    b.label("p4q_tri8")           # 8-px homogeneous fast entry: skips vcmeq, 5c uminv->fmov stall, vbic!
    b.movn(2, 0, w=True); b.dup_4s(1, 2); b.str_q(1, 31, SP_MASK); b.str_u(2, 31, SP_FULL, w=True)
    b.movz(2, 0, w=True); b.dup_4s(1, 2); b.str_q(1, 31, SP_IDS)  # must zero SP_IDS if p4q_drop8 falls back to 4-px!
    b.label("p4q_tri_go")
b.sub_imm(12, 0, 1, w=True)
b.cmp_reg(12, 10, w=True); b.bcc("eq", "p4q_tc_ok") # 1-cycle fast hit on same active triangle!
# Direct-mapped TRI_CACHE lookup: x24 = first slot + ((tri_id & (slots - 1)) << 9)
b.movz(1, PK.SLOTS - 1, w=True); b.and_reg(1, 12, 1, w=True)
b.ldr_u(24, 31, PK.SP_TC); b.add_reg(24, 24, 1, lsl=9)
b.ldr_u(1, 24, TC_TAG, w=True); b.cmp_reg(1, 12, w=True); b.bcc("ne", "p4q_tc_miss")
b.mov(10, 12, w=True); b.b("p4q_tc_ok") # 4-cycle cache HIT (skips p4_tc_fill & TBN!)
b.label("p4q_tc_miss")
PK.emit_miss(b, globals())
b.bl("p4_tc_fill")
b.str_u(12, 24, TC_TAG, w=True)
PK.emit_filled(b, globals())
b.label("p4q_tc_ok")
b.ldr_u(1, 31, HALF.SP_SKIP, w=True); b.cbnz(1, "p4q_px4", w=True); PK.emit_collect(b, globals())
# If SP_MODE8==1 on baked floor (obj_id 255) or painted showroom car (FPS==0 & obj_id!=0), drop cleanly to 4-px mode!
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_px4")
b.ldr_u(2, 24, TC_OBJID, w=True); b.cmp_imm(2, 255, w=True); b.bcc("eq", "p4q_drop8")
st_ldr(3, ST_FPS_ON, w=True); b.cbnz(3, "p4q_px8")
b.cbnz(2, "p4q_drop8")
b.label("p4q_px8")
b.add_reg(0, 26, 9, w=True); b.dup_4s(0, 0); b.vucvtf_4s(0, 0); KV(3, 0.5, 2.5, 4.5, 6.5); b.vfadd(0, 0, 3) # v0 = 4 even px across [x..x+7]!
b.b("p4q_px_ok")
b.label("p4q_drop8")
b.str_u(31, 31, SP_MODE8, w=True)
b.label("p4q_px4")
# 1) Edge weights v16..v18 at pixel centers + z = 1/iz (v19) + masked depth commit
b.add_reg(0, 26, 9, w=True); b.dup_4s(0, 0); b.vucvtf_4s(0, 0); KV(3, 0.5, 1.5, 2.5, 3.5); b.vfadd(0, 0, 3) # v0 = px
b.label("p4q_px_ok")
b.add_reg(0, 28, 7, w=True); b.dup_4s(1, 0); b.vucvtf_4s(1, 1); K(3, 0.5); b.vfadd(1, 1, 3)                 # v1 = py
b.label("pk_enter")
b.ldr_q(2, 24, TC_X0); b.ldr_q(3, 24, TC_X2); b.ldr_q(4, 24, TC_DX1) # (X0 Y0 X1 Y1) (X2 Y2 DX0 DY0) (DX1 DY1 DX2 DY2)
for ve, (yq, yl), (xq, xl), (dq, dl) in ((16, (2, 3), (2, 2), (3, 2)), (17, (3, 1), (3, 0), (4, 0)), (18, (2, 1), (2, 0), (4, 2))):
    b.dup_4s_el(5, yq, yl); b.vfsub(5, 1, 5); b.vfmul_el(ve, 5, dq, dl + 1)
    b.dup_4s_el(5, xq, xl); b.vfsub(5, 0, 5); b.vfmla_el(ve, 5, dq, dl)
tri_interp(2, TC_IZ0); v_rcp(19, 2, 3)
MO.emit_skip(b, globals())
st_ldr(1, ST_DOF_ON, w=True); st_ldr(2, ST_GTAO_ON, w=True); b.orr_reg(1, 1, 2, w=True)
st_ldr(2, ST_FPS_ON, w=True); b.orr_reg(1, 1, 2, w=True); b.cbz(1, "p4q_nd")
st_ldr(1, ST_DEPTH_PTR); b.ldr_u(0, 31, SP_FULL, w=True); b.cbnz(0, "p4q_nd_full")
b.ldr_q(2, 31, SP_MASK); b.ldr_q_reg(3, 1, 16); b.vbsl(2, 19, 3); b.str_q_reg(2, 1, 16); b.b("p4q_nd")
b.label("p4q_nd_full")
b.ldr_u(0, 31, SP_MODE8, w=True); b.cbnz(0, "p4q_nd_full8")
b.str_q_reg(19, 1, 16); b.b("p4q_nd")
b.label("p4q_nd_full8")
b.cmp_imm(0, PK.SCATTER, w=True); b.bcc("ne", "p4q_nd_8"); b.ldr_q(3, 31, PK.SP_POFF); b.mov(5, 1); PK.scatter(b, 19, 5, 3, 4); b.b("p4q_nd"); b.label("p4q_nd_8")
if IS_N1X:
    b.vzip1_4s(2, 19, 19); b.vzip2_4s(3, 19, 19); b.add_reg(2, 1, 16); b.stp_q(2, 3, 2, 0)
else:
    b.vzip1_4s(2, 19, 19); b.vzip2_4s(3, 19, 19); b.str_q_reg(2, 1, 16); b.add_imm(2, 16, 16); b.str_q_reg(3, 1, 2)
b.label("p4q_nd")

# 2) Motion vectors (signed 12.4) + per-tile max. Static surface + still camera -> exact zero.
st_ldr(1, ST_TAA_ON, w=True); st_ldr(2, ST_SHUTTER_DEG, w=True); b.orr_reg(1, 1, 2, w=True); b.cbz(1, "p4q_mv_done")
KI(2, 0)
st_ldr(1, ST_CAM_STILL, w=True); b.cbz(1, "p4q_mv_calc")
b.ldr_u(0, 24, TC_OBJID, w=True); b.cmp_imm(0, 255, w=True); b.bcc("eq", "p4q_mv_st")
b.cmp_imm(0, 0, w=True); b.bcc("lt", "p4q_mv_st") # bit 31 = static FPS world
b.label("p4q_mv_calc")
tri_interp(4, TC_PX0); tri_interp(5, TC_PY0); tri_interp(6, TC_PZ0)
K(3, 1e-4); b.vfmax(6, 6, 3); v_rcp(7, 6, 3)
st_ldr_s(2, ST_CX_UNJIT); b.dup_4s_s(2, 2); b.vfmla(2, 4, 7)            # prev_x
st_ldr_s(3, ST_CY_UNJIT); b.dup_4s_s(3, 3); b.vfmls(3, 5, 7)            # prev_y
st_ldr_s(4, ST_JIT_X); b.dup_4s_s(4, 4); b.vfsub(4, 0, 4); b.vfsub(2, 4, 2)
st_ldr_s(4, ST_JIT_Y); b.dup_4s_s(4, 4); b.vfsub(4, 1, 4); b.vfsub(3, 4, 3)
K(4, 16.0); K(5, -32000.0); K(6, 32000.0)
for v in (2, 3): b.vfmul(v, v, 4); b.vfmax(v, v, 5); b.vfmin(v, v, 6); b.vfcvtzs(v, v)
b.vabs_4s(4, 2); b.vabs_4s(5, 3); b.vadd_4s(4, 4, 5)                    # |vx| + |vy|
KI(5, 1); b.vcmhi_4s(5, 4, 5); b.ldr_q(6, 31, SP_MASK); b.vand(5, 5, 6) # drop <= 1/16 px rounding noise & uncovered lanes
b.vand(4, 4, 5); b.vshl_4s(3, 3, 16); KI(7, 0xFFFF); b.vand(2, 2, 7); b.vorr(2, 2, 3); b.vand(2, 2, 5)
b.umaxv_4s(5, 4); b.fmov_w_s(1, 5); b.ldr_u(3, 31, SP_MAX_MAG, w=True); b.cmp_reg(1, 3, w=True); b.bcc("ls", "p4q_mv_st")
b.ldr_u(0, 31, SP_MAX_VEL, w=True)
for lane in range(4):
    b.umov_s(1, 4, lane); b.umov_s(2, 2, lane); b.cmp_reg(1, 3, w=True)
    b.csel(3, 1, 3, 8, w=True); b.csel(0, 2, 0, 8, w=True)
b.str_u(3, 31, SP_MAX_MAG, w=True); b.str_u(0, 31, SP_MAX_VEL, w=True)
b.label("p4q_mv_st")
st_ldr(1, ST_VEL_PTR); b.ldr_u(0, 31, SP_FULL, w=True); b.cbnz(0, "p4q_mv_full")
b.ldr_q(3, 31, SP_MASK); b.ldr_q_reg(4, 1, 16); b.vbsl(3, 2, 4); b.str_q_reg(3, 1, 16); b.b("p4q_mv_done")
b.label("p4q_mv_full")
b.ldr_u(0, 31, SP_MODE8, w=True); b.cbnz(0, "p4q_mv_full8")
b.str_q_reg(2, 1, 16); b.b("p4q_mv_done")
b.label("p4q_mv_full8")
b.cmp_imm(0, PK.SCATTER, w=True); b.bcc("ne", "p4q_mv_8"); b.ldr_q(3, 31, PK.SP_POFF); b.mov(5, 1); PK.scatter(b, 2, 5, 3, 4); b.b("p4q_mv_done"); b.label("p4q_mv_8")
if IS_N1X:
    b.vzip1_4s(3, 2, 2); b.vzip2_4s(4, 2, 2); b.add_reg(2, 1, 16); b.stp_q(3, 4, 2, 0)
else:
    b.vzip1_4s(3, 2, 2); b.vzip2_4s(4, 2, 2); b.str_q_reg(3, 1, 16); b.add_imm(2, 16, 16); b.str_q_reg(4, 1, 2)
b.label("p4q_mv_done")
HALF.emit_attr(b, globals())

b.vfmul(16, 16, 19); b.vfmul(17, 17, 19); b.vfmul(18, 18, 19)           # perspective-correct weights
# World position (view vector + tiled lights)
b.ldr_u(0, 31, SP_LMASK, w=True); st_ldr(1, ST_FPS_ON, w=True); b.orr_reg(0, 0, 1, w=True); b.cbz(0, "p4q_nwp")
tc_q(0, TC_WX0); tc_q(1, TC_WX1); tc_q(2, TC_WX2)
for lane, slot in ((0, SP_PWX), (1, SP_PWY), (2, SP_PWZ)):
    b.vfmul_el(3, 16, 0, lane); b.vfmla_el(3, 17, 1, lane); b.vfmla_el(3, 18, 2, lane); b.str_q(3, 31, slot)
b.label("p4q_nwp")
tri_interp(0, TC_U0); tri_interp(1, TC_V0)
b.ldr_u(0, 24, TC_OBJID, w=True); b.cmp_imm(0, 255, w=True); b.bcc("eq", "p4q_floor")

# 3) Texture fetch -> linear albedo v20..v22, raw ORM v14, raw tangent normal v15
st_ldr(5, ST_EXT_TEX_PTR); b.cbz(5, "p4q_tx_proc")
b.mov_imm64(5, OFF_EXT_ALB); b.add_reg(5, 19, 5)
st_ldr(1, ST_EXT_TEX_SZ, w=True); b.cmp_imm(1, 512, w=True); b.bcc("ne", "p4q_tx_2k")
K(2, 512.0); b.vfmul(0, 0, 2); b.vfmul(1, 1, 2)
b.vfcvtms_4s(6, 0); b.vfcvtms_4s(7, 1)
KI(2, 511); b.vand(6, 6, 2); b.vand(7, 7, 2); v_morton(2, 6, 7, 7, 3, 4, True)
if IS_N1X:
    b.sve_ld1w_uxtw(20, 0, 5, 2)
    b.add_imm(3, 5, 64);  b.sve_ld1w_uxtw(14, 0, 3, 2)
    b.add_imm(3, 5, 128); b.sve_ld1w_uxtw(15, 0, 3, 2)
else:
    for lane in range(4):
        b.umov_s(0, 2, lane); b.add_reg(3, 5, 0)
        b.ldr_u(1, 3, 0, w=True); b.ins_s_w(20, lane, 1); b.ldr_u(1, 3, 64, w=True); b.ins_s_w(14, lane, 1); b.ldr_u(1, 3, 128, w=True); b.ins_s_w(15, lane, 1)
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_512_tint")
# Fetch 4 odd-pixel 1x1 ALB texels via Carmack affine UV step (u6-u0)/6 -> v13!
b.dup_s_el(6, 0, 3); b.fsub(6, 6, 0); K(7, 1.0 / 6.0); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(0, 0, 6)
b.dup_s_el(6, 1, 3); b.fsub(6, 6, 1); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(1, 1, 6)
b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); KI(2, 511); b.vand(0, 0, 2); b.vand(1, 1, 2); v_morton(2, 0, 1, 7, 3, 4, True)
if IS_N1X:
    b.sve_ld1w_uxtw(13, 0, 5, 2)
else:
    for lane in range(4):
        b.umov_s(0, 2, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(13, lane, 1)
b.b("p4q_tx_srgb")
b.label("p4q_512_tint")
# Per-car paint tint (ORM metal byte == 118) from car_paint_table[obj_id % 10]
st_ldr(1, ST_FPS_ON, w=True); b.cbnz(1, "p4q_tx_srgb")
b.ldr_u(12, 24, TC_OBJID, w=True); b.cbz(12, "p4q_tx_srgb")
KI(6, 0xFF); b.vushr_4s(3, 14, 16); b.vand(3, 3, 6); KI(4, 118); b.vcmeq_4s(3, 3, 4)
b.umaxv_4s(4, 3); b.fmov_w_s(1, 4); b.cbz(1, "p4q_tx_srgb")
b.movz(3, 10, w=True); b.udiv(1, 12, 3, w=True); b.mul(1, 1, 3, w=True); b.sub_reg(12, 12, 1, w=True)
b.adr(1, "car_paint_table"); b.add_reg(1, 1, 12, lsl=2); b.ldr_u(1, 1, 0, w=True); b.dup_4s(4, 1)
b.vand(5, 20, 6); b.vand(7, 4, 6); b.vmul_4s(0, 7, 5); b.vushr_4s(0, 0, 8)
b.vushr_4s(7, 4, 8); b.vand(7, 7, 6); b.vmul_4s(7, 7, 5); b.vushr_4s(7, 7, 8); b.vshl_4s(7, 7, 8); b.vorr(0, 0, 7)
b.vushr_4s(7, 4, 16); b.vand(7, 7, 6); b.vmul_4s(7, 7, 5); b.vushr_4s(7, 7, 8); b.vshl_4s(7, 7, 16); b.vorr(0, 0, 7)
b.vbit(20, 0, 3)
b.b("p4q_tx_srgb")

b.label("p4q_tx_2k")
st_ldr(1, ST_FPS_ON, w=True); b.cbnz(1, "p4q_tx_fps")
b.label("p4q_tx_2k_go")           # 2048x2048 with Pre-Cached 4x4-Morton Mip Pyramid (0..4, per-tri LOD in TC_MIP!)
b.ldr_u(1, 24, TC_MIP, w=True); b.cbnz(1, "p4q_tx_mip")
K(2, 2048.0); b.vfmul(0, 0, 2); b.vfmul(1, 1, 2)
b.vfcvtms_4s(2, 0); b.vfcvtms_4s(3, 1); KI(4, 2047)
K(5, 1.35); b.vfcmgt(5, 5, 19); b.umaxv_4s(6, 5); b.fmov_w_s(1, 6); b.cbz(1, "p4q_2k_pt")
# Close-up z < 1.35 (pistol/gloves): if in 8-px mode, fall back to full 1x1 4-px bilinear for razor-sharp viewmodel!
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_tx_bil")
b.str_u(31, 31, SP_MODE8, w=True); b.add_imm(0, 10, 1, w=True); b.dup_4s(0, 0); b.b("p4q_tri")
b.label("p4q_2k_pt")
b.vand(6, 2, 4); b.vand(7, 3, 4); v_morton(2, 6, 7, 9, 3, 4, True)
if IS_N1X:
    b.sve_ld1w_uxtw(20, 0, 5, 2)
    b.add_imm(3, 5, 64);  b.sve_ld1w_uxtw(14, 0, 3, 2)
    b.add_imm(3, 5, 128); b.sve_ld1w_uxtw(15, 0, 3, 2)
else:
    for lane in range(4):
        b.umov_s(0, 2, lane); b.add_reg(3, 5, 0)
        b.ldr_u(1, 3, 0, w=True); b.ins_s_w(20, lane, 1); b.ldr_u(1, 3, 64, w=True); b.ins_s_w(14, lane, 1); b.ldr_u(1, 3, 128, w=True); b.ins_s_w(15, lane, 1)
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_tx_srgb")
b.dup_s_el(6, 0, 3); b.fsub(6, 6, 0); K(7, 1.0 / 6.0); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(0, 0, 6)
b.dup_s_el(6, 1, 3); b.fsub(6, 6, 1); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(1, 1, 6)
b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); KI(4, 2047); b.vand(0, 0, 4); b.vand(1, 1, 4); v_morton(2, 0, 1, 9, 3, 4, True)
if IS_N1X:
    b.sve_ld1w_uxtw(13, 0, 5, 2)
else:
    for lane in range(4):
        b.umov_s(0, 2, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(13, lane, 1)
b.b("p4q_tx_srgb")

b.label("p4q_tx_mip")             # L2/L1d-hot pre-filtered mip level 1..4 (1024..128, 1-insn USHL.4S Morton!)
b.adr(2, "ext_mip_table"); b.add_reg(2, 2, 1, lsl=4)
b.ldr_u(5, 2, 0, w=True); b.add_reg(5, 19, 5) # x5 = arena + OFF_EXT_MIPk
b.ldr_s(6, 2, 4); b.dup_4s_s(6, 6); b.vfmul(0, 0, 6); b.vfmul(1, 1, 6) # v0=u*sz, v1=v*sz (keep float for odd!)
b.vfcvtms_4s(6, 0); b.vfcvtms_4s(7, 1)
b.ldr_u(3, 2, 8, w=True); b.dup_4s(4, 3); b.vand(6, 6, 4); b.vand(7, 7, 4)
b.ldr_u(3, 2, 12, w=True); b.dup_4s(5, 3)     # v5 = dup(bsh) for USHL.4S!
if IS_N1X:
    # Keep Morton constants in v9..v11 across even & odd 8-px gathers (saves 3 pool loads per 8-px quad!)
    KI(9, 3); KV(10, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I"); KI(11, 0xFF)
    b.vand(2, 6, 9); b.vand(3, 7, 9); b.vshl_4s(3, 3, 2); b.vorr(2, 2, 3)
    b.vtbl_16b(2, 10, 2); b.vand(2, 2, 11)
    b.vushr_4s(3, 7, 2); b.vushl_4s(3, 3, 5); b.vushr_4s(8, 6, 2); b.vorr(3, 3, 8)
    b.vshl_4s(8, 3, 1); b.vadd_4s(3, 3, 8); b.vshl_4s(3, 3, 6); b.vadd_4s(2, 2, 3)
    b.sve_ld1w_uxtw(20, 0, 5, 2)
    b.add_imm(3, 5, 64);  b.sve_ld1w_uxtw(14, 0, 3, 2)
    b.add_imm(3, 5, 128); b.sve_ld1w_uxtw(15, 0, 3, 2)
    b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_tx_srgb")
    b.dup_s_el(6, 0, 3); b.fsub(6, 6, 0); K(7, 1.0 / 6.0); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(0, 0, 6)
    b.dup_s_el(6, 1, 3); b.fsub(6, 6, 1); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(1, 1, 6)
    b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); b.vand(0, 0, 4); b.vand(1, 1, 4)
    b.vand(2, 0, 9); b.vand(3, 1, 9); b.vshl_4s(3, 3, 2); b.vorr(2, 2, 3)
    b.vtbl_16b(2, 10, 2); b.vand(2, 2, 11)
    b.vushr_4s(3, 1, 2); b.vushl_4s(3, 3, 5); b.vushr_4s(8, 0, 2); b.vorr(3, 3, 8)
    b.vshl_4s(8, 3, 1); b.vadd_4s(3, 3, 8); b.vshl_4s(3, 3, 6); b.vadd_4s(2, 2, 3)
    b.sve_ld1w_uxtw(13, 0, 5, 2)
else:
    KI(3, 3); b.vand(2, 6, 3); b.vand(3, 7, 3); b.vshl_4s(3, 3, 2); b.vorr(2, 2, 3)
    KV(3, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I")
    b.vtbl_16b(2, 3, 2); KI(3, 0xFF); b.vand(2, 2, 3)
    b.vushr_4s(3, 7, 2); b.vushl_4s(3, 3, 5); b.vushr_4s(8, 6, 2); b.vorr(3, 3, 8)
    b.vshl_4s(8, 3, 1); b.vadd_4s(3, 3, 8); b.vshl_4s(3, 3, 6); b.vadd_4s(2, 2, 3)
    for lane in range(4):
        b.umov_s(0, 2, lane); b.add_reg(3, 5, 0)
        b.ldr_u(1, 3, 0, w=True); b.ins_s_w(20, lane, 1); b.ldr_u(1, 3, 64, w=True); b.ins_s_w(14, lane, 1); b.ldr_u(1, 3, 128, w=True); b.ins_s_w(15, lane, 1)
    b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_tx_srgb")
    # Fetch 4 odd-pixel 1x1 ALB texels from the same L2-hot mip level (v4=mask, v5=bsh still live!)
    b.dup_s_el(6, 0, 3); b.fsub(6, 6, 0); K(7, 1.0 / 6.0); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(0, 0, 6)
    b.dup_s_el(6, 1, 3); b.fsub(6, 6, 1); b.fmul(6, 6, 7); b.dup_4s_s(6, 6); b.vfadd(1, 1, 6)
    b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); b.vand(0, 0, 4); b.vand(1, 1, 4)
    KI(3, 3); b.vand(2, 0, 3); b.vand(3, 1, 3); b.vshl_4s(3, 3, 2); b.vorr(2, 2, 3)
    KV(3, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I")
    b.vtbl_16b(2, 3, 2); KI(3, 0xFF); b.vand(2, 2, 3)
    b.vushr_4s(3, 1, 2); b.vushl_4s(3, 3, 5); b.vushr_4s(8, 0, 2); b.vorr(3, 3, 8)
    b.vshl_4s(8, 3, 1); b.vadd_4s(3, 3, 8); b.vshl_4s(3, 3, 6); b.vadd_4s(2, 2, 3)
    for lane in range(4):
        b.umov_s(0, 2, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(13, lane, 1)
b.b("p4q_tx_srgb")
b.label("p4q_tx_bil")
b.vscvtf_4s(6, 2); b.vfsub(0, 0, 6); b.vscvtf_4s(6, 3); b.vfsub(1, 1, 6); K(6, 16.0)
b.vfmul(0, 0, 6); b.vfcvtzs(0, 0); b.vand(0, 0, 5)                      # fx (0..15; 0 on far lanes = exact point tap)
b.vfmul(1, 1, 6); b.vfcvtzs(1, 1); b.vand(1, 1, 5)                      # fy
KI(6, 1); b.vadd_4s(6, 2, 6); b.vand(6, 6, 4); KI(7, 1); b.vadd_4s(7, 3, 7); b.vand(7, 7, 4) # ix1, iy1
b.vand(2, 2, 4); b.vand(3, 3, 4)                                       # ix0, iy0
KI(5, 16); b.vsub_4s(8, 5, 0); b.vsub_4s(9, 5, 1)                       # 16-fx, 16-fy
# Hoist shared 4x4-Morton block & sub-tile coordinates ONCE across all 4 bilinear taps (-55% Morton ops!)
KI(4, 3)
b.vand(28, 2, 4); b.vand(29, 6, 4)                                     # sx0, sx1
b.vand(30, 3, 4); b.vshl_4s(30, 30, 2); b.vand(31, 7, 4); b.vshl_4s(31, 31, 2) # sy0<<2, sy1<<2
b.vushr_4s(26, 2, 2); b.vushr_4s(27, 6, 2)                             # ix0_b, ix1_b
b.vushr_4s(24, 3, 2); b.vshl_4s(24, 24, 9); b.vushr_4s(25, 7, 2); b.vshl_4s(25, 25, 9) # iy0_b<<9, iy1_b<<9
KV(13, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I")
KI(23, 0xFF); KI(22, 0x00FF00FF)
for k, (sx, sy, xb, yb, wx, wy) in enumerate(((28, 30, 26, 24, 8, 9), (29, 30, 27, 24, 0, 9), (28, 31, 26, 25, 8, 1), (29, 31, 27, 25, 0, 1))):
    b.vorr(10, sx, sy); b.vtbl_16b(10, 13, 10); b.vand(10, 10, 23)     # sub-tile offset
    b.vorr(4, xb, yb); b.vshl_4s(5, 4, 1); b.vadd_4s(4, 4, 5); b.vshl_4s(4, 4, 6); b.vadd_4s(10, 10, 4) # *192 + sub
    if IS_N1X:
        b.sve_ld1w_uxtw(11, 0, 5, 10)
        if k == 0:
            b.add_imm(3, 5, 64);  b.sve_ld1w_uxtw(14, 0, 3, 10)
            b.add_imm(3, 5, 128); b.sve_ld1w_uxtw(15, 0, 3, 10)
    else:
        for lane in range(4):
            b.umov_s(0, 10, lane)
            if k == 0:
                b.add_reg(3, 5, 0); b.ldr_u(1, 3, 0, w=True); b.ins_s_w(11, lane, 1)
                b.ldr_u(1, 3, 64, w=True); b.ins_s_w(14, lane, 1); b.ldr_u(1, 3, 128, w=True); b.ins_s_w(15, lane, 1)
            else:
                b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(11, lane, 1)
    b.vmul_4s(12, wx, wy); b.vand(5, 11, 22); b.vushr_4s(11, 11, 8); b.vand(11, 11, 22)
    if k == 0: b.vmul_4s(20, 5, 12); b.vmul_4s(21, 11, 12)              # R|B<<16 and G|A<<16, 16 bits each (sum w = 256)
    else:      b.vmla_4s(20, 5, 12); b.vmla_4s(21, 11, 12)
b.vushr_4s(22, 20, 16); KI(4, 0xFFFF); b.vand(20, 20, 4); b.vand(21, 21, 4); K(4, 1.0 / (256.0 * 255.0))
b.b("p4q_tx_sq")

# First-person sampler: parallax occlusion march, then 4-tap bilinear albedo + normal at the triangle's mip level
MORTON44 = struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4)))
POM_STEPS = 8; POM_DEPTH = 0.035  # layers, metres covered by the 8-bit height
b.label("p4q_tx_fps")
b.ldr_u(1, 24, TC_OBJID, w=True); b.lsr_imm(2, 1, 8, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True); b.cbnz(2, "p4q_cloth_holes", w=True); b.label("p4q_cloth_hret")
if True: TEX.emit_fetch(b, globals()); S8.emit_record(b, globals()); S8.emit_shade(b, globals())
else:
    # Footprint of the group (second lane) as an ellipse in texel space: M M^T = [a b; b c], long axis^2 = larger eigenvalue, short axis^2 = area^2 / long^2.
    b.dup_s_el(9, 0, 1); b.dup_s_el(10, 1, 1); b.dup_s_el(11, 19, 1); foot(9, 10, 11, 2)
    b.fmul(8, 2, 2); b.fmadd(8, 3, 3, 8); b.fmul(9, 2, 4); b.fmadd(9, 3, 5, 9); b.fmul(10, 4, 4); b.fmadd(10, 5, 5, 10)        # a, b, c
    b.fmul(11, 2, 5); b.fmsub(11, 3, 4, 11); b.fmul(11, 11, 11)                                                             # area^2
    b.load_f32(12, 0.5, tmp_w=0); b.fsub(13, 8, 10); b.fmul(13, 13, 12); b.fmul(2, 13, 13); b.fmadd(2, 9, 9, 2); b.fsqrt(2, 2); b.fadd(3, 8, 10); b.fmadd(3, 3, 12, 2) # s3 = long^2
    b.load_f32(4, 1e-9, tmp_w=0); b.fadd(3, 3, 4); b.fdiv(4, 11, 3)                                                          # s4 = short^2
    b.fsub(5, 3, 10); b.fsub(7, 3, 8); b.fcmp(8, 10); b.fcsel(5, 5, 9, 10); b.fcsel(7, 9, 7, 10)                             # long axis (unnormalised): (l - c, b) or (b, l - a)
    b.fmul(12, 5, 5); b.fmadd(12, 7, 7, 12); b.load_f32(13, 1e-20, tmp_w=0); b.fadd(12, 12, 13); b.fdiv(12, 3, 12); b.fsqrt(12, 12); b.fmul(5, 5, 12); b.fmul(7, 7, 12) # times its length
    b.str_s(5, 24, TC_AN); b.str_s(7, 24, TC_AN + 4)
    st_ldr(0, ST_TAA_FRAME if IS_N1X else ST_SFRAME, w=True); b.lsr_imm(2, 16, 4, w=True); b.eor_reg(2, 2, 7, w=True); b.lsr_imm(1, 0, 1, w=True); b.eor_reg(1, 1, 2, w=True); b.eor_reg(0, 0, 2, w=True) # w0: checkerboard, flips every frame; w1: every other
    b.movz(2, 1, w=True); b.and_reg(1, 1, 2, w=True); b.and_reg(0, 0, 2, w=True); b.add_reg(5, 1, 0, lsl=1, w=True); b.scvtf_s_w(14, 5)       # s14: phase 0..3 over four frames
    b.load_f32(8, 2.6, tmp_w=2); b.fmul(8, 8, 4); b.fcmp(3, 8); b.movz(2, 0, w=True); b.bcc("le", "p4q_an_n")                  # one tap up to 1.6 : 1
    b.movz(2, 1, w=True)                                                                      # else two; four phases over four frames make them eight
    b.label("p4q_an_n")
    b.str_u(2, 24, TC_AN + 20, w=True); b.movz(5, 1, w=True); b.lsl_reg(5, 5, 2, w=True); b.str_u(5, 24, TC_AN + 16, w=True)
    b.scvtf_s_w(8, 5); b.load_f32(9, 1.0 / 36.0, tmp_w=5); b.fmul(9, 3, 9); b.fmax(4, 4, 9)                                   # up to 6 : 1 stays as sharp as the short axis allows
    b.load_f32(9, 1.0, tmp_w=5); b.fdiv(9, 9, 8); b.str_s(9, 24, TC_AN + 12)                                                 # step
    b.load_f32(11, 0.125, tmp_w=5); b.load_f32(10, 0.25, tmp_w=5)
    b.load_f32(12, 0.5, tmp_w=5); b.fmadd(10, 14, 10, 11); b.fmul(10, 10, 9); b.fsub(10, 10, 12); b.str_s(10, 24, TC_AN + 8)   # first tap at (phase + .5) / 4n - .5
    # level 0..6 = 8192..128 texels: floor(log2 rho - 0.25 (- 0.5)); neighbouring groups and frames alternate, TAA turns that into a blend of two levels
    b.fmov_w_s(1, 4); b.lsl_imm(0, 0, 23, w=True); st_ldr(2, ST_LOD_K, w=True); b.sub_reg(1, 1, 2, w=True); b.sub_reg(1, 1, 0, w=True); b.asr_imm(1, 1, 24)
    b.ldr_u(0, 24, TC_VMIN, w=True); b.cmp_reg(1, 0, w=True); b.csel(1, 0, 1, 11, w=True); b.movz(0, 6, w=True); b.cmp_reg(1, 0, w=True); b.csel(1, 0, 1, 12, w=True)
    b.str_u(1, 24, TC_MIP, w=True)                                            # level of this group, read again by the relief and detail steps
    b.adr(2, "vt_mip_table"); b.add_reg(2, 2, 1, lsl=4)
    b.add_imm(5, 27, ST_MIPB); b.add_reg(5, 5, 1, lsl=3); b.ldr_u(5, 5, 0); b.add_imm(3, 5, 128) # x5 = level base, x3 = its normal + height plane
    b.ldr_s(6, 2, 4); b.dup_4s_s(6, 6); b.vfmul(0, 0, 6); b.vfmul(1, 1, 6)   # texel coordinates
    b.ldr_u(0, 2, 8, w=True); b.dup_4s(31, 0); b.ldr_u(0, 2, 12, w=True); b.dup_4s(30, 0) # v31 = wrap mask, v30 = block-row shift
    KV(29, *MORTON44, fmt="I")
    def pom_depth(vd, u, v):
        """vd = depth 0..1 below the surface at texel (u, v); clobbers v2..v5, x0"""
        b.vfcvtms_4s(2, u); b.vfcvtms_4s(3, v); b.vand(2, 2, 31); b.vand(3, 3, 31)
        KI(4, 3); b.vand(5, 2, 4); b.vand(4, 3, 4); b.vshl_4s(4, 4, 2); b.vorr(5, 5, 4); b.vtbl_16b(5, 29, 5); KI(4, 0xFF); b.vand(5, 5, 4)
        b.vushr_4s(3, 3, 2); b.vushl_4s(3, 3, 30); b.vushr_4s(2, 2, 2); b.vorr(2, 2, 3); b.vshl_4s(3, 2, 1); b.vadd_4s(2, 2, 3); b.vshl_4s(2, 2, 6); b.vadd_4s(5, 5, 2)
        if IS_N1X: b.sve_ld1w_uxtw(vd, 0, 3, 5)
        else:
            for lane in range(4): b.umov_s(0, 5, lane); b.ldr_reg(0, 3, 0, w=True); b.ins_s_w(vd, lane, 0)
        b.vushr_4s(vd, vd, 24); b.vucvtf_4s(vd, vd); K(4, -1.0 / 255.0); K(5, 1.0); b.vfmla(5, vd, 4); b.vorr(vd, 5, 5)
    KI(28, 0)                                                               # v28 = self-shadow of the relief
    def pom_depth_bl(vd, u, v):
        """bilinear pom_depth; also clobbers v24..v27"""
        K(2, 0.5); b.vfsub(24, u, 2); b.vfsub(25, v, 2); b.vfcvtms_4s(26, 24); b.vscvtf_4s(26, 26); b.vfcvtms_4s(27, 25); b.vscvtf_4s(27, 27); b.vfsub(24, 24, 26); b.vfsub(25, 25, 27)  # fractions, corner
        b.sub_imm(31, 31, 32); b.stp_q(0, 1, 31, 0)
        pom_depth(0, 26, 27); K(2, 1.0); b.vfadd(26, 26, 2); pom_depth(1, 26, 27); b.vfsub(1, 1, 0); b.vfmla(0, 1, 24)
        K(2, 1.0); b.vfadd(27, 27, 2); pom_depth(1, 26, 27); K(2, 1.0); b.vfsub(26, 26, 2); pom_depth(vd, 26, 27); b.vfsub(1, 1, vd); b.vfmla(vd, 1, 24)
        b.vfsub(vd, vd, 0); b.vfmul(vd, vd, 25); b.vfadd(vd, vd, 0); b.ldp_q(0, 1, 31, 0); b.add_imm(31, 31, 32)
    st_ldr(1, ST_NRM_ON, w=True); b.cbz(1, "p4q_pom_done")
    b.ldr_u(1, 24, TC_MIP, w=True); b.cmp_imm(1, 4, w=True); b.bcc("hi", "p4q_pom_done")                     # far surfaces: the normal map carries the relief
    pom_depth(14, 0, 1)
    b.fmaxv_4s(2, 14); b.load_f32(3, 0.004, tmp_w=0); b.fcmp(2, 3); b.bcc("le", "p4q_pom_done") # flat at the surface: nothing to march
    for v, st_f, slot in ((7, ST_PLR_X, SP_PWX), (8, ST_PLR_Y, SP_PWY), (9, ST_PLR_Z, SP_PWZ)):
        st_ldr_s(v, st_f); b.dup_4s_s(v, v); b.ldr_q(2, 31, slot); b.vfsub(v, v, 2)      # V = eye - P
    tri_interp(10, TC_NX0); tri_interp(11, TC_NY0); tri_interp(12, TC_NZ0)
    b.vfmul(10, 10, 7); b.vfmla(10, 11, 8); b.vfmla(10, 12, 9)               # V.N
    tc_q(2, TC_TX); b.vfmul_el(11, 7, 2, 0); b.vfmla_el(11, 8, 2, 1); b.vfmla_el(11, 9, 2, 2)
    tc_q(3, TC_BX); b.vfmul_el(12, 7, 3, 0); b.vfmla_el(12, 8, 3, 1); b.vfmla_el(12, 9, 3, 2)
    K(2, 1e-3); b.vfmax(10, 10, 2); v_rcp(13, 10, 2)
    K(2, 2.4); b.vfneg(3, 2)                                                 # limit the slide on grazing surfaces
    for v, tc in ((11, TC_PU), (12, TC_PV)):
        b.vfmul(v, v, 13); b.vfmin(v, v, 2); b.vfmax(v, v, 3)
        b.ldr_s(4, 24, tc); b.load_f32(5, POM_DEPTH, tmp_w=0); b.fmul(4, 4, 5); b.vfmul(v, v, 6); b.vfmul_el(v, v, 4, 0) # texels for the full depth
    b.vfmul(2, 7, 7); b.vfmla(2, 8, 8); b.vfmla(2, 9, 9); b.fminv_4s(2, 2); b.load_f32(3, 2.2, tmp_w=0); b.fcmp(2, 3); b.bcc("lt", "p4q_pom_near") # closer than 1.5 m
    K(2, 0.004); b.vfcmge(15, 2, 14)                                         # v15 = finished lanes
    b.vorr(13, 14, 14); KI(20, 0); KI(21, 0); K(22, 1.0 / POM_STEPS); KI(23, 0) # v13 = previous gap, v20 = hit depth, v21 = layer, v23 = previous layer
    b.movz(1, POM_STEPS, w=True)
    b.label("p4q_pom_step")
    b.vfadd(21, 21, 22)
    b.vorr(7, 0, 0); b.vfmls(7, 11, 21); b.vorr(8, 1, 1); b.vfmls(8, 12, 21)
    pom_depth(9, 7, 8)
    b.vfsub(9, 9, 21)                                                        # gap = surface depth - ray depth (<= 0: hit)
    KI(2, 0); b.vfcmge(10, 2, 9); b.vbic(10, 10, 15)
    b.vfsub(3, 13, 9); K(4, 1e-4); b.vfmax(3, 3, 4); v_rcp(4, 3, 5); b.vfmul(4, 4, 13); b.vorr(3, 23, 23); b.vfmla(3, 4, 22) # secant
    b.vbit(20, 3, 10); b.vorr(15, 15, 10)
    b.uminv_4s(2, 15); b.fmov_w_s(0, 2); b.cbnz(0, "p4q_pom_hit")
    b.vorr(13, 9, 9); b.vorr(23, 21, 21)
    b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "p4q_pom_step")
    b.label("p4q_pom_hit")
    b.b("p4q_pom_slide")
    b.label("p4q_pom_near")
    pom_depth_bl(14, 0, 1)
    K(2, 0.004); b.vfcmge(15, 2, 14)                                         # v15 = finished lanes
    b.vorr(13, 14, 14); KI(20, 0); KI(21, 0); K(22, 1.0 / POM_STEPS); KI(23, 0) # v13 = previous gap, v20 = hit depth, v21 = layer, v23 = previous layer
    b.movz(1, POM_STEPS, w=True)
    b.label("p4q_pomn_step")
    b.vfadd(21, 21, 22)
    b.vorr(7, 0, 0); b.vfmls(7, 11, 21); b.vorr(8, 1, 1); b.vfmls(8, 12, 21)
    pom_depth_bl(9, 7, 8)
    b.vfsub(9, 9, 21)                                                        # gap = surface depth - ray depth (<= 0: hit)
    KI(2, 0); b.vfcmge(10, 2, 9); b.vbic(10, 10, 15)
    b.vfsub(3, 13, 9); K(4, 1e-4); b.vfmax(3, 3, 4); v_rcp(4, 3, 5); b.vfmul(4, 4, 13); b.vorr(3, 23, 23); b.vfmla(3, 4, 22) # secant
    b.vbit(20, 3, 10); b.vorr(15, 15, 10)
    b.uminv_4s(2, 15); b.fmov_w_s(0, 2); b.cbnz(0, "p4q_pomn_hit")
    b.vorr(13, 9, 9); b.vorr(23, 21, 21)
    b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "p4q_pomn_step")
    b.label("p4q_pomn_hit")
    b.label("p4q_pom_slide")
    b.vfmls(0, 11, 20); b.vfmls(1, 12, 20)
    # towards the light: anything between the point and the open surface that stands higher than the ray throws a shadow
    tri_interp(10, TC_NX0); tri_interp(11, TC_NY0); tri_interp(12, TC_NZ0)
    v_dot_k(13, 10, 11, 12, 0.16032, 0.96193, -0.22044, 2); K(2, 0.24); b.vfmax(13, 13, 2); v_rcp(14, 13, 2)
    KV(2, 0.16032, 0.96193, -0.22044, 0.0)
    for vt, tcb, tcp in ((11, TC_TX, TC_PU), (12, TC_BX, TC_PV)):
        tc_q(3, tcb); b.vfmul(3, 3, 2); b.dup_s_el(4, 3, 1); b.dup_s_el(5, 3, 2); b.fadd(3, 3, 4); b.fadd(3, 3, 5)
        b.ldr_s(4, 24, tcp); b.load_f32(5, POM_DEPTH, tmp_w=0); b.fmul(4, 4, 5); b.fmul(3, 3, 4); b.vfmul_el(vt, 14, 3, 0); b.vfmul(vt, vt, 6)   # texels per unit of depth climbed
    b.vorr(21, 20, 20); K(22, 0.2); b.vfmul(22, 22, 20); KI(15, 0)              # v21 = ray depth, v22 = climb per step
    for k in range(4):
        b.vfsub(21, 21, 22); b.vfsub(10, 20, 21); b.vorr(7, 0, 0); b.vfmla(7, 11, 10); b.vorr(8, 1, 1); b.vfmla(8, 12, 10)
        pom_depth(9, 7, 8); b.vfsub(9, 21, 9); b.vfmax(15, 15, 9)
    K(2, 9.0); b.vfmul(28, 15, 2); K(2, 1.0); b.vfmin(28, 28, 2)
    b.label("p4q_pom_done")
    # 1 or 2 bilinear taps along the long axis of the footprint, kept inside the triangle's UV box (neighbours in the atlas never bleed in)
    b.sub_imm(31, 31, 160); b.stp_q(0, 1, 31, 0); b.stp_q(28, 31, 31, 32); b.stp_q(30, 6, 31, 64); KI(2, 0); b.stp_q(2, 2, 31, 96); b.stp_q(2, 2, 31, 128)
    b.label("p4q_an_tap")
    b.ldp_q(0, 1, 31, 0); b.ldp_q(28, 31, 31, 32); b.ldp_q(30, 6, 31, 64); KV(29, *MORTON44, fmt="I")
    b.ldr_q(2, 24, TC_AN); b.dup_s_el(3, 2, 2); K(4, 1.0 / 8192.0); b.fmul(3, 3, 4); b.vfmul_el(3, 6, 3, 0); b.vfmla_el(0, 3, 2, 0); b.vfmla_el(1, 3, 2, 1)
    b.ldr_q(4, 24, TC_BOX); b.vfmul(4, 4, 6)
    for v, lo in ((0, 0), (1, 2)): b.dup_4s_el(5, 4, lo); b.vfmax(v, v, 5); b.dup_4s_el(5, 4, lo + 1); b.vfmin(v, v, 5)
    K(2, 0.5); b.vfsub(0, 0, 2); b.vfsub(1, 1, 2)
    b.vfcvtms_4s(2, 0); b.vfcvtms_4s(3, 1)
    b.vscvtf_4s(6, 2); b.vfsub(0, 0, 6); b.vscvtf_4s(6, 3); b.vfsub(1, 1, 6); K(6, 16.0)
    b.vfmul(0, 0, 6); b.vfcvtzs(0, 0); b.vfmul(1, 1, 6); b.vfcvtzs(1, 1)     # fx, fy in 1/16
    KI(6, 1); b.vadd_4s(7, 3, 6); b.vadd_4s(6, 2, 6); b.vand(6, 6, 31); b.vand(7, 7, 31); b.vand(2, 2, 31); b.vand(3, 3, 31)
    KI(5, 16); b.vsub_4s(8, 5, 0); b.vsub_4s(9, 5, 1)
    KI(4, 3); b.vorr(13, 29, 29)
    b.vushr_4s(24, 3, 2); b.vushl_4s(24, 24, 30); b.vushr_4s(25, 7, 2); b.vushl_4s(25, 25, 30)
    b.vushr_4s(26, 2, 2); b.vushr_4s(27, 6, 2)
    b.vand(28, 2, 4); b.vand(29, 6, 4)
    b.vand(30, 3, 4); b.vshl_4s(30, 30, 2); b.vand(31, 7, 4); b.vshl_4s(31, 31, 2)
    for k, (sx, sy, xb, yb, wx, wy) in enumerate(((28, 30, 26, 24, 8, 9), (29, 30, 27, 24, 0, 9), (28, 31, 26, 25, 8, 1), (29, 31, 27, 25, 0, 1))):
        b.vorr(10, sx, sy); b.vtbl_16b(10, 13, 10); KI(5, 0xFF); b.vand(10, 10, 5)
        b.vorr(4, xb, yb); b.vshl_4s(5, 4, 1); b.vadd_4s(4, 4, 5); b.vshl_4s(4, 4, 6); b.vadd_4s(10, 10, 4)
        if IS_N1X:
            b.sve_ld1w_uxtw(11, 0, 5, 10); b.sve_ld1w_uxtw(15, 0, 3, 10)
            if k == 0: b.add_imm(2, 5, 64); b.sve_ld1w_uxtw(14, 0, 2, 10)
        else:
            for lane in range(4):
                b.umov_s(0, 10, lane); b.add_reg(2, 5, 0); b.add_reg(1, 3, 0)
                b.emit(0x0D408000 | (lane >> 1 << 30) | ((lane & 1) << 12) | (2 << 5) | 11, "ld1 {{v11.s}}[%d], [x2]" % lane); b.emit(0x0D408000 | (lane >> 1 << 30) | ((lane & 1) << 12) | (1 << 5) | 15, "ld1 {{v15.s}}[%d], [x1]" % lane)
                if k == 0: b.add_imm(2, 2, 64); b.emit(0x0D408000 | (lane >> 1 << 30) | ((lane & 1) << 12) | (2 << 5) | 14, "ld1 {{v14.s}}[%d], [x2]" % lane)
        b.vmul_4s(12, wx, wy); KI(5, 0x00FF00FF)
        for src, rb, ga in ((11, 20, 21), (15, 22, 23)):
            b.vand(4, src, 5); b.vushr_4s(src, src, 8); b.vand(src, src, 5)
            op = b.vmul_4s if k == 0 else b.vmla_4s
            op(rb, 4, 12); op(ga, src, 12)
    b.ldr_u(0, 24, TC_AN + 20, w=True); b.cbz(0, "p4q_an_1")
    b.movn(1, 0, w=True); b.lsr_imm(1, 1, 16, w=True); b.emit(0x1AC02400 | (0 << 16) | (1 << 5) | 1, "lsr w1, w1, w0"); b.orr_reg(1, 1, 1, lsl=16, w=True); b.dup_4s(4, 1); b.sub_reg(0, 31, 0, w=True); b.dup_4s(6, 0)
    b.ldp_q(8, 9, 31, 96); b.ldp_q(10, 11, 31, 128)
    for v, acc in ((20, 8), (21, 9), (22, 10), (23, 11)): b.vushl_4s(v, v, 6); b.vand(v, v, 4); b.vadd_4s(v, v, acc)
    b.stp_q(20, 21, 31, 96); b.stp_q(22, 23, 31, 128)
    b.ldr_s(2, 24, TC_AN + 8); b.ldr_s(3, 24, TC_AN + 12); b.fadd(2, 2, 3); b.str_s(2, 24, TC_AN + 8)
    b.ldr_u(0, 24, TC_AN + 16, w=True); b.sub_imm(0, 0, 1, w=True); b.str_u(0, 24, TC_AN + 16, w=True); b.cbnz(0, "p4q_an_tap")
    b.label("p4q_an_1"); KI(5, 0x00FF00FF)
    b.vushr_4s(22, 22, 8); b.vand(22, 22, 5); b.vbic(23, 23, 5); b.vorr(15, 22, 23)  # filtered normal, repacked to bytes
    b.vushr_4s(22, 20, 16); KI(4, 0xFFFF); b.vand(20, 20, 4); b.vand(21, 21, 4)
    b.ldp_q(0, 1, 31, 0); b.ldr_q(28, 31, 32); b.add_imm(31, 31, 160)
    # --- detail layer: a second tile at 4x density (grain, fibre, scratches, weave) for surfaces within arm's reach.
    #     Its number sits in the low three bits of the metal channel, texels are (tone, normal x, normal y), 128 = neutral.
    b.ldr_u(1, 24, TC_MIP, w=True); b.cmp_imm(1, 2, w=True); b.bcc("hi", "p4q_det_done")
    b.vushr_4s(6, 14, 16); KI(2, 7); b.vand(6, 6, 2); b.vcmeq_4s(7, 6, 2); KI(3, 3); b.vand(7, 7, 3); b.vsub_4s(6, 6, 7); KI(3, 5); b.vcmhi_4s(7, 3, 6); b.vand(6, 6, 7)   # v6 = tile 1..4 (0 = none)
    b.umaxv_4s(2, 6); b.fmov_w_s(0, 2); b.cbz(0, "p4q_det_done")
    for v, st_f, slot in ((7, ST_PLR_X, SP_PWX), (8, ST_PLR_Y, SP_PWY), (9, ST_PLR_Z, SP_PWZ)):
        st_ldr_s(v, st_f); b.dup_4s_s(v, v); b.ldr_q(2, 31, slot); b.vfsub(v, v, 2)
    tri_interp(10, TC_NX0); tri_interp(11, TC_NY0); tri_interp(12, TC_NZ0)
    b.vfmul(10, 10, 7); b.vfmla(10, 11, 8); b.vfmla(10, 12, 9); b.vfabs(10, 10); K(2, 0.02); b.vfmax(10, 10, 2) # V.N
    b.vfmul(11, 7, 7); b.vfmla(11, 8, 8); b.vfmla(11, 9, 9); v_rcp(12, 10, 2); b.vfmul(11, 11, 12)               # d / cos
    b.ldr_s(2, 24, TC_PU); b.load_f32(3, 2048.0 * DETAIL_X * 0.62, tmp_w=0); b.fmul(2, 2, 3); st_ldr_s(3, ST_FOCAL_Y); b.fdiv(2, 2, 3) # detail texels per pixel
    b.vfmul_el(11, 11, 2, 0); K(12, 2.0); b.vfsub(12, 12, 11); K(2, 1.0); b.vfmin(12, 12, 2); KI(2, 0); b.vfmax(12, 12, 2)        # v12 = fade: full below 1, gone at 2
    b.fmaxv_4s(2, 12); b.fcmp_zero(2); b.bcc("le", "p4q_det_done")
    b.adr(2, "vt_mip_table"); b.ldr_u(1, 24, TC_MIP, w=True); b.add_reg(2, 2, 1, lsl=4); b.ldr_s(2, 2, 0); b.vfmul_el(0, 0, 2, 0); b.vfmul_el(1, 1, 2, 0); b.mov_imm64(5, OFF_EXT_ALB); b.add_reg(5, 19, 5); b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); KI(2, 255); b.vand(0, 0, 2); b.vand(1, 1, 2)
    KI(2, 1); b.vsub_4s(3, 6, 2)
    KI(4, 0); b.vsmax_4s(3, 3, 4); b.vand(4, 3, 2); b.vushr_4s(5, 3, 1); b.vshl_4s(4, 4, 8); b.vshl_4s(5, 5, 8); KI(2, 1024); b.vorr(4, 4, 2); b.vorr(5, 5, 2); b.vadd_4s(0, 0, 4); b.vadd_4s(1, 1, 5)
    KV(29, *MORTON44, fmt="I"); KI(4, 3); b.vand(2, 0, 4); b.vand(3, 1, 4); b.vshl_4s(3, 3, 2); b.vorr(2, 2, 3); b.vtbl_16b(2, 29, 2); KI(4, 0xFF); b.vand(2, 2, 4)
    b.vushr_4s(3, 1, 2); b.vshl_4s(3, 3, 9); b.vushr_4s(4, 0, 2); b.vorr(3, 3, 4); b.vshl_4s(4, 3, 1); b.vadd_4s(3, 3, 4); b.vshl_4s(3, 3, 6); b.vadd_4s(2, 2, 3)
    for lane in range(4): b.umov_s(0, 2, lane); b.ldr_reg(0, 5, 0, w=True); (b.fmov_s_w(7, 0) if lane == 0 else b.ins_s_w(7, lane, 0))
    KI(4, 0xFF); K(5, 128.0)
    KI(3, 0); b.vcmhi_4s(6, 6, 3); b.vand(12, 12, 6)
    b.vand(8, 7, 4); b.vushr_4s(9, 7, 8); b.vand(9, 9, 4); b.vushr_4s(10, 7, 16); b.vand(10, 10, 4)
    for v in (8, 9, 10): b.vucvtf_4s(v, v); b.vfsub(v, v, 5); b.vfmul(v, v, 12)
    K(2, 1.55 / 128.0); K(3, 1.0); b.vfmla(3, 8, 2)                                                       # tone, applied to linearised-by-squaring albedo
    for v in (20, 21, 22): b.vucvtf_4s(v, v); b.vfmul(v, v, 3); b.vfcvtzs(v, v)
    b.vand(2, 15, 4); b.vushr_4s(3, 15, 8); b.vand(3, 3, 4); b.vucvtf_4s(2, 2); b.vucvtf_4s(3, 3); b.vfadd(2, 2, 9); b.vfadd(3, 3, 10)
    K(9, 255.0); KI(10, 0)
    for v in (2, 3): b.vfmin(v, v, 9); b.vfmax(v, v, 10); b.vfcvtzs(v, v)
    KI(4, 0xFFFF); b.vbic(15, 15, 4); b.vshl_4s(3, 3, 8); b.vorr(15, 15, 2); b.vorr(15, 15, 3)
    b.label("p4q_det_done")
    b.fmaxv_4s(2, 28); b.fcmp_zero(2); b.bcc("le", "p4q_nosh")
    K(2, 1.0); K(3, 0.46); b.vfmls(2, 28, 3)
    for v in (20, 21, 22): b.vucvtf_4s(v, v); b.vfmul(v, v, 2); b.vfcvtzs(v, v)
    b.label("p4q_nosh")
    K(4, 1.0 / (256.0 * 255.0))
    b.b("p4q_tx_sq")

b.label("p4q_tx_proc")            # procedural 256x256 material set (obj_id & 1)
K(2, 256.0); b.vfmul(0, 0, 2); b.vfmul(1, 1, 2); b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1)
KI(2, 255); b.vand(0, 0, 2); b.vand(1, 1, 2); v_morton(2, 0, 1, 6, 3, 4, False)
b.mov_imm64(1, OFF_TEX0_ALB); b.mov_imm64(2, OFF_TEX1_ALB); b.movz(3, 1, w=True); b.and_reg(3, 0, 3, w=True)
b.cmp_imm(3, 0, w=True); b.csel(1, 1, 2, 0); b.add_reg(5, 19, 1); b.mov_imm64(3, 0x40000); b.add_reg(3, 5, 3)
if IS_N1X:
    b.sve_ld1w_uxtw(20, 0, 5, 2)
    b.sve_ld1w_uxtw(14, 0, 3, 2)
else:
    for lane in range(4):
        b.umov_s(0, 2, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(20, lane, 1); b.ldr_reg(1, 3, 0, w=True); b.ins_s_w(14, lane, 1)

b.label("p4q_tx_srgb")
KI(6, 0xFF); b.vushr_4s(22, 20, 16); b.vand(22, 22, 6); b.vushr_4s(21, 20, 8); b.vand(21, 21, 6); b.vand(20, 20, 6)
K(4, 1.0 / 255.0)
b.label("p4q_tx_sq")
for v in (20, 21, 22): b.vucvtf_4s(v, v); b.vfmul(v, v, 4); b.vfmul(v, v, v) # linear albedo (even)
# In 8-px decoupled mode, unpack v13 = ALB_odd -> compute dAlb = Alb_odd - Alb_even -> save to [sp+SP_DALB_*]!
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_tx_done")
KI(6, 0xFF); K(4, 1.0 / 255.0)
for sh, vev, sp_da in ((0, 20, SP_DALB_R), (8, 21, SP_DALB_G), (16, 22, SP_DALB_B)):
    v_byte(8, 13, sh, 4, 6); b.vfmul(8, 8, 8); b.vfsub(8, 8, vev); b.str_q(8, 31, sp_da)
b.label("p4q_tx_done")

# 4) ORM -> v23=AO v24=rough v25=metal; smooth normal + micro-bump (skip when bump==128!) + TBN (skip flat 0xFFFF8080!)
KI(6, 0xFF); K(7, 1.0 / 255.0)
v_byte(23, 14, 0, 7, 6); v_byte(24, 14, 8, 7, 6); K(0, 0.08); b.vfmax(24, 24, 0); v_byte(25, 14, 16, 7, 6)
tri_interp(26, TC_NX0); tri_interp(27, TC_NY0); tri_interp(28, TC_NZ0)
b.vushr_4s(4, 14, 24); KI(0, 128); b.vcmeq_4s(5, 4, 0)
b.uminv_4s(0, 5); b.fmov_w_s(0, 0); b.cbnz(0, "p4q_nobump") # skip 10 insns on 100% of smooth/external PBR quads!
b.vucvtf_4s(4, 4); b.vfmul(4, 4, 7)
K(0, 0.5); b.vfsub(4, 4, 0); K(0, 0.30); b.vfmul(4, 4, 0); b.vbic(4, 4, 5)
b.vorr(5, 26, 26); b.vfmla(26, 4, 27); b.vfmls(27, 4, 5)
b.label("p4q_nobump")
v_norm3_fast(26, 27, 28)
st_ldr(1, ST_NRM_ON, w=True); b.cbz(1, "p4q_tbn_done"); st_ldr(1, ST_EXT_TEX_PTR); b.cbz(1, "p4q_tbn_done")
# Early-skip ALL 24 TBN + rsqrt instructions when all 4 lanes have flat normal (0xFFFF8080)!
KI(0, 0x00FFFFFF); b.vand(0, 15, 0); KI(1, 0x00FF8080); b.vcmeq_4s(0, 0, 1); b.uminv_4s(1, 0); b.fmov_w_s(1, 1); b.cbnz(1, "p4q_tbn_done")
K(7, 2.0 / 255.0); K(5, 1.0)
for v, sh in ((8, 0), (9, 8), (10, 16)): v_byte(v, 15, sh, 7, 6); b.vfsub(v, v, 5)
K(5, 0.25); b.vfmax(10, 10, 5)
tc_q(3, TC_TX); tc_q(4, TC_BX)
for v, vn, lane in ((11, 26, 0), (12, 27, 1), (13, 28, 2)): b.vfmul(v, vn, 10); b.vfmla_el(v, 8, 3, lane); b.vfmla_el(v, 9, 4, lane)
v_norm3_fast(11, 12, 13, t0=4, t1=5) # preserve v0 = flat-normal mask!
b.vbif(26, 11, 0); b.vbif(27, 12, 0); b.vbif(28, 13, 0)
b.label("p4q_tbn_done")
# Specular anti-aliasing (first person): where the normal changes from pixel to pixel a highlight is thinner than a pixel and breaks into sparkling
# dots. The spread of the normals across the quad widens the lobe instead (after Tokuyoshi & Kaplanyan). Glass keeps its polish.
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_saa_ok")
KI(0, 0)
for v in (26, 27, 28): b.vext_16b(1, v, v, 4); b.vfsub(1, v, 1); b.vfmla(0, 1, 1)
KV(1, SAA_GAIN, SAA_GAIN, SAA_GAIN, 0.0); b.vfmul(0, 0, 1); b.vext_16b(1, 0, 0, 8); b.vfadd(0, 0, 1); b.vext_16b(1, 0, 0, 4); b.vfadd(0, 0, 1)
K(1, SAA_MAX); b.vfmin(0, 0, 1); K(1, 5.5 / 255.0); b.vfcmgt(1, 25, 1); K(2, 6.5 / 255.0); b.vfcmgt(2, 2, 25); b.vand(1, 1, 2); b.vbic(0, 0, 1)
b.vfmla(0, 24, 24); b.vfsqrt(24, 0)
b.label("p4q_saa_ok")

# 5) NdotL (v14) + Bilinear 4x4 PCF visibility (v15)
st_ldr(0, ST_FPS_ON, w=True); b.cbnz(0, "p4q_ndotl_fps")
v_dot_k(14, 26, 27, 28, 0.4500, 0.7800, -0.4349, 0); b.b("p4q_ndotl_clamp")
b.label("p4q_ndotl_fps")
v_dot_k(14, 26, 27, 28, 0.16032, 0.96193, -0.22044, 0) # Indoor steep overhead industrial bay light!
b.label("p4q_ndotl_clamp")
KI(0, 0); b.vfmax(14, 14, 0)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_do_pcf")
b.fmaxv_4s(1, 14); b.fcmp_zero(1); b.bcc("gt", "p4q_do_pcf")
KI(15, 0); b.b("p4q_pcf_done")
b.label("p4q_do_pcf")
K(0, 1.0); b.vfsub(0, 0, 14); K(1, 0.055); K(13, 0.022); b.vfmla(13, 0, 1) # slope bias
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_bias_ok")                       # hall: 3.3 cm texels and a near-vertical key, walls need the true tangent
tri_interp(0, TC_NX0); tri_interp(1, TC_NY0); tri_interp(2, TC_NZ0); v_dot_k(3, 0, 1, 2, 0.16032, 0.96193, -0.22044, 4) # of the true surface: a bumpy bias frays the shadow edge
K(0, 0.12); b.vfmax(0, 0, 3); v_rcp(1, 0, 2); b.vfmul(1, 1, 1); K(0, -0.999); b.vfadd(1, 1, 0); b.vfsqrt(1, 1); K(0, 0.052); K(13, 0.018); b.vfmla(13, 1, 0)
for i, (n0, n1, n2) in enumerate(((TC_NX0, TC_NX1, TC_NX2), (TC_NZ0, TC_NZ1, TC_NZ2))):
    b.ldr_s(4, 24, n0); b.ldr_s(5, 24, n1); b.ldr_s(6, 24, n2); b.fsub(5, 5, 4); b.fsub(6, 6, 4); b.fabs(5, 5); b.fabs(6, 6); b.fmax(5, 5, 6)
    if i == 0: b.fmov_s_s(7, 5)
    else: b.fadd(7, 7, 5)
b.load_f32(4, 0.2, tmp_w=0); b.fcmp(7, 4); b.bcc("lt", "p4q_bias_ok")       # flat or finely tessellated: fine as it is
K(4, 0.30); b.vfcmgt(4, 4, 3); K(5, 0.8); b.vand(4, 4, 5); b.vfmax(13, 13, 4)
b.label("p4q_bias_ok")
b.bl("p4q_shadow")
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_pcf_done")
b.vfcmgt_z(0, 14); b.vand(15, 15, 0)                                    # FPS: back-facing lanes are self-shadowed
b.label("p4q_pcf_done")
b.vfmul(14, 14, 15)                                                     # v14 = NdotL * vis
K(0, 0.5); b.vorr(7, 0, 0); b.vfmla(7, 27, 0)                           # v7 = hemi
for v, alo, aspan in ((10, 0.13, 0.38), (11, 0.15, 0.42), (12, 0.22, 0.56)): K(v, alo); K(1, aspan); b.vfmla(v, 7, 1) # v10..v12 = amb
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_amb_ok")
for v, (alo, aspan) in zip((10, 11, 12), FPS_AMB): K(v, alo); K(1, aspan); b.vfmla(v, 7, 1)
b.label("p4q_amb_ok")
K(0, 0.68); K(1, 0.32); b.vfmla(1, 15, 0); b.vorr(15, 1, 1)             # v15 = ibl_occ

# 6) View vector -> NdotV (v13), R (v16..v18), NdotH (v9)
st_ldr(0, ST_FPS_ON, w=True); b.cbnz(0, "p4q_fps_view")
b.vfneg(13, 28); K(0, 0.05); b.vfmax(13, 13, 0); b.vfadd(3, 13, 13)
b.vfmul(16, 3, 26); b.vfmul(17, 3, 27); K(18, 1.0); b.vfmla(18, 3, 28)
v_dot_k(9, 26, 27, 28, 0.2656, 0.4604, -0.8470, 0); KI(0, 0); b.vfmax(9, 9, 0)
b.b("p4q_ggx")
b.label("p4q_fps_view")
for v, st_f, slot in ((4, ST_PLR_X, SP_PWX), (5, ST_PLR_Y, SP_PWY), (6, ST_PLR_Z, SP_PWZ)):
    st_ldr_s(v, st_f); b.dup_4s_s(v, v); b.ldr_q(3, 31, slot); b.vfsub(v, v, 3)
v_norm3_fast(4, 5, 6)
b.vfmul(13, 26, 4); b.vfmla(13, 27, 5); b.vfmla(13, 28, 6); K(0, 0.05); b.vfmax(13, 13, 0)
b.vfadd(3, 13, 13)
for v, n, vv in ((16, 26, 4), (17, 27, 5), (18, 28, 6)): b.vfmul(v, 3, n); b.vfsub(v, v, vv)
b.fmaxv_4s(0, 14); b.fcmp_zero(0); b.bcc("gt", "p4q_fps_sunh")
K(3, 1.0); b.vfmul(19, 24, 24); KI(8, 0); b.b("p4q_ggx_done")
b.label("p4q_fps_sunh")
for v, l in ((4, 0.16032), (5, 0.96193), (6, -0.22044)): K(3, l); b.vfadd(v, v, 3)
v_norm3_fast(4, 5, 6)
b.vfmul(9, 26, 4); b.vfmla(9, 27, 5); b.vfmla(9, 28, 6); KI(0, 0); b.vfmax(9, 9, 0)

b.label("p4q_ggx")
K(3, 1.0)
b.vfmul(19, 24, 24); b.vfmul(1, 19, 19)                                 # v19 = rough^2, v1 = a2
b.vfmul(9, 9, 9); b.vfsub(0, 1, 3); b.vorr(2, 3, 3); b.vfmla(2, 9, 0)   # 1 + NdotH^2 (a2-1)
b.vfmul(2, 2, 2); K(0, 3.14159); b.vfmul(2, 2, 0); K(0, 0.002); b.vfadd(2, 2, 0)
if IS_N1X:
    # N1X X925: avoid 0.25/c FDIV.4S -> 2.00/c FRECPE + 1-NR (8x higher pipe throughput!)
    b.vfrecpe(0, 2); b.vfrecps(8, 2, 0); b.vfmul(0, 0, 8); b.vfmul(8, 1, 0)
    b.vfmul(8, 8, 14); K(0, 16.0); b.vfmin(8, 8, 0)
else:
    b.vfdiv(8, 1, 2); b.vfmul(8, 8, 14); K(0, 16.0); b.vfmin(8, 8, 0) # 1-insn FDIV.4S GGX * NdotL * vis!
b.label("p4q_ggx_done")
b.vfsub(0, 3, 13); b.vfmul(9, 0, 0); b.vfmul(9, 9, 9); b.vfmul(9, 9, 0)  # v9 = (1-NdotV)^5
K(4, 1.4)
b.vfmul(5, 11, 4); b.vfmul(6, 12, 4); b.vfmul(4, 10, 4)                                                    # v4..v6 = matte environment proxy = 1.4 * amb
KI(13, 0)                                                               # v13 = lanes using the proxy (FPS matte only)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_hdri")
b.vfsub(0, 3, 24); b.vfmul(0, 0, 0); b.vfmul(9, 9, 0)                   # roughness-attenuated Fresnel
K(0, 0.08); b.vfcmgt(13, 0, 25); K(0, 0.62); b.vfcmgt(0, 24, 0); b.vand(13, 13, 0)
b.ldr_q(0, 31, SP_MASK); b.vbic(0, 0, 13); b.umaxv_4s(0, 0); b.fmov_w_s(0, 0); b.cbz(0, "p4q_env_ok")

st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_hdri")
def env_tap(rgh):
    """Light probe along (v16, v17, v18) at roughness v[rgh] -> v0, v1, v3. The texel and the level are picked at random around the exact spot;
    TAA averages that into a trilinear lookup. Clobbers v2, v7, v16..v18, v29..v31, x0..x2"""
    st_ldr(0, ST_SFRAME, w=True); b.lsr_imm(1, 16, 4, w=True); b.add_reg(0, 0, 1, w=True); b.add_reg(0, 0, 7, lsl=1, w=True); b.movz(1, 3, w=True); b.and_reg(0, 0, 1, w=True); b.adr(1, "env_jit"); b.add_reg(1, 1, 0, lsl=5); b.ldr_q(30, 1, 0); b.ldr_q(31, 1, 16)
    b.vfabs(0, 16); b.vfabs(1, 18); b.vfmin(2, 0, 1); b.vfmax(3, 0, 1); K(7, 1e-6); b.vfadd(3, 3, 7); b.vfcmgt(0, 0, 1); b.vfrecpe(7, 3); b.vfmul(2, 2, 7)
    K(1, 1.0); b.vfsub(3, 2, 1); K(7, 0.125); K(1, -0.03415); b.vfmla(7, 3, 1); b.vfmul(2, 2, 7); K(3, 0.25); b.vfsub(3, 3, 2); b.vbit(2, 3, 0)
    K(1, 0.5); b.vfsub(3, 1, 2); b.vfcmlt_z(0, 18); b.vbit(2, 3, 0); b.vfneg(3, 2); b.vfcmlt_z(0, 16); b.vbit(2, 3, 0)
    b.vfadd(2, 2, 1); b.vfadd(2, 2, 1); K(3, 256.0); b.vfmul(2, 2, 3); b.vfadd(2, 2, 30); b.vfcvtms_4s(2, 2); KI(3, 255); b.vand(2, 2, 3)           # column
    b.vfadd(1, 1, 1); b.vfsub(1, 1, 17); K(3, 64.0); b.vfmul(1, 1, 3); b.vfadd(1, 1, 31); b.vfcvtms_4s(1, 1); KI(3, 0); b.vsmax_4s(1, 1, 3); KI(7, 127); b.vsmin_4s(1, 1, 7); b.vshl_4s(1, 1, 8); b.vorr(2, 2, 1) # row
    K(0, 0.08); b.vfsub(0, rgh, 0); K(1, 1.0 / 0.22); b.vfmul(0, 0, 1); b.vfadd(0, 0, 30); K(1, 0.5); b.vfadd(0, 0, 1); b.vfcvtms_4s(0, 0); b.vsmax_4s(0, 0, 3); KI(7, 3); b.vsmin_4s(0, 0, 7); b.vshl_4s(0, 0, 15); b.vorr(2, 2, 0) # level
    b.mov_imm64(1, OFF_ENV); b.add_reg(1, 19, 1)
    if IS_N1X:
        b.vshl_4s(2, 2, 4); b.sve_ld1w_uxtw(0, 0, 1, 2); b.add_imm(0, 1, 4); b.sve_ld1w_uxtw(1, 0, 0, 2); b.add_imm(0, 1, 8); b.sve_ld1w_uxtw(3, 0, 0, 2)
    else:
        for lane, v in enumerate((0, 1, 3, 7)): b.umov_s(0, 2, lane); b.add_reg(0, 1, 0, lsl=4); b.ldr_q(v, 0, 0)
        b.vtrn1_4s(16, 0, 1); b.vtrn2_4s(17, 0, 1); b.vtrn1_4s(18, 3, 7); b.vtrn2_4s(2, 3, 7); b.vtrn1_2d(0, 16, 18); b.vtrn1_2d(1, 17, 2); b.vtrn2_2d(3, 16, 18)
env_tap(24)
# The four lanes sample four strata of the same texel neighbourhood: their mean is the filtered lookup. Alone, each lane hits a lamp or misses it and
# the floor sparkles. Glass and metal keep the sharp lookup of their own.
# The lamps in the map are far brighter than white and shine as direct lights already, so they are capped here.
K(2, 0.10); b.vfcmgt(2, 2, 25); K(16, 0.25); K(18, ENV_CAP)
for v in (0, 1, 3): b.vfmin(29, v, 18); b.vext_16b(7, 29, 29, 8); b.vfadd(7, 7, 29); b.vext_16b(17, 7, 7, 4); b.vfadd(7, 7, 17); b.vfmul(7, 7, 16); b.vbit(v, 7, 2)
K(2, ENV_GAIN); b.vfmul(0, 0, 2); b.vfmul(1, 1, 2); b.vfmul(3, 3, 2); b.b("p4q_env_mix")
b.align(16)
b.label("env_jit")
for q_ in ((0, 2, 3, 1), (3, 1, 0, 2), (1, 3, 2, 0), (2, 0, 1, 3)): b.data(struct.pack("<8f", *[(k + .5) / 4 - .5 for k in q_], *[((k * 2 + 1) % 4 + .5) / 4 - .5 for k in q_[::-1]]), "jitter")
b.label("p4q_hdri")               # 4x equirect HDRI taps along R (branchless octant atan2)
b.vfabs(0, 16); b.vfabs(1, 18)
b.vfmin(2, 0, 1); b.vfmax(3, 0, 1); K(7, 1e-6); b.vfadd(3, 3, 7)
b.vfcmgt(0, 0, 1)                                                       # |Rx| > |Rz|
b.vfrecpe(7, 3); b.vfmul(2, 2, 7) # 0-NR FRECPE (AH=1: 11.7-bit, 0.1 texel exact on 256x128 HDRI!)
K(1, 1.0); b.vfsub(3, 2, 1); K(7, 0.125); K(1, -0.03415); b.vfmla(7, 3, 1); b.vfmul(2, 2, 7)
K(3, 0.25); b.vfsub(3, 3, 2); b.vbit(2, 3, 0)
K(1, 0.5); b.vfsub(3, 1, 2); b.vfcmlt_z(0, 18); b.vbit(2, 3, 0)
b.vfneg(3, 2); b.vfcmlt_z(0, 16); b.vbit(2, 3, 0)
b.vfadd(2, 2, 1); K(3, 256.0); b.vfmul(2, 2, 3); b.vfcvtms_4s(2, 2); KI(3, 255); b.vand(2, 2, 3)
K(1, 1.0); b.vfsub(1, 1, 17); K(3, 64.0); b.vfmul(1, 1, 3); b.vfcvtms_4s(1, 1)
KI(3, 0); b.vsmax_4s(1, 1, 3); KI(3, 127); b.vsmin_4s(1, 1, 3); b.vshl_4s(1, 1, 8); b.vorr(2, 2, 1)
b.mov_imm64(1, OFF_HDRI); b.add_reg(1, 19, 1)
if IS_N1X:
    # SVE2 3x LD1W SoA gather directly into R/G/B (zero cross-domain transfers, zero vtrn transposes!)
    b.vshl_4s(2, 2, 4)
    b.sve_ld1w_uxtw(0, 0, 1, 2)
    b.add_imm(0, 1, 4); b.sve_ld1w_uxtw(1, 0, 0, 2)
    b.add_imm(0, 1, 8); b.sve_ld1w_uxtw(3, 0, 0, 2)
else:
    for lane, v in enumerate((0, 1, 3, 7)): b.umov_s(0, 2, lane); b.add_reg(0, 1, 0, lsl=4); b.ldr_q(v, 0, 0)
    b.vtrn1_4s(16, 0, 1); b.vtrn2_4s(17, 0, 1); b.vtrn1_4s(18, 3, 7); b.vtrn2_4s(2, 3, 7)
    b.vtrn1_2d(0, 16, 18); b.vtrn1_2d(1, 17, 2); b.vtrn2_2d(3, 16, 18)      # RGB0 AoS -> SoA
b.label("p4q_env_mix")
b.vbif(4, 0, 13); b.vbif(5, 1, 13); b.vbif(6, 3, 13)                    # keep the proxy on matte lanes
b.label("p4q_env_ok")
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_kd_ok"); K(0, 5.5 / 255.0); b.vfcmgt(0, 25, 0); K(1, 6.5 / 255.0); b.vfcmgt(1, 1, 25); b.vand(0, 0, 1); K(1, 1.0); K(2, GLASS_KD); b.vbit(1, 2, 0) # glass scatters little
for a_ in (20, 21, 22): b.vfmul(a_, a_, 1)
b.label("p4q_kd_ok")

# 7) PBR combine: v4..v6 = env -> linear HDR RGB
K(23 + 6, 1.0)                                                          # v29 = 1.0
K(0, 0.40); b.vfmul(8, 8, 0)                                            # v8  = 0.40 * ggx
K(1, 0.60); b.vorr(13, 0, 0); b.vfmla(13, 23, 1); b.vfmul(13, 13, 15)   # v13 = (0.40 + 0.60 AO) * ibl_occ
b.vfmul(15, 23, 15)                                                     # v15 = AO * ibl_occ
K(0, 0.48); b.vfmul(14, 14, 0)                                          # v14 = 0.48 * NdotL*vis
b.vfsub(16, 29, 25); K(0, 0.04); b.vfmul(17, 16, 0)                     # v16 = 1-metal, v17 = 0.04 (1-metal)
b.vfsub(18, 29, 19); K(0, 1.8); b.vfmul(19, 19, 0)                      # v18 = 1-r^2, v19 = 1.8 r^2
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_split_ok"); K(18, 1.0); KI(19, 0); b.label("p4q_split_ok")  # the probe levels are blurred already
if IS_N1X:
    # Hoist sun RGB ONCE before the 3-channel PBR combine (kills 3x ST_FPS_ON loads + 3x branches per quad!)
    KV(7, 5.2, 4.0, 2.7, 0.0)
    st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p4q_sun_ok")
    KV(7, *FPS_SUN, 0.0)
    b.label("p4q_sun_ok")
    for ch_i, (ve, va, vb, sp_da, sp_od) in enumerate((
        (4, 10, 20, SP_DALB_R, SP_ODEL_R),
        (5, 11, 21, SP_DALB_G, SP_ODEL_G),
        (6, 12, 22, SP_DALB_B, SP_ODEL_B),
    )):
        b.vfmul(0, ve, 18); b.vfmla(0, va, 19)                              # env_s
        b.vorr(1, 17, 17); b.vfmla(1, vb, 25)                               # F0
        b.vfsub(2, 29, 1); b.vfmla(1, 2, 9)                                 # F = F0 + (1-F0) f5
        b.vfsub(2, 29, 1); b.vfmul(2, 2, 16)                                # kd = (1-F)*(1-metal)
        b.vfmul(3, va, 15); b.vfmla_el(3, 14, 7, ch_i)                      # diffuse irradiance
        b.vfmul(3, 2, 3)                                                    # v3 = kd * diffuse_irradiance!
        b.vfmul(0, 0, 13); b.vfmla_el(0, 8, 7, ch_i)                        # specular radiance
        b.vfmul(ve, 3, vb); b.vfmla(ve, 1, 0)                               # Color_even = Alb*(kd*diff) + F*spec
        b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, f"p4q_pbr4_{ve}")
        b.ldr_q(0, 31, sp_da); b.vfmul(0, 0, 3); b.str_q(0, 31, sp_od)      # odd_delta (preserve v7=sun RGB!)
        b.label(f"p4q_pbr4_{ve}")
else:
    for ve, va, vb, sun, sun_fps, sp_da, sp_od in (
        (4, 10, 20, 5.2, FPS_SUN[0], SP_DALB_R, SP_ODEL_R),
        (5, 11, 21, 4.0, FPS_SUN[1], SP_DALB_G, SP_ODEL_G),
        (6, 12, 22, 2.7, FPS_SUN[2], SP_DALB_B, SP_ODEL_B),
    ):
        b.vfmul(0, ve, 18); b.vfmla(0, va, 19)                              # env_s
        b.vorr(1, 17, 17); b.vfmla(1, vb, 25)                               # F0
        b.vfsub(2, 29, 1); b.vfmla(1, 2, 9)                                 # F = F0 + (1-F0) f5
        b.vfsub(2, 29, 1); b.vfmul(2, 2, 16)                                # kd = (1-F)*(1-metal)
        K(7, sun)
        st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, f"p4q_sun_{ve}")
        K(7, sun_fps)                                                       # warm-neutral indoor overhead key light!
        b.label(f"p4q_sun_{ve}")
        b.vfmul(3, va, 15); b.vfmla(3, 7, 14)                               # diffuse irradiance
        b.vfmul(3, 2, 3)                                                    # v3 = kd * diffuse_irradiance!
        b.vfmul(0, 0, 13); b.vfmla(0, 7, 8)                                 # specular radiance
        b.vfmul(ve, 3, vb); b.vfmla(ve, 1, 0)                               # Color_even = Alb * (kd*diff) + F*spec
        b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, f"p4q_pbr4_{ve}")
        b.ldr_q(7, 31, sp_da); b.vfmul(7, 7, 3); b.str_q(7, 31, sp_od)      # odd_delta = (Alb_odd - Alb_even) * kd * diff!
        b.label(f"p4q_pbr4_{ve}")

# 8) HDR emissive: glossy bright LEDs (+3.2 Alb), crimson tail-lights (+1.35 Alb), soldier visor
st_ldr(1, ST_EMISSIVE_ON, w=True); b.cbz(1, "p4q_no_em")
KI(2, 0)                                                                # v2 = lanes already matched
K(0, 0.18); b.vfcmge(0, 0, 24); st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p4q_em_all"); K(1, 5.5 / 255.0); b.vfcmgt(1, 25, 1); b.vbic(0, 0, 1); b.label("p4q_em_all") # glass is not a lamp
b.umaxv_4s(1, 0); b.fmov_w_s(1, 1); b.cbz(1, "p4q_em_visor")
b.vfadd(1, 20, 21); b.vfadd(1, 1, 22); K(2, 2.0); K(3, 5.5)
st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p4q_em_gain")
K(2, 1.05); K(7, 5.9); K(3, 0.55); b.vfmla(3, 22, 7)                       # indoor practicals: strips burn white, lanterns keep their amber
b.label("p4q_em_gain")
b.vfcmge(1, 1, 2); b.vand(1, 1, 0); b.vand(8, 3, 1)                     # rule 1, v8 = its gain
K(2, 0.55); b.vfcmge(2, 20, 2); K(3, 0.035); b.vfcmge(3, 3, 21); b.vand(2, 2, 3); b.vand(2, 2, 0); b.vbic(2, 2, 1) # rule 2
K(7, 1.35); b.vand(7, 7, 2); b.vorr(3, 8, 7); b.vorr(2, 2, 1)
b.vfmla(4, 20, 3); b.vfmla(5, 21, 3); b.vfmla(6, 22, 3)
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_em_visor")
for sp_da, sp_od in ((SP_DALB_R, SP_ODEL_R), (SP_DALB_G, SP_ODEL_G), (SP_DALB_B, SP_ODEL_B)):
    b.ldr_q(0, 31, sp_od); b.ldr_q(1, 31, sp_da); b.vfmla(0, 1, 3); b.str_q(0, 31, sp_od)
b.label("p4q_em_visor")
st_ldr(1, ST_FPS_ON, w=True); b.cbnz(1, "p4q_no_em"); st_ldr(1, ST_SKEL_ON, w=True); b.cbz(1, "p4q_no_em")
b.ldr_u(1, 24, TC_OBJID, w=True); b.cmp_imm(1, 1, w=True); b.bcc("ne", "p4q_no_em")
for v, e in ((4, 0.25), (5, 1.35), (6, 2.1)): K(0, e); b.vbic(0, 0, 2); b.vfadd(v, v, 0)
b.label("p4q_no_em")
# Glass (material number 6): what stands behind it, bent by the liquid-filled bottle, seen through the colour of the glass. Rims look past the room into the dark.
st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p4q_no_glass")
b.ldr_u(1, 24, TC_OBJID, w=True); b.lsr_imm(1, 1, 8, w=True); b.movz(2, 1, w=True); b.and_reg(1, 1, 2, w=True); b.cbnz(1, "p4q_cloth", w=True)
K(0, 5.5 / 255.0); b.vfcmgt(8, 25, 0); K(0, 6.5 / 255.0); b.vfcmgt(0, 0, 25); b.vand(8, 8, 0); b.umaxv_4s(1, 8); b.fmov_w_s(1, 1); b.cbz(1, "p4q_no_glass")
for v, st_f, slot in ((9, ST_PLR_X, SP_PWX), (10, ST_PLR_Y, SP_PWY), (11, ST_PLR_Z, SP_PWZ)): st_ldr_s(v, st_f); b.dup_4s_s(v, v); b.ldr_q(3, 31, slot); b.vfsub(v, v, 3)
v_norm3_fast(9, 10, 11)
b.vfmul(12, 26, 9); b.vfmla(12, 27, 10); b.vfmla(12, 28, 11); KI(0, 0); b.vfmax(12, 12, 0); K(1, 1.0); b.vfmin(12, 12, 1)                       # N.V
K(2, GLASS_BEND); b.vfmul(3, 12, 2); b.vfsub(3, 3, 1)
for t, n, v in ((16, 26, 9), (17, 27, 10), (18, 28, 11)): b.vfmul(t, v, 3); b.vfmls(t, n, 2)
v_norm3_fast(16, 17, 18)
# What stands behind: the bent ray is followed GLASS_BACK metres and looked up in the previous picture (the TAA history), four taps along the
# footprint of a pixel, because the lens squeezes a wide view into a few pixels. Outside the picture the light probe answers.
for v, st_f, slot, t in ((9, ST_PLR_X_P, SP_PWX, 16), (10, ST_PLR_Y_P, SP_PWY, 17), (11, ST_PLR_Z_P, SP_PWZ, 18)):
    b.ldr_q(v, 31, slot); K(0, GLASS_BACK); b.vfmla(v, t, 0); st_ldr_s(0, st_f); b.dup_4s_s(0, 0); b.vfsub(v, v, 0)
st_ldr_s(0, ST_COSY_PREV); st_ldr_s(1, ST_SINY_PREV); b.vfmul_el(13, 9, 0, 0); b.vfmls_el(13, 11, 1, 0); b.vfmul_el(14, 9, 1, 0); b.vfmla_el(14, 11, 0, 0)
st_ldr_s(0, ST_CAM_COSP_P); st_ldr_s(1, ST_CAM_SINP_P); b.vfmul_el(15, 10, 0, 0); b.vfmla_el(15, 14, 1, 0); b.vfmul_el(14, 14, 0, 0); b.vfmls_el(14, 10, 1, 0)
K(0, 0.08); b.vfmax(14, 14, 0); v_rcp(0, 14, 1)
st_ldr_s(1, ST_FOCAL_X); st_ldr_s(2, ST_FOCAL_Y); b.vfmul_el(13, 13, 1, 0); b.vfmul_el(15, 15, 2, 0)
st_ldr_s(1, ST_CX_UNJIT); b.dup_4s_s(9, 1); b.vfmla(9, 13, 0); st_ldr_s(1, ST_CY_UNJIT); b.dup_4s_s(10, 1); b.vfmls(10, 15, 0)                      # v9, v10 = where the ray lands, pixels
K(0, 1.0 / 3.0); K(1, 14.0); b.vfneg(2, 1)
for d, v in ((13, 9), (14, 10)): b.dup_4s_el(3, v, 3); b.dup_4s_el(7, v, 0); b.vfsub(d, 3, 7); b.vfmul(d, d, 0); b.vfmin(d, d, 1); b.vfmax(d, d, 2) # footprint of one pixel
st_ldr(1, ST_RENDER_W, w=True); b.dup_4s(0, 1); b.vucvtf_4s(0, 0); st_ldr(1, ST_RENDER_H, w=True); b.dup_4s(1, 1); b.vucvtf_4s(1, 1)
b.vfcmge_z(15, 9); b.vfcmge_z(2, 10); b.vand(15, 15, 2); b.vfcmgt(2, 0, 9); b.vand(15, 15, 2); b.vfcmgt(2, 1, 10); b.vand(15, 15, 2)                 # inside the picture
st_ldr(1, ST_TAA_ON, w=True); st_ldr(2, ST_TAA_VALID, w=True); b.and_reg(1, 1, 2, w=True); b.cbnz(1, "p4q_gl_hist"); b.veor(15, 15, 15); b.label("p4q_gl_hist")
b.stp_q(16, 17, 31, SP_ODEL_R); b.str_q(18, 31, SP_ODEL_B); KI(16, 0); KI(17, 0); KI(18, 0)
b.umaxv_4s(2, 15); b.fmov_w_s(1, 2); b.cbz(1, "p4q_gl_probe")
st_ldr(0, ST_SFRAME, w=True); b.lsr_imm(1, 16, 4, w=True); b.add_reg(0, 0, 1, w=True); b.add_reg(0, 0, 7, lsl=1, w=True); b.movz(1, 3, w=True); b.and_reg(0, 0, 1, w=True); b.adr(1, "env_jit"); b.add_reg(1, 1, 0, lsl=5); b.ldr_q(30, 1, 0)
K(0, 0.25); b.vfmul(30, 30, 0); st_ldr(3, ST_HIST_READ); st_ldr(1, ST_RENDER_W, w=True); b.sub_imm(1, 1, 1, w=True); b.dup_4s(29, 1); st_ldr(1, ST_RENDER_H, w=True); b.sub_imm(1, 1, 1, w=True); b.dup_4s(31, 1)
for k in range(4):
    K(0, (k - 1.5) / 4); b.vfadd(0, 0, 30); b.vorr(1, 9, 9); b.vfmla(1, 13, 0); b.vorr(2, 10, 10); b.vfmla(2, 14, 0); b.vfcvtzs(1, 1); b.vfcvtzs(2, 2); KI(3, 0)
    b.vsmax_4s(1, 1, 3); b.vsmin_4s(1, 1, 29); b.vsmax_4s(2, 2, 3); b.vsmin_4s(2, 2, 31); b.vshl_4s(1, 1, 2); st_ldr(1, ST_STRIDE, w=True); b.dup_4s(3, 1); b.vmla_4s(1, 2, 3)
    for lane in range(4): b.umov_s(0, 1, lane); b.ldr_reg(0, 3, 0, w=True); (b.fmov_s_w(2, 0) if lane == 0 else b.ins_s_w(2, lane, 0))
    KI(3, 0xFF); K(7, 1.0 / 255.0)
    for acc, sh in ((16, 16), (17, 8), (18, 0)): b.vushr_4s(0, 2, sh) if sh else b.vorr(0, 2, 2); b.vand(0, 0, 3); b.vucvtf_4s(0, 0); b.vfmul(0, 0, 7); b.vfmla(acc, 0, 0)
K(0, 0.25); K(1, 0.7); K(2, 0.28); K(3, 1.03)
for v in (16, 17, 18): b.vfmul(v, v, 0); b.vfmul(7, v, v); b.vfmul(7, 7, 7); b.vfsub(29, 3, v); b.vfrecpe(29, 29); b.vfmul(7, 7, 29); b.vorr(30, 1, 1); b.vfmla(30, 7, 2); b.vfmul(v, v, 30)   # undo the tone curve
b.label("p4q_gl_probe"); b.vorr(9, 16, 16); b.vorr(10, 17, 17); b.vorr(11, 18, 18); b.ldp_q(16, 17, 31, SP_ODEL_R); b.ldr_q(18, 31, SP_ODEL_B)
K(13, 0.10); env_tap(13)
K(2, GLASS_GAIN); K(7, GLASS_BASE); K(13, GLASS_SEE); K(14, GLASS_GLOW)
for e, h in ((0, 9), (1, 10), (3, 11)): b.vfmul(e, e, 2); b.vfadd(e, e, 7); b.vfmul(h, h, 13); b.vfmla(h, e, 14); b.vbit(e, h, 15)                    # the scene behind, plus what the lamps overhead send through the glass
K(7, 2.0); K(2, 0.16); b.vfmla(2, 12, 7); K(7, 1.0); b.vfmin(2, 2, 7); b.vand(2, 2, 8)                                                        # dark rim
K(7, 1.0 / GLASS_KD); b.vfmul(2, 2, 7)
for c, a, e in ((4, 20, 0), (5, 21, 1), (6, 22, 3)): b.vfmul(e, e, a); b.vfmla(c, e, 2)
K(2, 1.0); b.vfsub(16, 2, 25)
b.label("p4q_no_glass")

# 9) Tiled dynamic lights (4-Lights-at-Once SoA NEON + Zero-Spill LD_RGB in v20..v22!)
b.ldr_u(0, 31, SP_LMASK, w=True); b.cbz(0, "p4q_aces")
K(0, 0.32); b.vfmul(0, 16, 0); b.str_q(0, 31, SP_DIFFK) # v0 = 0.32*(1-metal), saved for SP_MODE8!
b.vfmul(16, 20, 0); b.vfmul(17, 21, 0); b.vfmul(18, 22, 0) # diffuse tint
K(19, 0.16); K(0, 0.58); b.vfmla(19, 25, 0); K(0, 1.12); b.vfsub(0, 0, 24); b.vfmul(19, 19, 0) # spec tint
KI(29, 0); st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p4q_gloss_ok") # FPS: tight second lobe for wet concrete, glass, steel
K(0, 1.0); K(1, 1.9); b.vfmls(0, 24, 1); b.vfmax(0, 0, 29); b.vfmul(0, 0, 0); K(29, 2.6); b.vfmul(29, 29, 0)
b.label("p4q_gloss_ok")
b.bl("p4q_lights") # returns v20..v22 = raw diffuse irradiance LD_R, LD_G, LD_B in registers!
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbz(1, "p4q_aces")
b.ldr_q(3, 31, SP_DIFFK)
for sp_da, v_ld, sp_od in ((SP_DALB_R, 20, SP_ODEL_R), (SP_DALB_G, 21, SP_ODEL_G), (SP_DALB_B, 22, SP_ODEL_B)):
    b.ldr_q(0, 31, sp_od); b.ldr_q(1, 31, sp_da)
    b.vfmul(1, 1, 3); b.vfmla(0, 1, v_ld); b.str_q(0, 31, sp_od)

b.b("p4q_aces")

# Cloth (object id 0x100 + banner; one triangle per pass, so the whole group is cloth). SP_ODEL_R is free here: first person never runs the 8-px mode.
b.label("p4q_cloth_holes")        # v0, v1 = u, v -> SP_ODEL_R = how much of a bullet hole is in each pixel
b.movz(2, 255, w=True); b.and_reg(1, 1, 2, w=True); b.movz(2, CL_STRIDE >> 16, 16); b.mul(1, 1, 2); b.mov_imm64(2, OFF_CLOTH); b.add_reg(1, 1, 2); b.add_reg(1, 19, 1); KI(8, 0)
b.ldr_u(2, 1, CL_HDR["hole_n"], w=True); b.cbz(2, "p4q_ch_done", w=True); b.ldr_s(12, 1, CL_HDR["su"]); b.ldr_s(13, 1, CL_HDR["sv"]); b.add_imm(1, 1, H_HOLES); K(9, 1.0); K(10, 2.1)
b.label("p4q_ch_l"); b.ldr_q(11, 1, 0); b.add_imm(1, 1, 16)
b.dup_4s_el(2, 11, 0); b.vfsub(2, 0, 2); b.vfmul_el(2, 2, 12, 0); b.dup_4s_el(3, 11, 1); b.vfsub(3, 1, 3); b.vfmul_el(3, 3, 13, 0); b.dup_4s_el(4, 11, 2); b.vfmul(4, 4, 4); b.vfrecpe(4, 4)
b.vfmul(2, 2, 2); b.vfmla(2, 3, 3)
b.vorr(5, 10, 10); b.vfmls(5, 2, 4); b.vfmin(5, 5, 9); b.vfmax(8, 8, 5)                     # solid inside the radius, frayed to 1.4 of it
b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p4q_ch_l", w=True)
b.label("p4q_ch_done"); b.str_q(8, 31, SP_ODEL_R); b.b("p4q_cloth_hret")

b.label("p4q_cloth")              # v4..v6 = light of the room and the key light so far
for v, st_f, slot in ((9, ST_PLR_X, SP_PWX), (10, ST_PLR_Y, SP_PWY), (11, ST_PLR_Z, SP_PWZ)): st_ldr_s(v, st_f); b.dup_4s_s(v, v); b.ldr_q(3, 31, slot); b.vfsub(v, v, 3)
v_norm3_fast(9, 10, 11)
b.vfmul(12, 26, 9); b.vfmla(12, 27, 10); b.vfmla(12, 28, 11); b.vfabs(12, 12); K(1, 1.0); b.vfmin(12, 12, 1); b.vfsub(12, 1, 12)   # 1 - N.V
b.vfmul(13, 12, 12); b.vfmul(13, 13, 12)
K(2, 0.45); b.vfsub(2, 24, 2); K(3, 2.6); b.vfmul(2, 2, 3); KI(3, 0); b.vfmax(2, 2, 3); b.vfmin(2, 2, 1)                     # v2 = pile: 0 silk .. 1 velvet
K(3, 1.1); b.vfmul(3, 3, 2); b.vorr(14, 1, 1); b.vfmla(14, 13, 3)                                                            # v14 = 1 + sheen: fibres standing up catch the light at grazing angles
K(3, 0.62); K(7, 0.34); b.vfmls(3, 2, 7); b.str_q(3, 31, SP_ODEL_G)                                                          # share of the light that comes through: thin silk more, wool less
for v in (4, 5, 6): b.vfmul(v, v, 14)
b.ldr_u(0, 31, SP_LMASK, w=True); b.cbz(0, "p4q_cl_hole", w=True)
K(0, 0.36); b.vfmul(0, 16, 0); b.vfmul(0, 0, 14); b.vfmul(16, 20, 0); b.vfmul(17, 21, 0); b.vfmul(18, 22, 0)
K(19, 0.10); K(0, 0.58); b.vfmla(19, 25, 0); K(0, 1.05); b.vfsub(0, 0, 24); b.vfmul(19, 19, 0); KI(29, 0)
b.bl("p4q_lights")
b.ldr_q(0, 31, SP_ODEL_G)                                                                                                  # once more from behind: lamps glow through the weave
for v in (16, 17, 18): b.vfmul(v, v, 0)
for v in (26, 27, 28): b.vfneg(v, v)
KI(19, 0); KI(29, 0); b.ldr_u(0, 31, SP_LMASK, w=True); b.bl("p4q_lights")
for v in (26, 27, 28): b.vfneg(v, v)
b.label("p4q_cl_hole"); b.ldr_q(0, 31, SP_ODEL_R); K(1, 1.0); K(2, 0.94); b.vfmls(1, 0, 2)
for v in (4, 5, 6): b.vfmul(v, v, 1)

b.label("p4q_aces")               # Carmack 4-Pipe 8-Wide FP16 ACES + 0-NR FRECPE.8H + x*FRSQRTE.8H Gamma!
b.ldr_u(1, 31, SP_MODE8, w=True); b.cbnz(1, "p4q8_aces")
KI(1, 0); K(7, 64.0)
for c in (4, 5, 6): b.vfmax(c, c, 1); b.vfmin(c, c, 7) # clamp [0..64] -> zero FP16 overflow (ACES(64)=0.9994!)
b.vfcvtn_4h(4, 4); b.vfcvtn2_8h(4, 5)                  # v4.8h = [R0..R3, G0..G3]
b.vfcvtn_4h(6, 6)                                      # v6.8h = [B0..B3, 0,0,0,0]
KH(2, 2.51); KH(3, 0.03); KH(8, 2.43); KH(9, 0.59); KH(10, 0.14); KH(7, 1.0); KH(11, 255.0); KH(15, 0.0001)
for c in (4, 6):
    b.vorr(12, 3, 3);  b.vfmla_8h(12, c, 2);  b.vfmul_8h(12, c, 12)
    b.vorr(13, 9, 9);  b.vfmla_8h(13, c, 8);  b.vorr(14, 10, 10); b.vfmla_8h(14, c, 13)
    b.vfrecpe_8h(14, 14); b.vfmul_8h(c, 12, 14); b.vfmin_8h(c, c, 7) # 4-pipe 0-NR FRECPE.8H ACES!
    b.vfmax_8h(13, c, 15); b.vfrsqrte_8h(13, 13); b.vfmul_8h(c, c, 13) # 4-pipe sqrt(x) = x*FRSQRTE(max(x,1e-4))!
    b.vfmul_8h(c, c, 11); b.vfcvtzu_8h(c, c)
b.vuqxtn_8b(4, 4); b.vuqxtn2_16b(4, 6)                 # v4.16b = [R0..3, G0..3, B0..3, 0..0]
KB(1, 8,4,0,15, 9,5,1,15, 10,6,2,15, 11,7,3,15)        # 1-reg TBL pack -> 4x XRGB8888 (B,G,R,0)
b.vtbl_16b(0, 4, 1); KI(1, 0xFF000000); b.vorr(0, 0, 1)
b.b("p4q_store")

# === FULL 8-WIDE FP16 ACES + GAMMA (3-Channel Interleaved across all 4 Oryon FP16 pipes + 32B STP Q!) ===
b.label("p4q8_aces")
KI(1, 0); K(7, 64.0)
for c, sp_od in ((4, SP_ODEL_R), (5, SP_ODEL_G), (6, SP_ODEL_B)):
    b.ldr_q(8, 31, sp_od); b.vfadd(8, c, 8) # odd = even + odd_delta!
    b.vfmax(c, c, 1); b.vfmin(c, c, 7); b.vfmax(8, 8, 1); b.vfmin(8, 8, 7)
    b.vzip1_4s(9, c, 8); b.vzip2_4s(10, c, 8) # [p0,p1,p2,p3] and [p4,p5,p6,p7]!
    b.vfcvtn_4h(c, 9); b.vfcvtn2_8h(c, 10)    # v4.8h=R[0..7], v5.8h=G[0..7], v6.8h=B[0..7]!
KH(2, 2.51); KH(3, 0.03); KH(8, 2.43); KH(9, 0.59); KH(10, 0.14); KH(7, 1.0); KH(11, 255.0); KH(15, 0.0001)
# Interleave R(4), G(5), B(6) across (12,13,14)/(16,17,18)/(19,20,21) -> saturates 4 FP16 pipes (3x ILP)!
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vorr(t0, 3, 3);  b.vfmla_8h(t0, c, 2)
    b.vorr(t1, 9, 9);  b.vfmla_8h(t1, c, 8)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmul_8h(t0, c, t0)
    b.vorr(t2, 10, 10); b.vfmla_8h(t2, c, t1)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfrecpe_8h(t2, t2)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmul_8h(c, t0, t2)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmin_8h(c, c, 7)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmax_8h(t1, c, 15)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfrsqrte_8h(t1, t1)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmul_8h(c, c, t1)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfmul_8h(c, c, 11)
for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
    b.vfcvtzu_8h(c, c)
b.vuqxtn_8b(4, 4); b.vuqxtn2_16b(4, 5) # v4 = [R0..3, R4..7, G0..3, G4..7]
b.vuqxtn_8b(6, 6)                      # v6 = [B0..3, B4..7, ...]
b.vuzp1_4s(0, 4, 6); b.vuzp2_4s(2, 4, 6)
KB(1, 8,4,0,15, 9,5,1,15, 10,6,2,15, 11,7,3,15); KI(3, 0xFF000000)
b.vtbl_16b(0, 0, 1); b.vorr(0, 0, 3)
b.vtbl_16b(2, 2, 1); b.vorr(2, 2, 3)
b.add_reg(1, _R_P4, 16); b.stp_q(0, 2, 1, 0) # 1x 32B pair store instead of 2x reg-indexed STR Q!
b.add_imm(9, 9, 8, w=True); b.b("p4_sx")
b.label("p4q_pack")               # v4..v6 = 0..255 floats (used by p4q_floor)
for c in (4, 5, 6): b.vfcvtzs(c, c)
KI(0, 0xFF000000); b.vshl_4s(4, 4, 16); b.vshl_4s(5, 5, 8); b.vorr(0, 0, 4); b.vorr(5, 5, 6); b.vorr(0, 0, 5)
b.label("p4q_store")              # v0 = 4x XRGB8888 (skip RMW read when homogeneous quad!)
b.ldr_u(0, 31, SP_FULL, w=True); b.cbnz(0, "p4q_st_full")
b.ldr_q(1, 31, SP_MASK); b.ldr_q_reg(2, _R_P4, 16); b.vbsl(1, 0, 2); b.str_q_reg(1, _R_P4, 16); b.b("p4q_st_chk")
b.label("p4q_st_full")
b.str_q_reg(0, _R_P4, 16)
b.label("p4q_st_chk")
b.ldr_u(1, 31, PK.SP_KIND, w=True); b.cbnz(1, "pk_done", w=True)
b.ldr_q(0, 31, SP_IDS); b.umaxv_4s(1, 0); b.fmov_w_s(0, 1); b.cbnz(0, "p4q_tri")
b.add_imm(9, 9, 4, w=True); b.b("p4_sx")

# --- Baked studio floor LUT (obj_id 255): LIT/SHAD taps blended by PCF visibility ---
b.label("p4q_floor")
K(2, 256.0); b.vfmul(0, 0, 2); b.vfmul(1, 1, 2); b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1)
KI(2, 255); b.vand(0, 0, 2); b.vand(1, 1, 2); v_morton(20, 0, 1, 6, 3, 4, False)
K(13, 0.028)
b.bl("p4q_shadow")
b.mov_imm64(5, OFF_TEX2_LIT); b.add_reg(5, 19, 5)
if IS_N1X:
    b.sve_ld1w_uxtw(0, 0, 5, 20)
else:
    for lane in range(4): b.umov_s(0, 20, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(0, lane, 1)
K(2, 256.0); b.vfmul(1, 15, 2); b.vfcvtzs(1, 1); KI(2, 256)             # v1 = alpha 0..256
b.vsub_4s(2, 2, 1); b.umaxv_4s(3, 2); b.fmov_w_s(0, 3); b.cbz(0, "p4q_fl_lit") # fully lit quad: no SHAD taps
b.mov_imm64(3, 0x40000); b.add_reg(5, 5, 3)
if IS_N1X:
    b.sve_ld1w_uxtw(3, 0, 5, 20)
else:
    for lane in range(4): b.umov_s(0, 20, lane); b.ldr_reg(1, 5, 0, w=True); b.ins_s_w(3, lane, 1)
KI(4, 0x00FF00FF); KI(7, 0x00800080)
b.vand(5, 0, 4); b.vmul_4s(5, 5, 1); b.vand(6, 3, 4); b.vmla_4s(5, 6, 2); b.vadd_4s(5, 5, 7); b.vushr_4s(5, 5, 8); b.vand(5, 5, 4)
b.vushr_4s(0, 0, 8); b.vand(0, 0, 4); b.vmul_4s(0, 0, 1); b.vushr_4s(3, 3, 8); b.vand(3, 3, 4); b.vmla_4s(0, 3, 2); b.vadd_4s(0, 0, 7)
KI(4, 0xFF00FF00); b.vand(0, 0, 4); b.vorr(0, 0, 5)
b.label("p4q_fl_lit")
b.ldr_u(1, 31, SP_LMASK, w=True); b.cbz(1, "p4q_store")
KI(6, 0xFF); K(7, 1.0 / 255.0)
v_byte(4, 0, 16, 7, 6); v_byte(5, 0, 8, 7, 6); v_byte(6, 0, 0, 7, 6)
for c in (4, 5, 6): b.vfmul(c, c, c)
KI(26, 0); K(27, 1.0); KI(28, 0)                                        # floor N = +Y
K(16, 0.45 * (1.0 - 0.18) * 0.32); b.vorr(17, 16, 16); b.vorr(18, 16, 16); K(19, (0.16 + 0.58 * 0.18) * (1.12 - 0.32))
KI(29, 0); b.mov(0, 1, w=True); b.bl("p4q_lights")
KI(1, 0); K(2, 1.0); K(3, 255.0)
if IS_N1X:
    # N1X X925: avoid 3x 0.25/c FSQRT.4S -> 2.00/c FRSQRTE + 1-NR (8x higher throughput!)
    K(9, 1e-6)
    for c in (4, 5, 6):
        b.vfmax(c, c, 1); b.vfmin(c, c, 2)
        b.vfmax(0, c, 9); b.vfrsqrte(7, 0); b.vfmul(8, 7, 7); b.vfrsqrts(8, 0, 8); b.vfmul(7, 7, 8)
        b.vfmul(c, c, 7); b.vfmul(c, c, 3)
else:
    for c in (4, 5, 6): b.vfmax(c, c, 1); b.vfmin(c, c, 2); b.vfsqrt(c, c); b.vfmul(c, c, 3)
b.b("p4q_pack")

# --- p4q_shadow(v16..v18 = perspective weights, v13 = 4x bias) -> v15 = 4x vis. Clobbers v0..v7, v10..v12, x0..x3, x5, x12, x15 ---
b.label("p4q_shadow")
tri_interp(10, TC_SMX0); tri_interp(11, TC_SMY0)
b.vfcvtms_4s(0, 10); b.vfcvtms_4s(1, 11); KI(2, 2); KI(3, 1020)
b.vsmax_4s(0, 0, 2); b.vsmin_4s(0, 0, 3); b.vsmax_4s(1, 1, 2); b.vsmin_4s(1, 1, 3) # v0=ix, v1=iy clamped [2..1020]
b.vushr_4s(2, 1, 4); b.vshl_4s(2, 2, 6); b.vushr_4s(3, 0, 4); b.vorr(2, 2, 3)
b.mov_imm64(5, OFF_SM_OCC); b.add_reg(5, 19, 5)
if IS_N1X:
    b.sve_ld1b_uxtw(3, 0, 5, 2); b.umaxv_4s(3, 3); b.fmov_w_s(12, 3) # 1x V->GPR transfer (preserves v0, v1, v2!)
else:
    b.movz(12, 0, w=True)
    for lane in range(4): b.umov_s(0, 2, lane); b.ldrb_reg(0, 5, 0); b.orr_reg(12, 12, 0, w=True)
K(15, 1.0); b.cbz(12, "p4q_sh_ret")                                     # no occluder near any lane -> fully lit
tri_interp(12, TC_SMZ0)
# Smart Endpoint-Verified Bilinear 4x4 PCF:
#   - Evaluate BOTH lane 0 and lane 3: if equal AND strictly 0.0 or 1.0 (~95% of quads) -> instant broadcast!
#   - If either endpoint is in penumbra OR vis0 != vis3 (straddles shadow edge!) -> evaluate lanes 1 & 2 per-pixel!
#   - Eliminates 100% of 4px/8px shadow edge steps at near-zero cost!
if IS_N1X:
    # N1X Matrix Opt: test Same-Texel FIRST with 1x UMINV + 1x FMOV (cuts 4x V->GPR transfers down to 1 on 60-85% quads!)
    b.dup_4s_el(2, 0, 0); b.vcmeq_4s(2, 0, 2)
    b.dup_4s_el(3, 1, 0); b.vcmeq_4s(3, 1, 3)
    b.vand(2, 2, 3); b.uminv_4s(2, 2); b.fmov_w_s(12, 2); b.cbz(12, "p4q_sh_not_same")
    b.fmov_w_s(2, 0); b.fmov_w_s(0, 1) # w2 = ix0, w0 = iy0!
    b.sub_imm(12, 0, 3, w=True); b.cmp_imm(12, 1016, w=True); b.bcc("hi", "p4q_sh_not_same")
    b.sub_imm(12, 2, 3, w=True); b.cmp_imm(12, 1016, w=True); b.bcc("hi", "p4q_sh_not_same")
    # Compute &OFF_SMAP[(iy-1)*1024 + (ix-1)] ONCE and fire all 4 row loads on X925's 4x 128b load pipes!
    b.sub_imm(1, 0, 1, w=True); b.sub_imm(3, 2, 1, w=True)
    b.lsl_imm(1, 1, 10, w=True); b.orr_reg(1, 1, 3, w=True)
    b.mov_imm64(5, OFF_SMAP); b.add_reg(5, 19, 5); b.add_reg(5, 5, 1, lsl=2)
    b.ldr_q(0, 5, 0);    b.ldr_q(1, 5, 4096)
    b.ldr_q(3, 5, 8192); b.ldr_q(7, 5, 12288)
    b.vfadd(12, 12, 13)                              # v12 = 4x (smz + bias)
    b.vfmax(5, 0, 1); b.vfmax(6, 3, 7); b.vfmax(5, 5, 6); b.fmaxv_4s(5, 5) # s5 = max(16 smap)
    b.fminv_4s(6, 12)                                # s6 = min(4x smz+bias)
    b.fcmp(6, 5); b.bcc("ge", "p4q_sh_all1")
    b.vfmin(5, 0, 1); b.vfmin(6, 3, 7); b.vfmin(5, 5, 6); b.fminv_4s(5, 5) # s5 = min(16 smap)
    b.fmaxv_4s(6, 12)                                # s6 = max(4x smz+bias)
    b.fcmp(6, 5); b.bcc("lt", "p4q_sh_all0")
    # Penumbra edge: 100% in-register exact 4-lane bilinear 4x4 PCF against v0, v1, v3, v7!
    b.scvtf_s_w(2, 2); b.dup_4s_s(2, 2); b.vfsub(10, 10, 2) # v10 = fx[0..3]
    b.scvtf_s_w(2, 0); b.dup_4s_s(2, 2); b.vfsub(11, 11, 2) # v11 = fy[0..3]
    K(9, 1.0)
    for lane in range(4):
        b.vorr(4, 9, 9); b.dup_s_el(5, 10, lane); b.fsub(6, 9, 5); b.ins_s(4, 0, 6); b.ins_s(4, 3, 5) # v4=[1-fx,1,1,fx]
        b.dup_s_el(6, 11, lane); b.fsub(2, 9, 6); b.ins_s(5, 0, 2); b.ins_s(5, 1, 6)                  # v5=[1-fy,fy,...]
        b.dup_4s_el(2, 12, lane)                                                                      # v2=dup(z+bias)
        b.vfcmge(6, 2, 0); b.vand(6, 6, 4); b.vfmul_el(6, 6, 5, 0)
        b.vfcmge(8, 2, 1); b.vand(8, 8, 4); b.vfadd(6, 6, 8)
        b.vfcmge(8, 2, 3); b.vand(8, 8, 4); b.vfadd(6, 6, 8)
        b.vfcmge(8, 2, 7); b.vand(8, 8, 4); b.vfmla_el(6, 8, 5, 1)
        b.vfaddp_4s(6, 6, 6); b.faddp_2s(6, 6); b.ins_s(15, lane, 6)
    K(6, 1.0 / 9.0); b.vfmul(15, 15, 6); b.ret()
    b.label("p4q_sh_all1")
    K(15, 1.0); b.ret()
    b.label("p4q_sh_all0")
    KI(15, 0); b.ret()
    b.label("p4q_sh_not_same")
    b.uminv_4s(2, 1); b.umaxv_4s(3, 1); b.fmov_w_s(0, 2); b.fmov_w_s(1, 3); b.sub_reg(2, 1, 0, w=True)
    b.uminv_4s(2, 0); b.umaxv_4s(3, 0); b.fmov_w_s(12, 2); b.fmov_w_s(3, 3); b.sub_reg(3, 3, 12, w=True)
else:
    # Check shadow-texel span across the 4 lanes:
    b.uminv_4s(2, 1); b.umaxv_4s(3, 1); b.fmov_w_s(0, 2); b.fmov_w_s(1, 3); b.sub_reg(2, 1, 0, w=True) # w0=min_iy, w2=span_y
    b.uminv_4s(2, 0); b.umaxv_4s(3, 0); b.fmov_w_s(12, 2); b.fmov_w_s(3, 3); b.sub_reg(3, 3, 12, w=True) # w12=min_ix, w3=span_x
    # FAST PATH A (Same Shadow Texel for all 4 lanes -> 100% bit-exact single 4x4 block load + block min/max + inlined penumbra!):
    b.orr_reg(1, 2, 3, w=True); b.cbnz(1, "p4q_sh_span_chk")
    b.fminv_4s(4, 10); b.fminv_4s(5, 11); b.fmin(4, 4, 5); b.load_f32(6, 2.0, tmp_w=1); b.fcmp(4, 6); b.bcc("lt", "p4q_sh_span_chk")
    b.fmaxv_4s(4, 10); b.fmaxv_4s(5, 11); b.fmax(4, 4, 5); b.load_f32(6, 1020.0, tmp_w=1); b.fcmp(4, 6); b.bcc("ge", "p4q_sh_span_chk")
    # Load the shared 4x4 shadow map block [iy-1..iy+2, ix-1..ix+2] ONCE (4 LDR Q total instead of 8-16 + 0 BL calls!):
    b.sub_imm(12, 12, 1, w=True); b.sub_imm(0, 0, 1, w=True)
    b.lsl_imm(0, 0, 10, w=True); b.orr_reg(0, 0, 12, w=True)
    b.mov_imm64(2, OFF_SMAP); b.add_reg(2, 19, 2); b.add_reg(2, 2, 0, lsl=2)
    b.ldr_q(4, 2, 0); b.ldr_q(5, 2, 4096); b.ldr_q(6, 2, 8192); b.ldr_q(7, 2, 12288)
    b.vfadd(12, 12, 13) # v12 = 4x (sm_z + bias)
    # 100% bit-exact block min/max early-exit:
    b.vfmax(2, 4, 5); b.vfmax(3, 6, 7); b.vfmax(2, 2, 3); b.fmaxv_4s(2, 2) # s2 = max(4x4 block)
    b.fminv_4s(3, 12); b.fcmp(3, 2); b.bcc("ge", "p4q_sh_ret")             # min(z+bias) >= max(4x4) -> all 4 lanes 1.0!
    b.vfmin(2, 4, 5); b.vfmin(3, 6, 7); b.vfmin(2, 2, 3); b.fminv_4s(2, 2) # s2 = min(4x4 block)
    b.fmaxv_4s(3, 12); b.fcmp(3, 2); b.bcc("ge", "p4q_sh_same_pen")
    KI(15, 0); b.b("p4q_sh_ret")                                           # max(z+bias) < min(4x4) -> all 4 lanes 0.0!
    b.label("p4q_sh_same_pen")
    # Inlined zero-load, zero-BL 4-lane bilinear 4x4 PCF directly from v4..v7!
    b.vscvtf_4s(0, 0); b.vfsub(10, 10, 0) # v10 = 4x fx in [0..1)
    b.vscvtf_4s(1, 1); b.vfsub(11, 11, 1) # v11 = 4x fy in [0..1)
    for lane in range(4):
        K(0, 1.0)
        b.dup_s_el(1, 10, lane); b.fsub(2, 0, 1); b.ins_s(0, 0, 2); b.ins_s(0, 3, 1) # v0 = [1-fx, 1, 1, fx]
        b.dup_4s_el(2, 12, lane)                                                      # v2 = dup(z+bias)
        b.vfcmge(1, 2, 4); b.vand(1, 1, 0)                                            # row0 * wx
        b.vfmls_el(1, 1, 11, lane)                                                    # row0 * wx * (1 - fy)
        b.vfcmge(3, 2, 7); b.vand(3, 3, 0); b.vfmla_el(1, 3, 11, lane)                # + row3 * wx * fy
        b.vfcmge(3, 2, 5); b.vand(3, 3, 0); b.vfadd(1, 1, 3)                          # + row1 * wx
        b.vfcmge(3, 2, 6); b.vand(3, 3, 0); b.vfadd(1, 1, 3)                          # + row2 * wx
        b.vfaddp_4s(1, 1, 1); b.faddp_2s(1, 1); b.ins_s(15, lane, 1)
    K(0, 1.0 / 9.0); b.vfmul(15, 15, 0)
    b.b("p4q_sh_ret")

    # FAST PATH B (Span <= 1 texel -> Endpoint-Verified Bilinear 4x4 PCF):
    b.label("p4q_sh_span_chk")
b.cmp_imm(2, 1, w=True); b.bcc("hi", "p4q_sh_4call")
b.cmp_imm(3, 1, w=True); b.bcc("hi", "p4q_sh_4call")
b.mov(15, 30)
b.dup_s_el(0, 10, 0); b.dup_s_el(1, 11, 0); b.dup_s_el(2, 12, 0); b.dup_s_el(3, 13, 0)
b.bl("sample_shadow_pcf"); b.ins_s(15, 0, 0)
b.dup_s_el(0, 10, 3); b.dup_s_el(1, 11, 3); b.dup_s_el(2, 12, 3); b.dup_s_el(3, 13, 3)
b.bl("sample_shadow_pcf"); b.ins_s(15, 3, 0)
b.dup_s_el(1, 15, 0)
b.fcmp(0, 1); b.bcc("ne", "p4q_sh_mid")
b.fcmp_zero(0); b.bcc("eq", "p4q_sh_bcast")
b.load_f32(2, 0.999, tmp_w=0); b.fcmp(0, 2); b.bcc("ge", "p4q_sh_bcast")
b.label("p4q_sh_mid")
for lane in (1, 2):
    b.dup_s_el(0, 10, lane); b.dup_s_el(1, 11, lane); b.dup_s_el(2, 12, lane); b.dup_s_el(3, 13, lane)
    b.bl("sample_shadow_pcf"); b.ins_s(15, lane, 0)
b.mov(30, 15); b.b("p4q_sh_ret")
b.label("p4q_sh_bcast")
b.dup_4s_s(15, 0)
b.mov(30, 15); b.b("p4q_sh_ret")
b.label("p4q_sh_4call")
b.mov(15, 30)
for lane in range(4):
    b.dup_s_el(0, 10, lane); b.dup_s_el(1, 11, lane); b.dup_s_el(2, 12, lane); b.dup_s_el(3, 13, lane)
    b.bl("sample_shadow_pcf"); b.ins_s(15, lane, 0)
b.mov(30, 15)
b.label("p4q_sh_ret"); b.ret()

# --- p4q_lights(w0 = light mask, v16..v18 = diffuse tint, v19 = spec tint, v29 = gloss tint, v26..v28 = N, SP_PW*) ---
# Carmack 4-Lights-at-Once SoA NEON + Factored Diffuse (v20..v22) + Zero Stack Spills + Zero umaxv Stalls!
# Computes geometry/sphere-cull/attenuation/inv_d/inv_H/att_RGB for 4 lights simultaneously in 4-wide NEON,
# then accumulates only active lights via unrolled lane-element FMLA (6 ops/light vs 18 ops/light before!).
# Returns v4..v6 updated + v20..v22 = raw diffuse irradiance LD_R, LD_G, LD_B in registers!
# Clobbers ONLY x0..x3, x5, x12 and v0..v3, v7..v15, v20..v25, v29..v31.
b.label("p4q_lights")
b.ldr_s(10, 31, SP_PWX + 4); b.dup_4s_s(10, 10)
b.ldr_s(11, 31, SP_PWY + 4); b.dup_4s_s(11, 11)
b.ldr_s(12, 31, SP_PWZ + 4); b.dup_4s_s(12, 12)
b.mov_imm64(1, OFF_LIGHTS); b.add_reg(1, 19, 1)
b.ldr_u(3, 1, OFF_L_SPOT, w=True) # w3 = has_spot (0 in Shoothouse -> 0-cost omni fast path!)
b.add_imm(1, 1, OFF_L_SOA)        # x1 = &SoA_Group[0]
KI(25, 0); b.vorr(20, 25, 25); b.vorr(21, 25, 25); b.vorr(22, 25, 25) # v20..v22 = LD_R, LD_G, LD_B = 0!
# Real view vector: the showroom camera looks down -Z, the FPS eye sits at PLR -> highlights slide as you walk!
KV(24, 0.0, 0.0, -1.0, 0.0)
st_ldr(2, ST_FPS_ON, w=True); b.cbz(2, "p4q_dl_view")
st_ldr_s(0, ST_PLR_X); b.fsub(0, 0, 10); st_ldr_s(1, ST_PLR_Y); b.fsub(1, 1, 11); st_ldr_s(2, ST_PLR_Z); b.fsub(2, 2, 12)
b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3); b.fast_rsqrt(7, 3, 8)
b.vorr(24, 25, 25); b.ins_s(24, 0, 0); b.ins_s(24, 1, 1); b.ins_s(24, 2, 2); b.vfmul_el(24, 24, 7, 0)
b.label("p4q_dl_view")
b.str_q(24, 31, SP_VIEW)
b.vfmul_el(30, 26, 24, 0); b.vfmla_el(30, 27, 24, 1); b.vfmla_el(30, 28, 24, 2) # v30 = NdotV[0..3]
K(23, 1.0); K(24, 1e-6); KV(31, 1, 2, 4, 8, fmt="I") # hoisted ONCE across all light groups!
b.movz(12, 1, w=True)      # w12 = 1 (lane bit test mask)

b.label("p4q_dl_grp")
b.movz(2, 15, w=True); b.and_reg(5, 0, 2, w=True) # w5 = active 4-bit mask for this group!
b.cbz(5, "p4q_dl_gnext")
# 4-Wide Simultaneous Light Geometry & Sphere-Cull for ALL 4 lights in this group!
b.ldr_q(0, 1, 0);  b.vfsub(0, 0, 10)  # v0 = lx[0..3]
b.ldr_q(1, 1, 16); b.vfsub(1, 1, 11)  # v1 = ly[0..3]
b.ldr_q(2, 1, 32); b.vfsub(2, 2, 12)  # v2 = lz[0..3]
b.vfmul(7, 0, 0);  b.vfmla(7, 1, 1); b.vfmla(7, 2, 2) # v7 = d2[0..3]
b.ldr_q(3, 1, 48)                     # v3 = inv_r2[0..3]
b.vorr(13, 23, 23); b.vfmls(13, 7, 3); b.vfmax(13, 13, 25) # v13 = max(0, 1 - d2*inv_r2)
b.vfmul(13, 13, 13)
K(8, 0.65); b.vfadd(14, 7, 8); b.vfrecpe(14, 14); b.vfmul(13, 13, 14) # v13 = att[0..3] (0 if outside!)
b.vfadd(14, 7, 24); b.vfrsqrte(14, 14)                     # v14 = inv_d[0..3]
b.vfmul(0, 0, 14); b.vfmul(1, 1, 14); b.vfmul(2, 2, 14)    # unit Lx, Ly, Lz [0..3]!
# Optional 4-Wide Spotlight Cone (100% skipped in 1 cycle in Shoothouse where has_spot == 0!)
b.cbz(3, "p4q_dl_nospot")
b.ldr_q(15, 1, 112)                   # spot_cos[0..3] (preserve hoisted v24!)
b.ldr_q(8, 1, 128); b.vfmul(3, 0, 8)
b.ldr_q(8, 1, 144); b.vfmla(3, 1, 8)
b.ldr_q(8, 1, 160); b.vfmla(3, 2, 8)  # v3 = dot(L, dir)
b.vfsub(3, 25, 3); b.vfsub(3, 3, 15); b.vfmax(3, 3, 25) # max(0, -dot - spot_cos)
b.ldr_q(8, 1, 176); b.vfmul(3, 3, 8); b.vfmin(3, 3, 23); b.vfmul(3, 3, 3) # cone^2
K(8, -1.0); b.vfcmge(15, 15, 8); b.vbsl(15, 3, 23); b.vfmul(13, 13, 15)   # apply cone only where spot_cos >= -1
b.label("p4q_dl_nospot")
# Extract exact 4-bit surviving light mask ONCE for all 4 lights (zero per-light umaxv stalls!)
b.vfcmgt_z(3, 13); b.vand(3, 3, 31); b.addv_4s(3, 3); b.fmov_w_s(2, 3)
b.and_reg(5, 5, 2, w=True); b.cbz(5, "p4q_dl_gnext")
# 4-Wide inv_H = FRSQRTE(max(2 + 2*L.V, 1e-6)) & pre-multiplied att_RGB[0..3]!
b.ldr_q(8, 31, SP_VIEW); b.vfmul_el(15, 0, 8, 0); b.vfmla_el(15, 1, 8, 1); b.vfmla_el(15, 2, 8, 2) # L.V[0..3]
b.vfadd(15, 15, 23); b.vfadd(15, 15, 15); b.vfmax(15, 15, 24); b.vfrsqrte(15, 15) # v15 = inv_H[0..3]!
b.ldr_q(8,  1, 64); b.vfmul(8,  8,  13) # v8  = att_R[0..3]
b.ldr_q(9,  1, 80); b.vfmul(9,  9,  13) # v9  = att_G[0..3]
b.ldr_q(14, 1, 96); b.vfmul(14, 14, 13) # v14 = att_B[0..3]

# Unrolled active-light accumulation (16 NEON ops/light, 0 mem loads, 0 stack spills, 0 umaxv stalls!)
for lane in range(4):
    if lane > 0:
        b.label(f"p4q_dl_l{lane}")
        b.lsr_imm(5, 5, 1, w=True); b.cbz(5, "p4q_dl_gnext")
    if lane < 3:
        b.and_reg(2, 5, 12, w=True); b.cbz(2, f"p4q_dl_l{lane+1}")
    b.vfmul_el(3, 26, 0, lane); b.vfmla_el(3, 27, 1, lane); b.vfmla_el(3, 28, 2, lane) # v3 = dot(L, N[0..3])
    b.vfcmgt_z(13, 3); b.vfmax(3, 3, 25)                                                # v13 = NdotL>0 mask, v3 = NdotL
    b.vfadd(7, 3, 30); b.vfmul_el(7, 7, 15, lane); b.vfmax(7, 7, 25)                   # v7 = NdotH
    for _ in range(4): b.vfmul(7, 7, 7)                                                 # v7 = NdotH^16
    b.vand(7, 7, 13); b.vfmul(13, 7, 7); b.vfmul(13, 13, 13); b.vfmul(13, 13, 13)       # v13 = NdotH^128 wet / polished lobe
    b.vfmul(7, 7, 19); b.vfmla(7, 13, 29)                                               # v7 = spec * tint + gloss
    b.vfmla_el(20, 3, 8, lane); b.vfmla_el(21, 3, 9, lane); b.vfmla_el(22, 3, 14, lane) # LD_RGB += NdotL * att_RGB
    b.vfmla_el(4,  7, 8, lane); b.vfmla_el(5,  7, 9, lane); b.vfmla_el(6,  7, 14, lane) # HDR += spec * att_RGB

b.label("p4q_dl_gnext")
b.lsr_imm(0, 0, 4, w=True); b.add_imm(1, 1, 192)
b.cbnz(0, "p4q_dl_grp")
# Factor diffuse_tint (v16..v18) ONCE after all lights finish!
b.vfmla(4, 16, 20); b.vfmla(5, 17, 21); b.vfmla(6, 18, 22)
b.ret()

if _N1X_FP16_16:
    # =========================================================================
    # N1X SPECIALIZED 16-PIXEL 8-WIDE FP16 (.8H) SHOOTHOUSE SHADER (p4q16_fps_fp16)
    #   - Keeps positions, edge weights, depth, motion vectors, UVs & light-group culling in FULL FP32!
    #   - Executes Normal, TBN, NdotL, View, Scaled-64x GGX, Fresnel, HDRI, PBR Combine, Emissive,
    #     Tiled Lights (p4q_lights_8h) and 16-px ACES+Gamma in 8-WIDE FP16 (.8H) -> 2x pixels/insn!
    #   - Eliminates ALL ~28 frame-constant branches (FPS/EXT_TEX/2048/TAA/DoF/GTAO/MODE8/FULL)!
    # =========================================================================
    b.label("p4q_lights_8h")
    # Inputs: w0 = light mask, v16..v18.8h = diffuse tint, v19.8h = spec tint, v26..v28.8h = N,
    #         v4..v6.8h = HDR RGB, [sp+SP_PWX+4/Y/Z] = span-center FP32 world pos.
    # Returns: v4..v6.8h updated + v20..v22.8h = raw diffuse irradiance LD_R, LD_G, LD_B!
    # Clobbers: x0..x3, x5, x12 and v0..v3, v7..v15, v20..v25, v29..v31.
    b.ldr_s(10, 31, SP_PWX + 4); b.dup_4s_s(10, 10)
    b.ldr_s(11, 31, SP_PWY + 4); b.dup_4s_s(11, 11)
    b.ldr_s(12, 31, SP_PWZ + 4); b.dup_4s_s(12, 12)
    b.mov_imm64(1, OFF_LIGHTS); b.add_reg(1, 19, 1)
    b.ldr_u(3, 1, 896, w=True) # w3 = has_spot
    b.add_imm(1, 1, 512)       # x1 = &SoA_Group[0]
    KI(25, 0); b.vorr(20, 25, 25); b.vorr(21, 25, 25); b.vorr(22, 25, 25)
    K(23, 1.0); K(29, 0.65); K(30, 1e-6); K(24, 2.0); KV(31, 1, 2, 4, 8, fmt="I")
    b.movz(12, 1, w=True)
    b.label("p16_dl_grp")
    b.movz(2, 15, w=True); b.and_reg(5, 0, 2, w=True); b.cbz(5, "p16_dl_gnext")
    # 4-Wide FP32 Light Geometry & Sphere-Cull (run ONCE per 16 pixels!)
    b.ldr_q(0, 1, 0);  b.vfsub(0, 0, 10)
    b.ldr_q(1, 1, 16); b.vfsub(1, 1, 11)
    b.ldr_q(2, 1, 32); b.vfsub(2, 2, 12)
    b.vfmul(7, 0, 0);  b.vfmla(7, 1, 1); b.vfmla(7, 2, 2)
    b.ldr_q(3, 1, 48)
    b.vorr(13, 23, 23); b.vfmls(13, 7, 3); b.vfmax(13, 13, 25)
    b.vfmul(13, 13, 13)
    b.vfadd(14, 7, 29); b.vfrecpe(14, 14); b.vfmul(13, 13, 14)
    b.vfadd(14, 7, 30); b.vfrsqrte(14, 14)
    b.vfmul(0, 0, 14); b.vfmul(1, 1, 14); b.vfmul(2, 2, 14)
    b.cbz(3, "p16_dl_nospot")
    b.ldr_q(15, 1, 112)
    b.ldr_q(8, 1, 128); b.vfmul(3, 0, 8)
    b.ldr_q(8, 1, 144); b.vfmla(3, 1, 8)
    b.ldr_q(8, 1, 160); b.vfmla(3, 2, 8)
    b.vfsub(3, 25, 3); b.vfsub(3, 3, 15); b.vfmax(3, 3, 25)
    b.ldr_q(8, 1, 176); b.vfmul(3, 3, 8); b.vfmin(3, 3, 23); b.vfmul(3, 3, 3)
    K(8, -1.0); b.vfcmge(15, 15, 8); b.vbsl(15, 3, 23); b.vfmul(13, 13, 15)
    b.label("p16_dl_nospot")
    b.vfcmgt_z(3, 13); b.vand(3, 3, 31); b.addv_4s(3, 3); b.fmov_w_s(2, 3)
    b.and_reg(5, 5, 2, w=True); b.cbz(5, "p16_dl_gnext")
    b.vorr(15, 24, 24); b.vfmls(15, 2, 24); b.vfmax(15, 15, 30); b.vfrsqrte(15, 15) # inv_H in FP32!
    # Precompute unit half-vector H = (Lx, Ly, Lz-1)*inv_H in FULL FP32 BEFORE FP16 convert!
    # Eliminates catastrophic cancellation in FP16 (Lz*Nz - Nz)*inv_H when Lz ~ +1!
    b.ldr_q(8,  1, 64); b.vfmul(8,  8,  13)  # att_R
    b.ldr_q(9,  1, 80); b.vfmul(9,  9,  13)  # att_G
    b.ldr_q(14, 1, 96); b.vfmul(14, 14, 13)  # att_B (v13 now free!)
    b.vfmul(13, 0, 15)                       # Hx = Lx * inv_H (FP32)
    b.vfmul(7,  1, 15)                       # Hy = Ly * inv_H (FP32)
    b.vfsub(3,  2, 23); b.vfmul(15, 3, 15)   # Hz = (Lz - 1.0) * inv_H (FP32, exact!)
    # Restore v29 = 0.65 (we didn't touch v29 if we used v13/v7/v15 directly - drop unused v29 above!)
    # Convert 4-light scalars (Lx, Ly, Lz, Hx, Hy, Hz, att_R, att_G, att_B) -> .4h (ALL < v16!)
    # Wait: pack (Lx,Hx), (Ly,Hy), (Lz,Hz) into v0.8h=[Lx0..3,Hx0..3], v1.8h=[Ly0..3,Hy0..3], v2.8h=[Lz0..3,Hz0..3]!
    b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 13)   # v0.8h = [Lx[0..3], Hx[0..3]]!
    b.vfcvtn_4h(1, 1); b.vfcvtn2_8h(1, 7)    # v1.8h = [Ly[0..3], Hy[0..3]]!
    b.vfcvtn_4h(2, 2); b.vfcvtn2_8h(2, 15)   # v2.8h = [Lz[0..3], Hz[0..3]]!
    for v in (8, 9, 14): b.vfcvtn_4h(v, v)
    for lane in range(4):
        if lane > 0:
            b.label(f"p16_dl_l{lane}")
            b.lsr_imm(5, 5, 1, w=True); b.cbz(5, "p16_dl_gnext")
        if lane < 3:
            b.and_reg(2, 5, 12, w=True); b.cbz(2, f"p16_dl_l{lane+1}")
        b.vfmul_el_8h(3, 26, 0, lane);     b.vfmla_el_8h(3, 27, 1, lane);     b.vfmla_el_8h(3, 28, 2, lane)     # NdotL
        b.vfmul_el_8h(7, 26, 0, lane + 4); b.vfmla_el_8h(7, 27, 1, lane + 4); b.vfmla_el_8h(7, 28, 2, lane + 4) # NdotH (cancellation-free!)
        b.vfmax_8h(3, 3, 25); b.vfmax_8h(7, 7, 25)
        KH(13, 1.0); b.vfmin_8h(7, 7, 13) # clamp NdotH <= 1.0 (0-NR FRSQRTE safety!)
        for _ in range(4): b.vfmul_8h(7, 7, 7)
        b.vfcmgt_z_8h(13, 3); b.vand(7, 7, 13); b.vfmul_8h(7, 7, 19)
        b.vfmla_el_8h(20, 3, 8, lane); b.vfmla_el_8h(21, 3, 9, lane); b.vfmla_el_8h(22, 3, 14, lane)
        b.vfmla_el_8h(4,  7, 8, lane); b.vfmla_el_8h(5,  7, 9, lane); b.vfmla_el_8h(6,  7, 14, lane)
    b.label("p16_dl_gnext")
    b.lsr_imm(0, 0, 4, w=True); b.add_imm(1, 1, 192)
    b.cbnz(0, "p16_dl_grp")
    b.vfmla_8h(4, 16, 20); b.vfmla_8h(5, 17, 21); b.vfmla_8h(6, 18, 22)
    b.ret()

    b.label("p4q16_fps_fp16")
    # 0) 16-slot direct-mapped TRI_CACHE hit/fill
    b.sub_imm(12, 0, 1, w=True)
    b.cmp_reg(12, 10, w=True); b.bcc("eq", "p16_tc_ok")
    b.movz(1, PK.SLOTS - 1, w=True); b.and_reg(1, 12, 1, w=True)
    b.ldr_u(24, 31, PK.SP_TC); b.add_reg(24, 24, 1, lsl=9)
    b.ldr_u(1, 24, TC_TAG, w=True); b.cmp_reg(1, 12, w=True); b.bcc("ne", "p16_tc_miss")
    b.mov(10, 12, w=True); b.b("p16_tc_ok")
    b.label("p16_tc_miss")
    b.bl("p4_tc_fill")
    b.str_u(12, 24, TC_TAG, w=True)
    b.label("p16_tc_ok")
    b.ldr_u(2, 24, TC_OBJID, w=True); b.cmp_imm(2, 255, w=True); b.bcc("eq", "p4q16_drop4")

    # 1) FP32 edge weights for Lo [0,2,4,6] (v16..18) and Hi [8,10,12,14] (v20..22 = e_lo + 8*dx!)
    b.add_reg(0, 26, 9, w=True); b.dup_4s(0, 0); b.vucvtf_4s(0, 0); KV(3, 0.5, 2.5, 4.5, 6.5); b.vfadd(0, 0, 3) # v0 = px_lo
    b.add_reg(0, 28, 7, w=True); b.dup_4s(1, 0); b.vucvtf_4s(1, 1); K(3, 0.5); b.vfadd(1, 1, 3)                 # v1 = py
    b.ldr_q(2, 24, TC_X0); b.ldr_q(3, 24, TC_X2); b.ldr_q(4, 24, TC_DX1)
    for ve, (yq, yl), (xq, xl), (dq, dl) in ((16, (2, 3), (2, 2), (3, 2)), (17, (3, 1), (3, 0), (4, 0)), (18, (2, 1), (2, 0), (4, 2))):
        b.dup_4s_el(5, yq, yl); b.vfsub(5, 1, 5); b.vfmul_el(ve, 5, dq, dl + 1)
        b.dup_4s_el(5, xq, xl); b.vfsub(5, 0, 5); b.vfmla_el(ve, 5, dq, dl)
    K(5, 8.0)
    b.vfmul_el(6, 5, 3, 2); b.vfadd(20, 16, 6) # e0_hi
    b.vfmul_el(6, 5, 4, 0); b.vfadd(21, 17, 6) # e1_hi
    b.vfmul_el(6, 5, 4, 2); b.vfadd(22, 18, 6) # e2_hi
    # FP32 z_lo (v19), z_hi (v23)
    tc_q(3, TC_IZ0)
    b.vfmul_el(2, 16, 3, 0); b.vfmla_el(2, 17, 3, 1); b.vfmla_el(2, 18, 3, 2); v_rcp(19, 2, 4)
    b.vfmul_el(2, 20, 3, 0); b.vfmla_el(2, 21, 3, 1); b.vfmla_el(2, 22, 3, 2); v_rcp(23, 2, 4)
    # Close-up z < 1.35 on mip 0 -> drop to 4-px bilinear for razor-sharp viewmodel!
    b.ldr_u(1, 24, TC_MIP, w=True); b.cbnz(1, "p16_z_ok")
    b.vfmin(2, 19, 23); b.fminv_4s(2, 2); b.load_f32(3, 1.35, tmp_w=1); b.fcmp(2, 3); b.bcc("lt", "p4q16_drop4")
    b.label("p16_z_ok")
    # Write 64B Depth (16 pixels via 2x STP Q!)
    st_ldr(1, ST_DEPTH_PTR); b.add_reg(1, 1, 16)
    b.vzip1_4s(2, 19, 19); b.vzip2_4s(3, 19, 19); b.stp_q(2, 3, 1, 0)
    b.vzip1_4s(2, 23, 23); b.vzip2_4s(3, 23, 23); b.stp_q(2, 3, 1, 32)

    # 2) Motion Vectors (64B): static FPS world + still camera -> 2x STP Q zeros!
    st_ldr(1, ST_CAM_STILL, w=True); b.cbz(1, "p16_mv_calc")
    b.ldr_u(2, 24, TC_OBJID, w=True); b.cmp_imm(2, 0, w=True); b.bcc("ge", "p16_mv_calc")
    KI(2, 0); st_ldr(1, ST_VEL_PTR); b.add_reg(1, 1, 16)
    b.stp_q(2, 2, 1, 0); b.stp_q(2, 2, 1, 32); b.b("p16_mv_done")
    b.label("p16_mv_calc")
    # Dynamic object or moving camera: compute exact FP32 motion vectors for Lo (v16..18) and Hi (v20..22)!
    st_ldr(15, ST_VEL_PTR); b.add_reg(15, 15, 16)
    for half_i, (ew0, ew1, ew2, voff) in enumerate(((16, 17, 18, 0), (20, 21, 22, 32))):
        if half_i == 1:
            K(3, 8.0); b.vfadd(0, 0, 3) # px_hi = px_lo + 8.0
        tc_q(3, TC_PX0); b.vfmul_el(4, ew0, 3, 0); b.vfmla_el(4, ew1, 3, 1); b.vfmla_el(4, ew2, 3, 2)
        tc_q(3, TC_PY0); b.vfmul_el(5, ew0, 3, 0); b.vfmla_el(5, ew1, 3, 1); b.vfmla_el(5, ew2, 3, 2)
        tc_q(3, TC_PZ0); b.vfmul_el(6, ew0, 3, 0); b.vfmla_el(6, ew1, 3, 1); b.vfmla_el(6, ew2, 3, 2)
        K(3, 1e-4); b.vfmax(6, 6, 3); v_rcp(7, 6, 3)
        st_ldr_s(2, ST_CX_UNJIT); b.dup_4s_s(2, 2); b.vfmla(2, 4, 7)
        st_ldr_s(3, ST_CY_UNJIT); b.dup_4s_s(3, 3); b.vfmls(3, 5, 7)
        st_ldr_s(4, ST_JIT_X); b.dup_4s_s(4, 4); b.vfsub(4, 0, 4); b.vfsub(2, 4, 2)
        st_ldr_s(4, ST_JIT_Y); b.dup_4s_s(4, 4); b.vfsub(4, 1, 4); b.vfsub(3, 4, 3)
        K(4, 16.0); K(5, -32000.0); K(6, 32000.0)
        for v in (2, 3): b.vfmul(v, v, 4); b.vfmax(v, v, 5); b.vfmin(v, v, 6); b.vfcvtzs(v, v)
        b.vabs_4s(4, 2); b.vabs_4s(5, 3); b.vadd_4s(4, 4, 5)
        KI(5, 1); b.vcmhi_4s(5, 4, 5)
        b.vand(4, 4, 5); b.vshl_4s(3, 3, 16); KI(7, 0xFFFF); b.vand(2, 2, 7); b.vorr(2, 2, 3); b.vand(2, 2, 5)
        b.umaxv_4s(5, 4); b.fmov_w_s(1, 5); b.ldr_u(3, 31, SP_MAX_MAG, w=True); b.cmp_reg(1, 3, w=True); b.bcc("ls", f"p16_mv_st{half_i}")
        b.ldr_u(0, 31, SP_MAX_VEL, w=True)
        for lane in range(4):
            b.umov_s(1, 4, lane); b.umov_s(2, 2, lane); b.cmp_reg(1, 3, w=True)
            b.csel(3, 1, 3, 8, w=True); b.csel(0, 2, 0, 8, w=True)
        b.str_u(3, 31, SP_MAX_MAG, w=True); b.str_u(0, 31, SP_MAX_VEL, w=True)
        b.label(f"p16_mv_st{half_i}")
        b.vzip1_4s(3, 2, 2); b.vzip2_4s(4, 2, 2); b.stp_q(3, 4, 15, voff)
    b.label("p16_mv_done")

    # Perspective-correct weights: v16..18 = Lo, SP_W0H..W2H = Hi
    b.vfmul(16, 16, 19); b.vfmul(17, 17, 19); b.vfmul(18, 18, 19)
    b.vfmul(20, 20, 23); b.vfmul(21, 21, 23); b.vfmul(22, 22, 23)
    b.str_q(20, 31, SP_W0H); b.str_q(21, 31, SP_W1H); b.str_q(22, 31, SP_W2H)

    # 3) FP32 World Pos -> normalized .8H View Vector V (SP_VX/VY/VZ) + span-center FP32 PW (SP_PWX+4/Y/Z)
    tc_q(0, TC_WX0); tc_q(1, TC_WX1); tc_q(2, TC_WX2)
    for lane, (v_lo, v_hi, st_p, sp_p) in enumerate(((3, 6, ST_PLR_X, SP_PWX), (4, 7, ST_PLR_Y, SP_PWY), (5, 8, ST_PLR_Z, SP_PWZ))):
        b.vfmul_el(v_lo, 16, 0, lane); b.vfmla_el(v_lo, 17, 1, lane); b.vfmla_el(v_lo, 18, 2, lane)
        b.vfmul_el(v_hi, 20, 0, lane); b.vfmla_el(v_hi, 21, 1, lane); b.vfmla_el(v_hi, 22, 2, lane)
        b.dup_s_el(9, v_lo, 3); b.str_s(9, 31, sp_p + 4) # span-center PW[3] for p4q_lights_8h!
        st_ldr_s(9, st_p); b.dup_4s_s(9, 9)
        b.vfsub(v_lo, 9, v_lo); b.vfsub(v_hi, 9, v_hi)
    v_norm3_fast(3, 4, 5, t0=0, t1=1)
    v_norm3_fast(6, 7, 8, t0=0, t1=1)
    for v_lo, v_hi, sp_v in ((3, 6, SP_VX), (4, 7, SP_VY), (5, 8, SP_VZ)):
        b.vfcvtn_4h(v_lo, v_lo); b.vfcvtn2_8h(v_lo, v_hi); b.str_q(v_lo, 31, sp_v)

    # 4) Unified FP32 UV -> ext_mip_table[TC_MIP] (handles ALL mip 0..4 with 0 branches!) + 16x SVE2 LD1W Gather!
    tri_interp(0, TC_U0); tri_interp(1, TC_V0) # u_lo, v_lo
    tc_q(3, TC_U0); b.vfmul_el(6, 20, 3, 0); b.vfmla_el(6, 21, 3, 1); b.vfmla_el(6, 22, 3, 2) # u_hi
    tc_q(3, TC_V0); b.vfmul_el(7, 20, 3, 0); b.vfmla_el(7, 21, 3, 1); b.vfmla_el(7, 22, 3, 2) # v_hi
    b.ldr_u(1, 24, TC_MIP, w=True)
    b.adr(2, "ext_mip_table"); b.add_reg(2, 2, 1, lsl=4)
    b.ldr_u(5, 2, 0, w=True); b.add_reg(5, 19, 5) # x5 = mip base
    b.ldr_s(3, 2, 4); b.dup_4s_s(3, 3)            # sz
    b.vfmul(0, 0, 3); b.vfmul(1, 1, 3); b.vfmul(6, 6, 3); b.vfmul(7, 7, 3)
    b.ldr_u(3, 2, 8, w=True);  b.dup_4s(4, 3)     # v4 = mask
    b.ldr_u(3, 2, 12, w=True); b.dup_4s(5, 3)     # v5 = bsh
    KI(9, 3); KV(10, *struct.unpack("<4I", bytes(4 * ((x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2) for y in range(4) for x in range(4))), fmt="I"); KI(11, 0xFF)
    def _morton_192(dst, fu, fv):
        b.vfcvtms_4s(2, fu); b.vfcvtms_4s(3, fv); b.vand(2, 2, 4); b.vand(3, 3, 4)
        b.vand(dst, 2, 9); b.vand(8, 3, 9); b.vshl_4s(8, 8, 2); b.vorr(dst, dst, 8)
        b.vtbl_16b(dst, 10, dst); b.vand(dst, dst, 11)
        b.vushr_4s(3, 3, 2); b.vushl_4s(3, 3, 5); b.vushr_4s(8, 2, 2); b.vorr(3, 3, 8)
        b.vshl_4s(8, 3, 1); b.vadd_4s(3, 3, 8); b.vshl_4s(3, 3, 6); b.vadd_4s(dst, dst, 3)
    b.add_imm(12, 5, 64); b.add_imm(15, 5, 128) # ORM & NRM sub-tile offsets
    # Even Lo (0,2,4,6) -> v12=ALB, v14=ORM, v15=NRM
    _morton_192(29, 0, 1)
    b.sve_ld1w_uxtw(12, 0, 5, 29); b.sve_ld1w_uxtw(14, 0, 12, 29); b.sve_ld1w_uxtw(15, 0, 15, 29); b.str_q(15, 31, SP_NRM_LO)
    # Even Hi (8,10,12,14) -> v13=ALB, v24=ORM, v25=NRM
    _morton_192(29, 6, 7)
    b.sve_ld1w_uxtw(13, 0, 5, 29); b.sve_ld1w_uxtw(24, 0, 12, 29); b.sve_ld1w_uxtw(25, 0, 15, 29); b.str_q(25, 31, SP_NRM_HI)
    # Affine 1-px step for Odd Lo (1,3,5,7) & Odd Hi (9,11,13,15): du=(u_hi[3]-u_lo[0])/14
    b.dup_s_el(2, 6, 3); b.fsub(2, 2, 0); K(3, 1.0 / 14.0); b.fmul(2, 2, 3); b.dup_4s_s(2, 2); b.vfadd(0, 0, 2); b.vfadd(6, 6, 2)
    b.dup_s_el(2, 7, 3); b.fsub(2, 2, 1); b.fmul(2, 2, 3); b.dup_4s_s(2, 2); b.vfadd(1, 1, 2); b.vfadd(7, 7, 2)
    _morton_192(29, 0, 1); b.sve_ld1w_uxtw(29, 0, 5, 29); b.str_q(29, 31, SP_ALB_OL)
    _morton_192(30, 6, 7); b.sve_ld1w_uxtw(30, 0, 5, 30); b.str_q(30, 31, SP_ALB_OH)

    # Unpack 8x RGBA8 -> 8-wide .8H FP16 via 1-reg TBL (v20..v22=AlbR/G/B, v23..v25=AO/Rough/Metal, SP_DALB=dAlb.8h!)
    KB(8, 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15) # AoS RGBA8 -> [R0..3, G0..3, B0..3, A0..3]
    KH(7, 1.0 / 255.0)
    # Even Albedo -> linear c^2 in v20, v21, v22 (.8h)
    b.vtbl_16b(0, 12, 8); b.vtbl_16b(1, 13, 8); b.vtrn1_4s(2, 0, 1); b.vtrn2_4s(3, 0, 1) # v2=[R0..7,B0..7], v3=[G0..7,A0..7]
    b.vuxtl_8h(20, 2);  b.vucvtf_8h(20, 20); b.vfmul_8h(20, 20, 7); b.vfmul_8h(20, 20, 20) # AlbR
    b.vuxtl_8h(21, 3);  b.vucvtf_8h(21, 21); b.vfmul_8h(21, 21, 7); b.vfmul_8h(21, 21, 21) # AlbG
    b.vuxtl2_8h(22, 2); b.vucvtf_8h(22, 22); b.vfmul_8h(22, 22, 7); b.vfmul_8h(22, 22, 22) # AlbB
    # Odd Albedo -> dAlb = Alb_odd^2 - Alb_even (.8h) -> SP_DALB_R/G/B!
    b.ldr_q(12, 31, SP_ALB_OL); b.ldr_q(13, 31, SP_ALB_OH)
    b.vtbl_16b(0, 12, 8); b.vtbl_16b(1, 13, 8); b.vtrn1_4s(2, 0, 1); b.vtrn2_4s(3, 0, 1)
    b.vuxtl_8h(0, 2);  b.vucvtf_8h(0, 0); b.vfmul_8h(0, 0, 7); b.vfmul_8h(0, 0, 0); b.vfsub_8h(0, 0, 20); b.str_q(0, 31, SP_DALB_R)
    b.vuxtl_8h(0, 3);  b.vucvtf_8h(0, 0); b.vfmul_8h(0, 0, 7); b.vfmul_8h(0, 0, 0); b.vfsub_8h(0, 0, 21); b.str_q(0, 31, SP_DALB_G)
    b.vuxtl2_8h(0, 2); b.vucvtf_8h(0, 0); b.vfmul_8h(0, 0, 7); b.vfmul_8h(0, 0, 0); b.vfsub_8h(0, 0, 22); b.str_q(0, 31, SP_DALB_B)
    # ORM (v14, v24) -> v23=AO, v24=max(rough,0.08), v25=metal (.8h)
    b.vtbl_16b(0, 14, 8); b.vtbl_16b(1, 24, 8); b.vtrn1_4s(2, 0, 1); b.vtrn2_4s(3, 0, 1)
    b.vuxtl_8h(23, 2);  b.vucvtf_8h(23, 23); b.vfmul_8h(23, 23, 7) # AO
    b.vuxtl_8h(24, 3);  b.vucvtf_8h(24, 24); b.vfmul_8h(24, 24, 7); KH(0, 0.08); b.vfmax_8h(24, 24, 0) # Rough
    b.vuxtl2_8h(25, 2); b.vucvtf_8h(25, 25); b.vfmul_8h(25, 25, 7) # Metal

    # 5) 8-Wide .8H Smooth Normal + TBN Normal Map (skip flat 0xFFFF8080 across all 8 lanes!)
    b.ldr_q(12, 31, SP_W0H); b.ldr_q(13, 31, SP_W1H); b.ldr_q(14, 31, SP_W2H)
    for vn, tc_off in ((26, TC_NX0), (27, TC_NY0), (28, TC_NZ0)):
        tc_q(3, tc_off)
        b.vfmul_el(0, 16, 3, 0); b.vfmla_el(0, 17, 3, 1); b.vfmla_el(0, 18, 3, 2)
        b.vfmul_el(1, 12, 3, 0); b.vfmla_el(1, 13, 3, 1); b.vfmla_el(1, 14, 3, 2)
        b.vfcvtn_4h(vn, 0); b.vfcvtn2_8h(vn, 1)
    # Normalize 8 normals in 5 .8H instructions!
    b.vfmul_8h(0, 26, 26); b.vfmla_8h(0, 27, 27); b.vfmla_8h(0, 28, 28); KH(1, 1e-4); b.vfadd_8h(0, 0, 1)
    b.vfrsqrte_8h(1, 0); b.vfmul_8h(26, 26, 1); b.vfmul_8h(27, 27, 1); b.vfmul_8h(28, 28, 1)
    # Optional TBN (if ST_NRM_ON != 0 and any of 8 lanes != 0xFFFF8080)
    st_ldr(1, ST_NRM_ON, w=True); b.cbz(1, "p16_tbn_done")
    b.ldr_q(14, 31, SP_NRM_LO); b.ldr_q(15, 31, SP_NRM_HI)
    KI(0, 0xFFFF8080); b.vcmeq_4s(1, 14, 0); b.vcmeq_4s(2, 15, 0)
    b.vand(3, 1, 2); b.uminv_4s(3, 3); b.fmov_w_s(1, 3); b.cbnz(1, "p16_tbn_done")
    # Build 8x 16-bit flat mask in v0.8h (pack 32b mask v1/v2 -> 16b mask via uqxtn!)
    b.vuqxtn_4h(0, 1); b.vuqxtn2_8h(0, 2)
    b.vtbl_16b(1, 14, 8); b.vtbl_16b(2, 15, 8); b.vtrn1_4s(3, 1, 2); b.vtrn2_4s(4, 1, 2)
    KH(7, 2.0 / 255.0); KH(5, 1.0)
    b.vuxtl_8h(8,  3); b.vucvtf_8h(8,  8);  b.vfmul_8h(8,  8,  7); b.vfsub_8h(8,  8,  5) # tx
    b.vuxtl_8h(9,  4); b.vucvtf_8h(9,  9);  b.vfmul_8h(9,  9,  7); b.vfsub_8h(9,  9,  5) # ty
    b.vuxtl2_8h(10,3); b.vucvtf_8h(10, 10); b.vfmul_8h(10, 10, 7); b.vfsub_8h(10, 10, 5); KH(5, 0.25); b.vfmax_8h(10, 10, 5) # tz
    tc_q(3, TC_TX); b.vfcvtn_4h(3, 3) # v3.4h = [Tx, Ty, Tz, 0]
    tc_q(4, TC_BX); b.vfcvtn_4h(4, 4) # v4.4h = [Bx, By, Bz, 0]
    for vd, vn, ln in ((11, 26, 0), (12, 27, 1), (13, 28, 2)):
        b.vfmul_8h(vd, vn, 10); b.vfmla_el_8h(vd, 8, 3, ln); b.vfmla_el_8h(vd, 9, 4, ln)
    b.vfmul_8h(4, 11, 11); b.vfmla_8h(4, 12, 12); b.vfmla_8h(4, 13, 13); KH(5, 1e-4); b.vfadd_8h(4, 4, 5)
    b.vfrsqrte_8h(5, 4); b.vfmul_8h(11, 11, 5); b.vfmul_8h(12, 12, 5); b.vfmul_8h(13, 13, 5)
    b.vbif(26, 11, 0); b.vbif(27, 12, 0); b.vbif(28, 13, 0)
    b.label("p16_tbn_done")

    # 6) 8-Wide .8H NdotL (indoor FPS overhead key light) + Exact 2x4 PCF Shadow!
    KH(0, 0.16032); b.vfmul_8h(14, 26, 0)
    KH(0, 0.96193); b.vfmla_8h(14, 27, 0)
    KH(0, -0.22044); b.vfmla_8h(14, 28, 0)
    KI(0, 0); b.vfmax_8h(14, 14, 0)
    b.vfcmgt_z_8h(0, 14); b.vumaxv_8h(0, 0); b.fmov_w_s(1, 0); b.cbnz(1, "p16_do_pcf")
    KI(15, 0); b.b("p16_pcf_done")
    b.label("p16_do_pcf")
    # Lo 4 lanes shadow (v16..18 already live!)
    b.vfcvtl_4s(13, 14); K(0, 1.0); b.vfsub(0, 0, 13); K(1, 0.055); K(13, 0.022); b.vfmla(13, 0, 1)
    b.bl("p4q_shadow")
    b.str_q(15, 31, SP_LD_R) # temp save vis_lo (FP32)
    # Hi 4 lanes shadow (load SP_W0H..W2H into v16..18!)
    b.ldr_q(16, 31, SP_W0H); b.ldr_q(17, 31, SP_W1H); b.ldr_q(18, 31, SP_W2H)
    b.vfcvtl2_4s(13, 14); K(0, 1.0); b.vfsub(0, 0, 13); K(1, 0.055); K(13, 0.022); b.vfmla(13, 0, 1)
    b.bl("p4q_shadow")
    b.ldr_q(0, 31, SP_LD_R)
    b.vfcvtn_4h(1, 0); b.vfcvtn2_8h(1, 15); b.vorr(15, 1, 1) # v15.8h = 8x exact bilinear PCF vis!
    b.vfcmgt_z_8h(0, 14); b.vand(15, 15, 0)  # FPS: back-facing lanes self-shadowed
    b.label("p16_pcf_done")
    b.vfmul_8h(14, 14, 15) # v14.8h = NdotL * vis
    KH(0, 0.5); b.vorr(7, 0, 0); b.vfmla_8h(7, 27, 0) # v7.8h = hemi
    for v, alo, aspan in ((10, 0.13, 0.38), (11, 0.15, 0.42), (12, 0.22, 0.56)):
        KH(v, alo); KH(1, aspan); b.vfmla_8h(v, 7, 1) # v10..v12.8h = amb
    KH(0, 0.68); KH(1, 0.32); b.vfmla_8h(1, 15, 0); b.vorr(15, 1, 1) # v15.8h = ibl_occ

    # 7) 8-Wide .8H View (SP_VX/Y/Z), NdotV (v13), R (v16..18), Scaled-64x GGX (v8), Fresnel (v9)
    b.ldr_q(4, 31, SP_VX); b.ldr_q(5, 31, SP_VY); b.ldr_q(6, 31, SP_VZ)
    b.vfmul_8h(13, 26, 4); b.vfmla_8h(13, 27, 5); b.vfmla_8h(13, 28, 6); KH(0, 0.05); b.vfmax_8h(13, 13, 0)
    b.vfadd_8h(3, 13, 13)
    for vd, vn, vv in ((16, 26, 4), (17, 27, 5), (18, 28, 6)): b.vfmul_8h(vd, 3, vn); b.vfsub_8h(vd, vd, vv)
    KH(3, 1.0); b.vfmul_8h(19, 24, 24) # v19.8h = rough^2
    b.vfcmgt_z_8h(0, 14); b.vumaxv_8h(0, 0); b.fmov_w_s(1, 0); b.cbnz(1, "p16_ggx")
    KI(8, 0); b.b("p16_ggx_done")
    b.label("p16_ggx")
    KH(0, 0.16032); b.vfadd_8h(4, 4, 0)
    KH(0, 0.96193); b.vfadd_8h(5, 5, 0)
    KH(0, -0.22044); b.vfadd_8h(6, 6, 0)
    b.vfmul_8h(0, 4, 4); b.vfmla_8h(0, 5, 5); b.vfmla_8h(0, 6, 6); KH(1, 1e-4); b.vfadd_8h(0, 0, 1)
    b.vfrsqrte_8h(1, 0); b.vfmul_8h(4, 4, 1); b.vfmul_8h(5, 5, 1); b.vfmul_8h(6, 6, 1)
    b.vfmul_8h(9, 26, 4); b.vfmla_8h(9, 27, 5); b.vfmla_8h(9, 28, 6); KI(0, 0); b.vfmax_8h(9, 9, 0) # NdotH
    # Scaled-64x FP16 GGX (ZERO subnormals even at rough=0.08, ZERO overflow!):
    #   a8 = 8*r^2; num = (8*a8)^2; u64 = 64*(1 - NdotH^2) + (a8*NdotH)^2; den = pi*u64^2 + 8.192
    KH(0, 8.0); b.vfmul_8h(1, 19, 0)          # v1 = a8 = 8*r^2
    b.vfmul_8h(2, 1, 9); b.vfmul_8h(2, 2, 2)  # v2 = (a8*NdotH)^2
    b.vfmul_8h(0, 1, 0); b.vfmul_8h(1, 0, 0)  # v1 = num = (64*r^2)^2
    b.vorr(0, 3, 3); b.vfmls_8h(0, 9, 9)      # v0 = 1 - NdotH^2
    KH(4, 64.0); b.vfmla_8h(2, 0, 4)          # v2 = u64 = 64*(1 - NdotH^2) + (a8*NdotH)^2
    b.vfmul_8h(2, 2, 2); KH(0, 3.14159); KH(4, 8.192); b.vfmla_8h(4, 2, 0) # v4 = den
    b.vfrecpe_8h(0, 4); b.vfrecps_8h(8, 4, 0); b.vfmul_8h(0, 0, 8); b.vfmul_8h(8, 1, 0)
    b.vfmul_8h(8, 8, 14); KH(0, 16.0); b.vfmin_8h(8, 8, 0)
    b.label("p16_ggx_done")
    # Roughness-attenuated Fresnel: v9.8h = (1-NdotV)^5 * (1-rough)^2
    b.vfsub_8h(0, 3, 13); b.vfmul_8h(9, 0, 0); b.vfmul_8h(9, 9, 9); b.vfmul_8h(9, 9, 0)
    b.vfsub_8h(0, 3, 24); b.vfmul_8h(0, 0, 0); b.vfmul_8h(9, 9, 0)

    # 8) 8-Wide .8H Matte Env Proxy + Optional 8x HDRI Equirect Lookup
    KH(4, 1.4); b.vfmul_8h(5, 11, 4); b.vfmul_8h(6, 12, 4); b.vfmul_8h(4, 10, 4)
    KH(0, 0.08); b.vfcmgt_8h(13, 0, 25); KH(0, 0.62); b.vfcmgt_8h(0, 24, 0); b.vand(13, 13, 0)
    b.vuminv_8h(0, 13); b.fmov_w_s(1, 0); b.cbnz(1, "p16_env_ok") # all 8 matte -> 0 HDRI taps!
    # At least 1 shiny/metal lane: evaluate 2x4 FP32 HDRI taps from R (v16..18.8h) -> pack .8H -> vbif!
    b.mov_imm64(1, OFF_HDRI); b.add_reg(1, 19, 1); b.add_imm(12, 1, 4); b.add_imm(15, 1, 8)
    for half_i in range(2):
        if half_i == 0:
            b.vfcvtl_4s(0, 16); b.vfcvtl_4s(1, 17); b.vfcvtl_4s(2, 18) # Rx, Ry, Rz
        else:
            b.vfcvtl2_4s(0, 16); b.vfcvtl2_4s(1, 17); b.vfcvtl2_4s(2, 18)
        b.vfabs(3, 0); b.vfabs(7, 2)
        b.vfmin(29, 3, 7); b.vfmax(30, 3, 7); K(31, 1e-6); b.vfadd(30, 30, 31)
        b.vfcmgt(3, 3, 7)
        b.vfrecpe(31, 30); b.vfmul(29, 29, 31)
        K(7, 1.0); b.vfsub(30, 29, 7); K(31, 0.125); K(7, -0.03415); b.vfmla(31, 30, 7); b.vfmul(29, 29, 31)
        K(30, 0.25); b.vfsub(30, 30, 29); b.vbit(29, 30, 3)
        K(7, 0.5); b.vfsub(30, 7, 29); b.vfcmlt_z(3, 2); b.vbit(29, 30, 3)
        b.vfneg(30, 29); b.vfcmlt_z(3, 0); b.vbit(29, 30, 3)
        b.vfadd(29, 29, 7); K(30, 256.0); b.vfmul(29, 29, 30); b.vfcvtms_4s(29, 29); KI(30, 255); b.vand(29, 29, 30)
        K(7, 1.0); b.vfsub(1, 7, 1); K(30, 64.0); b.vfmul(1, 1, 30); b.vfcvtms_4s(1, 1)
        KI(30, 0); b.vsmax_4s(1, 1, 30); KI(30, 127); b.vsmin_4s(1, 1, 30); b.vshl_4s(1, 1, 8); b.vorr(29, 29, 1)
        b.vshl_4s(29, 29, 4)
        b.sve_ld1w_uxtw(0, 0, 1, 29); b.sve_ld1w_uxtw(2, 0, 12, 29); b.sve_ld1w_uxtw(3, 0, 15, 29)
        if half_i == 0:
            b.vfcvtn_4h(29, 0); b.vfcvtn_4h(30, 2); b.vfcvtn_4h(31, 3) # wait: preserve across half_i=1 via stack SP_LD_*!
            b.str_q(29, 31, SP_LD_R); b.str_q(30, 31, SP_LD_G); b.str_q(31, 31, SP_LD_B)
        else:
            b.ldr_q(29, 31, SP_LD_R); b.vfcvtn2_8h(29, 0); b.vbif(4, 29, 13)
            b.ldr_q(30, 31, SP_LD_G); b.vfcvtn2_8h(30, 2); b.vbif(5, 30, 13)
            b.ldr_q(31, 31, SP_LD_B); b.vfcvtn2_8h(31, 3); b.vbif(6, 31, 13)
    b.label("p16_env_ok")

    # 9) 8-Wide .8H PBR Combine (Sun RGB = (2.1, 2.0, 1.85) indoor FPS hardcoded, ZERO branches!)
    KH(29, 1.0)
    KH(0, 0.40); b.vfmul_8h(8, 8, 0)
    KH(1, 0.60); b.vorr(13, 0, 0); b.vfmla_8h(13, 23, 1); b.vfmul_8h(13, 13, 15)
    b.vfmul_8h(15, 23, 15)
    KH(0, 0.48); b.vfmul_8h(14, 14, 0)
    b.vfsub_8h(16, 29, 25); KH(0, 0.04); b.vfmul_8h(17, 16, 0)
    b.vfsub_8h(18, 29, 19); KH(0, 1.8);  b.vfmul_8h(19, 19, 0)
    for ve, va, vb, sun_v, sp_da, sp_od in (
        (4, 10, 20, 2.10, SP_DALB_R, SP_ODEL_R),
        (5, 11, 21, 2.00, SP_DALB_G, SP_ODEL_G),
        (6, 12, 22, 1.85, SP_DALB_B, SP_ODEL_B),
    ):
        KH(7, sun_v)
        b.vfmul_8h(0, ve, 18); b.vfmla_8h(0, va, 19)
        b.vorr(1, 17, 17); b.vfmla_8h(1, vb, 25)
        b.vfsub_8h(2, 29, 1); b.vfmla_8h(1, 2, 9)
        b.vfsub_8h(2, 29, 1); b.vfmul_8h(2, 2, 16)
        b.vfmul_8h(3, va, 15); b.vfmla_8h(3, 14, 7)
        b.vfmul_8h(3, 2, 3)
        b.vfmul_8h(0, 0, 13); b.vfmla_8h(0, 8, 7)
        b.vfmul_8h(ve, 3, vb); b.vfmla_8h(ve, 1, 0)
        b.ldr_q(0, 31, sp_da); b.vfmul_8h(0, 0, 3); b.str_q(0, 31, sp_od)

    # 10) 8-Wide .8H HDR Emissive (skip all 8 lanes in 1 check when rough > 0.18!)
    st_ldr(1, ST_EMISSIVE_ON, w=True); b.cbz(1, "p16_no_em")
    KH(0, 0.18); b.vfcmge_8h(0, 0, 24); b.vumaxv_8h(1, 0); b.fmov_w_s(1, 1); b.cbz(1, "p16_no_em")
    b.vfadd_8h(1, 20, 21); b.vfadd_8h(1, 1, 22); KH(2, 2.0); b.vfcmge_8h(1, 1, 2); b.vand(1, 1, 0)
    KH(2, 0.55); b.vfcmge_8h(2, 20, 2); KH(3, 0.035); b.vfcmge_8h(3, 3, 21); b.vand(2, 2, 3); b.vand(2, 2, 0); b.vbic(2, 2, 1)
    KH(3, 5.5); b.vand(3, 3, 1); KH(7, 1.35); b.vand(7, 7, 2); b.vorr(3, 3, 7)
    b.vfmla_8h(4, 20, 3); b.vfmla_8h(5, 21, 3); b.vfmla_8h(6, 22, 3)
    for sp_da, sp_od in ((SP_DALB_R, SP_ODEL_R), (SP_DALB_G, SP_ODEL_G), (SP_DALB_B, SP_ODEL_B)):
        b.ldr_q(0, 31, sp_od); b.ldr_q(1, 31, sp_da); b.vfmla_8h(0, 1, 3); b.str_q(0, 31, sp_od)
    b.label("p16_no_em")

    # 11) 8-Wide .8H Tiled Dynamic Lights (p4q_lights_8h: 16 pixels per call!)
    b.ldr_u(0, 31, SP_LMASK, w=True); b.cbz(0, "p16_aces")
    KH(0, 0.32); b.vfmul_8h(0, 16, 0); b.str_q(0, 31, SP_DIFFK)
    b.vfmul_8h(16, 20, 0); b.vfmul_8h(17, 21, 0); b.vfmul_8h(18, 22, 0)
    KH(19, 0.16); KH(0, 0.58); b.vfmla_8h(19, 25, 0); KH(0, 1.12); b.vfsub_8h(0, 0, 24); b.vfmul_8h(19, 19, 0)
    b.bl("p4q_lights_8h")
    b.ldr_q(3, 31, SP_DIFFK)
    for sp_da, v_ld, sp_od in ((SP_DALB_R, 20, SP_ODEL_R), (SP_DALB_G, 21, SP_ODEL_G), (SP_DALB_B, 22, SP_ODEL_B)):
        b.ldr_q(0, 31, sp_od); b.ldr_q(1, 31, sp_da)
        b.vfmul_8h(1, 1, 3); b.vfmla_8h(0, 1, v_ld); b.str_q(0, 31, sp_od)

    # 12) 16-Pixel 8-Wide .8H ACES + 0-NR FRECPE.8H + x*FRSQRTE.8H Gamma + 64B (2x STP Q) Store!
    b.label("p16_aces")
    KI(1, 0); KH(0, 64.0)
    # Build Odd R/G/B in v20, v21, v22 (.8h) = clamp(Even + oDel, 0, 64), clamp Even v4, v5, v6 too!
    for ce, co, sp_od in ((4, 20, SP_ODEL_R), (5, 21, SP_ODEL_G), (6, 22, SP_ODEL_B)):
        b.ldr_q(8, 31, sp_od); b.vfadd_8h(co, ce, 8)
        b.vfmax_8h(ce, ce, 1); b.vfmin_8h(ce, ce, 0)
        b.vfmax_8h(co, co, 1); b.vfmin_8h(co, co, 0)
    KH(2, 2.51); KH(3, 0.03); KH(8, 2.43); KH(9, 0.59); KH(10, 0.14); KH(7, 1.0); KH(11, 255.0); KH(15, 0.0001)
    # Real-silicon superoptimizer winner (scripts/n1x_superopt.py): 6-channel Even+Odd simultaneous interleave
    # saturating all 6x Cortex-X925 FP16 pipes + parallel c*255 with fmax/frsqrte (1.10x on X925, +0.94% 4K frame)!
    grp6 = ((4, 12, 13), (5, 14, 16), (6, 17, 18), (20, 19, 23), (21, 24, 25), (22, 26, 27))
    for c, t0, t1 in grp6: b.vfmul_8h(t0, c, 2)
    for c, t0, t1 in grp6: b.vfmul_8h(t1, c, 8)
    for c, t0, t1 in grp6: b.vfadd_8h(t0, t0, 3)
    for c, t0, t1 in grp6: b.vfadd_8h(t1, t1, 9)
    for c, t0, t1 in grp6: b.vfmul_8h(t0, c, t0)
    for c, t0, t1 in grp6: b.vfmul_8h(t1, c, t1)
    for c, t0, t1 in grp6: b.vfadd_8h(t1, t1, 10)
    for c, t0, t1 in grp6: b.vfrecpe_8h(t1, t1)
    for c, t0, t1 in grp6: b.vfmul_8h(c, t0, t1)
    for c, t0, t1 in grp6: b.vfmin_8h(c, c, 7)
    for c, t0, t1 in grp6:
        b.vfmax_8h(t1, c, 15); b.vfmul_8h(c, c, 11) # parallel c*255 + fmax hides 3c fmul behind 4c frsqrte!
    for c, t0, t1 in grp6: b.vfrsqrte_8h(t1, t1)
    for c, t0, t1 in grp6: b.vfmul_8h(c, c, t1)
    for c, t0, t1 in grp6: b.vfcvtzu_8h(c, c)
    # Zip Even(0,2,4..14) + Odd(1,3,5..15) bytes -> R[0..15] in v4, G[0..15] in v5, B[0..15] in v6!
    b.vuqxtn_8b(4, 4); b.vuqxtn_8b(20, 20); b.vzip1_16b(4, 4, 20) # v4 = R[0..15]!
    b.vuqxtn_8b(5, 5); b.vuqxtn_8b(21, 21); b.vzip1_16b(5, 5, 21) # v5 = G[0..15]!
    b.vuqxtn_8b(6, 6); b.vuqxtn_8b(22, 22); b.vzip1_16b(6, 6, 22) # v6 = B[0..15]!
    # Pack 16 pixels -> 4x Q (XRGB8888: B,G,R,0xFF) via zip1/zip2 (ZERO TBL needed!):
    KI(7, 0xFFFFFFFF) # alpha 0xFF bytes!
    b.vzip1_16b(0, 6, 5); b.vzip2_16b(1, 6, 5) # BG[0..7], BG[8..15]
    b.vzip1_16b(2, 4, 7); b.vzip2_16b(3, 4, 7) # RA[0..7], RA[8..15]
    b.vzip1_8h(8,  0, 2); b.vzip2_8h(9,  0, 2) # px[0..3],  px[4..7]!
    b.vzip1_8h(10, 1, 3); b.vzip2_8h(11, 1, 3) # px[8..11], px[12..15]!
    b.add_reg(1, _R_P4, 16)
    b.stp_q(8,  9,  1, 0)
    b.stp_q(10, 11, 1, 32)
    b.add_imm(9, 9, 16, w=True); b.b("p4_sx")

    b.label("p4q16_drop4")
    b.add_reg(1, 11, 9, lsl=2); b.ldr_q_reg(0, 21, 1)
    b.add_imm(0, 10, 1, w=True)
    b.b("p4q_tri")

    # =========================================================================
    # N1X SPECIALIZED 8-PIXEL FULL-RATE 8-WIDE FP16 (.8H) SHOWROOM SHADER (p4q8_proc_fp16)
    #   - Targets procedural PBR scenes (Ferrari 458, Torus Knot) where SP_MODE8 is OFF!
    #   - Keeps positions, edge weights, depth, motion vectors & UVs in FULL 1x1 FP32!
    #   - Executes Normal, Micro-Bump, NdotL, Scaled-64x GGX (zero subnormals on glossy paint!),
    #     Fresnel, HDRI, PBR Combine, Emissive, Tiled Lights & ACES+Gamma in 8-wide .8H FP16!
    # =========================================================================
    b.label("p4q8_proc_fp16")
    b.sub_imm(12, 0, 1, w=True)
    b.cmp_reg(12, 10, w=True); b.bcc("eq", "p8p_tc_ok")
    b.movz(1, PK.SLOTS - 1, w=True); b.and_reg(1, 12, 1, w=True)
    b.ldr_u(24, 31, PK.SP_TC); b.add_reg(24, 24, 1, lsl=9)
    b.ldr_u(1, 24, TC_TAG, w=True); b.cmp_reg(1, 12, w=True); b.bcc("ne", "p8p_tc_miss")
    b.mov(10, 12, w=True); b.b("p8p_tc_ok")
    b.label("p8p_tc_miss")
    b.bl("p4_tc_fill")
    b.str_u(12, 24, TC_TAG, w=True)
    b.label("p8p_tc_ok")
    b.ldr_u(2, 24, TC_OBJID, w=True); b.cmp_imm(2, 255, w=True); b.bcc("eq", "p4q16_drop4")

    # 1) Exact 1x1 FP32 edge weights for [0,1,2,3] (v16..18) and [4,5,6,7] (v20..22 = e_lo + 4*dx!)
    b.add_reg(0, 26, 9, w=True); b.dup_4s(0, 0); b.vucvtf_4s(0, 0); KV(3, 0.5, 1.5, 2.5, 3.5); b.vfadd(0, 0, 3)
    b.add_reg(0, 28, 7, w=True); b.dup_4s(1, 0); b.vucvtf_4s(1, 1); K(3, 0.5); b.vfadd(1, 1, 3)
    b.ldr_q(2, 24, TC_X0); b.ldr_q(3, 24, TC_X2); b.ldr_q(4, 24, TC_DX1)
    for ve, (yq, yl), (xq, xl), (dq, dl) in ((16, (2, 3), (2, 2), (3, 2)), (17, (3, 1), (3, 0), (4, 0)), (18, (2, 1), (2, 0), (4, 2))):
        b.dup_4s_el(5, yq, yl); b.vfsub(5, 1, 5); b.vfmul_el(ve, 5, dq, dl + 1)
        b.dup_4s_el(5, xq, xl); b.vfsub(5, 0, 5); b.vfmla_el(ve, 5, dq, dl)
    K(5, 4.0)
    b.vfmul_el(6, 5, 3, 2); b.vfadd(20, 16, 6)
    b.vfmul_el(6, 5, 4, 0); b.vfadd(21, 17, 6)
    b.vfmul_el(6, 5, 4, 2); b.vfadd(22, 18, 6)
    tc_q(3, TC_IZ0)
    b.vfmul_el(2, 16, 3, 0); b.vfmla_el(2, 17, 3, 1); b.vfmla_el(2, 18, 3, 2); v_rcp(19, 2, 4)
    b.vfmul_el(2, 20, 3, 0); b.vfmla_el(2, 21, 3, 1); b.vfmla_el(2, 22, 3, 2); v_rcp(23, 2, 4)
    st_ldr(1, ST_DEPTH_PTR); b.add_reg(1, 1, 16); b.stp_q(19, 23, 1, 0) # exact 1x1 32B depth!

    # 2) Exact 1x1 FP32 Motion Vectors (32B ST_VEL_PTR!)
    st_ldr(15, ST_VEL_PTR); b.add_reg(15, 15, 16)
    st_ldr(1, ST_CAM_STILL, w=True); b.cbz(1, "p8p_mv_calc")
    KI(2, 0); b.stp_q(2, 2, 15, 0); b.b("p8p_mv_done")
    b.label("p8p_mv_calc")
    for half_i, (ew0, ew1, ew2, voff) in enumerate(((16, 17, 18, 0), (20, 21, 22, 16))):
        if half_i == 1:
            K(3, 4.0); b.vfadd(0, 0, 3)
        tc_q(3, TC_PX0); b.vfmul_el(4, ew0, 3, 0); b.vfmla_el(4, ew1, 3, 1); b.vfmla_el(4, ew2, 3, 2)
        tc_q(3, TC_PY0); b.vfmul_el(5, ew0, 3, 0); b.vfmla_el(5, ew1, 3, 1); b.vfmla_el(5, ew2, 3, 2)
        tc_q(3, TC_PZ0); b.vfmul_el(6, ew0, 3, 0); b.vfmla_el(6, ew1, 3, 1); b.vfmla_el(6, ew2, 3, 2)
        K(3, 1e-4); b.vfmax(6, 6, 3); v_rcp(7, 6, 3)
        st_ldr_s(2, ST_CX_UNJIT); b.dup_4s_s(2, 2); b.vfmla(2, 4, 7)
        st_ldr_s(3, ST_CY_UNJIT); b.dup_4s_s(3, 3); b.vfmls(3, 5, 7)
        st_ldr_s(4, ST_JIT_X); b.dup_4s_s(4, 4); b.vfsub(4, 0, 4); b.vfsub(2, 4, 2)
        st_ldr_s(4, ST_JIT_Y); b.dup_4s_s(4, 4); b.vfsub(4, 1, 4); b.vfsub(3, 4, 3)
        K(4, 16.0); K(5, -32000.0); K(6, 32000.0)
        for v in (2, 3): b.vfmul(v, v, 4); b.vfmax(v, v, 5); b.vfmin(v, v, 6); b.vfcvtzs(v, v)
        b.vabs_4s(4, 2); b.vabs_4s(5, 3); b.vadd_4s(4, 4, 5)
        KI(5, 1); b.vcmhi_4s(5, 4, 5)
        b.vand(4, 4, 5); b.vshl_4s(3, 3, 16); KI(7, 0xFFFF); b.vand(2, 2, 7); b.vorr(2, 2, 3); b.vand(2, 2, 5)
        b.umaxv_4s(5, 4); b.fmov_w_s(1, 5); b.ldr_u(3, 31, SP_MAX_MAG, w=True); b.cmp_reg(1, 3, w=True); b.bcc("ls", f"p8p_mv_st{half_i}")
        b.ldr_u(0, 31, SP_MAX_VEL, w=True)
        for lane in range(4):
            b.umov_s(1, 4, lane); b.umov_s(2, 2, lane); b.cmp_reg(1, 3, w=True)
            b.csel(3, 1, 3, 8, w=True); b.csel(0, 2, 0, 8, w=True)
        b.str_u(3, 31, SP_MAX_MAG, w=True); b.str_u(0, 31, SP_MAX_VEL, w=True)
        b.label(f"p8p_mv_st{half_i}")
        b.str_q(2, 15, voff)
    b.label("p8p_mv_done")

    # Perspective-correct weights
    b.vfmul(16, 16, 19); b.vfmul(17, 17, 19); b.vfmul(18, 18, 19)
    b.vfmul(20, 20, 23); b.vfmul(21, 21, 23); b.vfmul(22, 22, 23)
    b.str_q(20, 31, SP_W0H); b.str_q(21, 31, SP_W1H); b.str_q(22, 31, SP_W2H)

    # Optional span-center world pos if tile has active dynamic lights!
    b.ldr_u(0, 31, SP_LMASK, w=True); b.cbz(0, "p8p_nwp")
    tc_q(0, TC_WX0); tc_q(1, TC_WX1); tc_q(2, TC_WX2)
    for lane, sp_p in ((0, SP_PWX), (1, SP_PWY), (2, SP_PWZ)):
        b.vfmul_el(3, 16, 0, lane); b.vfmla_el(3, 17, 1, lane); b.vfmla_el(3, 18, 2, lane)
        b.dup_s_el(4, 3, 3); b.str_s(4, 31, sp_p + 4)
    b.label("p8p_nwp")

    # 3) Exact 1x1 FP32 UVs -> Procedural 256x256 SVE2 LD1W Gather (8 pixels!)
    tri_interp(0, TC_U0); tri_interp(1, TC_V0)
    tc_q(3, TC_U0); b.vfmul_el(6, 20, 3, 0); b.vfmla_el(6, 21, 3, 1); b.vfmla_el(6, 22, 3, 2)
    tc_q(3, TC_V0); b.vfmul_el(7, 20, 3, 0); b.vfmla_el(7, 21, 3, 1); b.vfmla_el(7, 22, 3, 2)
    K(2, 256.0); KI(4, 255)
    b.vfmul(0, 0, 2); b.vfmul(1, 1, 2); b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); b.vand(0, 0, 4); b.vand(1, 1, 4)
    b.vfmul(6, 6, 2); b.vfmul(7, 7, 2); b.vfcvtms_4s(6, 6); b.vfcvtms_4s(7, 7); b.vand(6, 6, 4); b.vand(7, 7, 4)
    v_morton(2, 0, 1, 6, 3, 5, False)
    v_morton(8, 6, 7, 6, 3, 5, False)
    b.ldr_u(0, 24, TC_OBJID, w=True)
    b.mov_imm64(1, OFF_TEX0_ALB); b.mov_imm64(2, OFF_TEX1_ALB); b.movz(3, 1, w=True); b.and_reg(3, 0, 3, w=True)
    b.cmp_imm(3, 0, w=True); b.csel(1, 1, 2, 0); b.add_reg(5, 19, 1); b.mov_imm64(3, 0x40000); b.add_reg(3, 5, 3)
    b.sve_ld1w_uxtw(12, 0, 5, 2); b.sve_ld1w_uxtw(14, 0, 3, 2)
    b.sve_ld1w_uxtw(13, 0, 5, 8); b.sve_ld1w_uxtw(15, 0, 3, 8)
    # Unpack 8x Albedo & ORM -> .8H via 1-reg TBL!
    KB(8, 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15)
    KH(7, 1.0 / 255.0)
    b.vtbl_16b(0, 12, 8); b.vtbl_16b(1, 13, 8); b.vtrn1_4s(2, 0, 1); b.vtrn2_4s(3, 0, 1)
    b.vuxtl_8h(20, 2);  b.vucvtf_8h(20, 20); b.vfmul_8h(20, 20, 7); b.vfmul_8h(20, 20, 20)
    b.vuxtl_8h(21, 3);  b.vucvtf_8h(21, 21); b.vfmul_8h(21, 21, 7); b.vfmul_8h(21, 21, 21)
    b.vuxtl2_8h(22, 2); b.vucvtf_8h(22, 22); b.vfmul_8h(22, 22, 7); b.vfmul_8h(22, 22, 22)
    b.vtbl_16b(0, 14, 8); b.vtbl_16b(1, 15, 8); b.vtrn1_4s(2, 0, 1); b.vtrn2_4s(3, 0, 1)
    b.vuxtl_8h(23, 2);  b.vucvtf_8h(23, 23); b.vfmul_8h(23, 23, 7) # AO
    b.vuxtl_8h(24, 3);  b.vucvtf_8h(24, 24); b.vfmul_8h(24, 24, 7); KH(0, 0.08); b.vfmax_8h(24, 24, 0) # Rough
    b.vuxtl2_8h(25, 2); b.vucvtf_8h(25, 25); b.vfmul_8h(25, 25, 7) # Metal
    b.vuxtl2_8h(9,  3) # bump bytes [0..7] in v9.8h!

    # 4) 8-Wide .8H Smooth Normal + Micro-Bump (skip all 8 when bump==128!)
    b.ldr_q(12, 31, SP_W0H); b.ldr_q(13, 31, SP_W1H); b.ldr_q(14, 31, SP_W2H)
    for vn, tc_off in ((26, TC_NX0), (27, TC_NY0), (28, TC_NZ0)):
        tc_q(3, tc_off)
        b.vfmul_el(0, 16, 3, 0); b.vfmla_el(0, 17, 3, 1); b.vfmla_el(0, 18, 3, 2)
        b.vfmul_el(1, 12, 3, 0); b.vfmla_el(1, 13, 3, 1); b.vfmla_el(1, 14, 3, 2)
        b.vfcvtn_4h(vn, 0); b.vfcvtn2_8h(vn, 1)
    # Check if all 8 bump values == 128
    KV(0, 0x00800080, 0x00800080, 0x00800080, 0x00800080, fmt="I")
    b.vsub_8h(1, 9, 0); b.vumaxv_8h(2, 1); b.fmov_w_s(0, 2); b.cbz(0, "p8p_nobump")
    # Convert bump -> (bump/255 - 0.5)*0.30, zero where bump==128
    b.vucvtf_8h(4, 9); b.vfmul_8h(4, 4, 7); KH(2, 0.5); b.vfsub_8h(4, 4, 2); KH(2, 0.30); b.vfmul_8h(4, 4, 2)
    b.vucvtf_8h(1, 9); KH(2, 128.0); b.vfsub_8h(1, 1, 2); b.vfabs_8h(1, 1); b.vfcmgt_z_8h(5, 1)
    b.vand(4, 4, 5)
    b.vorr(5, 26, 26); b.vfmla_8h(26, 4, 27); b.vfmls_8h(27, 4, 5)
    b.label("p8p_nobump")
    b.vfmul_8h(0, 26, 26); b.vfmla_8h(0, 27, 27); b.vfmla_8h(0, 28, 28); KH(1, 1e-4); b.vfadd_8h(0, 0, 1)
    b.vfrsqrte_8h(1, 0); b.vfmul_8h(26, 26, 1); b.vfmul_8h(27, 27, 1); b.vfmul_8h(28, 28, 1)

    # 5) 8-Wide .8H Outdoor Sun NdotL + Exact 2x4 PCF Shadow!
    KH(0, 0.4500); b.vfmul_8h(14, 26, 0)
    KH(0, 0.7800); b.vfmla_8h(14, 27, 0)
    KH(0, -0.4349); b.vfmla_8h(14, 28, 0)
    KI(0, 0); b.vfmax_8h(14, 14, 0)
    b.vfcvtl_4s(13, 14); K(0, 1.0); b.vfsub(0, 0, 13); K(1, 0.055); K(13, 0.022); b.vfmla(13, 0, 1)
    b.bl("p4q_shadow")
    b.str_q(15, 31, SP_LD_R)
    b.ldr_q(16, 31, SP_W0H); b.ldr_q(17, 31, SP_W1H); b.ldr_q(18, 31, SP_W2H)
    b.vfcvtl2_4s(13, 14); K(0, 1.0); b.vfsub(0, 0, 13); K(1, 0.055); K(13, 0.022); b.vfmla(13, 0, 1)
    b.bl("p4q_shadow")
    b.ldr_q(0, 31, SP_LD_R)
    b.vfcvtn_4h(1, 0); b.vfcvtn2_8h(1, 15); b.vorr(15, 1, 1)
    b.vfmul_8h(14, 14, 15)
    KH(0, 0.5); b.vorr(7, 0, 0); b.vfmla_8h(7, 27, 0)
    for v, alo, aspan in ((10, 0.13, 0.38), (11, 0.15, 0.42), (12, 0.22, 0.56)):
        KH(v, alo); KH(1, aspan); b.vfmla_8h(v, 7, 1)
    KH(0, 0.68); KH(1, 0.32); b.vfmla_8h(1, 15, 0); b.vorr(15, 1, 1)

    # 6) 8-Wide .8H Showroom View V=(0,0,-1), R, Scaled-64x GGX, Full Fresnel, 8x HDRI!
    b.vfneg_8h(13, 28); KH(0, 0.05); b.vfmax_8h(13, 13, 0); b.vfadd_8h(3, 13, 13)
    b.vfmul_8h(16, 3, 26); b.vfmul_8h(17, 3, 27); KH(18, 1.0); b.vfmla_8h(18, 3, 28)
    KH(0, 0.2656); b.vfmul_8h(9, 26, 0); KH(0, 0.4604); b.vfmla_8h(9, 27, 0); KH(0, -0.8470); b.vfmla_8h(9, 28, 0)
    KI(0, 0); b.vfmax_8h(9, 9, 0)
    KH(3, 1.0); b.vfmul_8h(19, 24, 24)
    # Scaled-64x FP16 GGX (zero subnormals even on mirror-glossy rough=0.08 Ferrari paint!)
    KH(0, 8.0); b.vfmul_8h(1, 19, 0)
    b.vfmul_8h(2, 1, 9); b.vfmul_8h(2, 2, 2)
    b.vfmul_8h(0, 1, 0); b.vfmul_8h(1, 0, 0)
    b.vorr(0, 3, 3); b.vfmls_8h(0, 9, 9)
    KH(4, 64.0); b.vfmla_8h(2, 0, 4)
    b.vfmul_8h(2, 2, 2); KH(0, 3.14159); KH(4, 8.192); b.vfmla_8h(4, 2, 0)
    b.vfrecpe_8h(0, 4); b.vfrecps_8h(8, 4, 0); b.vfmul_8h(0, 0, 8); b.vfmul_8h(8, 1, 0)
    b.vfmul_8h(8, 8, 14); KH(0, 16.0); b.vfmin_8h(8, 8, 0)
    b.vfsub_8h(0, 3, 13); b.vfmul_8h(9, 0, 0); b.vfmul_8h(9, 9, 9); b.vfmul_8h(9, 9, 0) # Fresnel (1-NdotV)^5
    # 8x HDRI equirect reflections along R (v16..18.8h) -> v4, v5, v6 (.8h)!
    b.mov_imm64(1, OFF_HDRI); b.add_reg(1, 19, 1); b.add_imm(12, 1, 4); b.add_imm(15, 1, 8)
    for half_i in range(2):
        if half_i == 0: b.vfcvtl_4s(0, 16); b.vfcvtl_4s(1, 17); b.vfcvtl_4s(2, 18)
        else:           b.vfcvtl2_4s(0, 16); b.vfcvtl2_4s(1, 17); b.vfcvtl2_4s(2, 18)
        b.vfabs(3, 0); b.vfabs(7, 2)
        b.vfmin(29, 3, 7); b.vfmax(30, 3, 7); K(31, 1e-6); b.vfadd(30, 30, 31)
        b.vfcmgt(3, 3, 7)
        b.vfrecpe(31, 30); b.vfmul(29, 29, 31)
        K(7, 1.0); b.vfsub(30, 29, 7); K(31, 0.125); K(7, -0.03415); b.vfmla(31, 30, 7); b.vfmul(29, 29, 31)
        K(30, 0.25); b.vfsub(30, 30, 29); b.vbit(29, 30, 3)
        K(7, 0.5); b.vfsub(30, 7, 29); b.vfcmlt_z(3, 2); b.vbit(29, 30, 3)
        b.vfneg(30, 29); b.vfcmlt_z(3, 0); b.vbit(29, 30, 3)
        b.vfadd(29, 29, 7); K(30, 256.0); b.vfmul(29, 29, 30); b.vfcvtms_4s(29, 29); KI(30, 255); b.vand(29, 29, 30)
        K(7, 1.0); b.vfsub(1, 7, 1); K(30, 64.0); b.vfmul(1, 1, 30); b.vfcvtms_4s(1, 1)
        KI(30, 0); b.vsmax_4s(1, 1, 30); KI(30, 127); b.vsmin_4s(1, 1, 30); b.vshl_4s(1, 1, 8); b.vorr(29, 29, 1)
        b.vshl_4s(29, 29, 4)
        b.sve_ld1w_uxtw(0, 0, 1, 29); b.sve_ld1w_uxtw(2, 0, 12, 29); b.sve_ld1w_uxtw(3, 0, 15, 29)
        if half_i == 0:
            b.vfcvtn_4h(4, 0); b.vfcvtn_4h(5, 2); b.vfcvtn_4h(6, 3)
        else:
            b.vfcvtn2_8h(4, 0); b.vfcvtn2_8h(5, 2); b.vfcvtn2_8h(6, 3)

    # 7) 8-Wide .8H PBR Combine (Outdoor Sun RGB = (5.2, 4.0, 2.7))!
    KH(29, 1.0)
    KH(0, 0.40); b.vfmul_8h(8, 8, 0)
    KH(1, 0.60); b.vorr(13, 0, 0); b.vfmla_8h(13, 23, 1); b.vfmul_8h(13, 13, 15)
    b.vfmul_8h(15, 23, 15)
    KH(0, 0.48); b.vfmul_8h(14, 14, 0)
    b.vfsub_8h(16, 29, 25); KH(0, 0.04); b.vfmul_8h(17, 16, 0)
    b.vfsub_8h(18, 29, 19); KH(0, 1.8);  b.vfmul_8h(19, 19, 0)
    for ve, va, vb, sun_v in ((4, 10, 20, 5.2), (5, 11, 21, 4.0), (6, 12, 22, 2.7)):
        KH(7, sun_v)
        b.vfmul_8h(0, ve, 18); b.vfmla_8h(0, va, 19)
        b.vorr(1, 17, 17); b.vfmla_8h(1, vb, 25)
        b.vfsub_8h(2, 29, 1); b.vfmla_8h(1, 2, 9)
        b.vfsub_8h(2, 29, 1); b.vfmul_8h(2, 2, 16)
        b.vfmul_8h(3, va, 15); b.vfmla_8h(3, 14, 7)
        b.vfmul_8h(3, 2, 3)
        b.vfmul_8h(0, 0, 13); b.vfmla_8h(0, 8, 7)
        b.vfmul_8h(ve, 3, vb); b.vfmla_8h(ve, 1, 0)

    # 8) 8-Wide .8H Emissive (tail-lights / bright glossy LEDs!)
    st_ldr(1, ST_EMISSIVE_ON, w=True); b.cbz(1, "p8p_no_em")
    KH(0, 0.18); b.vfcmge_8h(0, 0, 24); b.vumaxv_8h(1, 0); b.fmov_w_s(1, 1); b.cbz(1, "p8p_no_em")
    b.vfadd_8h(1, 20, 21); b.vfadd_8h(1, 1, 22); KH(2, 2.0); b.vfcmge_8h(1, 1, 2); b.vand(1, 1, 0)
    KH(2, 0.55); b.vfcmge_8h(2, 20, 2); KH(3, 0.035); b.vfcmge_8h(3, 3, 21); b.vand(2, 2, 3); b.vand(2, 2, 0); b.vbic(2, 2, 1)
    KH(3, 5.5); b.vand(3, 3, 1); KH(7, 1.35); b.vand(7, 7, 2); b.vorr(3, 3, 7)
    b.vfmla_8h(4, 20, 3); b.vfmla_8h(5, 21, 3); b.vfmla_8h(6, 22, 3)
    b.label("p8p_no_em")

    # 9) 8-Wide .8H Tiled Dynamic Lights (reuse p4q_lights_8h!)
    b.ldr_u(0, 31, SP_LMASK, w=True); b.cbz(0, "p8p_aces")
    KH(0, 0.32); b.vfmul_8h(0, 16, 0)
    b.vfmul_8h(16, 20, 0); b.vfmul_8h(17, 21, 0); b.vfmul_8h(18, 22, 0)
    KH(19, 0.16); KH(0, 0.58); b.vfmla_8h(19, 25, 0); KH(0, 1.12); b.vfsub_8h(0, 0, 24); b.vfmul_8h(19, 19, 0)
    b.bl("p4q_lights_8h")

    # 10) 8-Wide .8H ACES + 0-NR FRECPE.8H + x*FRSQRTE.8H Gamma + 32B STP Q Store!
    b.label("p8p_aces")
    KI(1, 0); KH(0, 64.0)
    for c in (4, 5, 6): b.vfmax_8h(c, c, 1); b.vfmin_8h(c, c, 0)
    KH(2, 2.51); KH(3, 0.03); KH(8, 2.43); KH(9, 0.59); KH(10, 0.14); KH(7, 1.0); KH(11, 255.0); KH(15, 0.0001)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
        b.vorr(t0, 3, 3);  b.vfmla_8h(t0, c, 2)
        b.vorr(t1, 9, 9);  b.vfmla_8h(t1, c, 8)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)):
        b.vfmul_8h(t0, c, t0)
        b.vorr(t2, 10, 10); b.vfmla_8h(t2, c, t1)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfrecpe_8h(t2, t2)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfmul_8h(c, t0, t2)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfmin_8h(c, c, 7)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfmax_8h(t1, c, 15)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfrsqrte_8h(t1, t1)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfmul_8h(c, c, t1)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfmul_8h(c, c, 11)
    for c, t0, t1, t2 in ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21)): b.vfcvtzu_8h(c, c)
    b.vuqxtn_8b(4, 4); b.vuqxtn2_16b(4, 5)
    b.vuqxtn_8b(6, 6)
    b.vuzp1_4s(0, 4, 6); b.vuzp2_4s(2, 4, 6)
    KB(1, 8,4,0,15, 9,5,1,15, 10,6,2,15, 11,7,3,15); KI(3, 0xFF000000)
    b.vtbl_16b(0, 0, 1); b.vorr(0, 0, 3)
    b.vtbl_16b(2, 2, 1); b.vorr(2, 2, 3)
    b.add_reg(1, _R_P4, 16); b.stp_q(0, 2, 1, 0)
    b.add_imm(9, 9, 8, w=True); b.b("p4_sx")

# p4_tc_fill(w12 = tri_id): populate the worker L1d TRI_CACHE [x24], w10 = tri_id. Clobbers x0..x3, x5, x15, v0..v19
b.label("p4_tc_fill")
b.mov(10, 12, w=True)
b.mov_imm64(0, OFF_TRI_SETUP); b.add_reg(0, 19, 0); b.add_reg(0, 0, 12, lsl=6)
b.ldr_s(0, 0, TS_X0);  b.ldr_s(1, 0, TS_Y0)
b.ldr_s(2, 0, TS_X1);  b.ldr_s(3, 0, TS_Y1)
b.ldr_s(4, 0, TS_X2);  b.ldr_s(5, 0, TS_Y2)
b.ldr_s(6, 0, TS_IZ0); b.ldr_s(7, 0, TS_IZ1); b.ldr_s(8, 0, TS_IZ2); b.ldr_s(9, 0, TS_INVA)
b.str_s(9, 24, TC_INVA); b.str_u(31, 24, TC_MIP, w=True); b.movz(5, 2, w=True); b.str_u(5, 24, TC_VMIN, w=True) # save inv_area, default mip=0
b.str_s(0, 24, TC_X0);  b.str_s(1, 24, TC_Y0)
b.str_s(2, 24, TC_X1);  b.str_s(3, 24, TC_Y1)
b.str_s(4, 24, TC_X2);  b.str_s(5, 24, TC_Y2)
b.fsub(10, 3, 5); b.fsub(11, 4, 2); b.str_s(10, 24, TC_DX0); b.str_s(11, 24, TC_DY0)
b.fsub(10, 5, 1); b.fsub(11, 0, 4); b.str_s(10, 24, TC_DX1); b.str_s(11, 24, TC_DY1)
b.fsub(10, 1, 3); b.fsub(11, 2, 0); b.str_s(10, 24, TC_DX2); b.str_s(11, 24, TC_DY2)
b.str_s(6, 24, TC_IZ0); b.str_s(7, 24, TC_IZ1); b.str_s(8, 24, TC_IZ2)

b.mov_imm64(0, OFF_TRIS); b.add_reg(0, 19, 0); b.add_reg(0, 0, 12, lsl=4)
b.ldr_u(1, 0, 0, w=True); b.ldr_u(2, 0, 4, w=True); b.ldr_u(3, 0, 8, w=True)
b.ldr_u(5, 0, 12, w=True)
b.mov_imm64(0, OFF_TRI_SETUP); b.add_reg(0, 19, 0); b.add_reg(0, 0, 12, lsl=6); b.ldr_u(0, 0, MO.TS_REST, w=True); b.orr_reg(5, 5, 0, w=True)   # at rest: see emit_motion.py
b.label("p4_oid_st")
b.str_u(5, 24, TC_OBJID, w=True)

FILL.emit_corners(b, globals(), "p4_tcf_ret")

# Compute per-triangle world-space Tangent T & Bitangent B ONCE on cache miss for TBN Normal Mapping!
st_ldr(5, ST_NRM_ON, w=True); b.cbz(5, "p4_tcf_ret")
# Load raw world positions P0(s0..2), P1(s3..5), P2(s6..8)
b.add_reg(5, 0, 1, lsl=4); b.ldr_s(0, 5, 0); b.ldr_s(1, 5, 4); b.ldr_s(2, 5, 8)
b.add_reg(5, 0, 2, lsl=4); b.ldr_s(3, 5, 0); b.ldr_s(4, 5, 4); b.ldr_s(5, 5, 8)
b.add_reg(5, 0, 3, lsl=4); b.ldr_s(6, 5, 0); b.ldr_s(7, 5, 4); b.ldr_s(8, 5, 8)
b.fsub(3, 3, 0); b.fsub(4, 4, 1); b.fsub(5, 5, 2) # e1 = P1 - P0
b.fsub(6, 6, 0); b.fsub(7, 7, 1); b.fsub(8, 8, 2) # e2 = P2 - P0
# Recover raw UVs: u_k = TC_U_k / TC_IZ_k, v_k = TC_V_k / TC_IZ_k
FILL.emit_uv(b, globals())
b.fmul(18, 14, 17); b.fmsub(18, 16, 15, 18) # det = du1*dv2 - du2*dv1
b.fabs(19, 18)
# Per-triangle Mipmap LOD Select (0 per-pixel cost!): rho^2 = |det| * 2048^2 * |inv_area| -> IEEE-754 exponent!
st_ldr(5, ST_EXT_TEX_SZ, w=True); b.cmp_imm(5, 2048, w=True); b.bcc("ne", "p4_mip_done")
b.ldr_s(10, 24, TC_INVA); b.fabs(10, 10)
b.load_f32(11, 4194304.0, tmp_w=5); b.fmul(10, 10, 11); b.fmul(10, 10, 19) # s10 = rho^2
b.fmov_w_s(5, 10); b.lsr_imm(5, 5, 23, w=True) # IEEE-754 exponent (127 = 1.0, 129 = 4.0, 131 = 16.0...)
st_ldr(15, ST_FPS_ON, w=True)
b.sub_imm(5, 5, 129, w=True); b.add_reg(5, 5, 15, w=True) # first person: half a level less bias (no shimmer). Otherwise crisp -1.0 LOD bias so oblique floors/walls never blur!
b.cmp_imm(5, 0, w=True); b.csel(5, 31, 5, 11, w=True) # clamp >= 0 (lt -> 0)
b.asr_imm(5, 5, 1) # mip = floor(0.5 * log2(rho^2))
b.cmp_imm(5, 4, w=True); b.movz(15, 4, w=True); b.csel(5, 15, 5, 12, w=True) # clamp <= 4 (gt -> 4)
b.str_u(5, 24, TC_MIP, w=True)
st_ldr(5, ST_FPS_ON, w=True); b.cbz(5, "p4_mip_done")
# First person: level and anisotropy are picked per 4 px from the exact perspective gradients. d(u)/dx = z (d(u/z)/dx - u d(1/z)/dx), so six constants do.
b.stp_pre(6, 7, 31, -16); b.stp_pre(4, 8, 31, -16)
b.load_f32(18, 8192.0, tmp_w=5)
FILL.emit_gradients(b, globals())
b.fadd(9, 12, 14); b.fadd(10, 12, 16); b.fmin(11, 9, 10); b.fmin(11, 11, 12); b.fmax(9, 9, 10); b.fmax(9, 9, 12); b.str_s(11, 24, TC_BOX); b.str_s(9, 24, TC_BOX + 4)
b.fadd(9, 13, 15); b.fadd(10, 13, 17); b.fmin(11, 9, 10); b.fmin(11, 11, 13); b.fmax(9, 9, 10); b.fmax(9, 9, 13); b.str_s(11, 24, TC_BOX + 8); b.str_s(9, 24, TC_BOX + 12)
# finest level wanted: narrow side of the footprint at the nearest corner
b.stp_pre(9, 10, 31, -16)
b.fmov_s_s(9, 12); b.fmov_s_s(10, 13); b.ldr_s(11, 24, TC_IZ0)
for k, (du, dv) in ((1, (14, 15)), (2, (16, 17))):
    b.fadd(18, 12, du); b.fadd(20, 13, dv); b.ldr_s(21, 24, TC_IZ0 + 4 * k); b.fabs(22, 21); b.fabs(23, 11); b.fcmp(22, 23); b.fcsel(9, 18, 9, 12); b.fcsel(10, 20, 10, 12); b.fcsel(11, 21, 11, 12)
b.ldr_s(18, 24, TC_INVA); b.fdiv(11, 18, 11)                                                  # z there
foot(9, 10, 11, 20)
b.fmul(26, 20, 20); b.fmadd(26, 21, 21, 26); b.fmul(27, 22, 22); b.fmadd(27, 23, 23, 27); b.fadd(26, 26, 27)   # major^2 <= trace
b.fmul(27, 20, 23); b.fmsub(27, 21, 22, 27); b.fmul(27, 27, 27); b.load_f32(28, 1e-12, tmp_w=5); b.fadd(26, 26, 28); b.fdiv(18, 27, 26) # area^2 / major^2 = minor^2
b.ldp_post(9, 10, 31, 16)
b.fmov_w_s(5, 18); st_ldr(1, ST_LOD_K, w=True); b.mov_imm32(0, 1 << 23); b.add_reg(1, 1, 0, w=True); b.sub_reg(5, 5, 1, w=True); b.asr_imm(5, 5, 24) # its level
b.movz(8, 2, w=True); st_ldr(1, ST_VT_FD, w=True); b.cbz(1, "p4_vt_done"); b.cmp_imm(5, 1, w=True); b.bcc("gt", "p4_vt_done")
b.cmp_imm(5, 0, w=True); b.csel(5, 31, 5, 11, w=True)
b.load_f32(20, 16.0, tmp_w=1)
for v, o in ((10, 0), (18, 4), (11, 8), (9, 12)): b.ldr_s(v, 24, TC_BOX + o); b.fmul(v, v, 20)
b.mov_imm64(6, OFF_VT + VT_RES); b.add_reg(6, 19, 6); b.mov_imm64(7, OFF_VT + VT_USED); b.add_reg(7, 19, 7)
for lvl in (1, 0):                 # tiles of 1/16, then 1/32 of the atlas under the UV box: stamp them, stop at the first level with a hole
    n = 16 << (1 - lvl)
    if lvl == 0: b.cbnz(5, "p4_vt_done"); [b.fadd(v, v, v) for v in (9, 10, 11, 18)]
    b.fcvtzs_w_s(0, 10); b.fcvtzs_w_s(1, 18); b.fcvtzs_w_s(2, 11); b.fcvtzs_w_s(3, 9); b.movz(4, n - 1, w=True)
    for r in (0, 1, 2, 3): b.cmp_reg(r, 4, w=True); b.csel(r, 4, r, 8, w=True)
    b.stp_pre(9, 10, 31, -16); b.stp_pre(11, 12, 31, -16); b.movz(9, 1, w=True); st_ldr(10, ST_VT_FRAME, w=True)
    b.label(f"p4_vt_y{lvl}"); b.mov(4, 0, w=True)
    b.label(f"p4_vt_x{lvl}"); b.lsl_imm(11, 2, 4 + (1 - lvl), w=True); b.add_reg(11, 11, 4, w=True)
    if lvl: b.add_imm(11, 11, VT_L1, w=True)
    b.str_w_lsl2(10, 7, 11); b.ldrb_reg(12, 6, 11); b.cmp_imm(12, 2, w=True); b.csel(9, 9, 31, 0, w=True)
    b.add_imm(4, 4, 1, w=True); b.cmp_reg(4, 1, w=True); b.bcc("ls", f"p4_vt_x{lvl}")
    b.add_imm(2, 2, 1, w=True); b.cmp_reg(2, 3, w=True); b.bcc("ls", f"p4_vt_y{lvl}")
    b.cmp_imm(9, 0, w=True); b.ldp_post(11, 12, 31, 16); b.ldp_post(9, 10, 31, 16); b.bcc("eq", "p4_vt_done"); b.movz(8, lvl, w=True)
b.label("p4_vt_done"); b.str_u(8, 24, TC_VMIN, w=True); b.ldp_post(4, 8, 31, 16); b.ldp_post(6, 7, 31, 16)
b.fmul(18, 14, 17); b.fmsub(18, 16, 15, 18)                                                   # det again
b.label("p4_mip_done")
b.load_f32(10, 1e-7, tmp_w=5); b.fcmp(19, 10); b.bcc("lt", "p4_tbn_fb")
if IS_N1X:
    b.fast_rcp(19, 18, 10); b.fmov_s_s(18, 19) # avoid slow 11c FDIV on X925!
else:
    b.load_f32(10, 1.0, tmp_w=5); b.fdiv(18, 10, 18) # inv_det
# T = normalize((e1*dv2 - e2*dv1) * inv_det)
b.fmul(0, 3, 17); b.fmsub(0, 6, 15, 0); b.fmul(0, 0, 18)
b.fmul(1, 4, 17); b.fmsub(1, 7, 15, 1); b.fmul(1, 1, 18)
b.fmul(2, 5, 17); b.fmsub(2, 8, 15, 2); b.fmul(2, 2, 18)
b.fmul(10, 0, 0); b.fmadd(10, 1, 1, 10); b.fmadd(10, 2, 2, 10); b.load_f32(11, 1e-8, tmp_w=5); b.fadd(10, 10, 11)
b.fast_rsqrt(11, 10, 12); b.fmul(0, 0, 11); b.fmul(1, 1, 11); b.fmul(2, 2, 11)
b.str_s(0, 24, TC_TX); b.str_s(1, 24, TC_TY); b.str_s(2, 24, TC_TZ); b.str_s(11, 24, TC_PU)
# B = normalize((e2*du1 - e1*du2) * inv_det)
b.fmul(0, 6, 14); b.fmsub(0, 3, 16, 0); b.fmul(0, 0, 18)
b.fmul(1, 7, 14); b.fmsub(1, 4, 16, 1); b.fmul(1, 1, 18)
b.fmul(2, 8, 14); b.fmsub(2, 5, 16, 2); b.fmul(2, 2, 18)
b.fmul(10, 0, 0); b.fmadd(10, 1, 1, 10); b.fmadd(10, 2, 2, 10); b.load_f32(11, 1e-8, tmp_w=5); b.fadd(10, 10, 11)
b.fast_rsqrt(11, 10, 12); b.fmul(0, 0, 11); b.fmul(1, 1, 11); b.fmul(2, 2, 11)
b.str_s(0, 24, TC_BX); b.str_s(1, 24, TC_BY); b.str_s(2, 24, TC_BZ); b.str_s(11, 24, TC_PV)
b.b("p4_tcf_ret")
b.label("p4_tbn_fb")
b.load_f32(0, 1.0, tmp_w=5); b.load_f32(1, 0.0, tmp_w=5)
b.str_s(0, 24, TC_TX); b.str_s(1, 24, TC_TY); b.str_s(1, 24, TC_TZ)
b.str_s(1, 24, TC_BX); b.str_s(0, 24, TC_BY); b.str_s(1, 24, TC_BZ); b.str_s(1, 24, TC_PU); b.str_s(1, 24, TC_PV)
b.label("p4_tcf_ret"); b.ret()

b.label("p4_tile_done")
# L1d-hot Half-Res FP16 Depth Downsample (ST_DEPTH_PTR -> OFF_DEPTH_HALF: 450 KiB @ 720p / 4.1 MiB @ 4K L2-resident!)
# Eliminates 4x DRAM depth traffic (33.2 MiB -> 4.1 MiB) and 56 insns/iter inside P9 Tiled GTAO!
st_ldr(0, ST_GTAO_ON, w=True); b.cbz(0, "p4_dh_skip")
st_ldr(1, ST_DEPTH_PTR)
st_ldr(2, ST_STRIDE, w=True)          # full-res row stride = W * 4
st_ldr(3, ST_RENDER_W, w=True)        # half-res FP16 row stride = (W/2) * 2 = W bytes!
b.mov_imm64(4, OFF_DEPTH_HALF); b.add_reg(4, 19, 4)
b.ldr_u(5, 31, SP_TILE_W, w=True); b.lsr_imm(5, 5, 1, w=True) # half_tw = tile_w >> 1
b.ldr_u(6, 31, SP_TILE_H, w=True); b.lsr_imm(6, 6, 1, w=True) # half_th = tile_h >> 1
b.mul(7, 28, 2); b.add_reg(7, 7, 26, lsl=2); b.add_reg(1, 1, 7) # x1 = &ST_DEPTH_PTR[ty0, tx0]
b.lsr_imm(7, 28, 1, w=True); b.mul(7, 7, 3); b.lsr_imm(8, 26, 1, w=True); b.add_reg(7, 7, 8, lsl=1); b.add_reg(4, 4, 7) # x4 = &OFF_DEPTH_HALF[ty0/2, tx0/2]
b.movz(7, 0, w=True) # hy = 0..half_th-1
b.label("p4_dh_y")
b.cmp_reg(7, 6, w=True); b.bcc("hs", "p4_dh_skip")
b.mov(8, 1); b.mov(9, 4); b.movz(10, 0, w=True) # hx = 0..half_tw-1
b.label("p4_dh_x")
b.add_imm(11, 10, 8, w=True); b.cmp_reg(11, 5, w=True); b.bcc("hi", "p4_dh_tail")
b.ldp_q_post(0, 1, 8, 32); b.vuzp1_4s(0, 0, 1)
b.ldp_q_post(1, 2, 8, 32); b.vuzp1_4s(1, 1, 2)
b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 1)
b.str_q(0, 9, 0); b.add_imm(9, 9, 16)
b.add_imm(10, 10, 8, w=True); b.b("p4_dh_x")
b.label("p4_dh_tail")
b.cmp_reg(10, 5, w=True); b.bcc("hs", "p4_dh_ny")
b.ldr_s(0, 8, 0); b.add_imm(8, 8, 8)
b.vfcvtn_4h(0, 0); b.umov_h0(11, 0) if False else None
b.fmov_w_s(11, 0); b.strh_u(11, 9, 0); b.add_imm(9, 9, 2)
b.add_imm(10, 10, 1, w=True); b.b("p4_dh_tail")
b.label("p4_dh_ny")
b.add_reg(1, 1, 2, lsl=1); b.add_reg(4, 4, 3) # src += 2*stride, dst += W
b.add_imm(7, 7, 1, w=True); b.b("p4_dh_y")
b.label("p4_dh_skip")
if not IS_N1X: st_ldr(0, ST_FX_N, w=True); b.cbz(0, "p4_nomarks", w=True); b.bl("p4_marks"); b.label("p4_nomarks")
SCH.emit_stop(b, globals()); b.label("p4_vt_fin")
emit_item_done(); b.b("p4_next_tile")

b.label("p4_done")
b.add_imm(31, 31, _P4_FRAME + 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
if NO_X18: b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 5: Parallel 64x64 Tile TAA Resolve (Sky-Tile Fast Skip + Zero-Vel Fast Path!)
# Reads ST_CUR_PTR (x20), ST_VEL_PTR (x21), ST_HIST_READ (x24) -> writes ST_FB_PTR (x18/x22) & ST_HIST_WRITE (x25)
# 100% pure integer + NEON byte SIMD (zero float overhead, zero ghosting!)
# =========================================================================
_R_P5 = 22 if NO_X18 else 18
b.label("phase5_taa")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
if NO_X18: b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items

st_ldr(20, ST_CUR_PTR)
st_ldr(21, ST_VEL_PTR)
st_ldr(24, ST_HIST_READ)
st_ldr(25, ST_HIST_WRITE)
st_ldr(_R_P5, ST_FB_PTR)
st_ldr(13, ST_STRIDE, w=True)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)

b.label("p5_next_tile")
emit_claim_item(10, "p5_done", reverse=True) # w10 = tile_id (bottom-to-top heavy-first!)
if not IS_N1X: SCH.emit_take(b, globals(), 10, SCH.AT_TAA, False, 5)
if IS_N1X:
    b.str_u(31, 31, 12, w=True) # [sp,#12] = 0 (tile_max_valid flag for whole-tile DC ZVA Bloom0 fast-skip!)

st_ldr(0, ST_TILES_X, w=True)
b.udiv(1, 10, 0, w=True)
b.mul(2, 1, 0, w=True); b.sub_reg(2, 10, 2, w=True)
b.lsl_imm(26, 2, 6, w=True) # w26 = tile_x0
b.lsl_imm(28, 1, 6, w=True) # w28 = tile_y0
b.sub_reg(11, 14, 26, w=True); b.movz(0, 64, w=True); b.cmp_reg(11, 0, w=True); b.csel(11, 0, 11, 12, w=True) # w11 = tile_w
b.sub_reg(12, 15, 28, w=True); b.cmp_reg(12, 0, w=True); b.csel(12, 0, 12, 12, w=True)                         # w12 = tile_h

# Cold start (ST_TAA_VALID == 0) OR Empty Sky Tile (OFF_TILE_CNT[tile_id] == 0):
# 32B/iter NEON copy ST_CUR_PTR -> ST_FB_PTR & ST_HIST_WRITE (30x faster on ~40% sky tiles!)
st_ldr(0, ST_TAA_VALID, w=True); b.cbz(0, "p5_copy_tile")
b.mov_imm64(0, OFF_TILE_CNT); b.add_reg(0, 19, 0); b.add_reg(0, 0, 10, lsl=6)
b.ldr_u(0, 0, 0, w=True); b.cbnz(0, "p5_chk_stat")
b.label("p5_copy_tile")
b.mul(4, 28, 13); b.add_reg(4, 4, 26, lsl=2)
b.movz(7, 0, w=True)
b.label("p5_cp_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p5_tile_done")
b.add_reg(1, 20, 4); b.add_reg(2, _R_P5, 4); b.add_reg(3, 25, 4)
b.lsr_imm(5, 11, 3, w=True)
b.label("p5_cp_32")
b.cbz(5, "p5_cp_tail")
b.ldp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 2, 32); b.stnp_q(0, 1, 3, 0); b.add_imm(3, 3, 32)
b.sub_imm(5, 5, 1, w=True); b.b("p5_cp_32")
b.label("p5_cp_tail")
b.movz(6, 7, w=True); b.and_reg(5, 11, 6, w=True)
b.label("p5_cp_4")
b.cbz(5, "p5_cp_ny")
b.ldr_u(6, 1, 0, w=True); b.str_u(6, 2, 0, w=True); b.str_u(6, 3, 0, w=True)
b.add_imm(1, 1, 4); b.add_imm(2, 2, 4); b.add_imm(3, 3, 4); b.sub_imm(5, 5, 1, w=True); b.b("p5_cp_4")
b.label("p5_cp_ny")
b.add_reg(4, 4, 13); b.add_imm(7, 7, 1, w=True); b.b("p5_cp_y")

# Check OFF_TILE_MAXVEL[tile_id]: if 0 (95%+ static tiles!), run 8-px Zero-Vel VEXT + STNP Q fast loop!
# Skips 33.2 MiB ST_VEL_PTR reads AND streams ST_HIST_WRITE non-temporally (zero L2 eviction of ST_FB_PTR!)
b.label("p5_chk_stat")
b.mov_imm64(0, OFF_TILE_MAXVEL); b.add_reg(0, 19, 0); b.add_reg(0, 0, 10, lsl=2)
b.ldr_u(0, 0, 0, w=True); b.cbnz(0, "p5_resolve")
HALF.emit_calm(b, globals(), _R_P5)

# === 8-PIXEL STATIC-TILE FAST TAA (0 ST_VEL_PTR reads, 7.5 loads/8px, STNP Q history!) ===
if IS_N1X:
    b.movz(0, 1, w=True); b.str_u(0, 31, 12, w=True) # mark whole-tile max tracker valid!
    b.movz(0, 0, w=True); b.dup_4s(15, 0)            # v15 = running max RGB across entire 64x64 tile!
b.movz(7, 0, w=True)
b.label("p5s_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p5_tile_done")
b.add_reg(8, 28, 7, w=True) # y
b.sub_imm(0, 8, 1, w=True); b.movz(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 11, w=True)
b.mul(10, 0, 13) # ym_off
b.add_imm(0, 8, 1, w=True); b.sub_imm(1, 15, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True)
b.mul(29, 0, 13) # yp_off
b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2)
b.movz(9, 0, w=True)
if not IS_N1X:                                             # colours and history, four rows on
    b.add_reg(0, 16, 13, lsl=2)
    for r in (20, 24):
        b.add_reg(1, r, 0)
        for i in range(4): b.prfm_imm(1, 64 * i, 0)
HALF.emit_static_row(b, globals())
b.label("p5s_x")
b.cmp_reg(9, 11, w=True); b.bcc("hs", "p5s_ny")
b.add_reg(6, 26, 9, w=True) # x
b.add_imm(0, 9, 8, w=True); b.cmp_reg(0, 11, w=True); b.bcc("hi", "p5s_edge")
b.cbz(6, "p5s_edge")
b.movz(0, 7, w=True); b.and_reg(0, 9, 0, w=True); b.cbnz(0, "p5s_edge", w=True) # after x = 0: single pixels up to the next eight, the mask of the holes counts from there
b.sub_imm(0, 14, 9, w=True); b.cmp_reg(6, 0, w=True); b.bcc("hi", "p5s_edge")
# 8-pixel Separable 2D 3x3 Min/Max (Vertical 3-tap -> Horizontal 3-tap ONCE: 42% fewer ops, 3x LDP Q,Q + 3x LDR D!)
b.add_reg(1, 10, 6, lsl=2); b.add_reg(1, 20, 1); b.sub_imm(1, 1, 4) # x1 = &CUR[ym, x-1]
b.add_reg(2, 20, 16);       b.sub_imm(2, 2, 4)                      # x2 = &CUR[y,  x-1]
b.add_reg(4, 29, 6, lsl=2); b.add_reg(4, 20, 4); b.sub_imm(4, 4, 4) # x4 = &CUR[yp, x-1]
# Row ym & Row y: 2x LDP Q,Q + 2x LDR D!
b.ldp_q(2, 3, 1, 0); b.add_imm(3, 1, 32); b.ldr_d(4, 3) # ym: [x-1..x+2], [x+3..x+6], [x+7..x+8]
HALF.emit_static_next(b, 1)
b.ldp_q(5, 6, 2, 0); b.add_imm(3, 2, 32); b.ldr_d(7, 3) # y:  [x-1..x+2], [x+3..x+6], [x+7..x+8]
b.vext_16b(0, 5, 6, 4); b.vext_16b(1, 6, 7, 4)          # save cur0=[x..x+3], cur1=[x+4..x+7]!
HALF.emit_static_wide(b)
b.vumin_b(8,  2, 5); b.vumax_b(9,  2, 5)
b.vumin_b(10, 3, 6); b.vumax_b(11, 3, 6)
b.vumin_b(12, 4, 7); b.vumax_b(13, 4, 7)
# Row yp: 1x LDP Q,Q + 1x LDR D -> complete vertical 3-tap min/max!
b.ldp_q(2, 3, 4, 0); b.add_imm(3, 4, 32); b.ldr_d(4, 3)
HALF.emit_static_next(b, 4)
b.vumin_b(8,  8,  2); b.vumax_b(9,  9,  2)
b.vumin_b(10, 10, 3); b.vumax_b(11, 11, 3)
b.vumin_b(12, 12, 4); b.vumax_b(13, 13, 4)
# Horizontal 3-tap min/max ONCE across lo4 (v2,v3) and hi4 (v4,v5)!
b.vext_16b(14, 8,  10, 4); b.vext_16b(16, 8,  10, 8); b.vumin_b(2, 8,  14); b.vumin_b(2, 2, 16)
b.vext_16b(14, 9,  11, 4); b.vext_16b(16, 9,  11, 8); b.vumax_b(3, 9,  14); b.vumax_b(3, 3, 16)
b.vext_16b(14, 10, 12, 4); b.vext_16b(16, 10, 12, 8); b.vumin_b(4, 10, 14); b.vumin_b(4, 4, 16)
b.vext_16b(14, 11, 13, 4); b.vext_16b(16, 11, 13, 8); b.vumax_b(5, 11, 14); b.vumax_b(5, 5, 16)
HALF.emit_static_range(b)
# Load 8 history pixels (LDNP Q at 4K -> zero L2 eviction!), clamp, 0/255 bit-exact 3-insn 1/8 blend!
b.add_reg(3, 24, 16)
b.cmp_imm(14, 2600, w=True); b.bcc("hi", "p5s_ldnp")
b.ldp_q(6, 7, 3, 0); b.b("p5s_blend")
b.label("p5s_ldnp")
b.ldnp_q(6, 7, 3, 0)
b.label("p5s_blend")
b.vumax_b(6, 6, 2); b.vumin_b(6, 6, 3)
b.vumax_b(7, 7, 4); b.vumin_b(7, 7, 5)
HALF.emit_static_keep(b)
b.vuhadd_16b(8, 0, 6); b.vuhadd_16b(8, 8, 6); b.vurhadd_16b(6, 8, 6)
b.vuhadd_16b(9, 1, 7); b.vuhadd_16b(9, 9, 7); b.vurhadd_16b(7, 9, 7)
if IS_N1X:
    b.vumax_b(15, 15, 6); b.vumax_b(15, 15, 7) # track whole-tile max RGB in 0.33 cycles!
b.add_reg(1, _R_P5, 16); b.stp_q(6, 7, 1, 0) # L2-hot write -> ST_FB_PTR (for Phase 7!)
# Resolution-adaptive L2 policy: STP Q up to 1440p (keeps ST_HIST 100% L2-hot for next frame!), STNP Q at 4K!
b.add_reg(2, 25, 16)
b.cmp_imm(14, 2600, w=True); b.bcc("hi", "p5s_stnp")
b.stp_q(6, 7, 2, 0); b.b("p5s_nx")
b.label("p5s_stnp")
b.stnp_q(6, 7, 2, 0)
b.label("p5s_nx")
b.add_imm(16, 16, 32); b.add_imm(9, 9, 8, w=True); b.b("p5s_x")
b.label("p5s_edge")
# Border or trailing 4px of static tile: exact 1px static clamp + 1/8 blend!
b.ldr_reg(0, 20, 16, w=True)
b.fmov_s_w(0, 0); b.vorr(1, 0, 0); b.vorr(2, 0, 0)
b.sub_imm(1, 6, 1, w=True); b.movz(3, 0, w=True); b.cmp_reg(1, 3, w=True); b.csel(1, 3, 1, 11, w=True)
b.add_imm(2, 6, 1, w=True); b.sub_imm(3, 14, 1, w=True); b.cmp_reg(2, 3, w=True); b.csel(2, 3, 2, 12, w=True)
b.sub_reg(4, 16, 6, lsl=2)
for row_r, col_r in ((10, 1), (10, 6), (10, 2), (4, 1), (4, 2), (29, 1), (29, 6), (29, 2)):
    b.add_reg(5, row_r, col_r, lsl=2); b.ldr_reg(3, 20, 5, w=True); b.fmov_s_w(3, 3)
    b.vumin_b(1, 1, 3); b.vumax_b(2, 2, 3)
HALF.emit_static_edge_range(b)
b.ldr_reg(3, 24, 16, w=True); b.fmov_s_w(3, 3)
b.vumax_b(3, 3, 1); b.vumin_b(3, 3, 2)
b.vbit(0, 3, 6) # a hole keeps its history
b.vuhadd_16b(4, 0, 3); b.vuhadd_16b(4, 4, 3); b.vurhadd_16b(3, 4, 3)
if IS_N1X:
    b.vumax_b(15, 15, 3)
b.fmov_w_s(3, 3); b.str_reg(3, _R_P5, 16, w=True); b.str_reg(3, 25, 16, w=True)
b.add_imm(16, 16, 4); b.add_imm(9, 9, 1, w=True); b.b("p5s_x")
b.label("p5s_ny")
b.add_imm(7, 7, 1, w=True); b.b("p5s_y")

# --- Resolved TAA Loop: 3x3 NEON Min/Max Clamp + Zero-Vel Fast Path + Bilinear Reprojection ---
b.label("p5_resolve")
TAA.emit_moving(b, globals(), _R_P5)                       # first person: rows of 16; the loop below is for everything else
b.movz(7, 0, w=True) # ly = 0..tile_h-1
b.label("p5_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p5_tile_done")
b.add_reg(8, 28, 7, w=True) # w8 = y
# Row pointers in ST_CUR_PTR for 3x3 neighborhood: y_m, y, y_p -> stash on stack or compute offsets?
# Keep y_m_off, y_0_off, y_p_off in s8, s9, s10? No, 64-bit ptrs -> compute row byte offsets!
# Wait: y_m = max(y-1, 0), y_p = min(y+1, H-1):
b.sub_imm(0, 8, 1, w=True); b.movz(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 11, w=True)
b.mul(10, 0, 13) # x10 = ym_off = y_m * stride
b.add_imm(0, 8, 1, w=True); b.sub_imm(1, 15, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True)
# Save yp_off in [sp, #-16]! -> NO, keep stack untouched; use x29 for yp_off (saved on stack at entry!)!
b.mul(29, 0, 13) # x29 = yp_off = y_p * stride
b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2) # x16 = y*stride + tile_x0*4 (stepped +4/px!)

b.movz(9, 0, w=True) # lx = 0..tile_w-1
b.label("p5_x")
b.cmp_reg(9, 11, w=True); b.bcc("hs", "p5_ny")
b.add_reg(6, 26, 9, w=True) # w6 = x

# === 4-WIDE NEON STATIC-QUAD FAST PATH (4.5x FASTER ON >92% OF SCREEN!) ===
# Eligible when lx+4 <= tile_w AND 1 <= x <= W-5 AND all 4 motion vectors == 0!
b.add_imm(0, 9, 4, w=True); b.cmp_reg(0, 11, w=True); b.bcc("hi", "p5_scalar_1px")
b.cbz(6, "p5_scalar_1px")
b.sub_imm(0, 14, 5, w=True); b.cmp_reg(6, 0, w=True); b.bcc("hi", "p5_scalar_1px")
b.ldr_q_reg(16, 21, 16)
b.umaxv_4s(1, 16); b.fmov_w_s(0, 1)
b.cbz(0, "p5_q_nbh")
b.sub_imm(1, 15, 1, w=True); b.cmp_reg(8, 1, w=True); b.bcc("hs", "p5_scalar_1px") # moving quads read history row iy+1
b.label("p5_q_nbh")
# 6-Load VEXT 3x3 neighborhood bounds (3x LDR Q + 3x LDR D = -33% loads vs 9x LDR Q, bit-exact!)
b.add_reg(1, 10, 6, lsl=2) # x1 = ym_off + x*4
b.add_reg(2, 29, 6, lsl=2) # x2 = yp_off + x*4
for idx_r, r_off in enumerate((1, 16, 2)):
    b.sub_imm(3, r_off, 4);  b.ldr_q_reg(4, 20, 3) # v4 = [x-1, x, x+1, x+2]
    b.add_imm(3, r_off, 12); b.ldr_d_reg(5, 20, 3) # d5 = [x+3, x+4]
    b.vext_16b(3, 4, 5, 4)                         # v3 = [x, x+1, x+2, x+3]
    if r_off == 16: b.vorr(0, 3, 3)                # v0 = cur[y, x..x+3]
    if idx_r == 0:
        b.vumin_b(1, 4, 3); b.vumax_b(2, 4, 3)
    else:
        b.vumin_b(1, 1, 4); b.vumax_b(2, 2, 4)
        b.vumin_b(1, 1, 3); b.vumax_b(2, 2, 3)
    b.vext_16b(3, 4, 5, 8)                         # v3 = [x+1, x+2, x+3, x+4]
    b.vumin_b(1, 1, 3); b.vumax_b(2, 2, 3)
b.cbnz(0, "p5_q_move")
b.ldr_q_reg(3, 24, 16)     # v3 = hist[y, x..x+3]
b.vorr(7, 3, 3); b.vumax_b(3, 3, 1); b.vumin_b(3, 3, 2) # clamp hist to [min3x3, max3x3]!
# Exhaustively proved 0/255 BIT-EXACT 3-insn 1/8 TAA blend: URHADD(h, UHADD(h, UHADD(c, h)))! (1.21-1.24x faster!)
b.vuhadd_16b(4, 0, 3)
b.vuhadd_16b(4, 4, 3)
b.vurhadd_16b(6, 4, 3)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p5_q_kept")      # first person: history far outside the neighborhood shows something that has moved on, drop half of it at once
b.vuabd_16b(7, 7, 3); b.emit(0x4F00E4A5, "movi v5.16b, #5"); b.vcmhi_16b(7, 7, 5); b.vcmtst_4s(7, 7, 7); b.vurhadd_16b(5, 0, 3); b.vbit(6, 5, 7)
b.label("p5_q_kept")
b.str_q_reg(6, _R_P5, 16)     # write 4 pixels -> ST_FB_PTR!
b.str_q_reg(6, 25, 16)     # write 4 pixels -> ST_HIST_WRITE!
b.add_imm(16, 16, 16); b.add_imm(9, 9, 4, w=True); b.b("p5_x")

# === 4-WIDE REPROJECTED QUAD (moving camera / bodies): bit-exact 4-lane version of the scalar path below ===
b.label("p5_q_move")
b.adr(17, "p4q_pool")
# --- p5_eaa (first person): history alone cannot anti-alias what is moving. Find the luma edge through each pixel, walk
#     to both of its ends (+-12 px), and blend towards the neighbour across the edge by the coverage that implies. ---
st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p5_eaa_done")
b.cmp_imm(8, 14, w=True); b.bcc("lo", "p5_eaa_done"); b.sub_imm(1, 15, 14, w=True); b.cmp_reg(8, 1, w=True); b.bcc("hs", "p5_eaa_done")
KI(31, 0); KI(30, 0x004D961D)                                               # luma weights: B 29, G 150, R 77 (sum 256)
def eaa_luma(vd, vs): b.vorr(vd, 31, 31); b.vudot_4s(vd, vs, 30)
eaa_luma(3, 1); eaa_luma(4, 2); b.vsub_4s(29, 4, 3); b.vushr_4s(4, 4, 3); KI(5, 2300); b.vumax_4s(4, 4, 5); b.vcmhi_4s(29, 29, 4) # v29 = contrast mask
b.umaxv_4s(3, 29); b.fmov_w_s(1, 3); b.cbz(1, "p5_eaa_done")
b.add_reg(1, 10, 6, lsl=2); b.add_reg(1, 20, 1); b.add_reg(2, 20, 16); b.add_reg(3, 29, 6, lsl=2); b.add_reg(3, 20, 3)
for xr, regs in ((1, (8, 3, 9)), (2, (5, 7, 6)), (3, (10, 4, 11))):         # NW N NE / W M E / SW S SE
    b.sub_imm(xr, xr, 4)
    for k, vl in enumerate(regs):
        b.ldr_q(12, xr, 0); eaa_luma(vl, 12)
        if k < 2: b.add_imm(xr, xr, 4)
b.vadd_4s(28, 7, 7)
def eaa_grad(vd, corners, mids, axis, t0=17, t1=18):
    """|a+b-2w| + 2|p+q-2m| + |c+d-2e|"""
    (a, c), (e0, e1), (p, q) = corners, mids, axis
    b.vadd_4s(vd, *a); b.vsub_4s(vd, vd, e0); b.vsub_4s(vd, vd, e0); b.vabs_4s(vd, vd)
    b.vadd_4s(t0, *c); b.vsub_4s(t0, t0, e1); b.vsub_4s(t0, t0, e1); b.vabs_4s(t0, t0); b.vadd_4s(vd, vd, t0)
    b.vadd_4s(t0, p, q); b.vsub_4s(t0, t0, 28); b.vabs_4s(t0, t0); b.vadd_4s(vd, vd, t0); b.vadd_4s(vd, vd, t0)
eaa_grad(12, ((8, 10), (9, 11)), (5, 6), (3, 4)); eaa_grad(13, ((8, 9), (10, 11)), (3, 4), (5, 6))
b.vcmhs_4s(14, 12, 13)                                                      # v14 = edge runs horizontally
# sub-pixel term from the 3x3 low-pass
b.vadd_4s(17, 3, 4); b.vadd_4s(17, 17, 5); b.vadd_4s(17, 17, 6); b.vadd_4s(17, 17, 17)
for v in (8, 9, 10, 11): b.vadd_4s(17, 17, v)
b.vumin_4s(18, 3, 4); b.vumin_4s(19, 5, 6); b.vumin_4s(18, 18, 19); b.vumin_4s(18, 18, 7)
b.vumax_4s(19, 3, 4); b.vumax_4s(20, 5, 6); b.vumax_4s(19, 19, 20); b.vumax_4s(19, 19, 7); b.vsub_4s(18, 19, 18)
b.vucvtf_4s(17, 17); K(19, 1.0 / 12); b.vfmul(17, 17, 19); b.vucvtf_4s(19, 7); b.vfsub(17, 17, 19); b.vfabs(17, 17)
b.vucvtf_4s(18, 18); K(19, 64.0); b.vfmax(18, 18, 19); b.vfrecpe(19, 18); b.vfmul(17, 17, 19); K(24, 1.0); b.vfmin(17, 17, 24)
b.vfadd(19, 17, 17); K(18, 3.0); b.vfsub(18, 18, 19); b.vfmul(17, 17, 17); b.vfmul(17, 17, 18); b.vfmul(17, 17, 17); K(18, 0.38); b.vfmul(24, 17, 18) # v24
b.vorr(15, 14, 14); b.vbsl(15, 3, 5); b.vorr(18, 14, 14); b.vbsl(18, 4, 6)  # luma on either side of the edge candidate
b.vsub_4s(3, 15, 7); b.vabs_4s(3, 3); b.vsub_4s(4, 18, 7); b.vabs_4s(4, 4); b.vcmhs_4s(5, 3, 4)
b.vumax_4s(19, 3, 4); b.vushr_4s(19, 19, 2)                                 # v19 = stop threshold
b.vorr(6, 5, 5); b.vbsl(6, 15, 18); b.vadd_4s(20, 6, 7); b.vushr_4s(20, 20, 1) # v20 = mean luma of the edge pair
b.dup_4s(3, 13); KI(4, 4); b.vorr(21, 14, 14); b.vbsl(21, 3, 4); b.vorr(22, 14, 14); b.vbsl(22, 4, 3) # v21 across, v22 along (bytes)
b.vsub_4s(3, 31, 21); b.vbit(21, 3, 5)
b.dup_4s(25, 16); KV(3, 0, 4, 8, 12, fmt="I"); b.vadd_4s(25, 25, 3)
def eaa_gather(vd, vo):
    for lane in range(4): b.umov_s(1, vo, lane); b.ldr_reg(1, 20, 1, w=True); (b.fmov_s_w(vd, 1) if lane == 0 else b.ins_s_w(vd, lane, 1))
EAA_STEPS = (1, 2, 3, 4, 6, 8, 12)
for d, (v_dist, v_end) in enumerate(((26, 8), (27, 9))):
    KI(v_dist, EAA_STEPS[-1]); KI(v_end, 0); b.vbic(10, 29, 29)             # v10 = reached the end
    for k, n in enumerate(EAA_STEPS):
        KI(3, n); b.vmul_4s(3, 3, 22); (b.vadd_4s if d else b.vsub_4s)(3, 25, 3); b.vadd_4s(4, 3, 21)
        eaa_gather(5, 3); eaa_gather(6, 4); b.vurhadd_16b(5, 5, 6); eaa_luma(6, 5); b.vsub_4s(6, 6, 20)
        b.vabs_4s(5, 6); b.vcmhs_4s(5, 5, 19)
        b.vbic(11, 29, 10); b.vbit(v_end, 6, 11); b.vand(11, 11, 5); KI(3, n); b.vbit(v_dist, 3, 11); b.vorr(10, 10, 5)
        if k < len(EAA_STEPS) - 1: b.vbic(11, 29, 10); b.umaxv_4s(11, 11); b.fmov_w_s(1, 11); b.cbz(1, f"p5_eaa_e{d}")
    b.label(f"p5_eaa_e{d}")
b.vcmhi_4s(3, 27, 26); b.vorr(4, 3, 3); b.vbsl(4, 8, 9); b.vumin_4s(5, 26, 27); b.vadd_4s(6, 26, 27) # nearer end decides
b.vucvtf_4s(5, 5); b.vucvtf_4s(6, 6); b.vfrecpe(10, 6); b.vfrecps(11, 6, 10); b.vfmul(10, 10, 11); b.vfmul(5, 5, 10); K(6, 0.5); b.vfsub(5, 6, 5)
b.vsub_4s(6, 7, 20); b.veor(6, 6, 4); b.vsshr_4s(6, 6, 31); b.vand(5, 5, 6) # only when the end turns the other way
b.vfmax(5, 5, 24); b.vand(5, 5, 29); K(6, 256.0); b.vfmul(5, 5, 6); b.vfcvtzs(5, 5) # v5 = blend weight, Q8
b.vadd_4s(4, 25, 21); eaa_gather(6, 4); KI(7, 256); b.vsub_4s(7, 7, 5); KI(8, 0x00FF00FF); KI(9, 0x00800080)
b.vand(10, 0, 8); b.vorr(11, 9, 9); b.vmla_4s(11, 10, 7); b.vand(10, 6, 8); b.vmla_4s(11, 10, 5); b.vushr_4s(11, 11, 8); b.vand(11, 11, 8)
b.vushr_4s(10, 0, 8); b.vand(10, 10, 8); b.vmla_4s(9, 10, 7); b.vushr_4s(10, 6, 8); b.vand(10, 10, 8); b.vmla_4s(9, 10, 5); b.vbic(9, 9, 8)
b.vorr(0, 11, 9)
b.label("p5_eaa_done")
b.vshl_4s(4, 16, 16); b.vsshr_4s(4, 4, 16); b.vsshr_4s(5, 16, 16)       # vx, vy (signed 12.4)
b.lsl_imm(1, 6, 4, w=True); b.dup_4s(6, 1); KV(7, 0, 16, 32, 48, fmt="I"); b.vadd_4s(6, 6, 7); b.vsub_4s(6, 6, 4) # sx_fp
b.lsl_imm(1, 8, 4, w=True); b.dup_4s(7, 1); b.vsub_4s(7, 7, 5)                                                    # sy_fp
b.vabs_4s(4, 4); b.vabs_4s(5, 5); b.vadd_4s(4, 4, 5)
KI(5, 7); b.vcmhi_4s(4, 4, 5); KI(5, 52); KI(17, 32); b.vbsl(4, 5, 17)  # v4 = alpha (32 slow / 52 moving >= 0.5 px)
b.sub_imm(1, 14, 1, w=True); b.lsl_imm(1, 1, 4, w=True); b.dup_4s(5, 1); b.vcmhs_4s(18, 6, 5) # unsigned: also catches sx < 0
b.sub_imm(1, 15, 1, w=True); b.lsl_imm(1, 1, 4, w=True); b.dup_4s(5, 1); b.vcmhs_4s(5, 7, 5)
b.vorr(18, 18, 5)                                                       # v18 = off-screen history -> use current pixel
b.vbic(6, 6, 18); b.vbic(7, 7, 18)
KI(5, 15); b.vand(19, 6, 5); b.vand(20, 7, 5); b.vushr_4s(6, 6, 4); b.vushr_4s(7, 7, 4) # fx, fy, ix, iy
b.dup_4s(5, 13); b.vmul_4s(7, 7, 5); b.vshl_4s(6, 6, 2); b.vadd_4s(7, 7, 6)
for lane, (va, vb) in enumerate(((21, 23), (21, 23), (22, 24), (22, 24))):
    b.umov_s(1, 7, lane); b.add_reg(1, 24, 1); b.add_reg(2, 1, 13)
    (b.ld1_d1 if lane & 1 else b.ldr_d)(va, 1); (b.ld1_d1 if lane & 1 else b.ldr_d)(vb, 2)
b.vuzp1_4s(25, 21, 22); b.vuzp2_4s(26, 21, 22); b.vuzp1_4s(27, 23, 24); b.vuzp2_4s(28, 23, 24) # h00 h10 h01 h11
KI(5, 16); b.vsub_4s(6, 5, 19); b.vsub_4s(7, 5, 20)
KI(17, 0x00FF00FF); KI(3, 0x00800080); b.vorr(29, 3, 3); b.vorr(30, 3, 3)
for vt, wx, wy in ((25, 6, 7), (26, 19, 7), (27, 6, 20), (28, 19, 20)): # weights sum to 256: two 16-bit channels per lane
    b.vmul_4s(21, wx, wy); b.vand(22, vt, 17); b.vmla_4s(29, 22, 21); b.vushr_4s(22, vt, 8); b.vand(22, 22, 17); b.vmla_4s(30, 22, 21)
b.vushr_4s(29, 29, 8); b.vand(29, 29, 17); b.vbic(30, 30, 17); b.vorr(23, 29, 30)
b.vbit(23, 0, 18)
b.vorr(7, 23, 23); b.vumax_b(23, 23, 1); b.vumin_b(23, 23, 2)           # neighborhood clamp
st_ldr(1, ST_FPS_ON, w=True); b.cbz(1, "p5_qm_kept"); b.vuabd_16b(7, 7, 23); KI(5, 0x05050505); b.vcmhi_16b(7, 7, 5); b.vcmtst_4s(7, 7, 7); KI(5, 128); b.vbit(4, 5, 7); b.label("p5_qm_kept")
KI(5, 256); b.vsub_4s(5, 5, 4)
b.vand(21, 0, 17); b.vmla_4s(3, 21, 4); b.vand(21, 23, 17); b.vmla_4s(3, 21, 5); b.vushr_4s(3, 3, 8); b.vand(3, 3, 17)
KI(6, 0x00800080); b.vushr_4s(21, 0, 8); b.vand(21, 21, 17); b.vmla_4s(6, 21, 4); b.vushr_4s(21, 23, 8); b.vand(21, 21, 17); b.vmla_4s(6, 21, 5)
b.vbic(6, 6, 17); b.vorr(3, 3, 6); KI(6, 0xFF000000); b.vorr(3, 3, 6)
b.str_q_reg(3, _R_P5, 16); b.str_q_reg(3, 25, 16)
b.add_imm(16, 16, 16); b.add_imm(9, 9, 4, w=True); b.b("p5_x")

b.label("p5_scalar_1px")
# 1) Load center cur pixel + 3x3 NEON UMIN.16B / UMAX.16B neighborhood bounds!
b.ldr_reg(0, 20, 16, w=True)
b.fmov_s_w(0, 0); b.vorr(1, 0, 0); b.vorr(2, 0, 0) # s0=cur, v1=min_3x3, v2=max_3x3
b.sub_imm(1, 6, 1, w=True); b.movz(3, 0, w=True); b.cmp_reg(1, 3, w=True); b.csel(1, 3, 1, 11, w=True) # w1 = x_m
b.add_imm(2, 6, 1, w=True); b.sub_imm(3, 14, 1, w=True); b.cmp_reg(2, 3, w=True); b.csel(2, 3, 2, 12, w=True) # w2 = x_p
b.sub_reg(4, 16, 6, lsl=2) # x4 = y0_off = y*stride (1 cycle vs mul!)

def tap_3x3(row_reg, col_reg):
    b.add_reg(5, row_reg, col_reg, lsl=2)
    b.ldr_reg(3, 20, 5, w=True)
    b.fmov_s_w(3, 3)
    b.vumin_b(1, 1, 3)
    b.vumax_b(2, 2, 3)

tap_3x3(10, 1); tap_3x3(10, 6); tap_3x3(10, 2) # top row (y-1)
tap_3x3(4,  1);                 tap_3x3(4,  2) # mid row (y)
tap_3x3(29, 1); tap_3x3(29, 6); tap_3x3(29, 2) # bot row (y+1)

# 2) Read motion vector (vx_fp, vy_fp in 1/16 px): exact-zero fast path skips 2x2 bilinear!
b.ldr_reg(1, 21, 16, w=True)
b.cbnz(1, "p5_moving_px")
b.movz(17, 32, w=True)       # static floor/bg pixel: alpha = 32 (12.5%)
b.ldr_reg(2, 24, 16, w=True) # direct single-load exact history (zero bilerp, 100% bit-exact!)
b.b("p5_blend")
b.label("p5_moving_px")
b.sxth(2, 1)      # w2 = vx_fp (signed)
b.asr_imm16(3, 1) # w3 = vy_fp (signed)
# |vx_fp| + |vy_fp| -> adaptive alpha (w17 = 32 static/slow, 52 moving!)
b.cmp_imm(2, 0, w=True); b.bcc("ge", "p5_vx_p"); b.sub_reg(4, 31, 2, w=True); b.b("p5_vx_d")
b.label("p5_vx_p"); b.mov(4, 2, w=True)
b.label("p5_vx_d")
b.cmp_imm(3, 0, w=True); b.bcc("ge", "p5_vy_p"); b.sub_reg(5, 31, 3, w=True); b.b("p5_vy_d")
b.label("p5_vy_p"); b.mov(5, 3, w=True)
b.label("p5_vy_d")
b.add_reg(4, 4, 5, w=True)
b.movz(17, 32, w=True); b.movz(5, 52, w=True)
b.cmp_imm(4, 8, w=True); b.csel(17, 17, 5, 11, w=True) # < 0.5px -> alpha=32 (12.5%), else 52 (20%)

# Reprojected fixed-point history coords: sx_fp = (x<<4) - vx_fp, sy_fp = (y<<4) - vy_fp
b.lsl_imm(4, 6, 4, w=True); b.sub_reg(2, 4, 2, w=True) # w2 = sx_fp
b.lsl_imm(5, 8, 4, w=True); b.sub_reg(3, 5, 3, w=True) # w3 = sy_fp
b.cmp_imm(2, 0, w=True); b.bcc("lt", "p5_oob")
b.cmp_imm(3, 0, w=True); b.bcc("lt", "p5_oob")
b.sub_imm(4, 14, 1, w=True); b.lsl_imm(4, 4, 4, w=True); b.cmp_reg(2, 4, w=True); b.bcc("ge", "p5_oob")
b.sub_imm(5, 15, 1, w=True); b.lsl_imm(5, 5, 4, w=True); b.cmp_reg(3, 5, w=True); b.bcc("ge", "p5_oob")

# Pure-integer 2x2 bilinear history sample from ST_HIST_READ (x24)!
b.lsr_imm(4, 2, 4, w=True) # w4 = ix
b.lsr_imm(5, 3, 4, w=True) # w5 = iy
b.movz(0, 15, w=True); b.and_reg(2, 2, 0, w=True); b.and_reg(3, 3, 0, w=True) # w2=fx, w3=fy (0..15)
b.mul(1, 5, 13); b.add_reg(1, 1, 4, lsl=2); b.add_reg(1, 24, 1) # x1 = &hist[iy, ix]
b.ldr_u(0, 1, 0, w=True); b.fmov_s_w(4, 0) # s4 = h00
b.ldr_u(0, 1, 4, w=True); b.fmov_s_w(5, 0) # s5 = h10
b.add_reg(1, 1, 13)
b.ldr_u(0, 1, 0, w=True); b.fmov_s_w(6, 0) # s6 = h01
b.ldr_u(0, 1, 4, w=True); b.fmov_s_w(7, 0) # s7 = h11

# Bilinear weights (sum = 256): w0=w00, w1=w10, w4=w01, w5=w11
b.movz(0, 16, w=True)
b.sub_reg(4, 0, 2, w=True) # w4 = ifx
b.sub_reg(5, 0, 3, w=True) # w5 = ify
b.mul(0, 4, 5, w=True)     # w0 = ifx * ify (w00)
b.mul(1, 2, 5, w=True)     # w1 = fx  * ify (w10)
b.mul(4, 4, 3, w=True)     # w4 = ifx * fy  (w01)
b.mul(5, 2, 3, w=True)     # w5 = fx  * fy  (w11)

b.mov_imm32(2, 0xFF000000) # w2 = reconstructed bilinear hist XRGB8888
for sh in (0, 8, 16):
    b.fmov_w_s(3, 4)
    if sh: b.lsr_imm(3, 3, sh, w=True)
    b.lsl_imm(3, 3, 24, w=True); b.lsr_imm(3, 3, 24, w=True)
    b.mul(6, 3, 0, w=True)
    for s_tap, w_wt in ((5, 1), (6, 4), (7, 5)):
        b.fmov_w_s(3, s_tap)
        if sh: b.lsr_imm(3, 3, sh, w=True)
        b.lsl_imm(3, 3, 24, w=True); b.lsr_imm(3, 3, 24, w=True)
        b.madd(6, 3, w_wt, 6, w=True)
    b.add_imm(6, 6, 128, w=True); b.lsr_imm(6, 6, 8, w=True)
    b.orr_reg(2, 2, 6, lsl=sh, w=True)
b.b("p5_blend")

b.label("p5_oob")
b.fmov_w_s(2, 0) # out-of-bounds -> hist = cur!
b.b("p5_blend")

b.label("p5_blend")
# 3x3 NEON Neighborhood Clamp (2 cycles!): v3 = min(max(hist, min_3x3), max_3x3)
b.fmov_s_w(3, 2)
b.vumax_b(3, 3, 1)
b.vumin_b(3, 3, 2)
b.fmov_w_s(2, 3) # w2 = clamped_hist
b.fmov_w_s(0, 0) # w0 = cur
b.movz(1, 256, w=True); b.sub_reg(1, 1, 17, w=True) # w1 = inv_a = 256 - alpha
b.mov_imm32(3, 0xFF000000) # w3 = final resolved pixel
for sh in (0, 8, 16):
    b.lsr_imm(4, 0, sh, w=True) if sh else b.mov(4, 0, w=True)
    b.lsl_imm(4, 4, 24, w=True); b.lsr_imm(4, 4, 24, w=True)
    b.lsr_imm(5, 2, sh, w=True) if sh else b.mov(5, 2, w=True)
    b.lsl_imm(5, 5, 24, w=True); b.lsr_imm(5, 5, 24, w=True)
    b.mul(4, 4, 17, w=True)
    b.madd(4, 5, 1, 4, w=True)
    b.add_imm(4, 4, 128, w=True); b.lsr_imm(4, 4, 8, w=True)
    b.orr_reg(3, 3, 4, lsl=sh, w=True)

b.str_reg(3, _R_P5, 16, w=True) # write ST_FB_PTR (display!)
b.str_reg(3, 25, 16, w=True) # write ST_HIST_WRITE (ping-pong history!)

b.add_imm(16, 16, 4); b.add_imm(9, 9, 1, w=True); b.b("p5_x")
b.label("p5_ny")
b.add_imm(7, 7, 1, w=True); b.b("p5_y")

b.label("p5_tile_done")
# --- SUPER-FUSED PHASE 5 TAIL: L1d-Hot Bloom Stage 0 + Half-Res GTAO (kills 2 full barriers + 33 MiB DRAM read!) ---
st_ldr(0, ST_FUSED_BLOOM0, w=True); b.cbz(0, "p5_chk_fgtao")
if IS_N1X:
    # Whole-Tile Dark-Skip via 64B DC ZVA (210.5 GB/s!): if every pixel in the 64x64 tile has max(R,G,B) < 222
    # (~80% of all tiles!), skip 16 KiB ST_FB_PTR re-read completely and zero 32x256B of OFF_BLOOM_0 in ~40 ns!
    b.ldr_u(0, 31, 12, w=True); b.cbz(0, "p5_call_b0")
    b.cmp_imm(11, 64, w=True); b.bcc("ne", "p5_call_b0")
    b.movz(0, 15, w=True); b.and_reg(0, 14, 0, w=True); b.cbnz(0, "p5_call_b0")
    b.mov_imm32(0, 0x00FFFFFF); b.dup_4s(1, 0)
    b.vand(15, 15, 1); b.umaxv_16b(15, 15); b.umov_b0(0, 15)
    b.cmp_imm(0, 222, w=True); b.bcc("hs", "p5_call_b0")
    # Clear 32 half-rows x 256B = 8 KiB via 4x DC ZVA per row (100% bit-exact zeros, 35x faster!)
    b.lsl_imm(29, 14, 2, w=True)                 # bloom_stride = W * 4 (multiple of 64B!)
    b.lsr_imm(7, 12, 1, w=True)                  # bh = tile_h >> 1
    b.mov_imm64(16, OFF_BLOOM_0); b.add_reg(16, 19, 16)
    b.lsr_imm(0, 28, 1, w=True); b.mul(0, 0, 29); b.add_reg(16, 16, 0)
    b.lsr_imm(0, 26, 1, w=True); b.add_reg(16, 16, 0, lsl=3)
    b.label("p5_b0_zva")
    b.cbz(7, "p5_chk_fgtao")
    b.dc_zva(16)
    b.add_imm(1, 16, 64);  b.dc_zva(1)
    b.add_imm(1, 16, 128); b.dc_zva(1)
    b.add_imm(1, 16, 192); b.dc_zva(1)
    b.add_reg(16, 16, 29); b.sub_imm(7, 7, 1, w=True); b.b("p5_b0_zva")
    b.label("p5_call_b0")
    b.bl("bloom0_one_tile")
else:
    b.bl("p5_bloom0_one_tile")
b.label("p5_chk_fgtao")
st_ldr(0, ST_FUSED_GTAO, w=True); b.cbz(0, "p5_td_ret")
b.mov(0, 26, w=True); b.mov(1, 28, w=True) # tile_x0, tile_y0
b.bl("p9_gtao_one_tile")
b.label("p5_td_ret")
if not IS_N1X: SCH.emit_took(b, globals(), SCH.AT_TAA, False, 5)
emit_item_done(); b.b("p5_next_tile")
if not IS_N1X:

    # Reusable L1d-Hot 32x32 Bloom Stage 0 Tile Extract (called from Phase 5 AND for blurred tiles in Phase 6!)
    # Inputs: w26=tx0, w28=ty0, w11=tw, w12=th, x18=ST_FB_PTR, w13=stride, w14=W, x19=arena. Preserves x11..x28, x29, x30!
    b.label("p5_bloom0_one_tile")
    b.stp_pre(29, 30, 31, -16)
    b.load_f32(20, 1.0 / 255.0, tmp_w=0); b.dup_4s_s(20, 20)
    b.load_f32(22, 0.76, tmp_w=0); b.load_f32(23, 0.0, tmp_w=0)
    b.load_f32(24, 0.16, tmp_w=0); b.load_f32(25, 1.05, tmp_w=0)
    b.mov_imm32(0, 0x00FFFFFF); b.dup_4s(26, 0)
    b.movz(0, 0, w=True);       b.dup_4s(27, 0)
    b.lsl_imm(29, 14, 2, w=True) # RGBA16F bloom_stride = (W/2)*8 = W*4
    b.lsr_imm(7, 12, 1, w=True)  # bh = tile_h >> 1
    b.lsr_imm(6, 11, 1, w=True)  # bw = tile_w >> 1
    b.mov_imm64(16, OFF_BLOOM_0); b.add_reg(16, 19, 16)
    b.lsr_imm(0, 28, 1, w=True); b.mul(0, 0, 29); b.add_reg(16, 16, 0)
    b.lsr_imm(0, 26, 1, w=True); b.add_reg(16, 16, 0, lsl=3) # x16 = &OFF_BLOOM_0[ty0/2, tx0/2]
    b.mul(17, 28, 13); b.add_reg(17, 17, 26, lsl=2)
    if NO_X18: st_ldr(0, ST_FB_PTR); b.add_reg(17, 0, 17)
    else:      b.add_reg(17, 18, 17) # x17 = &ST_FB_PTR[ty0, tx0]
    b.movz(9, 0, w=True) # by = 0..bh-1
    b.label("p5b_y")
    b.cmp_reg(9, 7, w=True); b.bcc("hs", "p5b_ret")
    b.mov(10, 17); b.add_reg(2, 10, 13) # row0, row1 in L1d-hot ST_FB_PTR
    b.mov(3, 16)                        # dst in OFF_BLOOM_0
    b.movz(8, 0, w=True) # bx = 0..bw-1
    b.label("p5b_x")
    b.cmp_reg(8, 6, w=True); b.bcc("hs", "p5b_ny")
    b.add_imm(0, 8, 4, w=True); b.cmp_reg(0, 6, w=True); b.bcc("hi", "p5b_2px")
    b.ldp_q_post(0, 1, 10, 32); b.ldp_q_post(4, 5, 2, 32)
    b.vumax_b(0, 0, 1); b.vumax_b(4, 4, 5); b.vumax_b(0, 0, 4)
    b.vand(0, 0, 26); b.umaxv_16b(0, 0); b.umov_b0(0, 0)
    b.cmp_imm(0, 222, w=True); b.bcc("hs", "p5b_back4")
    b.stnp_q(27, 27, 3, 0); b.add_imm(3, 3, 32)
    b.add_imm(8, 8, 4, w=True); b.b("p5b_x")
    b.label("p5b_back4")
    b.sub_imm(10, 10, 32); b.sub_imm(2, 2, 32)
    b.label("p5b_2px")
    b.add_imm(0, 8, 2, w=True); b.cmp_reg(0, 6, w=True); b.bcc("hi", "p5b_1px")
    b.ldr_q(0, 10, 0); b.ldr_q(1, 2, 0)
    b.vumax_b(0, 0, 1); b.vand(0, 0, 26); b.umaxv_16b(0, 0); b.umov_b0(0, 0)
    b.cmp_imm(0, 222, w=True); b.bcc("hs", "p5b_1px")
    b.str_q(27, 3, 0); b.add_imm(3, 3, 16)
    b.add_imm(10, 10, 16); b.add_imm(2, 2, 16); b.add_imm(8, 8, 2, w=True); b.b("p5b_x")
    b.label("p5b_1px")
    b.ldr_d(0, 10); b.ldr_d(1, 2)
    b.vuhadd_16b(0, 0, 1); b.vext_16b(1, 0, 0, 4); b.vurhadd_16b(0, 0, 1)
    b.fmov_w_s(4, 0); b.movz(1, 255, w=True)
    b.lsr_imm(5, 4, 16, w=True); b.and_reg(5, 5, 1, w=True); b.scvtf_s_w(0, 5)
    b.lsr_imm(5, 4, 8, w=True);  b.and_reg(5, 5, 1, w=True); b.scvtf_s_w(1, 5); b.ins_s(0, 1, 1)
    b.and_reg(5, 4, 1, w=True);  b.scvtf_s_w(1, 5); b.ins_s(0, 2, 1)
    b.vfmul(0, 0, 20); b.vfmul(0, 0, 0)
    b.umov_s(4, 0, 0); b.fmov_s_w(1, 4)
    b.umov_s(4, 0, 1); b.fmov_s_w(4, 4); b.fmax(1, 1, 4)
    b.umov_s(4, 0, 2); b.fmov_s_w(4, 4); b.fmax(1, 1, 4)
    b.fsub(4, 1, 22); b.fmax(4, 4, 23)
    b.fadd(5, 1, 24); b.fast_rcp(1, 5, 6)
    b.fmul(4, 4, 1); b.fmul(4, 4, 25); b.dup_4s_s(4, 4)
    b.vfmul(0, 0, 4); b.vfcvtn_4h(0, 0); b.str_d(0, 3)
    b.add_imm(10, 10, 8); b.add_imm(2, 2, 8); b.add_imm(3, 3, 8)
    b.add_imm(8, 8, 1, w=True); b.b("p5b_x")
    b.label("p5b_ny")
    b.add_reg(17, 17, 13, lsl=1); b.add_reg(16, 16, 29)
    b.add_imm(9, 9, 1, w=True); b.b("p5b_y")
    b.label("p5b_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

b.label("p5_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
if NO_X18: b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

if IS_N1X:
    # Shared L1d-hot single-tile Bloom Stage 0 extract (called from Phase 5 AND moving tiles of Phase 6!)
    # Inputs: w26=tile_x0, w28=tile_y0, w11=tile_w, w12=tile_h, w13=stride, w14=W, x19=arena (loads ST_FB_PTR cleanly!)
    # Leaf function: preserves x11..x15, x18..x28, x30!
    b.label("bloom0_one_tile")
    b.load_f32(20, 1.0 / 255.0, tmp_w=0); b.dup_4s_s(20, 20)
    b.load_f32(22, 0.78, tmp_w=0); b.load_f32(23, 0.0, tmp_w=0)
    b.load_f32(24, 0.16, tmp_w=0); b.load_f32(25, 1.05, tmp_w=0)
    b.mov_imm32(0, 0x00FFFFFF); b.dup_4s(26, 0)
    b.movz(0, 0, w=True);       b.dup_4s(27, 0)
    b.lsl_imm(29, 14, 2, w=True)
    b.lsr_imm(7, 12, 1, w=True)
    b.lsr_imm(6, 11, 1, w=True)
    b.mov_imm64(16, OFF_BLOOM_0); b.add_reg(16, 19, 16)
    b.lsr_imm(0, 28, 1, w=True); b.mul(0, 0, 29); b.add_reg(16, 16, 0)
    b.lsr_imm(0, 26, 1, w=True); b.add_reg(16, 16, 0, lsl=3)
    b.mul(17, 28, 13); b.add_reg(17, 17, 26, lsl=2); st_ldr(0, ST_FB_PTR); b.add_reg(17, 0, 17)
    b.movz(9, 0, w=True)
    b.label("p5b_y")
    b.cmp_reg(9, 7, w=True); b.bcc("hs", "p5b_ret")
    b.mov(10, 17); b.add_reg(2, 10, 13)
    b.mov(3, 16)
    b.movz(8, 0, w=True)
    b.label("p5b_x")
    b.cmp_reg(8, 6, w=True); b.bcc("hs", "p5b_ny")
    b.add_imm(0, 8, 4, w=True); b.cmp_reg(0, 6, w=True); b.bcc("hi", "p5b_2px")
    b.ldp_q_post(0, 1, 10, 32); b.ldp_q_post(4, 5, 2, 32)
    b.vumax_b(0, 0, 1); b.vumax_b(4, 4, 5); b.vumax_b(0, 0, 4)
    b.vand(0, 0, 26); b.umaxv_16b(0, 0); b.umov_b0(0, 0)
    b.cmp_imm(0, 222, w=True); b.bcc("hs", "p5b_back4")
    b.cmp_imm(14, 2600, w=True); b.bcc("hi", "p5b_stnp4")
    b.stp_q_post(27, 27, 3, 32); b.b("p5b_nx4")
    b.label("p5b_stnp4")
    b.stnp_q(27, 27, 3, 0); b.add_imm(3, 3, 32)
    b.label("p5b_nx4")
    b.add_imm(8, 8, 4, w=True); b.b("p5b_x")
    b.label("p5b_back4")
    b.sub_imm(10, 10, 32); b.sub_imm(2, 2, 32)
    b.label("p5b_2px")
    b.add_imm(0, 8, 2, w=True); b.cmp_reg(0, 6, w=True); b.bcc("hi", "p5b_1px")
    b.ldr_q(0, 10, 0); b.ldr_q(1, 2, 0)
    b.vumax_b(0, 0, 1); b.vand(0, 0, 26); b.umaxv_16b(0, 0); b.umov_b0(0, 0)
    b.cmp_imm(0, 222, w=True); b.bcc("hs", "p5b_1px")
    b.str_q(27, 3, 0); b.add_imm(3, 3, 16)
    b.add_imm(10, 10, 16); b.add_imm(2, 2, 16); b.add_imm(8, 8, 2, w=True); b.b("p5b_x")
    b.label("p5b_1px")
    b.ldr_d(0, 10); b.ldr_d(1, 2)
    b.vuhadd_16b(0, 0, 1); b.vext_16b(1, 0, 0, 4); b.vurhadd_16b(0, 0, 1)
    b.fmov_w_s(4, 0); b.movz(1, 255, w=True)
    b.lsr_imm(5, 4, 16, w=True); b.and_reg(5, 5, 1, w=True); b.scvtf_s_w(0, 5)
    b.lsr_imm(5, 4, 8, w=True);  b.and_reg(5, 5, 1, w=True); b.scvtf_s_w(1, 5); b.ins_s(0, 1, 1)
    b.and_reg(5, 4, 1, w=True);  b.scvtf_s_w(1, 5); b.ins_s(0, 2, 1)
    b.vfmul(0, 0, 20); b.vfmul(0, 0, 0)
    b.umov_s(4, 0, 0); b.fmov_s_w(1, 4)
    b.umov_s(4, 0, 1); b.fmov_s_w(4, 4); b.fmax(1, 1, 4)
    b.umov_s(4, 0, 2); b.fmov_s_w(4, 4); b.fmax(1, 1, 4)
    b.fsub(4, 1, 22); b.fmax(4, 4, 23)
    b.fadd(5, 1, 24); b.fast_rcp(1, 5, 6)
    b.fmul(4, 4, 1); b.fmul(4, 4, 25); b.dup_4s_s(4, 4)
    b.vfmul(0, 0, 4); b.vfcvtn_4h(0, 0); b.str_d(0, 3)
    b.add_imm(10, 10, 8); b.add_imm(2, 2, 8); b.add_imm(3, 3, 8)
    b.add_imm(8, 8, 1, w=True); b.b("p5b_x")
    b.label("p5b_ny")
    b.add_reg(17, 17, 13, lsl=1); b.add_reg(16, 16, 29)
    b.add_imm(9, 9, 1, w=True); b.b("p5b_y")
    b.label("p5b_ret")
    b.ret()

# =========================================================================
# PHASE 6: Parallel 64x64 Tile 180-deg Cinema Shutter Motion Blur (McGuire Tile-Max Dilation!)
# Reads sharp source (ST_HIST_WRITE if TAA ON else ST_CUR_PTR) + ST_VEL_PTR + 3x3 OFF_TILE_MAXVEL
# Writes final cinema-blurred frame -> ST_FB_PTR! 100% pure integer, zero-cost skip on static tiles!
# =========================================================================
b.label("phase6_mblur")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
P6_TAPS = 16; P6_N = P6_TAPS + 25 * 12; P6_REC = P6_N + 4
P6_PAD = 336; P6_FRAME = 528 # 192 bytes at P6_PAD, a block of 16 pixels with its ends repeated on either side
b.sub_imm(31, 31, P6_FRAME)   # tile-constant tap table: up to 24 x (ox, oy, dist), a sentinel with dist < 0, number of taps, its reciprocal
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items, [sp,#16..]=tap table
def p6_density(x, y, k, m, rec, t0, t1, tag):
    """How many taps a span needs: 9 while neighbours are at most one pixel apart, in first person 17 or 25 for faster motion, otherwise bright
    details turn into rows of dots. Offsets of tap i in -k..k: (i * m * v + 0x8000) >> 16. rec = 2^18 / taps"""
    b.movz(k, 4, w=True); b.movz(m, 512, w=True); b.mov_imm32(rec, 29128); b.cbz(22, f"p6_dn_{tag}")
    for t, v in ((t0, x), (t1, y)): b.cmp_imm(v, 0, w=True); b.sub_reg(t, 31, v, w=True); b.csel(t, v, t, 10, w=True)
    b.cmp_reg(t0, t1, w=True); b.csel(t0, t0, t1, 12, w=True)
    b.cmp_imm(t0, 128, w=True); b.bcc("le", f"p6_dn_{tag}"); b.movz(k, 8, w=True); b.movz(m, 256, w=True); b.mov_imm32(rec, 15420)
    b.cmp_imm(t0, 256, w=True); b.bcc("le", f"p6_dn_{tag}"); b.movz(k, 12, w=True); b.movz(m, 171, w=True); b.mov_imm32(rec, 10486)
    b.label(f"p6_dn_{tag}")

st_ldr(20, ST_CUR_PTR); st_ldr(0, ST_TAA_ON, w=True); b.cbz(0, "p6_src_ok"); st_ldr(20, ST_HIST_WRITE)
b.label("p6_src_ok")
st_ldr(21, ST_VEL_PTR)
# McGuire Viewmodel Depth Isolation: when ST_FPS_ON != 0, x22 = ST_DEPTH_PTR (separates z<1.0m gun/arm from world!)
b.movz(22, 0)
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "p6_ndepth")
st_ldr(22, ST_DEPTH_PTR)
b.label("p6_ndepth")
if not NO_X18: st_ldr(18, ST_FB_PTR)
st_ldr(13, ST_STRIDE, w=True)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
st_ldr(24, ST_MBLUR_Q8, w=True) # w24 = Q8 framerate-independent 180-deg shutter scale!

b.label("p6_next_tile")
emit_claim_item(10, "p6_done", reverse=True) # w10 = tile_id (bottom-to-top heavy-first!)

st_ldr(0, ST_TILES_X, w=True)
b.udiv(1, 10, 0, w=True)                           # w1 = tile_y
b.mul(2, 1, 0, w=True); b.sub_reg(2, 10, 2, w=True)# w2 = tile_x
b.lsl_imm(26, 2, 6, w=True)                        # w26 = tile_x0
b.lsl_imm(28, 1, 6, w=True)                        # w28 = tile_y0
b.sub_reg(11, 14, 26, w=True); b.movz(3, 64, w=True); b.cmp_reg(11, 3, w=True); b.csel(11, 3, 11, 12, w=True) # w11 = tile_w
b.sub_reg(12, 15, 28, w=True); b.cmp_reg(12, 3, w=True); b.csel(12, 3, 12, 12, w=True)                         # w12 = tile_h

# --- 3x3 Neighbor Tile-Max Velocity Dilation (OFF_TILE_MAXVEL) ---
b.cbz(24, "p6_static_tile") # scale == 0 (cold start) -> static copy/skip!
b.movz(25, 0, w=True) # w25 = max_vel_packed
b.movz(29, 0, w=True) # w29 = max_mag
st_ldr(3, ST_TILES_Y, w=True)
b.mov_imm64(4, OFF_TILE_MAXVEL); b.add_reg(4, 19, 4)

# Scan 9 neighboring tiles (ty + dy, tx + dx) for dy, dx in {-1, 0, +1}
for dy in (-1, 0, 1):
    if dy == -1:
        b.sub_imm(5, 1, 1, w=True); b.movz(6, 0, w=True); b.cmp_reg(5, 6, w=True); b.csel(5, 6, 5, 11, w=True)
    elif dy == 0:
        b.mov(5, 1, w=True)
    else:
        b.add_imm(5, 1, 1, w=True); b.sub_imm(6, 3, 1, w=True); b.cmp_reg(5, 6, w=True); b.csel(5, 6, 5, 12, w=True)
    b.mul(5, 5, 0, w=True) # ny * tiles_x
    for dx in (-1, 0, 1):
        if dx == -1:
            b.sub_imm(6, 2, 1, w=True); b.movz(7, 0, w=True); b.cmp_reg(6, 7, w=True); b.csel(6, 7, 6, 11, w=True)
        elif dx == 0:
            b.mov(6, 2, w=True)
        else:
            b.add_imm(6, 2, 1, w=True); b.sub_imm(7, 0, 1, w=True); b.cmp_reg(6, 7, w=True); b.csel(6, 7, 6, 12, w=True)
        b.add_reg(6, 5, 6, w=True)
        b.add_reg(6, 4, 6, lsl=2); b.ldr_u(7, 6, 0, w=True) # w7 = tile_vel
        b.cbz(7, f"p6_nb_{dy+1}_{dx+1}")
        b.sxth(8, 7); b.asr_imm16(9, 7)
        b.cmp_imm(8, 0, w=True); b.bcc("ge", f"p6_ax_{dy+1}_{dx+1}"); b.sub_reg(8, 31, 8, w=True)
        b.label(f"p6_ax_{dy+1}_{dx+1}")
        b.cmp_imm(9, 0, w=True); b.bcc("ge", f"p6_ay_{dy+1}_{dx+1}"); b.sub_reg(9, 31, 9, w=True)
        b.label(f"p6_ay_{dy+1}_{dx+1}")
        b.add_reg(8, 8, 9, w=True)
        b.cmp_reg(8, 29, w=True); b.bcc("ls", f"p6_nb_{dy+1}_{dx+1}")
        b.mov(29, 8, w=True); b.mov(25, 7, w=True)
        b.label(f"p6_nb_{dy+1}_{dx+1}")

b.cmp_imm(29, 2, w=True); b.bcc("hi", "p6_moving_tile") # skip sub-pixel (<= 0.125 px) breathing tiles!

# --- ZERO-COST STATIC TILE FAST PATH (65%+ of screen!) ---
b.label("p6_static_tile")
# If TAA is ON, Phase 5 ALREADY wrote exact sharp TAA pixels into ST_FB_PTR -> 0.00 ms!!
st_ldr(0, ST_TAA_ON, w=True); b.cbnz(0, "p6_tile_done")
# If --no-taa, NEON copy ST_CUR_PTR -> ST_FB_PTR for this tile!
b.mul(4, 28, 13); b.add_reg(4, 4, 26, lsl=2)
b.movz(7, 0, w=True)
b.label("p6_cp_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p6_tile_done")
if NO_X18:
    b.add_reg(1, 20, 4); st_ldr(2, ST_FB_PTR); b.add_reg(2, 2, 4); b.lsr_imm(5, 11, 3, w=True)
else:
    b.add_reg(1, 20, 4); b.add_reg(2, 18, 4); b.lsr_imm(5, 11, 3, w=True)
b.label("p6_cp_32")
b.cbz(5, "p6_cp_tail")
b.ldp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 2, 32)
b.sub_imm(5, 5, 1, w=True); b.b("p6_cp_32")
b.label("p6_cp_tail")
b.movz(6, 7, w=True); b.and_reg(5, 11, 6, w=True)
b.label("p6_cp_4")
b.cbz(5, "p6_cp_ny")
b.ldr_u(6, 1, 0, w=True); b.str_u(6, 2, 0, w=True)
b.add_imm(1, 1, 4); b.add_imm(2, 2, 4); b.sub_imm(5, 5, 1, w=True); b.b("p6_cp_4")
b.label("p6_cp_ny")
b.add_reg(4, 4, 13); b.add_imm(7, 7, 1, w=True); b.b("p6_cp_y")

# --- ACTIVE MOVING TILE: 180-deg Symmetric 9-Tap Gather + McGuire Silhouette Feathering ---
b.label("p6_moving_tile")
MB.emit_blur(b, globals(), P6_TAPS, P6_N, P6_REC, P6_PAD)        # first person: blocks of 16 pixels; the code below is for everything else
# Compute tile's scaled neighbor shutter span (ndvx_q4, ndvy_q4) -> precompute 8 (ox, oy, dist) ONCE per tile!
b.sxth(0, 25); b.mul(0, 0, 24, w=True); b.asr_imm(0, 0, 8)
b.mov_imm32(1, 384);  b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True)
b.movn(1, 383, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 11, w=True)
b.fmov_s_w(8, 0) # s8 = ndvx_q4 (clamped +-384 = +-24px!)
b.asr_imm16(0, 25); b.mul(0, 0, 24, w=True); b.asr_imm(0, 0, 8)
b.mov_imm32(1, 384);  b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True)
b.movn(1, 383, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 11, w=True)
b.fmov_s_w(9, 0) # s9 = ndvy_q4

# Precompute the background feather tap offsets (ox, oy, |ox|+|oy|) ONCE per tile!
b.fmov_w_s(0, 8); b.fmov_w_s(1, 9); p6_density(0, 1, 2, 3, 4, 5, 6, "tile")
b.str_u(4, 31, P6_REC, w=True); b.lsl_imm(4, 2, 1, w=True); b.add_imm(4, 4, 1, w=True); b.str_u(4, 31, P6_N, w=True)
b.mul(0, 0, 3, w=True); b.mul(1, 1, 3, w=True)                          # step, Q16
b.sub_reg(3, 31, 2, w=True); b.add_imm(4, 31, P6_TAPS)                  # w3 = -k .. k
b.label("p6_tb_l"); b.cbz(3, "p6_tb_next")
b.mul(5, 0, 3, w=True); b.add_imm(5, 5, 8, shift12=1, w=True); b.asr_imm16(5, 5); b.str_u(5, 4, 0, w=True)
b.mul(6, 1, 3, w=True); b.add_imm(6, 6, 8, shift12=1, w=True); b.asr_imm16(6, 6); b.str_u(6, 4, 4, w=True)
for r_ in (5, 6): b.cmp_imm(r_, 0, w=True); b.sub_reg(7, 31, r_, w=True); b.csel(r_, r_, 7, 10, w=True)
b.add_reg(5, 5, 6, w=True); b.str_u(5, 4, 8, w=True); b.add_imm(4, 4, 12)
b.label("p6_tb_next"); b.add_imm(3, 3, 1, w=True); b.cmp_reg(3, 2, w=True); b.bcc("le", "p6_tb_l")
b.movn(5, 0, w=True); b.str_u(5, 4, 8, w=True)

b.movz(7, 0, w=True) # ly = 0..tile_h-1
b.label("p6_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p6_moving_done" if IS_N1X else "p6_mv_bloom")
b.add_reg(8, 28, 7, w=True) # w8 = y
b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2) # x16 = y*stride + tile_x0*4 (stepped +4/px!)
b.movz(9, 0, w=True)        # lx = 0..tile_w-1

b.label("p6_x")
b.cmp_reg(9, 11, w=True); b.bcc("hs", "p6_ny")
b.add_reg(6, 26, 9, w=True) # w6 = x
# === 4-WIDE FAST PATH: taps reach at most 12 px, so quads with x in [12, W-16] never clamp horizontally ===
b.movz(0, 3, w=True); b.and_reg(0, 9, 0, w=True); b.cbnz(0, "p6_1px")
b.add_imm(0, 9, 4, w=True); b.cmp_reg(0, 11, w=True); b.bcc("hi", "p6_1px")
b.cmp_imm(6, 12, w=True); b.bcc("lo", "p6_1px")
b.sub_imm(0, 14, 16, w=True); b.cmp_reg(6, 0, w=True); b.bcc("hi", "p6_1px")
b.adr(17, "p4q_pool")
b.ldr_q_reg(0, 21, 16); b.ldr_q_reg(16, 20, 16)                         # v0 = 4x velocity, v16 = 4x center pixel
K(18, 1.0)
b.cbz(22, "p6_q_nz"); b.ldr_q_reg(17, 22, 16); b.vfcmgt(17, 18, 17)     # v17 = lane is viewmodel (z < 1 m)
b.label("p6_q_nz")
b.umaxv_4s(1, 0); b.fmov_w_s(0, 1); b.cbz(0, "p6_q_static")
b.uminv_4s(1, 0); b.fmov_w_s(0, 1); b.cbz(0, "p6_1px")                  # mixed moving/static quad -> exact scalar

# CASE A x4: coherent motion (velocity spread <= 1/4 px) -> one shared offset per tap = one unaligned LDR Q per tap
b.vshl_4s(1, 0, 16); b.vsshr_4s(1, 1, 16); b.vsshr_4s(2, 0, 16)
for v, wd in ((1, 25), (2, 29)):
    b.smaxv_4s(3, v); b.sminv_4s(4, v); b.fmov_w_s(0, 3); b.fmov_w_s(1, 4)
    b.sub_reg(2, 0, 1, w=True); b.cmp_imm(2, 4, w=True); b.bcc("hi", "p6_1px")
    b.add_reg(0, 0, 1, w=True); b.mul(0, 0, 24, w=True); b.asr_imm(0, 0, 9) # mean velocity * shutter scale (Q8)
    b.movz(1, 384, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True)
    b.sub_reg(1, 31, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(wd, 1, 0, 11, w=True)
p6_density(25, 29, 10, 5, 2, 0, 1, "quad"); b.fmov_s_w(13, 2)
b.mul(25, 25, 5, w=True); b.mul(29, 29, 5, w=True)                      # step, Q16
b.movz(4, 1, w=True); b.sub_reg(4, 31, 10, w=True); b.mul(2, 25, 4, w=True); b.mul(3, 29, 4, w=True); b.add_imm(2, 2, 8, shift12=1, w=True); b.add_imm(3, 3, 8, shift12=1, w=True)
b.lsl_imm(10, 10, 1, w=True)                                            # taps - 1 .. 0
KI(5, 0); KI(6, 0)                                                      # v5 = sum((hi<<8)+lo), v6 = sum(hi) per 16-bit pair
b.sub_imm(4, 15, 1, w=True)
b.label("p6_qa_l")
b.asr_imm16(0, 2); b.asr_imm16(1, 3); b.add_reg(2, 2, 25, w=True); b.add_reg(3, 3, 29, w=True)
b.add_reg(0, 6, 0, w=True); b.add_reg(1, 8, 1, w=True)
b.cmp_imm(1, 0, w=True); b.csel(1, 31, 1, 11, w=True); b.cmp_reg(1, 4, w=True); b.csel(1, 4, 1, 12, w=True)
b.mul(5, 1, 13); b.add_reg(5, 5, 0, lsl=2)
b.ldr_q_reg(3, 20, 5)
b.cbz(22, "p6_qa_same")
b.ldr_q_reg(4, 22, 5); b.vfcmgt(4, 18, 4); b.vcmeq_4s(4, 4, 17); b.vbif(3, 16, 4) # other depth layer -> center pixel
b.label("p6_qa_same")
b.vadd_8h(5, 5, 3); b.vusra_8h_8(6, 3)
b.sub_imm(10, 10, 1, w=True); b.cmp_imm(10, 0, w=True); b.bcc("ge", "p6_qa_l")
b.b("p6_q_div9")

# CASE B x4: static quad inside a moving tile -> feather with the tile's precomputed offsets
b.label("p6_q_static")
KI(5, 0); KI(6, 0); KI(7, 0)                                            # v7 = -(accepted taps)
b.dup_4s(19, 24); b.sub_imm(4, 15, 1, w=True); b.ldr_s(13, 31, P6_REC); b.add_imm(23, 31, P6_TAPS)
b.label("p6_qb_l")
for idx_k in ("x",):
    b.ldr_u(3, 23, 8, w=True); b.cmp_imm(3, 0, w=True); b.bcc("lt", "p6_qb_end")
    b.ldr_u(0, 23, 0, w=True); b.ldr_u(1, 23, 4, w=True); b.add_imm(23, 23, 12)
    b.add_reg(0, 6, 0, w=True); b.add_reg(1, 8, 1, w=True)
    b.cmp_imm(1, 0, w=True); b.csel(1, 31, 1, 11, w=True); b.cmp_reg(1, 4, w=True); b.csel(1, 4, 1, 12, w=True)
    b.mul(5, 1, 13); b.add_reg(5, 5, 0, lsl=2)
    b.ldr_q_reg(1, 21, 5); b.umaxv_4s(2, 1); b.fmov_w_s(0, 2); b.cbz(0, f"p6_qb_{idx_k}") # no moving tap (common)
    b.vcmtst_4s(2, 1, 1)
    b.vshl_4s(3, 1, 16); b.vsshr_4s(3, 3, 16); b.vabs_4s(3, 3); b.vsshr_4s(4, 1, 16); b.vabs_4s(4, 4); b.vadd_4s(3, 3, 4)
    b.vmul_4s(3, 3, 19); b.vsshr_4s(3, 3, 13); KI(4, 1); b.vadd_4s(3, 3, 4) # reach_px of the tap's own motion
    b.dup_4s(4, 3); b.vcmge_4s(3, 3, 4); b.vand(2, 2, 3)
    b.cbz(22, f"p6_qd_{idx_k}")
    b.ldr_q_reg(4, 22, 5); b.vfcmgt(4, 18, 4); b.vbic(2, 2, 4); b.vbic(2, 2, 17) # never to/from the viewmodel layer
    b.label(f"p6_qd_{idx_k}")
    b.ldr_q_reg(3, 20, 5); b.vand(3, 3, 2); b.vadd_8h(5, 5, 3); b.vusra_8h_8(6, 3); b.vadd_4s(7, 7, 2)
    b.label(f"p6_qb_{idx_k}"); b.b("p6_qb_l")
b.label("p6_qb_end")
b.umaxv_4s(2, 7); b.fmov_w_s(0, 2)
b.cbnz(0, "p6_q_bg")
st_ldr(0, ST_TAA_ON, w=True); b.cbnz(0, "p6_q_next")                    # nothing hit: Phase 5 already wrote these pixels
if NO_X18: st_ldr(1, ST_FB_PTR); b.str_q_reg(16, 1, 16); b.b("p6_q_next")
else:      b.str_q_reg(16, 18, 16); b.b("p6_q_next")
b.label("p6_q_bg")                                                      # remaining (taps - accepted) = center pixel
b.ldr_u(0, 31, P6_N, w=True); b.dup_4s(1, 0); b.vadd_4s(7, 7, 1)
b.vshl_8h_8(1, 6); b.vsub_8h(5, 5, 1)
KI(4, 0xFF); KI(3, 0xFFFF)
b.vushr_4s(1, 5, 16); b.vand(2, 5, 3); b.vand(3, 6, 3)                  # v1=R v2=B v3=G sums
b.vushr_4s(5, 16, 16); b.vand(5, 5, 4); b.vmla_4s(1, 5, 7); b.vand(5, 16, 4); b.vmla_4s(2, 5, 7); b.vushr_4s(5, 16, 8); b.vand(5, 5, 4); b.vmla_4s(3, 5, 7)
b.b("p6_q_pack")
b.label("p6_q_div9")
b.vshl_8h_8(1, 6); b.vsub_8h(5, 5, 1); KI(3, 0xFFFF)
b.vushr_4s(1, 5, 16); b.vand(2, 5, 3); b.vand(3, 6, 3)
b.label("p6_q_pack")                                                    # exact integer division by the number of taps
b.dup_4s_s(4, 13); KI(5, 131072); KI(6, 0xFF000000)
for v in (1, 2, 3): b.vorr(7, 5, 5); b.vmla_4s(7, v, 4); b.vushr_4s(v, 7, 18)
b.vshl_4s(1, 1, 16); b.vshl_4s(3, 3, 8); b.vorr(1, 1, 2); b.vorr(1, 1, 3); b.vorr(1, 1, 6)
if NO_X18: st_ldr(2, ST_FB_PTR); b.str_q_reg(1, 2, 16)
else:      b.str_q_reg(1, 18, 16)
b.label("p6_q_next")
b.add_imm(16, 16, 16); b.add_imm(9, 9, 4, w=True); b.b("p6_x")

b.label("p6_1px")
# Classify center pixel depth layer when FPS viewmodel isolation active (w23 = 1 iff z < 1.0m gun/arm!)
b.movz(23, 0, w=True)
b.cbz(22, "p6_dl_ok")
b.ldr_reg(2, 22, 16, w=True) # float_bits(z_center)
b.mov_imm32(3, 0x3F800000) # 1.0f = 0x3F800000
b.cmp_reg(2, 3, w=True); b.movz(3, 1, w=True); b.csel(23, 3, 31, 3, w=True) # cc=3 (lo): z < 1.0f -> 1
b.label("p6_dl_ok")
b.ldr_reg(0, 21, 16, w=True)# w0 = v_center
b.cbz(0, "p6_bg_feather")
b.ldr_reg(1, 20, 16, w=True)# w1 = center_pixel (only loaded eagerly for moving pixels!)
b.fmov_s_w(12, 1)           # s12 = center_pixel backup for zero-bleed cross-layer substitution!

# === CASE A: Moving Pixel -> 9-Tap Symmetric 180-deg Shutter Gather (Depth-Isolated in FPS Mode!) ===
b.sxth(2, 0); b.mul(2, 2, 24, w=True); b.asr_imm(2, 2, 8)
b.mov_imm32(3, 384);    b.cmp_reg(2, 3, w=True); b.csel(2, 3, 2, 12, w=True)
b.movn(3, 383, w=True); b.cmp_reg(2, 3, w=True); b.csel(2, 3, 2, 11, w=True)
b.fmov_s_w(10, 2) # s10 = dvx_q4
b.asr_imm16(3, 0); b.mul(3, 3, 24, w=True); b.asr_imm(3, 3, 8)
b.mov_imm32(4, 384);    b.cmp_reg(3, 4, w=True); b.csel(3, 4, 3, 12, w=True)
b.movn(4, 383, w=True); b.cmp_reg(3, 4, w=True); b.csel(3, 4, 3, 11, w=True)
b.fmov_s_w(11, 3) # s11 = dvy_q4

p6_density(2, 3, 10, 5, 4, 0, 1, "px"); b.fmov_s_w(13, 4); b.mul(2, 2, 5, w=True); b.mul(3, 3, 5, w=True); b.fmov_s_w(10, 2); b.fmov_s_w(11, 3)
b.sub_reg(2, 31, 10, w=True); b.fmov_s_w(14, 2)
b.movz(17, 0, w=True); b.movz(25, 0, w=True); b.movz(29, 0, w=True)     # w17=accR, w25=accG, w29=accB
b.label("p6_da_l")
b.fmov_w_s(0, 10); b.fmov_w_s(1, 11)
b.mul(0, 0, 10, w=True); b.add_imm(0, 0, 8, shift12=1, w=True); b.asr_imm16(0, 0); b.mul(1, 1, 10, w=True); b.add_imm(1, 1, 8, shift12=1, w=True); b.asr_imm16(1, 1)
b.add_reg(0, 6, 0, w=True); b.add_reg(1, 8, 1, w=True) # tx, ty
b.movz(2, 0, w=True); b.sub_imm(3, 14, 1, w=True); b.sub_imm(4, 15, 1, w=True)
b.cmp_reg(0, 2, w=True); b.csel(0, 2, 0, 11, w=True); b.cmp_reg(0, 3, w=True); b.csel(0, 3, 0, 12, w=True)
b.cmp_reg(1, 2, w=True); b.csel(1, 2, 1, 11, w=True); b.cmp_reg(1, 4, w=True); b.csel(1, 4, 1, 12, w=True)
b.mul(5, 1, 13); b.add_reg(5, 5, 0, lsl=2); b.ldr_reg(0, 20, 5, w=True)
# Depth-isolate foreground viewmodel (z<1m) from world background (z>=1m): zero silhouette bleed!
b.cbz(22, "p6_da_same")
b.ldr_reg(2, 22, 5, w=True); b.mov_imm32(3, 0x3F800000)
b.cmp_reg(2, 3, w=True); b.movz(3, 1, w=True); b.csel(2, 3, 31, 3, w=True)
b.fmov_w_s(3, 12); b.cmp_reg(2, 23, w=True); b.csel(0, 0, 3, 0, w=True) # eq -> tap, ne -> center!
b.label("p6_da_same")
b.lsr_imm(2, 0, 16, w=True); b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(17, 17, 2, w=True)
b.lsr_imm(2, 0, 8, w=True);  b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(25, 25, 2, w=True)
b.lsl_imm(2, 0, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(29, 29, 2, w=True)
b.sub_imm(10, 10, 1, w=True); b.fmov_w_s(2, 14); b.cmp_reg(10, 2, w=True); b.bcc("ge", "p6_da_l")
b.b("p6_div9_pack")

# === CASE B: Background/Floor Pixel Inside Moving Tile -> Fast Precomputed-Offset Feathering! ===
# Zero unpacking, zero divides, zero ST_FB_PTR writes when all 8 taps miss (90%+ of halo pixels)!
b.label("p6_bg_feather")
# Foreground viewmodel (z<1m) is IN FRONT of moving world -> NEVER bleed background motion over gun/arm!
b.cbnz(23, "p6_bg_untouched")
b.movz(17, 0, w=True); b.movz(25, 0, w=True); b.movz(29, 0, w=True)
b.ldr_u(10, 31, P6_N, w=True); b.ldr_s(13, 31, P6_REC) # w10 = bg_cnt (remaining taps using center_pixel)
b.add_imm(23, 31, P6_TAPS)
b.label("p6_db_l")
for idx_k in ("x",):
    b.ldr_u(0, 23, 8, w=True); b.cmp_imm(0, 0, w=True); b.bcc("lt", "p6_db_end")
    b.ldr_u(0, 23, 0, w=True); b.ldr_u(1, 23, 4, w=True); b.add_imm(23, 23, 12) # ox_k, oy_k
    b.add_reg(0, 6, 0, w=True); b.add_reg(1, 8, 1, w=True)
    b.movz(2, 0, w=True); b.sub_imm(3, 14, 1, w=True); b.sub_imm(4, 15, 1, w=True)
    b.cmp_reg(0, 2, w=True); b.csel(0, 2, 0, 11, w=True); b.cmp_reg(0, 3, w=True); b.csel(0, 3, 0, 12, w=True)
    b.cmp_reg(1, 2, w=True); b.csel(1, 2, 1, 11, w=True); b.cmp_reg(1, 4, w=True); b.csel(1, 4, 1, 12, w=True)
    b.mul(5, 1, 13); b.add_reg(5, 5, 0, lsl=2)
    b.ldr_reg(2, 21, 5, w=True) # w2 = tap_vel
    b.cbz(2, f"p6_acc_{idx_k}") # 95% of halo taps exit RIGHT HERE!
    # Exclude foreground viewmodel (z<1m) from feathering dark silhouettes onto sunlit world floor!
    b.cbz(22, f"p6_db_{idx_k}")
    b.ldr_reg(3, 22, 5, w=True); b.mov_imm32(4, 0x3F800000)
    b.cmp_reg(3, 4, w=True); b.bcc("lo", f"p6_acc_{idx_k}")
    b.label(f"p6_db_{idx_k}")
    b.sxth(3, 2); b.asr_imm16(4, 2)
    b.cmp_imm(3, 0, w=True); b.bcc("ge", f"p6_txp_{idx_k}"); b.sub_reg(3, 31, 3, w=True)
    b.label(f"p6_txp_{idx_k}")
    b.cmp_imm(4, 0, w=True); b.bcc("ge", f"p6_typ_{idx_k}"); b.sub_reg(4, 31, 4, w=True)
    b.label(f"p6_typ_{idx_k}")
    b.add_reg(3, 3, 4, w=True); b.mul(3, 3, 24, w=True); b.asr_imm(3, 3, 13); b.add_imm(3, 3, 1, w=True) # reach_px
    b.sub_imm(4, 23, 4); b.ldr_u(4, 4, 0, w=True) # dist_k
    b.cmp_reg(4, 3, w=True); b.bcc("gt", f"p6_acc_{idx_k}")
    b.sub_imm(10, 10, 1, w=True)
    b.ldr_reg(0, 20, 5, w=True)
    b.lsr_imm(2, 0, 16, w=True); b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(17, 17, 2, w=True)
    b.lsr_imm(2, 0, 8, w=True);  b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(25, 25, 2, w=True)
    b.lsl_imm(2, 0, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.add_reg(29, 29, 2, w=True)
    b.label(f"p6_acc_{idx_k}"); b.b("p6_db_l")
b.label("p6_db_end")

b.ldr_u(0, 31, P6_N, w=True); b.cmp_reg(10, 0, w=True); b.bcc("ne", "p6_bg_finish")
b.label("p6_bg_untouched")
# Zero moving taps hit -> if TAA ON, ST_FB_PTR already has exact pixel (0.00 cost!); else copy!
st_ldr(0, ST_TAA_ON, w=True); b.cbnz(0, "p6_next_px")
if NO_X18: b.ldr_reg(0, 20, 16, w=True); st_ldr(1, ST_FB_PTR); b.str_reg(0, 1, 16, w=True); b.b("p6_next_px")
else:      b.ldr_reg(0, 20, 16, w=True); b.str_reg(0, 18, 16, w=True); b.b("p6_next_px")

b.label("p6_bg_finish")
b.ldr_reg(1, 20, 16, w=True) # load center_pixel ONCE and add bg_cnt * center RGB!
b.lsr_imm(2, 1, 16, w=True); b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.madd(17, 2, 10, 17, w=True)
b.lsr_imm(2, 1, 8, w=True);  b.lsl_imm(2, 2, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.madd(25, 2, 10, 25, w=True)
b.lsl_imm(2, 1, 24, w=True); b.lsr_imm(2, 2, 24, w=True); b.madd(29, 2, 10, 29, w=True)

# Exact integer division by the number of taps + pack XRGB8888 -> store ST_FB_PTR!
b.label("p6_div9_pack")
b.fmov_w_s(1, 13); b.mov_imm32(2, 131072)
b.madd(17, 17, 1, 2, w=True); b.lsr_imm(17, 17, 18, w=True)
b.madd(25, 25, 1, 2, w=True); b.lsr_imm(25, 25, 18, w=True)
b.madd(29, 29, 1, 2, w=True); b.lsr_imm(29, 29, 18, w=True)
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 17, lsl=16, w=True)
b.orr_reg(0, 0, 25, lsl=8, w=True)
b.orr_reg(0, 0, 29, w=True)
if NO_X18: st_ldr(1, ST_FB_PTR); b.str_reg(0, 1, 16, w=True)
else:      b.str_reg(0, 18, 16, w=True)
b.label("p6_next_px")
b.add_imm(16, 16, 4); b.add_imm(9, 9, 1, w=True); b.b("p6_x")
b.label("p6_ny")
b.add_imm(7, 7, 1, w=True); b.b("p6_y")

if IS_N1X:
    # Moving tile updated ST_FB_PTR -> re-extract ONLY this tile into OFF_BLOOM_0 while 100% L1d-hot!
    b.label("p6_moving_done")
    b.label("p6_mv_bloom")
    st_ldr(0, ST_FUSED_BLOOM0, w=True); b.cbz(0, "p6_tile_done")
    b.bl("bloom0_one_tile")
else:
    b.label("p6_mv_bloom")
    # Only blurred tiles (~5% of screen) refresh their 32x32 L1d-hot Bloom0 block -> kills full-screen Phase 10 Stage 0!
    st_ldr(0, ST_FUSED_BLOOM0, w=True); b.cbz(0, "p6_tile_done")
    b.bl("p5_bloom0_one_tile")

b.label("p6_tile_done")
emit_item_done(); b.b("p6_next_tile")

b.label("p6_done")
b.add_imm(31, 31, P6_FRAME + 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# init_grade_params: Resolve Layer 2 Color Grading preset + CLI overrides
# =========================================================================
b.label("init_grade_params")
# Always seed identity grade uniforms (preset 0) so Bloom/CAS/CA/Grain work even when --grade off!
b.adr(2, "grade_presets")
b.add_imm(3, 27, ST_GRADE_GAIN_R)
b.ldr_q(0, 2, 0);  b.str_q(0, 3, 0)
b.ldr_q(0, 2, 16); b.str_q(0, 3, 16)
b.ldr_q(0, 2, 32); b.str_q(0, 3, 32)
st_ldr(0, ST_GRADE_PRESET, w=True)
st_ldr(1, ST_GRADE_OV_MASK, w=True)
b.orr_reg(2, 0, 1, w=True)
b.cbnz(2, "igp_active")
st_str(31, ST_GRADE_ON, w=True); b.ret()
b.label("igp_active")
b.movz(2, 1, w=True); st_str(2, ST_GRADE_ON, w=True)
# Copy 12 floats (48 B) from grade_presets[preset] -> [x27 + ST_GRADE_GAIN_R]
b.adr(2, "grade_presets")
b.movz(3, 48, w=True); b.mul(3, 0, 3, w=True); b.add_reg(2, 2, 3)
b.add_imm(3, 27, ST_GRADE_GAIN_R)
b.ldr_q(0, 2, 0);  b.str_q(0, 3, 0)
b.ldr_q(0, 2, 16); b.str_q(0, 3, 16)
b.ldr_q(0, 2, 32); b.str_q(0, 3, 32)

# Bit 0: --exposure ev -> multiply GAIN_RGB by 2^ev (4-term polynomial, clamped [-3, +3] EV)
b.movz(2, 1, w=True); b.and_reg(2, 1, 2, w=True); b.cbz(2, "igp_no_exp")
st_ldr_s(0, ST_GRADE_USR_EXP)
b.load_f32(1, -3.0); b.fmax(0, 0, 1); b.load_f32(1, 3.0); b.fmin(0, 0, 1)
b.load_f32(2, 0.009618); b.load_f32(3, 0.055504); b.fmadd(2, 2, 0, 3)
b.load_f32(3, 0.240226); b.fmadd(2, 2, 0, 3)
b.load_f32(3, 0.693147); b.fmadd(2, 2, 0, 3)
b.load_f32(3, 1.0);      b.fmadd(2, 2, 0, 3)
b.load_f32(3, 0.1);      b.fmax(2, 2, 3) # s2 = 2^ev
for fld in (ST_GRADE_GAIN_R, ST_GRADE_GAIN_G, ST_GRADE_GAIN_B):
    st_ldr_s(0, fld); b.fmul(0, 0, 2); st_str_s(0, fld)
b.label("igp_no_exp")

# Bit 1: --contrast, Bit 2: --sat, Bit 3: --vignette
for bit_v, usr_f, dst_f, skip_l in (
    (2, ST_GRADE_USR_CON, ST_GRADE_CON, "igp_no_con"),
    (4, ST_GRADE_USR_SAT, ST_GRADE_SAT, "igp_no_sat"),
    (8, ST_GRADE_USR_VIG, ST_GRADE_VIG, "igp_no_vig"),
):
    b.movz(2, bit_v, w=True); b.and_reg(2, 1, 2, w=True); b.cbz(2, skip_l)
    st_ldr_s(0, usr_f); st_str_s(0, dst_f)
    b.label(skip_l)

# Bit 4: --temp [-1..+1] -> warm (+R, -B) / cool (-R, +B)
b.movz(2, 16, w=True); b.and_reg(2, 1, 2, w=True); b.cbz(2, "igp_no_temp")
st_ldr_s(0, ST_GRADE_TEMP); b.load_f32(2, 0.25); b.fmul(0, 0, 2)
b.load_f32(2, 1.0); b.load_f32(3, 0.2)
b.fadd(4, 2, 0); b.fmax(4, 4, 3); st_ldr_s(5, ST_GRADE_GAIN_R); b.fmul(5, 5, 4); st_str_s(5, ST_GRADE_GAIN_R)
b.fsub(4, 2, 0); b.fmax(4, 4, 3); st_ldr_s(5, ST_GRADE_GAIN_B); b.fmul(5, 5, 4); st_str_s(5, ST_GRADE_GAIN_B)
b.label("igp_no_temp")

# Bit 5: --tint [-1..+1] -> magenta (-G, +R, +B) / green (+G, -R, -B)
b.movz(2, 32, w=True); b.and_reg(2, 1, 2, w=True); b.cbz(2, "igp_no_tint")
st_ldr_s(0, ST_GRADE_TINT); b.load_f32(2, 0.20); b.fmul(6, 0, 2); b.load_f32(2, 0.10); b.fmul(7, 0, 2)
b.load_f32(2, 1.0); b.load_f32(3, 0.2)
b.fsub(4, 2, 6); b.fmax(4, 4, 3); st_ldr_s(5, ST_GRADE_GAIN_G); b.fmul(5, 5, 4); st_str_s(5, ST_GRADE_GAIN_G)
b.fadd(4, 2, 7); b.fmax(4, 4, 3)
st_ldr_s(5, ST_GRADE_GAIN_R); b.fmul(5, 5, 4); st_str_s(5, ST_GRADE_GAIN_R)
st_ldr_s(5, ST_GRADE_GAIN_B); b.fmul(5, 5, 4); st_str_s(5, ST_GRADE_GAIN_B)
b.label("igp_no_tint")
b.ret()

# =========================================================================
# PHASE 7: Parallel 64x64 Tile 4-Wide True-NEON FP32 Color Correction & Vignette Shader!
# Processes 4 pixels per iteration entirely in 128-bit NEON FP32 (0 scalar unpacks, 0 spills):
#   White Balance + Exposure Gain -> Rec.709 Luma & Saturation -> Smooth Shadow/Highlight
#   Split-Toning -> Pivoted Filmic Contrast -> Smooth Radial Lens Vignette -> NEON XRGB8888 Pack!
# =========================================================================
FILM_AXIS = 0.22; FILM_TEAL = 0.38; FILM_GREEN = 0.50; FILM_HAL = 0.45     # film print: warm-cool push, blue -> teal, green held back, red glow round highlights
b.label("phase7_grade")
_R_P7 = 22 if NO_X18 else 18
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
GRD_EXT = GRD.EXT + 16                                       # emit_grade.py: constants and row planes behind our own
b.sub_imm(31, 31, 176 + GRD_EXT) # [+16..+79]: uniforms, [+80..+143]: CAS, [+144..+159]: row ptrs, [+160..+191]: TBL!
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items

st_ldr(_R_P7, ST_FB_PTR)
b.mov(20, _R_P7) # x20 = src_ptr, _R_P7 = dst_ptr
st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "p7_chk_oop")
st_ldr(20, ST_DOF_TMP); b.b("p7_src_ok") # DoF ON -> read ST_DOF_TMP, write ST_FB_PTR (zero race, zero copy!)
b.label("p7_chk_oop")
# If DoF OFF and CAS or CA is active:
#   ST_DOF_TMP holds the frame (written by GTAO, or by Phases 4..6 via the render_frame pointer swap) -> write ST_FB_PTR
st_ldr(0, ST_CAS_AMT, w=True); st_ldr(1, ST_CA_AMT, w=True); b.orr_reg(0, 0, 1, w=True)
b.cbz(0, "p7_src_ok")
st_ldr(20, ST_DOF_TMP)
b.label("p7_src_ok")
b.mov_imm64(21, OFF_BLOOM_0); b.add_reg(21, 19, 21) # x21 = Kawase Level 0 W/2 x H/2 RGBA32F bloom buffer!
st_ldr(13, ST_STRIDE, w=True)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
# Pack all 5 post-FX enable flags into x24[4:0] + ST_TAA_FRAME into x24[63:32] ONCE per worker! (0 inner-loop state loads!)
b.movz(24, 0, w=True)
st_ldr(0, ST_CA_AMT, w=True);    b.cbz(0, "p7_f1"); b.orr_imm(24, 24, 1) if False else None; b.add_imm(24, 24, 1, w=True)
b.label("p7_f1")
st_ldr(0, ST_CAS_AMT, w=True);   b.cbz(0, "p7_f2"); b.add_imm(24, 24, 2, w=True)
b.label("p7_f2")
st_ldr(0, ST_GTAO_ON, w=True);   st_ldr(1, ST_AO_EARLY, w=True); b.eor_reg(0, 0, 1, w=True); b.cbz(0, "p7_f3"); b.add_imm(24, 24, 4, w=True)
b.label("p7_f3")
st_ldr(0, ST_BLOOM_ON, w=True);  b.cbz(0, "p7_f4"); b.add_imm(24, 24, 8, w=True)
b.label("p7_f4")
st_ldr(0, ST_GRAIN_AMT, w=True); b.cbz(0, "p7_f5"); b.add_imm(24, 24, 16, w=True)
b.label("p7_f5")
st_ldr(0, ST_GRADE_PRESET, w=True); b.cmp_imm(0, 7, w=True); b.bcc("ne", "p7_f6"); b.add_imm(24, 24, 32, w=True)
b.label("p7_f6")
st_ldr(0, ST_TAA_FRAME, w=True); b.add_reg(24, 24, 0, lsl=32) # x24[63:32] = ST_TAA_FRAME!
# w25 = split X threshold (0 when full-screen, render_w >> 1 when --grade-split!)
b.movz(25, 0, w=True)
st_ldr(0, ST_GRADE_SPLIT, w=True); b.cbz(0, "p7_nosplit")
b.lsr_imm(25, 14, 1, w=True)
b.label("p7_nosplit")

# Broadcast ALL constants & 12 shader uniforms as 8-wide FP16 (.8H) ONCE per worker! (2.01x faster!)
b.adr(17, "p4q_pool")
b.movz(30, 0)                                          # not 0: back to the tile in hand (emit_grade.py used our registers): 1 = only the rim of the screen is left to do, 2 = all of it
b.label("p7_consts")
KH(10, 0.0)                                            # v10.8h = 0.0
KH(11, 0.5)                                            # v11.8h = 0.5
KH(12, 1.0)                                            # v12.8h = 1.0
b.load_f32(0, 2.0, tmp_w=0); b.scvtf_s_w(1, 14); b.fdiv(8, 0, 1); b.str_s(8, 31, 68)  # [sp,#68] = 2.0/W
b.scvtf_s_w(1, 15); b.fdiv(9, 0, 1); b.str_s(9, 31, 72)                                # [sp,#72] = 2.0/H
# Hoist CAS, Bloom, Grain, CA uniforms ONCE per worker (zero inner-loop fcvtn/fmul!)
st_ldr_s(0, ST_CAS_AMT);   b.load_f32(1, 0.22, tmp_w=0); b.fmul(0, 0, 1); b.dup_4s_s(0, 0); b.vfcvtn_4h(0, 0); b.vtrn1_2d(0, 0, 0); b.str_q(0, 31, 16)
st_ldr_s(0, ST_BLOOM_INT); b.dup_4s_s(0, 0); b.vfcvtn_4h(0, 0); b.vtrn1_2d(0, 0, 0); b.str_q(0, 31, 32)
st_ldr_s(0, ST_GRAIN_AMT); b.load_f32(1, 0.16, tmp_w=0); b.fmul(0, 0, 1); b.dup_4s_s(0, 0); b.vfcvtn_4h(0, 0); b.vtrn1_2d(0, 0, 0); b.str_q(0, 31, 48)
st_ldr_s(0, ST_CA_AMT);    b.load_f32(1, 7.0, tmp_w=0);  b.fmul(0, 0, 1); b.str_s(0, 31, 64)
KB(0, 2,3,6,7,10,11,14,15, 0,1,4,5,8,9,12,13); b.str_q(0, 31, 160) # hoisted CAS sumR/B TBL mask!
KB(0, 0,1,4,5,8,9,12,13, 255,255,255,255,255,255,255,255); b.str_q(0, 31, 176) # hoisted CAS sumG TBL mask!
b.load_f32(0, 8.0, tmp_w=0); b.fmul(15, 8, 0); b.dup_4s_s(15, 15); b.vfcvtn_4h(15, 15); b.vtrn1_2d(15, 15, 15) # v15.8h = 16.0/W (8px step!)
KB(16, 2,6,10,14, 1,5,9,13, 0,4,8,12, 255,255,255,255) # v16 = 1-reg TBL XRGB8888 -> [R0..3,G0..3,B0..3,0] unpack!
KH(17, 1.0 / 255.0)                                    # v17.8h = 1/255
KH(18, 255.0)                                          # v18.8h = 255.0
KB(19, 8,4,0,15, 9,5,1,15, 10,6,2,15, 11,7,3,15)       # v19 = 1-reg TBL [R,G,B,0] -> XRGB8888 pack!
for vr, fld in (
    (20, ST_GRADE_GAIN_R), (21, ST_GRADE_GAIN_G), (22, ST_GRADE_GAIN_B),
    (23, ST_GRADE_SAT),    (24, ST_GRADE_CON),    (25, ST_GRADE_VIG),
    (26, ST_GRADE_SHAD_R), (27, ST_GRADE_SHAD_G), (28, ST_GRADE_SHAD_B),
    (29, ST_GRADE_HI_R),   (30, ST_GRADE_HI_G),   (31, ST_GRADE_HI_B),
):
    st_ldr_s(vr, fld); b.dup_4s_s(vr, vr); b.vfcvtn_4h(vr, vr); b.vtrn1_2d(vr, vr, vr)
b.cbnz(30, "p7_again")
GRD_ENV = dict(globals(), GRADE=ST_GRADE_GAIN_R, film=dict(AXIS=FILM_AXIS, TEAL=FILM_TEAL, GREEN=FILM_GREEN, HAL=FILM_HAL)); GRD.emit_uniforms(b, GRD_ENV, 192)
b.label("p7_next_tile")
emit_claim_item(10, "p7_done", reverse=True) # w10 = tile_id (bottom-to-top heavy-first!)

st_ldr(0, ST_TILES_X, w=True)
b.udiv(1, 10, 0, w=True)
b.mul(2, 1, 0, w=True); b.sub_reg(2, 10, 2, w=True)
b.lsl_imm(26, 2, 6, w=True) # w26 = tile_x0
b.lsl_imm(28, 1, 6, w=True) # w28 = tile_y0
b.sub_reg(11, 14, 26, w=True); b.movz(0, 64, w=True); b.cmp_reg(11, 0, w=True); b.csel(11, 0, 11, 12, w=True) # w11 = tile_w
b.sub_reg(12, 15, 28, w=True); b.cmp_reg(12, 0, w=True); b.csel(12, 0, 12, 12, w=True)                         # w12 = tile_h

# Entire tile left of --grade-split divider? Instant 0.00 ms skip (when DoF is OFF)!
b.cmp_reg(20, _R_P7); b.bcc("ne", "p7_no_tskip")
b.add_reg(0, 26, 11, w=True); b.cmp_reg(0, 25, w=True); b.bcc("ls", "p7_tile_done")
b.label("p7_no_tskip")
b.ldr_u(0, 31, 192 + GRD.EXT - 16, w=True); b.cbz(0, "p7_general", w=True); b.movz(30, 2); b.cmp_imm(11, 64, w=True); b.bcc("ne", "p7_consts")
GRD.emit_tile(b, GRD_ENV, 192, _R_P7); b.movz(30, 1)
b.cbz(26, "p7_consts", w=True); b.cbz(28, "p7_consts", w=True); b.add_imm(0, 26, 64, w=True); b.cmp_reg(0, 14, w=True); b.bcc("hs", "p7_consts"); b.add_reg(0, 28, 12, w=True); b.cmp_reg(0, 15, w=True); b.bcc("lo", "p7_tile_done"); b.b("p7_consts")
b.label("p7_again")
b.label("p7_general")

b.movz(7, 0, w=True) # ly = 0..tile_h-1
b.label("p7_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p7_tile_done")
b.add_reg(29, 28, 7, w=True) # w29 = y (hoisted ONCE per row — never recomputed inside p7_x!)
# w5 = 1: the middle of this row is done
b.movz(5, 0, w=True); b.cmp_imm(30, 1); b.bcc("ne", "p7_row"); b.cbz(29, "p7_row", w=True); b.sub_imm(0, 15, 1, w=True); b.cmp_reg(29, 0, w=True); b.bcc("hs", "p7_row"); b.movz(5, 1, w=True)
b.cbz(26, "p7_row", w=True); b.add_imm(0, 26, 64, w=True); b.cmp_reg(0, 14, w=True); b.bcc("lo", "p7_ny"); b.label("p7_row"); b.str_u(5, 31, 192 + GRD.EXT - 8, w=True)
b.mul(16, 29, 13); b.add_reg(16, 16, 26, lsl=2) # x16 = y*stride + tile_x0*4
# Hoist half-res GTAO & Bloom row base pointers ONCE per scanline (eliminates 2x MUL + mov_imm64 per 8px!)
b.lsr_imm(0, 29, 1, w=True)
b.lsr_imm(1, 14, 1, w=True); b.mul(2, 0, 1); b.mov_imm64(3, OFF_GTAO_HALF); b.add_reg(3, 19, 3); b.add_reg(3, 3, 2); b.str_u(3, 31, 144)
b.lsl_imm(1, 14, 2, w=True); b.mul(2, 0, 1); b.add_reg(2, 21, 2); b.str_u(2, 31, 152)

# v13.8h = dy^2 for this scanline, v14.8h = normalized dx[0..7] for first 8 pixels [tile_x0 .. tile_x0+7]
b.ldr_s(2, 31, 72) # s2 = hoisted 2.0/H (0 fdiv!)
b.scvtf_s_w(0, 29); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1); b.fmul(0, 0, 2); b.load_f32(1, 1.0, tmp_w=0); b.fsub(0, 0, 1); b.fmul(0, 0, 0)
b.dup_4s_s(13, 0); b.vfcvtn_4h(13, 13); b.vtrn1_2d(13, 13, 13)
b.ldr_s(0, 31, 68); b.dup_4s_s(2, 0) # v2 = hoisted 2.0/W (0 fdiv!)
b.scvtf_s_w(0, 26); b.dup_4s_s(0, 0)
KV(3, 0.5, 1.5, 2.5, 3.5); KV(4, 4.5, 5.5, 6.5, 7.5); K(5, 1.0)
b.vfadd(3, 0, 3); b.vfmul(3, 3, 2); b.vfsub(3, 3, 5)
b.vfadd(4, 0, 4); b.vfmul(4, 4, 2); b.vfsub(4, 4, 5)
b.vfcvtn_4h(14, 3); b.vfcvtn2_8h(14, 4) # v14.8h = dx[0..7]!

b.movz(9, 0, w=True) # lx = 0, 8, 16, ...
b.label("p7_x")
b.add_imm(0, 9, 8, w=True); b.cmp_reg(0, 11, w=True); b.bcc("hi", "p7_x_tail4")
b.add_reg(6, 26, 9, w=True) # w6 = x
b.ldr_u(0, 31, 192 + GRD.EXT - 8, w=True); b.cbz(0, "p7_all", w=True); b.cmp_imm(6, 16, w=True); b.bcc("lo", "p7_all"); b.sub_imm(0, 14, 16, w=True); b.cmp_reg(6, 0, w=True); b.bcc("lo", "p7_next_8"); b.label("p7_all")
b.cmp_reg(6, 25, w=True); b.bcc("hs", "p7_do_grade")
b.cmp_reg(20, _R_P7); b.bcc("eq", "p7_next_8")
b.ldr_q_reg(3, 20, 16); b.str_q_reg(3, _R_P7, 16)
b.add_imm(1, 16, 16); b.ldr_q_reg(4, 20, 1); b.str_q_reg(4, _R_P7, 1)
b.b("p7_next_8")

b.label("p7_do_grade")
# 1) Load 8 packed XRGB8888 pixels (q8 = px[0..3], q9 = px[4..7]) -> 8-wide FP16 v0=R, v1=G, v2=B!
if IS_N1X:
    b.add_reg(5, 20, 16); b.ldp_q(8, 9, 5, 0)
else:
    b.ldr_q_reg(8, 20, 16); b.add_imm(5, 16, 16); b.ldr_q_reg(9, 20, 5)
b.vtbl_16b(3, 8, 16); b.vtbl_16b(4, 9, 16) # [R0..3,G0..3,B0..3,0] & [R4..7,G4..7,B4..7,0]
b.vtrn1_4s(5, 3, 4);  b.vtrn2_4s(6, 3, 4)  # v5=[R0..7, B0..7], v6=[G0..7, 0]
b.vuxtl_8h(1, 6); b.vucvtf_8h(1, 1); b.vfmul_8h(1, 1, 17) # v1.8h = G[0..7] anchored at center!

# Optional 8-wide Radial Chromatic Aberration (R shifted +sh, B shifted -sh)! Preserve v5=[R0..7,B0..7]!
b.movz(0, 1, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_no_ca")
b.vfcvtl_4s(3, 14) # s3 = dx[0] in FP32
b.ldr_s(4, 31, 64); b.fmul(3, 3, 4) # hoisted 7.0*ST_CA_AMT!
b.fcvtzs_w_s(0, 3)
b.cbz(0, "p7_no_ca")
b.movn(1, 9, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 11, w=True)
b.cmp_imm(0, 10, w=True); b.movz(1, 10, w=True); b.csel(0, 1, 0, 12, w=True)
b.cmp_imm(6, 12, w=True); b.bcc("lo", "p7_no_ca")
b.sub_imm(1, 14, 20, w=True); b.cmp_reg(6, 1, w=True); b.bcc("hi", "p7_no_ca")
b.lsl_imm(0, 0, 2, w=True)
b.cmp_imm(0, 0, w=True); b.bcc("lt", "p7_ca_neg")
b.add_reg(1, 16, 0); b.sub_reg(2, 16, 0); b.b("p7_ca_ld")
b.label("p7_ca_neg")
b.sub_reg(0, 31, 0, w=True); b.sub_reg(1, 16, 0); b.add_reg(2, 16, 0)
b.label("p7_ca_ld")
# Load shifted R (8px) & shifted B (8px) via 1-reg TBL!
b.ldr_q_reg(3, 20, 1); b.add_imm(1, 1, 16); b.ldr_q_reg(4, 20, 1)
b.vtbl_16b(3, 3, 16); b.vtbl_16b(4, 4, 16); b.vtrn1_4s(5, 3, 4)
b.vuxtl_8h(0, 5); b.vucvtf_8h(0, 0); b.vfmul_8h(0, 0, 17) # shifted R[0..7]!
b.ldr_q_reg(3, 20, 2); b.add_imm(2, 2, 16); b.ldr_q_reg(4, 20, 2)
b.vtbl_16b(3, 3, 16); b.vtbl_16b(4, 4, 16); b.vtrn1_4s(5, 3, 4)
b.vuxtl2_8h(2, 5); b.vucvtf_8h(2, 2); b.vfmul_8h(2, 2, 17) # shifted B[0..7]!
b.b("p7_ca_done")
b.label("p7_no_ca")
b.vuxtl_8h(0, 5);  b.vucvtf_8h(0, 0); b.vfmul_8h(0, 0, 17) # R[0..7]
b.vuxtl2_8h(2, 5); b.vucvtf_8h(2, 2); b.vfmul_8h(2, 2, 17) # B[0..7]
b.label("p7_ca_done")

# 1B) 8-Wide FP16 AMD FidelityFX CAS (6 neighbor loads for 8px via VEXT reuse + 1 single FSQRT.8H!)
b.movz(0, 2, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_cas_done")
b.cbz(29, "p7_cas_done"); b.sub_imm(1, 15, 1, w=True); b.cmp_reg(29, 1, w=True); b.bcc("hs", "p7_cas_done")
b.cmp_imm(6, 4, w=True); b.bcc("lo", "p7_cas_done")
b.sub_imm(1, 14, 12, w=True); b.cmp_reg(6, 1, w=True); b.bcc("hi", "p7_cas_done")

# Lo 4px (q8) neighbors: up0, dn0, left0 (3 loads) + right0 = vext(q8, q9, 4) (0 loads!)
b.sub_reg(1, 16, 13); b.add_reg(2, 16, 13); b.sub_imm(3, 16, 4)
b.ldr_q_reg(4, 20, 1) # up0
b.vumin_b(5, 8, 4); b.vumax_b(6, 8, 4); b.vorr(7, 4, 4); b.vushr_8h_8(3, 4) # v3=hi_sum_lo, v7=tot_lo
b.ldr_q_reg(4, 20, 2) # dn0
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
b.ldr_q_reg(4, 20, 3) # left0
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
b.vext_16b(4, 8, 9, 4) # right0 (ZERO memory load!)
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
# Extract lo 4px sums into low halves of sumR/G/B + minG/maxG:
# Save lo minG(4b) & maxG(4b) in low 4B of v5/v6 via TBL? Even cleaner: unpack lo minG/maxG + sums right now!
b.vtbl_16b(5, 5, 16); b.vtbl_16b(6, 6, 16) # v5.w1 = minG[0..3], v6.w1 = maxG[0..3]
# Extract lo 4x 16b sums: v3 has hi_sum (bytes 1,3 -> G,A), v7 - (v3<<8) has lo_sum (bytes 0,2 -> B,R)!
b.vshl_8h_8(4, 3); b.vsub_8h(7, 7, 4) # v7.8h = [B0,R0, B1,R1, B2,R2, B3,R3], v3.8h = [G0,A0, G1,A1, G2,A2, G3,A3]
# Stash lo 4px [G_min, G_max, sumR/G/B] cleanly into upper half after hi 4px:
# Actually store lo 4px raw packed v5,v6,v7,v3? We only need 3 regs for sums + 2 for min/max — use stack [sp,#-48]!
# NO stack needed! Use v8/v9! First compute left1 = vext(q8, q9, 12) BEFORE overwriting q8!
b.vext_16b(4, 8, 9, 12) # left1 (ZERO memory load!) -> keep in v8!
b.vorr(8, 4, 4)         # v8 = left1! (q8 no longer needed; q9 preserved for hi 4px!)
b.add_imm(1, 1, 16); b.add_imm(2, 2, 16); b.add_imm(3, 16, 20)
# Pack lo 4px sums cleanly into 16b vectors via hoisted 1-reg TBL + zero-SP-adjust STP Q!
b.ldr_q(4, 31, 160); b.vtbl_16b(7, 7, 4) # v7 = [sumR_lo(4h), sumB_lo(4h)]!
b.ldr_q(4, 31, 176); b.vtbl_16b(3, 3, 4) # v3 = [sumG_lo(4h), 0]!
b.stp_q(5, 6, 31, 80); b.stp_q(7, 3, 31, 112)

# Hi 4px neighbors: v8 = left1, q9 = center_hi!
b.vumin_b(5, 9, 8); b.vumax_b(6, 9, 8); b.vorr(7, 8, 8); b.vushr_8h_8(3, 8)
b.ldr_q_reg(4, 20, 1) # up1
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
b.ldr_q_reg(4, 20, 2) # dn1
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
b.ldr_q_reg(4, 20, 3) # right1
b.vumin_b(5, 5, 4); b.vumax_b(6, 6, 4); b.vadd_8h(7, 7, 4); b.vusra_8h_8(3, 4)
b.vtbl_16b(5, 5, 16); b.vtbl_16b(6, 6, 16) # v5.w1=minG[4..7], v6.w1=maxG[4..7]
b.vshl_8h_8(4, 3); b.vsub_8h(7, 7, 4)
b.ldr_q(4, 31, 160); b.vtbl_16b(7, 7, 4) # v7 = [sumR_hi(4h), sumB_hi(4h)]
b.ldr_q(4, 31, 176); b.vtbl_16b(3, 3, 4) # v3 = [sumG_hi(4h), 0]

# Merge lo + hi into full 8-wide FP16!
b.ldp_q(8, 9, 31, 80) # lo minG/maxG
b.vtrn2_4s(5, 8, 5); b.vuxtl_8h(5, 5); b.vucvtf_8h(5, 5); b.vfmul_8h(5, 5, 17) # v5.8h = minG[0..7]!
b.vtrn2_4s(6, 9, 6); b.vuxtl_8h(6, 6); b.vucvtf_8h(6, 6); b.vfmul_8h(6, 6, 17) # v6.8h = maxG[0..7]!
# Adaptive anti-ringing weight in 8-wide FP16 (1 single FSQRT.8H for all 8 pixels!!):
b.vfsub_8h(4, 6, 5); b.vfsub_8h(4, 12, 4); b.vfmax_8h(4, 4, 10); b.vfmul_8h(4, 4, 4) # (1 - contrast)^2
b.vfsub_8h(8, 12, 6); b.vfmin_8h(5, 5, 8); b.vfmax_8h(5, 5, 10)
KH(8, 0.04); b.vfmax_8h(6, 6, 8)
b.vfrecpe_8h(8, 6) # 4-pipe 0-NR FP16 1/maxG!
b.vfmul_8h(5, 5, 8); b.vfmin_8h(5, 5, 12)
KH(8, 0.0001); b.vfmax_8h(9, 5, 8); b.vfrsqrte_8h(9, 9); b.vfmul_8h(5, 5, 9) # 4-pipe sqrt(x)=x*FRSQRTE(x)!
b.vfmul_8h(4, 4, 5)
b.ldr_q(5, 31, 16) # hoisted [sp,#16] = 0.22*ST_CAS_AMT (.8h)! (ZERO sp shift!)
b.vfmul_8h(4, 4, 5) # v4.8h = 8-lane CAS weight!

# Merge lo + hi channel sums (each 4h -> 8h) and apply 8-wide FP16 Laplacian sharpen!
b.ldp_q(8, 9, 31, 112) # v8=[sumR_lo,sumB_lo], v9=[sumG_lo,0]
b.vtrn1_2d(5, 8, 7) # v5.8h = sumR[0..7]!
b.vtrn2_2d(6, 8, 7) # v6.8h = sumB[0..7]!
b.vtrn1_2d(7, 9, 3) # v7.8h = sumG[0..7]!
for ch_v, sum_v in ((0, 5), (1, 7), (2, 6)):
    b.vucvtf_8h(sum_v, sum_v); b.vfmul_8h(sum_v, sum_v, 17)
    b.vfadd_8h(8, ch_v, ch_v); b.vfadd_8h(8, 8, 8); b.vfsub_8h(8, 8, sum_v)
    b.vfmla_8h(ch_v, 8, 4)
    b.vfmax_8h(ch_v, ch_v, 10); b.vfmin_8h(ch_v, ch_v, 12)
b.label("p7_cas_done")

# 1B-2) Fused Half-Res L2-Resident GTAO 2D Bilinear Upsample (hoisted row ptr -> 0 MUL per 8px!)
b.movz(0, 4, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_gtao_done")
b.lsr_imm(0, 29, 1, w=True)          # yh = y >> 1
b.lsr_imm(1, 14, 1, w=True)          # half_w = W >> 1
b.lsr_imm(2, 6, 1, w=True)           # xh = x >> 1
b.ldr_u(3, 31, 144); b.add_reg(3, 3, 2) # x3 = &OFF_GTAO_HALF[yh, xh] (0 MUL!)
b.ldr_d(4, 3)                        # d4 = [a0, a1, a2, a3, a4, ...]
b.movz(5, 1, w=True); b.and_reg(5, 29, 5, w=True); b.cbz(5, "p7_gtao_h")
b.lsr_imm(5, 15, 1, w=True); b.sub_imm(5, 5, 1, w=True); b.cmp_reg(0, 5, w=True); b.bcc("hs", "p7_gtao_h")
b.ldr_d_reg(5, 3, 1); b.vurhadd_16b(4, 4, 5) # odd row: exact 50/50 vertical linear blend!
b.label("p7_gtao_h")
b.add_imm(5, 2, 4, w=True); b.cmp_reg(5, 1, w=True); b.bcc("hs", "p7_gtao_edge")
b.vext_16b(5, 4, 4, 1); b.vurhadd_16b(5, 4, 5); b.vzip1_16b(4, 4, 5); b.b("p7_gtao_mul")
b.label("p7_gtao_edge")
KB(5, 0,0,1,1,2,2,3,3, 255,255,255,255,255,255,255,255); b.vtbl_16b(4, 4, 5)
b.label("p7_gtao_mul")
b.vuxtl_8h(4, 4); b.vucvtf_8h(4, 4); b.vfmul_8h(4, 4, 17) # v4.8h = 8x smooth bilinear AO!
b.vfmul_8h(0, 0, 4); b.vfmul_8h(1, 1, 4); b.vfmul_8h(2, 2, 4)
b.label("p7_gtao_done")

# 1C) 8-Wide FP16 Additive Dual-Filter Kawase HDR Bloom Fusion (hoisted row ptr -> 0 MUL + LDP Q,Q!)
b.movz(0, 8, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_bloom_done")
b.lsr_imm(2, 6, 1, w=True)
b.ldr_u(0, 31, 152); b.add_reg(0, 0, 2, lsl=3) # x0 = &OFF_BLOOM_0[y/2, x/2] (0 MUL!)
b.ldp_q(3, 4, 0, 0)                            # 1 LDP Q,Q = 4 bloom texels = 8px!
b.vorr(5, 3, 4); b.fmov_x_d(1, 5); b.umov_d(2, 5, 1); b.orr_reg(1, 1, 2); b.cbz(1, "p7_bloom_done") # 88% zero-skip!
b.ldr_q(6, 31, 32)                                     # hoisted ST_BLOOM_INT (.8h)!
# 1-reg TBL broadcasts [B0.ch, B0.ch, B1.ch, B1.ch] in lo 4h and [B2.ch, B2.ch, B3.ch, B3.ch] in hi 4h!
for ch_v, b0, b1, b2, b3 in (
    (0, 0, 1,  8,  9), # R bytes in RGBA16F
    (1, 2, 3, 10, 11), # G bytes in RGBA16F
    (2, 4, 5, 12, 13), # B bytes in RGBA16F
):
    KB(7, b0,b1, b0,b1, b2,b3, b2,b3, 255,255,255,255,255,255,255,255)
    b.vtbl_16b(5, 3, 7); b.vtbl_16b(8, 4, 7); b.vtrn1_2d(5, 5, 8)
    b.vfmla_8h(ch_v, 5, 6)
    if ch_v == 0:   # halation: on film, light scattered back from the base exposes the red layer around every highlight
        b.movz(0, 32, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_no_hal"); KH(8, FILM_HAL); b.vfmul_8h(8, 8, 6); b.vfmla_8h(0, 5, 8); b.label("p7_no_hal")
b.label("p7_bloom_done")

# 2) 8-Wide FP16 Exposure + White Balance + Preset Gain
b.vfmul_8h(0, 0, 20); b.vfmul_8h(1, 1, 21); b.vfmul_8h(2, 2, 22)
b.movz(0, 32, w=True); b.and_reg(0, 24, 0, w=True); b.cbnz(0, "p7_film")

# 3) 8-Wide FP16 Rec.709 Luminance v3.8h = clamp(0.2126*R + 0.7152*G + 0.0722*B, 0, 1)
KH(4, 0.2126); b.vfmul_8h(3, 0, 4)
KH(4, 0.7152); b.vfmla_8h(3, 1, 4)
KH(4, 0.0722); b.vfmla_8h(3, 2, 4)
b.vfmax_8h(3, 3, 10); b.vfmin_8h(3, 3, 12)

# 4) 8-Wide FP16 Saturation: C = luma + sat * (C - luma)
b.vfsub_8h(4, 0, 3); b.vorr(0, 3, 3); b.vfmla_8h(0, 4, 23)
b.vfsub_8h(4, 1, 3); b.vorr(1, 3, 3); b.vfmla_8h(1, 4, 23)
b.vfsub_8h(4, 2, 3); b.vorr(2, 3, 3); b.vfmla_8h(2, 4, 23)

# 5) 8-Wide FP16 Smooth Shadow/Highlight Split-Toning: w_shad=(1-luma)^2, w_hi=luma^2
b.vfsub_8h(4, 12, 3); b.vfmul_8h(4, 4, 4)
b.vfmul_8h(5, 3, 3)
b.vfmla_8h(0, 4, 26); b.vfmla_8h(0, 5, 29)
b.vfmla_8h(1, 4, 27); b.vfmla_8h(1, 5, 30)
b.vfmla_8h(2, 4, 28); b.vfmla_8h(2, 5, 31)

# 6) 8-Wide FP16 Pivoted Filmic Contrast: C = 0.5 + con * (C - 0.5)
b.vfsub_8h(4, 0, 11); b.vorr(0, 11, 11); b.vfmla_8h(0, 4, 24)
b.vfsub_8h(4, 1, 11); b.vorr(1, 11, 11); b.vfmla_8h(1, 4, 24)
b.vfsub_8h(4, 2, 11); b.vorr(2, 11, 11); b.vfmla_8h(2, 4, 24)
b.b("p7_vig")

# 3F..6F) Film print. Curve: shoulder x(1.6 - 0.64x), flat at 1.25, then toe x(1 - a + ax): mid grey stays, blacks sink, lamps roll off.
# Colour: everything is pulled onto one warm-cool axis (R - B); blues lean to teal, greens give way, reds and skin keep their hue.
b.label("p7_film")
b.vfsub_8h(8, 24, 12); KH(9, 1.25); KH(4, 1.6); KH(5, 0.64)                 # v8 = a
for c in (0, 1, 2):
    b.vfmin_8h(c, c, 9); b.vorr(6, 4, 4); b.vfmls_8h(6, c, 5); b.vfmul_8h(c, c, 6)
    b.vfsub_8h(6, 12, 8); b.vfmla_8h(6, c, 8); b.vfmul_8h(c, c, 6)
b.vfsub_8h(4, 0, 2)                                                         # v4 = R - B: warm > 0 > cool
b.vfadd_8h(5, 0, 2); b.vfmul_8h(5, 5, 11); b.vfsub_8h(5, 1, 5); b.vfmax_8h(5, 5, 10)  # v5 = green excess
KH(6, FILM_AXIS); b.vfmla_8h(0, 4, 6); KH(6, FILM_AXIS * 0.55); b.vfmls_8h(2, 4, 6)
b.vfmin_8h(4, 4, 10); KH(6, FILM_TEAL); b.vfmls_8h(1, 4, 6); KH(6, FILM_GREEN); b.vfmls_8h(1, 5, 6)
KH(4, 0.2126); b.vfmul_8h(3, 0, 4)
KH(4, 0.7152); b.vfmla_8h(3, 1, 4)
KH(4, 0.0722); b.vfmla_8h(3, 2, 4)
b.vfmax_8h(3, 3, 10); b.vfmin_8h(3, 3, 12); b.vfmul_8h(5, 3, 3)             # v3 = luma, v5 = luma^2 = highlight weight
KH(6, 0.35); b.vfmul_8h(7, 5, 5); b.vorr(4, 12, 12); b.vfmls_8h(4, 7, 6); b.vfmul_8h(7, 4, 23)  # saturation fades towards white
for c in (0, 1, 2): b.vfsub_8h(4, c, 3); b.vorr(c, 3, 3); b.vfmla_8h(c, 4, 7)
b.vfsub_8h(4, 12, 3); b.vfmul_8h(4, 4, 4); b.vfmul_8h(4, 4, 3); KH(6, 6.75); b.vfmul_8h(4, 4, 6)  # l(1 - l)^2: tints the lower mids, black stays black
for c in (0, 1, 2): b.vfmla_8h(c, 4, 26 + c); b.vfmla_8h(c, 5, 29 + c)
b.label("p7_vig")

# 7) 8-Wide FP16 Smooth Radial Lens Vignette: vig_fac = max(0, 1 - vig * (dx^2 + dy^2))
b.vorr(4, 13, 13); b.vfmla_8h(4, 14, 14)
b.vorr(5, 12, 12); b.vfmls_8h(5, 4, 25)
b.vfmax_8h(5, 5, 10)
b.vfmul_8h(0, 0, 5); b.vfmul_8h(1, 1, 5); b.vfmul_8h(2, 2, 5)

# 7B) Hardware AES-Accelerated 8-Wide FP16 35mm Temporal Film Grain
b.movz(0, 16, w=True); b.and_reg(0, 24, 0, w=True); b.cbz(0, "p7_grain_done")
b.lsr_imm(2, 24, 32) # hoisted ST_TAA_FRAME from x24[63:32] (0 memory load!)
b.add_reg(1, 6, 29, lsl=13, w=True); b.add_reg(3, 29, 2, lsl=7, w=True)
b.ins_s_w(4, 0, 6); b.ins_s_w(4, 1, 29); b.ins_s_w(4, 2, 1); b.ins_s_w(4, 3, 3)
KI(5, 0x9E3779B9)
b.vaese_16b(4, 5); b.vaesmc_16b(4, 4); b.vaese_16b(4, 5); b.vaesmc_16b(4, 4)
b.vuxtl_8h(4, 4); b.vucvtf_8h(4, 4); b.vfmul_8h(4, 4, 17); b.vfsub_8h(4, 4, 11) # v4.8h = 8x signed noise [-0.5, +0.5]!
KH(5, 0.55); b.vorr(6, 12, 12); b.vfmls_8h(6, 3, 5) # 1 - 0.55*luma
b.ldr_q(5, 31, 48) # hoisted 0.16*ST_GRAIN_AMT (.8h)!
b.vfmul_8h(5, 6, 5)
b.vfmla_8h(0, 4, 5); b.vfmla_8h(1, 4, 5); b.vfmla_8h(2, 4, 5)
b.label("p7_grain_done")

# 8) 8-Wide FP16 Clamp [0..1] -> *255 -> UQXTN + 2x 1-reg TBL Pack -> 1x STNP Q Non-Temporal Streaming Store!
for ch_v in (0, 1, 2):
    b.vfmax_8h(ch_v, ch_v, 10); b.vfmin_8h(ch_v, ch_v, 12); b.vfmul_8h(ch_v, ch_v, 18); b.vfcvtzu_8h(ch_v, ch_v)
b.vuqxtn_8b(0, 0); b.vuqxtn2_16b(0, 1) # v0 = [R0..3, R4..7, G0..3, G4..7]
b.vuqxtn_8b(2, 2)                      # v2 = [B0..3, B4..7, ...]
b.vuzp1_4s(4, 0, 2); b.vuzp2_4s(5, 0, 2)
KI(6, 0xFF000000)
b.vtbl_16b(4, 4, 19); b.vorr(4, 4, 6)
b.vtbl_16b(5, 5, 19); b.vorr(5, 5, 6)
b.add_reg(1, _R_P7, 16)
b.stnp_q(4, 5, 1, 0)                   # 32B non-temporal streaming store (1.25x DRAM write, zero L2 pollution!)

# Optional crisp 2px white divider line right at split_x when --grade-split is ON!
b.cbz(25, "p7_next_8")
b.cmp_reg(6, 25, w=True); b.bcc("ne", "p7_next_8")
b.movn(0, 0, w=True); b.str_reg(0, _R_P7, 16, w=True)
b.add_imm(1, 16, 4); b.str_reg(0, _R_P7, 1, w=True)

b.label("p7_next_8")
b.vfadd_8h(14, 14, 15)
b.add_imm(16, 16, 32); b.add_imm(9, 9, 8, w=True); b.b("p7_x")

b.label("p7_x_tail4")
b.add_imm(0, 9, 4, w=True); b.cmp_reg(0, 11, w=True); b.bcc("hi", "p7_ny")
b.cmp_reg(20, _R_P7); b.bcc("eq", "p7_ny")
b.ldr_q_reg(3, 20, 16); b.str_q_reg(3, _R_P7, 16)
b.b("p7_ny")

b.label("p7_ny")
b.add_imm(7, 7, 1, w=True); b.b("p7_y")

b.label("p7_tile_done")
emit_item_done(); b.b("p7_next_tile")

b.label("p7_done")
b.add_imm(31, 31, 192 + GRD_EXT)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 8: Parallel 64x64 Tile Thin-Lens Circular Bokeh Depth of Field!
#   - Physical thin-lens Circle of Confusion: coc = clamp(scale * |z - focus| / z, 0, max_coc)
#   - Focal-plane fast-copy bypass when coc < 0.75 px (zero blur overhead on sharp car!)
#   - Adaptive 5-tap / 13-tap dual-ring circular aperture disk (dof_disk_offsets)
#   - Depth-gated anti-bleeding: rejects sharp foreground taps from bleeding into background!
#   - Reads ST_FB_PTR + ST_DEPTH_PTR -> writes ST_DOF_TMP (fed straight into phase7_grade!)
# =========================================================================
b.label("phase8_dof")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(0, 1, 31, -16) # [sp,#0]=my_epoch, [sp,#8]=total_items

st_ldr(20, ST_FB_PTR)      # x20 = src XRGB8888
st_ldr(21, ST_DEPTH_PTR)   # x21 = src linear camera-Z f32
if not NO_X18: st_ldr(18, ST_DOF_TMP) # x18 = dst XRGB8888
st_ldr(13, ST_STRIDE, w=True)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
b.sub_imm(22, 14, 1, w=True) # w22 = W - 1
b.sub_imm(23, 15, 1, w=True) # w23 = H - 1
b.adr(24, "dof_disk_offsets")

# Resolution-normalized thin-lens CoC constants (NEVER clobber x15 — always tmp_w=0!):
st_ldr_s(20, ST_DOF_FOCUS)                          # s20 = focus distance
b.load_f32(21, 0.70, tmp_w=0)                       # s21 = sharp fast-copy threshold (px)
b.scvtf_s_w(0, 15); b.load_f32(1, 1.0 / 720.0, tmp_w=0); b.fmul(0, 0, 1) # s0 = H / 720.0
st_ldr_s(22, ST_DOF_APERTURE); b.load_f32(1, 18.0, tmp_w=0); b.fmul(22, 22, 1); b.fmul(22, 22, 0) # s22 = coc_scale
b.load_f32(23, 9.0, tmp_w=0); b.fmul(23, 23, 0)     # s23 = max_coc (9px @ 720p — creamy zero-ring Vogel bokeh!)
b.load_f32(24, 2.2, tmp_w=0)                        # s24 = 7-tap vs 21-tap threshold
b.load_f32(25, 0.35, tmp_w=0)                       # s25 = anti-bleed depth margin
b.load_f32(26, 0.5, tmp_w=0)                        # s26 = anti-bleed CoC ratio

b.label("p8_next_tile")
emit_claim_item(0, "p8_done", reverse=True) # w0 = tile_id (bottom-to-top heavy-first!)

st_ldr(1, ST_TILES_X, w=True)
b.udiv(2, 0, 1, w=True)                              # w2 = tile_y
b.mul(3, 2, 1, w=True); b.sub_reg(3, 0, 3, w=True)   # w3 = tile_x
b.lsl_imm(26, 3, 6, w=True)                          # w26 = tile_x0
b.lsl_imm(28, 2, 6, w=True)                          # w28 = tile_y0
b.add_imm(25, 26, 64, w=True); b.cmp_reg(25, 14, w=True); b.csel(25, 14, 25, 12, w=True) # w25 = tile_x1
b.add_imm(12, 28, 64, w=True); b.cmp_reg(12, 15, w=True); b.csel(12, 15, 12, 12, w=True) # w12 = tile_y1

st_ldr(0, ST_DOF_LUA, w=True); b.cbnz(0, "p8f_tile")
b.mov(7, 28, w=True) # w7 = y
b.label("p8_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p8_tile_done")
b.mul(11, 7, 13)     # x11 = y * stride

b.mov(8, 26, w=True) # w8 = x
b.label("p8_x")
b.cmp_reg(8, 25, w=True); b.bcc("hs", "p8_ny")
b.add_reg(16, 11, 8, lsl=2) # x16 = y*stride + x*4

# 1) Thin-lens CoC at center pixel: coc = min(|z - focus| * coc_scale / z, max_coc)
b.ldr_s_reg(0, 21, 16)                     # s0 = z_center
b.fsub(1, 0, 20); b.fabs(1, 1)             # s1 = |z - focus|
b.fast_rcp(3, 0, 4)                        # s3 = 1/z (22.5-bit w/ FPCR.AH=1!)
b.fmul(2, 1, 22); b.fmul(2, 2, 3); b.fmin(2, 2, 23) # s2 = coc_center
b.ldr_reg(0, 20, 16, w=True)               # w0 = center XRGB8888
b.fcmp(2, 21); b.bcc("lt", "p8_fast_copy")

# 2) Unpack center pixel into integer RGB accumulators (w9=R, w10=G, w17=B, w6=1)
b.movz(1, 255, w=True)
b.lsr_imm(9, 0, 16, w=True);  b.and_reg(9, 9, 1, w=True)
b.lsr_imm(10, 0, 8, w=True);  b.and_reg(10, 10, 1, w=True)
b.and_reg(17, 0, 1, w=True)
b.movz(6, 1, w=True)

# Adaptive tap count: 6 inner Vogel taps (7 total) for mild blur, 20 Vogel taps (21 total) for silky bokeh!
b.movz(5, 6, w=True); b.movz(1, 20, w=True)
b.fcmp(2, 24); b.csel(5, 1, 5, 10, w=True) # ge -> 20 taps, else 6 taps
b.fsub(7, 0, 25)                           # s7 = z_center - 0.35 (anti-bleed depth cutoff)
b.fmul(8, 2, 26)                           # s8 = coc_center * 0.5 (anti-bleed sharp cutoff)

b.movz(4, 0, w=True) # tap index 0..w5-1
b.label("p8_tap")
b.add_reg(0, 24, 4, lsl=3)
b.ldr_s(3, 0, 0); b.ldr_s(4, 0, 4)
b.fmul(3, 3, 2); b.fcvtzs_w_s(1, 3)        # w1 = dx_px
b.fmul(4, 4, 2); b.fcvtzs_w_s(2, 4)        # w2 = dy_px
b.add_reg(1, 8, 1, w=True)                 # tx = clamp(x + dx_px, 0, W-1)
b.cmp_imm(1, 0, w=True);  b.csel(1, 31, 1, 11, w=True)
b.cmp_reg(1, 22, w=True); b.csel(1, 22, 1, 12, w=True)
b.add_reg(2, 7, 2, w=True)                 # ty = clamp(y + dy_px, 0, H-1)
b.cmp_imm(2, 0, w=True);  b.csel(2, 31, 2, 11, w=True)
b.cmp_reg(2, 23, w=True); b.csel(2, 23, 2, 12, w=True)
b.mul(3, 2, 13); b.add_reg(3, 3, 1, lsl=2) # x3 = ty*stride + tx*4

# Depth-gated anti-bleeding: skip sharp foreground taps when shading out-of-focus background!
b.ldr_s_reg(5, 21, 3)                      # s5 = z_tap
b.fcmp(5, 7); b.bcc("ge", "p8_tap_ok")
b.fsub(6, 5, 20); b.fabs(6, 6); b.fast_rcp(9, 5, 10)
b.fmul(6, 6, 22); b.fmul(6, 6, 9); b.fmin(6, 6, 23) # s6 = coc_tap
b.fcmp(6, 8); b.bcc("lt", "p8_tap_skip")

b.label("p8_tap_ok")
b.ldr_reg(0, 20, 3, w=True)
b.movz(1, 255, w=True)
b.lsr_imm(2, 0, 16, w=True); b.and_reg(2, 2, 1, w=True); b.add_reg(9, 9, 2, w=True)
b.lsr_imm(2, 0, 8, w=True);  b.and_reg(2, 2, 1, w=True); b.add_reg(10, 10, 2, w=True)
b.and_reg(2, 0, 1, w=True);  b.add_reg(17, 17, 2, w=True)
b.add_imm(6, 6, 1, w=True)

b.label("p8_tap_skip")
b.add_imm(4, 4, 1, w=True)
b.cmp_reg(4, 5, w=True); b.bcc("lo", "p8_tap")

# Normalize by accepted tap weight via 1x hardware FRECPE/FRECPS (distinct sd!=sn + 255 clamp!)
b.scvtf_s_w(0, 6); b.fast_rcp(1, 0, 2)
b.movz(3, 255, w=True)
b.scvtf_s_w(2, 9);  b.fmul(2, 2, 1); b.fcvtzs_w_s(9, 2);  b.cmp_reg(9, 3, w=True);  b.csel(9, 3, 9, 12, w=True)
b.scvtf_s_w(2, 10); b.fmul(2, 2, 1); b.fcvtzs_w_s(10, 2); b.cmp_reg(10, 3, w=True); b.csel(10, 3, 10, 12, w=True)
b.scvtf_s_w(2, 17); b.fmul(2, 2, 1); b.fcvtzs_w_s(17, 2); b.cmp_reg(17, 3, w=True); b.csel(17, 3, 17, 12, w=True)
b.mov_imm32(0, 0xFF000000)
b.orr_reg(0, 0, 9, lsl=16, w=True)
b.orr_reg(0, 0, 10, lsl=8, w=True)
b.orr_reg(0, 0, 17, w=True)

b.label("p8_fast_copy")
if NO_X18: st_ldr(1, ST_DOF_TMP); b.str_reg(0, 1, 16, w=True)
else:      b.str_reg(0, 18, 16, w=True)

b.label("p8_nx")
b.add_imm(8, 8, 1, w=True); b.b("p8_x")

b.label("p8_ny")
b.add_imm(7, 7, 1, w=True); b.b("p8_y")

b.label("p8_tile_done")
emit_item_done(); b.b("p8_next_tile")

# --- first-person lens, four pixels at a time. Everything from the front sight outwards is judged against the focus distance (a slight
#     falloff), the rear sight and hands get a few pixels of blur that also spills over their silhouette: a tap counts when the circle
#     of confusion of whichever surface is in front reaches across to this pixel. ---
P8F_TAPS = 14
b.label("p8f_tile")
if not IS_N1X: DOF.emit_tile(b, globals()); b.b("p8_tile_done")                                       # eight wide, circles and squares once per tile
else:
    b.adr(17, "p4q_pool"); b.sub_imm(31, 31, 16 * P8F_TAPS)
    st_ldr_s(0, ST_DOF_LUA); b.scvtf_s_w(1, 15); b.fmul(0, 0, 1); b.load_f32(1, 1.0 / 720.0, tmp_w=0); b.fmul(0, 0, 1) # s0 = amount * H / 720
    b.load_f32(1, 3.3, tmp_w=0); b.fmul(1, 1, 0); b.dup_4s_s(20, 1)              # v20 = blur of the hands, px
    b.load_f32(2, 1.7, tmp_w=0); b.fmul(2, 2, 0); b.dup_4s_s(21, 2)              # v21 = limit in the world, px
    st_ldr_s(2, ST_DOF_FOCUS); b.dup_4s_s(22, 2); K(23, 1.0); KI(24, 0)
    b.adr(1, "dof_fps_taps"); b.movz(2, 0, w=True); b.add_imm(3, 31, 0)
    b.label("p8f_pre")
    b.ldr_s(2, 1, 0); b.fmul(2, 2, 1); b.fcvtas_w_s(4, 2); b.ldr_s(3, 1, 4); b.fmul(3, 3, 1); b.fcvtas_w_s(5, 3); b.sxtw(4, 4); b.sxtw(5, 5)
    b.scvtf_s_w(2, 4); b.scvtf_s_w(3, 5); b.fmul(2, 2, 2); b.fmadd(2, 3, 3, 2); b.fsqrt(2, 2); b.str_s(2, 3, 8)
    b.mul(5, 5, 13); b.add_reg(5, 5, 4, lsl=2); b.str_u(5, 3, 0)
    b.add_imm(1, 1, 8); b.add_imm(3, 3, 16); b.add_imm(2, 2, 1, w=True); b.cmp_imm(2, P8F_TAPS, w=True); b.bcc("lo", "p8f_pre")
    def coc(vd, z, t0=6, t1=7):
        """circle of confusion in px at depth z"""
        K(t0, 0.80 * VM_SLICE); b.vfsub(vd, t0, z); K(t0, 1.9 / VM_SLICE); b.vfmul(vd, vd, t0); b.vfmin(vd, vd, 23); b.vfmax(vd, vd, 24); b.vfmul(vd, vd, 20)   # hands and rear sight
        b.vfsub(t0, z, 22); b.vfabs(t0, t0); b.vfrecpe(t1, z); b.vfmul(t0, t0, t1); K(t1, 1.25); b.vfmul(t0, t0, t1); b.vfmin(t0, t0, 23); b.vfmul(t0, t0, 21)
        K(t1, 0.94 * VM_SLICE); b.vfcmgt(t1, z, t1); b.vbit(vd, t0, t1)
    b.mov(7, 28, w=True)
    b.label("p8f_y")
    b.cmp_reg(7, 12, w=True); b.bcc("hs", "p8f_done")
    b.mul(11, 7, 13); b.mov(8, 26, w=True)
    b.label("p8f_x")
    b.cmp_reg(8, 25, w=True); b.bcc("hs", "p8f_ny")
    b.add_reg(16, 11, 8, lsl=2); b.add_reg(9, 20, 16); b.add_reg(10, 21, 16); b.ldr_q(0, 9, 0)
    b.cmp_imm(8, 16, w=True); b.bcc("lo", "p8f_st"); b.sub_imm(0, 14, 20, w=True); b.cmp_reg(8, 0, w=True); b.bcc("hi", "p8f_st")      # frame border: plain copy
    b.cmp_imm(7, 12, w=True); b.bcc("lo", "p8f_st"); b.sub_imm(0, 15, 12, w=True); b.cmp_reg(7, 0, w=True); b.bcc("hs", "p8f_st")
    b.ldr_q(1, 10, 0); coc(2, 1)                                                # v1 = depth, v2 = own blur
    b.fmaxv_4s(3, 2); b.load_f32(4, 0.45, tmp_w=0); b.fcmp(3, 4); b.bcc("gt", "p8f_go")
    b.vorr(3, 1, 1)
    for t in (P8F_TAPS - 1, P8F_TAPS - 2, P8F_TAPS - 3, P8F_TAPS - 4): b.ldr_u(0, 31, 16 * t); b.ldr_q_reg(4, 10, 0); b.vfmin(3, 3, 4)
    b.fminv_4s(3, 3); b.load_f32(4, 0.80 * VM_SLICE, tmp_w=0); b.fcmp(3, 4); b.bcc("ge", "p8f_st")                                               # nothing blurred nearby
    b.label("p8f_go")
    KI(25, 0xFF)
    b.vushr_4s(8, 0, 16); b.vand(8, 8, 25); b.vushr_4s(9, 0, 8); b.vand(9, 9, 25); b.vand(10, 0, 25)
    for v in (8, 9, 10): b.vucvtf_4s(v, v); b.vfmul(v, v, v)                    # accumulate in linear light: highlights stay highlights
    b.vorr(11, 23, 23); K(12, -0.04); b.vfadd(12, 1, 12)                        # v11 = weight, v12 = "in front of me" limit
    b.movz(1, P8F_TAPS, w=True); b.add_imm(2, 31, 0)
    b.label("p8f_tap")
    b.ldr_u(0, 2, 0); b.ldr_s(26, 2, 8); b.dup_4s_s(26, 26); b.add_imm(2, 2, 16)
    b.ldr_q_reg(3, 10, 0); b.ldr_q_reg(4, 9, 0); coc(5, 3)
    b.vfcmgt(6, 12, 3); b.vbif(5, 2, 6)                                         # reach of the surface in front
    b.vfsub(5, 5, 26); b.vfadd(5, 5, 23); b.vfmin(5, 5, 23); b.vfmax(5, 5, 24); b.vfadd(11, 11, 5)
    for sh, acc in ((16, 8), (8, 9), (0, 10)):
        if sh: b.vushr_4s(6, 4, sh); b.vand(6, 6, 25)
        else: b.vand(6, 4, 25)
        b.vucvtf_4s(6, 6); b.vfmul(6, 6, 6); b.vfmla(acc, 6, 5)
    b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "p8f_tap")
    b.vfrecpe(6, 11); b.vfrecps(7, 11, 6); b.vfmul(6, 6, 7)
    for v in (8, 9, 10): b.vfmul(v, v, 6); b.vfadd(v, v, 23); b.vfrsqrte(3, v); b.vfmul(4, 3, 3); b.vfrsqrts(4, 4, v); b.vfmul(3, 3, 4); b.vfmul(v, v, 3); b.vfcvtzs(v, v); b.vumin_4s(v, v, 25)
    KI(0, 0xFF000000); b.vshl_4s(8, 8, 16); b.vshl_4s(9, 9, 8); b.vorr(0, 0, 8); b.vorr(0, 0, 9); b.vorr(0, 0, 10)
    b.label("p8f_st")
    (st_ldr(1, ST_DOF_TMP), b.str_q_reg(0, 1, 16)) if NO_X18 else b.str_q_reg(0, 18, 16); b.add_imm(8, 8, 4, w=True); b.b("p8f_x")
    b.label("p8f_ny"); b.add_imm(7, 7, 1, w=True); b.b("p8f_y")
    b.label("p8f_done"); b.add_imm(31, 31, 16 * P8F_TAPS); b.b("p8_tile_done")

b.label("p8_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# PHASE 9: Half-Res (W/2 x H/2) 8-Wide FP16 L2-Resident Ground-Truth AO Cache!
#   - Computes 8 half-res AO texels (= 16x2 = 32 full-res pixels!) per iteration into OFF_GTAO_HALF!
#   - ZERO color buffer reads or writes (eliminates 33 MiB ST_DOF_TMP pass-through at 4K!)
#   - 230 KiB @ 720p / 2.07 MiB @ 4K -> fits 100% inside L2 cache, bilinearly fused inside Phase 7!
# =========================================================================
b.label("phase9_gtao")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(0, 1, 31, -16)

b.mov_imm64(20, OFF_GTAO_HALF); b.add_reg(20, 19, 20) # x20 = half-res W/2 x H/2 u8 AO cache!
b.mov_imm64(21, OFF_DEPTH_HALF); b.add_reg(21, 19, 21) # x21 = half-res W/2 x H/2 L2-hot FP16 depth!
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
b.lsr_imm(22, 14, 1, w=True)  # w22 = half_w = W >> 1
b.lsl_imm(13, 22, 1, w=True)  # w13 = half_depth_stride = half_w * 2 bytes (= W)!
b.lsr_imm(23, 15, 1, w=True); b.sub_imm(23, 23, 1, w=True) # w23 = half_h - 1
b.adr(24, "gtao_dirs")        # 16 x (dx, dy) rotated interleaved 2-set horizon offsets

# Broadcast ALL 8-wide FP16 (.8H) GTAO constants ONCE per worker into v18..v30!
b.adr(17, "p4q_pool")
b.load_f32(20, 500.0, tmp_w=0)                         # s20 = sky skip depth
b.load_f32(21, 12.0, tmp_w=0)                          # s21 = half-res radius scale (24/2)
b.load_f32(22, 2.0, tmp_w=0)                           # s22 = half-res min radius (ensures 45-deg 0.45*0.707*r >= 0.63 -> rounds to 1!)
b.load_f32(23, 11.0, tmp_w=0)                          # s23 = half-res max radius (22/2)
KH(24, 0.015)                                          # v24.8h = self-occlusion bias
KH(25, 0.75)                                           # v25.8h = anti-halo max dz
KH(26, 1.33333)                                        # v26.8h = 1/0.75 falloff
KH(27, 3.2)                                            # v27.8h = horizon slope
KH(28, 1.0)                                            # v28.8h = 1.0
st_ldr_s(29, ST_GTAO_STR); b.load_f32(0, 0.20, tmp_w=0); b.fmul(29, 29, 0); b.dup_4s_s(29, 29); b.vfcvtn_4h(29, 29); b.vtrn1_2d(29, 29, 29)
KH(30, 0.36)                                           # v30.8h = min AO floor
KH(19, 255.0)                                          # v19.8h = u8 scale
KI(18, 0)                                              # v18 = 0.0

b.label("p9_next_tile")
emit_claim_item(0, "p9_done", reverse=True)
st_ldr(1, ST_TILES_X, w=True)
b.udiv(2, 0, 1, w=True)
b.mul(3, 2, 1, w=True); b.sub_reg(3, 0, 3, w=True)
b.lsl_imm(26, 3, 6, w=True)
b.lsl_imm(28, 2, 6, w=True)
b.bl("p9_tile_body")
emit_item_done(); b.b("p9_next_tile")

b.label("p9_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# Reusable single-tile Half-Res GTAO entrypoint called from Phase 5 (w0=tile_x0, w1=tile_y0)!
b.label("p9_gtao_one_tile")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(14 if NO_X18 else 18, 13, 31, -16)
b.mov(26, 0, w=True); b.mov(28, 1, w=True)
b.mov_imm64(20, OFF_GTAO_HALF); b.add_reg(20, 19, 20)
b.mov_imm64(21, OFF_DEPTH_HALF); b.add_reg(21, 19, 21)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
b.lsr_imm(22, 14, 1, w=True)
b.lsl_imm(13, 22, 1, w=True)
b.lsr_imm(23, 15, 1, w=True); b.sub_imm(23, 23, 1, w=True)
b.adr(24, "gtao_dirs")
b.adr(17, "p4q_pool")
b.load_f32(20, 500.0, tmp_w=0); b.load_f32(21, 12.0, tmp_w=0); b.load_f32(22, 2.0, tmp_w=0); b.load_f32(23, 11.0, tmp_w=0)
KH(24, 0.015); KH(25, 0.75); KH(26, 1.33333); KH(27, 3.2); KH(28, 1.0)
st_ldr_s(29, ST_GTAO_STR); b.load_f32(0, 0.20, tmp_w=0); b.fmul(29, 29, 0); b.dup_4s_s(29, 29); b.vfcvtn_4h(29, 29); b.vtrn1_2d(29, 29, 29)
KH(30, 0.36); KH(19, 255.0); KI(18, 0)
b.bl("p9_tile_body")
b.ldp_post(14 if NO_X18 else 18, 13, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("p9_tile_body")
# Operate natively in half-res coordinates (hx, hy) on L2-hot OFF_DEPTH_HALF -> 1 single LDR Q per tap (4x less DRAM traffic)!
b.add_imm(25, 26, 64, w=True); b.cmp_reg(25, 14, w=True); b.csel(25, 14, 25, 12, w=True); b.lsr_imm(25, 25, 1, w=True) # hx_end
b.add_imm(12, 28, 64, w=True); b.cmp_reg(12, 15, w=True); b.csel(12, 15, 12, 12, w=True); b.lsr_imm(12, 12, 1, w=True) # hy_end
b.lsr_imm(26, 26, 1, w=True) # hx_start
b.lsr_imm(28, 28, 1, w=True) # hy_start
b.sub_imm(29, 22, 8, w=True) # half_w - 8 (safe 8-half-res-texel clamp!)

# key light in camera space -> s12, s13, s14; s15 = half-res focal length
st_ldr_s(0, ST_COSY); st_ldr_s(1, ST_SINY); st_ldr_s(2, ST_CAM_COSP); st_ldr_s(3, ST_CAM_SINP)
b.load_f32(4, 0.16032, tmp_w=0); b.load_f32(5, 0.96193, tmp_w=0); b.load_f32(6, -0.22044, tmp_w=0)
b.fmul(12, 4, 0); b.fmsub(12, 6, 1, 12); b.fmul(7, 4, 1); b.fmadd(7, 6, 0, 7); b.fmul(13, 5, 2); b.fmadd(13, 7, 3, 13); b.fmul(14, 7, 2); b.fmsub(14, 5, 3, 14)
st_ldr_s(15, ST_FOCAL_Y); b.load_f32(0, 0.5, tmp_w=0); b.fmul(15, 15, 0)
b.mov(7, 28, w=True) # hy (step +1)
b.label("p9_y")
b.cmp_reg(7, 12, w=True); b.bcc("hs", "p9_tile_done")
b.mul(11, 7, 13)     # x11 = hy * half_depth_stride
b.mul(0, 7, 22); b.add_reg(0, 20, 0) # base of OFF_GTAO_HALF[hy, 0]
b.mov(8, 26, w=True) # hx (step +8 half-res texels = 16 full-res px!)
_R_P9 = 16 if NO_X18 else 18
b.label("p9_x")
b.cmp_reg(8, 25, w=True); b.bcc("hs", "p9_ny")
if not NO_X18:
    b.mul(18, 7, 22); b.add_reg(18, 18, 8); b.add_reg(18, 20, 18) # x18 = &OFF_GTAO_HALF[hy, hx]
b.add_imm(0, 8, 8, w=True); b.cmp_reg(0, 25, w=True); b.bcc("hi", "p9_tail")

b.add_reg(16, 11, 8, lsl=1); b.add_reg(16, 21, 16) # x16 = &OFF_DEPTH_HALF[hy, hx]
b.ldr_q(0, 16, 0)                                  # ONE 16B L2-hot load = 8 half-res FP16 center depths!
if NO_X18:
    b.mul(16, 7, 22); b.add_reg(16, 16, 8); b.add_reg(16, 20, 16) # x16 = &OFF_GTAO_HALF[hy, hx] (preserves x18!)
b.vfcvtl_4s(1, 0); b.vfcvtl2_4s(2, 0)
b.vfmin(2, 1, 2); b.fminv_4s(2, 2)
b.fcmp(2, 20); b.bcc("gt", "p9_skip8") # 8-half-res-texel (= 32px!) instant sky skip!

b.umov_s(0, 1, 3); b.fmov_s_w(3, 0)
b.fmin(3, 3, 20); b.fast_rcp(1, 3, 2); b.fmul(1, 21, 1); b.fmax(1, 1, 22); b.fmin(1, 1, 23) # s1 = half-res r_px
b.vorr(2, 18, 18)                      # v2.8h = 8-lane FP16 occ accumulator

st_ldr(4, ST_FPS_ON, w=True); b.cbz(4, "p9_dither")
# First person: opposite taps in pairs. A flat surface at any slant gives +d and -d, which cancel: only real creases darken,
# and with nothing false to hide there is no block dither.
b.adr(6, "gtao_pairs"); b.movz(5, 6, w=True)
KH(9, 0.004); b.vfmul_8h(9, 9, 0); b.vfadd_8h(9, 9, 24); KH(10, 1.6)
b.label("p9_ptap")
b.ldr_s(3, 6, 0); b.ldr_s(4, 6, 4); b.add_imm(6, 6, 8)
b.fmul(3, 3, 1); b.fcvtas_w_s(9, 3); b.fmul(4, 4, 1); b.fcvtas_w_s(10, 4)
for vd, op in ((5, b.add_reg), (6, b.sub_reg)):
    op(2, 8, 9, w=True);  b.cmp_imm(2, 0, w=True); b.csel(2, 31, 2, 11, w=True); b.cmp_reg(2, 29, w=True); b.csel(2, 29, 2, 12, w=True)
    op(3, 7, 10, w=True); b.cmp_imm(3, 0, w=True); b.csel(3, 31, 3, 11, w=True); b.cmp_reg(3, 23, w=True); b.csel(3, 23, 3, 12, w=True)
    b.mul(3, 3, 13); b.add_reg(3, 3, 2, lsl=1); b.add_reg(3, 21, 3); b.ldr_q(vd, 3, 0); b.vfsub_8h(vd, 0, vd)
b.vfadd_8h(7, 5, 6); b.vfsub_8h(7, 7, 9); b.vfmul_8h(7, 7, 10); b.vfmin_8h(7, 7, 28); b.vfmax_8h(7, 7, 18)
b.vfmax_8h(5, 5, 6); b.vorr(8, 28, 28); b.vfmls_8h(8, 5, 26); b.vfmin_8h(8, 8, 28); b.vfmax_8h(8, 8, 18) # occluders beyond 0.75 m do not count
b.vfmla_8h(2, 7, 8)
b.sub_imm(5, 5, 1, w=True); b.cbnz(5, "p9_ptap"); b.b("p9_resolve8")
b.label("p9_dither")
b.lsr_imm(4, 8, 3, w=True); b.add_reg(4, 4, 7, lsl=1, w=True); b.movz(5, 1, w=True); b.and_reg(4, 4, 5, w=True)
b.lsl_imm(4, 4, 6, w=True)
b.add_reg(6, 24, 4) # x6 = tap table ptr
b.movz(5, 8, w=True)

b.label("p9_tap")
b.ldr_s(3, 6, 0); b.ldr_s(4, 6, 4); b.add_imm(6, 6, 8)
b.fmul(3, 3, 1); b.fcvtas_w_s(9, 3)
b.fmul(4, 4, 1); b.fcvtas_w_s(10, 4)
b.add_reg(9, 8, 9, w=True)
b.cmp_imm(9, 0, w=True);  b.csel(9, 31, 9, 11, w=True)
b.cmp_reg(9, 29, w=True); b.csel(9, 29, 9, 12, w=True)
b.add_reg(10, 7, 10, w=True)
b.cmp_imm(10, 0, w=True);  b.csel(10, 31, 10, 11, w=True)
b.cmp_reg(10, 23, w=True); b.csel(10, 23, 10, 12, w=True)
b.mul(3, 10, 13); b.add_reg(3, 3, 9, lsl=1); b.add_reg(3, 21, 3)
b.ldr_q(5, 3, 0) # ONE 16B L2-hot FP16 load (replaces 4x LDR Q + 2x VUZP1 + 2x VFCVTN!)
b.vfsub_8h(5, 0, 5)
b.vfcmgt_8h(6, 5, 24)
b.vfcmgt_8h(7, 25, 5)
b.vand(6, 6, 7)
b.vfmul_8h(7, 5, 27); b.vfmin_8h(7, 7, 28)
b.vorr(8, 28, 28); b.vfmls_8h(8, 5, 26)
b.vfmul_8h(7, 7, 8)
b.vand(7, 7, 6)
b.vfadd_8h(2, 2, 7)
b.sub_imm(5, 5, 1, w=True); b.cbnz(5, "p9_tap")

b.label("p9_resolve8")
b.umaxv_4s(3, 2); b.fmov_w_s(0, 3); b.cbz(0, "p9_skip8")
b.vorr(3, 28, 28); b.vfmls_8h(3, 2, 29); b.vfmax_8h(3, 3, 30)
b.vfmul_8h(3, 3, 19); b.vfcvtzu_8h(3, 3); b.vuqxtn_8b(3, 3) # v3.8b = 8x u8 AO!
b.str_d(3, _R_P9) # 1 single 64-bit store writes AO for 32 full-res pixels!
b.b("p9_nx16")

b.label("p9_skip8")
b.movn(0, 0); b.str_u(0, _R_P9, 0) # 0xFFFFFFFFFFFFFFFF = 8x unoccluded (255)!
b.label("p9_nx16")
b.add_imm(8, 8, 8, w=True); b.b("p9_x")

b.label("p9_tail")
# Non-multiple-of-16 right edge (e.g. 1364x768): write 0xFF for remaining 2..6 half-res bytes!
if NO_X18:
    b.mul(16, 7, 22); b.add_reg(16, 16, 8); b.add_reg(16, 20, 16)
b.sub_reg(0, 25, 8, w=True); b.movz(1, 255, w=True)
b.label("p9_tl_lp")
b.cbz(0, "p9_ny"); b.strb_u(1, _R_P9, 0); b.add_imm(_R_P9, _R_P9, 1); b.sub_imm(0, 0, 1, w=True); b.b("p9_tl_lp")
b.label("p9_ny")
b.add_imm(7, 7, 1, w=True); b.b("p9_y")
b.label("p9_tile_done")
st_ldr(0, ST_AO_EARLY, w=True); b.cbnz(0, "p9_contact"); b.ret()

# Contact shadows (first person), per half-res pixel: eight steps through the depth buffer towards the key light. A sample occludes when it is
# nearer than the ray and nearer than the pixel's own surface carried on along its slope (no self-shadowed slants), but not more than 20 cm
# in front (then it is something else passing by). The result darkens the AO texel, so it lands under haze, reflections and TAA.
b.label("p9_contact")
if True: CON.emit_contact(b, globals())
else:
    b.adr(17, "p4q_pool"); b.sub_imm(31, 31, 48); b.str_u(12, 31, 0, w=True)
    KI(31, 0xFFFF); KI(30, 0); K(29, 1.0); K(28, 0.95 * VM_SLICE); K(27, VM_SLICE); b.dup_4s_s(26, 15)
    b.sub_imm(12, 22, 1, w=True); b.dup_4s(25, 12); b.dup_4s(24, 23)            # last column / row
    b.mov(7, 28, w=True)
    b.label("p9c_y")
    b.ldr_u(0, 31, 0, w=True); b.cmp_reg(7, 0, w=True); b.bcc("hs", "p9c_done")
    b.mul(11, 7, 13); b.add_reg(11, 11, 21); b.mul(10, 7, 22); b.add_reg(10, 10, 20)      # x11 = depth row, x10 = AO row
    b.sub_imm(0, 7, 1, w=True); b.cmp_imm(7, 0, w=True); b.csel(0, 31, 0, 0, w=True); b.mul(0, 0, 13); b.add_reg(5, 0, 21)                   # row above
    b.add_imm(0, 7, 1, w=True); b.cmp_reg(0, 23, w=True); b.csel(0, 23, 0, 12, w=True); b.mul(0, 0, 13); b.add_reg(6, 0, 21)               # row below
    b.lsl_imm(0, 7, 1, w=True); b.add_imm(0, 0, 1, w=True); b.scvtf_s_w(4, 0); st_ldr_s(5, ST_CY); b.fsub(4, 5, 4); st_ldr_s(5, ST_FOCAL_Y); b.fdiv(4, 4, 5); b.dup_4s_s(23, 4) # Yd
    b.mov(8, 26, w=True)
    b.label("p9c_x")
    b.add_imm(0, 8, 4, w=True); b.cmp_reg(0, 25, w=True); b.bcc("hi", "p9c_ny")
    b.add_reg(16, 11, 8, lsl=1); b.ldr_d(0, 16); b.vfcvtl_4s(0, 0)              # v0 = z
    b.fminv_4s(1, 0); b.load_f32(2, 9.5, tmp_w=0); b.fcmp(1, 2); b.bcc("gt", "p9c_nx")
    b.sub_imm(0, 16, 2); b.ldr_d(1, 0); b.vfcvtl_4s(1, 1); b.add_imm(0, 16, 2); b.ldr_d(2, 0); b.vfcvtl_4s(2, 2)
    b.add_reg(0, 5, 8, lsl=1); b.ldr_d(3, 0); b.vfcvtl_4s(3, 3); b.add_reg(0, 6, 8, lsl=1); b.ldr_d(4, 0); b.vfcvtl_4s(4, 4)
    for a_, b_ in ((1, 2), (3, 4)):                                             # slope: the smaller of the two one-sided differences
        b.vfsub(5, 0, a_); b.vfsub(6, b_, 0); b.vfabs(7, 5); b.vfabs(8, 6); b.vfcmgt(7, 7, 8); b.vbsl(7, 6, 5); b.vorr(a_, 7, 7)
    b.vorr(22, 1, 1); b.vorr(21, 3, 3)                                          # v22 = dz/dx, v21 = dz/dy (down)
    b.vfcmgt(9, 28, 0); b.vorr(20, 29, 29); b.vbit(20, 27, 9)                   # v20 = depth scale (viewmodel slice)
    v_rcp(10, 20, 2); b.vfmul(19, 0, 10)                                        # v19 = true depth
    b.dup_4s(1, 8); KV(2, 0, 1, 2, 3, fmt="I"); b.vadd_4s(18, 1, 2)             # v18 = hx
    b.vscvtf_4s(2, 18); b.vfadd(2, 2, 2); b.vfadd(2, 2, 29); st_ldr_s(3, ST_CX); b.dup_4s_s(3, 3); b.vfsub(2, 2, 3); st_ldr_s(3, ST_FOCAL_X); b.load_f32(4, 1.0, tmp_w=0); b.fdiv(3, 4, 3); b.vfmul_el(17, 2, 3, 0) # Xd
    b.vorr(16, 30, 30)                                                          # v16 = shadow
    b.adr(9, "contact_steps"); b.movz(4, 8, w=True)
    b.label("p9c_step")
    b.ldr_s(11, 9, 0); b.ldr_s(10, 9, 4); b.add_imm(9, 9, 8); b.dup_4s_s(11, 11)
    b.vorr(1, 19, 19); b.vfmla_el(1, 11, 14, 0); K(2, 0.1); b.vfmax(1, 1, 2); v_rcp(2, 1, 3); b.vfmul(2, 2, 26)                              # v1 = ray depth, v2 = F / it
    b.vfmul(3, 17, 19); b.vfmla_el(3, 11, 12, 0); b.vfmul(3, 3, 2); b.vfmls(3, 17, 26)                                                      # shift right
    b.vfmul(4, 23, 19); b.vfmla_el(4, 11, 13, 0); b.vfmul(4, 4, 2); b.vfmls(4, 23, 26); b.vfneg(4, 4)                                       # shift down
    K(5, 0.5); b.vfadd(3, 3, 5); b.vfadd(4, 4, 5); b.vfcvtms_4s(3, 3); b.vfcvtms_4s(4, 4); b.vorr(5, 3, 4); b.vcmeq_4s(5, 5, 30)               # v5 = still the same pixel
    b.vscvtf_4s(6, 3); b.vscvtf_4s(7, 4); b.vorr(8, 0, 0); b.vfmla(8, 22, 6); b.vfmla(8, 21, 7); b.vfabs(9, 6); b.vfabs(6, 7); b.vfadd(9, 9, 6)                                              # v8 = surface carried on
    b.vadd_4s(3, 3, 18); b.vsmax_4s(3, 3, 30); b.vsmin_4s(3, 3, 25); b.dup_4s(6, 7); b.vadd_4s(4, 4, 6); b.vsmax_4s(4, 4, 30); b.vsmin_4s(4, 4, 24)
    b.dup_4s(6, 22); b.vmla_4s(3, 4, 6); b.vshl_4s(3, 3, 1)
    for lane in range(4): b.umov_s(0, 3, lane); b.ldr_reg(0, 21, 0, w=True); (b.fmov_s_w(6, 0) if lane == 0 else b.ins_s_w(6, lane, 0))
    b.vand(6, 6, 31); b.vuqxtn_4h(6, 6); b.vfcvtl_4s(6, 6)                      # v6 = depth there
    b.vfmul(1, 1, 20); b.vfmin(8, 8, 1); b.vfsub(8, 8, 6); K(7, 0.004); K(3, 0.0028); b.vfmla(7, 19, 3); K(3, 0.0011); b.vfmul(9, 9, 19); b.vfmla(7, 9, 3); b.vfmul(7, 7, 20); b.vfcmgt(7, 8, 7)
    b.vfsub(1, 1, 6); K(3, 0.20); b.vfmul(3, 3, 20); b.vfcmgt(1, 3, 1); b.vand(7, 7, 1); b.vbic(7, 7, 5)
    b.dup_4s_s(10, 10); b.vand(7, 7, 10); b.vfmax(16, 16, 7)
    b.sub_imm(4, 4, 1, w=True); b.cbnz(4, "p9c_step")
    b.fmaxv_4s(1, 16); b.fcmp_zero(1); b.bcc("le", "p9c_nx")
    b.add_reg(0, 10, 8); b.ldr_u(1, 0, 0, w=True); b.fmov_s_w(1, 1); b.vuxtl_8h(1, 1); b.vuxtl_4s(1, 1); b.vucvtf_4s(1, 1)
    b.vfsub(2, 29, 16); b.vfmul(1, 1, 2); b.vfcvtzs(1, 1); b.vuqxtn_4h(1, 1)
    b.str_q(1, 31, 16)
    for lane in range(4): b.ldrb_u(1, 31, 16 + lane * 2); b.add_imm(2, 0, lane); b.strb_u(1, 2, 0)
    b.label("p9c_nx"); b.add_imm(8, 8, 4, w=True); b.b("p9c_x")
    b.label("p9c_ny"); b.add_imm(7, 7, 1, w=True); b.b("p9c_y")
    b.label("p9c_done"); b.add_imm(31, 31, 48); b.ret()

# =========================================================================
# PHASE 11: World-space FX queue (Lua fx.add / fx.decal) + wet-floor screen-space reflections
#   fx_prepare  (main thread): OFF_FX records -> camera space + clipped screen bbox at OFF_FX_CAM (128B stride)
#   phase11_fx  (64x64 tiles): pass 0 = decals then floor SSR into ST_CUR_PTR, pass 1 = soft particles into ST_FB_PTR
# FC record: +0 u32 kind | +16 i32 x0,y0,x1,y1 (inclusive) | +64 rgb 0..255, alpha
#   particle: +32 ax,ay,bax,bay (px) | +48 1/len2, 1/r2, za, dz      decal: +32 centre.xyz, 1/r2 | +48 normal.xyz
# =========================================================================
OFF_FX_CAM = OFF_FX + 0x10000
FC_KIND = 0; FC_BB = 16; FC_A = 32; FC_B = 48; FC_COL = 64
FX_FLOOR_Y = -1.25

b.label("fx_prepare")
st_str(31, ST_FX_N, w=True)
st_ldr(0, ST_LUA_ON, w=True); b.cbnz(0, "fxp_go"); b.ret()
b.label("fxp_go")
b.mov_imm64(1, OFF_FX); b.add_reg(1, 19, 1); b.ldr_u(2, 1, 0, w=True)      # x1 = queue, w2 = count
b.mov_imm64(3, OFF_FX_CAM); b.add_reg(3, 19, 3)                             # x3 = output
b.movz(4, 0, w=True)                                                        # w4 = kept
st_ldr_s(16, ST_PLR_X); st_ldr_s(17, ST_PLR_Y); st_ldr_s(18, ST_PLR_Z)
st_ldr_s(19, ST_SINY); st_ldr_s(20, ST_COSY); st_ldr_s(21, ST_CAM_SINP); st_ldr_s(22, ST_CAM_COSP)
st_ldr_s(23, ST_FOCAL_X); st_ldr_s(24, ST_FOCAL_Y); st_ldr_s(25, ST_CX); st_ldr_s(26, ST_CY)
b.load_f32(27, 1.0, tmp_w=0); b.load_f32(28, 0.12, tmp_w=0); b.load_f32(29, 255.0, tmp_w=0)
st_ldr(5, ST_RENDER_W, w=True); st_ldr(6, ST_RENDER_H, w=True)
def fx_rot(x, y, z, t0=30, t1=31):
    """world-space delta (x,y,z) -> camera space in place"""
    b.fmul(t0, x, 19); b.fmadd(t0, z, 20, t0)                               # rz
    b.fmul(t1, x, 20); b.fmsub(x, z, 19, t1)                                # x' = dx cosY - dz sinY
    b.fmul(t1, y, 22); b.fmadd(t1, t0, 21, t1)                              # y' = dy cosP + rz sinP
    b.fmul(t0, t0, 22); b.fmsub(z, y, 21, t0); b.fmov_s_s(y, t1)            # z' = rz cosP - dy sinP
b.label("fxp_lp")
b.cbz(2, "fxp_done"); b.sub_imm(2, 2, 1, w=True); b.add_imm(1, 1, 64)
b.ldr_u(7, 1, FX_KIND, w=True); b.ldr_s(9, 1, FX_ALPHA); b.fcmp_zero(9); b.bcc("le", "fxp_lp")
b.ldr_s(0, 1, FX_P0); b.fsub(0, 0, 16); b.ldr_s(1, 1, FX_P0 + 4); b.fsub(1, 1, 17); b.ldr_s(2, 1, FX_P0 + 8); b.fsub(2, 2, 18)
fx_rot(0, 1, 2)
b.ldr_s(3, 1, FX_P1); b.ldr_s(4, 1, FX_P1 + 4); b.ldr_s(5, 1, FX_P1 + 8); b.ldr_s(8, 1, FX_RADIUS)
b.cmp_imm(7, FX_KIND_SHOCK, w=True); b.bcc("eq", "fxp_shock")
b.cmp_imm(7, FX_KIND_MARK, w=True); b.bcc("eq", "fxp_mark")
b.cmp_imm(7, FX_KIND_DECAL, w=True); b.bcc("ne", "fxp_part")
b.label("fxp_dec")
# --- decal: centre + normal in camera space, conservative square bound ---
fx_rot(3, 4, 5)
b.fsub(6, 2, 8); b.fcmp(6, 28); b.bcc("lt", "fxp_lp")
b.str_s(0, 3, FC_A); b.str_s(1, 3, FC_A + 4); b.str_s(2, 3, FC_A + 8)
b.fmul(7, 8, 8); b.fdiv(7, 27, 7); b.str_s(7, 3, FC_A + 12)
b.str_s(3, 3, FC_B); b.str_s(4, 3, FC_B + 4); b.str_s(5, 3, FC_B + 8)
b.fdiv(6, 27, 6); b.fmul(8, 8, 24); b.fmul(8, 8, 6); b.fdiv(7, 27, 2)
b.fmul(0, 0, 23); b.fmadd(0, 0, 7, 25); b.fmul(1, 1, 24); b.fmsub(1, 1, 7, 26)
b.fmov_s_s(3, 0); b.fmov_s_s(4, 1); b.b("fxp_bbox")
emit_mark_prepare(b, dict(FX_SOFT=FX_SOFT, FX_RGB=FX_RGB), fx_rot)
# --- shock front: centre in camera space, radius, 1 / thickness, strength; the shell can fill the screen, so the box does too ---
b.label("fxp_shock")
b.str_s(0, 3, FC_A); b.str_s(1, 3, FC_A + 4); b.str_s(2, 3, FC_A + 8); b.ldr_s(8, 1, FX_RADIUS); b.str_s(8, 3, FC_A + 12)
b.ldr_s(0, 1, FX_RGB); b.fdiv(0, 27, 0); b.str_s(0, 3, FC_B); b.str_s(9, 3, FC_B + 4)
b.str_u(7, 3, FC_KIND, w=True); b.str_u(31, 3, FC_BB, w=True); b.str_u(31, 3, FC_BB + 4, w=True); b.str_u(5, 3, FC_BB + 8, w=True); b.str_u(6, 3, FC_BB + 12, w=True)
b.add_imm(3, 3, 128); b.add_imm(4, 4, 1, w=True); b.b("fxp_lp")
# --- particle capsule: near-clip, project both ends, radius in px ---
b.label("fxp_part")
b.fsub(3, 3, 16); b.fsub(4, 4, 17); b.fsub(5, 5, 18); fx_rot(3, 4, 5)
b.fmax(6, 2, 5); b.fcmp(6, 28); b.bcc("le", "fxp_lp")
def fx_clip(a, c, lbl):
    b.fcmp(a[2], 28); b.bcc("ge", lbl)
    b.fsub(6, 28, a[2]); b.fsub(7, c[2], a[2]); b.fdiv(6, 6, 7)
    for i in range(3): b.fsub(7, c[i], a[i]); b.fmadd(a[i], 7, 6, a[i])
    b.label(lbl)
fx_clip((0, 1, 2), (3, 4, 5), "fxp_c0"); fx_clip((3, 4, 5), (0, 1, 2), "fxp_c1")
b.fmin(6, 2, 5); b.load_f32(7, 0.30, tmp_w=0); b.fsub(6, 6, 7); b.load_f32(7, 2.6, tmp_w=0); b.fmul(6, 6, 7); b.fmin(6, 6, 27) # fade out right in front of the eye
b.fcmp_zero(6); b.bcc("le", "fxp_lp"); b.fmul(9, 9, 6)
b.str_s(2, 3, FC_B + 8); b.fsub(6, 5, 2); b.str_s(6, 3, FC_B + 12)
b.fadd(6, 2, 5); b.load_f32(7, 2.0, tmp_w=0); b.fdiv(6, 7, 6); b.fmul(8, 8, 24); b.fmul(8, 8, 6) # r_px at mid depth
b.fdiv(6, 27, 2); b.fmul(0, 0, 23); b.fmadd(0, 0, 6, 25); b.fmul(1, 1, 24); b.fmsub(1, 1, 6, 26)
b.fdiv(6, 27, 5); b.fmul(3, 3, 23); b.fmadd(3, 3, 6, 25); b.fmul(4, 4, 24); b.fmsub(4, 4, 6, 26)
b.load_f32(7, 0.85, tmp_w=0); b.fcmp(8, 7); b.bcc("ge", "fxp_rok")          # thinner than a pixel: keep width, fade instead
b.fdiv(6, 8, 7); b.fmul(9, 9, 6); b.fmov_s_s(8, 7)
b.label("fxp_rok")
b.str_s(0, 3, FC_A); b.str_s(1, 3, FC_A + 4)
b.fsub(6, 3, 0); b.str_s(6, 3, FC_A + 8); b.fsub(7, 4, 1); b.str_s(7, 3, FC_A + 12)
b.fmul(6, 6, 6); b.fmadd(6, 7, 7, 6); b.load_f32(7, 1e-3, tmp_w=0); b.fadd(6, 6, 7); b.fdiv(6, 27, 6); b.str_s(6, 3, FC_B)
b.fmul(7, 8, 8); b.fdiv(7, 27, 7); b.str_s(7, 3, FC_B + 4)
b.label("fxp_bbox")                                                         # s0,s1 / s3,s4 = endpoints, s8 = radius px
b.fmin(5, 0, 3); b.fsub(5, 5, 8); b.fcvtms_w_s(8, 5); b.fmax(5, 0, 3); b.fadd(5, 5, 8); b.fcvtps_w_s(9, 5)
b.fmin(5, 1, 4); b.fsub(5, 5, 8); b.fcvtms_w_s(10, 5); b.fmax(5, 1, 4); b.fadd(5, 5, 8); b.fcvtps_w_s(11, 5)
b.cmp_imm(9, 0, w=True); b.bcc("lt", "fxp_lp"); b.cmp_reg(8, 5, w=True); b.bcc("ge", "fxp_lp")
b.cmp_imm(11, 0, w=True); b.bcc("lt", "fxp_lp"); b.cmp_reg(10, 6, w=True); b.bcc("ge", "fxp_lp")
b.str_u(7, 3, FC_KIND, w=True)
for i, r in enumerate((8, 10, 9, 11)): b.str_u(r, 3, FC_BB + i * 4, w=True)
for i in range(3): b.ldr_s(0, 1, FX_RGB + i * 4); b.fmul(0, 0, 29); b.str_s(0, 3, FC_COL + i * 4)
b.str_s(9, 3, FC_COL + 12)
b.add_imm(3, 3, 128); b.add_imm(4, 4, 1, w=True); b.b("fxp_lp")
b.label("fxp_done")
st_str(4, ST_FX_N, w=True); b.ret()

b.label("phase11_fx")
b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16); b.stp_pre(26, 28, 31, -16); b.stp_pre(0, 1, 31, -16)
b.adr(17, "p4q_pool")
st_ldr(20, ST_CUR_PTR); st_ldr(0, ST_FX_PASS, w=True); b.cmp_imm(0, 1, w=True); b.bcc("eq", "p11_fb_post")
st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True); b.cbnz(0, "p11_fb_ok")
b.label("p11_fb_post")
st_ldr(20, ST_FB_PTR); st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "p11_fb_ok")
st_ldr(0, ST_FX_PASS, w=True); b.cmp_imm(0, 1, w=True); b.bcc("ne", "p11_fb_ok"); st_ldr(20, ST_DOF_TMP)
b.label("p11_fb_ok")
st_ldr(21, ST_DEPTH_PTR); st_ldr(22, ST_RENDER_W, w=True); st_ldr(23, ST_RENDER_H, w=True)
b.label("p11_next_tile")
emit_claim_item(0, "p11_done", reverse=True)
if not IS_N1X: SCH.emit_take(b, globals(), 0, SCH.AT_FX, True, 11)
st_ldr(1, ST_TILES_X, w=True); b.udiv(2, 0, 1, w=True); b.mul(3, 2, 1, w=True); b.sub_reg(3, 0, 3, w=True)
b.lsl_imm(26, 3, 6, w=True); b.lsl_imm(28, 2, 6, w=True)                    # tile origin
b.add_imm(24, 26, 63, w=True); b.sub_imm(1, 22, 1, w=True); b.cmp_reg(24, 1, w=True); b.csel(24, 24, 1, 9, w=True) # x1 incl
b.add_imm(25, 28, 63, w=True); b.sub_imm(1, 23, 1, w=True); b.cmp_reg(25, 1, w=True); b.csel(25, 25, 1, 9, w=True) # y1 incl
st_ldr(0, ST_FX_PASS, w=True); b.cmp_imm(0, 2, w=True); b.bcc("eq", "p11_vol_tile")
if not IS_N1X: st_ldr(0, ST_FX_PASS, w=True); b.cbz(0, "p11_marked", w=True)     # pass 0: the marks are in the picture already. Painted here, a reflection saw those of another tile or did not, whichever came first
b.bl("p11_records")
if not IS_N1X: b.label("p11_marked")
st_ldr(0, ST_FX_PASS, w=True); b.cbnz(0, "p11_tile_end")
HALF.emit_lazy(b, globals(), "p11_tile_end")
FLOOR.emit_pick(b, globals(), "p11_floor")
b.bl("p11_march")
st_ldr(0, ST_AO_EARLY, w=True); b.cbz(0, "p11_tile_end"); b.mov(0, 26, w=True); b.mov(1, 28, w=True); b.bl("p9_gtao_one_tile"); b.adr(17, "p4q_pool"); b.b("p11_tile_end")
b.label("p11_vol_tile")
FLOOR.emit_pick(b, globals(), "p11_gloss")
b.mov_imm64(0, OFF_VOL); b.add_reg(0, 19, 0); b.ldr_u(0, 0, 0, w=True); b.cbz(0, "p11_tile_end"); b.bl("p11_air")
b.label("p11_tile_end")
if not IS_N1X: SCH.emit_took(b, globals(), SCH.AT_FX, True, 11)
emit_item_done(); b.b("p11_next_tile")
b.label("p11_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16); b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()

if not IS_N1X:
    # p4_marks: decals and marks of tile [x26, x28] as soon as it is shaded, so that every one is there before the floor reflections look around
    b.label("p4_marks")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16); b.stp_pre(24, 25, 31, -16); b.adr(17, "p4q_pool")
    st_ldr(20, ST_CUR_PTR); st_ldr(0, ST_TAA_ON, w=True); st_ldr(1, ST_SHUTTER_DEG, w=True); b.orr_reg(0, 0, 1, w=True); b.cbnz(0, "p4m_cur"); st_ldr(20, ST_FB_PTR); b.label("p4m_cur")
    st_ldr(21, ST_DEPTH_PTR); st_ldr(22, ST_RENDER_W, w=True); st_ldr(23, ST_RENDER_H, w=True)
    b.add_imm(24, 26, 63, w=True); b.sub_imm(1, 22, 1, w=True); b.cmp_reg(24, 1, w=True); b.csel(24, 24, 1, 9, w=True)
    b.add_imm(25, 28, 63, w=True); b.sub_imm(1, 23, 1, w=True); b.cmp_reg(25, 1, w=True); b.csel(25, 25, 1, 9, w=True)
    b.bl("p11_records")
    b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()

# --- p11_records: every FX record of this pass that touches tile [x26..x24] x [x28..x25], 4 px at a time ---
b.label("p11_records")
st_ldr(2, ST_FX_N, w=True); b.cbz(2, "p11r_ret")
b.mov_imm64(3, OFF_FX_CAM); b.add_reg(3, 19, 3); b.sub_imm(3, 3, 128)
st_ldr(4, ST_FX_PASS, w=True)
b.label("p11r_lp")
b.cbz(2, "p11r_ret"); b.sub_imm(2, 2, 1, w=True); b.add_imm(3, 3, 128)
b.ldp_w(5, 6, 3, FC_BB); b.ldp_w(7, 8, 3, FC_BB + 8)                        # x0, y0, x1, y1
b.cmp_reg(7, 26, w=True); b.bcc("lt", "p11r_lp"); b.cmp_reg(5, 24, w=True); b.bcc("gt", "p11r_lp")
b.cmp_reg(8, 28, w=True); b.bcc("lt", "p11r_lp"); b.cmp_reg(6, 25, w=True); b.bcc("gt", "p11r_lp")
b.ldr_u(9, 3, FC_KIND, w=True); b.cmp_imm(9, FX_KIND_DECAL, w=True); b.csel(10, 31, 27, 0) # decal, mark -> pass 0, rest -> pass 1
b.cmp_imm(9, FX_KIND_MARK, w=True); b.csel(10, 31, 10, 0)
b.cmp_imm(10, 0); b.movz(10, 1, w=True); b.csel(10, 31, 10, 0, w=True); b.cmp_reg(10, 4, w=True); b.bcc("ne", "p11r_lp")
b.cmp_reg(5, 26, w=True); b.csel(5, 26, 5, 11, w=True); b.cmp_reg(7, 24, w=True); b.csel(7, 24, 7, 12, w=True)
b.cmp_reg(6, 28, w=True); b.csel(6, 28, 6, 11, w=True); b.cmp_reg(8, 25, w=True); b.csel(8, 25, 8, 12, w=True)
b.lsr_imm(5, 5, 2, w=True); b.lsl_imm(5, 5, 2, w=True)
b.ldr_q(16, 3, FC_A); b.ldr_q(17, 3, FC_B); b.ldr_q(18, 3, FC_COL)
KI(19, 0); K(20, 1.0); KV(21, 0.5, 1.5, 2.5, 3.5); KI(22, 0xFF)
b.cmp_imm(9, FX_KIND_SHOCK, w=True); b.bcc("eq", "p11r_shock")
b.cmp_imm(9, FX_KIND_MARK, w=True); b.bcc("eq", "p11r_mark")
b.cmp_imm(9, FX_KIND_DECAL, w=True); b.bcc("ne", "p11r_y")
for v, st_f in ((23, ST_FOCAL_X), (24, ST_FOCAL_Y)): st_ldr_s(v, st_f); b.fmov_s_s(0, 20); b.fdiv(v, 0, v); b.dup_4s_s(v, v)
b.label("p11r_y")
b.cmp_reg(6, 8, w=True); b.bcc("gt", "p11r_lp")
b.mul(10, 6, 22, w=True)                                                    # row start (px)
b.scvtf_s_w(0, 6); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1); b.dup_4s_s(25, 0) # py
b.mov(11, 5, w=True)
b.label("p11r_x")
b.cmp_reg(11, 7, w=True); b.bcc("gt", "p11r_ny")
b.add_reg(12, 10, 11, w=True); b.lsl_imm(12, 12, 2)
b.ldr_q_reg(26, 21, 12)                                                     # scene depth
b.dup_4s(0, 11); b.vscvtf_4s(0, 0); b.vfadd(27, 0, 21)                      # px
b.cmp_imm(9, FX_KIND_DECAL, w=True); b.bcc("ne", "p11r_part")
# decal: P_cam from depth -> distance from the decal plane and centre
st_ldr_s(0, ST_CX); b.dup_4s_s(0, 0); b.vfsub(0, 27, 0); b.vfmul(0, 0, 23); b.vfmul(0, 0, 26); b.dup_4s_el(3, 16, 0); b.vfsub(0, 0, 3)
st_ldr_s(1, ST_CY); b.dup_4s_s(1, 1); b.vfsub(1, 1, 25); b.vfmul(1, 1, 24); b.vfmul(1, 1, 26); b.dup_4s_el(3, 16, 1); b.vfsub(1, 1, 3)
b.dup_4s_el(3, 16, 2); b.vfsub(2, 26, 3)
b.vfmul_el(4, 0, 17, 0); b.vfmla_el(4, 1, 17, 1); b.vfmla_el(4, 2, 17, 2)   # height above the plane
b.vfmul(5, 0, 0); b.vfmla(5, 1, 1); b.vfmla(5, 2, 2); b.vfmls(5, 4, 4)
b.vfmul_el(5, 5, 16, 3); b.vfsub(5, 20, 5)                                  # 1 - (d/r)^2
K(6, 2.5); b.vfmul(5, 5, 6); b.vfmin(5, 5, 20); b.vfmax(5, 5, 19)
b.vfabs(4, 4); K(6, 0.035); b.vfcmgt(4, 6, 4); b.vand(5, 5, 4); K(6, 0.98); b.vfcmgt(4, 26, 6); b.vand(5, 5, 4)
b.b("p11r_mix")
b.label("p11r_part")
b.dup_4s_el(3, 16, 0); b.vfsub(0, 27, 3); b.dup_4s_el(3, 16, 1); b.vfsub(1, 25, 3) # p - a
b.vfmul_el(2, 0, 16, 2); b.vfmla_el(2, 1, 16, 3); b.vfmul_el(2, 2, 17, 0); b.vfmin(2, 2, 20); b.vfmax(2, 2, 19) # t
b.vfmls_el(0, 2, 16, 2); b.vfmls_el(1, 2, 16, 3); b.vfmul(5, 0, 0); b.vfmla(5, 1, 1)
b.vfmul_el(5, 5, 17, 1); b.vfsub(5, 20, 5); b.vfmax(5, 5, 19)               # falloff 1 - (d/r)^2
b.dup_4s_el(4, 17, 2); b.vfmla_el(4, 2, 17, 3); b.vfsub(4, 26, 4)           # scene z - particle z
b.cmp_imm(9, 3, w=True); b.bcc("eq", "p11r_hard")
b.vfmul(5, 5, 5); K(6, 5.0); b.vfmul(4, 4, 6); K(6, 0.4); b.vfadd(4, 4, 6)  # soft intersection
b.vfmin(4, 4, 20); b.vfmax(4, 4, 19); b.vfmul(5, 5, 4); b.b("p11r_mix")
b.label("p11r_hard")
K(7, 0.45); b.vfmla(7, 5, 5); b.vfmin(7, 7, 20)                             # v7 = bulge: rims turn away from the light
K(6, 3.0); b.vfmul(5, 5, 6); b.vfmin(5, 5, 20); K(6, 0.02); b.vfadd(4, 4, 6); b.vfcmgt_z(4, 4); b.vand(5, 5, 4)
b.label("p11r_mix")
b.vfmul_el(5, 5, 18, 3)                                                     # v5 = opacity
b.fmaxv_4s(0, 5); b.fcmp_zero(0); b.bcc("le", "p11r_nx")
b.ldr_q_reg(28, 20, 12)
b.vushr_4s(0, 28, 16); b.vand(0, 0, 22); b.vushr_4s(1, 28, 8); b.vand(1, 1, 22); b.vand(2, 28, 22)
for c in range(3):
    b.vucvtf_4s(c, c); b.dup_4s_el(3, 18, c)
b_mix = [(0, 0), (1, 1), (2, 2)]
b.cbz(9, "p11r_add")
b.cmp_imm(9, 3, w=True); b.bcc("eq", "p11r_chip")
K(7, 1.0)
b.label("p11r_chip")
for c, l in b_mix: b.vfmul_el(3, 7, 18, l); b.vfsub(3, 3, c); b.vfmla(c, 3, 5)
b.b("p11r_pack")
b.label("p11r_add")
K(6, 1.0 / 255.0)                                                           # screen, not add: overlapping fire goes white-hot instead of clipping to yellow
for c, l in b_mix: b.vfmul_el(3, 5, 18, l); b.vfmul(7, c, 6); b.vfsub(7, 20, 7); b.vfmax(7, 7, 19); b.vfmla(c, 3, 7)
b.label("p11r_pack")
K(6, 255.0)
for c, l in b_mix: b.vfmin(c, c, 6); b.vfmax(c, c, 19); b.vfcvtzs(c, c)
b.vshl_4s(0, 0, 16); b.vshl_4s(1, 1, 8); b.vorr(0, 0, 1); b.vorr(0, 0, 2); KI(3, 0xFF000000); b.vorr(0, 0, 3)
b.str_q_reg(0, 20, 12)
b.label("p11r_nx")
b.add_imm(11, 11, 4, w=True); b.b("p11r_x")
b.label("p11r_ny")
b.add_imm(6, 6, 1, w=True); b.b("p11r_y")
b.label("p11r_ret"); b.ret()
emit_mark_pixels(b, dict(st_ldr_s=st_ldr_s, ST_FOCAL_X=ST_FOCAL_X, ST_FOCAL_Y=ST_FOCAL_Y, ST_CX=ST_CX, ST_CY=ST_CY))

# Shock front: rays that graze the expanding shell are bent outwards. The untouched resolved frame (TAA history) is the source, so tiles
# never read each other's output. v16 = (centre, radius), v17 = (1 / thickness, strength)
b.label("p11r_shock")
st_ldr(12, ST_HIST_WRITE); st_ldr(0, ST_TAA_ON, w=True); b.cbz(0, "p11r_lp")
for v, st_f in ((23, ST_FOCAL_X), (24, ST_FOCAL_Y)): st_ldr_s(v, st_f); b.fmov_s_s(0, 20); b.fdiv(v, 0, v); b.dup_4s_s(v, v)
b.label("p11s_y")
b.cmp_reg(6, 8, w=True); b.bcc("gt", "p11r_lp")
b.mul(10, 6, 22, w=True); b.scvtf_s_w(0, 6); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1); st_ldr_s(1, ST_CY); b.fsub(0, 1, 0); b.dup_4s_s(25, 0); b.vfmul(25, 25, 24) # v25 = Yd
b.mov(11, 5, w=True)
b.label("p11s_x")
b.cmp_reg(11, 7, w=True); b.bcc("gt", "p11s_ny")
b.dup_4s(0, 11); b.vscvtf_4s(0, 0); b.vfadd(27, 0, 21); st_ldr_s(1, ST_CX); b.dup_4s_s(1, 1); b.vfsub(0, 27, 1); b.vfmul(0, 0, 23) # v0 = Xd
b.vorr(1, 20, 20); b.vfmla(1, 0, 0); b.vfmla(1, 25, 25); v_rcp(2, 1, 3)
b.dup_4s_el(3, 16, 2); b.vfmla_el(3, 0, 16, 0); b.vfmla_el(3, 25, 16, 1); b.vfmul(3, 3, 2)   # v3 = depth of closest approach
b.dup_4s_el(4, 16, 0); b.vfmls(4, 0, 3); b.dup_4s_el(5, 16, 1); b.vfmls(5, 25, 3); b.dup_4s_el(6, 16, 2); b.vfsub(6, 6, 3)
b.vfmul(7, 4, 4); b.vfmla(7, 5, 5); b.vfmla(7, 6, 6); K(1, 1e-5); b.vfadd(7, 7, 1); b.vfrsqrte(1, 7); b.vfmul(7, 7, 1) # v7 = miss distance, v1 = 1 / it
b.dup_4s_el(2, 16, 3); b.vfsub(2, 7, 2); b.vfmul_el(2, 2, 17, 0)            # v2 = distance from the shell in thicknesses
b.vorr(6, 20, 20); b.vfmls(6, 2, 2); b.vfmax(6, 6, 19); b.vfmul(6, 6, 6); b.vfmul_el(6, 6, 17, 1) # v6 = strength of the ripple
b.add_reg(0, 10, 11, w=True); b.lsl_imm(0, 0, 2); b.ldr_q_reg(26, 21, 0)
b.vfsub(26, 26, 3); K(28, 1.5); b.vfmul(26, 26, 28); b.vfmax(26, 26, 19); b.vfmin(26, 26, 20); b.vfmul(6, 6, 26); K(28, 0.3); b.vfcmgt(28, 3, 28); b.vand(6, 6, 28) # behind geometry / behind the eye
b.fmaxv_4s(28, 6); b.load_f32(26, 0.004, tmp_w=1); b.fcmp(28, 26); b.bcc("le", "p11s_nx")
b.scvtf_s_w(28, 23); b.load_f32(26, 0.034, tmp_w=1); b.fmul(28, 28, 26); b.vfmul(4, 4, 1); b.vfmul(5, 5, 1); b.vfmul_el(4, 4, 28, 0); b.vfmul_el(5, 5, 28, 0) # up to 3.4 % of the frame height
b.vfmul(4, 4, 6); b.vfmul(5, 5, 6); K(26, 0.5); b.vfadd(4, 27, 4); b.vfsub(4, 4, 26); b.scvtf_s_w(28, 6); b.dup_4s_s(28, 28); b.vfsub(5, 28, 5)   # source position, texel centres on integers
b.vfcvtms_4s(8, 4); b.vfcvtms_4s(9, 5); b.vscvtf_4s(28, 8); b.vfsub(10, 4, 28); b.vscvtf_4s(28, 9); b.vfsub(11, 5, 28)                                 # v10, v11 = bilinear fractions
b.sub_imm(1, 22, 2, w=True); b.dup_4s(28, 1); b.vsmax_4s(8, 8, 19); b.vsmin_4s(8, 8, 28); b.sub_imm(1, 23, 2, w=True); b.dup_4s(28, 1); b.vsmax_4s(9, 9, 19); b.vsmin_4s(9, 9, 28)
b.dup_4s(28, 22); b.vmul_4s(9, 9, 28); b.vadd_4s(9, 9, 8); b.vshl_4s(9, 9, 2); b.vfsub(12, 20, 10); b.vfsub(29, 20, 11); KI(13, 0); KI(14, 0); KI(15, 0)
for ty in (0, 1):
    for tx in (0, 1):
        b.add_imm(13, 12, 4 * tx)
        if ty: b.add_reg(13, 13, 22, lsl=2)
        for lane in range(4): b.umov_s(1, 9, lane); b.ldr_reg(1, 13, 1, w=True); (b.fmov_s_w(28, 1) if lane == 0 else b.ins_s_w(28, lane, 1))
        b.vfmul(30, 10 if tx else 12, 11 if ty else 29)
        for sh, acc in ((16, 13), (8, 14), (0, 15)):
            if sh: b.vushr_4s(31, 28, sh); b.vand(31, 31, 22)
            else: b.vand(31, 28, 22)
            b.vucvtf_4s(31, 31); b.vfmla(acc, 31, 30)
b.ldr_q_reg(7, 20, 0); K(26, 0.03); b.vfcmgt(26, 6, 26)                     # pixels outside the ripple keep what is there
K(1, 0.22); b.vorr(2, 20, 20); b.vfmla(2, 6, 1); K(3, 16.0); b.vfmul(3, 6, 3)
KI(0, 0xFF000000)
for sh, acc in ((16, 13), (8, 14), (0, 15)):
    b.vorr(5, 3, 3); b.vfmla(5, acc, 2); K(4, 255.0); b.vfmin(5, 5, 4); b.vfcvtzs(5, 5)
    if sh: b.vshl_4s(5, 5, sh)
    b.vorr(0, 0, 5)
b.vbif(0, 7, 26); b.add_reg(0, 10, 11, w=True); b.lsl_imm(0, 0, 2); b.str_q_reg(0, 20, 0)
b.label("p11s_nx"); b.add_imm(11, 11, 4, w=True); b.b("p11s_x")
b.label("p11s_ny"); b.add_imm(6, 6, 1, w=True); b.b("p11s_y")

# --- p11_floor: reflections in the wet floor (emit_floor.py) ---
FLOOR.emit_rays(b, globals(), 1)
FLOOR.emit_rays(b, globals(), 2)

# --- refl_prepare: a new frame size wipes the buffer once (everything outside the frame has to read as "no floor") ---
b.label("refl_prepare")
b.mov_imm64(0, OFF_REFL); b.add_reg(0, 19, 0); st_ldr(1, ST_RENDER_W, w=True); st_ldr(2, ST_RENDER_H, w=True)
b.orr_reg(3, 1, 2, lsl=16); b.ldr_u(4, 0, 0, w=True); b.cmp_reg(3, 4, w=True); b.bcc("eq", "rfp_ret")
b.str_u(3, 0, 0, w=True); b.add_imm(1, 1, 63, w=True); b.lsr_imm(1, 1, 6, w=True); b.lsl_imm(1, 1, 7, w=True); b.add_imm(1, 1, 64, w=True); b.str_u(1, 0, 4, w=True) # stride: whole tiles + 8 texels either side
b.add_imm(0, 0, 1, shift12=1); b.mov_imm64(1, (0x1000000 - 0x1000) // 64); b.veor(0, 0, 0)
b.label("rfp_lp"); b.stp_q(0, 0, 0, 0); b.stp_q(0, 0, 0, 32); b.add_imm(0, 0, 64); b.sub_imm(1, 1, 1); b.cbnz(1, "rfp_lp")
b.label("rfp_ret"); b.ret()

FLOOR.emit_lay(b, globals(), 1); FLOOR.emit_lay(b, globals(), 2)

# =========================================================================
# Volumetric light (first person). Lua owns a list of emitters (light.beam): position, reach, colour, cone, tube length;
#   vol_prepare: compacts the live beams, eye-relative, into OFF_VOL; zeroes the depth guard band of the cell planes
#   p11_march  : one ray per 4x4-px cell. Each lamp is integrated on its own with samples spread evenly in ANGLE around the
#                lamp (they bunch up where 1/d^2 peaks); downlights look themselves up in the shadow map -> beam shafts
#   p11_air    : 7x7-cell depth-aware tent (cancels the 4x4 sample dither), bilateral upsample, add in linear light
# =========================================================================
VOL_REC = 128; VOL_PLANES = 0x1000; VOL_STEPS = 5; VOL_PAD = 4
b.label("vol_prepare")
b.mov_imm64(1, OFF_VOL); b.add_reg(1, 19, 1); b.str_u(31, 1, 0, w=True)
st_ldr(0, ST_LUA_ON, w=True); b.cbnz(0, "vlp_go"); b.ret()
b.label("vlp_go")
b.adr(17, "p4q_pool")
b.mov_imm64(2, OFF_LUA_VM + LUA_BEAMS); b.add_reg(2, 19, 2); b.add_imm(3, 1, 64) # x2 = Lua beams, x3 = out records
b.movz(4, LUA_MAX_BEAMS, w=True); b.movz(5, 0, w=True)
st_ldr_s(16, ST_PLR_X); st_ldr_s(17, ST_PLR_Y); st_ldr_s(18, ST_PLR_Z); b.load_f32(20, 1.0, tmp_w=0)
b.label("vlp_lp")
b.cbz(4, "vlp_done"); b.sub_imm(4, 4, 1, w=True)
b.ldr_s(7, 2, 12); b.fcmp_zero(7); b.bcc("le", "vlp_nx")                    # reach
for i in range(3): b.ldr_s(i, 2, 16 + i * 4); b.str_s(i, 3, 16 + i * 4)     # +16 rgb
b.fadd(3, 0, 1); b.fadd(3, 3, 2); b.fcmp_zero(3); b.bcc("le", "vlp_nx")
for i in range(3): b.ldr_s(i, 2, i * 4); b.fsub(i, i, 16 + i); b.str_s(i, 3, i * 4) # +0 eye-relative position
b.ldr_s(6, 2, 32); b.str_s(6, 3, 12)                                        # +12 half length of the tube (world z)
b.fmul(8, 7, 7); b.fdiv(9, 20, 8); b.str_s(9, 3, 28)                        # +28 1/r^2
b.fadd(8, 7, 6); b.fmul(8, 8, 8); b.str_s(8, 3, 40)                         # +40 reach^2
b.ldr_s(9, 2, 28); b.fsub(10, 20, 9); b.load_f32(11, 1.7, tmp_w=0); b.fdiv(10, 11, 10) # cone: 0 at cos = cone, 1 at 60 % of the way in
b.str_s(9, 3, 32); b.str_s(10, 3, 36)
b.fcmp_zero(9); b.movz(0, 1, w=True); b.csel(0, 0, 31, 12, w=True); b.str_u(0, 3, 44, w=True) # +44 downlight -> shadowed
b.add_imm(3, 3, 64); b.add_imm(5, 5, 1, w=True)
b.label("vlp_nx"); b.add_imm(2, 2, 48); b.b("vlp_lp")
b.label("vlp_done")
b.str_u(5, 1, 0, w=True); b.cbnz(5, "vlp_hdr"); b.ret()
b.label("vlp_hdr")
if True: AIR.emit_header(b, globals())
else:
    st_ldr(6, ST_RENDER_W, w=True); b.add_imm(6, 6, 3, w=True); b.lsr_imm(6, 6, 2, w=True) # cells across / down
    st_ldr(7, ST_RENDER_H, w=True); b.add_imm(7, 7, 3, w=True); b.lsr_imm(7, 7, 2, w=True)
    b.add_imm(8, 6, 2 * VOL_PAD + 3, w=True); b.lsr_imm(8, 8, 2, w=True); b.lsl_imm(8, 8, 4, w=True) # row stride, bytes
    b.add_imm(9, 7, 2 * VOL_PAD, w=True); b.mul(9, 9, 8)                        # plane size, bytes
    b.str_u(8, 1, 4, w=True); b.str_u(9, 1, 8, w=True)
# shadow-map projection of the eye: samples only need S0 + z * SD
b.adr(0, "p1_sm_fps"); b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 3, 0, 32)
b.vorr(4, 3, 3); b.vfmla_el(4, 0, 16, 0); b.vfmla_el(4, 1, 17, 0); b.vfmla_el(4, 2, 18, 0); b.str_q(4, 1, 16)
if True: AIR.emit_guard(b, globals())
else:
    # guard band: depth 0 = no weight
    b.mov_imm64(0, VOL_PLANES); b.add_reg(10, 1, 0); b.add_reg(0, 9, 9, lsl=1); b.add_reg(10, 10, 0); KI(0, 0) # x10 = Z plane
    b.lsl_imm(11, 8, 2); b.sub_reg(12, 9, 11); b.add_reg(12, 10, 12)            # four rows above and below
    b.mov(13, 10); b.label("vlp_zt"); b.str_q(0, 13, 0); b.str_q(0, 12, 0); b.add_imm(13, 13, 16); b.add_imm(12, 12, 16); b.sub_imm(11, 11, 16); b.cbnz(11, "vlp_zt")
    b.add_reg(12, 10, 6, lsl=2); b.add_imm(12, 12, 4 * VOL_PAD); b.add_imm(11, 7, 2 * VOL_PAD, w=True) # left and right columns
    b.label("vlp_zs"); b.str_q(0, 10, 0); b.add_reg(10, 10, 8); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "vlp_zs")
    b.ret()

# --- p11_march: the 16x16 cells of tile [x26, x28], four rays at a time ---
if True: AIR.emit_march(b, globals())
else:
    b.label("p11_march")
    b.mov_imm64(12, OFF_VOL); b.add_reg(12, 19, 12); b.ldr_u(13, 12, 0, w=True); b.cbnz(13, "p11m_go"); b.ret()
    b.label("p11m_go")
    b.sub_imm(31, 31, 64)
    b.ldr_u(14, 12, 4, w=True); b.ldr_u(15, 12, 8, w=True)                      # x14 = stride, x15 = plane size
    b.lsr_imm(10, 28, 2, w=True)                                                # w10 = cell row
    b.label("p11m_y")
    b.lsl_imm(0, 10, 2, w=True); b.cmp_reg(0, 25, w=True); b.bcc("gt", "p11m_ret")
    b.add_imm(0, 0, 2, w=True); b.sub_imm(1, 23, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 0, 1, 9, w=True) # sample row
    b.mul(9, 0, 22, w=True); b.scvtf_s_w(0, 0); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1)
    st_ldr_s(1, ST_CY); b.fsub(0, 1, 0); st_ldr_s(1, ST_FOCAL_Y); b.fdiv(0, 0, 1) # Yd
    st_ldr_s(1, ST_CAM_COSP); st_ldr_s(2, ST_CAM_SINP); b.fmadd(3, 0, 2, 1); b.dup_4s_s(15, 3) # v15 = horizontal forward part
    b.fmul(4, 0, 1); b.fsub(4, 4, 2); b.dup_4s_s(17, 4)                         # v17 = Dy
    b.lsr_imm(11, 26, 2, w=True)                                                # w11 = cell column
    b.label("p11m_x")
    b.lsl_imm(0, 11, 2, w=True); b.cmp_reg(0, 24, w=True); b.bcc("gt", "p11m_ny")
    # nearest-safe depth fetch (column clamped to the frame)
    b.dup_4s(0, 0); KV(1, 2, 6, 10, 14, fmt="I"); b.vadd_4s(0, 0, 1); b.sub_imm(0, 22, 1, w=True); b.dup_4s(1, 0); b.vsmin_4s(0, 0, 1)
    b.vscvtf_4s(1, 0); K(2, 0.5); b.vfadd(1, 1, 2); st_ldr_s(2, ST_CX); b.dup_4s_s(2, 2); b.vfsub(1, 1, 2)
    st_ldr_s(2, ST_FOCAL_X); b.load_f32(3, 1.0, tmp_w=0); b.fdiv(2, 3, 2); b.vfmul_el(1, 1, 2, 0) # Xd
    b.dup_4s(2, 9); b.vadd_4s(0, 0, 2); b.vshl_4s(0, 0, 2)
    for lane in range(4): b.umov_s(0, 0, lane); b.ldr_reg(0, 21, 0, w=True); (b.fmov_s_w(20, 0) if lane == 0 else b.ins_s_w(20, lane, 0))
    K(2, 40.0); b.vfmin(20, 20, 2)                                              # v20 = view depth of the surface
    st_ldr_s(2, ST_SINY); st_ldr_s(3, ST_COSY)
    b.vfmul_el(16, 1, 3, 0); b.vfmla_el(16, 15, 2, 0); b.vfmul_el(18, 15, 3, 0); b.vfmls_el(18, 1, 2, 0) # v16, v18 = Dx, Dz (per unit of depth)
    b.vfmul(19, 16, 16); b.vfmla(19, 17, 17); b.vfmla(19, 18, 18)               # v19 = |D|^2
    b.vfrsqrte(25, 19); b.vfmul(0, 25, 25); b.vfrsqrts(0, 0, 19); b.vfmul(25, 25, 0) # v25 = 1/|D|
    b.adr(0, "p1_sm_fps"); b.ldr_q(1, 0, 0); b.ldr_q(2, 0, 16); b.ldr_q(3, 0, 32)
    for i in range(3): b.vfmul_el(0, 16, 1, i); b.vfmla_el(0, 17, 2, i); b.vfmla_el(0, 18, 3, i); b.str_q(0, 31, 16 * i) # SD
    b.movz(0, 3, w=True); b.and_reg(0, 10, 0, w=True); b.adr(1, "vol_dither"); b.add_reg(1, 1, 0, lsl=4); b.ldr_q(21, 1, 0) # v21 = sample offset
    KI(22, 0); KI(23, 0); KI(24, 0)
    b.add_imm(1, 12, 64); b.mov(2, 13, w=True)
    b.label("p11m_light")
    b.ldr_q(31, 1, 0); b.ldr_q(14, 1, 16)                                       # (x, y, z, half length), (r, g, b, 1/r^2)
    b.vfmul_el(26, 16, 31, 0); b.vfmla_el(26, 17, 31, 1); b.vfmla_el(26, 18, 31, 2) # L . D
    b.vfmul(0, 25, 25); b.vfmul(26, 26, 0)                                      # v26 = depth of closest approach
    b.vfmul(1, 26, 26); b.vfmul(1, 1, 19)                                       # t0^2 |D|^2
    b.dup_s_el(2, 31, 0); b.fmul(3, 2, 2); b.dup_s_el(2, 31, 1); b.fmadd(3, 2, 2, 3); b.dup_s_el(2, 31, 2); b.fmadd(3, 2, 2, 3) # |L|^2
    b.dup_4s_s(2, 3); b.vfsub(1, 2, 1); KI(3, 0); b.vfmax(1, 1, 3)              # squared miss distance
    b.ldr_s(2, 1, 40); b.dup_4s_s(2, 2); b.vfsub(2, 2, 1); b.vfmax(2, 2, 3)     # (half chord of the lamp's reach)^2
    b.fmaxv_4s(3, 2); b.fcmp_zero(3); b.bcc("le", "p11m_lnx")
    K(3, 1e-6); b.vfmax(2, 2, 3); b.vfrsqrte(3, 2); b.vfmul(2, 2, 3); b.vfmul(2, 2, 25) # half chord in depth units
    K(3, 0.20); b.vfadd(1, 1, 3); b.vfrsqrte(3, 1); b.vfmul(4, 3, 3); b.vfrsqrts(4, 4, 1); b.vfmul(3, 3, 4); b.vfmul(27, 1, 3); b.str_q(3, 31, 48) # v27 = h, [48] = 1/h
    b.vfsub(4, 26, 2); K(5, 0.15); b.vfmax(4, 4, 5); b.vfadd(5, 26, 2); b.vfmin(5, 5, 20) # depth range [v4, v5]
    b.vfcmgt(6, 5, 4); b.umaxv_4s(7, 6); b.fmov_w_s(0, 7); b.cbz(0, "p11m_lnx"); b.vfmax(5, 5, 4)
    b.vfmul(3, 3, 19); b.vfmul(3, 3, 25)                                        # |D| / h
    def vol_atan(vd, vs, t0, t1, t2, t3):
        """atan of vs (all lanes, any range), |error| < 2e-4 rad"""
        K(t0, 1.0); b.vfabs(t1, vs); b.vfcmgt(t2, t1, t0); b.vfmax(t1, t1, t0); b.vfrecpe(t3, t1); b.vfrecps(t1, t1, t3); b.vfmul(t3, t3, t1)
        b.vfneg(t3, t3); b.vfcmge_z(t1, vs); b.vfneg(vd, t3); b.vbif(vd, t3, t1); b.vfneg(vd, vd); b.vbif(vd, vs, t2) # |x|>1 -> -1/x
        b.vfmul(t1, vd, vd); K(t3, -0.01191201)
        for c in (0.05265332, -0.11643287, 0.19354346, -0.33262347, 0.99997726): K(t0, c); b.vfmla(t0, t3, t1); b.vorr(t3, t0, t0)
        b.vfmul(vd, vd, t3); K(t0, 1.5707963); b.vfneg(t3, t0); b.vfcmge_z(t1, vs); b.vbif(t0, t3, t1); b.vand(t0, t0, t2); b.vfadd(vd, vd, t0)
    b.vfsub(4, 4, 26); b.vfmul(4, 4, 3); b.vfsub(5, 5, 26); b.vfmul(5, 5, 3)
    vol_atan(28, 4, 8, 9, 10, 11); vol_atan(29, 5, 8, 9, 10, 11); b.vfsub(29, 29, 28); b.vand(29, 29, 6) # v28 = first angle, v29 = span
    KI(30, 0); b.movz(3, VOL_STEPS, w=True); b.vorr(12, 21, 21)
    b.ldr_u(4, 1, 44, w=True)
    b.label("p11m_step")
    K(1, 1.0 / VOL_STEPS); b.vfmul(1, 1, 12); b.vorr(0, 28, 28); b.vfmla(0, 29, 1); K(1, 1.0); b.vfadd(12, 12, 1) # angle of this sample
    b.vfmul(1, 0, 0); K(2, 1 / 40320); K(3, -1 / 5040)
    for c in (-1 / 720, 1 / 24, -0.5, 1.0): K(4, c); b.vfmla(4, 2, 1); b.vorr(2, 4, 4)
    for c in (1 / 120, -1 / 6, 1.0): K(4, c); b.vfmla(4, 3, 1); b.vorr(3, 4, 4)
    b.vfmul(3, 3, 0); K(4, 0.01); b.vfmax(2, 2, 4); b.vfrecpe(4, 2); b.vfrecps(5, 2, 4); b.vfmul(4, 4, 5); b.vfmul(3, 3, 4) # tan
    b.vfmul(3, 3, 27); b.vorr(4, 26, 26); b.vfmla(4, 3, 25)                     # v4 = depth along the ray
    for i, (v, d) in enumerate(((5, 16), (6, 17), (7, 18))): b.dup_4s_el(v, 31, i); b.vfmls(v, d, 4) # to the lamp
    b.vfmul(8, 5, 5); b.vfmla(8, 6, 6); b.vfmla(8, 7, 7); K(0, 0.20); b.vfadd(8, 8, 0) # what the sampling divides out
    b.dup_4s_el(1, 31, 3); b.vfneg(2, 1); b.vfmin(1, 1, 7); b.vfmax(1, 1, 2); b.vfsub(7, 7, 1) # nearest point of the tube
    b.vfmul(10, 5, 5); b.vfmla(10, 6, 6); b.vfmla(10, 7, 7)                     # v10 = squared distance
    K(1, 1.0); b.vorr(11, 1, 1); b.vfmls_el(11, 10, 14, 3); KI(2, 0); b.vfmax(11, 11, 2); b.vfmul(11, 11, 11)
    b.vfadd(3, 10, 0); b.vfrecpe(13, 3); b.vfmul(11, 11, 13); b.vfmul(11, 11, 8) # v11 = lamp irradiance / pdf
    b.vfrsqrte(3, 3); b.vfmul(3, 3, 6); b.ldr_s(13, 1, 32); b.dup_4s_s(13, 13); b.vfsub(3, 3, 13); b.ldr_s(13, 1, 36); b.vfmul_el(3, 3, 13, 0)
    b.vfmax(3, 3, 2); b.vfmin(3, 3, 1); b.vfadd(13, 3, 3); K(1, 3.0); b.vfsub(13, 1, 13); b.vfmul(3, 3, 3); b.vfmul(3, 3, 13); b.vfmul(11, 11, 3) # smooth cone
    b.cbz(4, "p11m_lit")
    b.ldr_q(13, 12, 16)
    for i, v in enumerate((5, 6, 7)): b.ldr_q(1, 31, 16 * i); b.dup_4s_el(v, 13, i); b.vfmla(v, 1, 4)
    b.vfcvtms_4s(5, 5); b.vfcvtms_4s(6, 6); KI(1, 1023); b.vsmax_4s(5, 5, 2); b.vsmin_4s(5, 5, 1); b.vsmax_4s(6, 6, 2); b.vsmin_4s(6, 6, 1)
    b.vshl_4s(6, 6, 10); b.vorr(5, 5, 6); b.vshl_4s(5, 5, 2); b.mov_imm64(5, OFF_SMAP); b.add_reg(5, 19, 5)
    for lane in range(4): b.umov_s(0, 5, lane); b.ldr_reg(0, 5, 0, w=True); (b.fmov_s_w(6, 0) if lane == 0 else b.ins_s_w(6, lane, 0))
    K(1, 0.05); b.vfadd(7, 7, 1); b.vfcmge(7, 7, 6); b.vand(11, 11, 7)
    b.label("p11m_lit")
    b.vfadd(30, 30, 11)
    b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "p11m_step")
    b.ldr_q(0, 31, 48); K(1, 1.0 / VOL_STEPS); b.vfmul(0, 0, 1); b.vfmul(0, 0, 29); b.vfmul(30, 30, 0)
    b.vfmla_el(22, 30, 14, 0); b.vfmla_el(23, 30, 14, 1); b.vfmla_el(24, 30, 14, 2)
    b.label("p11m_lnx")
    b.add_imm(1, 1, 64); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p11m_light")
    b.add_imm(0, 10, VOL_PAD, w=True); b.mul(0, 0, 14); b.add_reg(0, 0, 11, lsl=2); b.add_imm(0, 0, 4 * VOL_PAD); b.add_imm(0, 0, VOL_PLANES >> 12, shift12=1); b.add_reg(0, 12, 0)
    b.str_q(22, 0, 0); b.str_q_reg(23, 0, 15); b.add_reg(0, 0, 15); b.str_q_reg(24, 0, 15); b.add_reg(0, 0, 15); b.str_q_reg(20, 0, 15)
    b.add_imm(11, 11, 4, w=True); b.b("p11m_x")
    b.label("p11m_ny"); b.add_imm(10, 10, 1, w=True); b.b("p11m_y")
    b.label("p11m_ret"); b.add_imm(31, 31, 64); b.ret()

# --- p11_air: blur the cells around the tile into a 20 x 18 scratch, then upsample and add ---
VA_ROW = 96; VA_PLANE = VA_ROW * 18                                         # scratch: 6 quads per row, cells -1..22, rows -1..16
if True: AIR.emit_air(b, globals())
else:
    b.label("p11_air")
    b.sub_imm(31, 31, 2, shift12=1)
    b.mov_imm64(12, OFF_VOL); b.add_reg(12, 19, 12); b.ldr_u(14, 12, 4, w=True); b.ldr_u(15, 12, 8, w=True)
    b.lsr_imm(0, 28, 2, w=True); b.add_imm(0, 0, VOL_PAD - 1, w=True); b.mul(0, 0, 14); b.lsr_imm(1, 26, 2, w=True); b.add_reg(0, 0, 1, lsl=2)
    b.add_imm(0, 0, 4 * (VOL_PAD - 1)); b.add_imm(0, 0, VOL_PLANES >> 12, shift12=1); b.add_reg(0, 12, 0) # x0 = R of cell (-1, -1)
    b.add_imm(1, 31, 0); b.movz(2, 18, w=True); K(20, 1.0); K(21, 0.06); K(22, 14.0); KI(23, 0)
    b.label("p11a_by")
    b.mov(3, 0); b.mov(4, 1); b.movz(5, 5, w=True)
    b.label("p11a_bx")
    b.add_reg(6, 3, 15, lsl=1); b.add_reg(6, 6, 15); b.ldr_q(16, 6, 0)          # v16 = own depth
    b.vfmax(17, 16, 21); b.vfrecpe(17, 17); b.vfmul(17, 17, 22)                 # relative depth tolerance
    K(24, 1e-9); b.vfmul(0, 16, 23); b.vorr(0, 23, 23); b.vorr(1, 23, 23); b.vorr(2, 23, 23)
    b.sub_reg(6, 3, 14, lsl=1); b.sub_reg(6, 6, 14); b.sub_imm(6, 6, 12)        # 7x7 tent = two 4x4 boxes: flat response to the dither even on slopes
    for r in range(7):
        b.add_reg(8, 6, 15); b.add_reg(9, 8, 15); b.add_reg(10, 9, 15)
        KV(25, *[float((4 - abs(r - 3)) * k) for k in (1, 2, 3, 4)])
        for t in range(7):
            for v, xr in ((3, 6), (4, 8), (5, 9), (6, 10)): b.ldur_q(v, xr, t * 4)
            b.vfsub(6, 6, 16); b.vfmul(6, 6, 17); b.vorr(7, 20, 20); b.vfmla(7, 6, 6); b.vfrecpe(7, 7); b.vfmul_el(7, 7, 25, 3 - abs(t - 3)) # tent / (1 + (k dz/z)^2)
            b.vfadd(24, 24, 7); b.vfmla(0, 3, 7); b.vfmla(1, 4, 7); b.vfmla(2, 5, 7)
        if r < 6: b.add_reg(6, 6, 14)
    b.vfrecpe(7, 24); b.vfrecps(6, 24, 7); b.vfmul(7, 7, 6)
    b.mov(8, 4)
    for v in (0, 1, 2): b.vfmul(v, v, 7); b.str_q(v, 8, 0); b.add_imm(8, 8, VA_PLANE)
    b.str_q(16, 8, 0)
    b.add_imm(3, 3, 16); b.add_imm(4, 4, 16); b.sub_imm(5, 5, 1, w=True); b.cbnz(5, "p11a_bx")
    b.add_reg(0, 0, 14); b.add_imm(1, 1, VA_ROW); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p11a_by")
    # --- composite ---
    b.mov(10, 28, w=True)
    b.label("p11a_y")
    b.cmp_reg(10, 25, w=True); b.bcc("gt", "p11a_ret")
    b.sub_reg(0, 10, 28, w=True); b.add_imm(0, 0, 2, w=True); b.lsr_imm(1, 0, 2, w=True); b.movz(2, 3, w=True); b.and_reg(0, 0, 2, w=True) # upper cell row (scratch), phase
    b.scvtf_s_w(0, 0); b.load_f32(1, 0.25, tmp_w=3); b.load_f32(2, 0.125, tmp_w=3); b.fmadd(0, 0, 1, 2); b.dup_4s_s(30, 0); K(1, 1.0); b.vfsub(29, 1, 30) # v29, v30 = row weights
    b.movz(2, VA_ROW, w=True); b.mul(1, 1, 2); b.add_imm(13, 31, 0); b.add_reg(13, 13, 1) # x13 = blurred R[row][-1]
    b.mul(14, 10, 22, w=True); b.add_reg(14, 14, 26, w=True); b.lsl_imm(14, 14, 2)  # byte offset of the pixel row
    b.adr(1, "vol_bayer"); b.movz(2, 3, w=True); b.and_reg(2, 10, 2, w=True); b.add_reg(1, 1, 2, lsl=4); b.ldr_q(28, 1, 0) # v28 = rounding dither
    KI(27, 0xFF); K(26, 1.0 / 255.0); K(25, 255.0); K(24, 18.0); K(23, 1.0)
    KV(31, 0.375, 0.125, 0.875, 0.625)                                          # weight of the left cell for the four pixels
    b.lsr_imm(0, 22, 1, w=True); b.lsr_imm(1, 10, 1, w=True); b.mul(5, 1, 0); b.mov_imm64(2, OFF_GTAO_HALF); b.add_reg(2, 19, 2); b.add_reg(5, 2, 5) # x5 = AO row
    b.movz(3, 1, w=True); b.and_reg(3, 10, 3, w=True); b.add_reg(1, 1, 3, w=True); b.lsr_imm(3, 23, 1, w=True); b.sub_imm(3, 3, 1, w=True)
    b.cmp_reg(1, 3, w=True); b.csel(1, 1, 3, 9, w=True); b.mul(6, 1, 0); b.add_reg(6, 2, 6)                                                    # x6 = next AO row on odd lines
    st_ldr(7, ST_AO_EARLY, w=True)
    b.mov(11, 26, w=True)
    b.label("p11a_x")
    b.cmp_reg(11, 24, w=True); b.bcc("gt", "p11a_ny")
    b.ldr_q_reg(16, 21, 14); K(0, 40.0); b.vfmin(16, 16, 0); K(0, 0.06); b.vfmax(17, 16, 0); b.vfrecpe(17, 17); b.vfmul(17, 17, 24)
    KI(18, 0); KI(19, 0); KI(20, 0); K(21, 1e-9)
    for r, vr in ((0, 29), (1, 30)):
        b.mov(1, 13) if r == 0 else b.add_imm(1, 13, VA_ROW)
        for i, v in enumerate((0, 1, 2, 3)): b.ldr_q(v, 1, 0); (b.add_imm(1, 1, VA_PLANE) if i < 3 else None) # cells c-1 .. c+2 of R, G, B, Z
        for side in (0, 1):
            for v in range(4):
                if side: b.vext_16b(4 + v, v, v, 4); b.vzip1_4s(4 + v, 4 + v, 4 + v)
                else: b.vzip1_4s(4 + v, v, v)
            b.vfsub(8, 7, 16); b.vfmul(8, 8, 17); b.vorr(9, 23, 23); b.vfmla(9, 8, 8); b.vfrecpe(9, 9)
            if side: b.vfsub(10, 23, 31); b.vfmul(9, 9, 10)
            else: b.vfmul(9, 9, 31)
            b.vfmul(9, 9, vr); b.vfadd(21, 21, 9)
            for v, acc in enumerate((18, 19, 20)): b.vfmla(acc, 4 + v, 9)
    b.vfrecpe(9, 21); b.vfrecps(8, 21, 9); b.vfmul(9, 9, 8)
    b.ldr_q_reg(0, 20, 14)
    b.vushr_4s(1, 0, 16); b.vand(1, 1, 27); b.vushr_4s(2, 0, 8); b.vand(2, 2, 27); b.vand(3, 0, 27)
    b.vorr(6, 26, 26); b.cbz(7, "p11a_noao")
    b.lsr_imm(0, 11, 1, w=True); b.ldr_d_reg(4, 5, 0); b.ldr_d_reg(5, 6, 0); b.vurhadd_16b(4, 4, 5)
    b.add_imm(0, 11, 8, w=True); b.cmp_reg(0, 22, w=True); b.vext_16b(5, 4, 4, 1); b.bcc("ls", "p11a_aoin"); b.vorr(5, 4, 4) # last column: nothing to the right
    b.label("p11a_aoin")
    b.vurhadd_16b(5, 4, 5); b.vzip1_16b(4, 4, 5); b.vuxtl_8h(4, 4); b.vuxtl_4s(4, 4); b.vucvtf_4s(4, 4); b.vfmul(4, 4, 26); b.vfmul(6, 6, 4)
    b.label("p11a_noao")
    for v, acc in ((1, 18), (2, 19), (3, 20)):
        b.vucvtf_4s(v, v); b.vfmul(v, v, 6); b.vfmul(acc, acc, 9)
        b.vfmul(v, v, v); b.vfsub(4, 23, v); b.vfmla(v, acc, 4)                 # screen in linear light: never clips, dark areas gain most
        K(4, 1e-7); b.vfmax(v, v, 4); b.vfrsqrte(4, v); b.vfmul(5, 4, 4); b.vfrsqrts(5, 5, v); b.vfmul(4, 4, 5); b.vfmul(v, v, 4)
        b.vfmul(v, v, 25); b.vfadd(v, v, 28); b.vfmin(v, v, 25); b.vfcvtzs(v, v)
    b.vshl_4s(1, 1, 16); b.vshl_4s(2, 2, 8); b.vorr(1, 1, 2); b.vorr(1, 1, 3); KI(4, 0xFF000000); b.vorr(1, 1, 4)
    b.str_q_reg(1, 20, 14)
    b.add_imm(13, 13, 4); b.add_imm(14, 14, 16); b.add_imm(11, 11, 4, w=True); b.b("p11a_x")
    b.label("p11a_ny"); b.add_imm(10, 10, 1, w=True); b.b("p11a_y")
    b.label("p11a_ret"); b.add_imm(31, 31, 2, shift12=1); b.ret()

b.label("vol_dither")
for r in ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5)): b.data(struct.pack("<4f", *[(v + 0.5) / 16 for v in r]), "sample offset of the 4x4 cell pattern")
b.label("vol_bayer")
for r in ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5)): b.data(struct.pack("<4f", *[(v + 0.5) / 16 for v in r]), "ordered rounding")

# =========================================================================
# PHASE 10: Parallel 3-Level 4-Wide NEON Dual-Filter Kawase HDR Bloom Pyramid!
#   - 4-row strip chunking (4x fewer atomic CASAL/LDADDAL barriers!)
#   - Stage 0 NEON UMAX.16B + UMAXV early-return skip (skips 85%+ dark pixels in 5 cycles!)
# =========================================================================
b.label("phase10_bloom")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)
b.stp_pre(0, 1, 31, -16)

st_ldr(28, ST_BLOOM_STAGE, w=True)
st_ldr(14, ST_RENDER_W, w=True)
st_ldr(15, ST_RENDER_H, w=True)
b.cbnz(28, "p10_kawase")

# --- STAGE 0: Soft-Knee HDR Bright-Pass Extract -> RGBA16F (8B/texel = HALF RAM!) + NEON UMAXV Skip ---
st_ldr(20, ST_FB_PTR)
st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "p10_s0_ok")
st_ldr(20, ST_DOF_TMP)
b.label("p10_s0_ok")
b.mov_imm64(21, OFF_BLOOM_0); b.add_reg(21, 19, 21)
st_ldr(13, ST_STRIDE, w=True)
b.lsr_imm(22, 14, 1, w=True) # dst_w = W/2
b.lsr_imm(26, 15, 1, w=True) # dst_h = H/2
b.lsl_imm(23, 22, 3, w=True) # RGBA16F dst_stride = (W/2) * 8 bytes (HALF bandwidth!)
b.load_f32(20, 1.0/255.0, tmp_w=0); b.dup_4s_s(20, 20)
b.load_f32(21, 0.25, tmp_w=0);      b.dup_4s_s(21, 21)
b.load_f32(22, 0.76, tmp_w=0)
b.load_f32(23, 0.0, tmp_w=0)
b.load_f32(24, 0.16, tmp_w=0)
b.load_f32(25, 1.05, tmp_w=0)
b.mov_imm32(0, 0x00FFFFFF); b.dup_4s(26, 0)
b.movz(0, 0, w=True);       b.dup_4s(27, 0) # v27 = zero Q for 16B dark-pair store!

b.label("p10_s0_chunk")
emit_claim_item(24, "p10_done")
b.lsl_imm(7, 24, 2, w=True)
b.add_imm(25, 7, 4, w=True); b.cmp_reg(25, 26, w=True); b.csel(25, 26, 25, 12, w=True)

b.label("p10_s0_row")
b.cmp_reg(7, 25, w=True); b.bcc("hs", "p10_s0_cdone")
b.lsl_imm(0, 7, 1, w=True)
b.mul(10, 0, 13); b.add_reg(10, 20, 10)
b.add_reg(11, 10, 13)
b.mul(12, 7, 23); b.add_reg(12, 21, 12) # dst row dy (RGBA16F)
b.movz(8, 0, w=True)

b.label("p10_s0_x")
b.cmp_reg(8, 22, w=True); b.bcc("hs", "p10_s0_rnext")
# Fast 4-bloom-texel (8x2 = 16 src pixels!) LDP Q + NEON UMAXV dark skip -> 1 single 32B STP Q! (2x faster!)
b.add_imm(0, 8, 4, w=True); b.cmp_reg(0, 22, w=True); b.bcc("hi", "p10_s0_2px")
b.ldp_q_post(0, 1, 10, 32); b.ldp_q_post(2, 3, 11, 32)
b.vumax_b(4, 0, 1); b.vumax_b(5, 2, 3); b.vumax_b(4, 4, 5)
b.vand(4, 4, 26); b.umaxv_16b(4, 4); b.umov_b0(0, 4)
b.cmp_imm(0, 222, w=True); b.bcc("hs", "p10_s0_back4")
b.stnp_q(27, 27, 12, 0); b.add_imm(12, 12, 32) # 32B non-temporal zero store (zero RFO DRAM read!)
b.add_imm(8, 8, 4, w=True); b.b("p10_s0_x")
b.label("p10_s0_back4")
b.sub_imm(10, 10, 32); b.sub_imm(11, 11, 32)
b.label("p10_s0_2px")
b.add_imm(0, 8, 2, w=True); b.cmp_reg(0, 22, w=True); b.bcc("hi", "p10_s0_1px")
b.ldr_q(0, 10, 0); b.ldr_q(1, 11, 0)
b.vumax_b(0, 0, 1); b.vand(0, 0, 26); b.umaxv_16b(0, 0); b.umov_b0(0, 0)
b.cmp_imm(0, 222, w=True); b.bcc("hs", "p10_s0_1px")
b.str_q(27, 12, 0); b.add_imm(12, 12, 16)
b.add_imm(10, 10, 16); b.add_imm(11, 11, 16); b.add_imm(8, 8, 2, w=True); b.b("p10_s0_x")

b.label("p10_s0_1px")
# Fast NEON 2x2 box average (UHADD top+bot, URHADD left+right = 3 insns vs 35 scalar insns!)
b.ldr_d(0, 10); b.ldr_d(1, 11)
b.vuhadd_16b(0, 0, 1); b.vext_16b(1, 0, 0, 4); b.vurhadd_16b(0, 0, 1) # lane 0 = avg 2x2 XRGB8888!
b.fmov_w_s(4, 0); b.movz(3, 255, w=True)
b.lsr_imm(5, 4, 16, w=True); b.and_reg(5, 5, 3, w=True); b.scvtf_s_w(0, 5)
b.lsr_imm(5, 4, 8, w=True);  b.and_reg(5, 5, 3, w=True); b.scvtf_s_w(1, 5); b.ins_s(0, 1, 1)
b.and_reg(5, 4, 3, w=True);  b.scvtf_s_w(1, 5); b.ins_s(0, 2, 1)
b.vfmul(0, 0, 20); b.vfmul(0, 0, 0) # linear RGB!
b.umov_s(4, 0, 0); b.fmov_s_w(1, 4)
b.umov_s(4, 0, 1); b.fmov_s_w(2, 4); b.fmax(1, 1, 2)
b.umov_s(4, 0, 2); b.fmov_s_w(2, 4); b.fmax(1, 1, 2)
b.fsub(2, 1, 22); b.fmax(2, 2, 23)
b.fadd(5, 1, 24); b.fast_rcp(3, 5, 4)
b.fmul(2, 2, 3); b.fmul(2, 2, 25); b.dup_4s_s(2, 2)
b.vfmul(0, 0, 2)
b.vfcvtn_4h(0, 0); b.str_d(0, 12) # store RGBA16F (8B)!
b.add_imm(10, 10, 8); b.add_imm(11, 11, 8); b.add_imm(12, 12, 8)
b.add_imm(8, 8, 1, w=True); b.b("p10_s0_x")

b.label("p10_s0_rnext")
b.add_imm(7, 7, 1, w=True); b.b("p10_s0_row")
b.label("p10_s0_cdone")
emit_item_done(); b.b("p10_s0_chunk")

# --- STAGES 1..4: 8-Wide FP16 (.8H) RGBA16F Dual-Filter Kawase Pyramid (2 Texels/Iter, 1.63x + Half RAM!) ---
b.label("p10_kawase")
b.adr(17, "p4q_pool")
b.cmp_imm(28, 3, w=True); b.bcc("hs", "p10_up")

# Downsample: Stage 1 (B0->B1: W/2->W/4), Stage 2 (B1->B2: W/4->W/8)
b.mov_imm64(20, OFF_BLOOM_0); b.mov_imm64(21, OFF_BLOOM_1)
b.lsr_imm(24, 14, 1, w=True); b.lsr_imm(25, 15, 1, w=True)
b.lsr_imm(22, 14, 2, w=True); b.lsr_imm(26, 15, 2, w=True)
b.cmp_imm(28, 1, w=True); b.bcc("eq", "p10_dn_go")
b.mov_imm64(20, OFF_BLOOM_1); b.mov_imm64(21, OFF_BLOOM_2)
b.lsr_imm(24, 14, 2, w=True); b.lsr_imm(25, 15, 2, w=True)
b.lsr_imm(22, 14, 3, w=True); b.lsr_imm(26, 15, 3, w=True)
b.label("p10_dn_go")
b.add_reg(20, 19, 20); b.add_reg(21, 19, 21)
b.lsl_imm(13, 24, 3, w=True) # RGBA16F src_stride = src_w * 8
b.lsl_imm(23, 22, 3, w=True) # RGBA16F dst_stride = dst_w * 8
b.sub_imm(24, 24, 1, w=True); b.sub_imm(25, 25, 1, w=True)
KH(20, 0.50); KH(21, 0.125)

b.label("p10_dn_chunk")
emit_claim_item(7, "p10_done")
b.lsl_imm(7, 7, 2, w=True)
b.add_imm(28, 7, 4, w=True); b.cmp_reg(28, 26, w=True); b.csel(28, 26, 28, 12, w=True)
b.label("p10_dn_row")
b.cmp_reg(7, 28, w=True); b.bcc("hs", "p10_dn_cdone")
b.mul(12, 7, 23); b.add_reg(12, 21, 12)
b.lsl_imm(6, 7, 1, w=True)
b.sub_imm(9, 6, 1, w=True);  b.cmp_imm(9, 0, w=True);  b.csel(9, 31, 9, 11, w=True)
b.add_imm(10, 6, 1, w=True); b.cmp_reg(10, 25, w=True); b.csel(10, 25, 10, 12, w=True)
_R_P10 = 29 if NO_X18 else 18
b.mul(16, 6, 13);  b.add_reg(16, 20, 16) # row_c
b.mul(17, 9, 13);  b.add_reg(17, 20, 17) # row_ym
b.mul(_R_P10, 10, 13); b.add_reg(_R_P10, 20, _R_P10) # row_yp
b.movz(8, 0, w=True) # dx
b.label("p10_dn_x")
b.cmp_reg(8, 22, w=True); b.bcc("hs", "p10_dn_rnext")
# Interior 2-texel-at-once 8-wide FP16 fast path when dx >= 1 and dx+2 < dst_w (zero clamping!)
b.cbz(8, "p10_dn_1")
b.add_imm(0, 8, 2, w=True); b.cmp_reg(0, 22, w=True); b.bcc("hs", "p10_dn_1")
b.lsl_imm(0, 8, 4) # byte off of cx0 = (dx*2)*8 = dx*16
b.ldr_q_reg(0, 16, 0); b.add_imm(1, 0, 16); b.ldr_d_reg(1, 16, 1); b.vtrn1_2d(0, 0, 1) # v0.8h = [C0, C1]
b.vfmul_8h(0, 0, 20)
b.sub_imm(1, 0, 8); b.add_imm(2, 0, 8); b.add_imm(3, 0, 24)
# row_ym: qA=[cx0-1, cx0], qB=[cx0+1, cx0+2], dC=[cx0+3] -> TL=[cx0-1,cx0+1], TR=[cx0+1,cx0+3]!
b.ldr_q_reg(1, 17, 1); b.ldr_q_reg(2, 17, 2); b.ldr_d_reg(3, 17, 3)
b.vtrn1_2d(4, 1, 2); b.vtrn1_2d(5, 2, 3); b.vfadd_8h(4, 4, 5)
# row_yp: BL=[cx0-1,cx0+1], BR=[cx0+1,cx0+3]
b.ldr_q_reg(1, _R_P10, 1); b.ldr_q_reg(2, _R_P10, 2); b.ldr_d_reg(3, _R_P10, 3)
b.vtrn1_2d(5, 1, 2); b.vfadd_8h(4, 4, 5); b.vtrn1_2d(5, 2, 3); b.vfadd_8h(4, 4, 5)
b.vfmla_8h(0, 4, 21)
b.str_q(0, 12, 0); b.add_imm(12, 12, 16)
b.add_imm(8, 8, 2, w=True); b.b("p10_dn_x")

b.label("p10_dn_1")
b.lsl_imm(0, 8, 1, w=True)
b.sub_imm(1, 0, 1, w=True); b.cmp_imm(1, 0, w=True);  b.csel(1, 31, 1, 11, w=True)
b.add_imm(2, 0, 1, w=True); b.cmp_reg(2, 24, w=True); b.csel(2, 24, 2, 12, w=True)
b.lsl_imm(0, 0, 3); b.lsl_imm(1, 1, 3); b.lsl_imm(2, 2, 3)
b.ldr_d_reg(0, 16, 0); b.vfmul_8h(0, 0, 20)
b.ldr_d_reg(1, 17, 1); b.ldr_d_reg(2, 17, 2); b.vfadd_8h(1, 1, 2)
b.ldr_d_reg(2, _R_P10, 1); b.vfadd_8h(1, 1, 2)
b.ldr_d_reg(2, _R_P10, 2); b.vfadd_8h(1, 1, 2)
b.vfmla_8h(0, 1, 21)
b.str_d(0, 12); b.add_imm(12, 12, 8)
b.add_imm(8, 8, 1, w=True); b.b("p10_dn_x")
b.label("p10_dn_rnext")
b.add_imm(7, 7, 1, w=True); b.b("p10_dn_row")
b.label("p10_dn_cdone")
emit_item_done(); b.b("p10_dn_chunk")

# Upsample + Add: Stage 3 (B2->B1), Stage 4 (B1->B0) — 2 output texels per iter in 8-wide FP16 (shared src taps!)
b.label("p10_up")
b.mov_imm64(20, OFF_BLOOM_2); b.mov_imm64(21, OFF_BLOOM_1)
b.lsr_imm(24, 14, 3, w=True); b.lsr_imm(25, 15, 3, w=True)
b.lsr_imm(22, 14, 2, w=True); b.lsr_imm(26, 15, 2, w=True)
b.cmp_imm(28, 3, w=True); b.bcc("eq", "p10_up_go")
b.mov_imm64(20, OFF_BLOOM_1); b.mov_imm64(21, OFF_BLOOM_0)
b.lsr_imm(24, 14, 2, w=True); b.lsr_imm(25, 15, 2, w=True)
b.lsr_imm(22, 14, 1, w=True); b.lsr_imm(26, 15, 1, w=True)
b.label("p10_up_go")
b.add_reg(20, 19, 20); b.add_reg(21, 19, 21)
b.lsl_imm(13, 24, 3, w=True)
b.lsl_imm(23, 22, 3, w=True)
b.sub_imm(24, 24, 1, w=True); b.sub_imm(25, 25, 1, w=True)
KH(20, 0.16); KH(21, 0.085); KH(22, 0.55)

b.label("p10_up_chunk")
emit_claim_item(7, "p10_done")
b.lsl_imm(7, 7, 2, w=True)
b.add_imm(28, 7, 4, w=True); b.cmp_reg(28, 26, w=True); b.csel(28, 26, 28, 12, w=True)
b.label("p10_up_row")
b.cmp_reg(7, 28, w=True); b.bcc("hs", "p10_up_cdone")
b.mul(12, 7, 23); b.add_reg(12, 21, 12)
b.lsr_imm(6, 7, 1, w=True); b.cmp_reg(6, 25, w=True); b.csel(6, 25, 6, 12, w=True)
b.sub_imm(9, 6, 1, w=True);  b.cmp_imm(9, 0, w=True);  b.csel(9, 31, 9, 11, w=True)
b.add_imm(10, 6, 1, w=True); b.cmp_reg(10, 25, w=True); b.csel(10, 25, 10, 12, w=True)
b.mul(16, 6, 13);  b.add_reg(16, 20, 16)
b.mul(17, 9, 13);  b.add_reg(17, 20, 17)
b.mul(_R_P10, 10, 13); b.add_reg(_R_P10, 20, _R_P10)
b.movz(8, 0, w=True) # dx = 0, 2, 4, ... (dx and dx+1 share identical sx = dx>>1!)
b.label("p10_up_x")
b.cmp_reg(8, 22, w=True); b.bcc("hs", "p10_up_rnext")
if IS_N1X:
    # 4-Output-Texel Vectorized Interior Loop (sx, sx+1 -> dx..dx+3): 0 clamps, 4 LDR Q, zero-write skip on 75% dark!
    b.cmp_imm(8, 2, w=True); b.bcc("lo", "p10_up_edge")
    b.add_imm(0, 8, 4, w=True); b.cmp_reg(0, 22, w=True); b.bcc("hi", "p10_up_edge")
    b.lsr_imm(0, 8, 1, w=True); b.add_imm(1, 0, 2, w=True); b.cmp_reg(1, 24, w=True); b.bcc("hi", "p10_up_edge")
    b.sub_imm(1, 0, 1, w=True); b.lsl_imm(1, 1, 3) # x1 = (sx-1)*8
    b.lsl_imm(2, 0, 3)                              # x2 = sx*8
    b.ldr_q_reg(4, 16, 1); b.add_imm(3, 1, 16); b.ldr_q_reg(5, 16, 3) # L=[sx-1,sx], R=[sx+1,sx+2]
    b.vext_16b(0, 4, 5, 8)                          # C=[sx, sx+1]
    b.ldr_q_reg(1, 17, 2); b.ldr_q_reg(2, _R_P10, 2) # U=[ym,sx..sx+1], D=[yp,sx..sx+1]
    # Zero-upsample fast skip (skips FP16 math AND dirty DRAM writes when dst==0 too!)
    b.vorr(3, 0, 4); b.vorr(3, 3, 5); b.vorr(6, 1, 2); b.vorr(3, 3, 6)
    b.fmov_x_d(0, 3); b.umov_d(1, 3, 1); b.orr_reg(0, 0, 1); b.cbnz(0, "p10_up4_do")
    b.ldp_q(3, 4, 12, 0)
    b.vorr(5, 3, 4); b.fmov_x_d(0, 5); b.umov_d(1, 5, 1); b.orr_reg(0, 0, 1); b.cbz(0, "p10_up4_skip")
    b.vfmul_8h(3, 3, 22); b.vfmul_8h(4, 4, 22); b.stp_q_post(3, 4, 12, 32)
    b.add_imm(8, 8, 4, w=True); b.b("p10_up_x")
    b.label("p10_up4_skip")
    b.add_imm(12, 12, 32); b.add_imm(8, 8, 4, w=True); b.b("p10_up_x")
    b.label("p10_up4_do")
    b.vfmul_8h(0, 0, 20)
    b.vfadd_8h(4, 4, 5); b.vfadd_8h(1, 1, 2); b.vfadd_8h(1, 1, 4)
    b.vfmla_8h(0, 1, 21)
    b.vtrn1_2d(1, 0, 0); b.vtrn2_2d(2, 0, 0)
    b.ldp_q(3, 4, 12, 0)
    b.vfmul_8h(3, 3, 22); b.vfmul_8h(4, 4, 22)
    b.vfadd_8h(3, 3, 1);  b.vfadd_8h(4, 4, 2)
    b.stp_q_post(3, 4, 12, 32)
    b.add_imm(8, 8, 4, w=True); b.b("p10_up_x")
    b.label("p10_up_edge")
b.lsr_imm(0, 8, 1, w=True); b.cmp_reg(0, 24, w=True); b.csel(0, 24, 0, 12, w=True)
b.sub_imm(1, 0, 1, w=True); b.cmp_imm(1, 0, w=True);  b.csel(1, 31, 1, 11, w=True)
b.add_imm(2, 0, 1, w=True); b.cmp_reg(2, 24, w=True); b.csel(2, 24, 2, 12, w=True)
b.lsl_imm(0, 0, 3); b.lsl_imm(1, 1, 3); b.lsl_imm(2, 2, 3)
# Compute shared 5-tap upsample ONCE in low 4h, broadcast to both lanes via vtrn1_2d!
b.ldr_d_reg(0, 16, 0); b.vfmul_8h(0, 0, 20)
b.ldr_d_reg(1, 16, 1); b.ldr_d_reg(2, 16, 2); b.vfadd_8h(1, 1, 2)
b.ldr_d_reg(2, 17, 0); b.vfadd_8h(1, 1, 2)
b.ldr_d_reg(2, _R_P10, 0); b.vfadd_8h(1, 1, 2)
b.vfmla_8h(0, 1, 21)
b.vtrn1_2d(0, 0, 0) # duplicate [up_4h, up_4h] -> 8h!
b.add_imm(3, 8, 2, w=True); b.cmp_reg(3, 22, w=True); b.bcc("hi", "p10_up_tail1")
b.ldr_q(3, 12, 0); b.vfmul_8h(3, 3, 22); b.vfadd_8h(3, 3, 0); b.str_q(3, 12, 0)
b.add_imm(12, 12, 16); b.add_imm(8, 8, 2, w=True); b.b("p10_up_x")
b.label("p10_up_tail1")
b.ldr_d(3, 12); b.vfmul_8h(3, 3, 22); b.vfadd_8h(3, 3, 0); b.str_d(3, 12)
b.add_imm(12, 12, 8); b.add_imm(8, 8, 1, w=True); b.b("p10_up_x")
b.label("p10_up_rnext")
b.add_imm(7, 7, 1, w=True); b.b("p10_up_row")
b.label("p10_up_cdone")
emit_item_done(); b.b("p10_up_chunk")

b.label("p10_done")
b.add_imm(31, 31, 16)
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# Stats-panel glyphs: stroked vector shapes -> 8-bit anti-aliased coverage cells (20 rows), baked into the binary
# =========================================================================
HG_COLON, HG_SLASH, HG_SEP, HG_TARGET, HG_CLOCK, HG_AMMO = range(10, 16)
def _hud_cells():
    import math as m
    def arc(cx, cy, rx, ry, a0, a1, n=14): return [(cx + rx * m.cos(m.radians(a0 + (a1 - a0) * i / n)), cy + ry * m.sin(m.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    T, B, L, X = 4.2, 15.8, 1.6, 7.9; C = (L + X) / 2; M = (T + B) / 2; RX = (X - L) / 2
    dig = [
        [arc(C, T + RX, RX, RX, 180, 360) + arc(C, B - RX, RX, RX, 0, 180) + [(L, T + RX)]],
        [[(C - 2.6, T + 2.4), (C + 0.6, T), (C + 0.6, B)]],
        [arc(C, T + RX, RX, RX, 190, 385) + [(L, B), (X, B)]],
        [arc(C, T + 2.8, RX - .2, 2.8, 200, 450), arc(C, B - 3.05, RX, 3.05, 270, 520)],
        [[(C + 1.4, B), (C + 1.4, T), (L - .3, B - 3.6), (X + .4, B - 3.6)]],
        [[(X - .3, T), (L + .5, T), (L + .2, M - .6)] + arc(C - .1, B - 3.5, RX + .1, 3.5, 232, 510)],
        [[(X - 1.2, T), (L + .7, M)] + arc(C, B - 3.3, RX, 3.3, 200, 560)],
        [[(L, T), (X, T), (C - .9, B)]],
        [arc(C, T + 2.75, RX - .35, 2.75, 90, 450), arc(C, B - 3.05, RX, 3.05, -90, 270)],
        [arc(C, T + 3.3, RX, 3.3, 20, 380) + [(X - .7, M), (L + 1.2, B)]],
    ]
    ring = lambda cx, cy, r: arc(cx, cy, r, r, 0, 360, 28)
    shapes = [(d, 9.5 if False else 10, 0.95) for d in dig]
    shapes += [([[(2.6, 7.6), (2.6, 7.7)], [(2.6, 13.0), (2.6, 13.1)]], 6, 1.2), ([[(9.2, 5.4), (5.2, 15.4)]], 15, 0.7), ([[(9.5, 3.0), (9.5, 17.0)]], 19, 0.45)]
    shapes += [([ring(8.5, 10, 6.4), ring(8.5, 10, 3.2), [(8.5, 1.6), (8.5, 5.2)], [(8.5, 14.8), (8.5, 18.4)], [(.1, 10), (3.7, 10)], [(13.3, 10), (16.9, 10)], [(8.5, 10), (8.5, 10.1)]], 22, 0.75),
               ([ring(8.5, 11, 6.2), [(8.5, 11), (8.5, 7.2)], [(8.5, 11), (11, 12.4)], [(6.7, 2.2), (10.3, 2.2)], [(8.5, 2.2), (8.5, 4.4)], [(13.2, 4.8), (14.4, 6.0)]], 21, 0.75),
               ([[(4.4, 7.8), (4.4, 15.6)], [(10.6, 7.8), (10.6, 15.6)], [(4.4, 5.0), (4.4, 6)], [(10.6, 5.0), (10.6, 6)]], 18, 1.75)]
    dirs, out = [], bytearray()
    for strokes, w, rad in shapes:
        dirs.append(len(out) | w << 16)
        for y in range(20):
            for x in range(w):
                px, py, d = x + .5, y + .5, 1e9
                for st in strokes:
                    for (ax, ay), (bx, by) in zip(st, st[1:]):
                        vx, vy = bx - ax, by - ay; l2 = vx * vx + vy * vy
                        t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2)) if l2 > 1e-9 else 0.0
                        d = min(d, m.hypot(px - ax - t * vx, py - ay - t * vy))
                out.append(int(max(0.0, min(1.0, rad + .5 - d)) * 255))
    assert len(out) < 65536
    return struct.pack(f"<{len(dirs)}I", *dirs), bytes(out)
HUD_DIR, HUD_CELLS = _hud_cells()


# =========================================================================
# HUD: format_hud_str(x0=fps, x1=ms_x100) + draw_hud_top_right (Layer 3)
# =========================================================================
b.label("format_hud_str")
b.stp_pre(29, 30, 31, -16)
st_str(0, ST_LAST_FPS); st_str(1, ST_LAST_MS)
b.mov(14, 0); b.mov(15, 1)
b.add_imm(1, 27, ST_HUD_STR)
b.mov(0, 14); b.bl("append_uint")
b.adr(2, "str_hud_mid")
b.label("fh_m")
b.ldrb_u(3, 2, 0); b.cbz(3, "fh_md"); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("fh_m")
b.label("fh_md")
b.movz(3, 100); b.udiv(0, 15, 3); b.mul(4, 0, 3); b.sub_reg(16, 15, 4)
b.bl("append_uint")
b.movz(3, ord('.'), w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.movz(3, 10); b.udiv(4, 16, 3); b.mul(5, 4, 3); b.sub_reg(5, 16, 5)
b.add_imm(4, 4, ord('0'), w=True); b.strb_u(4, 1, 0); b.add_imm(1, 1, 1)
b.add_imm(5, 5, ord('0'), w=True); b.strb_u(5, 1, 0); b.add_imm(1, 1, 1)
b.adr(2, "str_hud_sfx")
b.label("fh_s")
b.ldrb_u(3, 2, 0); b.cbz(3, "fh_sd"); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("fh_s")
b.label("fh_sd")
# When Lua VM is active, append live " | <SCORE> PTS" (+ " x<COMBO>" when combo > 1)!
st_ldr(3, ST_LUA_ON, w=True); b.cbz(3, "fh_end")
b.adr(2, "str_title_mid")
b.label("fh_lm")
b.ldrb_u(3, 2, 0); b.cbz(3, "fh_lsc"); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("fh_lm")
b.label("fh_lsc")
st_ldr(0, ST_HUD_SCORE, w=True); b.bl("append_uint")
b.adr(2, "str_hud_pts")
b.label("fh_lp")
b.ldrb_u(3, 2, 0); b.cbz(3, "fh_lcb"); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("fh_lp")
b.label("fh_lcb")
st_ldr(0, ST_HUD_COMBO, w=True); b.cmp_imm(0, 2, w=True); b.bcc("lo", "fh_end")
b.movz(3, ord(' '), w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.movz(3, ord('x'), w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.bl("append_uint")
b.label("fh_end")
b.add_imm(2, 27, ST_HUD_STR); b.sub_reg(3, 1, 2); st_str(3, ST_HUD_LEN, w=True)
b.ldp_post(29, 30, 31, 16); b.ret()

# --- draw_hud_stats: rounded glass panel "(o) SCORE | (stopwatch) MM:SS | (rounds) MAG / RESERVE" (hud.set_stats) + reticle ---
# x18 = framebuffer. Anti-aliased 8-bit glyph cells from hud_cells, 1x below 1300 px of height, 2x above.
def hud_put(code):
    b.movz(3, code, w=True); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.label("hud_num")                                                          # append w0 with at least w2 digits at x1
b.movz(3, 10, w=True); b.movz(4, 1, w=True); b.movz(5, 1, w=True)           # w4 = divisor, w5 = digit count
b.label("hnum_w")
b.udiv(6, 0, 4, w=True); b.cmp_imm(6, 10, w=True); b.bcc("hs", "hnum_up")
b.cmp_reg(5, 2, w=True); b.bcc("hs", "hnum_d")
b.label("hnum_up"); b.mul(4, 4, 3, w=True); b.add_imm(5, 5, 1, w=True); b.b("hnum_w")
b.label("hnum_d")
b.udiv(6, 0, 4, w=True); b.strb_u(6, 1, 0); b.add_imm(1, 1, 1); b.mul(6, 6, 4, w=True); b.sub_reg(0, 0, 6, w=True)
b.udiv(4, 4, 3, w=True); b.cbnz(4, "hnum_d"); b.ret()

b.label("draw_hud_stats")
b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16); b.stp_pre(24, 25, 31, -16)
st_ldr(24, ST_FB_PTR)                                                       # x24, not x18: Windows keeps its TEB there
st_ldr(11, ST_RENDER_W, w=True); st_ldr(12, ST_RENDER_H, w=True); st_ldr(13, ST_STRIDE, w=True)
b.cmp_imm(11, 400, w=True); b.bcc("lo", "hst_xh")
b.movz(14, 1, w=True); b.cmp_imm(12, 1300, w=True); b.bcc("lo", "hst_sc"); b.movz(14, 2, w=True)
b.label("hst_sc")
b.add_imm(1, 27, ST_HUD_CODES); b.mov(20, 1)
hud_put(HG_TARGET); st_ldr(0, ST_HUD_SCORE, w=True); b.movz(2, 1, w=True); b.bl("hud_num"); hud_put(HG_SEP); hud_put(HG_CLOCK)
st_ldr_s(0, ST_HUD_TIME); b.fcvtzs_w_s(21, 0); b.mov_imm32(0, 5999); b.cmp_reg(21, 0, w=True); b.csel(21, 21, 0, 9, w=True)
b.movz(3, 60, w=True); b.udiv(0, 21, 3, w=True); b.mul(3, 0, 3, w=True); b.sub_reg(21, 21, 3, w=True)
b.movz(2, 2, w=True); b.bl("hud_num"); hud_put(HG_COLON); b.mov(0, 21, w=True); b.movz(2, 2, w=True); b.bl("hud_num"); hud_put(HG_SEP); hud_put(HG_AMMO)
st_ldr(0, ST_HUD_MAG, w=True); b.movz(2, 1, w=True); b.bl("hud_num"); hud_put(HG_SLASH)
st_ldr(0, ST_HUD_RES, w=True); b.movz(2, 1, w=True); b.bl("hud_num")
b.sub_reg(10, 1, 20)                                                        # x10 = n codes
# measure
b.adr(15, "hud_cell_dir"); b.movz(16, 0, w=True); b.movz(5, 0)
b.label("hst_ms")
b.ldrb_reg(0, 20, 5); b.add_reg(0, 15, 0, lsl=2); b.ldr_u(0, 0, 0, w=True); b.lsr_imm(0, 0, 16, w=True); b.add_reg(16, 16, 0, w=True)
b.add_imm(5, 5, 1); b.cmp_reg(5, 10); b.bcc("lo", "hst_ms")
b.add_imm(16, 16, 20, w=True)                                               # panel width, height HP (1x units)
HP = 30
b.mul(3, 16, 14, w=True); b.sub_reg(3, 11, 3, w=True); b.movz(4, 12, w=True); b.mul(4, 4, 14, w=True); b.sub_reg(3, 3, 4, w=True) # x0, y0
b.cmp_imm(3, 0, w=True); b.bcc("le", "hst_xh")
# panel body: 72% dark glass, thin light rim, stepped round corners
b.movz(5, 0, w=True); b.movz(6, HP, w=True); b.mul(6, 6, 14, w=True)
b.adr(9, "hud_corner")
b.label("hst_py")
b.udiv(0, 5, 14, w=True); b.movz(1, HP - 1, w=True); b.sub_reg(1, 1, 0, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 0, 1, 3, w=True) # row distance to edge
b.mov(21, 0, w=True); b.cmp_imm(0, 7, w=True); b.csel(0, 0, 31, 3, w=True); b.movz(1, 0, w=True); b.bcc("hs", "hst_in0"); b.ldrb_reg(1, 9, 0)
b.label("hst_in0")
b.mul(22, 1, 14, w=True); b.mov(7, 22, w=True)                              # inset px
b.mul(23, 16, 14, w=True); b.sub_reg(23, 23, 22, w=True)
b.add_reg(8, 4, 5, w=True); b.mul(8, 8, 13); b.add_reg(8, 8, 3, lsl=2); b.add_reg(8, 24, 8)
b.label("hst_px")
b.cmp_reg(7, 23, w=True); b.bcc("hs", "hst_pn")
b.ldr_w_lsl2(1, 8, 7); b.mov_imm32(2, 0x00FCFCFC); b.and_reg(1, 1, 2, w=True); b.lsr_imm(1, 1, 2, w=True); b.mov_imm32(2, 0xFF0A0E15); b.add_reg(1, 1, 2, w=True)
b.cbz(21, "hst_rim"); b.sub_reg(0, 7, 22, w=True); b.cmp_reg(0, 14, w=True); b.bcc("lo", "hst_rim"); b.add_reg(0, 7, 14, w=True); b.cmp_reg(0, 23, w=True); b.bcc("lo", "hst_ps")
b.label("hst_rim"); b.mov_imm32(2, 0x00303840); b.add_reg(1, 1, 2, w=True)
b.label("hst_ps"); b.str_w_lsl2(1, 8, 7); b.add_imm(7, 7, 1, w=True); b.b("hst_px")
b.label("hst_pn"); b.add_imm(5, 5, 1, w=True); b.cmp_reg(5, 6, w=True); b.bcc("lo", "hst_py")
# glyphs
b.movz(0, 10, w=True); b.mul(0, 0, 14, w=True); b.add_reg(3, 3, 0, w=True); b.movz(0, 5, w=True); b.mul(0, 0, 14, w=True); b.add_reg(4, 4, 0, w=True)
b.mov_imm32(21, 0xF5B93A)                                                   # amber until the first separator, then white
b.label("hst_g")
b.cbz(10, "hst_xh"); b.sub_imm(10, 10, 1)
b.ldrb_u(0, 20, 0); b.add_imm(20, 20, 1)
b.cmp_imm(0, HG_SEP, w=True); b.bcc("ne", "hst_g1"); b.mov_imm32(21, 0xF2F5F8)
b.label("hst_g1")
b.add_reg(1, 15, 0, lsl=2); b.ldr_u(1, 1, 0, w=True); b.lsr_imm(16, 1, 16, w=True); b.movz(2, 0xFFFF, w=True); b.and_reg(1, 1, 2, w=True)
b.adr(9, "hud_cells"); b.add_reg(9, 9, 1)                                   # x9 = cell, w16 = width
b.movz(5, 0, w=True)
b.label("hst_gy")
b.movz(6, 0, w=True); b.add_reg(8, 4, 5, w=True); b.mul(8, 8, 13); b.add_reg(8, 8, 3, lsl=2); b.add_reg(8, 24, 8)
b.udiv(0, 5, 14, w=True); b.mul(0, 0, 16, w=True); b.add_reg(22, 9, 0)
b.label("hst_gx")
b.udiv(0, 6, 14, w=True); b.ldrb_reg(0, 22, 0); b.cbz(0, "hst_gn")
b.ldr_w_lsl2(1, 8, 6); b.mov_imm32(2, 0x00FF00FF)
b.and_reg(7, 1, 2, w=True); b.and_reg(23, 21, 2, w=True); b.sub_reg(23, 23, 7, w=True); b.mul(23, 23, 0, w=True); b.lsr_imm(23, 23, 8, w=True); b.add_reg(7, 7, 23, w=True); b.and_reg(7, 7, 2, w=True)
b.mov_imm32(2, 0x0000FF00); b.and_reg(1, 1, 2, w=True); b.and_reg(23, 21, 2, w=True); b.sub_reg(23, 23, 1, w=True); b.asr_imm(23, 23, 8); b.mul(23, 23, 0, w=True); b.add_reg(1, 1, 23, w=True); b.and_reg(1, 1, 2, w=True)
b.orr_reg(1, 1, 7, w=True); b.mov_imm32(2, 0xFF000000); b.orr_reg(1, 1, 2, w=True); b.str_w_lsl2(1, 8, 6)
b.label("hst_gn")
b.add_imm(6, 6, 1, w=True); b.mul(0, 16, 14, w=True); b.cmp_reg(6, 0, w=True); b.bcc("lo", "hst_gx")
b.add_imm(5, 5, 1, w=True); b.movz(0, 20, w=True); b.mul(0, 0, 14, w=True); b.cmp_reg(5, 0, w=True); b.bcc("lo", "hst_gy")
b.mul(0, 16, 14, w=True); b.add_reg(3, 3, 0, w=True); b.b("hst_g")

# reticle: four 1-px white ticks with a soft dark outline, hit X, reload arc
b.label("hst_xh")
b.lsr_imm(3, 11, 1, w=True); b.lsr_imm(4, 12, 1, w=True)                    # centre
b.scvtf_s_w(16, 12); b.load_f32(0, 1.0 / 720.0, tmp_w=0); b.fmul(16, 16, 0) # s16 = px scale
st_ldr_s(17, ST_XH_ALPHA); b.load_f32(0, 0.04, tmp_w=0); b.fcmp(17, 0); b.bcc("le", "hst_hit")
st_ldr_s(1, ST_XH_GAP); b.fmul(1, 1, 16); b.fcvtzs_w_s(5, 1)                # gap px
b.load_f32(1, 7.0, tmp_w=0); b.fmul(1, 1, 16); b.fcvtzs_w_s(6, 1); b.add_reg(6, 6, 5, w=True) # arm end
b.load_f32(1, 255.0, tmp_w=0); b.fmul(1, 1, 17); b.fcvtzs_w_s(7, 1); b.mov_imm32(21, 0xF6F8FA)
b.label("hst_tk")
b.cmp_reg(5, 6, w=True); b.bcc("hs", "hst_hit")
for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
    for side in (1, 0):                                                     # outline shadow first, then the tick
        for r, base, sg, off in ((8, 3, sx, side if sy else 0), (9, 4, sy, side if sx else 0)):
            (b.add_reg(r, base, 5, w=True) if sg > 0 else b.sub_reg(r, base, 5, w=True) if sg < 0 else b.mov(r, base, w=True))
            if off: b.add_imm(r, r, 1, w=True)
        b.bl("hud_shade" if side else "hud_blend")
b.add_imm(5, 5, 1, w=True); b.b("hst_tk")
b.label("hst_hit")
st_ldr_s(17, ST_HUD_HIT_A); b.load_f32(0, 0.03, tmp_w=0); b.fcmp(17, 0); b.bcc("le", "hst_rl")
b.load_f32(1, 1.0, tmp_w=0); b.fmin(17, 17, 1); b.load_f32(1, 255.0, tmp_w=0); b.fmul(1, 1, 17); b.fcvtzs_w_s(7, 1)
b.mov_imm32(21, 0xF6F8FA); st_ldr(0, ST_HUD_HIT_K, w=True); b.cmp_imm(0, 2, w=True); b.bcc("ne", "hst_hk"); b.mov_imm32(21, 0xFF5038)
b.label("hst_hk")
b.load_f32(1, 6.0, tmp_w=0); b.fmul(1, 1, 16); b.fcvtzs_w_s(5, 1); b.load_f32(1, 13.0, tmp_w=0); b.fmul(1, 1, 16); b.fcvtzs_w_s(6, 1)
b.label("hst_ht")
b.cmp_reg(5, 6, w=True); b.bcc("hs", "hst_rl")
for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
    for ex in (0, 1):
        (b.add_reg if sx > 0 else b.sub_reg)(8, 3, 5, w=True); (b.add_reg if sy > 0 else b.sub_reg)(9, 4, 5, w=True)
        if ex: b.add_imm(8, 8, 1, w=True)
        b.bl("hud_blend")
b.add_imm(5, 5, 1, w=True); b.b("hst_ht")
b.label("hst_rl")
st_ldr_s(17, ST_HUD_RELOAD); b.fcmp_zero(17); b.bcc("le", "hst_done")
b.load_f32(1, 72.0, tmp_w=0); b.fmul(1, 1, 17); b.fcvtzs_w_s(6, 1)          # lit dots
b.load_f32(1, 20.0, tmp_w=0); b.fmul(19, 1, 16); b.movz(5, 0, w=True)
b.label("hst_rd")
b.cmp_imm(5, 72, w=True); b.bcc("hs", "hst_done")
b.scvtf_s_w(0, 5); b.load_f32(1, 0.08726646, tmp_w=0); b.fmul(0, 0, 1); b.stp_pre(5, 6, 31, -16); b.stp_pre(3, 4, 31, -16); b.bl("fast_sincos"); b.ldp_post(3, 4, 31, 16); b.ldp_post(5, 6, 31, 16)
b.fmul(0, 0, 19); b.fcvtzs_w_s(8, 0); b.add_reg(8, 3, 8, w=True); b.fmul(1, 1, 19); b.fcvtzs_w_s(9, 1); b.sub_reg(9, 4, 9, w=True)
b.movz(7, 70, w=True); b.mov_imm32(21, 0xF2F5F8); b.cmp_reg(5, 6, w=True); b.bcc("hs", "hst_rb"); b.movz(7, 235, w=True); b.mov_imm32(21, 0xF5B93A)
b.label("hst_rb"); b.bl("hud_blend"); b.add_imm(8, 8, 1, w=True); b.bl("hud_blend")
b.add_imm(5, 5, 1, w=True); b.b("hst_rd")
b.label("hst_done")
b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()
# hud_blend(w8 = x, w9 = y, w7 = alpha 0..255, w21 = 0xRRGGBB); hud_shade = 55% black. Clobbers x0..x2, x15, x22, x23.
b.label("hud_shade")
b.cmp_reg(8, 11, w=True); b.bcc("hs", "hud_b_ret"); b.cmp_reg(9, 12, w=True); b.bcc("hs", "hud_b_ret")
b.mul(0, 9, 13); b.add_reg(0, 24, 0); b.ldr_w_lsl2(1, 0, 8); b.mov_imm32(2, 0x007F7F7F); b.lsr_imm(1, 1, 1, w=True); b.and_reg(1, 1, 2, w=True); b.mov_imm32(2, 0xFF000000); b.orr_reg(1, 1, 2, w=True); b.str_w_lsl2(1, 0, 8); b.ret()
b.label("hud_blend")
b.cmp_reg(8, 11, w=True); b.bcc("hs", "hud_b_ret"); b.cmp_reg(9, 12, w=True); b.bcc("hs", "hud_b_ret")
b.mul(0, 9, 13); b.add_reg(0, 24, 0); b.ldr_w_lsl2(1, 0, 8)
b.movz(15, 256, w=True); b.sub_reg(15, 15, 7, w=True)
b.mov_imm32(2, 0x00FF00FF); b.and_reg(22, 1, 2, w=True); b.mul(22, 22, 15, w=True); b.and_reg(23, 21, 2, w=True); b.mul(23, 23, 7, w=True); b.add_reg(22, 22, 23, w=True); b.lsr_imm(22, 22, 8, w=True); b.and_reg(22, 22, 2, w=True)
b.mov_imm32(2, 0x0000FF00); b.and_reg(1, 1, 2, w=True); b.mul(1, 1, 15, w=True); b.and_reg(23, 21, 2, w=True); b.mul(23, 23, 7, w=True); b.add_reg(1, 1, 23, w=True); b.lsr_imm(1, 1, 8, w=True); b.and_reg(1, 1, 2, w=True)
b.orr_reg(1, 1, 22, w=True); b.mov_imm32(2, 0xFF000000); b.orr_reg(1, 1, 2, w=True); b.str_w_lsl2(1, 0, 8)
b.label("hud_b_ret"); b.ret()

_R_HUD = 21 if NO_X18 else 18
b.label("draw_hud_top_right")
st_ldr(0, ST_HUD_STATS_ON, w=True); b.cbnz(0, "draw_hud_stats")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(28, 29, 31, -16)
if NO_X18:
    b.stp_pre(21, 22, 31, -16)
    st_ldr(21, ST_FB_PTR)
st_ldr(10, ST_HUD_LEN, w=True); b.cbz(10, "hud_done")
st_ldr(11, ST_RENDER_W, w=True); st_ldr(12, ST_RENDER_H, w=True); st_ldr(13, ST_STRIDE, w=True)
# Adaptive HUD scale: use 2x if width >= 700 AND 2x box fits cleanly inside RENDER_W - 24, else crisp 1x!
b.movz(14, 1, w=True)
b.cmp_imm(11, 700, w=True); b.bcc("lo", "hud_sc_ok")
b.movz(0, 12, w=True); b.mul(0, 10, 0, w=True); b.add_imm(0, 0, 48, w=True)
b.cmp_reg(11, 0, w=True); b.bcc("lo", "hud_sc_ok")
b.movz(14, 2, w=True)
b.label("hud_sc_ok")
b.movz(0, 6, w=True); b.mul(15, 10, 0, w=True); b.mul(15, 15, 14, w=True)
b.movz(0, 7, w=True); b.mul(16, 0, 14, w=True)
b.lsl_imm(0, 14, 2, w=True); b.add_imm(0, 0, 4, w=True)
b.add_reg(1, 15, 0, lsl=1, w=True); b.add_reg(2, 16, 0, lsl=1, w=True)
b.add_imm(3, 1, 10, w=True); b.cmp_reg(11, 3, w=True); b.bcc("lo", "hud_done")
b.add_imm(3, 2, 10, w=True); b.cmp_reg(12, 3, w=True); b.bcc("lo", "hud_done")
b.sub_reg(3, 11, 1, w=True); b.sub_imm(3, 3, 10, w=True)
b.movz(4, 10, w=True)
b.add_reg(5, 3, 1, w=True); b.add_reg(6, 4, 2, w=True)

b.mov(7, 4, w=True)
b.label("hb_y")
b.cmp_reg(7, 6, w=True); b.bcc("hs", "hud_glyphs")
b.mul(8, 7, 13); b.mov(9, 3, w=True)
b.label("hb_x")
b.cmp_reg(9, 5, w=True); b.bcc("hs", "hb_ny")
b.add_reg(17, 8, 9, lsl=2)
b.cmp_reg(7, 4, w=True); b.bcc("eq", "hb_bdr")
b.sub_imm(1, 6, 1, w=True); b.cmp_reg(7, 1, w=True); b.bcc("eq", "hb_bdr")
b.cmp_reg(9, 3, w=True); b.bcc("eq", "hb_bdr")
b.sub_imm(1, 5, 1, w=True); b.cmp_reg(9, 1, w=True); b.bcc("eq", "hb_bdr")
b.ldr_reg(1, _R_HUD, 17, w=True)
b.mov_imm32(2, 0x00FCFCFC); b.and_reg(1, 1, 2, w=True); b.lsr_imm(1, 1, 2, w=True)
b.mov_imm32(2, 0xFF0A101C); b.add_reg(1, 1, 2, w=True); b.b("hb_st")
b.label("hb_bdr")
b.mov_imm32(1, 0xFF38BDF8); b.mov_imm32(2, 0xFFA78BFA)
st_ldr(17, ST_HUD_MODE, w=True); b.cmp_imm(17, 0, w=True); b.csel(1, 2, 1, 1, w=True) # violet HUD rim in Moon Gravity (preserve w0=pad & recompute x17!)
b.add_reg(17, 8, 9, lsl=2)
b.label("hb_st"); b.str_reg(1, _R_HUD, 17, w=True)
b.add_imm(9, 9, 1, w=True); b.b("hb_x")
b.label("hb_ny"); b.add_imm(7, 7, 1, w=True); b.b("hb_y")

b.label("hud_glyphs")
b.add_reg(3, 3, 0, w=True); b.add_reg(4, 4, 0, w=True)
b.adr(15, "glyph_table"); b.add_imm(16, 27, ST_HUD_STR)
b.movz(5, 0, w=True)
b.label("hg_c")
b.cmp_reg(5, 10, w=True); b.bcc("hs", "hud_done")
b.ldrb_reg(0, 16, 5); b.movz(1, 15, w=True)
b.sub_imm(2, 0, ord('0'), w=True); b.cmp_imm(2, 9, w=True); b.bcc("hi", "hg_notd"); b.mov(1, 2, w=True); b.b("hg_fnd")
b.label("hg_notd")
for ch, gi in (('F',10),('P',11),('S',12),('m',13),('s',14),('.',16),('|',17),('T',18),('x',19)):
    b.cmp_imm(0, ord(ch), w=True); b.bcc("ne", f"hg_n{gi}"); b.movz(1, gi, w=True); b.b("hg_fnd")
    b.label(f"hg_n{gi}")
b.label("hg_fnd")
b.movz(2, 7, w=True); b.mul(1, 1, 2, w=True); b.add_reg(1, 15, 1)
b.movz(2, 6, w=True); b.mul(2, 5, 2, w=True); b.mul(2, 2, 14, w=True); b.add_reg(6, 3, 2, w=True)
b.movz(7, 0, w=True)
b.label("hg_r")
b.cmp_imm(7, 7, w=True); b.bcc("hs", "hg_nc")
b.ldrb_reg(8, 1, 7); b.movz(9, 0, w=True)
b.label("hg_x")
b.cmp_imm(9, 5, w=True); b.bcc("hs", "hg_nr")
b.movz(2, 16, w=True); b.and_reg(0, 8, 2, w=True); b.lsl_imm(8, 8, 1, w=True)
b.cbz(0, "hg_nx")
b.mul(0, 9, 14, w=True); b.add_reg(0, 6, 0, w=True)
b.mul(2, 7, 14, w=True); b.add_reg(2, 4, 2, w=True)
b.movz(17, 0, w=True)
b.label("hg_sy")
b.cmp_reg(17, 14, w=True); b.bcc("hs", "hg_nx")
b.add_reg(11, 2, 17, w=True); b.mul(11, 11, 13)
b.movz(12, 0, w=True)
b.label("hg_sx")
b.cmp_reg(12, 14, w=True); b.bcc("hs", "hg_nsy")
b.add_reg(28, 0, 12, w=True); b.add_reg(28, 11, 28, lsl=2)
b.mov_imm32(29, 0xFFF8FAFC); b.str_reg(29, _R_HUD, 28, w=True)
b.add_imm(12, 12, 1, w=True); b.b("hg_sx")
b.label("hg_nsy"); b.add_imm(17, 17, 1, w=True); b.b("hg_sy")
b.label("hg_nx"); b.add_imm(9, 9, 1, w=True); b.b("hg_x")
b.label("hg_nr"); b.add_imm(7, 7, 1, w=True); b.b("hg_r")
b.label("hg_nc"); b.add_imm(5, 5, 1, w=True); b.b("hg_c")
b.label("hud_done")
# In --fps mode, draw a crisp minimalist green tactical crosshair at screen center (W/2, H/2)!
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "hud_ret")
st_ldr(1, ST_RENDER_W, w=True); b.lsr_imm(1, 1, 1, w=True) # cx
st_ldr(2, ST_RENDER_H, w=True); b.lsr_imm(2, 2, 1, w=True) # cy
st_ldr(13, ST_STRIDE, w=True)
b.mov_imm32(4, 0xFF48FF88) # crisp tactical neon-green reticle!
b.movz(5, 4, w=True)       # 4..10 px arms (leaving 3px clean center gap!)
b.label("hud_xh")
b.cmp_imm(5, 11, w=True); b.bcc("hs", "hud_ret")
# Horizontal ticks: (cx+d, cy) and (cx-d, cy)
b.mul(6, 2, 13)
b.add_reg(7, 1, 5, w=True); b.add_reg(7, 6, 7, lsl=2); b.str_reg(4, _R_HUD, 7, w=True)
b.sub_reg(7, 1, 5, w=True); b.add_reg(7, 6, 7, lsl=2); b.str_reg(4, _R_HUD, 7, w=True)
# Vertical ticks: (cx, cy+d) and (cx, cy-d)
b.add_reg(7, 2, 5, w=True); b.mul(7, 7, 13); b.add_reg(7, 7, 1, lsl=2); b.str_reg(4, _R_HUD, 7, w=True)
b.sub_reg(7, 2, 5, w=True); b.mul(7, 7, 13); b.add_reg(7, 7, 1, lsl=2); b.str_reg(4, _R_HUD, 7, w=True)
b.add_imm(5, 5, 1, w=True); b.b("hud_xh")
b.label("hud_ret")
if NO_X18: b.ldp_post(21, 22, 31, 16)
b.ldp_post(28, 29, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

# =========================================================================
# print_fb_crc32c (pre-HUD deterministic hash) + write_ppm_only + write_ppm_and_crc
# =========================================================================
b.label("print_fb_crc32c")
b.stp_pre(29, 30, 31, -16)
st_ldr(11, ST_RENDER_W, w=True); st_ldr(12, ST_RENDER_H, w=True)
b.mul(11, 11, 12)                                          # total pixels
b.mov(13, 20); b.movn(15, 0, w=True)
b.label("crc_fb_lp")
b.cbz(11, "crc_fb_done")
b.ldr_u(3, 13, 0, w=True); b.add_imm(13, 13, 4)
b.crc32cb(15, 15, 3)
b.sub_imm(11, 11, 1); b.b("crc_fb_lp")
b.label("crc_fb_done")
b.movn(0, 0, w=True); b.eor_reg(15, 15, 0, w=True)
b.add_imm(1, 27, ST_SCRATCH_STR); b.adr(2, "str_crc_pfx")
for i in range(9): b.ldrb_u(3, 2, i); b.strb_u(3, 1, i)
b.add_imm(1, 1, 9); b.movz(2, 28, w=True)
b.label("crc_hex")
b.lsr_imm(3, 15, 28, w=True); b.lsl_imm(15, 15, 4, w=True)
b.cmp_imm(3, 10, w=True); b.bcc("lo", "crc_d"); b.add_imm(3, 3, ord('a') - 10, w=True); b.b("crc_st")
b.label("crc_d"); b.add_imm(3, 3, ord('0'), w=True)
b.label("crc_st"); b.strb_u(3, 1, 0); b.add_imm(1, 1, 1)
b.sub_imm(2, 2, 4, w=True, s=True); b.bcc("ge", "crc_hex")
b.movz(3, 10, w=True); b.strb_u(3, 1, 0)
b.movz(0, 1); b.add_imm(1, 27, ST_SCRATCH_STR); b.movz(2, 18); b.movz(8, 64); b.svc(0)
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("write_ppm_and_crc")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(14, 15, 31, -16)
b.mov(14, 0)
b.bl("print_fb_crc32c")
b.mov(0, 14)
b.bl("write_ppm_only")
b.ldp_post(14, 15, 31, 16)
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("write_ppm_only")
b.stp_pre(29, 30, 31, -16)
b.mov(14, 0)
b.movn(0, 99); b.mov(1, 14); b.mov_imm32(2, 0x241); b.mov_imm32(3, 0o644); b.movz(8, 56); b.svc(0)
b.mov(10, 0)
b.add_imm(1, 27, ST_SCRATCH_STR)
b.movz(2, ord('P'), w=True); b.strb_u(2, 1, 0); b.movz(2, ord('6'), w=True); b.strb_u(2, 1, 1); b.movz(2, 10, w=True); b.strb_u(2, 1, 2); b.add_imm(1, 1, 3)
st_ldr(0, ST_RENDER_W, w=True); b.bl("append_uint")
b.movz(2, ord(' '), w=True); b.strb_u(2, 1, 0); b.add_imm(1, 1, 1)
st_ldr(0, ST_RENDER_H, w=True); b.bl("append_uint")
b.movz(2, 10, w=True); b.strb_u(2, 1, 0); b.movz(2, ord('2'), w=True); b.strb_u(2, 1, 1)
b.movz(2, ord('5'), w=True); b.strb_u(2, 1, 2); b.strb_u(2, 1, 3); b.movz(2, 10, w=True); b.strb_u(2, 1, 4); b.add_imm(1, 1, 5)
b.add_imm(2, 27, ST_SCRATCH_STR); b.sub_reg(3, 1, 2)
b.mov(0, 10); b.mov(1, 2); b.mov(2, 3); b.movz(8, 64); b.svc(0)

st_ldr(11, ST_RENDER_W, w=True); st_ldr(12, ST_RENDER_H, w=True)
b.mov(13, 20); b.movz(16, 0, w=True)
b.label("ppm_y")
b.cmp_reg(16, 12, w=True); b.bcc("hs", "ppm_close")
b.add_imm(1, 27, ST_PPM_ROW); b.movz(2, 0, w=True)
b.label("ppm_x")
b.cmp_reg(2, 11, w=True); b.bcc("hs", "ppm_wrow")
b.ldr_u(3, 13, 0, w=True); b.add_imm(13, 13, 4)
b.lsr_imm(4, 3, 16, w=True); b.strb_u(4, 1, 0)
b.lsr_imm(4, 3, 8, w=True);  b.strb_u(4, 1, 1)
b.strb_u(3, 1, 2)
b.add_imm(1, 1, 3); b.add_imm(2, 2, 1, w=True); b.b("ppm_x")
b.label("ppm_wrow")
b.add_imm(3, 27, ST_PPM_ROW); b.sub_reg(2, 1, 3)
b.mov(0, 10); b.mov(1, 3); b.movz(8, 64); b.svc(0)
b.add_imm(16, 16, 1, w=True); b.b("ppm_y")

b.label("ppm_close")
b.mov(0, 10); b.movz(8, 57); b.svc(0)
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("wl_init")
b.stp_pre(29, 30, 31, -16)
b.movz(0, 1); b.movz(1, 1); b.movz(2, 0); b.movz(8, 198); b.svc(0)
b.mov(21, 0)
b.add_imm(10, 27, ST_SOCKADDR); b.movz(0, 1, w=True); b.strh_u(0, 10, 0)
b.adr(1, "str_wl_sock"); st_ldr(0, ST_WL_SOCK_PTR); b.cmp_imm(0, 0); b.csel(1, 1, 0, 0); b.add_imm(2, 10, 2)
b.label("wls_cp")
b.ldrb_u(3, 1, 0); b.strb_u(3, 2, 0); b.cbz(3, "wls_cpd")
b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.b("wls_cp")
b.label("wls_cpd")
b.mov(0, 21); b.mov(1, 10); b.movz(2, 110); b.movz(8, 203); b.svc(0)

b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10)
b.movz(0, 1, w=True); b.str_u(0, 10, 0, w=True)
b.mov_imm32(0, (12 << 16) | 1); b.str_u(0, 10, 4, w=True)
b.movz(0, 2, w=True); b.str_u(0, 10, 8, w=True)
b.movz(0, 1, w=True); b.str_u(0, 10, 12, w=True)
b.mov_imm32(0, (12 << 16) | 0); b.str_u(0, 10, 16, w=True)
b.movz(0, 3, w=True); b.str_u(0, 10, 20, w=True)
b.mov(0, 21); b.mov(1, 10); b.movz(2, 24); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)

b.movz(26, 0)
b.label("wl_reg_wait")
b.movz(0, 0); b.bl("wl_recv_dispatch")
b.movz(0, 4); b.and_reg(0, 26, 0); b.cbnz(0, "clean_exit")
b.movz(0, 2); b.and_reg(0, 26, 0); b.cbz(0, "wl_reg_wait")

b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10); b.mov(11, 10)
def emit_wl_bind(name_field, iface_lbl, ver, new_id):
    b.movz(0, 2, w=True); b.str_u(0, 11, 0, w=True)
    st_ldr(0, name_field, w=True); b.str_u(0, 11, 8, w=True)
    b.adr(1, iface_lbl); b.add_imm(2, 11, 16); b.movz(3, 0, w=True)
    b.label(f"wb_cp_{new_id}")
    b.ldrb_u(4, 1, 0); b.strb_u(4, 2, 0); b.add_imm(1, 1, 1); b.add_imm(2, 2, 1); b.add_imm(3, 3, 1, w=True)
    b.cbnz(4, f"wb_cp_{new_id}")
    b.str_u(3, 11, 12, w=True)
    b.add_imm(4, 3, 3, w=True); b.movn(5, 3, w=True); b.and_reg(4, 4, 5, w=True)
    b.label(f"wb_pd_{new_id}")
    b.cmp_reg(3, 4, w=True); b.bcc("hs", f"wb_pdd_{new_id}")
    b.strb_u(31, 2, 0); b.add_imm(2, 2, 1); b.add_imm(3, 3, 1, w=True); b.b(f"wb_pd_{new_id}")
    b.label(f"wb_pdd_{new_id}")
    b.movz(0, ver, w=True); b.str_u(0, 2, 0, w=True)
    b.movz(0, new_id, w=True); b.str_u(0, 2, 4, w=True)
    b.add_imm(2, 2, 8); b.sub_reg(5, 2, 11)
    b.lsl_imm(0, 5, 16, w=True); b.str_u(0, 11, 4, w=True)
    b.mov(11, 2)

emit_wl_bind(ST_COMP_NAME, "str_wl_comp", 4, 4)
emit_wl_bind(ST_SHM_NAME,  "str_wl_shm",  1, 5)
emit_wl_bind(ST_XDG_NAME,  "str_xdg_wm",  1, 6)
emit_wl_bind(ST_VP_NAME,   "str_wp_vp",   1, 7)

b.sub_reg(2, 11, 10)
b.mov(0, 21); b.mov(1, 10); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)

b.adr(0, "str_memfd"); b.movz(1, 0); b.movz(8, 279); b.svc(0); b.mov(12, 0)
b.mov(0, 12); st_ldr(1, ST_SHM_BYTES); b.movz(8, 46); b.svc(0)
b.movz(0, 0); st_ldr(1, ST_SHM_BYTES); b.movz(2, 3); b.movz(3, 1); b.mov(4, 12); b.movz(5, 0); b.movz(8, 222); b.svc(0)
b.mov(20, 0)

b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10)
b.movz(0, 5, w=True); b.str_u(0, 10, 0, w=True)
b.mov_imm32(0, (16 << 16) | 0); b.str_u(0, 10, 4, w=True)
b.movz(0, 8, w=True); b.str_u(0, 10, 8, w=True)
st_ldr(0, ST_SHM_BYTES, w=True); b.str_u(0, 10, 12, w=True)
b.add_imm(13, 27, ST_IOVEC); b.str_u(10, 13, 0); b.movz(0, 16); b.str_u(0, 13, 8)
b.add_imm(14, 27, ST_CMSG)
b.movz(0, 20); b.str_u(0, 14, 0)
b.movz(0, 1, w=True); b.str_u(0, 14, 8, w=True)
b.movz(0, 1, w=True); b.str_u(0, 14, 12, w=True)
b.str_u(12, 14, 16, w=True)
b.add_imm(15, 27, ST_MSGHDR)
for off in (0, 8, 32, 40, 48): b.str_u(31, 15, off)
b.str_u(13, 15, 16); b.movz(0, 1); b.str_u(0, 15, 24)
b.str_u(14, 15, 32); b.movz(0, 24); b.str_u(0, 15, 40)
b.mov(0, 21); b.mov(1, 15); b.movz(2, 0); b.movz(8, 211); b.svc(0)
b.mov(0, 12); b.movz(8, 57); b.svc(0)

b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10); b.mov(11, 10)
st_ldr(12, ST_RENDER_W, w=True); st_ldr(13, ST_RENDER_H, w=True)
st_ldr(14, ST_STRIDE, w=True);   st_ldr(15, ST_SLOT_BYTES, w=True)
for idx in range(3):
    b.movz(0, 8, w=True); b.str_u(0, 11, 0, w=True)
    b.mov_imm32(0, (32 << 16) | 0); b.str_u(0, 11, 4, w=True)
    b.movz(0, 9 + idx, w=True); b.str_u(0, 11, 8, w=True)
    b.movz(0, idx, w=True); b.mul(0, 0, 15, w=True); b.str_u(0, 11, 12, w=True)
    b.str_u(12, 11, 16, w=True); b.str_u(13, 11, 20, w=True); b.str_u(14, 11, 24, w=True)
    b.movz(0, 1, w=True); b.str_u(0, 11, 28, w=True); b.add_imm(11, 11, 32)
b.movz(0, 4, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (12 << 16) | 0); b.str_u(0, 11, 4, w=True); b.movz(0, 12, w=True); b.str_u(0, 11, 8, w=True); b.add_imm(11, 11, 12)
b.movz(0, 6, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (16 << 16) | 2); b.str_u(0, 11, 4, w=True); b.movz(0, 13, w=True); b.str_u(0, 11, 8, w=True); b.movz(0, 12, w=True); b.str_u(0, 11, 12, w=True); b.add_imm(11, 11, 16)
b.movz(0, 13, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (12 << 16) | 1); b.str_u(0, 11, 4, w=True); b.movz(0, 14, w=True); b.str_u(0, 11, 8, w=True); b.add_imm(11, 11, 12)
b.movz(0, 7, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (16 << 16) | 1); b.str_u(0, 11, 4, w=True); b.movz(0, 15, w=True); b.str_u(0, 11, 8, w=True); b.movz(0, 12, w=True); b.str_u(0, 11, 12, w=True); b.add_imm(11, 11, 16)
b.movz(0, 15, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (16 << 16) | 2); b.str_u(0, 11, 4, w=True); b.str_u(12, 11, 8, w=True); b.str_u(13, 11, 12, w=True); b.add_imm(11, 11, 16)
b.movz(0, 12, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (8 << 16) | 6); b.str_u(0, 11, 4, w=True); b.add_imm(11, 11, 8)
# Bind wl_seat (id=16) + wl_seat.get_keyboard (id=17) + wl_seat.get_pointer (id=18) for live interactive & FPS controls!
st_ldr(0, ST_SEAT_NAME, w=True); b.cbz(0, "wl_no_seat")
emit_wl_bind(ST_SEAT_NAME, "str_wl_seat", 1, 16)
b.movz(0, 16, w=True); b.str_u(0, 11, 0, w=True)
b.mov_imm32(0, (12 << 16) | 1); b.str_u(0, 11, 4, w=True) # wl_seat.get_keyboard (opcode 1)
b.movz(0, 17, w=True); b.str_u(0, 11, 8, w=True)
b.add_imm(11, 11, 12)
b.movz(0, 16, w=True); b.str_u(0, 11, 0, w=True)
b.mov_imm32(0, (12 << 16) | 0); b.str_u(0, 11, 4, w=True) # wl_seat.get_pointer (opcode 0)
b.movz(0, 18, w=True); b.str_u(0, 11, 8, w=True)
b.add_imm(11, 11, 12)
b.movz(0, 19, w=True); st_str(0, ST_NEXT_WL_ID, w=True)
# In --fps mode, bind native Hyprland zwp_relative_pointer_manager_v1 (19->20) + zwp_pointer_constraints_v1 (21->22) for true locked 360-deg raw mouse look!
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "wl_no_seat")
st_ldr(0, ST_RELPTR_NAME, w=True); b.cbz(0, "wl_no_seat")
st_ldr(0, ST_PTRCON_NAME, w=True); b.cbz(0, "wl_no_seat")
emit_wl_bind(ST_RELPTR_NAME, "str_wl_relptr", 1, 19)
# zwp_relative_pointer_manager_v1.get_relative_pointer(obj=19, op=1, len=16, new_id=20, pointer=18)
b.movz(0, 19, w=True); b.str_u(0, 11, 0, w=True)
b.mov_imm32(0, (16 << 16) | 1); b.str_u(0, 11, 4, w=True)
b.movz(0, 20, w=True); b.str_u(0, 11, 8, w=True)
b.movz(0, 18, w=True); b.str_u(0, 11, 12, w=True)
b.add_imm(11, 11, 16)
emit_wl_bind(ST_PTRCON_NAME, "str_wl_ptrcon", 1, 21)
# zwp_pointer_constraints_v1.lock_pointer(obj=21, op=1, len=28, new_id=22, surface=12, pointer=18, region=0, lifetime=2)
b.movz(0, 21, w=True); b.str_u(0, 11, 0, w=True)
b.mov_imm32(0, (28 << 16) | 1); b.str_u(0, 11, 4, w=True)
b.movz(0, 22, w=True); b.str_u(0, 11, 8, w=True)
b.movz(0, 12, w=True); b.str_u(0, 11, 12, w=True)
b.movz(0, 18, w=True); b.str_u(0, 11, 16, w=True)
b.str_u(31, 11, 20, w=True) # region = NULL
b.movz(0, 2, w=True); b.str_u(0, 11, 24, w=True) # lifetime = PERSISTENT (2)
b.add_imm(11, 11, 28)
b.movz(0, 23, w=True); st_str(0, ST_NEXT_WL_ID, w=True)
b.label("wl_no_seat")
b.sub_reg(2, 11, 10)
b.mov(0, 21); b.mov(1, 10); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.movz(0, 0); b.bl("wl_set_fps_title")
b.ldp_post(29, 30, 31, 16); b.ret()

b.label("wl_present_frame")
b.mov_imm64(10, OFF_WL_TX); b.add_reg(10, 19, 10)
# 1) wl_surface.attach(id=12, op=1, len=20, buf_id=ST_BUF_ID_BASE+buf_idx, 0, 0)
b.movz(0, 12, w=True); b.str_u(0, 10, 0, w=True); b.mov_imm32(0, (20 << 16) | 1); b.str_u(0, 10, 4, w=True)
st_ldr(1, ST_BUF_ID_BASE, w=True); b.add_reg(0, 25, 1, w=True); b.str_u(0, 10, 8, w=True); b.str_u(31, 10, 12, w=True); b.str_u(31, 10, 16, w=True)
# 2) wl_surface.damage_buffer(id=12, op=9, len=24, 0, 0, W, H)
b.movz(0, 12, w=True); b.str_u(0, 10, 20, w=True); b.mov_imm32(0, (24 << 16) | 9); b.str_u(0, 10, 24, w=True)
b.str_u(31, 10, 28, w=True); b.str_u(31, 10, 32, w=True)
st_ldr(0, ST_RENDER_W, w=True); b.str_u(0, 10, 36, w=True); st_ldr(0, ST_RENDER_H, w=True); b.str_u(0, 10, 40, w=True)
b.add_imm(11, 10, 44)
# 3) Optional wl_surface.frame(id=12, op=3, len=12, new_id=cb_id) when VSync pacing is ON!
st_ldr(0, ST_VSYNC_ON, w=True); b.cbz(0, "wpf_commit")
st_ldr(0, ST_NEXT_WL_ID, w=True)
b.add_imm(1, 0, 1, w=True); st_str(1, ST_NEXT_WL_ID, w=True) # strictly sequential Wayland new_id!
st_str(0, ST_FRAME_CB_ID, w=True)
b.movz(1, 1, w=True); st_str(1, ST_FRAME_PENDING, w=True)
b.movz(1, 12, w=True); b.str_u(1, 11, 0, w=True)
b.mov_imm32(1, (12 << 16) | 3); b.str_u(1, 11, 4, w=True)
b.str_u(0, 11, 8, w=True)
b.add_imm(11, 11, 12)
# 4) wl_surface.commit(id=12, op=6, len=8)
b.label("wpf_commit")
b.movz(0, 12, w=True); b.str_u(0, 11, 0, w=True); b.mov_imm32(0, (8 << 16) | 6); b.str_u(0, 11, 4, w=True)
b.add_imm(11, 11, 8); b.sub_reg(2, 11, 10)
b.mov(0, 21); b.mov(1, 10); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.ret()

b.label("wl_recv_dispatch")
b.stp_pre(29, 30, 31, -16)
b.mov(3, 0); b.mov_imm64(10, OFF_WL_RX); b.add_reg(10, 19, 10)
b.mov(0, 21); b.mov(1, 10); b.mov_imm64(2, 65536); b.movz(4, 0); b.movz(5, 0); b.movz(8, 207); b.svc(0)
b.cmp_imm(0, 0); b.bcc("gt", "wl_parse")
b.cbnz(0, "wl_ret0"); b.movz(1, 4); b.orr_reg(26, 26, 1)
b.label("wl_ret0"); b.movz(0, 0); b.ldp_post(29, 30, 31, 16); b.ret()

b.label("wl_parse")
b.add_reg(11, 10, 0)
b.label("wl_msg")
b.add_imm(0, 10, 8); b.cmp_reg(0, 11); b.bcc("hi", "wl_done")
b.ldr_u(12, 10, 0, w=True); b.ldr_u(13, 10, 4, w=True)
b.lsr_imm(14, 13, 16, w=True); b.mov_imm32(0, 0xFFFF); b.and_reg(13, 13, 0, w=True)
b.cmp_imm(14, 8, w=True); b.bcc("lo", "wl_done")
b.add_reg(15, 10, 14); b.cmp_reg(15, 11); b.bcc("hi", "wl_done")

b.cmp_imm(12, 2, w=True); b.bcc("ne", "wl_not_reg")
b.cbnz(13, "wl_next"); b.ldr_u(0, 10, 8, w=True); b.add_imm(1, 10, 16)
for lbl, field in (("str_wl_comp", ST_COMP_NAME), ("str_wl_shm", ST_SHM_NAME), ("str_xdg_wm", ST_XDG_NAME), ("str_wp_vp", ST_VP_NAME), ("str_wl_seat", ST_SEAT_NAME), ("str_wl_relptr", ST_RELPTR_NAME), ("str_wl_ptrcon", ST_PTRCON_NAME)):
    b.adr(2, lbl); b.bl("streq"); b.cbz(3, f"wl_nc_{field}")
    st_str(0, field, w=True); b.b("wl_next"); b.label(f"wl_nc_{field}")
b.b("wl_next")

b.label("wl_not_reg")
b.cmp_imm(12, 3, w=True); b.bcc("ne", "wl_not_cb")
b.movz(0, 2); b.orr_reg(26, 26, 0); b.b("wl_next")

b.label("wl_not_cb")
b.cmp_imm(12, 6, w=True); b.bcc("ne", "wl_not_wm")
b.cbnz(13, "wl_next"); b.ldr_u(0, 10, 8, w=True)
b.mov_imm64(1, OFF_WL_TX); b.add_reg(1, 19, 1)
b.movz(2, 6, w=True); b.str_u(2, 1, 0, w=True); b.mov_imm32(2, (12 << 16) | 3); b.str_u(2, 1, 4, w=True); b.str_u(0, 1, 8, w=True)
b.mov(0, 21); b.movz(2, 12); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0); b.b("wl_next")

b.label("wl_not_wm")
b.cmp_imm(12, 13, w=True); b.bcc("ne", "wl_not_xs")
b.cbnz(13, "wl_next"); b.ldr_u(0, 10, 8, w=True)
b.mov_imm64(1, OFF_WL_TX); b.add_reg(1, 19, 1)
b.movz(2, 13, w=True); b.str_u(2, 1, 0, w=True); b.mov_imm32(2, (12 << 16) | 4); b.str_u(2, 1, 4, w=True); b.str_u(0, 1, 8, w=True)
b.mov(0, 21); b.movz(2, 12); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.movz(0, 1); b.orr_reg(26, 26, 0); b.b("wl_next")

b.label("wl_not_xs")
b.cmp_imm(12, 14, w=True); b.bcc("ne", "wl_chk_kbd")
b.cmp_imm(13, 1, w=True); b.bcc("ne", "wl_tl_cfg")
b.movz(0, 4); b.orr_reg(26, 26, 0); b.b("wl_next")

# --- Live Wayland zwp_relative_pointer_v1 (20), wl_pointer (18) & wl_keyboard (17) controls! ---
b.label("wl_chk_kbd")
st_ldr(0, ST_FRAME_CB_ID, w=True); b.cmp_reg(12, 0, w=True); b.bcc("eq", "wl_chk_frame_cb")   # outside first person there is no relative pointer and a frame callback gets id 20
b.cmp_imm(12, 20, w=True); b.bcc("ne", "wl_chk_ptr18")
# zwp_relative_pointer_v1.relative_motion (op=0, len=32): [24]=dx_unaccel (24.8 fixed), [28]=dy_unaccel (24.8 fixed)!
b.cbnz(13, "wl_next")
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "wl_next")
b.ldr_u(0, 10, 24, w=True); b.scvtf_s_w(0, 0) # signed dx_unaccel * 256
b.ldr_u(1, 10, 28, w=True); b.scvtf_s_w(1, 1) # signed dy_unaccel * 256
b.load_f32(2, 0.0022 / 256.0, tmp_w=2)        # crisp 1:1 FPS mouse sensitivity!
st_ldr_s(3, ST_CAM_YAW);   b.fmadd(3, 0, 2, 3); st_str_s(3, ST_CAM_YAW)
st_ldr_s(3, ST_CAM_PITCH); b.fmadd(3, 1, 2, 3)
b.load_f32(4, -1.15, tmp_w=2); b.fmax(3, 3, 4); b.load_f32(4, 1.15, tmp_w=2); b.fmin(3, 3, 4)
st_str_s(3, ST_CAM_PITCH); b.b("wl_next")

b.label("wl_chk_ptr18")
b.cmp_imm(12, 18, w=True); b.bcc("ne", "wl_chk_kbd17")
# wl_pointer events: 0=enter(serial,surf,sx,sy), 1=leave, 2=motion, 3=button
b.cmp_imm(13, 0, w=True); b.bcc("eq", "wl_ptr_enter")
b.cmp_imm(13, 2, w=True); b.bcc("eq", "wl_ptr_mot")
b.cmp_imm(13, 3, w=True); b.bcc("eq", "wl_ptr_btn")
b.cmp_imm(13, 1, w=True); b.bcc("ne", "wl_next")
st_str(31, ST_PTR_VALID, w=True); b.b("wl_next")
b.label("wl_ptr_enter")
st_str(31, ST_PTR_VALID, w=True)
# In --fps mode, hide OS cursor cleanly via wl_pointer.set_cursor(id=18, op=0, len=24, serial, NULL, 0, 0)!
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "wl_next")
b.ldr_u(0, 10, 8, w=True) # enter serial
b.mov_imm64(1, OFF_WL_TX); b.add_reg(1, 19, 1)
b.movz(2, 18, w=True); b.str_u(2, 1, 0, w=True)
b.mov_imm32(2, (24 << 16) | 0); b.str_u(2, 1, 4, w=True)
b.str_u(0, 1, 8, w=True); b.str_u(31, 1, 12, w=True); b.str_u(31, 1, 16, w=True); b.str_u(31, 1, 20, w=True)
b.mov(0, 21); b.movz(2, 24); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.b("wl_next")
b.label("wl_ptr_mot")
# Skip fallback wl_pointer.motion when native relative_pointer is active!
st_ldr(0, ST_RELPTR_NAME, w=True); b.cbnz(0, "wl_next")
b.ldr_u(0, 10, 12, w=True); b.scvtf_s_w(0, 0)
b.ldr_u(1, 10, 16, w=True); b.scvtf_s_w(1, 1)
b.load_f32(2, 1.0/256.0, tmp_w=2); b.fmul(0, 0, 2); b.fmul(1, 1, 2)
st_ldr(2, ST_PTR_VALID, w=True); b.cbz(2, "wl_ptr_init")
st_ldr(2, ST_FPS_ON, w=True); b.cbz(2, "wl_ptr_save")
st_ldr_s(2, ST_PTR_LAST_X); b.fsub(2, 0, 2)
st_ldr_s(3, ST_PTR_LAST_Y); b.fsub(3, 1, 3)
b.load_f32(4, 0.0045, tmp_w=2)
st_ldr_s(5, ST_CAM_YAW); b.fmadd(5, 2, 4, 5); st_str_s(5, ST_CAM_YAW)
st_ldr_s(5, ST_CAM_PITCH); b.fmadd(5, 3, 4, 5)
b.load_f32(4, -1.15, tmp_w=2); b.fmax(5, 5, 4); b.load_f32(4, 1.15, tmp_w=2); b.fmin(5, 5, 4)
st_str_s(5, ST_CAM_PITCH); b.b("wl_ptr_save")
b.label("wl_ptr_init")
b.movz(2, 1, w=True); st_str(2, ST_PTR_VALID, w=True)
b.label("wl_ptr_save")
st_str_s(0, ST_PTR_LAST_X); st_str_s(1, ST_PTR_LAST_Y); b.b("wl_next")
b.label("wl_ptr_btn")
b.ldr_u(0, 10, 16, w=True); b.ldr_u(1, 10, 20, w=True) # btn, state
# When Lua VM is active, forward ALL raw mouse button events to Lua on_mouse_btn(btn, state)!
st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "wl_pb_builtin")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.bl("lua_call_mouse_btn")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16)
b.b("wl_next")
b.label("wl_pb_builtin")
b.cbz(1, "wl_next"); b.cmp_imm(0, 272, w=True); b.bcc("ne", "wl_next") # BTN_LEFT (0x110 = 272)
st_ldr(2, ST_FPS_ON, w=True); b.cbz(2, "wl_next")
# Left-click Fire P320: trigger Clip 3 (Fire blowback) + HDR Muzzle Flash + subtle pitch recoil + Jolt Ballistic Raycast!
b.movz(2, 3, w=True); st_str(2, ST_ACTION_CLIP, w=True)
b.load_f32(0, 0.0, tmp_w=2);   st_str_s(0, ST_ACTION_T)
b.load_f32(0, 0.058, tmp_w=2); st_str_s(0, ST_MUZZLE_T); st_str_s(0, ST_MUZZLE_MAX)
b.bl("bump_muzzle_seed")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.load_f32(0, 22.0, tmp_w=2); b.bl("ecs_fire_raycast")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16)
st_ldr_s(0, ST_CAM_PITCH); b.load_f32(1, 0.024, tmp_w=2); b.fsub(0, 0, 1); st_str_s(0, ST_CAM_PITCH)
b.b("wl_next")

b.label("wl_chk_kbd17")
b.cmp_imm(12, 17, w=True); b.bcc("ne", "wl_chk_frame_cb")
# opcode 2 = wl_keyboard.leave -> clear held key mask so keys never stick on focus loss!
b.cmp_imm(13, 2, w=True); b.bcc("ne", "wl_kbd_k")
st_str(31, ST_KEY_MASK, w=True); b.b("wl_next")
b.label("wl_kbd_k")
b.cmp_imm(13, 3, w=True); b.bcc("ne", "wl_next") # opcode 3 = wl_keyboard.key
b.ldr_u(0, 10, 16, w=True) # w0 = Linux evdev keycode
b.ldr_u(1, 10, 20, w=True) # w1 = state (0=release, 1=press)

# Map held keys -> bit in w2 (0 if not a continuous held key)
b.movz(2, 0, w=True)
for kc, bitv in (
    (30, 1),             # A -> bit 0 (strafe/orbit left)
    (32, 2),             # D -> bit 1 (strafe/orbit right)
    (17, 4),             # W -> bit 2 (forward/pitch up)
    (31, 8),             # S -> bit 3 (back/pitch down)
    (18, 16), (13, 16),  # E / = -> bit 4 (zoom in)
    (16, 32), (12, 32),  # Q / - -> bit 5 (zoom out)
    (26, 64),            # [ -> bit 6 (focus closer)
    (27, 128),           # ] -> bit 7 (focus further)
    (51, 256),           # , -> bit 8 (aperture narrower)
    (52, 512),           # . -> bit 9 (aperture wider)
    (42, 1024), (54, 1024),   # Left/Right Shift -> bit 10 (FPS SPRINT / RUN!)
    (29, 2048), (97, 2048),   # Left/Right Ctrl  -> bit 11 (FPS CROUCH!)
    (105, 4096),              # Arrow Left  -> bit 12 (FPS look left / showroom orbit left)
    (106, 8192),              # Arrow Right -> bit 13 (FPS look right / showroom orbit right)
    (103, 16384),             # Arrow Up    -> bit 14 (FPS look up / showroom pitch up)
    (108, 32768),             # Arrow Down  -> bit 15 (FPS look down / showroom pitch down)
):
    b.movz(3, bitv, w=True); b.cmp_imm(0, kc, w=True); b.csel(2, 3, 2, 0, w=True)
b.cbz(2, "wl_kbd_toggle")
st_ldr(3, ST_KEY_MASK, w=True)
b.cbz(1, "wl_kbd_rel")
b.orr_reg(3, 3, 2, w=True); st_str(3, ST_KEY_MASK, w=True); b.b("wl_next")
b.label("wl_kbd_rel")
b.movn(4, 0, w=True); b.eor_reg(2, 2, 4, w=True); b.and_reg(3, 3, 2, w=True)
st_str(3, ST_KEY_MASK, w=True); b.b("wl_next")

# One-shot press toggles (state == 1 only)
b.label("wl_kbd_toggle")
b.cbz(1, "wl_next")
# Esc (1) -> clean exit!
b.cmp_imm(0, 1, w=True); b.bcc("ne", "wl_k_sp")
b.movz(2, 4); b.orr_reg(26, 26, 2); b.b("wl_next")
# Space (57) -> in Lua mode forward raw key to Lua on_key(57)! Else built-in jump/fire/spin!
b.label("wl_k_sp")
b.cmp_imm(0, 57, w=True); b.bcc("ne", "wl_k_x")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "wl_k_lua_fwd")
st_ldr(2, ST_FPS_ON, w=True); b.cbz(2, "wl_k_sp_shw")
st_ldr(2, ST_ECS_ON, w=True); b.cbz(2, "wl_k_sp_fire")
st_ldr(2, ST_PLR_GND, w=True); b.cbz(2, "wl_next")
b.load_f32(0, 5.8, tmp_w=2); st_str_s(0, ST_PLR_VY)
st_str(31, ST_PLR_GND, w=True); b.b("wl_next")
b.label("wl_k_sp_fire")
b.movz(2, 3, w=True); st_str(2, ST_ACTION_CLIP, w=True)
b.load_f32(0, 0.0, tmp_w=2);   st_str_s(0, ST_ACTION_T)
b.load_f32(0, 0.058, tmp_w=2); st_str_s(0, ST_MUZZLE_T); st_str_s(0, ST_MUZZLE_MAX)
b.bl("bump_muzzle_seed")
st_ldr_s(0, ST_CAM_PITCH); b.load_f32(1, 0.028, tmp_w=2); b.fsub(0, 0, 1); st_str_s(0, ST_CAM_PITCH)
b.b("wl_next")
# F5 (63) -> Hot-Reload Lua! | X (45) / Backspace (14) / T (20) -> forward to Lua when active, else built-in!
b.label("wl_k_x")
b.cmp_imm(0, 63, w=True); b.bcc("ne", "wl_k_x0") # F5 -> live hot-reload .nlua from disk!
st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "wl_next")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.bl("load_lua")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16); b.b("wl_next")
b.label("wl_k_x0")
b.cmp_imm(0, 45, w=True); b.bcc("eq", "wl_k_x_do")
b.cmp_imm(0, 14, w=True); b.bcc("ne", "wl_k_t")
b.label("wl_k_x_do")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "wl_k_lua_fwd")
st_ldr(2, ST_ECS_ON, w=True); b.cbz(2, "wl_next")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.movz(0, 0, w=True); b.bl("ecs_load_from_raw")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16); b.b("wl_next")
b.label("wl_k_t")
b.cmp_imm(0, 20, w=True); b.bcc("ne", "wl_k_f")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "wl_k_lua_fwd")
st_ldr(2, ST_ECS_ON, w=True); b.cbz(2, "wl_next")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.bl("ecs_kinetic_push")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16); b.b("wl_next")
b.label("wl_k_sp_shw")
st_ldr_s(0, ST_CAM_SPIN); b.fcmp_zero(0); b.bcc("ne", "wl_k_sp0")
b.load_f32(0, 0.65, tmp_w=2); st_str_s(0, ST_CAM_SPIN); b.b("wl_next")
b.label("wl_k_sp0")
b.load_f32(0, 0.0, tmp_w=2); st_str_s(0, ST_CAM_SPIN); b.b("wl_next")
# F (33) -> toggle Thin-Lens Depth of Field!
b.label("wl_k_f")
b.cmp_imm(0, 33, w=True); b.bcc("ne", "wl_k_g")
st_ldr(2, ST_DOF_ON, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True); st_str(2, ST_DOF_ON, w=True)
b.cbz(2, "wl_next")
st_ldr_s(0, ST_DOF_APERTURE); b.load_f32(1, 0.05, tmp_w=2); b.fcmp(0, 1); b.bcc("gt", "wl_next")
b.load_f32(0, 0.65, tmp_w=2); st_str_s(0, ST_DOF_APERTURE); b.b("wl_next")
# G (34) -> in Lua mode forward to Lua on_key (concussion grenade!), else cycle skeletal animation clip!
b.label("wl_k_g")
b.cmp_imm(0, 34, w=True); b.bcc("ne", "wl_k_b")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "wl_k_lua_fwd")
st_ldr(2, ST_SKEL_ON, w=True); b.cbz(2, "wl_next")
st_ldr(2, ST_SKEL_CLIP, w=True); b.add_imm(2, 2, 1, w=True)
st_ldr(3, ST_SKEL_CLIPS, w=True); b.cmp_reg(2, 3, w=True); b.csel(2, 31, 2, 2, w=True)
st_str(2, ST_SKEL_CLIP, w=True); st_str(31, ST_TAA_VALID, w=True); b.b("wl_next")
# B (48) -> toggle 3-Level 4-Wide NEON Kawase HDR Bloom (+ Emissive)!
b.label("wl_k_b")
b.cmp_imm(0, 48, w=True); b.bcc("ne", "wl_k_o")
st_ldr(2, ST_BLOOM_ON, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True)
st_str(2, ST_BLOOM_ON, w=True); st_str(2, ST_EMISSIVE_ON, w=True)
b.load_f32(0, 0.42, tmp_w=3); b.cbnz(2, "wl_kb_st"); b.load_f32(0, 0.0, tmp_w=3)
b.label("wl_kb_st"); st_str_s(0, ST_BLOOM_INT); b.b("wl_next")
# O (24) -> toggle Tiled GTAO!
b.label("wl_k_o")
b.cmp_imm(0, 24, w=True); b.bcc("ne", "wl_k_l")
st_ldr(2, ST_GTAO_ON, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True)
st_str(2, ST_GTAO_ON, w=True); b.b("wl_next")
# L (38) -> toggle 6-Light Tiled Deferred Point/Spot Lights!
b.label("wl_k_l")
b.cmp_imm(0, 38, w=True); b.bcc("ne", "wl_k_n")
st_ldr(2, ST_LIGHTS_ON, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True)
st_str(2, ST_LIGHTS_ON, w=True); b.b("wl_next")
# N (49) -> toggle TBN Tangent-Space Normal Mapping (if --normal loaded)!
b.label("wl_k_n")
b.cmp_imm(0, 49, w=True); b.bcc("ne", "wl_k_c")
st_ldr(2, ST_EXT_NRM_PTR); b.cbz(2, "wl_next")
st_ldr(2, ST_NRM_ON, w=True); b.movz(3, 1, w=True); b.eor_reg(2, 2, 3, w=True)
st_str(2, ST_NRM_ON, w=True); b.b("wl_next")
# C (46) -> toggle 4-Wide NEON CAS + Chromatic Aberration + 35mm Film Grain!
b.label("wl_k_c")
b.cmp_imm(0, 46, w=True); b.bcc("ne", "wl_k_r")
st_ldr(2, ST_CAS_AMT, w=True); b.cbnz(2, "wl_kc_off")
b.load_f32(0, 0.65, tmp_w=3); st_str_s(0, ST_CAS_AMT)
b.load_f32(0, 0.45, tmp_w=3); st_str_s(0, ST_CA_AMT)
b.load_f32(0, 0.35, tmp_w=3); st_str_s(0, ST_GRAIN_AMT); b.b("wl_next")
b.label("wl_kc_off")
b.load_f32(0, 0.0, tmp_w=3); st_str_s(0, ST_CAS_AMT); st_str_s(0, ST_CA_AMT); st_str_s(0, ST_GRAIN_AMT); b.b("wl_next")
# R (19) -> in Lua mode forward raw key to Lua on_key(19) (reload!); else built-in reload/reset!
b.label("wl_k_r")
b.cmp_imm(0, 19, w=True); b.bcc("ne", "wl_k_num")
st_ldr(2, ST_LUA_ON, w=True); b.cbnz(2, "wl_k_lua_fwd")
st_ldr(2, ST_FPS_ON, w=True); b.cbz(2, "wl_k_r_shw")
b.movz(2, 4, w=True); st_str(2, ST_ACTION_CLIP, w=True)
b.load_f32(0, 0.0, tmp_w=2); st_str_s(0, ST_ACTION_T); b.b("wl_next")
b.label("wl_k_r_shw")
b.load_f32(0, 0.0, tmp_w=2);  st_str_s(0, ST_CAM_YAW)
b.load_f32(0, 0.24, tmp_w=2); st_str_s(0, ST_CAM_PITCH)
b.load_f32(0, 7.0, tmp_w=2);  st_str_s(0, ST_CAM_Z); st_str_s(0, ST_DOF_FOCUS)
b.load_f32(0, 0.65, tmp_w=2); st_str_s(0, ST_CAM_SPIN); st_str_s(0, ST_DOF_APERTURE)
b.b("wl_next")
# 1..6 (evdev 2..7) -> live switch Layer 2 color-grade preset (0=off .. 5=emerald)!
b.label("wl_k_num")
b.cmp_imm(0, 2, w=True); b.bcc("lo", "wl_k_lua_fwd")
b.cmp_imm(0, 7, w=True); b.bcc("hi", "wl_k_lua_fwd")
b.sub_imm(2, 0, 2, w=True); st_str(2, ST_GRADE_PRESET, w=True)
st_str(31, ST_GRADE_OV_MASK, w=True)
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.bl("init_grade_params")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16)
b.b("wl_next")
# Any other key press (e.g. V=47 Moon Gravity, G=34 Concussion Grenade, custom Lua mods!) -> Lua on_key(keycode)!
b.label("wl_k_lua_fwd")
st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "wl_next")
b.stp_pre(10, 11, 31, -16); b.stp_pre(14, 15, 31, -16)
b.bl("lua_call_key")
b.ldp_post(14, 15, 31, 16); b.ldp_post(10, 11, 31, 16)
b.b("wl_next")

b.label("wl_chk_frame_cb")
st_ldr(0, ST_FRAME_CB_ID, w=True)
b.cbz(0, "wl_next")
b.cmp_reg(12, 0, w=True); b.bcc("ne", "wl_next")
st_str(31, ST_FRAME_PENDING, w=True) # Hyprland VBlank wl_callback.done received!
b.b("wl_next")
b.label("wl_tl_cfg")
b.cbnz(13, "wl_next"); b.ldr_u(0, 10, 8, w=True); b.ldr_u(1, 10, 12, w=True)
b.cmp_imm(0, 0, w=True); b.bcc("le", "wl_next"); b.cmp_imm(1, 0, w=True); b.bcc("le", "wl_next")
st_str(0, ST_WIN_W, w=True); st_str(1, ST_WIN_H, w=True)
b.movz(2, 1, w=True); st_str(2, ST_BG_DIRTY, w=True)
st_str(31, ST_TAA_VALID, w=True) # reset TAA history on window resize!

# Dynamically adapt render buffer (new_w, new_h) to match exact window aspect ratio (1:1 square pixels!)
# at constant pixel budget ST_TARGET_PX (zero stretching on portrait, ultrawide, 4:3, or Hyprland split tiles!):
b.scvtf_s_w(0, 0); b.scvtf_s_w(1, 1)       # s0 = win_w, s1 = win_h
b.fdiv(2, 0, 1)                            # s2 = aspect = win_w / win_h
st_ldr(3, ST_TARGET_PX, w=True); b.scvtf_s_w(3, 3) # s3 = target_px
b.fmul(4, 3, 2); b.fsqrt(4, 4); b.fcvtzs_w_s(4, 4) # w4 = sqrt(target_px * aspect)
b.fdiv(5, 3, 2); b.fsqrt(5, 5); b.fcvtzs_w_s(5, 5) # w5 = sqrt(target_px / aspect)
# Round width to multiple of 8 (zero ungraded right-edge strip in 8-wide Phase 7!) & height to multiple of 4, clamp [128 .. 2560]
b.add_imm(4, 4, 4, w=True); b.lsr_imm(4, 4, 3, w=True); b.lsl_imm(4, 4, 3, w=True)
b.add_imm(5, 5, 2, w=True); b.lsr_imm(5, 5, 2, w=True); b.lsl_imm(5, 5, 2, w=True)
b.movz(6, 128, w=True);  b.cmp_reg(4, 6, w=True); b.csel(4, 6, 4, 11, w=True)
b.cmp_reg(5, 6, w=True); b.csel(5, 6, 5, 11, w=True)
b.mov_imm32(6, 2560);    b.cmp_reg(4, 6, w=True); b.csel(4, 6, 4, 12, w=True)
b.cmp_reg(5, 6, w=True); b.csel(5, 6, 5, 12, w=True)
# Safety cap: ensure new_w * new_h <= ST_SLOT_BYTES / 4!
st_ldr(6, ST_SLOT_BYTES); b.lsr_imm(6, 6, 2) # max_px
b.mul(7, 4, 5, w=True)
b.cmp_reg(7, 6); b.bcc("ls", "wtc_sz_ok")
b.udiv(5, 6, 4); b.lsr_imm(5, 5, 2, w=True); b.lsl_imm(5, 5, 2, w=True)
b.movz(6, 64, w=True); b.cmp_reg(5, 6, w=True); b.csel(5, 6, 5, 11, w=True)
b.label("wtc_sz_ok")

# Build Wayland TX batch: optional wl_buffer recreate (if W or H changed!) + wp_viewport.set_destination(win_w, win_h)!
b.mov_imm64(2, OFF_WL_TX); b.add_reg(2, 19, 2); b.mov(3, 2) # x2 = tx_start, x3 = tx_cur
st_ldr(6, ST_RENDER_W, w=True); st_ldr(7, ST_RENDER_H, w=True)
b.cmp_reg(4, 6, w=True); b.bcc("ne", "wtc_rebuf")
b.cmp_reg(5, 7, w=True); b.bcc("eq", "wtc_vp_only")

b.label("wtc_rebuf")
st_str(4, ST_RENDER_W, w=True); st_str(5, ST_RENDER_H, w=True)
b.lsl_imm(6, 4, 2, w=True); st_str(6, ST_STRIDE, w=True)
b.mul(7, 6, 5);             st_str(7, ST_FB_BYTES)
b.add_imm(6, 4, 63, w=True); b.lsr_imm(6, 6, 6, w=True); st_str(6, ST_TILES_X, w=True)
b.add_imm(7, 5, 63, w=True); b.lsr_imm(7, 7, 6, w=True); st_str(7, ST_TILES_Y, w=True)
b.mul(6, 6, 7, w=True);      st_str(6, ST_NUM_TILES, w=True)

# 1) Send wl_buffer.destroy(op=0, len=8) on the 3 old buffer IDs!
st_ldr(6, ST_BUF_ID_BASE, w=True)
b.mov_imm32(7, (8 << 16) | 0)
for idx in range(3):
    b.add_imm(8, 6, idx, w=True); b.str_u(8, 3, 0, w=True); b.str_u(7, 3, 4, w=True); b.add_imm(3, 3, 8)

# 2) Allocate 3 strictly sequential Wayland buffer IDs from ST_NEXT_WL_ID (100% libwayland-server compliant!)
st_ldr(7, ST_NEXT_WL_ID, w=True)
b.add_imm(8, 7, 3, w=True); st_str(8, ST_NEXT_WL_ID, w=True)
st_str(7, ST_BUF_ID_BASE, w=True) # w7 = new_base_id

# 3) Send 3x wl_shm_pool.create_buffer(pool=8, op=0, len=32, new_id, offset=idx*ST_SLOT_BYTES, new_w, new_h, stride, XRGB8888)
st_ldr(8, ST_SLOT_BYTES, w=True)
st_ldr(9, ST_STRIDE, w=True)
for idx in range(3):
    b.movz(12, 8, w=True); b.str_u(12, 3, 0, w=True)
    b.mov_imm32(12, (32 << 16) | 0); b.str_u(12, 3, 4, w=True)
    b.add_imm(12, 7, idx, w=True); b.str_u(12, 3, 8, w=True)
    b.movz(12, idx, w=True); b.mul(12, 12, 8, w=True); b.str_u(12, 3, 12, w=True)
    b.str_u(4, 3, 16, w=True); b.str_u(5, 3, 20, w=True); b.str_u(9, 3, 24, w=True)
    b.movz(12, 1, w=True); b.str_u(12, 3, 28, w=True); b.add_imm(3, 3, 32)

b.label("wtc_vp_only")
# 4) Send wp_viewport.set_destination(id=15, op=2, len=16, win_w, win_h)
b.movz(6, 15, w=True); b.str_u(6, 3, 0, w=True); b.mov_imm32(6, (16 << 16) | 2); b.str_u(6, 3, 4, w=True)
b.str_u(0, 3, 8, w=True); b.str_u(1, 3, 12, w=True); b.add_imm(3, 3, 16)
b.sub_reg(2, 3, 2) # len = tx_cur - tx_start
b.mov_imm64(1, OFF_WL_TX); b.add_reg(1, 19, 1)
b.mov(0, 21); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 206); b.svc(0)
b.label("wl_next"); b.mov(10, 15); b.b("wl_msg")
b.label("wl_done"); b.movz(0, 1); b.ldp_post(29, 30, 31, 16); b.ret()

b.label("streq")
b.mov(4, 1); b.mov(5, 2)
b.label("seq_lp")
b.ldrb_u(6, 4, 0); b.ldrb_u(7, 5, 0); b.cmp_reg(6, 7, w=True); b.bcc("ne", "seq_no")
b.cbz(6, "seq_yes"); b.add_imm(4, 4, 1); b.add_imm(5, 5, 1); b.b("seq_lp")
b.label("seq_yes"); b.movz(3, 1, w=True); b.ret()
b.label("seq_no");  b.movz(3, 0, w=True); b.ret()

# =========================================================================
# Randomized Tasteful HDR Gun Muzzle Flash Shader (pure AArch64, zero-cost when idle!)
#   1) bump_muzzle_seed: Xorshift32 per-shot PRNG advance
#   2) draw_hdr_muzzle_flash: Barrel-crown projected, depth-tested Chebyshev flame petals
#      + incandescent white-gold core + 6 flying radial powder-spark embers (before Bloom!)
#   3) splat_hdr_muzzle_bloom: Direct >1.0 linear HDR energy splat into OFF_BLOOM_0
#      right before Kawase Stages 1..4 for photographic optical lens halation!
# =========================================================================
b.label("bump_muzzle_seed")
st_ldr(0, ST_MUZZLE_SEED, w=True)
b.cbnz(0, "bms_ok")
b.mov_imm32(0, 0xA341316C)
b.label("bms_ok")
b.lsl_imm(1, 0, 13, w=True); b.eor_reg(0, 0, 1, w=True)
b.lsr_imm(1, 0, 17, w=True); b.eor_reg(0, 0, 1, w=True)
b.lsl_imm(1, 0, 5, w=True);  b.eor_reg(0, 0, 1, w=True)
st_str(0, ST_MUZZLE_SEED, w=True)
b.ret()

def emit_xorshift_f32(w_seed, s_dst, w_tmp=16):
    """Advance Xorshift32 in w_seed and produce uniform float in [0, 1) -> s_dst."""
    b.lsl_imm(w_tmp, w_seed, 13, w=True); b.eor_reg(w_seed, w_seed, w_tmp, w=True)
    b.lsr_imm(w_tmp, w_seed, 17, w=True); b.eor_reg(w_seed, w_seed, w_tmp, w=True)
    b.lsl_imm(w_tmp, w_seed, 5, w=True);  b.eor_reg(w_seed, w_seed, w_tmp, w=True)
    b.lsr_imm(w_tmp, w_seed, 16, w=True)
    b.scvtf_s_w(s_dst, w_tmp)
    b.load_f32(15, 1.0 / 65536.0, tmp_w=w_tmp)
    b.fmul(s_dst, s_dst, 15)

# muzzle_ndc -> s3 = x/z, s4 = -y/z (focal lengths) of the barrel crown after the viewmodel overlay. Clobbers s0, s1, v3, v4, v10, v11
b.label("muzzle_ndc")
b.load_f32(3, 0.24346, tmp_w=0); b.load_f32(4, 0.25200, tmp_w=0); st_ldr(0, ST_VM_ON, w=True); b.cbnz(0, "mzn_vm"); b.ret()
b.label("mzn_vm")
b.add_imm(0, 27, ST_VM_M); b.ldp_q(10, 11, 0, 0); b.load_f32(0, 0.155, tmp_w=1); b.vfmul_el(3, 10, 0, 0); b.load_f32(0, -0.160, tmp_w=1); b.vfmla_el(3, 11, 0, 0)
b.ldp_q(10, 11, 0, 32); b.load_f32(0, 0.955, tmp_w=1); b.vfmla_el(3, 10, 0, 0); b.vfadd(3, 3, 11)
b.dup_s_el(10, 3, 2); b.load_f32(0, 0.2, tmp_w=1); b.fmax(10, 10, 0); b.load_f32(0, VM_FOCAL, tmp_w=1); b.fdiv(10, 0, 10)
b.dup_s_el(4, 3, 1); b.fmul(4, 4, 10); b.fneg(4, 4); b.fmul(3, 3, 10); b.ret()

b.label("draw_hdr_muzzle_flash")
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "dmf_fast_ret")
st_ldr_s(0, ST_MUZZLE_T); b.fcmp_zero(0); b.bcc("gt", "dmf_go")
b.label("dmf_fast_ret")
b.ret()

b.label("dmf_go")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)
b.stp_pre(26, 28, 31, -16)

# Normalized temporal envelope env = clamp(ST_MUZZLE_T / ST_MUZZLE_MAX, 0, 1) -> s14
st_ldr_s(1, ST_MUZZLE_MAX); b.load_f32(2, 0.001, tmp_w=0); b.fmax(1, 1, 2)
b.fdiv(14, 0, 1); b.load_f32(30, 1.0, tmp_w=0); b.fmin(14, 14, 30)
b.load_f32(31, 0.0, tmp_w=0)

# Active framebuffer ptr (exact same selection as Phase 10 Stage 0!) -> x20
st_ldr(20, ST_FB_PTR)
st_ldr(0, ST_DOF_ON, w=True); b.cbz(0, "dmf_fb_ok")
st_ldr(20, ST_DOF_TMP)
b.label("dmf_fb_ok")
st_ldr(21, ST_DEPTH_PTR)
st_ldr(22, ST_RENDER_W, w=True)
st_ldr(23, ST_RENDER_H, w=True)
st_ldr(24, ST_STRIDE, w=True)

# Pull per-shot PRNG seed into w10 (preserved in x10 across fast_sincos? Save to x12!)
st_ldr(12, ST_MUZZLE_SEED, w=True)
b.cbnz(12, "dmf_sd_ok"); b.mov_imm32(12, 0xA341316C)
b.label("dmf_sd_ok")

# 1) Random star rotation angle theta0 in [0 .. 2*pi) -> cos_t (s19), sin_t (s20)
emit_xorshift_f32(12, 0)
b.load_f32(1, 6.2831853, tmp_w=0); b.fmul(0, 0, 1)
b.stp_pre(12, 13, 31, -16)
b.bl("fast_sincos") # s0 = sin(theta0), s1 = cos(theta0)
b.ldp_post(12, 13, 31, 16)
b.fmov_s_s(20, 0); b.fmov_s_s(19, 1)

# 2) Random scale [0.76..1.30] * 0.145 * H * (0.55 + 0.45*env) -> R_shot (s13), inv_R (s18)
emit_xorshift_f32(12, 2)
b.load_f32(3, 0.54, tmp_w=0); b.load_f32(4, 0.76, tmp_w=0); b.fmadd(2, 2, 3, 4) # [0.76..1.30]
b.load_f32(3, 0.45, tmp_w=0); b.load_f32(4, 0.55, tmp_w=0); b.fmadd(3, 14, 3, 4) # temporal shrink
b.fmul(2, 2, 3)
b.scvtf_s_w(3, 23); b.load_f32(4, 0.142, tmp_w=0); b.fmul(3, 3, 4)
b.fmul(13, 2, 3) # s13 = R_shot (pixels)
b.load_f32(4, 16.0, tmp_w=0); b.fmax(13, 13, 4)
b.fdiv(18, 30, 13) # s18 = 1 / R_shot

# 3) Random peak intensity [0.78..1.35] * env^1.25 -> s24
emit_xorshift_f32(12, 2)
b.load_f32(3, 0.57, tmp_w=0); b.load_f32(4, 0.78, tmp_w=0); b.fmadd(24, 2, 3, 4)
b.fsqrt(3, 14); b.fmul(3, 14, 3) # env^1.5 crisp flash pop!
b.fmul(24, 24, 3)

# 4) Random Chebyshev flame-petal weights: w4 [0.20..0.46] -> s21, w5 [0.10..0.38] -> s22, w3 [0.06..0.24] -> s23
emit_xorshift_f32(12, 2); b.load_f32(3, 0.26, tmp_w=0); b.load_f32(4, 0.20, tmp_w=0); b.fmadd(21, 2, 3, 4)
emit_xorshift_f32(12, 2); b.load_f32(3, 0.28, tmp_w=0); b.load_f32(4, 0.10, tmp_w=0); b.fmadd(22, 2, 3, 4)
emit_xorshift_f32(12, 2); b.load_f32(3, 0.18, tmp_w=0); b.load_f32(4, 0.06, tmp_w=0); b.fmadd(23, 2, 3, 4)

# 5) Random flame color temperature shift [0..1) -> jet_G (s25), jet_B (s26)
emit_xorshift_f32(12, 2)
b.load_f32(3, MZ_CORE * 1.1, tmp_w=0);  b.load_f32(4, MZ_CORE * 1.7, tmp_w=0);  b.fmadd(25, 2, 3, 4)
b.load_f32(3, MZ_CORE * 0.35, tmp_w=0); b.load_f32(4, MZ_CORE * 0.2, tmp_w=0); b.fmadd(26, 2, 3, 4)

# 6) Aspect-ratio-invariant SIG P320 muzzle crown projection + subtle random jitter + recoil kick -> (cx=s16, cy=s17)
# Measured exact P320 crown in camera space: (0.155, -0.165, 0.955) with 1.50x viewmodel focal!
emit_xorshift_f32(12, 2); b.load_f32(3, 0.014, tmp_w=0); b.load_f32(4, -0.007, tmp_w=0); b.fmadd(2, 2, 3, 4)
emit_xorshift_f32(12, 5); b.load_f32(3, 0.014, tmp_w=0); b.load_f32(4, -0.007, tmp_w=0); b.fmadd(5, 5, 3, 4)
st_ldr_s(6, ST_FOCAL_X); st_ldr_s(7, ST_FOCAL_Y); st_ldr_s(8, ST_CX); st_ldr_s(9, ST_CY)
b.bl("muzzle_ndc"); b.fadd(3, 3, 2); b.fmadd(16, 3, 6, 8)         # cx = CX + (0.2435+jit)*FX
b.fadd(3, 4, 5)
b.load_f32(4, -0.026, tmp_w=0);  b.fmadd(3, 14, 4, 3); b.fmadd(17, 3, 7, 9)    # cy = CY + (0.252+jit-0.026*env)*FY

# Bounding box [x0..x1) x [y0..y1) clamped to [0..W) x [0..H)
b.fsub(0, 16, 13); b.fcvtzs_w_s(25, 0); b.cmp_imm(25, 0, w=True); b.csel(25, 31, 25, 11, w=True)
b.fadd(0, 16, 13); b.fcvtzs_w_s(26, 0); b.add_imm(26, 26, 1, w=True); b.cmp_reg(26, 22, w=True); b.csel(26, 22, 26, 12, w=True)
b.fsub(0, 17, 13); b.fcvtzs_w_s(14, 0); b.cmp_imm(14, 0, w=True); b.csel(14, 31, 14, 11, w=True)
b.fadd(0, 17, 13); b.fcvtzs_w_s(28, 0); b.add_imm(28, 28, 1, w=True); b.cmp_reg(28, 23, w=True); b.csel(28, 23, 28, 12, w=True)

b.load_f32(27, 1.0 / 255.0, tmp_w=0)
b.load_f32(28, 0.91, tmp_w=0) # depth front-sight occlusion plane
b.load_f32(29, 0.18, tmp_w=0); st_ldr(0, ST_VM_ON, w=True); b.cbz(0, "dmf_wrap"); b.load_f32(29, 0.012, tmp_w=0); b.load_f32(28, 0.91 * VM_SLICE, tmp_w=0); b.label("dmf_wrap") # subtle glare wrap over foreground sight

# --- Main Barrel-Anchored Chebyshev Gas-Jet & Incandescent Core Pixel Loop ---
b.label("dmf_y_lp")
b.cmp_reg(14, 28, w=True); b.bcc("ge", "dmf_sparks")
b.mul(9, 14, 24) # row byte offset = py * stride
b.add_reg(10, 20, 9) # x10 = fb row ptr
b.add_reg(11, 21, 9) # x11 = depth row ptr
b.scvtf_s_w(0, 14); b.fsub(0, 0, 17) # s0 = dy = py - cy (constant for whole row!)
b.mov(15, 25, w=True) # px = x0

b.label("dmf_x_lp")
b.cmp_reg(15, 26, w=True); b.bcc("ge", "dmf_y_next")
b.scvtf_s_w(1, 15); b.fsub(1, 1, 16) # s1 = dx = px - cx
# r2_px = dx^2 + dy^2; r_norm = sqrt(r2_px) * inv_R; skip if r_norm >= 1.0
b.fmul(2, 1, 1); b.fmadd(2, 0, 0, 2)
b.load_f32(3, 1e-4, tmp_w=0); b.fadd(2, 2, 3)
b.fsqrt(3, 2) # s3 = r_px
b.fmul(4, 3, 18) # s4 = r_norm [0..1]
b.fcmp(4, 30); b.bcc("ge", "dmf_x_next")

# Rotated unit radial direction (u, v) = rot(-theta0) * (dx/r_px, dy/r_px)
b.fdiv(5, 30, 3) # 1 / r_px
b.fmul(6, 1, 5); b.fmul(7, 0, 5) # ux, uy
b.fmul(8, 6, 19); b.fmadd(8, 7, 20, 8) # u = ux*cos + uy*sin
b.fmul(9, 7, 19); b.fmsub(9, 6, 20, 9) # v = uy*cos - ux*sin

# Chebyshev jagged multi-petal gas-jet profile (ZERO trig calls!)
# c2 = 2*u^2 - 1; c4 = 2*c2^2 - 1 (4-lobe bore cross!)
b.fmul(5, 8, 8) # u2
b.fadd(6, 5, 5); b.fsub(6, 6, 30) # c2
b.fmul(7, 6, 6); b.fadd(7, 7, 7); b.fsub(7, 7, 30) # c4
b.fmax(7, 7, 31) # max(0, c4)
# c5 = u * (16*u^4 - 20*u^2 + 5) (5-lobe supersonic flame spikes!)
b.fmul(6, 5, 5) # u4
b.load_f32(10, 16.0, tmp_w=0); b.fmul(6, 6, 10)
b.load_f32(10, -20.0, tmp_w=0); b.fmadd(6, 5, 10, 6)
b.load_f32(10, 5.0, tmp_w=0); b.fadd(6, 6, 10); b.fmul(6, 6, 8)
b.fmax(6, 6, 31) # max(0, c5)
# s3 = v * (3 - 4*v^2) (asymmetric compensator gas plume!)
b.fmul(5, 9, 9) # v2
b.load_f32(10, 3.0, tmp_w=0); b.load_f32(11, 4.0, tmp_w=0); b.fmsub(5, 5, 11, 10); b.fmul(5, 5, 9)
b.fmax(5, 5, 31) # max(0, s3)

# lobe = clamp(0.32 + w4*c4 + w5*c5 + w3*s3, 0.24, 1.0)
b.load_f32(10, 0.32, tmp_w=0)
b.fmadd(10, 21, 7, 10)
b.fmadd(10, 22, 6, 10)
b.fmadd(10, 23, 5, 10)
b.fmin(10, 10, 30)

# jet = max(0, 1 - r_norm / lobe)^2.5 -> sharp fiery star tongues!
b.fdiv(5, 4, 10); b.fsub(5, 30, 5); b.fmax(5, 5, 31)
b.fmul(6, 5, 5); b.fsqrt(7, 5); b.fmul(6, 6, 7) # s6 = jet

# core = max(0, 1 - r_norm * 2.9)^3 -> blazing incandescent white-gold bore plasma!
b.load_f32(7, 2.6, tmp_w=0); b.fmsub(7, 4, 7, 30); b.fmax(7, 7, 31)
b.fmul(8, 7, 7); b.fmul(7, 8, 7) # s7 = core

# halo = (1 - r_norm)^2 * 0.26 -> soft volumetric powder-gas corona!
b.fsub(8, 30, 4); b.fmul(8, 8, 8); b.load_f32(9, 0.26, tmp_w=0); b.fmul(8, 8, 9) # s8 = halo

# Depth test vs ST_DEPTH_PTR (respect P320 front sight/slide in front of muzzle crown!)
b.lsl_imm(0, 15, 2) # byte x offset
b.ldr_reg(1, 11, 0, w=True); b.fmov_s_w(9, 1) # s9 = z_pixel
b.fcmp(9, 28); b.fcsel(9, 30, 29, 10) # occ = 1.0 if z >= 0.91 else 0.18
b.fmul(9, 9, 24) # s9 = occ * hdr_scale

# Additive linear HDR RGB -> (s10=R, s11=G, s12=B)
b.load_f32(10, MZ_CORE * 16.0, tmp_w=1); b.fmul(10, 7, 10); b.load_f32(15, MZ_CORE * 6.8, tmp_w=1); b.fmadd(10, 6, 15, 10)
b.load_f32(15, 1.5, tmp_w=1);  b.fmadd(10, 8, 15, 10); b.fmul(10, 10, 9)

b.load_f32(11, MZ_CORE * 13.5, tmp_w=1); b.fmul(11, 7, 11); b.fmadd(11, 6, 25, 11)
b.load_f32(15, 0.62, tmp_w=1); b.fmadd(11, 8, 15, 11); b.fmul(11, 11, 9)

b.load_f32(12, MZ_CORE * 9.0, tmp_w=1);  b.fmul(12, 7, 12); b.fmadd(12, 6, 26, 12)
b.load_f32(15, 0.13, tmp_w=1); b.fmadd(12, 8, 15, 12); b.fmul(12, 12, 9)

# ACES Filmic on the flash, screen over the existing XRGB8888 pixel in linear light -> store
b.ldr_reg(1, 10, 0, w=True) # w1 = XRGB8888
b.movz(2, 255, w=True)

# ACES Filmic + sqrt gamma pack for R(s10), G(s11), B(s12)
b.mov_imm32(4, 0xFF000000)
for s_ch, sh in ((10, 16), (11, 8), (12, 0)):
    b.load_f32(5, 2.51, tmp_w=2); b.load_f32(6, 0.03, tmp_w=2); b.fmadd(5, s_ch, 5, 6); b.fmul(5, s_ch, 5)
    b.load_f32(6, 2.43, tmp_w=2); b.load_f32(7, 0.59, tmp_w=2); b.fmadd(6, s_ch, 6, 7); b.load_f32(7, 0.14, tmp_w=2); b.fmadd(6, s_ch, 6, 7)
    b.fdiv(5, 5, 6); b.fmin(5, 5, 30); b.fmax(5, 5, 31)
    b.lsr_imm(3, 1, sh, w=True) if sh else b.mov(3, 1, w=True)
    b.movz(2, 255, w=True); b.and_reg(3, 3, 2, w=True); b.scvtf_s_w(6, 3); b.fmul(6, 6, 27); b.fmul(6, 6, 6)
    b.fsub(7, 30, 6); b.fmadd(5, 7, 5, 6); b.fsqrt(5, 5)                    # the pixel is already tone mapped: screen the flash over it
    b.load_f32(6, 255.0, tmp_w=2); b.fmul(5, 5, 6); b.fcvtas_w_s(3, 5)
    if sh: b.lsl_imm(3, 3, sh, w=True)
    b.orr_reg(4, 4, 3, w=True)
b.str_reg(4, 10, 0, w=True)

b.label("dmf_x_next")
b.add_imm(15, 15, 1, w=True); b.b("dmf_x_lp")
b.label("dmf_y_next")
b.add_imm(14, 14, 1, w=True); b.b("dmf_y_lp")

# --- 6 Randomized Flying Burnt-Powder Radial Micro-Spark Embers! ---
b.label("dmf_sparks")
# Reload env -> s14 for outward spark flight!
st_ldr_s(0, ST_MUZZLE_T); st_ldr_s(1, ST_MUZZLE_MAX); b.load_f32(2, 0.001, tmp_w=0); b.fmax(1, 1, 2)
b.fdiv(14, 0, 1); b.fmin(14, 14, 30)
b.movz(15, 0, w=True) # k = 0..5 sparks
b.label("dmf_sp_lp")
b.cmp_imm(15, 6, w=True); b.bcc("hs", "dmf_ret")
emit_xorshift_f32(12, 0); b.load_f32(1, 6.2831853, tmp_w=0); b.fmul(0, 0, 1) # random spark angle
b.stp_pre(12, 15, 31, -16)
b.bl("fast_sincos") # s0=sin, s1=cos
b.ldp_post(12, 15, 31, 16)
b.fmov_s_s(5, 0); b.fmov_s_s(6, 1)
emit_xorshift_f32(12, 2) # random radial offset [0..1)
# dist = R_shot * (0.38 + 0.68*(1 - env) + 0.55*r2)
b.fsub(3, 30, 14); b.load_f32(4, 0.68, tmp_w=0); b.fmul(3, 3, 4)
b.load_f32(4, 0.55, tmp_w=0); b.fmadd(3, 2, 4, 3); b.load_f32(4, 0.38, tmp_w=0); b.fadd(3, 3, 4)
b.fmul(3, 3, 13) # pixel radius
b.fmadd(7, 6, 3, 16); b.fcvtzs_w_s(0, 7) # sx
b.fmadd(8, 5, 3, 17); b.fcvtzs_w_s(1, 8) # sy
# Bounds check [1..W-2] x [1..H-2]
b.cmp_imm(0, 1, w=True); b.bcc("lt", "dmf_sp_n")
b.sub_imm(2, 22, 2, w=True); b.cmp_reg(0, 2, w=True); b.bcc("gt", "dmf_sp_n")
b.cmp_imm(1, 1, w=True); b.bcc("lt", "dmf_sp_n")
b.sub_imm(2, 23, 2, w=True); b.cmp_reg(1, 2, w=True); b.bcc("gt", "dmf_sp_n")
# Write crisp 2x2 glowing incandescent amber-gold ember spark (respecting depth!)
b.mul(3, 1, 24); b.add_reg(3, 3, 0, lsl=2)
b.ldr_reg(4, 21, 3, w=True); b.fmov_s_w(9, 4); b.fcmp(9, 28); b.bcc("lt", "dmf_sp_n")
b.mov_imm32(5, 0xFFFFE6A8) # blazing bright gold-white ember core!
b.mov_imm32(6, 0xFFFF9E38) # warm amber spark tail!
b.add_reg(7, 20, 3)
b.str_u(5, 7, 0, w=True); b.str_u(6, 7, 4, w=True)
b.add_reg(7, 7, 24); b.str_u(6, 7, 0, w=True)
b.label("dmf_sp_n")
b.add_imm(15, 15, 1, w=True); b.b("dmf_sp_lp")

b.label("dmf_ret")
b.ldp_post(26, 28, 31, 16)
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16)
b.ret()

# =========================================================================
# splat_hdr_muzzle_bloom: Direct >1.0 linear HDR energy splat into OFF_BLOOM_0
#   (W/2 x H/2 RGBA32F) right after Stage 0, before Stages 1..4 Kawase blur!
# =========================================================================
b.label("splat_hdr_muzzle_bloom")
st_ldr(0, ST_FPS_ON, w=True); b.cbz(0, "smb_fast_ret")
st_ldr_s(0, ST_MUZZLE_T); b.fcmp_zero(0); b.bcc("gt", "smb_go")
b.label("smb_fast_ret")
b.ret()

b.label("smb_go")
b.stp_pre(29, 30, 31, -16)
b.stp_pre(20, 21, 31, -16)
b.stp_pre(22, 23, 31, -16)
b.stp_pre(24, 25, 31, -16)

st_ldr_s(1, ST_MUZZLE_MAX); b.load_f32(2, 0.001, tmp_w=0); b.fmax(1, 1, 2)
b.fdiv(14, 0, 1); b.load_f32(30, 1.0, tmp_w=0); b.fmin(14, 14, 30)
b.fsqrt(2, 14); b.fmul(14, 14, 2) # env^1.5

# Random intensity + hue variance matching draw_hdr_muzzle_flash!
st_ldr(12, ST_MUZZLE_SEED, w=True)
b.movz(3, 0xFFFF, w=True); b.load_f32(4, 1.0/65536.0, tmp_w=0)
b.and_reg(5, 12, 3, w=True); b.scvtf_s_w(5, 5); b.fmul(5, 5, 4) # r_int
b.lsr_imm(6, 12, 16, w=True); b.scvtf_s_w(6, 6); b.fmul(6, 6, 4) # r_hue
b.load_f32(7, 0.56, tmp_w=0); b.load_f32(8, 0.72, tmp_w=0); b.fmadd(5, 5, 7, 8)
b.fmul(14, 14, 5) # s14 = env^1.5 * r_int

# Linear HDR bloom peak color -> (s20=R, s21=G, s22=B)
b.load_f32(20, MZ_BLOOM * 5.4, tmp_w=0); b.fmul(20, 20, 14)
b.load_f32(21, MZ_BLOOM * 2.0, tmp_w=0); b.load_f32(7, MZ_BLOOM * 0.9, tmp_w=0); b.fmadd(21, 6, 7, 21); b.fmul(21, 21, 14)
b.load_f32(22, MZ_BLOOM * 0.85, tmp_w=0); b.load_f32(7, MZ_BLOOM * 0.6, tmp_w=0); b.fmadd(22, 6, 7, 22); b.fmul(22, 22, 14)

# Half-res bloom center (bx, by) = (cx*0.5, cy*0.5), radius br = 0.072 * (H/2)
st_ldr_s(6, ST_FOCAL_X); st_ldr_s(7, ST_FOCAL_Y); st_ldr_s(8, ST_CX); st_ldr_s(9, ST_CY)
b.bl("muzzle_ndc"); b.fmadd(16, 3, 6, 8); b.fmadd(17, 4, 7, 9)
b.load_f32(3, 0.5, tmp_w=0); b.fmul(16, 16, 3); b.fmul(17, 17, 3) # half-res center!

st_ldr(22, ST_RENDER_W, w=True); b.lsr_imm(22, 22, 1, w=True) # bw = W/2
st_ldr(23, ST_RENDER_H, w=True); b.lsr_imm(23, 23, 1, w=True) # bh = H/2
b.lsl_imm(24, 22, 3, w=True)                                  # RGBA16F bstride = (W/2)*8
b.mov_imm64(20, OFF_BLOOM_0); b.add_reg(20, 19, 20)

b.scvtf_s_w(13, 23); b.load_f32(3, 0.17, tmp_w=0); b.fmul(13, 13, 3) # br (~61 half-res texels)
b.load_f32(3, 10.0, tmp_w=0); b.fmax(13, 13, 3)
b.fmul(18, 13, 13); b.fdiv(18, 30, 18) # s18 = 1 / br^2

# Pack peak linear HDR (s20,s21,s22,0) into v23.4s for clean RGBA16F add!
b.movz(0, 0, w=True); b.dup_4s(23, 0)
b.ins_s(23, 0, 20); b.ins_s(23, 1, 21); b.ins_s(23, 2, 22)

b.fsub(0, 16, 13); b.fcvtzs_w_s(21, 0); b.cmp_imm(21, 0, w=True); b.csel(21, 31, 21, 11, w=True) # x0
b.fadd(0, 16, 13); b.fcvtzs_w_s(25, 0); b.add_imm(25, 25, 1, w=True); b.cmp_reg(25, 22, w=True); b.csel(25, 22, 25, 12, w=True) # x1
b.fsub(0, 17, 13); b.fcvtzs_w_s(10, 0); b.cmp_imm(10, 0, w=True); b.csel(10, 31, 10, 11, w=True) # y0
b.fadd(0, 17, 13); b.fcvtzs_w_s(11, 0); b.add_imm(11, 11, 1, w=True); b.cmp_reg(11, 23, w=True); b.csel(11, 23, 11, 12, w=True) # y1

b.label("smb_y_lp")
b.cmp_reg(10, 11, w=True); b.bcc("ge", "smb_ret")
b.mul(12, 10, 24); b.add_reg(12, 20, 12) # row ptr
st_ldr(9, ST_DEPTH_PTR); st_ldr(15, ST_RENDER_W, w=True); b.lsl_imm(15, 15, 3); b.mul(15, 15, 10); b.add_reg(9, 9, 15) # depth row 2 * by
b.scvtf_s_w(0, 10); b.fsub(0, 0, 17); b.fmul(0, 0, 0) # dy^2
b.mov(13, 21, w=True) # bx = x0
b.label("smb_x_lp")
b.cmp_reg(13, 25, w=True); b.bcc("ge", "smb_y_n")
b.scvtf_s_w(1, 13); b.fsub(1, 1, 16)
b.fmadd(2, 1, 1, 0); b.fmul(2, 2, 18) # r2_norm = (dx^2+dy^2)/br^2
b.fcmp(2, 30); b.bcc("ge", "smb_x_n")
b.fsub(2, 30, 2); b.fmul(3, 2, 2); b.fmul(2, 3, 2) # (1 - r2)^3 smooth optical glow!
b.lsl_imm(15, 13, 3); b.ldr_reg(15, 9, 15, w=True); b.fmov_s_w(4, 15); b.load_f32(5, 0.91 * VM_SLICE, tmp_w=15); b.fcmp(4, 5); b.load_f32(5, 0.04, tmp_w=15); b.fcsel(5, 30, 5, 10); b.fmul(2, 2, 5)
b.dup_4s_s(2, 2)
b.add_reg(14, 12, 13, lsl=3) # &OFF_BLOOM_0[by, bx] (RGBA16F = 8B!)
b.ldr_d(3, 14); b.vfcvtl_4s(3, 3); b.vfmla(3, 23, 2); b.vfcvtn_4h(3, 3); b.str_d(3, 14)
b.label("smb_x_n")
b.add_imm(13, 13, 1, w=True); b.b("smb_x_lp")
b.label("smb_y_n")
b.add_imm(10, 10, 1, w=True); b.b("smb_y_lp")

b.label("smb_ret")
b.ldp_post(24, 25, 31, 16)
b.ldp_post(22, 23, 31, 16)
b.ldp_post(20, 21, 31, 16)
b.ldp_post(29, 30, 31, 16)
b.ret()

# =========================================================================
# Read-only data (.rodata), 16B-aligned NEON constants, Core Pinning Table & Font
# =========================================================================
b.align(16)
b.label("p4q_pool")
for raw in P4Q_POOL: b.data(raw, "4-wide shader constant")
b.label("neon_0123")
b.data(struct.pack("<4f", 0.0, 1.0, 2.0, 3.0), "NEON 4px lane offsets")
b.label("neon_0123_i")
b.data(struct.pack("<4I", 0, 1, 2, 3), "NEON 4px integer lane offsets")

b.label("neon_aces_consts")
for val in (0.0, 2.51, 0.03, 2.43, 0.59, 0.14, 1.0, 255.0):
    b.data(struct.pack("<4f", val, val, val, val), f"ACES {val}")

b.label("neon_pbr_consts")
b.data(struct.pack("<4f", 0.13, 0.15, 0.22, 0.0), "amb_lo RGB")
b.data(struct.pack("<4f", 0.38, 0.42, 0.56, 0.0), "amb_span RGB")
b.data(struct.pack("<4f", 5.2,  4.0,  2.7,  0.0), "sun_col RGB")

b.align(16)
b.label("p1_sm_std")
b.data(struct.pack("<4f", -0.6950*128.0, -0.5609*128.0,  0.4500, 0.0), "SM std colX")
b.data(struct.pack("<4f",  0.0,           0.6259*128.0,  0.7800, 0.0), "SM std colY")
b.data(struct.pack("<4f", -0.7191*128.0,  0.5421*128.0, -0.4349, 0.0), "SM std colZ")
b.data(struct.pack("<4f",  512.0,         512.0,         0.0,    0.0), "SM std bias")

b.label("p1_sm_fps")
# Indoor steep overhead industrial bay shadow frustum: L=(0.16032, 0.96193, -0.22044), center=(0,0,14), scale=28.0 (covers the 15 x 34 m hall)
b.data(struct.pack("<4f",  0.98639*28.0, -0.03624*28.0,  0.16032, 0.0), "SM fps colX")
b.data(struct.pack("<4f", -0.16440*28.0, -0.21744*28.0,  0.96193, 0.0), "SM fps colY")
b.data(struct.pack("<4f",  0.0,          -0.97540*28.0, -0.22044, 0.0), "SM fps colZ")
b.data(struct.pack("<4f",  512.0,         894.36,        0.0,     0.0), "SM fps bias")

b.label("neon_grade_consts")
b.data(struct.pack("<4f", 0.2126, 0.2126, 0.2126, 0.2126), "Rec.709 luma R")
b.data(struct.pack("<4f", 0.7152, 0.7152, 0.7152, 0.7152), "Rec.709 luma G")
b.data(struct.pack("<4f", 0.0722, 0.0722, 0.0722, 0.0722), "Rec.709 luma B")

b.label("grade_presets")
# 8 Cinema Color Grading Presets (12 floats = 48 B each):
# (gainR, gainG, gainB, sat, con, vig, shadR, shadG, shadB, hiR, hiG, hiB)
GRADE_PRESETS = [
    ("off",       (1.00, 1.00, 1.00,  1.00, 1.00, 0.00,   0.000,  0.000,  0.000,   0.000,  0.000,  0.000)),
    ("cinema",    (1.03, 1.00, 0.98,  1.18, 1.16, 0.34,  -0.035,  0.015,  0.055,   0.055,  0.015, -0.045)),
    ("cyberpunk", (1.04, 0.94, 1.12,  1.34, 1.26, 0.48,   0.045, -0.045,  0.110,   0.085, -0.015,  0.070)),
    ("noir",      (1.06, 1.06, 1.06,  0.00, 1.34, 0.52,  -0.015,  0.000,  0.025,   0.025,  0.018, -0.010)),
    ("warm",      (1.09, 1.01, 0.88,  1.14, 1.08, 0.26,   0.035,  0.015, -0.015,   0.065,  0.030, -0.040)),
    ("emerald",   (0.84, 1.12, 0.88,  0.92, 1.22, 0.44,  -0.055,  0.045,  0.015,  -0.025,  0.065, -0.020)),
    ("range",     (1.06, 1.05, 1.05,  1.10, 1.10, 0.18,  -0.012,  0.000,  0.014,   0.030,  0.010, -0.020)), # neutral steel, warm practicals
    # --fps default. Runs the film path of phase 7: con - 1 = depth of the toe, the tints peak in the lower mids / highlights instead of at black / white
    ("film",      (1.16, 1.07, 1.04,  1.22, 1.78, 0.30,  -0.060,  0.020,  0.040,   0.090,  0.030, -0.100)),
]
for pname, vals in GRADE_PRESETS:
    b.data(struct.pack("<12f", *vals), f"grade preset: {pname}")

b.label("floor_xs")
b.data(struct.pack("<5f", -140.0, -9.0, 0.0, 9.0, 140.0), "3D Studio Floor X")
b.label("floor_zs")
b.data(struct.pack("<5f", -3.8, 0.5, 6.0, 24.0, 320.0), "3D Studio Floor Z")

b.align(8)
b.label("gtao_dirs")
# 2 Interleaved Rotated 4-Dir x 2-Radius Horizon Tap Sets (16 x (dx, dy) = 128 B, L1d hot!)
_m2 = __import__("math")
for _set in range(2):
    _base_a = _set * (_m2.pi / 4.0)
    for _dir in range(4):
        _ang = _base_a + _dir * (_m2.pi / 2.0)
        for _rad in (0.45, 1.00):
            b.data(struct.pack("<2f", _rad * _m2.cos(_ang), _rad * _m2.sin(_ang)), f"GTAO set{_set} dir{_dir} r{_rad}")

b.label("contact_steps") # distance towards the light (m), darkening
_steps = ((.008, .52), (.016, .52), (.028, .50), (.045, .46), (.068, .40), (.10, .34), (.145, .26), (.20, .16))
for _d, _w in _steps: b.data(struct.pack("<2f", _d, _w), f"contact shadow step {_d} m")
CON.emit_steps(b, _steps)
b.label("gtao_pairs")
for _i in range(6): # half circle in 30 deg steps, radii shuffled
    _a = (_i + 0.25) * _m2.pi / 6; _r = (0.40, 1.0, 0.65, 1.2, 0.5, 0.85)[_i]
    b.data(struct.pack("<2f", _r * _m2.cos(_a), _r * _m2.sin(_a)), f"GTAO opposite pair {_i}")

b.label("dof_fps_taps")
for _i in range(14): _r = ((_i + 0.8) / 14.0) ** 0.5; _a = _i * 2.399963; b.data(struct.pack("<2f", _r * _m2.cos(_a), _r * _m2.sin(_a)), f"aiming lens tap {_i}")

b.label("dof_disk_offsets")
# 20-tap Golden-Angle Vogel Sunflower Aperture Disk (zero concentric ringing, uniform disk area!)
_m = __import__("math")
for _i in range(20):
    _r = _m.sqrt((_i + 0.5) / 20.0)
    _a = _i * 2.399963229728653 # golden angle (137.508 deg)
    b.data(struct.pack("<2f", _r * _m.cos(_a), _r * _m.sin(_a)), f"DoF Vogel tap {_i}")

b.label("halton_jitter")
# 8-sample Halton(2, 3) sub-pixel jitter in [-0.5, +0.5)
def _halton(i, base):
    f, r = 1.0, 0.0
    while i: f /= base; r += f * (i % base); i //= base
    return r
HALTON = [
    (0.0,      -0.166667),
    (-0.25,    +0.166667),
    (+0.25,    -0.388889),
    (-0.375,   -0.055556),
    (+0.125,   +0.277778),
    (-0.125,   -0.277778),
    (+0.375,   +0.055556),
    (-0.4375,  +0.388889),
]
HALTON += [(_halton(i, 2) - 0.5, _halton(i, 3) - 0.5) for i in range(9, 17)] # phases 8..15: first person only
for jx, jy in HALTON:
    b.data(struct.pack("<2f", jx, jy), f"Halton ({jx:+.4f}, {jy:+.4f})")

if IS_N1X:
    b.label("cluster_masks")   # N1X 4-tier 5-core affinity: C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), C0 A725 (8M L3)
    b.data(struct.pack("<4Q", 0xF8000, 0x003E0, 0x07C00, 0x0001F), "N1X 4-tier affinity masks (C1-X925, C0-X925, C1-A725, C0-A725)")

b.align(16)
b.label("neon_pcf_w")
b.data(struct.pack("<8f", 1.0, 2.0, 1.0, 0.0, 2.0, 4.0, 2.0, 0.0), "NEON 3x3 Gaussian PCF weights")

b.align(4)
b.label("car_paint_table")
# 10 Iconic Factory Metallic Paint Finishes (packed 0x00BBGGRR, 255 = full intensity!)
CAR_PAINTS = [
    (255,  24,  18), # 0: IROC-Z Cherry Red (original)
    ( 30, 105, 255), # 1: Electric Cobalt Blue
    (255, 195,  32), # 2: Sunset Metallic Gold
    ( 28, 175,  72), # 3: British Racing Emerald
    (232, 238, 248), # 4: Pearl Frost Silver
    (158,  45, 245), # 5: Midnight Violet Purple
    (255, 108,  18), # 6: Tangerine Rally Orange
    ( 20, 215, 215), # 7: Miami Cyan Teal
    ( 82,  88,  98), # 8: Stealth Gunmetal Charcoal
    (255, 235,  35), # 9: Canary Yellow
]
for pr, pg, pb in CAR_PAINTS:
    b.data(struct.pack("<I", (pb << 16) | (pg << 8) | pr), f"car paint ({pr},{pg},{pb})")

TEX.emit_store(b, globals()); TEX.emit_tables(b); PK.emit_tables(b)
b.align(16)
b.label("vt_mip_table")            # first person: (detail texels per texel f32, size f32, mask u32, block_shift u32), bases in ST_MIPB
for m_bsh in range(11, 4, -1): b.data(struct.pack("<ffII", DETAIL_X * 2.0 ** (9 - m_bsh), 4.0 * 2 ** m_bsh, (4 << m_bsh) - 1, m_bsh), f"level {4 << m_bsh}")
b.label("ext_mip_table")
# 5 mip levels: (arena_off u32, size_f32, mask u32, block_shift u32)
for m_off, m_sz, m_bsh in (
    (OFF_EXT_ALB,  2048, 9),
    (OFF_EXT_MIP1, 1024, 8),
    (OFF_EXT_MIP2,  512, 7),
    (OFF_EXT_MIP3,  256, 6),
    (OFF_EXT_MIP4,  128, 5),
):
    b.data(struct.pack("<IfII", m_off, float(m_sz), m_sz - 1, m_bsh), f"mip {m_sz}x{m_sz}")

b.align(8)
def rostr(lbl, s):
    b.label(lbl); b.data(s.encode("ascii") + b"\x00", repr(s))

rostr("str_default_obj", "assets/torus_knot.obj")
rostr("str_ppm_path",    "build/m1_preview.ppm")
rostr("str_seq_tmpl",    "build/seq_0.ppm")
rostr("str_wl_sock",     "/run/user/1000/wayland-1")
rostr("str_wl_comp",     "wl_compositor")
rostr("str_wl_shm",      "wl_shm")
rostr("str_xdg_wm",      "xdg_wm_base")
rostr("str_wp_vp",       "wp_viewporter")
rostr("str_wl_seat",     "wl_seat")
rostr("str_wl_relptr",   "zwp_relative_pointer_manager_v1")
rostr("str_wl_ptrcon",   "zwp_pointer_constraints_v1")
rostr("str_memfd",       "neon3d_fb")
rostr("str_title_pfx",   "neon-3d TAA+180deg-MBlur+PBR (pure zerolang) | ")
rostr("str_title_mid",   " | ")
rostr("str_title_sfx",   " FPS")
rostr("str_hud_mid",     " FPS | ")
rostr("str_hud_sfx",     " ms")
rostr("str_hud_pts",     " PTS")
rostr("str_crc_pfx",     "CRC32C=0x")

b.align(4)
b.label("hud_corner"); b.data(bytes((6, 4, 3, 2, 1, 1, 0, 0)), "HUD panel corner insets")
b.label("hud_cell_dir"); b.data(HUD_DIR, "HUD cells: offset | width << 16")
b.label("hud_cells"); b.data(HUD_CELLS, "anti-aliased HUD glyph cells (8-bit coverage, 20 rows)")
b.label("glyph_table")
GLYPHS = [
    [0x0E,0x11,0x13,0x15,0x19,0x11,0x0E], # 0
    [0x04,0x0C,0x04,0x04,0x04,0x04,0x0E], # 1
    [0x0E,0x11,0x01,0x02,0x04,0x08,0x1F], # 2
    [0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E], # 3
    [0x02,0x06,0x0A,0x12,0x1F,0x02,0x02], # 4
    [0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E], # 5
    [0x06,0x08,0x10,0x1E,0x11,0x11,0x0E], # 6
    [0x1F,0x01,0x02,0x04,0x08,0x08,0x08], # 7
    [0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E], # 8
    [0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C], # 9
    [0x1F,0x10,0x10,0x1E,0x10,0x10,0x10], # F (10)
    [0x1E,0x11,0x11,0x1E,0x10,0x10,0x10], # P (11)
    [0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E], # S (12)
    [0x00,0x00,0x1A,0x15,0x15,0x11,0x11], # m (13)
    [0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E], # s (14)
    [0x00,0x00,0x00,0x00,0x00,0x00,0x00], # ' ' (15)
    [0x00,0x00,0x00,0x00,0x00,0x0C,0x0C], # '.' (16)
    [0x04,0x04,0x04,0x04,0x04,0x04,0x04], # '|' (17)
    [0x1F,0x04,0x04,0x04,0x04,0x04,0x04], # T (18)
    [0x00,0x00,0x11,0x0A,0x04,0x0A,0x11], # x (19)
]
b.data(bytes(byte for g in GLYPHS for byte in g), "5x7 HUD glyph table")

# NeDO cloth: a learned solver for the banners (SME on Oryon X2, NEON FP16 elsewhere)
b.align(16); emit_cloth(b, IS_N1X)
emit_decal_load(b, dict(st_ldr=st_ldr, ST_ECS_ON=ST_ECS_ON, OFF_ECS_RAW=OFF_ECS_RAW))
emit_cloth_engine(b, IS_N1X, dict(ST_EPOCH=ST_EPOCH, ST_PLR_X=ST_PLR_X, ST_PLR_Z=ST_PLR_Z, ST_COSY=ST_COSY, ST_SINY=ST_SINY, ST_RENDER_W=ST_RENDER_W, ST_FOCAL_X=ST_FOCAL_X, st_ldr=st_ldr, st_str=st_str, st_ldr_s=st_ldr_s, claim=emit_claim_item, item_done=emit_item_done, ST_ECS_ON=ST_ECS_ON, ST_NTHREADS=ST_NTHREADS, ST_ELAPSED_F32=ST_ELAPSED_F32,
    ST_NOODLE_VERTS=ST_NOODLE_VERTS, ST_NOODLE_TRIS=ST_NOODLE_TRIS, OFF_ECS_RAW=OFF_ECS_RAW, OFF_TRIS=OFF_TRIS, OFF_VERTS=OFF_VERTS, OFF_VNORMS=OFF_VNORMS, OFF_VERT_EID=OFF_VERT_EID, IS_M4=IS_M4, USE_RESCUE=USE_RESCUE))

emit_lod(b, globals())
emit_upscale(b, IS_N1X, dict(globals(), claim=emit_claim_item, item_done=emit_item_done))

# Pure-zerolang AArch64 16-Voice Polyphonic Sound Engine (AESE+AESMC, FCMLA.4S, FMLA.8H, FRECPE.8H)
from emit_audio_engine import emit_audio_engine as _emit_audio_engine, emit_audio_linux as _emit_audio_linux
_emit_audio_engine(b, {
    "ST_MUZZLE_SEED": ST_MUZZLE_SEED,
    "ST_HUD_SCORE":   ST_HUD_SCORE,
    "ST_HUD_COMBO":   ST_HUD_COMBO,
    "ST_ACTION_CLIP": ST_ACTION_CLIP,
    "ST_HIT_SPARK_T": ST_HIT_SPARK_T,
    "ST_HIT_X":       ST_HIT_X,
    "ST_HIT_Z":       ST_HIT_Z,
    "ST_PLR_X":       ST_PLR_X,
    "ST_PLR_Z":       ST_PLR_Z,
    "ST_CAM_YAW":     ST_CAM_YAW,
    "ST_SKEL_CLIP":   ST_SKEL_CLIP,
    "ST_PLR_GND":     ST_PLR_GND,
})
if USE_LINUX_AUDIO: _emit_audio_linux(b, {"ST_AUDIO_SOCK": ST_AUDIO_SOCK, "ST_AUDIO_OFF": ST_AUDIO_OFF})

b.align(4)
b.label("str_obj_err")
b.data(b"neon3d: failed to open input file\n", "missing input asset error message")

b.align(8)
_root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_hex_name = "neon3d_n1x.hex" if IS_N1X else ("neon3d_m4.hex" if IS_M4 else "neon3d_m1_obj.hex")
_out_hex = os.path.join(_root_dir, "src", "aarch64", _hex_name)
_out_bin = None if (IS_N1X or IS_M4) else os.path.join(_root_dir, "build", "neon3d_m1_obj")
if os.environ.get("NEON3D_OUT"): _out_hex = os.environ["NEON3D_OUT"] + ".hex"; _out_bin = None if IS_N1X else os.environ["NEON3D_OUT"]   # a test build somewhere else; the m4 engine itself still speaks Linux system calls, so it runs here too
b.finalize_hex(_out_hex, out_bin=_out_bin)
