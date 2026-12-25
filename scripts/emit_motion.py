#!/usr/bin/env python3
"""
First person: depth and motion of everything that does not move by itself, in one pass per tile (AArch64 machine code, Oryon).

Walls, floor and things at rest only move because the camera does, so where a pixel was in the last frame follows from its position and its 1/z alone: one matrix for the
whole picture. The shader used to work both out per group and triangle, and the half of the picture that is left out in a frame (emit_half.py) went through the triangle
cache, the weights and three interpolations for nothing else. Now a triangle carries the flag "at rest" from its setup into the visibility buffer (bit 31 of its number).
A hole that shows only such triangles is done after this pass; a group to be shaded skips the part.
"""
import emit_half as HALF
TS_REST = 56                                                               # word of a triangle's setup: bit 31 = at rest
SP_ATTR = 408                                                              # stack of phase 4: 0 = off, 1 = the camera moves, 3 = it stands still
cmltz = lambda b, d, n: b.emit(0x4EA0A800 | n << 5 | d, f"cmlt v{d}.4s, v{n}.4s, #0"); cmeqz = lambda b, d, n: b.emit(0x4EA09800 | n << 5 | d, f"cmeq v{d}.4s, v{n}.4s, #0")


def emit_flag(b, e):
    """triangle setup: x14 = triangle, x16 = its setup. Clobbers x0, x5..x7"""
    st_ldr = e["st_ldr"]; s = emit_flag.n = getattr(emit_flag, "n", 0) + 1; no, yes = f"mo_no{s}", f"mo_yes{s}"
    st_ldr(0, e["ST_FPS_ON"], w=True); b.cbz(0, no, w=True); b.ldr_u(0, 14, 12, w=True); b.cmp_imm(0, 255, w=True); b.bcc("eq", no)
    b.ldr_u(5, 14, 0, w=True); st_ldr(0, e["ST_VM_VERTS"], w=True); b.cmp_reg(5, 0, w=True); b.bcc("lo", no); st_ldr(0, e["ST_ECS_ON"], w=True); b.cbz(0, yes, w=True)
    b.mov_imm64(0, e["OFF_VERT_EID"]); b.add_reg(0, 19, 0); b.ldr_w_lsl2(5, 0, 5); b.add_imm(31, 5, 1, w=True, s=True); b.bcc("eq", yes); b.add_imm(31, 5, 2, w=True, s=True); b.bcc("eq", no)      # the hall; cloth
    b.mov_imm64(0, e["OFF_ECS_COMP"] + e["ECS_MOVED"]); b.add_reg(0, 19, 0); b.ldr_w_lsl2(5, 0, 5); b.cbz(5, yes, w=True)
    b.label(no); b.movz(0, 0, w=True); b.b(yes + "s"); b.label(yes); b.mov_imm32(0, 0x80000000); b.label(yes + "s"); b.str_u(0, 16, TS_REST, w=True)


def emit_tile(b, e):
    """the tile is rasterized: x20 = 1/z, x21 = triangles, x26, x28 = corner, x4 = its offset in the frame buffers, w6, w8 = size, x13 = stride. Clobbers x0..x3, x5, x9, x11, x12, x14, x15, v0..v31"""
    st_ldr, st = e["st_ldr"], e["st_ldr_s"]; u = b.emit; v3 = b._v3
    b.str_u(31, 31, SP_ATTR, w=True); st_ldr(0, e["ST_FPS_ON"], w=True); b.cbz(0, "mo_off", w=True); st_ldr(0, e["ST_TAA_ON"], w=True); b.cbz(0, "mo_off", w=True)
    st_ldr(1, e["ST_CAM_STILL"], w=True); b.movz(0, 1, w=True); b.add_reg(0, 0, 1, lsl=1, w=True); b.str_u(0, 31, SP_ATTR, w=True)
    st_ldr(5, e["ST_DEPTH_PTR"]); b.add_reg(5, 5, 4); st_ldr(12, e["ST_VEL_PTR"]); b.add_reg(12, 12, 4); b.mov(14, 20); b.mov(15, 21); b.mov(11, 8, w=True)
    def dup(v, x): b.load_f32(v, x, tmp_w=0); b.dup_4s_s(v, v)
    dup(31, 999.0); dup(30, 1.0)
    def post(op, t, n): u({"ldr": 0x3CC00400, "str": 0x3C800400}[op] | 16 << 12 | n << 5 | t, f"{op} q{t}, [x{n}], #16")
    b.cbz(1, "mo_mv", w=True)
    # ---- the camera stands still: depth only
    st_ldr(0, e["ST_HALF_WAS"]); b.ldrb_reg(0, 0, 25); b.tbnz(0, 4, "mo_zy")      # nothing moved in this tile in the last frame either: its motion is zero already
    HALF.emit_unsettled(b, e); b.veor(29, 29, 29)
    b.label("mo_sy"); b.mov(0, 5); b.mov(1, 12); b.mov(2, 14); b.mov(3, 15); b.lsr_imm(9, 6, 2, w=True)
    b.label("mo_sx"); post("ldr", 0, 2); post("ldr", 1, 3)
    if e["IS_N1X"]: b.vfrecpe(2, 0); b.vfrecps(4, 0, 2); b.vfmul(2, 2, 4)
    else: b.vfdiv(2, 30, 0)
    cmeqz(b, 3, 1); b.vbit(2, 31, 3); post("str", 2, 0); post("str", 29, 1); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "mo_sx", w=True)
    b.add_reg(5, 5, 13); b.add_reg(12, 12, 13); b.add_imm(14, 14, 256); b.add_imm(15, 15, 256); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "mo_sy", w=True); b.b("mo_off")
    b.label("mo_zy"); b.emit(0x6F07E7E0 | 29, "movi v29.2d, #-1"); b.label("mo_zyl"); b.mov(0, 5); b.mov(2, 14); b.mov(3, 15); b.lsr_imm(9, 6, 2, w=True)
    b.label("mo_zx"); post("ldr", 0, 2); post("ldr", 1, 3)
    if e["IS_N1X"]: b.vfrecpe(2, 0); b.vfrecps(4, 0, 2); b.vfmul(2, 2, 4)
    else: b.vfdiv(2, 30, 0)
    cmeqz(b, 3, 1); b.vbit(2, 31, 3); post("str", 2, 0); cmltz(b, 1, 1); b.vorr(3, 3, 1); b.vand(29, 29, 3); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "mo_zx", w=True)
    b.add_reg(5, 5, 13); b.add_imm(14, 14, 256); b.add_imm(15, 15, 256); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "mo_zyl", w=True); HALF.emit_calm_quarter(b, e, 29); b.b("mo_off")
    # ---- it moves: camera of this frame -> world -> camera of the last frame, applied to right, up, ahead and the way it went (the four lanes)
    b.label("mo_mv")
    for v, lane in ((0, 0), (1, 1), (2, 2)): b.veor(v, v, v); b.movz(0, 0x3F80, w=True); b.lsl_imm(0, 0, 16, w=True); b.ins_s_w(v, lane, 0)
    for v, a in ((3, "X"), (4, "Y"), (5, "Z")): st(6, e["ST_PLR_" + a]); st(7, e[f"ST_PLR_{a}_P"]); b.fsub(6, 6, 7); b.fmov_w_s(0, 6); b.veor(v, v, v); b.ins_s_w(v, 3, 0)
    for v, n in ((16, "ST_COSY"), (17, "ST_SINY"), (18, "ST_CAM_COSP"), (19, "ST_CAM_SINP"), (20, "ST_COSY_PREV"), (21, "ST_SINY_PREV"), (22, "ST_CAM_COSP_P"), (23, "ST_CAM_SINP_P")): st(v, e[n])
    mul = lambda d, n, s: b.vfmul_el(d, n, s, 0); mla = lambda d, n, s: b.vfmla_el(d, n, s, 0); mls = lambda d, n, s: u(0x4F805000 | s << 16 | n << 5 | d, f"fmls v{d}.4s, v{n}.4s, v{s}.s[0]")
    mul(6, 1, 19); mla(6, 2, 18); mla(4, 1, 18); mls(4, 2, 19)              # v6 = ahead on the ground, v4 = dy
    mla(3, 0, 16); mla(3, 6, 17); mla(5, 6, 16); mls(5, 0, 17)              # dx, dz
    mul(0, 3, 20); mls(0, 5, 21); mul(7, 3, 21); mla(7, 5, 20)              # right in the last frame, ahead on the ground
    mul(1, 4, 22); mla(1, 7, 23); mul(2, 7, 22); mls(2, 4, 23)              # up, ahead
    # ---- as a function of the pixel: value at the first pixel of the tile, steps, share of 1/z. x and y in 1/16 pixel
    st(16, e["ST_FOCAL_X"]); st(17, e["ST_FOCAL_Y"]); b.load_f32(18, 16.0, tmp_w=0); b.fmul(18, 16, 18); b.load_f32(19, 16.0, tmp_w=0); b.fmul(19, 17, 19)
    b.vfmul_el(0, 0, 18, 0); b.vfmul_el(1, 1, 19, 0)
    b.load_f32(20, 0.5, tmp_w=0); b.scvtf_s_w(21, 26); b.fadd(21, 21, 20); b.scvtf_s_w(22, 28); b.fadd(22, 22, 20); st(23, e["ST_CX"]); st(24, e["ST_CY"]); b.fsub(23, 21, 23); b.fsub(24, 22, 24)      # from the middle of the picture
    b.adr(0, "neon_0123"); b.ldr_q(28, 0, 0); b.load_f32(27, 4.0, tmp_w=0)
    B, DX, DY, IZ = (8, 9, 10), (11, 12, 13), (14, 15, 25), (0, 1, 2)
    b.fdiv(16, 30, 16); b.fdiv(17, 30, 17)                                  # 1 / focal length (s30 = 1)
    for r in range(3):
        b.dup_s_el(3, r, 0); b.fmul(3, 3, 16); b.dup_s_el(4, r, 1); b.fmul(4, 4, 17); b.fneg(4, 4); b.dup_s_el(5, r, 2)                         # per pixel to the right, down; in the middle
        b.fmadd(5, 3, 23, 5); b.fmadd(5, 4, 24, 5); b.dup_4s_s(B[r], 5); b.vfmla_el(B[r], 28, 3, 0); b.fmul(3, 3, 27); b.dup_4s_s(DX[r], 3); b.dup_4s_s(DY[r], 4); b.dup_4s_el(IZ[r], r, 3)
    st(3, e["ST_CX"]); b.fsub(3, 21, 3); b.load_f32(26, 16.0, tmp_w=0); b.fmul(3, 3, 26); b.dup_4s_s(3, 3); b.vfmla_el(3, 28, 26, 0); b.fmov_s_s(4, 24); b.fmul(4, 4, 26); b.dup_4s_s(4, 4)       # v3, v4 = x, y of the pixels from the middle, 1/16 pixel
    b.load_f32(29, 64.0, tmp_w=0); b.dup_4s_s(29, 29); dup(28, 1e-4); b.emit(0x6F07E7E0 | 27, "movi v27.2d, #-1"); b.veor(22, 22, 22); b.veor(23, 23, 23); KI1 = 24; b.movz(0, 1, w=True); b.dup_4s(KI1, 0)       # v22, v23 = longest motion, its length
    b.label("mo_y"); b.mov(0, 5); b.mov(1, 12); b.mov(2, 14); b.mov(3, 15); b.lsr_imm(9, 6, 2, w=True); b.vorr(5, B[0], B[0]); b.vorr(6, B[1], B[1]); b.vorr(7, B[2], B[2]); b.vorr(26, 3, 3)
    b.label("mo_x"); post("ldr", 16, 2); post("ldr", 17, 3)
    if e["IS_N1X"]: b.vfrecpe(18, 16); b.vfrecps(19, 16, 18); b.vfmul(18, 18, 19)
    else: b.vfdiv(18, 30, 16)
    cmeqz(b, 19, 17); b.vbit(18, 31, 19); post("str", 18, 0)
    b.vorr(18, 5, 5); b.vfmla(18, IZ[0], 16); b.vorr(19, 6, 6); b.vfmla(19, IZ[1], 16); b.vorr(20, 7, 7); b.vfmla(20, IZ[2], 16); b.vfmax(20, 20, 28)
    if e["IS_N1X"]: b.vfrecpe(21, 20); b.vfrecps(20, 20, 21); b.vfmul(20, 21, 20)
    else: b.vfdiv(20, 30, 20)
    b.vorr(21, 26, 26); b.vfmls(21, 18, 20); b.vorr(16, 4, 4); b.vfmla(16, 19, 20); b.vfcvtzs(21, 21); b.vfcvtzs(16, 16)
    for v in (21, 16): u(0x0E614800 | v << 5 | v, f"sqxtn v{v}.4h, v{v}.4s")
    b.vzip1_8h(21, 21, 16); u(0x4E60B800 | 21 << 5 | 16, "abs v16.8h, v21.8h"); u(0x6E602800 | 16 << 5 | 16, "uaddlp v16.4s, v16.8h")
    cmltz(b, 17, 17); b.vcmhi_4s(18, 16, KI1); b.vand(17, 17, 18); b.vand(21, 21, 17); b.vand(16, 16, 17); post("str", 21, 1)                 # up to 1/16 pixel is noise
    v3(0x6EA06C00, "umin.4s", 27, 27, 16)                                    # slowest pixel of the tile, 0 if something in it moves by itself
    b.vcmhi_4s(18, 16, 23); b.vbit(23, 16, 18); b.vbit(22, 21, 18)
    b.vfadd(5, 5, DX[0]); b.vfadd(6, 6, DX[1]); b.vfadd(7, 7, DX[2]); b.vfadd(26, 26, 29); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "mo_x", w=True)
    for r in range(3): b.vfadd(B[r], B[r], DY[r])
    u(0x4F00F400 | (0x30 >> 5) << 16 | (0x30 & 31) << 5 | 26, "fmov v26.4s, #16.0"); b.vfadd(4, 4, 26); b.add_reg(5, 5, 13); b.add_reg(12, 12, 13); b.add_imm(14, 14, 256); b.add_imm(15, 15, 256); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "mo_y", w=True)
    b.movz(3, 0, w=True); b.movz(0, 0, w=True)
    for lane in range(4): b.umov_s(1, 23, lane); b.umov_s(2, 22, lane); b.cmp_reg(1, 3, w=True); b.csel(3, 1, 3, 8, w=True); b.csel(0, 2, 0, 8, w=True)
    b.str_u(3, 31, e["SP_MAX_MAG"], w=True); b.str_u(0, 31, e["SP_MAX_VEL"], w=True)
    HALF.emit_quarter(b, e, 27)
    b.label("mo_off")


def emit_group(b, e, P):
    """next group of four, v0 = its triangles with the flag, x4 = offset of the row, w9 = column: goes to p4q_go to shade it (w0 = one of its triangles), to p4_sx if it is done, falls through if the pass is off"""
    st_ldr = e["st_ldr"]
    cmltz(b, 1, 0); b.emit(0x6F047400, "bic v0.4s, #0x80, lsl #24"); b.ldr_u(2, 31, SP_ATTR, w=True); b.cbz(2, "mo_old", w=True); b.add_reg(16, 4, 9, lsl=2); b.umaxv_4s(2, 0); b.fmov_w_s(0, 2); b.cbz(0, "mo_sky", w=True)
    b.ldr_u(1, 31, HALF.SP_HALF, w=True); b.cbz(1, "p4q_go", w=True); b.eor_reg(3, 1, 7, w=True); HALF.eorlsr(b, 3, 3, 9, 2); b.movz(1, 1, w=True); b.and_reg(3, 3, 1, w=True); b.str_u(3, 31, HALF.SP_SKIP, w=True); b.cbnz(3, "mo_left", w=True)
    b.ldr_u(1, 31, HALF.SP_HALF, w=True); b.tbz(1, 5, "p4q_go"); b.lsr_imm(3, 1, 6, w=True); HALF.eorlsr(b, 3, 3, 7, 1); HALF.eorlsr(b, 3, 3, 9, 3); b.tbz(3, 0, "p4q_go")      # smeared by motion blur: every other of these is left out, too
    b.veor(0, 0, 0); b.str_q_reg(0, P, 16); b.add_imm(9, 9, 4, w=True); b.b("p4_sx")
    b.label("mo_left")
    cmeqz(b, 3, 0); b.vorr(1, 1, 3); b.uminv_4s(1, 1); b.fmov_w_s(1, 1); b.cbz(1, "p4q_go", w=True)      # something in it moves by itself: the long way
    b.tbnz(2, 1, "mo_hole"); st_ldr(5, e["ST_VEL_PTR"]); b.ldr_q_reg(4, 5, 16); b.mov(12, 0, w=True); HALF.emit_again(b, e, 4, "mo_hole")
    b.movz(1, 1, w=True); b.dup_4s(5, 1); b.vbic(5, 5, 3); b.vorr(4, 4, 5); b.str_q_reg(4, 5, 16); b.str_u(31, 31, HALF.SP_SKIP, w=True); b.mov(0, 12, w=True); b.b("p4q_go")
    b.label("mo_sky"); st_ldr(1, e["ST_BG_PTR"]); b.ldr_q_reg(0, 1, 16); b.str_q_reg(0, P, 16); b.add_imm(9, 9, 4, w=True); b.b("p4_sx")
    b.label("mo_hole"); st_ldr(1, e["ST_BG_PTR"]); b.ldr_q_reg(0, 1, 16); b.vand(0, 0, 3); b.str_q_reg(0, P, 16); b.add_imm(9, 9, 4, w=True); b.b("p4_sx")     # its colours stay 0 until the end of the tile, but for the sky
    b.label("mo_old")


def emit_skip(b, e):
    """x24 = triangle of a group on its way to be shaded: at rest, and this is not a hole -> depth and motion are there already"""
    b.ldr_u(0, 31, SP_ATTR, w=True); b.cbz(0, "mo_long", w=True); b.ldr_u(1, 24, e["TC_OBJID"], w=True); b.tbz(1, 31, "mo_long"); b.ldr_u(1, 31, HALF.SP_SKIP, w=True); b.cbz(1, "hf_do", w=True); b.label("mo_long")
