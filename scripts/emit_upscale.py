#!/usr/bin/env python3
"""
Temporal upscaling (--upscale <factor>), in AArch64 machine code. Everything up to the grade runs at window size / factor; phase 13 then rebuilds the
window-size frame from the small ones. The projection is shifted by a different fraction of a pixel every frame, so over 16 frames the small pixels land
on most of the big ones. Per window pixel:

    C  = the nearest small pixel of this frame (jittered, before temporal anti-aliasing), weight k = 0.3 * exp(-2 d^2), d = its distance in window pixels
    H' = clamp(H, smallest .. largest of the 3 x 3 small pixels around C);   H = H' + k (C - H')                   the window-size history
    out = H + upsampled(graded - resolved)                                   bloom, haze, blur and grade, all done on the small frame, come along

`resolved` is the small frame after TAA, `graded` the finished small frame. Where nothing touches the picture and nothing moves, that is a native frame.
Pixels moving 1 .. 3 small pixels per frame fade over to the upsampled small frame (motion blur eats the detail there anyway), faster ones only get that.
16 bit integers throughout, 8 pixels per step; column weights and byte shuffles are computed once per frame (40 bytes per window column).
"""
import struct

UP_PHASE = 13
BT = 320                      # table bytes per block of 8 window columns
T_I, T_L, T_R, T_FX, T_KX, T_B, T_X = 0, 32, 96, 160, 224, 288, 292
F_LO, F_HI, F_D, F_T, F_V = 16, 224, 432, 880, 1328      # stack: 52 small pixels of min, max (u8), graded - resolved, resolved (s16 Q7); 8 velocities
F_C0, F_NQ, F_LJ, F_FL, F_SX, F_SY = 1360, 1364, 1368, 1372, 1376, 1380
FRAME = 1392
SHARP = 0.3


def emit_upscale(b, N1X, e):
    st_ldr, st_str, st_ldr_s, st_str_s = e["st_ldr"], e["st_str"], e["st_ldr_s"], e["st_str_s"]; S = lambda n: e[n]
    def x3(op, name): return lambda d, n, m: b.emit(op | m << 16 | n << 5 | d, f"{name} v{d}, v{n}, v{m}")
    tbl2 = x3(0x4E002000, "tbl.16b x2"); tbl4 = x3(0x4E006000, "tbl.16b x4"); qdmulh = x3(0x6E60B400, "sqrdmulh.8h"); uaddw = x3(0x2E201000, "uaddw.8h"); uaddw2 = x3(0x6E201000, "uaddw2.8h")
    qsub = x3(0x4E602C00, "sqsub.8h"); uqsub = x3(0x6E602C00, "uqsub.8h"); umax8h = x3(0x6E606400, "umax.8h")
    qdmulh_el0 = x3(0x4F40D000, "sqrdmulh.8h el[0]"); umull8 = x3(0x2E20C000, "umull.8h"); umull82 = x3(0x6E20C000, "umull2.8h"); umlal8 = x3(0x2E208000, "umlal.8h"); umlal82 = x3(0x6E208000, "umlal2.8h")
    def x2(op, name): return lambda d, n: b.emit(op | n << 5 | d, f"{name} v{d}, v{n}")
    qxtun = x2(0x2E212800, "sqxtun.8b"); qxtun2 = x2(0x6E212800, "sqxtun2.16b"); abs8h = x2(0x4E60B800, "abs.8h"); rev32 = x2(0x6E600800, "rev32.8h")
    srsra7 = x2(0x4F193400, "srsra.8h #7"); srshr7 = x2(0x4F192400, "srshr.8h #7"); qshl10 = x2(0x4F1A7400, "sqshl.8h #10")
    dup8 = lambda d, w: b.emit(0x4E010C00 | w << 5 | d, f"dup v{d}.16b, w{w}")

    # ---------------------------------------------------------------- frame setup, called at the top of render_frame
    b.label("up_begin")
    st_ldr(0, S("ST_UP_Q"), w=True); st_ldr(1, S("ST_TAA_ON"), w=True); b.cmp_imm(1, 0, w=True); b.csel(0, 31, 0, 0, w=True)
    st_ldr(1, S("ST_RENDER_W"), w=True); b.movz(2, 7, w=True); b.and_reg(2, 1, 2, w=True); b.cmp_imm(2, 0, w=True); b.csel(0, 31, 0, 1, w=True)     # whole blocks of 8 only
    st_ldr(2, S("ST_UP_ACT"), w=True); b.cmp_reg(0, 2, w=True); b.bcc("eq", "upb_same")
    st_str(0, S("ST_UP_ACT"), w=True); b.movz(2, 1, w=True); st_str(2, S("ST_BG_DIRTY"), w=True); st_str(31, S("ST_TAA_VALID"), w=True)
    b.label("upb_same"); b.mov_imm32(2, S("LOD_SHARP")); st_str(2, S("ST_LOD_K"), w=True); b.cbz(0, "upb_ret")
    for f, t in (("ST_RENDER_W", "ST_UP_OW"), ("ST_RENDER_H", "ST_UP_OH"), ("ST_STRIDE", "ST_UP_OS"), ("ST_TILES_X", "ST_UP_OTX"), ("ST_TILES_Y", "ST_UP_OTY"), ("ST_NUM_TILES", "ST_UP_ONT")):
        st_ldr(2, S(f), w=True); st_str(2, S(t), w=True)
    st_ldr(2, S("ST_RENDER_H"), w=True); b.mul(3, 1, 0, w=True); b.lsr_imm(3, 3, 10, w=True); b.mul(4, 2, 0, w=True); b.lsr_imm(4, 4, 10, w=True)
    b.add_imm(3, 3, 4, w=True); b.lsr_imm(3, 3, 3, w=True); b.lsl_imm(3, 3, 3, w=True); b.add_imm(4, 4, 2, w=True); b.lsr_imm(4, 4, 2, w=True); b.lsl_imm(4, 4, 2, w=True)
    st_str(3, S("ST_RENDER_W"), w=True); st_str(4, S("ST_RENDER_H"), w=True); st_str(3, S("ST_UP_RW"), w=True); st_str(4, S("ST_UP_RH"), w=True); b.lsl_imm(5, 3, 2, w=True); st_str(5, S("ST_STRIDE"), w=True)
    b.mul(5, 5, 4); st_str(5, S("ST_FB_BYTES"))
    b.scvtf_s_w(0, 1); b.scvtf_s_w(1, 3); b.fdiv(0, 0, 1); b.fmul(0, 0, 0); b.fmov_w_s(5, 0); b.mov_imm32(6, S("LOD_SHARP") - (127 << 23)); b.add_reg(5, 5, 6, w=True); st_str(5, S("ST_LOD_K"), w=True)   # texture levels as fine as a native frame's
    b.add_imm(5, 3, 63, w=True); b.lsr_imm(5, 5, 6, w=True); st_str(5, S("ST_TILES_X"), w=True); b.add_imm(6, 4, 63, w=True); b.lsr_imm(6, 6, 6, w=True); st_str(6, S("ST_TILES_Y"), w=True)
    b.mul(5, 5, 6, w=True); st_str(5, S("ST_NUM_TILES"), w=True)
    b.label("upb_ret"); b.ret()

    # ---------------------------------------------------------------- after the grade: window size again, column tables, phase 13
    b.label("up_end")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(0, S("ST_FB_PTR")); st_str(0, S("ST_UP_G")); st_ldr(0, S("ST_UP_OUT")); st_str(0, S("ST_FB_PTR"))
    for f, t in (("ST_RENDER_W", "ST_UP_OW"), ("ST_RENDER_H", "ST_UP_OH"), ("ST_STRIDE", "ST_UP_OS"), ("ST_TILES_X", "ST_UP_OTX"), ("ST_TILES_Y", "ST_UP_OTY"), ("ST_NUM_TILES", "ST_UP_ONT")):
        st_ldr(2, S(t), w=True); st_str(2, S(f), w=True)
    st_ldr(9, S("ST_UP_OW"), w=True); st_ldr(10, S("ST_UP_RW"), w=True); st_ldr(2, S("ST_STRIDE")); st_ldr(3, S("ST_RENDER_H"), w=True); b.lsl_imm(2, 9, 2, w=True); b.mul(2, 2, 3); st_str(2, S("ST_FB_BYTES"))
    st_ldr(11, S("ST_UP_TAB")); b.scvtf_s_w(16, 10); b.scvtf_s_w(0, 9); b.fdiv(16, 16, 0); b.load_f32(1, 1.0, tmp_w=0); b.fdiv(17, 1, 16)                       # s16 = small / window, s17 = window / small
    st_ldr_s(18, S("ST_JIT_X")); b.load_f32(19, 0.5, tmp_w=0); b.load_f32(20, 32767.0, tmp_w=0); b.fmov_s_s(21, 1); b.sub_imm(12, 10, 1, w=True); b.scvtf_s_w(22, 12)
    b.mov_imm32(12, 0x03020100); b.mov_imm32(13, 0x04040404); b.mov_imm64(14, 0x0706050403020100); b.mov_imm64(15, 0x0808080808080808)
    b.movz(0, 0, w=True)                                                      # x0 = window column
    b.label("upt_blk"); b.movz(1, 0, w=True); b.str_u(0, 11, T_X, w=True)
    b.label("upt_px")
    b.add_reg(2, 0, 1, w=True); b.scvtf_s_w(0, 2); b.fadd(0, 0, 19); b.fmul(0, 0, 16); b.fsub(0, 0, 19)                                                        # s0 = u in small pixels
    b.fadd(1, 0, 18); b.fadd(2, 1, 19); b.fcvtms_w_s(3, 2);
    b.scvtf_s_w(2, 3); b.load_f32(3, 0.0, tmp_w=4); b.fmax(2, 2, 3); b.fmin(2, 2, 22); b.fcvtzs_w_s(3, 2)                                                       # w3 = i, nearest pixel
    b.fsub(1, 1, 2); b.fmul(1, 1, 17); b.fmul(1, 1, 1); b.fmul(1, 1, 19); b.fsub(1, 21, 1); b.fmul(1, 1, 1); b.fmul(1, 1, 1); b.fmul(1, 1, 20); b.fcvtzs_w_s(4, 1)  # w4 = (1 - d^2 / 2)^4, close to exp(-2 d^2)
    b.fmax(0, 0, 3); b.fmin(0, 0, 22); b.fcvtzs_w_s(5, 0); b.sub_imm(6, 10, 2, w=True); b.cmp_reg(5, 6, w=True); b.csel(5, 5, 6, 9, w=True)                     # w5 = left of the pair
    b.scvtf_s_w(2, 5); b.fsub(0, 0, 2); b.fmul(0, 0, 20); b.fcvtzs_w_s(6, 0)                                                                                   # w6 = weight of the right one
    b.cbnz(1, "upt_b"); b.sub_imm(7, 10, 8, w=True); b.cmp_reg(5, 7, w=True); b.csel(7, 5, 7, 9, w=True); b.str_u(7, 11, T_B, w=True)                          # w7 = first of 8 loaded
    b.label("upt_b")
    b.sub_reg(3, 3, 7, w=True); b.sub_reg(5, 5, 7, w=True); b.add_reg(2, 11, 1, lsl=2)
    b.madd(8, 3, 13, 12, w=True); b.str_u(8, 2, T_I, w=True)
    b.add_reg(2, 11, 1, lsl=3); b.madd(8, 5, 15, 14); b.str_u(8, 2, T_L); b.add_reg(8, 8, 15); b.str_u(8, 2, T_R)
    b.mov_imm64(8, 0x0001000100010001); b.mul(6, 6, 8); b.str_u(6, 2, T_FX); b.mul(4, 4, 8); b.str_u(4, 2, T_KX)
    b.add_imm(1, 1, 1, w=True); b.cmp_imm(1, 8, w=True); b.bcc("lo", "upt_px")
    b.add_imm(11, 11, BT); b.add_imm(0, 0, 8, w=True); b.cmp_reg(0, 9, w=True); b.bcc("lo", "upt_blk")
    st_ldr(1, S("ST_NUM_TILES"), w=True); b.movz(0, UP_PHASE, w=True); b.bl("dispatch_phase")
    st_ldr(0, S("ST_UP_HR")); st_ldr(1, S("ST_UP_HW")); st_str(1, S("ST_UP_HR")); st_str(0, S("ST_UP_HW"))
    b.ldp_post(29, 30, 31, 16); b.ret()

    # ---------------------------------------------------------------- phase 13
    SP = 31
    def line_ptr(xd, base): b.add_imm(xd, SP, base)
    def blend():
        """v0,v1 pixel  v2,v3 min  v4,v5 max  v6,v7 history  v15.h[0] row weight -> v16..v19 (s16), v8,v9 (u8)"""
        b.vumax_b(6, 6, 2); b.vumin_b(6, 6, 4); b.vumax_b(7, 7, 3); b.vumin_b(7, 7, 5)
        b.add_imm(0, 16, T_KX); b.ldp_q(20, 21, 0, 0); b.ldp_q(22, 23, 0, 32)
        for k in range(4): qdmulh_el0(20 + k, 20 + k, 15)
        b.vusubl_8h(24, 0, 6); b.vusubl2_8h(25, 0, 6); b.vusubl_8h(26, 1, 7); b.vusubl2_8h(27, 1, 7)
        for k in range(4): qdmulh(24 + k, 24 + k, 20 + k)
        uaddw(16, 24, 6); uaddw2(17, 25, 6); uaddw(18, 26, 7); uaddw2(19, 27, 7)
        qxtun(8, 16); qxtun2(8, 17); qxtun(9, 18); qxtun2(9, 19)
    def lerp_line(base):
        """8 window pixels of a line of small ones (s16 x 4), Q7 -> v20..v23. x6 + base + first * 8 = the window. Uses v20..v31."""
        b.add_reg(0, 6, 8, lsl=3); b.ldp_q(24, 25, 0, base - F_D); b.ldp_q(26, 27, 0, base - F_D + 32)
        for off, d in ((T_L, 20), (T_R, 28)):
            b.ldp_q(d, d + 1, 16, off); b.ldp_q(d + 2, d + 3, 16, off + 32)
            for k in range(4): tbl4(d + k, 24, d + k)
        b.ldp_q(24, 25, 16, T_FX); b.ldp_q(26, 27, 16, T_FX + 32)
        for k in range(4): qsub(28 + k, 28 + k, 20 + k)
        for k in range(4): qdmulh(28 + k, 28 + k, 24 + k)
        for k in range(4): b.vadd_8h(20 + k, 20 + k, 28 + k)
    def finish(tag):
        """v16..v19 + graded - resolved -> window, v8,v9 -> history"""
        lerp_line(F_D)
        for k in range(4): srsra7(16 + k, 20 + k)
        qxtun(16, 16); qxtun2(16, 17); qxtun(17, 18); qxtun2(17, 19)
        b.add_reg(0, 26, 7); b.add_reg(1, 25, 7); b.stp_q(16, 17, 0, 0); b.stnp_q(8, 9, 1, 0)

    b.label("phase13_up")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16); b.stp_pre(24, 25, 31, -16); b.stp_pre(26, 28, 31, -16)
    b.sub_imm(31, 31, FRAME); b.stp_pre(0, 1, 31, -16)
    st_ldr(20, S("ST_CUR_PTR")); st_ldr(21, S("ST_VEL_PTR")); st_ldr(22, S("ST_HIST_WRITE")); st_ldr(23, S("ST_UP_G")); st_ldr(24, S("ST_UP_HR")); st_ldr(25, S("ST_UP_HW")); st_ldr(26, S("ST_FB_PTR")); st_ldr(28, S("ST_UP_TAB"))
    st_ldr(14, S("ST_UP_RW"), w=True); st_ldr(15, S("ST_UP_RH"), w=True); b.lsl_imm(13, 14, 2, w=True); st_ldr(29, S("ST_UP_OS"), w=True)
    # 0 = nothing moved (no velocities to read), 1 = something did, 2 = no history yet
    st_ldr(0, S("ST_ANY_VEL"), w=True); b.cmp_imm(0, 0, w=True); b.movz(1, 1, w=True); b.csel(0, 31, 1, 0, w=True); st_ldr(2, S("ST_TAA_VALID"), w=True); b.movz(1, 2, w=True); b.cmp_imm(2, 0, w=True); b.csel(0, 1, 0, 0, w=True); b.str_u(0, SP, F_FL + 16, w=True)
    # window / small in Q12, for turning velocities into window pixels
    st_ldr(1, S("ST_UP_OW"), w=True); b.lsl_imm(1, 1, 12, w=True); b.udiv(1, 1, 14, w=True); b.str_u(1, SP, F_SX + 16, w=True); st_ldr(1, S("ST_UP_OH"), w=True); b.lsl_imm(1, 1, 12, w=True); b.udiv(1, 1, 15, w=True); b.str_u(1, SP, F_SY + 16, w=True)
    FR = lambda f: f + 16

    b.label("up_next"); e["claim"](10, "up_done")
    st_ldr(0, S("ST_UP_OTX"), w=True); b.udiv(1, 10, 0, w=True); b.mul(2, 1, 0, w=True); b.sub_reg(2, 10, 2, w=True)                                          # tile x, y
    b.lsl_imm(9, 1, 6, w=True); b.add_imm(12, 9, 64, w=True); st_ldr(3, S("ST_UP_OH"), w=True); b.cmp_reg(12, 3, w=True); b.csel(12, 12, 3, 9, w=True)          # y, end
    b.lsl_imm(3, 2, 3, w=True); st_ldr(4, S("ST_UP_OW"), w=True); b.lsr_imm(4, 4, 3, w=True); b.sub_reg(11, 4, 3, w=True); b.movz(5, 8, w=True); b.cmp_reg(11, 5, w=True); b.csel(11, 11, 5, 9, w=True)
    b.movz(5, BT, w=True); b.madd(10, 3, 5, 28)                                                                                                             # x10 = first table block, w11 = blocks
    b.ldr_u(4, 10, T_B, w=True); b.str_u(4, SP, FR(F_C0), w=True); b.sub_imm(6, 11, 1, w=True); b.madd(6, 6, 5, 10); b.ldr_u(6, 6, T_B, w=True); b.sub_reg(6, 6, 4, w=True)
    b.add_imm(6, 6, 11, w=True); b.lsr_imm(6, 6, 2, w=True); b.str_u(6, SP, FR(F_NQ), w=True); b.movn(0, 0, w=True); b.str_u(0, SP, FR(F_LJ), w=True)

    b.label("up_y"); b.cmp_reg(9, 12, w=True); b.bcc("hs", "up_tile_done")
    # row: j = nearest small row, w17 / s-weights
    b.scvtf_s_w(0, 9); b.load_f32(19, 0.5, tmp_w=0); b.fadd(0, 0, 19); b.scvtf_s_w(16, 15); st_ldr(0, S("ST_UP_OH"), w=True); b.scvtf_s_w(1, 0); b.fdiv(16, 16, 1); b.fmul(0, 0, 16); b.fsub(0, 0, 19)
    st_ldr_s(1, S("ST_JIT_Y")); b.fadd(1, 0, 1); b.load_f32(3, 0.0, tmp_w=0); b.sub_imm(0, 15, 1, w=True); b.scvtf_s_w(4, 0)
    b.fadd(2, 1, 19); b.fcvtms_w_s(1, 2); b.scvtf_s_w(2, 1); b.fmax(2, 2, 3); b.fmin(2, 2, 4); b.fcvtzs_w_s(17, 2)                                             # w17 = j
    b.fsub(1, 1, 2); b.fdiv(1, 1, 16); b.fmul(1, 1, 1); b.fmul(1, 1, 19); b.load_f32(5, 1.0, tmp_w=0); b.fsub(1, 5, 1); b.fmul(1, 1, 1); b.fmul(1, 1, 1)
    b.load_f32(5, 32767.0 * SHARP, tmp_w=0); b.fmul(1, 1, 5); b.fcvtzs_w_s(0, 1); b.dup_8h(15, 0)                                                             # v15 = row weight
    b.fmax(0, 0, 3); b.fmin(0, 0, 4); b.fcvtzs_w_s(1, 0); b.sub_imm(0, 15, 2, w=True); b.cmp_reg(1, 0, w=True); b.csel(1, 1, 0, 9, w=True)                     # w1 = jb
    b.scvtf_s_w(2, 1); b.fsub(0, 0, 2); b.load_f32(2, 128.0, tmp_w=0); b.fmul(0, 0, 2); b.fadd(0, 0, 19); b.fcvtzs_w_s(2, 0)                                   # w2 = weight of row jb + 1, of 128
    b.ldr_u(4, SP, FR(F_C0), w=True)
    # graded - resolved between rows jb and jb + 1, as wide as the tile
    b.mul(1, 1, 13); b.add_reg(1, 1, 4, lsl=2); b.add_reg(3, 23, 1); b.add_reg(5, 22, 1); b.add_reg(6, 3, 13); b.add_reg(7, 5, 13)
    b.dup_8h(31, 2); b.movz(0, 128, w=True); b.sub_reg(0, 0, 2, w=True); b.dup_8h(30, 0); dup8(29, 2); dup8(28, 0)
    b.ldr_u(8, SP, FR(F_NQ), w=True); line_ptr(1, FR(F_D)); b.ldr_u(2, SP, FR(F_FL), w=True); b.movz(0, 0)
    b.label("up_dl")
    for v, r in ((0, 3), (1, 5), (2, 6), (3, 7)): b.ldr_q_reg(v, r, 0)
    b.vusubl_8h(4, 0, 1); b.vusubl2_8h(5, 0, 1); b.vusubl_8h(6, 2, 3); b.vusubl2_8h(7, 2, 3); b.vmul_8h(4, 4, 30); b.vmul_8h(5, 5, 30); b.vmla_8h(4, 6, 31); b.vmla_8h(5, 7, 31); b.stp_q(4, 5, 1, 0)
    b.cbz(2, "up_dl_n"); umull8(4, 1, 28); umull82(5, 1, 28); umlal8(4, 3, 29); umlal82(5, 3, 29); b.stp_q(4, 5, 1, F_T - F_D)
    b.label("up_dl_n"); b.add_imm(0, 0, 16); b.add_imm(1, 1, 32); b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "up_dl")
    # smallest and largest of 3 x 3 around row j, once per small row
    b.ldr_u(0, SP, FR(F_LJ), w=True); b.cmp_reg(0, 17, w=True); b.bcc("eq", "up_mm_ok"); b.str_u(17, SP, FR(F_LJ), w=True)
    b.cmp_imm(17, 0, w=True); b.sub_imm(0, 17, 1, w=True); b.csel(0, 31, 0, 0, w=True); b.sub_imm(1, 15, 1, w=True); b.add_imm(2, 17, 1, w=True); b.cmp_reg(2, 1, w=True); b.csel(2, 2, 1, 9, w=True)
    for r, o in ((0, 3), (17, 5), (2, 6)): b.mul(o, r, 13); b.add_reg(o, o, 4, lsl=2); b.add_reg(o, o, 20)
    def column(lo, hi, neg=0):
        for k, r in enumerate((3, 5, 6)):
            (b.ldur_q(0, r, -16) if neg else b.ldr_q(0, r, 0)); neg or b.add_imm(r, r, 16)
            if k == 0: b.vorr(lo, 0, 0); b.vorr(hi, 0, 0)
            else: b.vumin_b(lo, lo, 0); b.vumax_b(hi, hi, 0)
    column(1, 2, 1); column(3, 4); b.ldr_u(8, SP, FR(F_NQ), w=True); line_ptr(1, FR(F_LO))
    b.label("up_mm"); column(5, 6)
    for (a, m, c), op, off in (((1, 3, 5), b.vumin_b, 0), ((2, 4, 6), b.vumax_b, F_HI - F_LO)):
        b.vext_16b(7, a, m, 12); b.vext_16b(16, m, c, 4); op(7, 7, m); op(7, 7, 16); b.str_q(7, 1, off)
    for a, c in ((1, 3), (2, 4), (3, 5), (4, 6)): b.vorr(a, c, c)
    b.add_imm(1, 1, 16); b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "up_mm")
    b.label("up_mm_ok")
    b.mul(0, 17, 13); b.add_reg(3, 20, 0); b.add_reg(4, 21, 0)                                                                                                # x3 = pixel row, x4 = velocity row
    b.ldr_u(0, SP, FR(F_C0), w=True); line_ptr(5, FR(F_LO)); b.sub_reg(5, 5, 0, lsl=2); line_ptr(6, FR(F_D)); b.sub_reg(6, 6, 0, lsl=3)
    b.ldr_u(0, 10, T_X, w=True); b.mul(7, 9, 29); b.add_reg(7, 7, 0, lsl=2); b.mov(16, 10); b.mov(17, 11, w=True)                                               # x7 = byte offset in the window

    b.label("up_x"); b.ldr_u(8, 16, T_B, w=True)
    b.add_reg(0, 3, 8, lsl=2); b.ldp_q(28, 29, 0, 0); b.ldp_q(30, 31, 16, T_I); tbl2(0, 28, 30); tbl2(1, 28, 31)
    b.ldr_u(0, SP, FR(F_FL), w=True); b.cbnz(0, "up_moving")
    b.label("up_still")
    b.add_reg(0, 5, 8, lsl=2); b.ldp_q(28, 29, 0, 0); b.add_imm(0, 0, F_HI - F_LO); b.ldp_q(26, 27, 0, 0); tbl2(2, 28, 30); tbl2(3, 28, 31); tbl2(4, 26, 30); tbl2(5, 26, 31)
    b.add_reg(0, 24, 7); b.ldnp_q(6, 7, 0, 0); blend(); finish("s")
    b.label("up_nx"); b.add_imm(16, 16, BT); b.add_imm(7, 7, 32); b.sub_imm(17, 17, 1, w=True); b.cbnz(17, "up_x")
    b.add_imm(9, 9, 1, w=True); b.b("up_y")

    b.label("up_moving"); b.cmp_imm(0, 2, w=True); b.bcc("eq", "up_fast")
    b.add_reg(0, 4, 8, lsl=2); b.ldp_q(28, 29, 0, 0); tbl2(12, 28, 30); tbl2(13, 28, 31); b.vorr(14, 12, 13); b.umaxv_4s(14, 14); b.fmov_w_s(0, 14); b.cbz(0, "up_still")
    b.add_imm(0, SP, FR(F_V)); b.stp_q(12, 13, 0, 0)
    def speed(d, v): abs8h(d, v); rev32(14, d); umax8h(d, d, 14)                                                                                              # larger of |vx|, |vy| in both halves
    speed(12, 12); speed(13, 13); b.vumin_4s(14, 12, 13); b.uminv_4s(14, 14); b.fmov_w_s(0, 14); b.sxth(0, 0); b.cmp_imm(0, 48, w=True); b.bcc("ge", "up_fast")
    lerp_line(F_T)
    for k in range(4): srshr7(10 + k, 20 + k)
    qxtun(8, 10); qxtun2(8, 11); qxtun(9, 12); qxtun2(9, 13)                                                                                                   # v8,v9 = upsampled resolved frame
    # where each pixel was last frame, bilinear from the window-size history
    b.adr(1, "up_pool"); b.ldr_q(16, 1, 0); b.ldr_q(17, 1, 16)                                                                                                # 0 16 32 48; 255 in the low bytes
    b.ldr_u(0, SP, FR(F_SX), w=True); b.dup_4s(18, 0); b.ldr_u(0, SP, FR(F_SY), w=True); b.dup_4s(19, 0); b.movz(0, 2048, w=True); b.dup_4s(14, 0)
    for q in (0, 1):
        b.ldr_q(20, SP, FR(F_V) + 16 * q); b.vshl_4s(21, 20, 16); b.vsshr_4s(21, 21, 16); b.vsshr_4s(20, 20, 16)
        b.vorr(22, 14, 14); b.vmla_4s(22, 21, 18); b.vsshr_4s(21, 22, 12); b.vorr(22, 14, 14); b.vmla_4s(22, 20, 19); b.vsshr_4s(20, 22, 12)
        b.ldr_u(0, 16, T_X, w=True); b.add_imm(0, 0, 4 * q, w=True); b.lsl_imm(0, 0, 4, w=True); b.dup_4s(22, 0); b.vadd_4s(22, 22, 16); b.vsub_4s(21, 22, 21)
        b.lsl_imm(0, 9, 4, w=True); b.dup_4s(22, 0); b.vsub_4s(20, 22, 20)                                                                                    # v21 = x, v20 = y, 1/16 pixels
        st_ldr(0, S("ST_UP_OW"), w=True); b.sub_imm(0, 0, 1, w=True); b.lsl_imm(0, 0, 4, w=True); b.dup_4s(22, 0); b.vcmhs_4s(23, 21, 22)
        st_ldr(0, S("ST_UP_OH"), w=True); b.sub_imm(0, 0, 1, w=True); b.lsl_imm(0, 0, 4, w=True); b.dup_4s(22, 0); b.vcmhs_4s(22, 20, 22); b.vorr(23, 23, 22); b.vbic(21, 21, 23); b.vbic(20, 20, 23)   # v23 = came from outside
        b.movz(0, 15, w=True); b.dup_4s(22, 0); b.vand(24, 21, 22); b.vand(25, 20, 22); b.vushr_4s(21, 21, 4); b.vushr_4s(20, 20, 4)
        b.dup_4s(22, 29); b.vmul_4s(20, 20, 22); b.vshl_4s(21, 21, 2); b.vadd_4s(20, 20, 21)
        for lane, (va, vb) in enumerate(((26, 28), (26, 28), (27, 29), (27, 29))):
            b.umov_s(1, 20, lane); b.add_reg(1, 24, 1); b.add_reg(2, 1, 29); (b.ld1_d1 if lane & 1 else b.ldr_d)(va, 1); (b.ld1_d1 if lane & 1 else b.ldr_d)(vb, 2)
        b.vuzp1_4s(20, 26, 27); b.vuzp2_4s(21, 26, 27); b.vuzp1_4s(26, 28, 29); b.vuzp2_4s(27, 28, 29)                                                         # 00 10 01 11
        b.movz(0, 16, w=True); b.dup_4s(22, 0); b.vsub_4s(28, 22, 24); b.vsub_4s(29, 22, 25); b.mov_imm32(0, 0x00800080); b.dup_4s(30, 0); b.dup_4s(31, 0)
        for t, wx, wy in ((20, 28, 29), (21, 24, 29), (26, 28, 25), (27, 24, 25)):
            b.vmul_4s(22, wx, wy); b.vand(2, t, 17); b.vmla_4s(30, 2, 22); b.vushr_4s(2, t, 8); b.vand(2, 2, 17); b.vmla_4s(31, 2, 22)
        b.vushr_4s(30, 30, 8); b.vand(30, 30, 17); b.vbic(31, 31, 17); b.vorr(6 + q, 30, 31); b.vbit(6 + q, 8 + q, 23)
    b.ldp_q(30, 31, 16, T_I); b.add_reg(0, 5, 8, lsl=2); b.ldp_q(28, 29, 0, 0); b.add_imm(0, 0, F_HI - F_LO); b.ldp_q(26, 27, 0, 0); tbl2(2, 28, 30); tbl2(3, 28, 31); tbl2(4, 26, 30); tbl2(5, 26, 31)
    blend()
    b.add_imm(0, SP, FR(F_V)); b.ldp_q(20, 21, 0, 0); b.movz(0, 16, w=True); b.dup_8h(22, 0)
    for v in (20, 21): speed(v, v); uqsub(v, v, 22); qshl10(v, v)                                                                                             # 0 at 1 small pixel per frame, 1 at 3
    b.vzip1_4s(24, 20, 20); b.vzip2_4s(25, 20, 20); b.vzip1_4s(26, 21, 21); b.vzip2_4s(27, 21, 21)
    for k in range(4): b.vsub_8h(20 + k, 10 + k, 16 + k); qdmulh(20 + k, 20 + k, 24 + k); b.vadd_8h(16 + k, 16 + k, 20 + k)
    finish("g"); b.b("up_nx")

    b.label("up_fast"); lerp_line(F_T)
    for k in range(4): srshr7(16 + k, 20 + k)
    qxtun(8, 16); qxtun2(8, 17); qxtun(9, 18); qxtun2(9, 19); finish("f"); b.b("up_nx")

    b.label("up_tile_done"); e["item_done"](); b.b("up_next")
    b.label("up_done"); b.add_imm(31, 31, FRAME + 16)
    b.ldp_post(26, 28, 31, 16); b.ldp_post(24, 25, 31, 16); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()
    b.align(16); b.label("up_pool"); b.data(struct.pack("<8I", 0, 16, 32, 48, *([0x00FF00FF] * 4)), "upscaler constants")
