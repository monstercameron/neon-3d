#!/usr/bin/env python3
"""
First person and showroom: a triangle that covers its part of a tile completely, or not at all (AArch64 machine code, Oryon).

1. The loop of the visibility buffer works out three edges for every four pixels. Behind the walls and the floor of a room most of that is wasted: the part of the tile
lies wholly inside the triangle, or a long thin box around it holds nothing of it here. Both show at the corners. Inside only the depth is left to compare, eight pixels
at a time; the depths are summed up in the same order as in the loop with edges, so every bit stays the same.
2. Of the boxes that are partly covered, the large ones are walked in bands of eight rows, and each band only between the outermost columns that its edges allow: in a
hall full of slanted walls six of ten groups had nothing in them.
"""
SMALL = 24                                                                 # width + height from which on the test pays
BAND_MIN = 64                                                              # groups of four pixels in the box from which on bands pay
EPS = 2.0 ** -16                                                           # up to 80 sums, each off by 2^-24


def emit_corners(b, e):
    """w5..w8 = box in the tile, v0..v2, v25..v27 = steps to the right and down, v19..v21 = edges at its corner, v14.. = depth plane. Clobbers w0..w3, w9, x15..x17, v3..v13, v31"""
    b.sub_reg(0, 6, 5, w=True); b.sub_reg(1, 8, 7, w=True); b.add_reg(2, 0, 1, w=True); b.cmp_imm(2, SMALL, w=True); b.bcc("lo", "p4r_no"); b.movz(2, 3, w=True); b.orr_reg(0, 0, 2, w=True)
    b.vzip1_4s(8, 19, 20); b.dup_4s_el(9, 21, 0); b.vtrn1_2d(8, 8, 9); b.vzip1_4s(9, 0, 1); b.vtrn1_2d(9, 9, 2); b.vzip1_4s(10, 25, 26); b.vtrn1_2d(10, 10, 27)
    b.scvtf_s_w(3, 0); b.scvtf_s_w(4, 1); b.vfmul_el(9, 9, 3, 0); b.vfmul_el(10, 10, 4, 0); b.movz(2, 0, w=True); b.dup_4s(11, 2)
    b.vfmin(3, 9, 11); b.vfmin(4, 10, 11); b.vfadd(12, 8, 3); b.vfadd(12, 12, 4); b.vfmax(3, 9, 11); b.vfmax(4, 10, 11); b.vfadd(13, 8, 3); b.vfadd(13, 13, 4)       # smallest and largest value of every edge
    b.vfabs(31, 8); b.vfabs(9, 9); b.vfabs(10, 10); b.vfadd(31, 31, 9); b.vfadd(31, 31, 10); b.load_f32(3, EPS, tmp_w=2); b.vfmul_el(31, 31, 3, 0)      # v31 = what the sums may be off by
    b.vfadd(13, 13, 31); b.vfsub(12, 12, 31); b.fminv_4s(13, 13); b.fminv_4s(12, 12); b.fcmp_zero(13); b.bcc("mi", "p4_vtnext"); b.fcmp_zero(12); b.bcc("le", "p4r_part")
    # ---- covered: w0 + 1 pixels in w1 + 1 rows
    b.lsl_imm(4, 7, 8); b.add_reg(3, 4, 5, lsl=2); b.lsr_imm(0, 0, 2, w=True); b.add_imm(0, 0, 1, w=True); b.lsr_imm(2, 0, 1, w=True)                                   # w0 = groups of four, w2 = pairs of them
    b.label("p4r_y"); b.add_reg(16, 20, 3); b.add_reg(17, 21, 3); b.vorr(4, 17, 17); b.mov(9, 2, w=True); b.cbz(9, "p4r_1", w=True)
    b.label("p4r_x"); b.vfadd(8, 4, 18); b.ldp_q(5, 6, 16, 0); b.ldp_q(7, 9, 17, 0); b.vfcmgt(10, 4, 5); b.vfcmgt(11, 8, 6)
    b.vbit(5, 4, 10); b.vbit(6, 8, 11); b.vbit(7, 28, 10); b.vbit(9, 28, 11); b.stp_q(5, 6, 16, 0); b.stp_q(7, 9, 17, 0)
    b.vfadd(4, 8, 18); b.add_imm(16, 16, 32); b.add_imm(17, 17, 32); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "p4r_x", w=True)
    b.label("p4r_1"); b.tbz(0, 0, "p4r_ny"); b.ldr_q(5, 16, 0); b.ldr_q(7, 17, 0); b.vfcmgt(10, 4, 5); b.vbit(5, 4, 10); b.vbit(7, 28, 10); b.str_q(5, 16, 0); b.str_q(7, 17, 0)
    b.label("p4r_ny"); b.vfadd(17, 17, 30); b.add_imm(3, 3, 256); b.sub_imm(1, 1, 1, w=True, s=True); b.bcc("pl", "p4r_y"); b.b("p4_vtnext")
    # ---- partly covered, large: v8 = largest value of the edges in the band at column 0, v9 = -1/4 / step to the right: their product is the group where an edge is crossed
    b.label("p4r_part"); b.lsr_imm(2, 0, 2, w=True); b.add_imm(3, 1, 1, w=True); b.madd(9, 2, 3, 3); b.cmp_imm(9, BAND_MIN, w=True); b.bcc("lo", "p4r_no"); e["st_ldr"](9, e["ST_FPS_ON"], w=True); b.cbz(9, "p4r_no", w=True)
    b.vzip1_4s(9, 0, 1); b.vtrn1_2d(9, 9, 2); b.vzip1_4s(10, 25, 26); b.vtrn1_2d(10, 10, 27); b.vfcmgt_z(11, 9); b.vfcmlt_z(12, 9)
    b.load_f32(3, 7.0, tmp_w=9); b.vfmul_el(4, 10, 3, 0); b.movz(1, 0, w=True); b.dup_4s(5, 1); b.vfmax(4, 4, 5); b.vfadd(8, 8, 31); b.vfadd(8, 8, 4)
    b.load_f32(3, -0.25, tmp_w=9); b.dup_4s_s(3, 3); b.vfdiv(9, 3, 9); b.load_f32(3, 8.0, tmp_w=9); b.vfmul_el(10, 10, 3, 0); b.load_f32(13, 16.0, tmp_w=9); b.dup_4s_s(13, 13)
    b.lsl_imm(4, 7, 8); b.add_reg(15, 4, 5, lsl=2); b.add_reg(15, 20, 15)    # x15 = first group of the row, w1 = its column, w2 = last column, w3 = rows left
    b.label("p4b_band"); b.vfmul(6, 8, 9); b.vfadd(8, 8, 10); b.vand(5, 6, 11); b.vbif(6, 13, 12); b.fmaxv_4s(5, 5); b.fminv_4s(6, 6); b.fcvtzs_w_s(0, 5); b.fcvtzs_w_s(9, 6)
    b.cmp_reg(9, 2, w=True); b.csel(9, 9, 2, 11, w=True); b.movz(16, 8, w=True); b.cmp_reg(3, 16, w=True); b.csel(17, 3, 16, 3, w=True); b.sub_reg(3, 3, 17, w=True)       # w17 = rows of the band
    b.sub_reg(9, 9, 0, w=True, s=True); b.bcc("lt", "p4b_none"); b.add_imm(4, 9, 1, w=True); b.sub_reg(16, 0, 1, w=True); b.mov(1, 0, w=True)
    b.scvtf_s_w(3, 16); b.emit(0x93407C00 | 16 << 5 | 16, "sxtw x16, w16"); b.add_reg(15, 15, 16, lsl=4)
    for v, d in ((19, 22), (20, 23), (21, 24), (17, 18)): b.vfmla_el(v, d, 3, 0)
    b.label("p4b_y"); b.vorr(0, 19, 19); b.vorr(1, 20, 20); b.vorr(2, 21, 21); b.vorr(4, 17, 17); b.mov(16, 15); b.mov(9, 4, w=True)
    b.label("p4b_x"); emit_group(b); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "p4b_x", w=True)
    for v, d in ((19, 25), (20, 26), (21, 27), (17, 30)): b.vfadd(v, v, d)
    b.add_imm(15, 15, 256); b.sub_imm(17, 17, 1, w=True); b.cbnz(17, "p4b_y", w=True); b.cbnz(3, "p4b_band", w=True); b.b("p4_vtnext")
    b.label("p4b_none"); b.cbz(3, "p4_vtnext", w=True); b.scvtf_s_w(3, 17); b.add_reg(15, 15, 17, lsl=8)
    for v, d in ((19, 25), (20, 26), (21, 27), (17, 30)): b.vfmla_el(v, d, 3, 0)
    b.b("p4b_band")
    b.label("p4r_no")


def emit_group(b):
    """four pixels at x16 (depth, 16 KiB further on the triangle), then on to the next"""
    b.vorr(3, 0, 1); b.vorr(3, 3, 2); b.vcmge_z_4s(3, 3); b.ldr_q(5, 16, 0); b.ldr_q(7, 16, 0x4000); b.vfcmgt(6, 4, 5); b.vand(3, 3, 6); b.vbit(5, 4, 3); b.vbit(7, 28, 3); b.str_q(5, 16, 0); b.str_q(7, 16, 0x4000)
    b.add_imm(16, 16, 16); b.vfadd(0, 0, 22); b.vfadd(1, 1, 23); b.vfadd(2, 2, 24); b.vfadd(4, 4, 18)
