#!/usr/bin/env python3
"""
First person: motion blur in blocks of 16 pixels (AArch64 machine code, Oryon).

Neighbouring pixels nearly always move alike, so one offset per tap serves the whole block and a tap is two LDP Q. Where they do not (silhouettes), the block is
walked in groups: take the motion of the first pixel that is left, blur the block with it, keep the pixels that move like it, repeat. Two surfaces need two rounds;
nothing falls back to single pixels. Still pixels next to something fast form a group of their own and collect what passes over them.
The viewmodel must not smear into the room or the other way round. That test needs the depth of every tap, so phase 4 notes per tile whether anything is closer than 1 m.
"""


def emit_near(b, e):
    """End of a phase 4 tile (x25 = tile, x21 = its triangle ids, 16 KiB behind its 1/z): OFF_TILE_NEAR[tile] = something closer than 1 m."""
    b.sub_imm(1, 21, 4, shift12=1); b.movz(2, 128, w=True); b.emit(0x6F00E400, "movi v0.2d, #0"); b.vorr(1, 0, 0); b.vorr(2, 0, 0); b.vorr(3, 0, 0)
    b.label("p4_near_l"); b.ldp_q(4, 5, 1, 0); b.ldp_q(6, 7, 1, 32); b.ldp_q(16, 17, 1, 64); b.ldp_q(18, 19, 1, 96); b.add_imm(1, 1, 128)       # half a row a round
    for d, s in ((0, 4), (1, 5), (2, 6), (3, 7), (0, 16), (1, 17), (2, 18), (3, 19)): b.vfmax(d, d, s)
    b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p4_near_l", w=True)
    b.vfmax(0, 0, 1); b.vfmax(2, 2, 3); b.vfmax(0, 0, 2); b.fmaxv_4s(0, 0); b.fmov_w_s(0, 0); b.mov_imm32(1, 0x3F7D70A4); b.cmp_reg(0, 1, w=True); b.movz(0, 1, w=True); b.csel(0, 0, 31, 8, w=True)
    b.mov_imm64(1, e["OFF_TILE_NEAR"]); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=2); b.str_u(0, 1, 0, w=True)


def emit_blur(b, e, TAPS, P_N, P_REC, P_PAD):
    """At p6_moving_tile: w25 = packed top motion of the 3x3 tiles, w29 = |x| + |y| of it, w24 = shutter scale Q8, x22 = depth."""
    K = e["K"]; st_ldr = e["st_ldr"]; u = b.emit; v3 = b._v3
    clamp0 = lambda r: u(0x0AA07C00 | r << 16 | r << 5 | r, f"bic w{r}, w{r}, w{r}, asr #31"); movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0")
    absh = lambda d, n: u(0x4E60B800 | n << 5 | d, f"abs v{d}.8h, v{n}.8h"); ceqz = lambda d, n: u(0x4EA09800 | n << 5 | d, f"cmeq v{d}.4s, v{n}.4s, #0")
    uaddlp = lambda d, n: u(0x6E602800 | n << 5 | d, f"uaddlp v{d}.4s, v{n}.8h"); usra = b.vusra_8h_8
    cmhih = lambda d, n, m: v3(0x6E603400, "cmhi.8h", d, n, m); uzp1h = lambda d, n, m: v3(0x4E401800, "uzp1.8h", d, n, m); uzp1b = lambda d, n, m: v3(0x4E001800, "uzp1.16b", d, n, m)
    mulh = lambda d, n, m: v3(0x6E60B400, "sqrdmulh.8h", d, n, m); trn1b = lambda d, n, m: v3(0x4E002800, "trn1.16b", d, n, m)
    b.cbz(22, "p6_mt_old"); b.cmp_imm(11, 16, w=True); b.bcc("lo", "p6_mt_old")
    b.mul(0, 29, 24, w=True); b.lsr_imm(0, 0, 12, w=True); b.cbz(0, "p6_static_tile", w=True)                          # not one tap leaves its pixel
    # ---- is anything of the 3x3 tiles close?
    st_ldr(0, e["ST_TILES_X"], w=True); st_ldr(1, e["ST_TILES_Y"], w=True); b.lsr_imm(2, 26, 6, w=True); b.lsr_imm(3, 28, 6, w=True); b.mov_imm64(4, e["OFF_TILE_NEAR"]); b.add_reg(4, 19, 4); b.movz(23, 0)
    b.sub_imm(5, 3, 1, w=True); clamp0(5); b.add_imm(3, 3, 1, w=True); b.cmp_reg(3, 1, w=True); b.csel(3, 3, 1, 3, w=True)
    b.label("p6m_ny"); b.sub_imm(6, 2, 1, w=True); clamp0(6)
    b.label("p6m_nx"); b.madd(8, 5, 0, 6, w=True); b.add_reg(8, 4, 8, lsl=2); b.ldr_u(8, 8, 0, w=True); b.orr_reg(23, 23, 8)
    b.add_imm(6, 6, 1, w=True); b.add_imm(8, 2, 1, w=True); b.cmp_reg(6, 8, w=True); b.bcc("hi", "p6m_nxd"); b.cmp_reg(6, 0, w=True); b.bcc("lo", "p6m_nx"); b.label("p6m_nxd")
    b.add_imm(5, 5, 1, w=True); b.cmp_reg(5, 3, w=True); b.bcc("ls", "p6m_nyc"); b.b("p6m_nyd"); b.label("p6m_nyc"); b.cmp_reg(5, 1, w=True); b.bcc("lo", "p6m_ny"); b.label("p6m_nyd")
    b.cmp_imm(23, 0); b.csel(23, 22, 31, 1)                                  # x23 = depth, or 0: nothing to keep apart

    def span(src, x, y, t):
        """w x, w y = packed motion w src on the screen while the shutter is open, 12.4, at most 24 px"""
        b.sxth(x, src); b.asr_imm16(y, src)
        for r in (x, y):
            b.mul(r, r, 24, w=True); b.asr_imm(r, r, 8); b.movz(t, 384, w=True); b.cmp_reg(r, t, w=True); b.csel(r, t, r, 12, w=True); b.sub_reg(t, 31, t, w=True); b.cmp_reg(r, t, w=True); b.csel(r, t, r, 11, w=True)

    def density(x, y, k, rec, t0, t1, small):
        """taps -k .. k: 9, for faster motion 17 or 25; x, y become the step between taps, Q16; rec = 2^15 / taps"""
        for t, v in ((t0, x), (t1, y)): b.cmp_imm(v, 0, w=True); b.sub_reg(t, 31, v, w=True); b.csel(t, v, t, 10, w=True)
        b.cmp_reg(t0, t1, w=True); b.csel(t0, t0, t1, 12, w=True)
        if small: b.cmp_imm(t0, 16, w=True); b.bcc("lo", small)
        b.movz(k, 4, w=True); b.movz(t1, 512, w=True); b.movz(rec, 3641, w=True)
        for kk, m, rr, lim in ((8, 256, 1928, 128), (12, 171, 1311, 256)):
            b.cmp_imm(t0, lim, w=True)
            for r, val in ((k, kk), (t1, m), (rec, rr)): b.movz(4, val, w=True); b.csel(r, 4, r, 12, w=True)
        b.mul(x, x, t1, w=True); b.mul(y, y, t1, w=True)

    # ---- taps for still pixels: offset and the motion a tap must have to reach us
    span(25, 0, 1, 2); density(0, 1, 2, 3, 5, 6, None); b.str_u(3, 31, P_REC, w=True); b.lsl_imm(4, 2, 1, w=True); b.add_imm(4, 4, 1, w=True); b.str_u(4, 31, P_N, w=True)
    b.sub_reg(3, 31, 2, w=True); b.add_imm(4, 31, TAPS); b.sub_imm(8, 24, 1, w=True)
    b.label("p6m_t"); b.cbz(3, "p6m_tn", w=True)
    for r, s, o in ((5, 0, 0), (6, 1, 4)): b.mul(r, s, 3, w=True); b.add_imm(r, r, 8, shift12=1, w=True); b.asr_imm16(r, r); b.str_u(r, 4, o, w=True)
    for r in (5, 6): b.cmp_imm(r, 0, w=True); b.sub_reg(17, 31, r, w=True); b.csel(r, r, 17, 10, w=True)
    b.add_reg(5, 5, 6, w=True); b.sub_imm(5, 5, 1, w=True); clamp0(5); b.lsl_imm(5, 5, 13, w=True); b.add_reg(5, 5, 8, w=True); b.udiv(5, 5, 24, w=True); b.cmp_imm(5, 1, w=True); b.movz(6, 1, w=True); b.csel(5, 5, 6, 2, w=True)
    b.str_u(5, 4, 8, w=True); b.add_imm(4, 4, 12)
    b.label("p6m_tn"); b.add_imm(3, 3, 1, w=True); b.cmp_reg(3, 2, w=True); b.bcc("le", "p6m_t"); b.str_u(31, 4, 8, w=True)
    b.adr(17, "p4q_pool"); K(28, 1.0); b.sub_imm(14, 14, 16, w=True); b.sub_imm(15, 15, 1, w=True); st_ldr(30, e["ST_TAA_ON"], w=True)      # w14, w15 = last block column, last row
    if not e["IS_N1X"]:                                                     # the first four rows of picture and motion
        b.mul(5, 28, 13); b.add_reg(5, 5, 26, lsl=2)
        for r in (20, 21):
            b.add_reg(1, r, 5)
            for _ in range(4): [b.prfm_imm(1, 64 * i, 0) for i in range(4)]; b.add_reg(1, 1, 13)
    b.movz(7, 0, w=True)
    def dst_addr():
        if e.get("NO_X18", e["IS_N1X"]): st_ldr(0, e["ST_FB_PTR"]); b.add_reg(0, 0, 5)
        else: b.add_reg(0, 18, 5)

    # ---- rows, blocks
    b.label("p6m_y"); b.add_reg(8, 28, 7, w=True); b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2); b.movz(9, 0, w=True)
    b.label("p6m_b"); b.add_reg(6, 26, 9, w=True); b.add_reg(5, 16, 9, lsl=2)
    b.add_reg(0, 20, 5)
    if not e["IS_N1X"]:                                                     # a tile has four lines per row and the next row is on another page: the hardware does not see it coming
        for r in (20, 21): b.add_reg(1, r, 5); b.add_reg(1, 1, 13, lsl=2); b.prfm_imm(1, 0, 0)
    b.ldp_q(16, 17, 0, 0); b.ldp_q(18, 19, 0, 32); (b.cbnz(30, "p6m_c", w=True) if e["IS_N1X"] else b.tbnz(30, 0, "p6m_c")); dst_addr(); b.stp_q(16, 17, 0, 0); b.stp_q(18, 19, 0, 32); b.label("p6m_c")
    b.cbz(23, "p6m_nn"); b.add_reg(0, 23, 5); b.ldp_q(20, 21, 0, 0); b.ldp_q(22, 23, 0, 32); [b.vfcmgt(20 + k, 28, 20 + k) for k in range(4)]; b.label("p6m_nn")      # v20..23 = viewmodel
    b.movn(29, 0); b.movz(10, 7)

    def address():
        """x1 = byte offset of the block at (w0, w1) from here, kept inside the picture; w4 = by how many columns that has moved it"""
        for r, o, lim in ((0, 6, 14), (1, 8, 15)):
            b.add_reg(r, r, o, w=True)
            if r == 0: b.mov(4, 0, w=True)
            clamp0(r); b.cmp_reg(r, lim, w=True); b.csel(r, lim, r, 12, w=True)
        b.sub_reg(4, 4, 0, w=True)
        b.mul(1, 1, 13); b.add_reg(1, 1, 0, lsl=2)

    def border(tag):
        """x0 = a block that address() has pushed back into the picture: every pixel has to stop at the border by itself, so read it from a copy whose ends go on. Clobbers v12"""
        b.cbz(4, f"p6m_in{tag}", w=True)
        for k in range(4): b.ldr_q(12, 0, 16 * k); b.str_q(12, 31, P_PAD + 64 + 16 * k)
        for src, dst in ((0, 0), (60, 128)):
            b.ldr_s(12, 0, src); b.dup_4s_el(12, 12, 0)
            for k in range(4): b.str_q(12, 31, P_PAD + dst + 16 * k)
        b.add_imm(0, 31, P_PAD + 64); u(0x8B20C800 | 4 << 16, "add x0, x0, w4, sxtw #2"); b.label(f"p6m_in{tag}")

    def finish(n_left):
        """average, then the pixels of the group go into the picture"""
        for k in range(4):
            b.vshl_8h_8(12, 4 + k); b.vsub_8h(k, k, 12)
            if n_left: cnt = n_left[k]; b.vsub_8h(cnt, 31, cnt); b.vand(12, 16 + k, 30); b.vmla_8h(k, 12, cnt); b.vushr_8h_8(12, 16 + k); b.vmla_8h(4 + k, 12, cnt)
            mulh(k, k, 29); mulh(4 + k, 4 + k, 29); trn1b(k, k, 4 + k)
        dst_addr()
        if not n_left and not e["IS_N1X"]:                                  # nothing of the old picture stays: do not read it
            b.tbz(30, 1, "p6m_part"); b.stp_q(0, 1, 0, 0); b.stp_q(2, 3, 0, 32); b.b("p6m_next"); b.label("p6m_part")
        b.ldp_q(8, 9, 0, 0); b.ldp_q(10, 11, 0, 32); [b.vbit(8 + k, k, 24 + k) for k in range(4)]; b.stp_q(8, 9, 0, 0); b.stp_q(10, 11, 0, 32)

    def done():
        uzp1h(12, 24, 25); uzp1h(13, 26, 27); uzp1b(12, 12, 13); u(0x0F0C8400 | 12 << 5 | 12, "shrn v12.8b, v12.8h, #4"); b.fmov_x_d(0, 12); u(0x8A200000 | 29 << 5 | 29, "bic x29, x29, x0")

    b.label("p6m_g"); b.add_reg(0, 21, 5); b.ldp_q(24, 25, 0, 0); b.ldp_q(26, 27, 0, 32); b.add_reg(1, 0, 10, lsl=2); b.ldr_u(1, 1, 0, w=True); b.cbz(1, "p6m_still", w=True)
    b.sxth(2, 1); b.asr_imm16(3, 1); [(b.cmp_imm(r, 0, w=True), b.sub_reg(t, 31, r, w=True), b.csel(t, r, t, 10, w=True)) for t, r in ((0, 2), (4, 3))]
    b.cmp_reg(0, 4, w=True); b.csel(0, 0, 4, 12, w=True); b.lsr_imm(0, 0, 4, w=True); b.cmp_imm(0, 3, w=True); b.movz(4, 3, w=True); b.csel(0, 0, 4, 12, w=True); b.dup_8h(13, 0); b.dup_4s(12, 1)
    for k in range(24, 28): b.vcmtst_4s(14, k, k); b.vsub_8h(15, k, 12); absh(15, 15); cmhih(15, 15, 13); ceqz(15, 15); b.vand(k, 14, 15)      # moves like the chosen pixel
    done()
    if not e["IS_N1X"]: u(0xB100041F, "cmn x0, #1"); b.movz(0, 1, w=True); b.csel(0, 0, 31, 0, w=True); u(0x331F0000 | 0 << 10 | 0 << 5 | 30, "bfi w30, w0, #1, #1")      # bit 1: all 16 pixels move alike
    span(1, 25, 17, 4);
    density(25, 17, 10, 2, 0, 1, "p6m_next"); b.dup_8h(29, 2)
    b.sub_reg(4, 31, 10, w=True); b.mul(2, 25, 4, w=True); b.mul(3, 17, 4, w=True); b.add_imm(2, 2, 8, shift12=1, w=True); b.add_imm(3, 3, 8, shift12=1, w=True); b.lsl_imm(10, 10, 1, w=True); b.add_imm(10, 10, 1, w=True)
    for k in range(8): movi0(k)
    b.cbz(23, "p6m_a0")
    for near in (1, 0):
        b.label(f"p6m_a{near}"); b.asr_imm16(0, 2); b.asr_imm16(1, 3); b.add_reg(2, 2, 25, w=True); b.add_reg(3, 3, 17, w=True); address()
        b.add_reg(0, 20, 1); border(f"c{near}"); b.ldp_q(8, 9, 0, 0); b.ldp_q(10, 11, 0, 32)
        if near:
            b.add_reg(0, 23, 1); border("d"); b.ldp_q(12, 13, 0, 0); b.ldp_q(14, 15, 0, 32)
            for k in range(4): b.vfcmgt(12 + k, 28, 12 + k); b.veor(12 + k, 12 + k, 20 + k); b.vbit(8 + k, 16 + k, 12 + k)                  # across the edge of the viewmodel: our own colour
        for k in range(4): b.vadd_8h(k, k, 8 + k); usra(4 + k, 8 + k)
        b.sub_imm(10, 10, 1, w=True); b.cbnz(10, f"p6m_a{near}", w=True)
        if near: b.b("p6m_af")
    b.label("p6m_af"); finish(None)
    b.label("p6m_next"); b.cbz(29, "p6m_bn"); u(0xDAC00000 | 29 << 5 | 10, "rbit x10, x29"); u(0xDAC01000 | 10 << 5 | 10, "clz x10, x10"); b.lsr_imm(10, 10, 2); b.b("p6m_g")
    b.label("p6m_bn"); b.add_imm(9, 9, 16, w=True); b.cmp_reg(9, 11, w=True); b.bcc("hs", "p6m_yn"); b.sub_imm(0, 11, 16, w=True); b.cmp_reg(9, 0, w=True); b.csel(9, 0, 9, 8, w=True); b.b("p6m_b")
    b.label("p6m_yn"); b.add_imm(7, 7, 1, w=True); b.cmp_reg(7, 12, w=True); b.bcc("lo", "p6m_y"); b.add_imm(14, 14, 16, w=True); b.add_imm(15, 15, 1, w=True); b.b("p6_mv_bloom")
    # ---- still pixels: what passes over them
    b.label("p6m_still"); [ceqz(k, k) for k in range(24, 28)]; done()
    b.cbz(23, "p6m_s0"); [b.vbic(24 + k, 24 + k, 20 + k) for k in range(4)]; b.vorr(12, 24, 25); b.vorr(13, 26, 27); b.vorr(12, 12, 13); b.umaxv_4s(12, 12); b.fmov_w_s(0, 12); b.cbz(0, "p6m_next", w=True); b.label("p6m_s0")
    CNT = (13, 14, 15, 30); b.add_imm(10, 31, TAPS)
    for k in (*range(8), *CNT): movi0(k)
    b.label("p6m_sl"); b.ldr_u(2, 10, 8, w=True); b.cbz(2, "p6m_se", w=True); b.ldr_u(0, 10, 0, w=True); b.ldr_u(1, 10, 4, w=True); b.add_imm(10, 10, 12); address(); b.dup_4s(31, 2)
    b.add_reg(0, 21, 1); border("v"); b.ldp_q(8, 9, 0, 0); b.ldp_q(10, 11, 0, 32)
    for k in range(8, 12): absh(k, k); uaddlp(k, k); b.vcmhs_4s(k, k, 31)
    b.vorr(12, 8, 9); b.vorr(31, 10, 11); b.vorr(12, 12, 31); b.umaxv_4s(12, 12); b.fmov_w_s(0, 12); b.cbz(0, "p6m_sl", w=True)
    b.cbz(23, "p6m_sn"); b.add_reg(0, 23, 1); border("e"); [(b.ldr_q(12, 0, 16 * k), b.vfcmgt(12, 28, 12), b.vbic(8 + k, 8 + k, 12)) for k in range(4)]; b.label("p6m_sn")
    b.add_reg(0, 20, 1); border("f")
    for k in range(4): b.ldr_q(12, 0, 16 * k); b.vand(12, 12, 8 + k); b.vadd_8h(k, k, 12); usra(4 + k, 12); b.vsub_8h(CNT[k], CNT[k], 8 + k)
    b.b("p6m_sl")
    b.label("p6m_se"); b.ldr_u(0, 31, P_N, w=True); b.dup_8h(31, 0); b.ldr_u(0, 31, P_REC, w=True); b.dup_8h(29, 0)
    # the counts live in v13..15 and v30: move the last one so that v30 can hold the byte mask
    b.vorr(11, 30, 30); u(0x6F00E400 | 0x55 >> 5 << 16 | (0x55 & 31) << 5 | 30, "movi v30.2d, #0x00ff00ff00ff00ff")
    finish((13, 14, 15, 11)); b.b("p6m_next")
    b.label("p6_mt_old")
