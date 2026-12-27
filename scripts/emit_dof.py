#!/usr/bin/env python3
"""
First person: depth of field while aiming (AArch64 machine code, Oryon). Everything in FP16, eight pixels wide.

Everything from the front sight outwards is judged against the focus distance (a slight falloff), the rear sight and hands get a few pixels of blur that also
spills over their silhouette: a tap counts when the circle of confusion of whichever surface is in front reaches across to this pixel.
A pixel looks at 14 others. What it needs of them (circle of confusion, depth, squared colours) is worked out once per strip of a tile and kept in planes on the
stack, so a tap is five loads and nine operations. A strip has as many rows as fit into 40 with the taps' reach above and below it.
Squares are c * c / 64: 15 of them stay below what FP16 can hold, and 1 / 64 is far above what it flushes to zero.
"""
import emit_air as AIR
N, PAD_X, ROWS = 14, 16, 40                                                # taps, columns on either side of the tile, rows of the planes
P = (64 + 2 * PAD_X) * 2; ROW = 5 * P; TAP = 32                              # bytes of a row of one plane; planes: circle, depth, R, G, B
PLANES = N * TAP; FRAME = PLANES + ROWS * ROW


def emit_tile(b, e):
    """at p8f_tile: w26, w28 = corner of the tile, w25, w12 = its end, x20 = colours, x21 = depth, x18 = target, x13 = stride, w14, w15 = size of the picture. Leaves x12..x15, x18..x28 alone"""
    u, v3, st_ldr, st_ldr_s, VM = b.emit, b._v3, e["st_ldr"], e["st_ldr_s"], e["VM_SLICE"]; F = AIR.fp16(b); KW, KH = AIR.pool16(b, e)
    add, sub, mul, mla, fmax, fmin, recps, rsqrts, recpe, rsqrte, fabs, cmgt = (F[n] for n in "add sub mul mla fmax fmin recps rsqrts recpe rsqrte fabs cmgt".split())
    movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0"); cvtn2 = lambda d, n: u(0x4E216800 | n << 5 | d, f"fcvtn2 v{d}.8h, v{n}.4s")
    ucvtf3 = lambda d, n: u(0x6F1DE400 | n << 5 | d, f"ucvtf v{d}.8h, v{n}.8h, #3"); cvtzu3 = lambda d, n: u(0x6F1DFC00 | n << 5 | d, f"fcvtzu v{d}.8h, v{n}.8h, #3")
    def half(d, s): u(0x1E23C000 | s << 5 | d, f"fcvt h{d}, s{s}"); u(0x4E020400 | d << 5 | d, f"dup v{d}.8h, v{d}.h[0]")

    b.adr(17, "p4q_pool"); b.mov_imm32(0, FRAME); u(0xCB2063FF, "sub sp, sp, x0")
    st_ldr_s(0, e["ST_DOF_LUA"]); b.scvtf_s_w(1, 15); b.fmul(0, 0, 1); b.load_f32(1, 1.0 / 720.0, tmp_w=0); b.fmul(0, 0, 1)      # s0 = amount * height / 720
    b.load_f32(1, 3.3, tmp_w=0); b.fmul(1, 1, 0); b.load_f32(2, 12.0, tmp_w=0); b.fmin(1, 1, 2)                                  # s1 = blur of the hands in pixels = reach of the taps
    b.load_f32(2, 1.7, tmp_w=0); b.fmul(2, 2, 0); b.fmov_s_s(20, 1); half(20, 20); half(21, 2); st_ldr_s(22, e["ST_DOF_FOCUS"]); half(22, 22)   # v21 = limit in the world, v22 = focus
    # ---- taps: offset in the planes, 1 - distance
    b.adr(1, "dof_fps_taps"); b.movz(2, N, w=True); b.add_imm(3, 31, 0); b.movz(9, 0, w=True); b.load_f32(5, 1.0, tmp_w=0); b.movz(16, ROW, w=True)
    b.label("dof_pre")
    b.ldr_s(2, 1, 0); b.fmul(2, 2, 1); b.fcvtas_w_s(4, 2); b.ldr_s(3, 1, 4); b.fmul(3, 3, 1); b.fcvtas_w_s(5, 3); b.sxtw(4, 4); b.sxtw(5, 5)
    b.scvtf_s_w(2, 4); b.scvtf_s_w(3, 5); b.fmul(2, 2, 2); b.fmadd(2, 3, 3, 2); b.fsqrt(2, 2); b.fsub(2, 5, 2); half(2, 2); b.str_q(2, 3, 16)
    b.mul(0, 5, 16); b.add_reg(0, 0, 4, lsl=1); b.str_u(0, 3, 0)
    b.cmp_imm(5, 0, w=True); b.sub_reg(0, 31, 5, w=True); b.csel(5, 5, 0, 10, w=True); b.cmp_reg(5, 9, w=True); b.csel(9, 5, 9, 8, w=True)          # w9 = rows they reach up and down
    b.add_imm(1, 1, 8); b.add_imm(3, 3, TAP); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "dof_pre", w=True)
    b.mov(7, 28, w=True); b.mov(11, 28, w=True); b.movz(6, 0, w=True)       # w7 = row, w11 = end of the strip, w6 = something in it is out of focus

    b.label("dof_y"); b.cmp_reg(7, 12, w=True); b.bcc("hs", "dof_done")
    b.cmp_imm(7, 12, w=True); b.bcc("lo", "dof_copy"); b.sub_imm(0, 15, 12, w=True); b.cmp_reg(7, 0, w=True); b.bcc("hs", "dof_copy")                # rim of the picture
    b.cmp_reg(7, 11, w=True); b.bcc("lo", "dof_have")
    # ==== planes of the next strip: rows w7 - w9 .. w11 + w9
    b.movz(1, ROWS, w=True); b.sub_reg(1, 1, 9, lsl=1, w=True); b.add_reg(11, 7, 1, w=True); b.cmp_reg(11, 12, w=True); b.csel(11, 12, 11, 8, w=True); b.cmp_reg(11, 0, w=True); b.csel(11, 0, 11, 8, w=True)
    b.sub_reg(2, 11, 7, w=True); b.add_reg(2, 2, 9, lsl=1, w=True)          # w2 = rows
    b.sub_reg(0, 7, 9, w=True); b.mul(0, 0, 13); b.add_reg(0, 0, 26, lsl=2); b.sub_imm(0, 0, 4 * PAD_X); b.add_reg(3, 21, 0); b.add_reg(4, 20, 0)      # x3, x4 = depth, colours
    b.add_imm(5, 31, PLANES)
    KH(16, 0.80 * VM); KH(17, 1.9 / VM); KH(18, 1.25); KH(19, 1.0); KH(23, 0.94 * VM); movi0(24); u(0x6F07E7E0 | 25, "movi v25.2d, #-1"); b.vushr_8h_8(25, 25)
    movi0(26); KH(27, 999.0)                                               # largest circle, nearest depth
    b.label("dof_py"); b.movz(8, 12, w=True)
    b.label("dof_px")
    b.add_reg(0, 3, 13, lsl=2); b.prfm_imm(0, 0, 0); b.add_reg(0, 4, 13, lsl=2); b.prfm_imm(0, 0, 0)
    b.ldp_q_post(0, 1, 3, 32); b.ldp_q_post(2, 3, 4, 32); b.vfcvtn_4h(0, 0); cvtn2(0, 1)
    sub(1, 16, 0); mul(1, 1, 17); fmin(1, 1, 19); fmax(1, 1, 24); mul(1, 1, 20)                                                                  # hands and rear sight
    sub(4, 0, 22); fabs(4, 4); recpe(5, 0); mul(4, 4, 5); mul(4, 4, 18); fmin(4, 4, 19); mul(4, 4, 21); cmgt(5, 0, 23); b.vbit(1, 4, 5)          # the world
    fmax(26, 26, 1); fmin(27, 27, 0)
    v3(0x4E001800, "uzp1.16b", 4, 2, 3); v3(0x4E005800, "uzp2.16b", 5, 2, 3); b.vand(6, 4, 25); b.vushr_8h_8(4, 4); b.vand(5, 5, 25)                # v4 v5 v6 = R G B
    for c in (4, 5, 6): ucvtf3(c, c); mul(c, c, c)
    for i, r in enumerate((1, 0, 4, 5, 6)): b.str_q(r, 5, i * P)
    b.add_imm(5, 5, 16); b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "dof_px", w=True)
    for r in (3, 4): b.add_reg(r, r, 13); b.sub_imm(r, r, 4 * P // 2)
    b.add_imm(5, 5, ROW - P); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "dof_py", w=True)
    KH(0, 0.45); cmgt(0, 26, 0); cmgt(1, 16, 27); b.vorr(0, 0, 1); b.umaxv_4s(0, 0); b.fmov_w_s(6, 0)
    b.movz(0, ROW, w=True); b.mul(10, 9, 0); b.add_imm(0, 31, PLANES + 2 * PAD_X); b.add_reg(10, 10, 0)                                                 # x10 = first pixel of the row in the planes
    b.label("dof_have"); b.cbz(6, "dof_skip", w=True)
    # ==== a row
    b.mul(0, 7, 13); b.add_reg(0, 0, 26, lsl=2); b.add_reg(3, 20, 0)
    if e.get("NO_X18"): e["st_ldr"](5, e["ST_DOF_TMP"]); b.add_reg(5, 5, 0)
    else: b.add_reg(5, 18, 0)
    b.mov(4, 10); b.mov(8, 26, w=True); KH(16, 0.45); KH(17, 0.80 * VM); KH(18, -0.04); KH(19, 1.0); movi0(24)
    b.label("dof_x"); b.add_imm(0, 8, 8, w=True); b.cmp_reg(0, 25, w=True); b.bcc("hi", "dof_x4"); b.ldp_q_post(0, 1, 3, 32)
    b.cmp_imm(8, 16, w=True); b.bcc("lo", "dof_st"); b.sub_imm(0, 14, 24, w=True); b.cmp_reg(8, 0, w=True); b.bcc("hi", "dof_st")
    b.ldr_q(2, 4, 0); b.ldr_q(3, 4, P)                                     # circle, depth
    far = 25
    for i in range(N - 4, N):                                              # a blurred surface nearby? The outermost taps tell
        b.ldr_u(0, 31, i * TAP); b.add_reg(0, 0, 4); b.ldr_q(4, 0, P); fmin(far, 3 if i == N - 4 else far, 4)
    cmgt(4, 2, 16); cmgt(5, 17, far); b.vorr(4, 4, 5); v3(0x4EE08C00, "cmtst.2d", 4, 4, 4); b.umaxv_4s(5, 4); b.fmov_w_s(0, 5); b.cbz(0, "dof_st", w=True)     # v4 = four pixels each: do them
    LIM, OWN, TOT, ACC = 6, 2, 7, (28, 29, 30)                             # v20 .. v22 belong to the next strip
    add(LIM, 3, 18); mov = lambda d, s: b.vorr(d, s, s); mov(TOT, 19)
    for k, a in enumerate(ACC): b.ldr_q(a, 4, (2 + k) * P)
    for i in range(N):
        b.ldr_u(0, 31, i * TAP); b.ldr_q(23, 31, i * TAP + 16); b.add_reg(0, 0, 4); b.ldr_q(25, 0, 0); b.ldr_q(26, 0, P)
        cmgt(26, LIM, 26); b.vbif(25, OWN, 26); add(25, 25, 23); fmin(25, 25, 19); fmax(25, 25, 24); add(TOT, TOT, 25)                               # reach of the surface in front
        for k, a in enumerate(ACC): b.ldr_q(27, 0, (2 + k) * P); mla(a, 27, 25)
    recpe(25, TOT); recps(26, TOT, 25); mul(25, 25, 26); KH(23, 1 / 64); KH(27, 0.25 / 8)
    for a in ACC: mul(a, a, 25); add(a, a, 23); rsqrte(26, a); mul(3, 26, 26); rsqrts(3, 3, a); mul(26, 26, 3); mul(a, a, 26); add(a, a, 27); cvtzu3(a, a); u(0x2E214800 | a << 5 | a, f"uqxtn v{a}.8b, v{a}.8h")
    u(0x6F07E7E0 | 25, "movi v25.2d, #-1"); b.vzip1_16b(30, 30, 29); b.vzip1_16b(28, 28, 25); b.vzip1_8h(29, 30, 28); b.vzip2_8h(30, 30, 28)
    u(0x4E080400 | 4 << 5 | 5, "dup v5.2d, v4.d[0]"); u(0x4E180400 | 4 << 5 | 4, "dup v4.2d, v4.d[1]"); b.vbit(0, 29, 5); b.vbit(1, 30, 4)
    b.label("dof_st"); b.stp_q(0, 1, 5, 0); b.add_imm(5, 5, 32); b.add_imm(4, 4, 16); b.add_imm(8, 8, 8, w=True); b.b("dof_x")
    b.label("dof_x4"); b.cmp_reg(8, 25, w=True); b.bcc("hs", "dof_ny"); b.ldr_q(0, 3, 0); b.str_q(0, 5, 0); b.b("dof_ny")                              # four columns left at the right end
    # ==== rows in focus
    b.label("dof_skip"); b.label("dof_copy"); b.mul(0, 7, 13); b.add_reg(0, 0, 26, lsl=2); b.add_reg(3, 20, 0)
    if e.get("NO_X18"): e["st_ldr"](5, e["ST_DOF_TMP"]); b.add_reg(5, 5, 0)
    else: b.add_reg(5, 18, 0)
    b.mov(8, 26, w=True)
    b.label("dof_cx"); b.ldr_q(0, 3, 0); b.str_q(0, 5, 0); b.add_imm(3, 3, 16); b.add_imm(5, 5, 16); b.add_imm(8, 8, 4, w=True); b.cmp_reg(8, 25, w=True); b.bcc("lo", "dof_cx"); b.b("dof_ny")
    b.label("dof_ny"); b.movz(0, ROW, w=True); b.add_reg(10, 10, 0); b.add_imm(7, 7, 1, w=True); b.b("dof_y")
    b.label("dof_done"); b.mov_imm32(0, FRAME); u(0x8B2063FF, "add sp, sp, x0")
