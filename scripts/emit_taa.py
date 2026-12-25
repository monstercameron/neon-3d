#!/usr/bin/env python3
"""
First person, tiles with motion: temporal resolve in rows (AArch64 machine code, Oryon).

A branch the core guesses wrong costs a hundred cycles here, because the next group's chain of loads starts over. So there is one early-out per 16 pixels and none per step:
  1. a brightness plane of the tile and 13 pixels around it (u8), and the means of vertical and of horizontal neighbours;
  2. per 16 pixels: colour range of the 3x3 neighbourhood; find the edge through each pixel, walk to both of its ends (+-12) and mix in the neighbour across it by the
     coverage that implies. Walking 16 pixels one step further is one unaligned load;
  3. per 4 pixels: fetch the history where the surface was, bilinear, clamp it to the range, blend.
Frame on the stack: three planes of 128 bytes x 91 rows, then a row each of minimum, maximum and smoothed colour.
"""
import emit_half as HALF
PS, ROWS, B = 128, 91, 13                                                  # plane stride, rows, border
L0 = 13 * PS + 16; PL = PS * ROWS; H0, V0 = L0 + PL, L0 + 2 * PL             # texel (0, 0) of the three planes
MN = 3 * PL; MX, CU = MN + 256, MN + 528; ST = MN + 800; FRAME = MN + 1072                 # one pixel more on either side of CU
STEPS = (1, 2, 3, 4, 6, 8, 12)


def emit_moving(b, e, P):
    K, KI, KV, KB, KH = (e[n] for n in ("K", "KI", "KV", "KB", "KH")); v3 = b._v3
    u = lambda op, s: b.emit(op, s)
    udot = b.vudot_4s
    uqadd = lambda d, n, m: v3(0x6E200C00, "uqadd.16b", d, n, m); eor = b.veor
    cmhs = lambda d, n, m: v3(0x6E203C00, "cmhs.16b", d, n, m); sub8 = lambda d, n, m: v3(0x6E208400, "sub.16b", d, n, m); add8 = lambda d, n, m: v3(0x4E208400, "add.16b", d, n, m)
    ushr8 = lambda d, n, s: u(0x6F080400 | (8 - s) << 16 | n << 5 | d, f"ushr v{d}.16b, v{n}.16b, #{s}")
    uzp1b = lambda d, n, m: v3(0x4E001800, "uzp1.16b", d, n, m); uzp2b = lambda d, n, m: v3(0x4E005800, "uzp2.16b", d, n, m); uzp1h = lambda d, n, m: v3(0x4E401800, "uzp1.8h", d, n, m)
    ldur = lambda t, n, o: (u(0x3CC00000 | (o & 0x1FF) << 12 | n << 5 | t, f"ldur q{t}, [x{n}, #{o}]") if -256 <= o < 256 else b.ldr_q(t, n, o))
    movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0"); movb = lambda d, x: u(0x4F00E400 | (x >> 5) << 16 | (x & 31) << 5 | d, f"movi v{d}.16b, #{x}")
    rshrn = lambda d, n, hi: u((0x4F088C00 if hi else 0x0F088C00) | n << 5 | d, f"rshrn{'2' if hi else ''} v{d}, v{n}.8h, #8")
    umull = lambda d, n, m, hi: v3(0x6E20C000 if hi else 0x2E20C000, "umull2.8h" if hi else "umull.8h", d, n, m); umlal = lambda d, n, m, hi: v3(0x6E208000 if hi else 0x2E208000, "umlal2.8h" if hi else "umlal.8h", d, n, m)
    usubl = lambda d, n, m, hi: v3(0x6E202000 if hi else 0x2E202000, "usubl2.8h" if hi else "usubl.8h", d, n, m)
    tbl2 = lambda d, n, m: u(0x4E002000 | m << 16 | n << 5 | d, f"tbl v{d}.16b, {{v{n}.16b, v{n + 1}.16b}}, v{m}.16b"); udot_el = lambda d, n, m, i: u(0x6F80E000 | (i & 1) << 21 | m << 16 | (i >> 1) << 11 | n << 5 | d, f"udot v{d}.4s, v{n}.16b, v{m}.4b[{i}]")
    ldrd = lambda t, n, m: u(0xFC604800 | m << 16 | n << 5 | t, f"ldr d{t}, [x{n}, w{m}, uxtw]"); mn, mx, abd, rh, uh = b.vumin_b, b.vumax_b, b.vuabd_16b, b.vurhadd_16b, b.vuhadd_16b
    mov = lambda d, s: b.vorr(d, s, s); ins = lambda d, i, n, j: u(0x6E040400 | i << 19 | j << 13 | n << 5 | d, f"mov v{d}.s[{i}], v{n}.s[{j}]")
    e["st_ldr"](0, e["ST_FPS_ON"], w=True); b.cbz(0, "p5m_no", w=True); b.cmp_imm(11, 16, w=True); b.bcc("lo", "p5m_no"); b.movz(0, 3, w=True); b.and_reg(0, 0, 11, w=True); b.cbnz(0, "p5m_no", w=True)
    b.mov_imm32(0, FRAME); b.emit(0xCB2063FF, "sub sp, sp, x0"); b.adr(17, "p4q_pool")
    # ---- 1. brightness, rows -13 .. h + 12, columns -16 .. w + 16
    KI(30, 0x004D961D); b.add_imm(0, 31, 0); b.sub_imm(1, 28, B, w=True); b.add_imm(2, 12, 2 * B + 1, w=True); b.sub_imm(5, 15, 1, w=True); b.add_imm(8, 11, 32 + 15, w=True); b.lsr_imm(8, 8, 4, w=True)
    b.label("p5m_l"); b.cmp_imm(1, 0, w=True); b.csel(3, 31, 1, 11, w=True); b.cmp_reg(3, 5, w=True); b.csel(3, 5, 3, 12, w=True); b.madd(3, 3, 13, 20); b.add_reg(3, 3, 26, lsl=2); b.sub_imm(3, 3, 64); b.mov(4, 0); b.mov(6, 8, w=True)
    b.label("p5m_lx")
    if not e["IS_N1X"]: b.add_reg(7, 3, 13, lsl=3); b.prfm_imm(7, 0, 0)                 # eight rows on: a tile has few lines per row and the next row lies on another page, the hardware does not see it coming
    for k in range(2): b.ldp_q(2 * k, 2 * k + 1, 3, 32 * k)
    for k in range(4): movi0(4 + k); udot(4 + k, k, 30)
    uzp1h(4, 4, 5); uzp1h(6, 6, 7); uzp2b(4, 4, 6); b.str_q(4, 4, 0); b.add_imm(3, 3, 64); b.add_imm(4, 4, 16); b.sub_imm(6, 6, 1, w=True); b.cbnz(6, "p5m_lx", w=True)
    b.add_imm(0, 0, PS); b.add_imm(1, 1, 1, w=True); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p5m_l", w=True)
    b.add_imm(0, 31, 0); b.mov_imm32(1, PL); b.add_reg(1, 0, 1); b.mov_imm32(2, 2 * PL); b.add_reg(2, 0, 2); b.add_imm(3, 12, 2 * B, w=True)                        # means of neighbours: down, right
    b.label("p5m_hv"); b.mov(6, 8, w=True); b.mov(4, 0); b.mov(5, 1); b.mov(7, 2)
    b.label("p5m_hvx"); b.ldr_q(0, 4, 0); b.ldr_q(1, 4, PS); ldur(2, 4, 1); rh(1, 0, 1); rh(2, 0, 2); b.str_q(1, 5, 0); b.str_q(2, 7, 0)
    for r in (4, 5, 7): b.add_imm(r, r, 16)
    b.sub_imm(6, 6, 1, w=True); b.cbnz(6, "p5m_hvx", w=True)
    for r in (0, 1, 2): b.add_imm(r, r, PS)
    b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "p5m_hv", w=True)
    def WIDE():                                                             # v0..v2 = colour, smallest, largest, of four holes
        b.add_imm(0, 5, CU - MN - 4); b.emit(0x4D40C800 | 0 << 5 | 7, "ld1r {v7.4s}, [x0]"); b.add_imm(0, 0, 20); b.emit(0x4D40C800 | 0 << 5 | 8, "ld1r {v8.4s}, [x0]")
        mx(9, 7, 8); mn(10, 7, 8); mn(1, 1, 9); mx(2, 2, 10); movb(9, HALF.SLACK); b.ldr_q(11, 5, ST - MN); b.vbic(9, 9, 11); b.add_imm(0, 27, e["ST_HALF_SLACK"]); b.emit(0x4D40C800 | 0 << 5 | 10, "ld1r {v10.4s}, [x0]"); b.vand(9, 9, 10); v3(0x6E202C00, "uqsub.16b", 1, 1, 9); uqadd(2, 2, 9)
        # a hole has a second guess, the pixels left and right of it, if those are closer to each other than to the first. What was there before decides which one is meant: a thin line may run either way
        rh(9, 7, 8); movb(12, 1)
        for d, p, q in ((10, 9, 0), (11, 7, 8), (13, 0, 3), (14, 9, 3)): abd(15, p, q); movi0(d); udot(d, 15, 12)
        b.vcmhi_4s(13, 13, 14); b.vcmhi_4s(10, 10, 11); b.vand(13, 13, 10)
        u(0x3CDF0000 | 1 << 5 | 15, "ldur q15, [x1, #-16]"); b.vshl_4s(15, 15, 31); b.vsshr_4s(15, 15, 31); b.vbic(13, 13, 15); b.vbit(0, 9, 13); b.vorr(15, 15, 13)      # v15 = the colour may be used like a shaded one: marked by the shading phase, or just found
    # ---- rows
    b.add_imm(4, 31, 0); b.mov_imm32(0, ST); b.add_reg(4, 4, 0); movi0(0); [b.stp_q(0, 0, 4, 32 * k) for k in range(8)]
    b.movz(7, 0, w=True); b.label("p5m_y")
    b.add_reg(8, 28, 7, w=True); b.sub_imm(0, 8, 1, w=True); b.cmp_imm(0, 0, w=True); b.csel(0, 31, 0, 11, w=True); b.mul(10, 0, 13); b.add_imm(0, 8, 1, w=True); b.sub_imm(1, 15, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 1, 0, 12, w=True); b.mul(29, 0, 13)
    b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2); b.movz(9, 0, w=True)
    b.add_imm(4, 31, 0); b.mov_imm32(0, CU); b.add_reg(4, 4, 0); b.add_reg(1, 20, 16); b.cmp_imm(26, 0, w=True); b.sub_imm(0, 1, 4); b.csel(0, 1, 0, 0); b.ldr_u(0, 0, 0, w=True); b.sub_imm(2, 4, 4); b.str_u(0, 2, 0, w=True)      # the pixels before and after this row of the tile
    b.add_reg(1, 1, 11, lsl=2); b.add_reg(0, 26, 11, w=True); b.cmp_reg(0, 14, w=True); b.sub_imm(0, 1, 4); b.csel(0, 1, 0, 3); b.ldr_u(0, 0, 0, w=True); b.add_reg(2, 4, 11, lsl=2); b.str_u(0, 2, 0, w=True)
    b.label("p5m_b")                                                        # 16 pixels from column w9 on
    if not e["IS_N1X"]:                                                     # motion and history, four rows on
        b.add_reg(0, 16, 9, lsl=2); b.add_reg(0, 0, 13, lsl=2)
        for r in (21, 24): b.add_reg(1, r, 0); b.prfm_imm(1, 0, 0)
    b.add_reg(6, 26, 9, w=True)
    for r, o in ((1, 10), (3, 29)): b.add_reg(r, 20, o); b.add_reg(r, r, 6, lsl=2)
    b.add_reg(2, 20, 16); b.add_reg(2, 2, 9, lsl=2)
    b.add_imm(0, 31, 0); b.add_reg(4, 0, 7, lsl=7); b.add_reg(4, 4, 9)        # x4 = plane row + column (offsets L0, H0, V0)
    R = ((16, 17, 18, 19, 20), (21, 22, 23, 24, 25), (26, 27, 28, 29, 30))
    for r, v in zip((1, 2, 3), R): b.sub_imm(5, r, 4); b.ldp_q(v[0], v[1], 5, 0); b.ldp_q(v[2], v[3], 5, 32); u(0xFC400000 | 60 << 12 | r << 5 | v[4], f"ldur d{v[4]}, [x{r}, #60]")
    b.cbnz(6, "p5m_xl", w=True); [ins(v[0], 0, v[0], 1) for v in R]; b.label("p5m_xl")            # picture borders repeat
    b.add_imm(0, 6, 16, w=True); b.cmp_reg(0, 14, w=True); b.bcc("lo", "p5m_xr"); [ins(v[4], 1, v[4], 0) for v in R]; b.label("p5m_xr")
    lo, hi = (0, 1, 2, 3, 4), (5, 6, 7, 8, 9)
    for k in range(5): mn(lo[k], R[0][k], R[1][k]); mx(hi[k], R[0][k], R[1][k])
    for k in range(5): mn(lo[k], lo[k], R[2][k]); mx(hi[k], hi[k], R[2][k])
    b.add_imm(5, 31, 0); b.mov_imm32(0, MN); b.add_reg(5, 5, 0); b.add_reg(5, 5, 9, lsl=2)          # x5 = row buffers
    for f, s, off in ((mn, lo, 0), (mx, hi, MX - MN)):
        for k in range(4): b.vext_16b(10, s[k], s[k + 1], 4); b.vext_16b(11, s[k], s[k + 1], 8); f(12, s[k], 10); f(12, 12, 11); b.str_q(12, 5, off + 16 * k)
    for k in range(4): b.vext_16b(12 + k, R[1][k], R[1][k + 1], 4)          # the pixels themselves
    b.stp_q(12, 13, 5, CU - MN); b.stp_q(14, 15, 5, CU - MN + 32)
    # ---- 2. edges
    b.add_imm(4, 4, L0); NW, N, NE, W, M, E_, SW, S, SE = range(9)
    for k, o in enumerate((-PS - 1, -PS, -PS + 1, -1, 0, 1, PS - 1, PS, PS + 1)): ldur(k, 4, o)
    mx(9, N, S); mn(10, N, S); mx(11, W, E_); mn(12, W, E_); mx(9, 9, 11); mn(10, 10, 12); mx(11, NW, SE); mn(12, NW, SE); mx(9, 9, 11); mn(10, 10, 12); mx(11, NE, SW); mn(12, NE, SW); mx(9, 9, 11); mn(10, 10, 12); mx(9, 9, M); mn(10, 10, M)
    sub8(29, 9, 10); ushr8(9, 9, 3); movb(10, 9); mx(9, 9, 10); b.vcmhi_16b(28, 29, 9)                                                    # v29 = contrast, v28 = pixels on an edge ...
    b.add_reg(0, 21, 16); b.add_reg(0, 0, 9, lsl=2); b.ldp_q(9, 10, 0, 0); b.ldp_q(11, 12, 0, 32)
    for v in (9, 10, 11, 12): b.vcmtst_4s(v, v, v)
    uzp1h(9, 9, 10); uzp1h(11, 11, 12); uzp1b(9, 9, 11); b.vand(28, 28, 9)                                                                # ... that move
    b.umaxv_4s(9, 28); b.fmov_w_s(0, 9); b.cbz(0, "p5m_flat", w=True)
    rh(9, NW, SW); abd(9, 9, W); rh(10, NE, SE); abd(10, 10, E_); rh(11, N, S); abd(11, 11, M); rh(9, 9, 10); uqadd(9, 9, 11)
    rh(12, NW, NE); abd(12, 12, N); rh(13, SW, SE); abd(13, 13, S); rh(14, W, E_); abd(14, 14, M); rh(12, 12, 13); uqadd(12, 12, 14); cmhs(27, 9, 12)   # v27 = the edge runs horizontally
    rh(9, N, S); rh(10, W, E_); rh(9, 9, 10); rh(10, NW, SE); rh(11, NE, SW); rh(10, 10, 11); rh(10, 9, 10); uh(9, 9, 10); abd(26, 9, M)     # v26 = distance from the local mean
    mov(9, W); b.vbit(9, N, 27); mov(10, E_); b.vbit(10, S, 27); abd(11, 9, M); abd(12, 10, M); cmhs(25, 11, 12)                                # v25 = across it: up / left
    mx(11, 11, 12); ushr8(24, 11, 2); b.vbit(10, 9, 25); uh(23, 10, M); b.vcmhi_16b(22, 23, M)                                              # v24 = stop, v23 = mean of the pair, v22 = darker side
    b.add_imm(1, 4, (H0 - L0) >> 12, shift12=1); b.add_imm(1, 1, (H0 - L0) & 0xFFF); b.mov_imm32(0, V0 - L0 - 12 * PS); b.add_reg(2, 4, 0); b.sub_imm(3, 2, 1)
    for d, (dist, end, done) in enumerate(((16, 17, 18), (19, 20, 21))):      # to the left / up, to the right / down
        movi0(done); movi0(end); movi0(dist); s = 1 if d else -1
        for n in STEPS:
            ldur(9, 1, s * n); ldur(10, 1, s * n - PS); b.vbit(9, 10, 25); b.ldr_q(11, 2, (12 + s * n) * PS); b.ldr_q(12, 3, (12 + s * n) * PS); b.vbit(11, 12, 25); b.vbit(11, 9, 27)
            movb(13, n); b.vcmhi_16b(12, 23, 11); abd(14, 11, 23); b.vbif(dist, 13, done); b.vbif(end, 12, done); cmhs(14, 14, 24); b.vorr(done, done, 14)
    b.vcmhi_16b(9, 19, 16); b.vbit(20, 17, 9); mn(10, 16, 19); add8(11, 16, 19); eor(22, 22, 20)                                               # the nearer end decides, if it turns the other way
    KH(8, 1.0); KH(7, 3.0); KH(6, 0.38 * 256); KH(5, 128.0); KH(4, 256.0)
    for h, (w16, x) in enumerate(((12, b.vuxtl_8h), (13, b.vuxtl2_8h))):
        x(0, 10); x(1, 11); x(2, 26); x(3, 29); x(9, 22);
        for v in (0, 1, 2, 3): b.vucvtf_8h(v, v)
        b.vfrecpe_8h(1, 1); b.vfmul_8h(0, 0, 1); mov(14, 5); b.vfmls_8h(14, 0, 4)                                                       # (1/2 - near / whole), Q8
        v3(0x4E608C00, "cmtst.8h", 9, 9, 9); b.vand(14, 14, 9)
        b.vfrecpe_8h(3, 3); b.vfmul_8h(2, 2, 3); b.vfmin_8h(2, 2, 8); b.vfadd_8h(3, 2, 2); b.vfsub_8h(3, 7, 3); b.vfmul_8h(2, 2, 2); b.vfmul_8h(2, 2, 3); b.vfmul_8h(2, 2, 2); b.vfmul_8h(2, 2, 6)
        b.vfmax_8h(14, 14, 2); b.vfcvtzu_8h(w16, 14)
    b.vxtn_8b(12, 12); b.vxtn2_16b(12, 13); b.vand(12, 12, 28)              # v12 = weight 0..128
    b.vand(9, 27, 25); b.vbic(10, 27, 25); b.vbic(11, 25, 27)               # take the pixel above, below, left (else right)
    b.add_reg(1, 20, 10); b.add_reg(1, 1, 6, lsl=2); b.add_reg(3, 20, 29); b.add_reg(3, 3, 6, lsl=2); b.add_reg(2, 20, 16); b.add_reg(2, 2, 9, lsl=2)
    for v, (p, q) in ((9, (16, 18)), (10, (20, 22)), (11, (24, 26)), (12, (28, 30))):
        b.vzip1_16b(0, v, v); b.vzip2_16b(1, v, v); b.vzip1_8h(p, 0, 0); b.vzip2_8h(p + 1, 0, 0); b.vzip1_8h(q, 1, 1); b.vzip2_8h(q + 1, 1, 1)
    for k in range(4):
        b.ldr_q(0, 5, CU - MN + 16 * k); ldur(1, 2, 16 * k + 4); b.ldr_q(2, 1, 16 * k); b.vbit(1, 2, 16 + k); b.ldr_q(2, 3, 16 * k); b.vbit(1, 2, 20 + k); ldur(2, 2, 16 * k - 4); b.vbit(1, 2, 24 + k)
        usubl(3, 1, 0, 0); usubl(4, 1, 0, 1); b.vuxtl_8h(5, 28 + k); b.vuxtl2_8h(6, 28 + k); b.vmul_8h(3, 3, 5); b.vmul_8h(4, 4, 6); rshrn(3, 3, 0); rshrn(3, 4, 1); add8(0, 0, 3); b.str_q(0, 5, CU - MN + 16 * k)
    b.label("p5m_flat")
    b.add_imm(9, 9, 16, w=True); b.cmp_reg(9, 11, w=True); b.bcc("hs", "p5m_bd"); b.sub_imm(0, 11, 16, w=True); b.cmp_reg(9, 0, w=True); b.csel(9, 0, 9, 8, w=True); b.b("p5m_b"); b.label("p5m_bd")
    # ---- 3. history
    HALF.emit_static_row(b, e); b.vorr(18, 20, 21)
    b.movz(0, 0x5555, w=True); b.and_reg(10, 1, 0, w=True); b.lsl_imm(0, 0, 1, w=True); b.and_reg(0, 2, 0, w=True); b.orr_reg(10, 10, 0, w=True)         # w10 = one bit per four pixels: a hole
    b.tbz(6, 5, "p5m_nq"); HALF.third_run(b, 0, 7, 6, 1, 2); b.movz(1, 0x1111, w=True); b.emit(0x1AC02000 | 0 << 16 | 1 << 5 | 1, "lsl w1, w1, w0"); b.orr_reg(10, 10, 1, w=True); b.label("p5m_nq")
    movb(17, 16); b.vand(17, 17, 18); movb(5, 32); add8(17, 17, 5); movb(5, 20); b.vand(18, 18, 5); movb(5, 52); add8(18, 18, 5)              # weight of a shaded pixel, slow and fast
    b.add_imm(5, 31, 0); b.mov_imm32(0, MN); b.add_reg(5, 5, 0); b.add_reg(1, 21, 16); b.add_reg(2, P, 16); b.add_reg(3, 25, 16); b.add_reg(4, 24, 13); b.mov(9, 11, w=True)
    b.lsl_imm(0, 26, 4, w=True); b.dup_4s(31, 0); KV(0, 0, 16, 32, 48, fmt="I"); b.vadd_4s(31, 31, 0); b.lsl_imm(0, 8, 4, w=True); b.dup_4s(30, 0)                   # x, y of the pixels, 12.4
    b.sub_imm(0, 14, 1, w=True); b.lsl_imm(0, 0, 4, w=True); b.dup_4s(29, 0); b.sub_imm(0, 15, 1, w=True); b.lsl_imm(0, 0, 4, w=True); b.dup_4s(28, 0); b.dup_4s(27, 13)
    KI(26, 15); KI(25, 255); KI(24, 1048560); KI(23, 4080); KI(22, 16711425); KB(21, 0, 16, 4, 20, 1, 17, 5, 21, 2, 18, 6, 22, 3, 19, 7, 23)
    b.tbnz(10, 0, "p5m_hole")
    for hole in (0, 1):                                                     # holes need far more work: a loop for each kind, and w10 says whose turn it is
        b.label("p5m_hole" if hole else "p5m_q")
        b.ldr_q(16, 1, 0); b.add_imm(1, 1, 16); b.vshl_4s(0, 16, 16); b.vsshr_4s(0, 0, 16); b.vsshr_4s(1, 16, 16); b.vsub_4s(2, 31, 0); b.vsub_4s(3, 30, 1); b.vabs_4s(0, 0); b.vabs_4s(1, 1); b.vadd_4s(0, 0, 1)
        KI(1, 7); b.vcmhi_4s(20, 0, 1); b.vcmhs_4s(19, 2, 29); b.vcmhs_4s(1, 3, 28); b.vorr(19, 19, 1); b.vbic(2, 2, 19); b.vbic(3, 3, 19)          # v20 = faster than half a pixel, v19 = history off screen
        b.vand(4, 2, 26); b.vand(5, 3, 26); b.vushr_4s(2, 2, 4); b.vushr_4s(3, 3, 4); b.vshl_4s(2, 2, 2); b.vmla_4s(2, 3, 27)
        mov(6, 25); b.vmla_4s(6, 4, 24); b.vmla_4s(6, 5, 23); b.vmul_4s(4, 4, 5); b.vmla_4s(6, 4, 22)                                              # four weights as bytes, together 255
        b.umov_d(0, 2, 0); b.umov_d(6, 2, 1)
        for p, r in ((8, 0), (10, 0), (12, 6), (14, 6)):
            if p in (10, 14): b.lsr_imm(r, r, 32)
            ldrd(p, 24, r); ldrd(p + 1, 4, r)
        for i, p in enumerate((8, 10, 12, 14)): tbl2(p, p, 21); movi0(i); udot_el(i, p, 6, i)
        uzp1h(0, 0, 1); uzp1h(2, 2, 3)
        for v in (0, 2): u(0x6F181400 | v << 5 | v, f"usra v{v}.8h, v{v}.8h, #8")
        rshrn(3, 0, 0); rshrn(3, 2, 1)                                          # v3 = history
        b.ldr_q(0, 5, CU - MN); b.ldr_q(1, 5, 0); b.ldr_q(2, 5, MX - MN); (WIDE() if hole else None); b.add_imm(5, 5, 16); b.vbit(3, 0, 19); mx(4, 3, 1); mn(4, 4, 2)
        abd(3, 3, 4); movb(5, 5); b.vcmhi_16b(3, 3, 5); b.vcmtst_4s(3, 3, 3); b.str_q(3, 5, ST - MN - 16)       # far outside the neighbourhood: it shows something that has moved on
        if hole: movb(5, 48); movb(6, 72)
        b.vbit(5, 6, 20) if hole else (mov(5, 17), b.vbit(5, 18, 20)); movb(6, 128); b.vbit(5, 6, 3)
        if hole: b.vorr(7, 3, 15); b.vbif(0, 4, 7)                              # a hole keeps its history, unless that is far off or an outline passes
        movi0(6); sub8(6, 6, 5)
        umull(1, 0, 5, 0); umull(2, 0, 5, 1); umlal(1, 4, 6, 0); umlal(2, 4, 6, 1); rshrn(0, 1, 0); rshrn(0, 2, 1)
        b.str_q(0, 2, 0); b.str_q(0, 3, 0); b.add_imm(2, 2, 16); b.add_imm(3, 3, 16); KI(1, 64); b.vadd_4s(31, 31, 1); b.sub_imm(9, 9, 4, w=True); b.lsr_imm(10, 10, 1, w=True)
        b.cbz(9, "p5m_qe", w=True); b.tbz(10, 0, "p5m_q")
        if hole: b.b("p5m_hole")
    b.label("p5m_qe")
    b.add_imm(7, 7, 1, w=True); b.cmp_reg(7, 12, w=True); b.bcc("lo", "p5m_y")
    b.mov_imm32(0, FRAME); b.emit(0x8B2063FF, "add sp, sp, x0"); b.b("p5_tile_done"); b.label("p5m_no")
