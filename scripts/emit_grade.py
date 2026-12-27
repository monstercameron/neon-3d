#!/usr/bin/env python3
"""
First person: sharpening, bloom, film look, vignette and grain, 16 pixels at a time (AArch64 machine code, Oryon).

The general loop in emit_m1_hex.py takes eight packed pixels, unpacks them, asks for every effect whether it is on and loads each constant from memory: 38 instructions a
pixel. Here every row of a tile is split once into planes of R, G and B; a row is used three times (below, middle, above), so the sharpening needs plain byte
operations. All uniforms are folded with the constants around them and sit in the lanes of four registers. Half the instructions, the same picture within a step.
Covers the film look with sharpening and without a shift of the colours; the outermost pixels of the screen and everything else stay on the general loop.
"""
from emit_air import fp16
LANES = ("cas", "int", "intR", "a1R", "a1G", "a1B", "a2R", "a2G", "a2B", "na", "a", "ax", "axB", "teal", "green", "lR", "lG", "lB", "sat35", "sR", "sG", "sB", "hR", "hG", "hB", "gr", "x0", "x1", "x2", "x3", "x4", "x5")
P = 96; ROWB = 3 * P                                                       # planes R G B of one row: 16 bytes in front (one pixel used), 64, 16 behind
U_LANE, U_LIM, U_SAT, U_GR, U_VIG, U_RING, EXT = 0, 64, 112, 128, 144, 272, 272 + 3 * ROWB + 16   # behind the frame of phase 7


class Ops:
    def __init__(s, b):
        u = b.emit
        def two(nm, op, sd, sn): setattr(s, nm, lambda d, n: u(op | n << 5 | d, f"{nm} v{d}.{sd}, v{n}.{sn}"))
        def three(nm, op, sd, sn, sm): setattr(s, nm, lambda d, n, m: u(op | m << 16 | n << 5 | d, f"{nm} v{d}.{sd}, v{n}.{sn}, v{m}.{sm}"))
        for nm, op in (("umin", 0x6E206C00), ("umax", 0x6E206400), ("subb", 0x6E208400), ("uzp1b", 0x4E001800), ("uzp2b", 0x4E005800), ("zip1b", 0x4E003800), ("zip2b", 0x4E007800)): three(nm, op, "16b", "16b", "16b")
        for nm, op in (("uzp1h", 0x4E401800), ("uzp2h", 0x4E405800), ("zip1h", 0x4E403800), ("zip2h", 0x4E407800), ("trn1h", 0x4E402800), ("trn2h", 0x4E406800)): three(nm, op, "8h", "8h", "8h")
        for nm, op in (("usubw", 0x2E203000),): three(nm, op, "8h", "8h", "8b"); three(nm + "2", op | 1 << 30, "8h", "8h", "16b")
        for nm, op in (("umull", 0x2E20C000),): three(nm, op, "8h", "8b", "8b"); three(nm + "2", op | 1 << 30, "8h", "16b", "16b")
        for nm, op in (("uxtl", 0x2F08A400), ("ushll_2", 0x2F0AA400), ("sxtl", 0x0F08A400)): two(nm, op, "8h", "8b"); two(nm + "2", op | 1 << 30, "8h", "16b")
        two("uqxtn", 0x2E214800, "8b", "8h"); two("uqxtn2", 0x6E214800, "16b", "8h"); two("mvn", 0x6E205800, "16b", "16b")
        two("ucvtf_8", 0x6F18E400, "8h", "8h"); two("ucvtf_16", 0x6F10E400, "8h", "8h"); two("scvtf_8", 0x4F18E400, "8h", "8h")                             # with 8 or 16 bits behind the point
        s.orr8 = lambda d: u(0x4F009500 | d, f"orr v{d}.8h, #8"); s.umaxv = lambda d, n: u(0x6EB0A800 | n << 5 | d, f"umaxv s{d}, v{n}.4s")
        s.mls_el = lambda d, n, m, i: u(0x4F005000 | (i & 1) << 20 | (i >> 1 & 1) << 21 | (i >> 2) << 11 | m << 16 | n << 5 | d, f"fmls v{d}.8h, v{n}.8h, v{m}.h[{i}]")


def emit_uniforms(b, e, F):
    """once per worker: [sp, #F + EXT - 16] = 1 when this loop may be used; its constants behind the frame"""
    st_ldr, st_ldr_s, G, film = e["st_ldr"], e["st_ldr_s"], e["GRADE"], e["film"]; AT = F + U_RING
    b.str_u(31, 31, F + EXT - 16, w=True)
    st_ldr(0, e["ST_FPS_ON"], w=True); b.cbz(0, "p7f_no", w=True); b.movz(1, 2 + 4 + 8 + 32, w=True); b.and_reg(1, 24, 1, w=True); b.cmp_imm(1, 2 + 8 + 32, w=True); b.bcc("ne", "p7f_no"); b.cbnz(25, "p7f_no", w=True)       # sharpening, bloom, film, no late AO, no split screen (grain may be 0)
    st_ldr_s(0, e["ST_CA_AMT"]); b.load_f32(1, 0.14, tmp_w=0); b.fcmp(0, 1); b.bcc("gt", "p7f_no")                                                          # 7 x amount < 1: no pixel moves
    b.load_f32(1, 1.24, tmp_w=0)
    for i in range(3): st_ldr_s(2 + i, G + 4 * i); b.fcmp(2 + i, 1); b.bcc("gt", "p7f_no")
    put = lambda nm, v: b.str_s(v, 31, AT + 4 * LANES.index(nm))
    def scaled(nm, src, k): b.load_f32(1, k, tmp_w=0); b.fmul(0, src, 1); put(nm, 0)
    def const(nm, k): b.load_f32(0, k, tmp_w=0); put(nm, 0)
    q = 256 / 255
    st_ldr_s(5, e["ST_CAS_AMT"]); scaled("cas", 5, 0.22 * q * q)
    st_ldr_s(5, e["ST_BLOOM_INT"]); scaled("int", 5, 1 / q); scaled("intR", 5, (1 + film["HAL"]) / q)
    for i, c in enumerate("RGB"):
        scaled("a1" + c, 2 + i, 1.6 * q); b.fmul(6, 2 + i, 2 + i); scaled("a2" + c, 6, 0.64 * q * q)
        b.load_f32(0, 1.25 / q, tmp_w=0); b.fdiv(0, 0, 2 + i); b.dup_4s_s(0, 0); b.vfcvtn_4h(0, 0); b.vtrn1_2d(0, 0, 0); b.str_q(0, 31, F + U_LIM + 16 * i)
        st_ldr_s(6, G + 24 + 4 * i); scaled("s" + c, 6, 6.75); st_ldr_s(6, G + 36 + 4 * i); put("h" + c, 6)
    st_ldr_s(6, G + 16); b.load_f32(1, 1.0, tmp_w=0); b.fsub(6, 6, 1); put("a", 6); b.fsub(6, 1, 6); put("na", 6)
    for nm, k in (("ax", film["AXIS"]), ("axB", film["AXIS"] * 0.55), ("teal", film["TEAL"]), ("green", film["GREEN"]), ("lR", 0.2126), ("lG", 0.7152), ("lB", 0.0722)): const(nm, k)
    st_ldr_s(6, G + 12); scaled("sat35", 6, 0.35); b.dup_4s_s(6, 6); b.vfcvtn_4h(6, 6); b.vtrn1_2d(6, 6, 6); b.str_q(6, 31, F + U_SAT)
    st_ldr_s(6, e["ST_GRAIN_AMT"]); b.load_f32(1, 0.16 * 255, tmp_w=0); b.fmul(6, 6, 1); scaled("gr", 6, 0.55); b.dup_4s_s(6, 6); b.vfcvtn_4h(6, 6); b.vtrn1_2d(6, 6, 6); b.str_q(6, 31, F + U_GR)
    for i in range(6): put(f"x{i}", 6)
    for i in range(4): b.ldr_q(0, 31, AT + 32 * i); b.ldr_q(1, 31, AT + 32 * i + 16); b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 1); b.str_q(0, 31, F + U_LANE + 16 * i)
    b.movz(0, 1, w=True); b.str_u(0, 31, F + EXT - 16, w=True)
    b.label("p7f_no")


def emit_tile(b, e, F, DST):
    """w26, w28 = corner of a tile 64 wide, w12 = its rows; x20 -> DST. Does all but the outermost 16 columns and the first and last row of the screen"""
    O = Ops(b); A = fp16(b); st_ldr, st_ldr_s, G = e["st_ldr"], e["st_ldr_s"], e["GRADE"]; mul, mla, mls, add, sub, fmin, fmax, mul_el, mla_el = (A[n] for n in "mul mla mls add sub fmin fmax mul_el mla_el".split())
    mov = lambda d, s: b.vorr(d, s, s); u = b.emit
    L = lambda nm: (LANES.index(nm) >> 3, LANES.index(nm) & 7)
    ONE, SAT, GR, TEN, VROW, ZERO, FF, KEY = 4, 5, 6, 7, 8, 9, 10, 11
    for i in range(4): b.ldr_q(i, 31, F + U_LANE + 16 * i)
    b.ldr_q(SAT, 31, F + U_SAT); b.ldr_q(GR, 31, F + U_GR)
    e["KH"](ONE, 1.0); e["KB"](TEN, *[10] * 16); u(0x6F00E400 | ZERO, "movi v9.2d, #0"); O.mvn(FF, ZERO)
    # ---- vignette x 255: the part of the column, 64 values
    b.ldr_s(16, 31, 68); b.dup_4s_s(16, 16); b.scvtf_s_w(17, 26); b.dup_4s_s(17, 17); e["K"](18, 1.0); e["KV"](19, 0.5, 1.5, 2.5, 3.5); b.vfadd(17, 17, 19); e["K"](19, 4.0)
    st_ldr_s(20, G + 20); b.load_f32(21, 255.0, tmp_w=0); b.fmul(20, 20, 21); b.dup_4s_s(20, 20)
    for i in range(8):
        for v in (22, 23): b.vfmul(v, 17, 16); b.vfsub(v, v, 18); b.vfmul(v, v, v); b.vfmul(v, v, 20); b.vfadd(17, 17, 19)
        b.vfcvtn_4h(22, 22); b.vfcvtn2_8h(22, 23); b.str_q(22, 31, F + U_VIG + 16 * i)
    # ---- where to begin
    b.cmp_imm(28, 0, w=True); b.movz(0, 1, w=True); b.csel(29, 28, 0, 1, w=True)                                                   # first row
    b.sub_imm(0, 29, 1, w=True); b.mul(16, 0, 13); b.add_reg(16, 16, 26, lsl=2); b.add_reg(16, 16, 20)                                                         # x16 = the row above
    b.cmp_imm(26, 0, w=True); b.movz(5, 16, w=True); b.csel(5, 5, 31, 0, w=True)                                                                              # w5 = first column in the tile
    b.add_imm(0, 26, 64, w=True); b.cmp_reg(0, 14, w=True); b.movz(6, 64, w=True); b.movz(0, 48, w=True); b.csel(6, 0, 6, 2, w=True); b.sub_reg(6, 6, 5, w=True)  # w6 = columns
    END = 25 if e.get("NO_X18") else 22
    b.add_reg(END, 28, 12, w=True); b.sub_imm(0, 15, 1, w=True); b.cmp_reg(END, 0, w=True); b.csel(END, 0, END, 8, w=True)                                         # w(END) = end of the rows
    b.cmp_reg(29, END, w=True); b.bcc("hs", "p7f_end")
    for i in range(3): b.add_imm(1 + i, 31, F + U_RING + 16 + i * ROWB); b.add_reg(1 + i, 1 + i, 5)
    st_ldr(0, e["ST_TAA_FRAME"], w=True); b.str_u(0, 31, F + EXT - 12, w=True)

    AHEAD = 4                                                               # 1 << AHEAD rows. Four rows are as fast in some builds and 15 % slower in others, depending on where the code lies

    def planes(buf):
        """64 pixels at x16 and one on either side -> planes; x16 += stride"""
        b.sub_reg(23, buf, 5)
        if not e["IS_N1X"]: b.add_reg(0, 16, 13, lsl=AHEAD); [b.prfm_imm(0, 64 * i, 0) for i in range(4)]
        for i in range(4):
            b.ldp_q(16, 17, 16, 64 * i); b.ldp_q(18, 19, 16, 64 * i + 32); O.uzp1b(20, 16, 17); O.uzp1b(21, 18, 19); O.uzp2b(22, 16, 17); O.uzp2b(23, 18, 19); O.uzp1b(24, 20, 21); O.uzp2b(25, 20, 21); O.uzp1b(26, 22, 23)
            b.str_q(25, 23, 16 * i); b.str_q(26, 23, P + 16 * i); b.str_q(24, 23, 2 * P + 16 * i)
        b.sub_imm(23, 23, 1)
        for off, at in ((-4, 0), (256, 65)):
            u(0xB8400000 | (off & 511) << 12 | 16 << 5, f"ldur w0, [x16, #{off}]") if off < 0 else b.ldr_u(0, 16, off, w=True)
            for pl in (2, 1, 0): u(0x39000000 | (pl * P + at) << 10 | 23 << 5, f"strb w0, [x23, #{pl * P + at}]"); b.lsr_imm(0, 0, 8, w=True) if pl else None
        b.add_reg(16, 16, 13)
    if not e["IS_N1X"]:                                                     # the first rows of a tile all at once, the others AHEAD of time
        b.mov(0, 16)
        for r in range(1 << AHEAD): [b.prfm_imm(0, 64 * i, 0) for i in range(4)]; b.add_reg(0, 0, 13)
    planes(1); planes(2)
    # ==== a row
    b.label("p7f_y"); planes(3)
    b.mul(7, 29, 13); b.add_reg(0, 26, 5, w=True); b.add_reg(7, 7, 0, lsl=2); b.add_reg(7, 7, DST)                                                             # x7 = target
    b.lsr_imm(8, 29, 1, w=True); b.lsl_imm(4, 14, 2, w=True); b.mul(8, 8, 4); b.add_reg(8, 8, 0, lsl=2); b.add_reg(8, 8, 21)                                     # x8 = bloom, half size, 8 bytes each
    if not e["IS_N1X"]: b.add_reg(0, 8, 14, lsl=3); [b.prfm_imm(0, 64 * i, 0) for i in range(4)]                 # bloom, two of its rows on
    b.add_imm(9, 31, F + U_VIG); b.add_reg(9, 9, 5, lsl=1); b.lsr_imm(4, 6, 4, w=True)                                                                         # w4 = blocks of 16
    b.ldr_s(16, 31, 72); b.scvtf_s_w(17, 29); b.load_f32(18, 0.5, tmp_w=0); b.fadd(17, 17, 18); b.fmul(17, 17, 16); b.load_f32(18, 1.0, tmp_w=0); b.fsub(17, 17, 18); b.fmul(17, 17, 17)
    st_ldr_s(19, G + 20); b.fmul(17, 17, 19); b.fsub(17, 18, 17); b.load_f32(18, 255.0, tmp_w=0); b.fmul(17, 17, 18); b.dup_4s_s(VROW, 17); b.vfcvtn_4h(VROW, VROW); b.vtrn1_2d(VROW, VROW, VROW)
    b.ldr_u(0, 31, F + EXT - 12, w=True); b.ins_s_w(KEY, 0, 29); b.ins_s_w(KEY, 1, 0); b.add_reg(0, 0, 29, lsl=13, w=True); b.ins_s_w(KEY, 2, 0); b.add_reg(0, 29, 0, lsl=7, w=True); b.ins_s_w(KEY, 3, 0)
    e["KI"](16, 0x9E3779B9); b.vaese_16b(KEY, 16); b.vaesmc_16b(KEY, KEY); b.vaese_16b(KEY, 16); b.vaesmc_16b(KEY, KEY)                                           # noise of this row and frame
    # ==== 16 pixels. x1 x2 x3 = rows above, here, below
    b.label("p7f_x")
    C = dict(R=12, G=13, B=14); LAP = dict(R=(15, 16), G=(17, 18), B=(19, 20)); MIN, MAX, D, NOISE = 21, 22, 23, 24; UP, DN, LE, RI, T = 25, 26, 27, 28, 29
    ldq = lambda v, r, o: b.ldr_q(v, r, o) if o % 16 == 0 and o >= 0 else b.ldur_q(v, r, o)
    for i, c in enumerate("RGB"):
        # rows start at +16 of 16-byte aligned planes, so the pointers are aligned
        ldq(C[c], 2, i * P); ldq(UP, 1, i * P); ldq(DN, 3, i * P); ldq(LE, 2, i * P - 1); ldq(RI, 2, i * P + 1); lo, hi = LAP[c]
        O.ushll_2(lo, C[c]); O.ushll_22(hi, C[c])
        for v in (UP, DN, LE, RI): O.usubw(lo, lo, v); O.usubw2(hi, hi, v)
        if c == "G":
            O.umin(MIN, UP, DN); O.umax(MAX, UP, DN); O.umin(T, LE, RI); O.umax(LE, LE, RI); O.umin(MIN, MIN, T); O.umax(MAX, MAX, LE); O.umin(MIN, MIN, C[c]); O.umax(MAX, MAX, C[c])
            O.subb(D, MAX, MIN); O.mvn(D, D); O.mvn(T, MAX); O.umin(MIN, MIN, T); O.umax(MAX, MAX, TEN)
    b.sub_reg(0, 7, DST); b.dup_4s(NOISE, 0); b.vaese_16b(NOISE, KEY); b.vaesmc_16b(NOISE, NOISE); b.vaese_16b(NOISE, KEY); b.vaesmc_16b(NOISE, NOISE)
    b.ldp_q(25, 26, 8, 0); b.ldp_q(27, 28, 8, 32); b.vorr(25, 25, 26); b.vorr(27, 27, 28); b.vorr(25, 25, 27); O.umaxv(25, 25); b.fmov_w_s(0, 25)
    for h in (0, 1):
        s2 = "2" if h else ""; op = lambda nm: getattr(O, nm + s2); W, T0, T1 = 25, 26, 27; R, Gg, B = (LAP[c][h] for c in "RGB"); rgb = (R, Gg, B)
        # sharpening: weight = (1 - contrast)^2 sqrt(room / brightest); 8 / 65536 is the first power of two FP16 does not flush to 0
        op("umull")(W, MIN, MAX); O.orr8(W); O.ucvtf_16(W, W); A["rsqrte"](W, W); op("uxtl")(T0, MIN); O.ucvtf_8(T0, T0); mul(W, W, T0); op("umull")(T0, D, D); O.ucvtf_16(T0, T0); mul(W, W, T0); mul_el(W, W, *L("cas"))
        for c, v in zip("RGB", rgb):
            op("uxtl")(T0, C[c]); O.ucvtf_8(T0, T0); O.scvtf_8(v, v); mla(T0, v, W); mov(v, T0)
        b.cbz(0, f"p7f_nb{h}", w=True)
        b.ldp_q(T0, T1, 8, 32 * h); O.uzp1h(28, T0, T1); O.uzp2h(29, T0, T1); O.trn1h(T0, 28, 28); O.trn2h(28, 28, 28); O.trn1h(29, 29, 29)
        mla_el(R, T0, *L("intR")); mla_el(Gg, 29, *L("int")); mla_el(B, 28, *L("int"))
        for i, v in enumerate(rgb): b.ldr_q(T0, 31, F + U_LIM + 16 * i); fmin(v, v, T0)
        b.label(f"p7f_nb{h}")
        # film curve: shoulder x (1.6 - 0.64 x), toe x (1 - a + a x), the gain folded in
        for c, v in zip("RGB", rgb):
            mul(T0, v, v); mul_el(v, v, *L("a1" + c)); O.mls_el(v, T0, *L("a2" + c)); mul(T0, v, v); mul_el(v, v, *L("na")); mla_el(v, T0, *L("a"))
        WC, EX, LU, L2, S, Q = 25, 26, 27, 28, 29, 30
        sub(WC, R, B); add(Q, R, B); mov(EX, Gg); O.mls_el(EX, Q, *L("green")); fmax(EX, EX, ZERO); assert e["film"]["GREEN"] == 0.5                         # FILM_GREEN doubles as the half
        mla_el(R, WC, *L("ax")); O.mls_el(B, WC, *L("axB")); fmin(WC, WC, ZERO); O.mls_el(Gg, WC, *L("teal")); O.mls_el(Gg, EX, *L("green"))
        mul_el(LU, R, *L("lR")); mla_el(LU, Gg, *L("lG")); mla_el(LU, B, *L("lB")); mul(L2, LU, LU); mul(Q, L2, L2); mov(S, SAT); O.mls_el(S, Q, *L("sat35"))
        sub(WC, ONE, LU); mul(WC, WC, WC); mul(WC, WC, LU); mov(Q, LU); mls(Q, LU, S)                                                                          # Q + S x colour = colour with the new saturation
        op("sxtl")(EX, NOISE); O.scvtf_8(EX, EX); mov(31, GR); O.mls_el(31, LU, *L("gr")); mul(EX, EX, 31)
        b.ldr_q(31, 9, 16 * h); sub(31, VROW, 31)
        for c, v in zip("RGB", rgb):
            mov(LU, Q); mla(LU, v, S); mla_el(LU, WC, *L("s" + c)); mla_el(LU, L2, *L("h" + c)); mov(v, EX); mla(v, LU, 31); A["cvtzu"](v, v)
    for c in "RGB": O.uqxtn(C[c], LAP[c][0]); O.uqxtn2(C[c], LAP[c][1])
    O.zip1b(25, C["B"], C["G"]); O.zip2b(26, C["B"], C["G"]); O.zip1b(27, C["R"], FF); O.zip2b(28, C["R"], FF)
    O.zip1h(16, 25, 27); O.zip2h(17, 25, 27); O.zip1h(18, 26, 28); O.zip2h(19, 26, 28); b.stnp_q(16, 17, 7, 0); b.stnp_q(18, 19, 7, 32)
    for r, n in ((1, 16), (2, 16), (3, 16), (7, 64), (8, 64), (9, 32)): b.add_imm(r, r, n)
    b.sub_imm(4, 4, 1, w=True); b.cbnz(4, "p7f_x", w=True)
    for r in (1, 2, 3): b.sub_reg(r, r, 6)
    b.mov(0, 1); b.mov(1, 2); b.mov(2, 3); b.mov(3, 0)
    b.add_imm(29, 29, 1, w=True); b.cmp_reg(29, END, w=True); b.bcc("lo", "p7f_y")
    b.label("p7f_end")
    if e.get("NO_X18"): b.movz(25, 0, w=True)
