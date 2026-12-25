#!/usr/bin/env python3
"""
First person: light in the air, from cells of 4x4 pixels to the picture (AArch64 machine code, Oryon). Everything in FP16, eight wide.
The blur is a 7-tap tent that respects depth, once along the rows and once down the columns. The composite works on 0..255: squares of that just fit FP16.
Radiance is stored x 256: FP16 flushes what is below 6e-5, and in the dark that much is visible.
"""
import struct
HOR, OUT, FRAME = 0, 4608, 4608 + 3456                                     # cells -1..22 of rows -4..19, then of rows -1..16: planes of 48 B a row
P = 48; ROW = 4 * P; SCALE = 256.0
ATAN = (0.99975772, -0.32530762, 0.15428939, -0.04348452); TAN = (1.00057077, 0.31648764, 0.20132273)                        # odd polynomials, up to 1 and pi / 4
lslv = lambda b, d, n, m: b.emit(0x1AC02000 | m << 16 | n << 5 | d, f"lsl w{d}, w{n}, w{m}"); lsrv = lambda b, d, n, m: b.emit(0x1AC02400 | m << 16 | n << 5 | d, f"lsr w{d}, w{n}, w{m}")


def fp16(b):
    """eight-lane FP16 operations by short names"""
    three = dict(add=(0x4E401400, "fadd"), sub=(0x4EC01400, "fsub"), mul=(0x6E401C00, "fmul"), mla=(0x4E400C00, "fmla"), mls=(0x4EC00C00, "fmls"), fmax=(0x4E403400, "fmax"), fmin=(0x4EC03400, "fmin"), recps=(0x4E403C00, "frecps"),
                 rsqrts=(0x4EC03C00, "frsqrts"), cmgt=(0x6EC02400, "fcmgt"))
    two = dict(recpe=(0x4EF9D800, "frecpe"), rsqrte=(0x6EF9D800, "frsqrte"), ucvtf=(0x6E79D800, "ucvtf"), cvtzu=(0x6EF9B800, "fcvtzu"), cvtzs=(0x4EF9B800, "fcvtzs"), rintm=(0x4E799800, "frintm"), fabs=(0x4EF8F800, "fabs"), scvtf=(0x4E79D800, "scvtf"))
    F = {k: (lambda op, nm: lambda d, n, m: b._v3(op, nm + ".8h", d, n, m))(*v) for k, v in three.items()}
    F.update({k: (lambda op, nm: lambda d, n: b.emit(op | n << 5 | d, f"{nm} v{d}.8h, v{n}.8h"))(*v) for k, v in two.items()})
    el = lambda op, nm: lambda d, n, m, i: b.emit(op | (i & 1) << 20 | (i >> 1 & 1) << 21 | (i >> 2) << 11 | m << 16 | n << 5 | d, f"{nm} v{d}.8h, v{n}.8h, v{m}.h[{i}]")       # m < 16
    F["mul_el"], F["mla_el"] = el(0x4F009000, "fmul"), el(0x4F001000, "fmla"); return F


def pool16(b, e):
    """constants of eight FP16 lanes from the pool at x17"""
    def KW(vd, *w):
        raw = struct.pack("<8e", *w); pool = e["P4Q_POOL"]
        if raw not in pool: pool.append(raw)
        b.ldr_q(vd, 17, pool.index(raw) * 16)
    return KW, lambda vd, x: KW(vd, *[x] * 8)


def emit_air(b, e):
    K, KI, KB, st_ldr = (e[n] for n in ("K", "KI", "KB", "st_ldr")); u = b.emit; v3 = b._v3; PAD, PLANES = e["VOL_PAD"], e["VOL_PLANES"]
    F = fp16(b); add, sub, mul, mla, mls, fmax, fmin, recps, rsqrts, recpe, rsqrte, ucvtf, cvtzu, mul_el = (F[n] for n in "add sub mul mla mls fmax fmin recps rsqrts recpe rsqrte ucvtf cvtzu mul_el".split())
    cvtn2 = lambda d, n: u(0x4E216800 | n << 5 | d, f"fcvtn2 v{d}.8h, v{n}.4s"); movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0"); mov = lambda d, s: b.vorr(d, s, s)
    ldrd = lambda t, n, o: u(0xFD400000 | o // 8 << 10 | n << 5 | t, f"ldr d{t}, [x{n}, #{o}]"); tbl2 = lambda d, n, m: u(0x4E002000 | m << 16 | n << 5 | d, f"tbl v{d}.16b, {{v{n}.16b, v{n + 1}.16b}}, v{m}.16b")

    KW, KH = pool16(b, e)

    b.label("p11_air")
    b.mov_imm32(0, FRAME); u(0xCB2063FF, "sub sp, sp, x0")
    b.mov_imm64(12, e["OFF_VOL"]); b.add_reg(12, 19, 12); b.ldr_u(14, 12, 4, w=True); b.ldr_u(15, 12, 8, w=True)
    b.ldr_u(9, 12, 12, w=True); lsrv(b, 0, 28, 9); b.mul(0, 0, 14); lsrv(b, 1, 26, 9); b.add_reg(0, 0, 1, lsl=1); assert PAD == 4
    b.add_imm(0, 0, PLANES >> 12, shift12=1); b.add_reg(0, 12, 0)                                                                                       # x0 = R of cell (-4, -4)
    b.cmp_imm(9, 2, w=True); b.movz(10, 24, w=True); b.movz(1, 16, w=True); b.csel(10, 10, 1, 0, w=True); b.movz(11, 3, w=True); b.movz(1, 2, w=True); b.csel(11, 11, 1, 0, w=True)   # rows, vectors: 16 cells a tile, or 8

    def blur(tap, pl_src, dst):
        """x3 = first tap of R: v0..v2 = tent over seven cells that respects depth; tap = bytes from tap to tap, planes are pl_src apart; writes R G B Z at x4"""
        ld = lambda v, r, o: b.ldur_q(v, r, o) if o < 256 else b.ldr_q(v, r, o); ld(16, 7, 3 * tap); fmax(17, 16, 21); recpe(17, 17); mul(17, 17, 22)
        for p, r in enumerate((3, 5, 6)): ld(p, r, 3 * tap); mul_el(p, p, 15, 3)
        mov(24, 25)
        for t in (-3, -2, -1, 1, 2, 3):
            for v, r in ((3, 3), (4, 5), (5, 6), (6, 7)): ld(v, r, (t + 3) * tap)
            sub(6, 6, 16); mul(6, 6, 17); mov(7, 20); mla(7, 6, 6); recpe(7, 7); mul_el(7, 7, 15, 3 - abs(t)); add(24, 24, 7); mla(0, 3, 7); mla(1, 4, 7); mla(2, 5, 7)
        recpe(7, 24); recps(6, 24, 7); mul(7, 7, 6)
        for p in range(3): mul(p, p, 7); b.str_q(p, 4, p * P)
        b.str_q(16, 4, 3 * P)

    KH(20, 1.0); KH(21, 0.06); KH(22, 14.0); KH(25, 4.0); KW(15, 1, 2, 3, 4, 0, 0, 0, 0)
    b.add_imm(1, 31, 0); b.mov(2, 10, w=True)                                                                                                       # along the rows
    b.label("p11b_h"); b.mov(8, 11, w=True); b.mov(3, 0); b.mov(4, 1); b.add_reg(5, 3, 15); b.add_reg(6, 5, 15); b.add_reg(7, 6, 15); b.label("p11b_hx")
    blur(2, 0, 48); [b.add_imm(r, r, 16) for r in (3, 5, 6, 7, 4)]; b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "p11b_hx", w=True)
    b.add_reg(0, 0, 14); b.add_imm(1, 1, ROW); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p11b_h", w=True)
    b.add_imm(2, 31, 0); b.mov_imm32(0, HOR); b.add_reg(0, 2, 0); b.mov_imm32(1, OUT); b.add_reg(1, 2, 1); b.sub_imm(2, 10, 6, w=True)                     # down the columns
    b.label("p11b_v"); b.mov(8, 11, w=True); b.mov(3, 0); b.mov(4, 1); b.label("p11b_vx")
    for r, p in ((5, 1), (6, 2), (7, 3)): b.add_imm(r, 3, P * p)
    blur(ROW, P, 48); b.add_imm(3, 3, 16); b.add_imm(4, 4, 16); b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "p11b_vx", w=True)
    b.add_imm(0, 0, ROW); b.add_imm(1, 1, ROW); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p11b_v", w=True)
    # ---- composite, eight pixels
    st_ldr(7, e["ST_AO_EARLY"], w=True); b.mov(10, 28, w=True)
    b.label("p11a_y"); b.cmp_reg(10, 25, w=True); b.bcc("gt", "p11a_ret")
    b.movz(3, 1, w=True); lslv(b, 3, 3, 9); b.sub_reg(0, 10, 28, w=True); b.lsr_imm(4, 3, 1, w=True); b.add_reg(0, 0, 4, w=True)
    lsrv(b, 1, 0, 9); b.sub_imm(3, 3, 1, w=True); b.and_reg(0, 0, 3, w=True)                                                                          # upper cell row, phase
    b.sub_imm(3, 9, 2, w=True); b.adr(2, "p11b_w"); b.add_reg(2, 2, 3, lsl=8); b.add_reg(2, 2, 0, lsl=6); b.ldp_q(24, 25, 2, 0); b.ldp_q(26, 27, 2, 32)    # weights: upper left, upper right, lower left, lower right
    b.movz(2, ROW, w=True); b.mul(1, 1, 2); b.mov_imm32(2, OUT); b.add_reg(1, 1, 2); b.add_imm(13, 31, 0); b.add_reg(13, 13, 1)                              # x13 = cell -1
    b.mul(14, 10, 22, w=True); b.add_reg(14, 14, 26, w=True); b.lsl_imm(14, 14, 2)
    b.adr(1, "p11b_d"); b.movz(2, 3, w=True); b.and_reg(2, 10, 2, w=True); b.add_reg(1, 1, 2, lsl=4); b.ldr_q(28, 1, 0)                                          # ordered rounding
    b.lsr_imm(0, 22, 1, w=True); b.lsr_imm(1, 10, 1, w=True); b.mul(5, 1, 0); b.mov_imm64(2, e["OFF_GTAO_HALF"]); b.add_reg(2, 19, 2); b.add_reg(5, 2, 5)
    b.movz(3, 1, w=True); b.and_reg(3, 10, 3, w=True); b.add_reg(1, 1, 3, w=True); b.lsr_imm(3, 23, 1, w=True); b.sub_imm(3, 3, 1, w=True)
    b.cmp_reg(1, 3, w=True); b.csel(1, 1, 3, 9, w=True); b.mul(6, 1, 0); b.add_reg(6, 2, 6)                                                                # x5, x6 = AO rows
    b.sub_imm(3, 9, 2, w=True); b.adr(2, "p11b_t"); b.add_reg(2, 2, 3, lsl=5); b.ldp_q(30, 31, 2, 0); b.movz(12, 8, w=True); b.emit(0x1AC92400 | 12 << 5 | 12, "lsr w12, w12, w9"); b.lsl_imm(12, 12, 1, w=True); KW(15, 18.0, 1 / 255.0, 1 / SCALE, 0, 0, 0, 0, 0); KH(29, 65025.0)
    b.mov(11, 26, w=True)
    b.label("p11a_x")
    PF = not e["IS_N1X"]                                                    # depth and colours, four rows on
    b.add_reg(1, 21, 14)
    if PF: b.add_reg(0, 1, 22, lsl=4); b.prfm_imm(0, 0, 0)
    b.ldp_q(0, 1, 1, 0); K(2, 40.0); b.vfmin(0, 0, 2); b.vfmin(1, 1, 2); b.vfcvtn_4h(16, 0); cvtn2(16, 1); KH(0, 0.06); fmax(17, 16, 0); recpe(17, 17); mul_el(17, 17, 15, 0)
    for v in (18, 19, 20): movi0(v)
    KH(21, 1e-4); KH(23, 1.0)
    for r in (0, 1):
        for p in range(4): ldrd(p, 13, r * ROW + p * P)
        for s in (0, 1):
            for p in range(4): b.vtbl_16b(4 + p, p, 30 + s)
            sub(8, 7, 16); mul(8, 8, 17); mov(9, 23); mla(9, 8, 8); recpe(9, 9); mul(9, 9, 24 + 2 * r + s); add(21, 21, 9)
            for p in range(3): mla(18 + p, 4 + p, 9)
    recpe(9, 21); recps(8, 21, 9); mul(9, 9, 8); mul_el(9, 9, 15, 2)
    b.add_reg(1, 20, 14)
    if PF: b.add_reg(0, 1, 22, lsl=4); b.prfm_imm(0, 0, 0)
    b.ldp_q(0, 1, 1, 0)
    for v, c in ((10, 2), (11, 1), (12, 0)): KB(2, *[x for i in range(8) for x in (4 * i + c, 255)]); tbl2(v, 0, 2); ucvtf(v, v)
    b.cbz(7, "p11a_noao", w=True)
    b.lsr_imm(0, 11, 1, w=True); b.ldr_d_reg(4, 5, 0); b.ldr_d_reg(5, 6, 0); b.vurhadd_16b(4, 4, 5); b.vext_16b(5, 4, 4, 1)
    b.add_imm(0, 11, 8, w=True); b.cmp_reg(0, 22, w=True); b.bcc("lo", "p11a_aoin"); u(0x6E070400 | 3 << 11 | 4 << 5 | 5, "mov v5.b[3], v4.b[3]"); b.label("p11a_aoin")   # last column: nothing to the right
    b.vurhadd_16b(5, 4, 5); b.vzip1_16b(4, 4, 5); b.vuxtl_8h(4, 4); ucvtf(4, 4); mul_el(4, 4, 15, 1)
    for v in (10, 11, 12): mul(v, v, 4)
    b.label("p11a_noao"); KH(3, 255.0); KH(14, 0.01)
    for v, a in ((10, 18), (11, 19), (12, 20)):
        mul(a, a, 9); mov(5, 14); mla(5, v, v); sub(6, 29, 5); mla(5, 6, a); fmin(5, 5, 29)                                                                   # screen in linear light: never clips, dark areas gain most
        rsqrte(6, 5); mul(5, 5, 6); rsqrts(6, 5, 6); mov(v, 28); mla(v, 5, 6); fmin(v, v, 3); cvtzu(v, v)
    u(0x6F185400 | 11 << 5 | 12, "sli v12.8h, v11.8h, #8"); u(0x4F07B7E0 | 10, "orr v10.8h, #0xff, lsl #8")
    b.vzip1_8h(0, 12, 10); b.vzip2_8h(1, 12, 10)
    b.add_imm(0, 11, 7, w=True); b.cmp_reg(0, 24, w=True); b.bcc("gt", "p11a_half"); b.stp_q(0, 1, 1, 0)
    b.add_reg(13, 13, 12); b.add_imm(14, 14, 32); b.add_imm(11, 11, 8, w=True); b.cmp_reg(11, 24, w=True); b.bcc("le", "p11a_x"); b.b("p11a_ny")
    b.label("p11a_half"); b.str_q(0, 1, 0)
    b.label("p11a_ny"); b.add_imm(10, 10, 1, w=True); b.b("p11a_y")
    b.label("p11a_ret"); b.mov_imm32(0, FRAME); u(0x8B2063FF, "add sp, sp, x0"); b.ret()
    b.align(16); b.label("p11b_w"); 
    for n in (4, 8):
        L = [1 - ((k + n // 2) % n + 0.5) / n for k in range(8)]
        for ph in range(n):
            f1 = (ph + 0.5) / n
            for w in (1 - f1, f1): b.data(struct.pack("<8e", *[l * w for l in L]), "left"); b.data(struct.pack("<8e", *[(1 - l) * w for l in L]), "right")
    b.label("p11b_t")
    for n in (4, 8):
        for o in (0, 1): b.data(bytes(x for k in range(8) for x in (2 * ((k + n // 2) // n + o), 2 * ((k + n // 2) // n + o) + 1)), "cell of each pixel")
    b.label("p11b_d")
    for r in ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5)): b.data(struct.pack("<8e", *[(v + 0.5) / 16 for v in r * 2]), "ordered rounding")


def emit_header(b, e):
    """In vol_prepare, x1 = OFF_VOL, w5 = lamps: planes of FP16 cells, 4x4 pixels, from 1440p up 8x8 (still finer than what 720p gets). +4 row stride, +8 plane size, +12 log2 of the cell size"""
    st_ldr, PAD = e["st_ldr"], e["VOL_PAD"]
    st_ldr(6, e["ST_RENDER_W"], w=True); st_ldr(7, e["ST_RENDER_H"], w=True); b.mov_imm32(0, 2560); b.cmp_reg(6, 0, w=True); b.movz(9, 2, w=True); b.movz(0, 3, w=True); b.csel(9, 9, 0, 3, w=True); b.str_u(9, 1, 12, w=True)
    b.movz(0, 1, w=True); lslv(b, 0, 0, 9); b.sub_imm(0, 0, 1, w=True)
    for r in (6, 7): b.add_reg(r, r, 0, w=True); lsrv(b, r, r, 9)
    b.add_imm(8, 6, 2 * PAD + 16, w=True); b.lsr_imm(8, 8, 3, w=True); b.lsl_imm(8, 8, 4, w=True); b.add_imm(9, 7, 2 * PAD, w=True); b.mul(9, 9, 8); b.str_u(8, 1, 4, w=True); b.str_u(9, 1, 8, w=True)


def emit_guard(b, e):
    """depth 0 = next to no weight: four rows above and below, four columns left and right. x1 = OFF_VOL, x6, x7 = cells, x8 = stride, x9 = plane"""
    PAD = e["VOL_PAD"]; b.mov_imm64(0, e["VOL_PLANES"]); b.add_reg(10, 1, 0); b.add_reg(0, 9, 9, lsl=1); b.add_reg(10, 10, 0); b.emit(0x6F00E400, "movi v0.2d, #0")          # x10 = Z plane
    b.lsl_imm(11, 8, 2); b.sub_reg(12, 9, 11); b.add_reg(12, 10, 12)
    b.mov(13, 10); b.label("vlp_zt"); b.str_q(0, 13, 0); b.str_q(0, 12, 0); b.add_imm(13, 13, 16); b.add_imm(12, 12, 16); b.sub_imm(11, 11, 16); b.cbnz(11, "vlp_zt")
    b.add_reg(12, 10, 6, lsl=1); b.add_imm(12, 12, 2 * PAD); b.add_imm(11, 7, 2 * PAD, w=True)
    b.label("vlp_zs"); b.str_d(0, 10); b.str_d(0, 12); b.add_reg(10, 10, 8); b.add_reg(12, 12, 8); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "vlp_zs"); b.ret()


def emit_march(b, e):
    """Light scattered towards the eye along the middle ray of every cell of tile x26 .. x24, x28 .. x25, eight rays at a time. Every lamp on its own: five samples spread evenly in angle around it.
    What subtracts large numbers (closest approach) is FP32; from there on positions are relative to that point and FP16 is plenty."""
    F = fp16(b); add, sub, mul, mla, mls, fmax, fmin, recps, rsqrts, recpe, rsqrte, cmgt, fabs, mul_el, mla_el = (F[n] for n in "add sub mul mla mls fmax fmin recps rsqrts recpe rsqrte cmgt fabs mul_el mla_el".split())
    KW, KH = pool16(b, e); K, KI, st_ldr, st_s, PAD, N = e["K"], e["KI"], e["st_ldr"], e["st_ldr_s"], e["VOL_PAD"], e["VOL_STEPS"]; u = b.emit; mov = lambda d, s: b.vorr(d, s, s); movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0")
    cvt = lambda d, n, hi: b.vfcvtn2_8h(d, n) if hi else b.vfcvtn_4h(d, n); T = {n: 32 * i for i, n in enumerate("DX DZ I2 ID DL Z T0 S0 S1 S2".split())}; FR = 336
    ld = lambda v, n, h: b.ldr_q(v, 31, T[n] + 16 * h); st = lambda v, n, h: b.str_q(v, 31, T[n] + 16 * h)
    hdup = lambda d, n, i: u(0x4E020400 | i << 18 | n << 5 | d, f"dup v{d}.8h, v{n}.h[{i}]")
    b.label("p11_march"); b.mov_imm64(12, e["OFF_VOL"]); b.add_reg(12, 19, 12); b.ldr_u(13, 12, 0, w=True); b.cbnz(13, "p11m_go"); b.ret()
    b.label("p11m_go"); b.sub_imm(31, 31, FR)
    if e["IS_N1X"]: b.sve_ptrue_s(0)
    b.ldr_u(14, 12, 4, w=True); b.ldr_u(15, 12, 8, w=True); b.ldr_u(16, 12, 12, w=True)                      # stride, plane size, log2 cell
    lsrv(b, 10, 28, 16)                                                      # w10 = cell row
    b.label("p11m_y"); lslv(b, 0, 10, 16); b.cmp_reg(0, 25, w=True); b.bcc("gt", "p11m_ret"); b.movz(2, 1, w=True); lslv(b, 2, 2, 16); b.lsr_imm(2, 2, 1, w=True); b.add_reg(0, 0, 2, w=True)
    b.sub_imm(1, 23, 1, w=True); b.cmp_reg(0, 1, w=True); b.csel(0, 0, 1, 9, w=True)
    b.mul(9, 0, 22, w=True); b.scvtf_s_w(0, 0); b.load_f32(1, 0.5, tmp_w=0); b.fadd(0, 0, 1); st_s(1, e["ST_CY"]); b.fsub(0, 1, 0); st_s(1, e["ST_FOCAL_Y"]); b.fdiv(0, 0, 1)      # Yd
    st_s(1, e["ST_CAM_COSP"]); st_s(2, e["ST_CAM_SINP"]); b.fmadd(3, 0, 2, 1); b.dup_4s_s(15, 3); b.str_q(15, 31, 320); b.fmul(4, 0, 1); b.fsub(4, 4, 2); b.dup_4s_s(21, 4)       # v15 = horizontal forward part, v21 = Dy
    lsrv(b, 11, 26, 16)                                                      # w11 = cell column
    b.label("p11m_x"); lslv(b, 0, 11, 16); b.cmp_reg(0, 24, w=True); b.bcc("gt", "p11m_ny"); b.dup_4s(3, 0); b.adr(1, "p11m_ix"); b.sub_imm(2, 16, 2, w=True); b.add_reg(1, 1, 2, lsl=5); b.ldp_q(4, 5, 1, 0)
    b.sub_imm(0, 22, 1, w=True); b.dup_4s(6, 0); b.dup_4s(7, 9); st_s(8, e["ST_CX"]); b.dup_4s_s(8, 8); st_s(9, e["ST_FOCAL_X"]); b.load_f32(10, 1.0, tmp_w=0); b.fdiv(9, 10, 9); st_s(10, e["ST_SINY"]); st_s(11, e["ST_COSY"])
    b.ldr_q(15, 31, 320); b.adr(0, "p1_sm_fps"); b.ldr_q(12, 0, 0); b.ldr_q(13, 0, 16); b.ldr_q(14, 0, 32)
    for h, o in ((0, 4), (1, 5)):
        b.vadd_4s(o, o, 3); b.vsmin_4s(o, o, 6); b.vscvtf_4s(1, o); K(2, 0.5); b.vfadd(1, 1, 2); b.vfsub(1, 1, 8); b.vfmul_el(1, 1, 9, 0)                  # Xd
        b.vadd_4s(o, o, 7)
        if e["IS_N1X"]: b.sve_ld1w_uxtw_lsl2(24, 0, 21, o)
        else:
            for d in (0, 1): b.umov_d(0, o, d); b.lsr_imm(1, 0, 32); [u(0xBC605800 | r << 16 | 21 << 5 | t, f"ldr s{t}, [x21, w{r}, uxtw #2]") for r, t in ((0, 24 + 2 * d), (1, 25 + 2 * d))]
            b.vzip1_4s(24, 24, 25); b.vzip1_4s(26, 26, 27); b.vtrn1_2d(24, 24, 26)
        K(2, 40.0); b.vfmin(24, 24, 2); st(24, "Z", h); cvt(20, 24, h)                  # depth of the surface
        b.vfmul_el(16, 1, 11, 0); b.vfmla_el(16, 15, 10, 0); b.vfmul_el(18, 15, 11, 0); b.vfmls_el(18, 1, 10, 0); st(16, "DX", h); st(18, "DZ", h)               # direction per unit of depth
        b.vfmul(19, 16, 16); b.vfmla(19, 21, 21); b.vfmla(19, 18, 18); b.vfrsqrte(25, 19); b.vfmul(0, 25, 25); b.vfrsqrts(0, 0, 19); b.vfmul(25, 25, 0); st(25, "ID", h); b.vfmul(0, 25, 25); st(0, "I2", h); b.vfmul(0, 19, 25); st(0, "DL", h)
        for i in range(3): b.vfmul_el(0, 16, 12, i); b.vfmla_el(0, 21, 13, i); b.vfmla_el(0, 18, 14, i); st(0, f"S{i}", h)
        cvt(28, 16, h); cvt(29, 18, h)
    mov(16, 28); mov(17, 29); b.vfcvtn_4h(18, 21); b.vtrn1_2d(18, 18, 18)                                                                                 # v16..v18 = Dx, Dz, Dy in FP16
    b.movz(0, 3, w=True); b.and_reg(0, 10, 0, w=True); b.adr(1, "p11m_di"); b.add_reg(1, 1, 0, lsl=4); b.ldr_q(19, 1, 0)                                      # v19 = sample offset
    for v in (22, 23, 24): movi0(v)
    b.add_imm(1, 12, 64); b.mov(2, 13, w=True)
    b.label("p11m_light"); b.ldr_q(31, 1, 0); b.ldr_q(14, 1, 16); b.ldr_q(30, 1, 32)                                                                     # x y z half-length | r g b 1/r^2 | cone, scale, reach^2, shadow
    b.vfmul(6, 31, 31); b.fmov_s_s(7, 6); b.dup_s_el(8, 6, 1); b.fadd(7, 7, 8); b.dup_s_el(8, 6, 2); b.fadd(7, 7, 8); b.dup_4s_s(10, 7); b.dup_4s_el(11, 30, 2); movi0(12)
    H = ((0, 1, 2), (3, 4, 5))
    for h, (t0, hc, m2) in enumerate(H):
        ld(6, "DX", h); ld(7, "DZ", h); ld(8, "I2", h); b.vfmul_el(9, 6, 31, 0); b.vfmla_el(9, 21, 31, 1); b.vfmla_el(9, 7, 31, 2)
        b.vfmul(t0, 9, 8); mov(m2, 10); b.vfmls(m2, 9, t0); b.vfmax(m2, m2, 12); b.vfsub(hc, 11, m2)                                                        # closest approach: depth, squared distance; what is left of the lamp's reach
    b.vfmax(6, 1, 4); b.fmaxv_4s(6, 6); b.fcmp_zero(6); b.bcc("le", "p11m_lnx")
    TA, TB, BX, BY, BZ, HD, IH = 25, 26, 27, 28, 29, 12, 13
    for h, (t0, hc, m2) in enumerate(H):
        ld(7, "ID", h); K(6, 1e-6); b.vfmax(hc, hc, 6); b.vfrsqrte(9, hc); b.vfmul(hc, hc, 9); b.vfmul(hc, hc, 7)                                            # half chord in depth
        K(6, 0.20); b.vfadd(m2, m2, 6); b.vfrsqrte(9, m2); b.vfmul(10, 9, 9); b.vfrsqrts(10, 10, m2); b.vfmul(9, 9, 10); b.vfmul(m2, m2, 9)                    # v9 = 1/h, m2 = h
        cvt(IH, 9, h); b.vfmul(m2, m2, 7); cvt(HD, m2, h); ld(8, "DL", h); b.vfmul(9, 9, 8); K(6, 0.15); b.vfsub(10, t0, hc); b.vfmax(10, 10, 6); b.vfadd(hc, t0, hc); ld(8, "Z", h); b.vfmin(hc, hc, 8)
        M = 11 if h else 15; b.vfcmgt(M, hc, 10); b.vfmax(hc, hc, 10); b.vfsub(10, 10, t0); b.vfmul(10, 10, 9); cvt(TA, 10, h); b.vfsub(hc, hc, t0); b.vfmul(hc, hc, 9); cvt(TB, hc, h)
        ld(6, "DX", h); ld(7, "DZ", h); st(t0, "T0", h)
        for i, (B, d) in enumerate(((BX, 6), (BY, 21), (BZ, 7))): b.dup_4s_el(8, 31, i); b.vfmls(8, d, t0); cvt(B, 8, h)                                       # lamp seen from the closest point
    b._v3(0x4E401800, "uzp1.8h", 15, 15, 11)
    b.umaxv_4s(0, 15); b.fmov_w_s(0, 0); b.cbz(0, "p11m_lnx", w=True); b.ldr_u(4, 1, 44, w=True)

    def atan(d, s):
        """|error| < 2e-3; v0..v4"""
        fabs(0, s); KH(1, 1.0); cmgt(2, 0, 1); fmax(1, 0, 1); recpe(3, 1); recps(4, 1, 3); mul(3, 3, 4); b.vbit(0, 3, 2); mul(1, 0, 0)
        KH(3, ATAN[3]); KH(4, ATAN[2]); mla(4, 3, 1); KH(3, ATAN[1]); mla(3, 4, 1); KH(4, ATAN[0]); mla(4, 3, 1); mul(0, 0, 4)
        KH(1, 1.5707963); sub(1, 1, 0); b.vbit(0, 1, 2); KI(1, 0x80008000); mov(d, 0); b.vbit(d, s, 1)
    atan(5, TA); atan(6, TB); sub(6, 6, 5); b.vand(6, 6, 15); KH(0, 1.0 / N); mul(26, 6, 0); mov(25, 5); mla(25, 26, 19); mul(15, 26, IH)                        # v25 = angle, v26 = step, v15 = weight of the sum
    movi0(11); b.movz(3, N, w=True); b.vfcvtn_4h(10, 14); hdup(9, 10, 3); b.vfcvtn_4h(7, 31); hdup(7, 7, 3); u(0x6EF8F800 | 7 << 5 | 8, "fneg v8.8h, v7.8h")
    KH(14, SCALE); mul(14, 10, 14); b.vfcvtn_4h(10, 30); mov(30, 9); mov(9, 10)                                                                       # v14 = r g b, v9 = cone, scale, v30 = 1/r^2, v7, v8 = +- half length
    b.label("p11m_step")
    KH(0, 0.5); mul(0, 25, 0); mul(1, 0, 0); KH(2, TAN[2]); KH(3, TAN[1]); mla(3, 2, 1); KH(2, TAN[0]); mla(2, 3, 1); mul(0, 0, 2); add(25, 25, 26)                # tan of half the angle
    KH(1, 1.0); mls(1, 0, 0); KH(2, 0.01); fmax(1, 1, 2); recpe(2, 1); recps(3, 1, 2); mul(2, 2, 3); add(0, 0, 0); mul(0, 0, 2); mul(5, 0, HD)                      # v5 = depth from the closest point
    mov(0, BX); mls(0, 16, 5); mov(1, BY); mls(1, 18, 5); mov(2, BZ); mls(2, 17, 5)                                                                      # to the lamp
    KH(3, 0.20); mla(3, 0, 0); mla(3, 1, 1); mla(3, 2, 2); fmin(4, 2, 7); fmax(4, 4, 8); sub(2, 2, 4); mul(4, 0, 0); mla(4, 1, 1); mla(4, 2, 2)                  # v3 = what the sampling divides out, v4 = squared distance to the tube
    KH(2, 1.0); mov(0, 2); mls(0, 4, 30); movi0(6); fmax(0, 0, 6); mul(0, 0, 0); mul(0, 0, 3); KH(3, 0.20); add(4, 4, 3); recpe(3, 4); mul(0, 0, 3)
    rsqrte(3, 4); mul(3, 3, 1); hdup(4, 9, 0); sub(3, 3, 4); mul_el(3, 3, 9, 1); fmax(3, 3, 6); fmin(3, 3, 2); KH(4, 3.0); sub(4, 4, 3); sub(4, 4, 3); mul(3, 3, 3); mul(3, 3, 4); mul(0, 0, 3)   # smooth cone
    b.cbz(4, "p11m_lit", w=True)
    b.mov_imm64(5, e["OFF_SMAP"]); b.add_reg(5, 19, 5)
    for h, M in ((0, 13), (1, 10)):
        (b.vfcvtl2_4s if h else b.vfcvtl_4s)(1, 5); ld(2, "T0", h); b.vfadd(1, 1, 2); b.ldr_q(6, 12, 16)
        for i, v in enumerate((2, 3, 4)): b.dup_4s_el(v, 6, i); ld(31, f"S{i}", h); b.vfmla(v, 31, 1)
        b.vfcvtms_4s(2, 2); b.vfcvtms_4s(3, 3); KI(6, 1023); movi0(31); b.vsmax_4s(2, 2, 31); b.vsmin_4s(2, 2, 6); b.vsmax_4s(3, 3, 31); b.vsmin_4s(3, 3, 6); b.vshl_4s(3, 3, 10); b.vorr(2, 2, 3)
        if e["IS_N1X"]: b.sve_ld1w_uxtw_lsl2(3, 0, 5, 2)
        else:
            for d, t in ((0, 3), (1, 31)): b.umov_d(0, 2, d); b.lsr_imm(6, 0, 32); [u(0xBC605800 | r << 16 | 5 << 5 | v, f"ldr s{v}, [x5, w{r}, uxtw #2]") for r, v in ((0, t), (6, 6))]; b.vzip1_4s(t, t, 6)
            b.vtrn1_2d(3, 3, 31)
        K(6, 0.05); b.vfadd(4, 4, 6); b.vfcmge(M, 4, 3)
    b._v3(0x4E401800, "uzp1.8h", 1, 13, 10); b.vand(0, 0, 1)
    b.label("p11m_lit"); add(11, 11, 0); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "p11m_step", w=True)
    mul(11, 11, 15)
    for i, v in enumerate((22, 23, 24)): mla_el(v, 11, 14, i)
    b.label("p11m_lnx"); b.add_imm(1, 1, 64); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "p11m_light", w=True)
    KH(0, 4040.0); b.add_imm(0, 10, PAD, w=True); b.mul(0, 0, 14); b.add_reg(0, 0, 11, lsl=1); b.add_imm(0, 0, 2 * PAD); b.add_imm(0, 0, e["VOL_PLANES"] >> 12, shift12=1); b.add_reg(0, 12, 0)
    for v in (22, 23, 24, 20): (fmin(v, v, 0) if v != 20 else None); b.str_q(v, 0, 0); b.add_reg(0, 0, 15)
    b.add_imm(11, 11, 8, w=True); b.b("p11m_x")
    b.label("p11m_ny"); b.add_imm(10, 10, 1, w=True); b.b("p11m_y"); b.label("p11m_ret"); b.add_imm(31, 31, FR); b.ret()
    b.align(16); b.label("p11m_ix")
    for sh in (2, 3): b.data(struct.pack("<8I", *[(k << sh) + (1 << sh - 1) for k in range(8)]), "middle of the cells")
    b.label("p11m_di")
    for r in ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5)): b.data(struct.pack("<8e", *[(v + 0.5) / 16 for v in r * 2]), "sample offset of the 4x4 cell pattern")
