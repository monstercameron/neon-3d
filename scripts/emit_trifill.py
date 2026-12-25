#!/usr/bin/env python3
"""
A triangle enters the cache of the shading phase (AArch64 machine code, Oryon): what its three corners bring along is turned from one record per corner into one vector
per quantity and scaled, four numbers at a time. Same sums as the scalar code that the N1X keeps, bit for bit.
"""


def _ops(b):
    b.ldr_q16 = lambda t, n, m: b.emit(0x3CE05800 | m << 16 | n << 5 | t, f"ldr q{t}, [x{n}, w{m}, uxtw #4]")
    b.stu_q = lambda t, n, o: b.emit(0x3C800000 | (o & 0x1FF) << 12 | n << 5 | t, f"stur q{t}, [x{n}, #{o}]") if o % 16 or o < 0 else b.str_q(t, n, o)


def store(b, v, o):
    """v(v).4s -> [x24, #o]: o may lie beyond the reach of STUR"""
    if o < 256 or o % 16 == 0: b.stu_q(v, 24, o)
    else: b.add_imm(0, 24, o); b.str_q(v, 0, 0)


def emit_corners(b, e, no_pos):
    """w1..w3 = corners, w5 = object, s9 = 1 / area. Goes to no_pos if nobody asks for positions. Clobbers x0, v0..v7, v10..v17. A store writes a fourth, worthless number: ascending order puts it right"""
    _ops(b); T = e; C = (1, 2, 3)
    def load(arr):
        b.mov_imm64(0, T[arr]); b.add_reg(0, 19, 0)
        for v, r in zip((10, 11, 12), C): b.ldr_q16(v, 0, r)
    def turn(lo, hi):
        """x, y (, z, w) of the corners in v10..v12 -> v(lo).., scaled"""
        if lo: b.vzip1_4s(13, 10, 12); b.vzip1_4s(14, 11, 11); b.vzip1_4s(lo[0], 13, 14); b.vzip2_4s(lo[1], 13, 14)
        if hi: b.vzip2_4s(13, 10, 12); b.vzip2_4s(14, 11, 11)
        if hi and hi[0] is not None: b.vzip1_4s(hi[0], 13, 14)
        if hi and hi[1] is not None: b.vzip2_4s(hi[1], 13, 14)
        for v in (*lo, *hi):
            if v is not None: b.vfmul_el(v, v, 9, 0)
    def over_z():
        if e["IS_N1X"]: return       # there they come divided
        for k, v in enumerate((10, 11, 12)): b.vfmul_el(v, v, 15, k)
    load("OFF_XFORM"); turn((), (None, 0)); store(b, 0, T["TC_U0"]); e["IS_N1X"] or b.vzip1_4s(15, 13, 14)       # v15 = 1/z of the corners: normals and light space come undivided
    load("OFF_WNORM"); over_z(); turn((1, 2), (3, 0))
    for v, o in ((0, "TC_V0"), (1, "TC_NX0"), (2, "TC_NY0"), (3, "TC_NZ0")): store(b, v, T[o])
    load("OFF_SM_P" if e["IS_N1X"] else "OFF_SM_VTX"); over_z(); turn((0, 1), (2, None))
    for v, o in ((0, "TC_SMX0"), (1, "TC_SMY0"), (2, "TC_SMZ0")): store(b, v, T[o])
    b.str_u(5, 24, T["TC_OBJID"], w=True)
    load("OFF_PREV_XY"); turn((0, 1), (2, None)); store(b, 0, T["TC_PX0"]); store(b, 1, T["TC_PY0"]); store(b, 2, T["TC_PZ0"])
    st_ldr = e["st_ldr"]; b.ldr_u(0, 31, T["SP_LMASK"], w=True); st_ldr(5, T["ST_NRM_ON"], w=True); b.orr_reg(0, 0, 5, w=True); st_ldr(5, T["ST_FPS_ON"], w=True); b.orr_reg(0, 0, 5, w=True); b.cbz(0, no_pos)
    load("OFF_WPOS"); b.ldr_q(0, 24, T["TC_IZ0"])
    for k, v in enumerate((10, 11, 12)): b.vfmul_el(13 + k, v, 0, k)
    for k, o in enumerate(("TC_WX0", "TC_WX1", "TC_WX2")): b.stu_q(13 + k, 24, T[o])
    b.mov_imm64(0, T["OFF_WPOS"]); b.add_reg(0, 19, 0)


def emit_uv(b, e):
    """-> s12, s13 = u, v of corner 0, s14..s17 = du1, dv1, du2, dv2. Clobbers v9..v11, v20..v22"""
    T = e; ld = lambda v, o: b.emit(0x3CC00000 | o << 12 | 24 << 5 | v, f"ldur q{v}, [x24, #{o}]")
    ld(9, T["TC_IZ0"]); ld(20, T["TC_U0"]); ld(21, T["TC_V0"]); b.vfrecpe(10, 9); b.vfrecps(11, 9, 10); b.vfmul(10, 10, 11); b.vfmul(12, 20, 10); b.vfmul(13, 21, 10)
    b.dup_4s_el(20, 12, 0); b.vfsub(20, 12, 20); b.dup_4s_el(21, 13, 0); b.vfsub(21, 13, 21); b.dup_s_el(14, 20, 1); b.dup_s_el(16, 20, 2); b.dup_s_el(15, 21, 1); b.dup_s_el(17, 21, 2)


def emit_gradients(b, e):
    """s18 = 8192 -> TC_G = u/z, v/z, 1/z times the steps to the right and down. Clobbers x0, v9..v11, v20..v28"""
    T = e; ld = lambda v, o: b.emit(0x3CC00000 | o << 12 | 24 << 5 | v, f"ldur q{v}, [x24, #{o}]")
    ld(20, T["TC_U0"]); ld(21, T["TC_V0"]); ld(22, T["TC_IZ0"]); ld(23, T["TC_DX0"]); b.emit(0xFD400000 | T["TC_DX2"] // 8 << 10 | 24 << 5 | 24, "ldr d24, [x24, #40]"); assert T["TC_DX2"] == 40
    b.vtrn1_2d(9, 23, 23); b.vtrn2_2d(10, 23, 23); b.vtrn1_2d(11, 24, 24)
    b.vzip1_4s(25, 20, 21); b.vzip2_4s(26, 20, 21); b.vzip1_4s(27, 25, 25); b.vzip2_4s(28, 25, 25); b.vzip1_4s(26, 26, 26)
    b.vfmul(27, 27, 9); b.vfmla(27, 28, 10); b.vfmla(27, 26, 11); b.vfmul_el(27, 27, 18, 0)
    b.vfmul_el(25, 9, 22, 0); b.vfmla_el(25, 10, 22, 1); b.vfmla_el(25, 11, 22, 2); b.vfmul_el(25, 25, 18, 0)
    b.add_imm(0, 24, T["TC_G"]); b.str_q(27, 0, 0); b.emit(0xFD000000 | 2 << 10 | 0 << 5 | 25, "str d25, [x0, #16]")
