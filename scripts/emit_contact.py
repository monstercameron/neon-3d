#!/usr/bin/env python3
"""
First person: contact shadows, eight half-res pixels at a time in FP16 (AArch64 machine code, Oryon).

Eight steps through the depth buffer towards the key light. A sample occludes when it is nearer than the ray and nearer than the pixel's own surface carried on along its
slope (no self-shadowed slants), but not more than 20 cm in front (then it is something else passing by). The result darkens the AO texel, so it lands under haze,
reflections and TAA. With d the direction of the pixel and z its depth, the ray z d + t L is t F (L - Lz d) / (z + t Lz) half-res pixels away: no differences of large numbers.
"""
from emit_air import fp16, pool16


def emit_contact(b, e):
    """tile: x26 .. x25 = columns, x28 .. x12 = rows; x20 = AO, x21 = half depth, x22, x23 = width, last row, x13 = depth stride; s12..s14 = light, s15 = focal length"""
    F = fp16(b); add, sub, mul, mla, fmax, fmin, recps, recpe, cmgt, rintm, cvtzs, cvtzu, fabs, ucvtf, scvtf, mul_el, mla_el = (F[n] for n in "add sub mul mla fmax fmin recps recpe cmgt rintm cvtzs cvtzu fabs ucvtf scvtf mul_el mla_el".split())
    KW, KH = pool16(b, e); u = b.emit; v3 = b._v3; st_s = e["st_ldr_s"]; VM = e["VM_SLICE"]; mov = lambda d, s: b.vorr(d, s, s); movi0 = lambda d: u(0x6F00E400 | d, f"movi v{d}.2d, #0")
    addh = lambda d, n, m: v3(0x4E608400, "add.8h", d, n, m); smax, smin = (lambda d, n, m: v3(0x4E606400, "smax.8h", d, n, m)), (lambda d, n, m: v3(0x4E606C00, "smin.8h", d, n, m))
    ldur = lambda t, n, o: u(0x3CC00000 | (o & 0x1FF) << 12 | n << 5 | t, f"ldur q{t}, [x{n}, #{o}]"); toh = lambda d, n: (b.vfcvtn_4h(d, n), b.vtrn1_2d(d, d, d))
    b.adr(17, "p4q_pool")
    toh(12, 12); toh(13, 13); toh(14, 14); b.dup_4s_s(15, 15); toh(15, 15)       # light, focal length: scalars were in lane 0
    for v in (12, 13, 14): u(0x4E020400 | v << 5 | v, f"dup v{v}.8h, v{v}.h[0]")
    u(0x4E020400 | 15 << 5 | 15, "dup v15.8h, v15.h[0]"); KH(31, 1.0); b.adr(9, "p9c_t"); b.ldp_q(10, 11, 9, 0)                                              # v10 = distances, v11 = weights of the steps
    b.dup_8h(25, 22); movi0(24); b.sub_imm(0, 22, 1, w=True); b.dup_8h(26, 0); b.dup_8h(27, 23)
    b.mov(7, 28, w=True)
    b.label("p9c_y"); b.cmp_reg(7, 12, w=True); b.bcc("hs", "p9c_done")
    b.mul(11, 7, 13); b.add_reg(11, 11, 21); b.mul(10, 7, 22); b.add_reg(10, 10, 20)                                                                     # x11 = depth row, x10 = AO row
    b.sub_imm(0, 7, 1, w=True); b.cmp_imm(7, 0, w=True); b.csel(0, 31, 0, 0, w=True); b.mul(0, 0, 13); b.add_reg(5, 0, 21)                               # row above
    b.add_imm(0, 7, 1, w=True); b.cmp_reg(0, 23, w=True); b.csel(0, 23, 0, 12, w=True); b.mul(0, 0, 13); b.add_reg(6, 0, 21)                             # row below
    b.lsl_imm(0, 7, 1, w=True); b.add_imm(0, 0, 1, w=True); b.scvtf_s_w(4, 0); st_s(5, e["ST_CY"]); b.fsub(4, 5, 4); st_s(5, e["ST_FOCAL_Y"]); b.fdiv(4, 4, 5); b.dup_4s_s(4, 4); toh(4, 4)
    mul(4, 4, 14); sub(4, 4, 13); mul(23, 4, 15)                                # v23 = F (Yd Lz - Ly), down
    b.dup_8h(28, 7); b.mov(8, 26, w=True)
    b.label("p9c_x"); b.add_imm(0, 8, 8, w=True); b.cmp_reg(0, 25, w=True); b.bcc("hi", "p9c_ny"); b.add_reg(16, 11, 8, lsl=1); b.ldr_q(0, 16, 0)
    b.vfcvtl_4s(1, 0); b.vfcvtl2_4s(2, 0); b.vfmin(1, 1, 2); b.fminv_4s(1, 1); b.load_f32(2, 9.5, tmp_w=0); b.fcmp(1, 2); b.bcc("gt", "p9c_nx")
    ldur(1, 16, -2); ldur(2, 16, 2); b.add_reg(0, 5, 8, lsl=1); b.ldr_q(3, 0, 0); b.add_reg(0, 6, 8, lsl=1); b.ldr_q(4, 0, 0)
    for a_, b_ in ((1, 2), (3, 4)): sub(5, 0, a_); sub(6, b_, 0); fabs(7, 5); fabs(8, 6); cmgt(7, 7, 8); b.vbsl(7, 6, 5); mov(a_, 7)                          # slope: the smaller of the two one-sided differences
    mov(22, 1); mov(21, 3); KH(9, 0.95 * VM); cmgt(9, 9, 0); mov(20, 31); KH(1, VM); b.vbit(20, 1, 9)                                                    # v22, v21 = dz/dx, dz/dy; v20 = depth scale (viewmodel slice)
    KH(1, 0.004); mul(19, 20, 1); KH(1, 0.0028); mla(19, 0, 1); KH(1, 0.0011); mul(18, 0, 1)                                                             # tolerance = v19 + v18 |shift|
    b.dup_4s(1, 8); e["KV"](2, 0, 1, 2, 3, fmt="I"); b.vadd_4s(1, 1, 2); e["KI"](2, 4); b.vadd_4s(2, 1, 2); v3(0x4E401800, "uzp1.8h", 29, 1, 2)      # v29 = hx
    st_s(5, e["ST_CX"]); st_s(6, e["ST_FOCAL_X"]); b.load_f32(7, 1.0, tmp_w=0); b.fdiv(6, 7, 6); b.dup_4s_s(5, 5)
    for v in (1, 2): b.vscvtf_4s(v, v); b.vfadd(v, v, v); e["K"](7, 1.0); b.vfadd(v, v, 7); b.vfsub(v, v, 5); b.vfmul_el(v, v, 6, 0)
    b.vfcvtn_4h(16, 1); u(0x4E216800 | 2 << 5 | 16, "fcvtn2 v16.8h, v2.4s"); mul(16, 16, 14); sub(16, 12, 16); mul(16, 16, 15); mul(16, 16, 20)           # v16 = F (Lx - Xd Lz) scale, right
    mul(17, 23, 20); mul(9, 14, 20); KH(1, 0.20); mul(20, 20, 1); movi0(30)                                               # v17 = down, v9 = Lz scale, v20 = 20 cm, v30 = shadow
    for i in range(8):
        mov(1, 0); mla_el(1, 9, 10, i); KH(2, 0.03); fmax(1, 1, 2); recpe(2, 1); recps(3, 1, 2); mul(2, 2, 3); mul_el(2, 2, 10, i)                              # v1 = depth of the ray, v2 = t / it
        KH(3, 0.5); mov(4, 3); mla(3, 16, 2); mla(4, 17, 2); rintm(3, 3); rintm(4, 4); mov(8, 0); mla(8, 22, 3); mla(8, 21, 4)                                 # shift; v8 = own surface carried on
        fabs(5, 3); fabs(6, 4); add(5, 5, 6); cvtzs(3, 3); cvtzs(4, 4); addh(3, 3, 29); smax(3, 3, 24); smin(3, 3, 26); addh(4, 4, 28); smax(4, 4, 24); smin(4, 4, 27)
        for d, q in ((6, 0), (7, 1)): v3(0x6E60C000 if q else 0x2E60C000, "umull2.4s" if q else "umull.4s", d, 4, 25); v3(0x6E601000 if q else 0x2E601000, "uaddw2.4s" if q else "uaddw.4s", d, d, 3)
        for k, (v, d) in enumerate(((6, 0), (6, 1), (7, 0), (7, 1))):
            b.umov_d(0, v, d); b.lsr_imm(1, 0, 32)
            for j, r in enumerate((0, 1)):
                t = 2 if k + j == 0 else 3; u(0x7C605800 | r << 16 | 21 << 5 | t, f"ldr h{t}, [x21, w{r}, uxtw #1]")
                if k + j: u(0x6E000400 | ((2 * k + j) << 2 | 2) << 16 | t << 5 | 2, f"mov v2.h[{2 * k + j}], v{t}.h[0]")
        fmin(8, 8, 1); sub(8, 8, 2); mov(7, 19); mla(7, 18, 5); cmgt(7, 8, 7); sub(1, 1, 2); cmgt(1, 20, 1); b.vand(7, 7, 1)                                     # v2 = depth there
        u(0x4EF8C800 | 5 << 5 | 5, "fcmgt v5.8h, v5.8h, #0.0"); b.vand(7, 7, 5)                                                # not the pixel itself
        u(0x4E000400 | (i << 2 | 2) << 16 | 11 << 5 | 3, f"dup v3.8h, v11.h[{i}]"); b.vand(7, 7, 3); fmax(30, 30, 7)
    b.add_reg(0, 10, 8); b.ldr_d(1, 0); b.vuxtl_8h(1, 1); ucvtf(1, 1); sub(2, 31, 30); mul(1, 1, 2); cvtzu(1, 1); b.vxtn_8b(1, 1); b.str_d(1, 0)
    b.label("p9c_nx"); b.add_imm(8, 8, 8, w=True); b.b("p9c_x")
    b.label("p9c_ny"); b.add_imm(7, 7, 1, w=True); b.b("p9c_y")
    b.label("p9c_done"); b.ret()


def emit_steps(b, steps):
    import struct
    b.align(16); b.label("p9c_t"); b.data(struct.pack("<8e", *[t for t, w in steps]), "contact shadow: metres along the ray"); b.data(struct.pack("<8e", *[w for t, w in steps]), "weights")
