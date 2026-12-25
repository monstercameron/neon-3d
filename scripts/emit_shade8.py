#!/usr/bin/env python3
"""
First person, opaque surfaces: light eight pixels at a time in half precision (AArch64 machine code, Oryon; N1X keeps the four-pixel path).

Position, texture, normal and shadow stay in FP32, four pixels per group. What they yield goes into a record in FP16, and every second record sets off `s8`:
light probe, the sum of the materials, up to 20 lamps, tone curve and store for both groups at once. The two groups may belong to different triangles or lie anywhere
in the tile. Only the lamps care where they are: groups close together share the direction to every lamp, others get a pass each. Glass and cloth
stay on the old path.

Per worker, behind the triangle cache: REC (fields of 8 x FP16, first group in the low half) and LIST (the lamps of this tile: FP16, relative to the eye, eight per block).
"""
import struct
import emit_pack as PK
REC, LIST = 0xA, 0xB                                                       # x 4 KiB from the start of the worker's scratch memory
F = {n: 16 * i for i, n in enumerate("NX NY NZ AR AG AB AO RO ME VX VY VZ VIS NL GX".split())}
R_MASK, R_OFF, R_FULL, R_PHASE, R_N, R_TMP, R_POFF, R_PK = 240, 272, 288, 296, 304, 320, 448, 480
L_F = {n: 16 * i for i, n in enumerate("X Y Z IR2 R G B NCOS DX DY DZ SCALE".split())}; L_BLK = 192


def ops(b):
    v3 = lambda op, name: (lambda d, n, m: b._v3(op, name, d, n, m)); u = lambda op, name: (lambda d, n: b.emit(op | n << 5 | d, f"{name} v{d}, v{n}"))
    b.hrsqrts, b.haddp = v3(0x4EC03C00, "frsqrts.8h"), v3(0x6E401400, "faddp.8h")
    b.hcvtms = u(0x4E79B800, "fcvtms.8h"); b.hcmge_z = u(0x6EF8C800, "fcmge.8h #0")
    b.hsmax, b.hsmin = v3(0x4E606400, "smax.8h"), v3(0x4E606C00, "smin.8h"); b.huzp1 = v3(0x4E401800, "uzp1.8h")
    b.hshl = lambda d, n, s: b.emit(0x4F105400 | s << 16 | n << 5 | d, f"shl v{d}.8h, v{n}.8h, #{s}")
    b.hdup = lambda d, n, i: b.emit(0x4E000400 | (i << 2 | 2) << 16 | n << 5 | d, f"dup v{d}.8h, v{n}.h[{i}]")
    b.haddv = lambda d, n: b.emit(0x4E71B800 | n << 5 | d, f"addv h{d}, v{n}.8h")
    b.hmaxv = lambda d, n: b.emit(0x4E30F800 | n << 5 | d, f"fmaxv h{d}, v{n}.8h")
    b.hcmp = lambda n, m: b.emit(0x1EE02000 | m << 16 | n << 5, f"fcmp h{n}, h{m}"); b.hmul = lambda d, n, m: b.emit(0x1EE00800 | m << 16 | n << 5 | d, f"fmul h{d}, h{n}, h{m}")
    b.hcvt = lambda d, n: b.emit(0x1E23C000 | n << 5 | d, f"fcvt h{d}, s{n}"); b.str_h = lambda t, n, o: b.emit(0x7D000000 | (o // 2) << 10 | n << 5 | t, f"str h{t}, [x{n}, #{o}]")
    b.sd = lambda t, n, o: b.emit(0xFD000000 | (o // 8) << 10 | n << 5 | t, f"str d{t}, [x{n}, #{o}]")
    b.insd0 = lambda d, n: b.emit(0x6E080400 | n << 5 | d, f"mov v{d}.d[0], v{n}.d[0]")
    b.ldr_d_u3 = lambda t, n, m: b.emit(0xFC605800 | m << 16 | n << 5 | t, f"ldr d{t}, [x{n}, w{m}, uxtw #3]")
    b.tbz = lambda rt, bit, lbl: b.emit(0x36000000 | bit << 19 | rt, f"tbz w{rt}, #{bit}, {lbl}", ("b14", lbl)); b.tbnz = lambda rt, bit, lbl: b.emit(0x37000000 | bit << 19 | rt, f"tbnz w{rt}, #{bit}, {lbl}", ("b14", lbl))


def emit_list(b, e):
    """once per tile: w0 = lamp mask -> LIST. Clobbers x1..x3, x5, x6, x12, x14, x15, v0..v7. An unlit slot has colour 0"""
    ops(b); st = e["st_ldr_s"]; e["st_ldr"](1, e["ST_FPS_ON"], w=True); b.cbz(1, "s8l_skip", w=True); b.add_imm(14, 20, LIST, shift12=1); b.add_imm(1, 20, REC, shift12=1); b.str_u(31, 1, R_N, w=True)
    KZ = 7; b.emit(0x6F00E400 | KZ, "movi v7.2d, #0")
    for k in range(3 * L_BLK // 32): b.stp_q(KZ, KZ, 14, 32 * k)
    b.mov(3, 0, w=True); b.movz(12, 0, w=True); b.mov_imm64(5, e["OFF_LIGHTS"]); b.add_reg(5, 19, 5)
    for i, f in enumerate(("ST_PLR_X", "ST_PLR_Y", "ST_PLR_Z")): st(4 + i, e[f])
    b.load_f32(3, -1.0, tmp_w=1); b.load_f32(2, 1.0, tmp_w=1)
    b.label("s8l_lp"); b.cbz(3, "s8l_end", w=True)
    b.rbit(1, 3); b.clz(1, 1); b.sub_imm(2, 3, 1, w=True); b.and_reg(3, 3, 2, w=True); b.add_reg(6, 5, 1, lsl=6)
    b.lsr_imm(1, 12, 3, w=True); b.movz(2, L_BLK, w=True); b.mul(1, 1, 2, w=True); b.add_reg(15, 14, 1); b.movz(2, 7, w=True); b.and_reg(2, 12, 2, w=True); b.add_reg(15, 15, 2, lsl=1)
    for k in range(7):                                                      # position - eye, 1 / r^2, colour
        b.ldr_s(0, 6, 4 * k)
        if k < 3: b.fsub(0, 0, 4 + k)
        b.hcvt(0, 0); b.str_h(0, 15, 16 * k)
    b.ldr_s(0, 6, 28); b.fcmp(0, 3); b.bcc("lt", "s8l_omni"); b.fneg(0, 0); b.hcvt(0, 0); b.str_h(0, 15, L_F["NCOS"])
    for k in range(8, 12): b.ldr_s(0, 6, 4 * k); b.hcvt(0, 0); b.str_h(0, 15, 16 * k)
    b.b("s8l_nx"); b.label("s8l_omni"); b.hcvt(0, 2); b.str_h(0, 15, L_F["NCOS"]); b.str_h(0, 15, L_F["SCALE"])   # a cone that is always 1
    b.label("s8l_nx"); b.add_imm(12, 12, 1, w=True); b.b("s8l_lp")
    b.label("s8l_end"); b.add_imm(12, 12, 7, w=True); b.lsr_imm(12, 12, 3, w=True); b.add_imm(1, 20, REC, shift12=1); b.str_u(12, 1, R_N + 4, w=True); b.label("s8l_skip")


def emit_flush(b, e):
    """end of a tile: a single record left over"""
    e["st_ldr"](1, e["ST_FPS_ON"], w=True); b.cbz(1, "s8_noflush", w=True); b.add_imm(14, 20, REC, shift12=1); b.ldr_u(0, 14, R_N, w=True); b.cbz(0, "s8_noflush", w=True); b.str_u(31, 14, R_N, w=True); b.adr(17, "p4q_pool")
    b.emit(0x6F00E400, "movi v0.2d, #0"); b.str_q(0, 14, R_MASK + 16); b.str_u(31, 14, R_FULL + 4, w=True); b.str_u(31, 14, R_PK + 4, w=True); b.ldr_u(0, 14, R_OFF); b.str_u(0, 14, R_OFF + 8)
    for o in range(0, R_MASK, 16): b.ldr_q(0, 14, o); b.vtrn1_2d(0, 0, 0); b.str_q(0, 14, o)               # the other half is whatever the last user of this memory left: fill it with the same
    b.ldr_u(0, 14, R_PHASE, w=True); b.str_u(0, 14, R_PHASE + 4, w=True)
    b.bl("s8"); b.label("s8_noflush")


def emit_record(b, e):
    """v16..v18 = weights, v20..v22 = albedo, v23 = AO, v24 = roughness, v25 = metal, v26..v28 = N -> a record; every second one is lit. Ends the group"""
    ops(b); K, KI, KV, st_ldr, st_ldr_s, tri_interp, v_rcp, v_dot_k, nrm = (e[n] for n in "K KI KV st_ldr st_ldr_s tri_interp v_rcp v_dot_k v_norm3_fast".split())
    T = e; SUN = (0.16032, 0.96193, -0.22044)
    b.label("s8_rec"); b.ldr_u(1, 24, T["TC_OBJID"], w=True); b.tbnz(1, 8, "p4q_tbn_done")  # cloth
    K(0, 5.5 / 255.0); b.vfcmgt(0, 25, 0); K(1, 6.5 / 255.0); b.vfcmgt(1, 1, 25); b.vand(0, 0, 1); b.umaxv_4s(0, 0); b.fmov_w_s(0, 0); b.cbnz(0, "pk_glass", w=True)
    # a lamp is told by its material, before anti-aliasing touches the roughness: polished and not metal -> the sign of the AO (s8 looks at the colour)
    K(0, 0.18); b.vfcmge(0, 0, 24); K(1, 5.5 / 255.0); b.vfcmge(1, 1, 25); b.vand(0, 0, 1); b.vshl_4s(0, 0, 31); b.vorr(23, 23, 0)
    KI(0, 0)                                                                # specular anti-aliasing: the spread of the normals across the group widens the lobe
    for v in (26, 27, 28): b.vext_16b(1, v, v, 4); b.vfsub(1, v, 1); b.vfmla(0, 1, 1)
    g = e["SAA_GAIN"]; KV(1, g, g, g, 0.0); b.vfmul(0, 0, 1); b.vfaddp_4s(0, 0, 0); b.vfaddp_4s(0, 0, 0)
    # collected pixels are no neighbours (emit_pack.py): never less than what the curvature of the triangle makes of three steps to the right, |g z|^2 - (g z . N)^2
    b.ldr_q(1, 24, PK.TC_DN); b.vfmul_el(2, 26, 1, 0); b.vfmla_el(2, 27, 1, 1); b.vfmla_el(2, 28, 1, 2); b.dup_4s_el(3, 1, 3); b.vfmls(3, 2, 2); b.vfmul(1, 19, 19); b.vfmul(3, 3, 1); K(1, 3 * g); b.vfmul(3, 3, 1); b.vfmax(0, 0, 3)
    K(1, e["SAA_MAX"]); b.vfmin(0, 0, 1); b.vfmla(0, 24, 24); b.vfsqrt(24, 0)
    v_dot_k(14, 26, 27, 28, *SUN, 0); KI(0, 0); b.vfmax(14, 14, 0); b.vorr(15, 0, 0); b.vorr(8, 0, 0)                # NdotL; visibility, highlight
    for v, st_f, slot in ((4, "ST_PLR_X", "SP_PWX"), (5, "ST_PLR_Y", "SP_PWY"), (6, "ST_PLR_Z", "SP_PWZ")): st_ldr_s(v, T[st_f]); b.dup_4s_s(v, v); b.ldr_q(3, 31, T[slot]); b.vfsub(v, v, 3)
    b.vorr(29, 4, 4); b.vorr(30, 5, 5); b.vorr(31, 6, 6)                      # eye - P
    b.fmaxv_4s(1, 14); b.fcmp_zero(1); b.bcc("le", "s8r_store")
    tri_interp(0, T["TC_NX0"]); tri_interp(1, T["TC_NY0"]); tri_interp(2, T["TC_NZ0"]); v_dot_k(3, 0, 1, 2, *SUN, 4)      # shadow bias from the true surface: a bumpy one frays the edge
    K(0, 0.12); b.vfmax(0, 0, 3); v_rcp(1, 0, 2); b.vfmul(1, 1, 1); K(0, -0.999); b.vfadd(1, 1, 0); b.vfsqrt(1, 1); K(0, 0.052); K(13, 0.018); b.vfmla(13, 1, 0)
    for i, (n0, n1, n2) in enumerate((("TC_NX0", "TC_NX1", "TC_NX2"), ("TC_NZ0", "TC_NZ1", "TC_NZ2"))):
        b.ldr_s(4, 24, T[n0]); b.ldr_s(5, 24, T[n1]); b.ldr_s(6, 24, T[n2]); b.fsub(5, 5, 4); b.fsub(6, 6, 4); b.fabs(5, 5); b.fabs(6, 6); b.fmax(5, 5, 6)
        b.fmov_s_s(7, 5) if i == 0 else b.fadd(7, 7, 5)
    b.load_f32(4, 0.2, tmp_w=0); b.fcmp(7, 4); b.bcc("lt", "s8r_bias"); K(4, 0.30); b.vfcmgt(4, 4, 3); K(5, 0.8); b.vand(4, 4, 5); b.vfmax(13, 13, 4); b.label("s8r_bias")
    b.bl("p4q_shadow"); b.vfcmgt_z(0, 14); b.vand(15, 15, 0); b.vfmul(14, 14, 15); KI(8, 0)
    b.fmaxv_4s(0, 14); b.fcmp_zero(0); b.bcc("le", "s8r_store")
    b.label("s8r_lit"); b.vorr(4, 29, 29); b.vorr(5, 30, 30); b.vorr(6, 31, 31); nrm(4, 5, 6)      # highlight of the key light (GGX)
    for v, l in zip((4, 5, 6), SUN): K(3, l); b.vfadd(v, v, 3)
    nrm(4, 5, 6); b.vfmul(9, 26, 4); b.vfmla(9, 27, 5); b.vfmla(9, 28, 6); KI(0, 0); b.vfmax(9, 9, 0)
    K(3, 1.0); b.vfmul(1, 24, 24); b.vfmul(1, 1, 1); b.vfmul(9, 9, 9); b.vfsub(0, 1, 3); b.vorr(2, 3, 3); b.vfmla(2, 9, 0); b.vfmul(2, 2, 2); K(0, 3.14159); b.vfmul(2, 2, 0); K(0, 0.002); b.vfadd(2, 2, 0)
    b.vfdiv(8, 1, 2); b.vfmul(8, 8, 14); K(0, 16.0); b.vfmin(8, 8, 0); K(0, 0.40); b.vfmul(8, 8, 0)
    b.label("s8r_store")
    b.add_imm(14, 20, REC, shift12=1); b.ldr_u(0, 14, R_N, w=True); b.add_reg(1, 14, 0, lsl=3)
    for v, n in ((26, "NX"), (27, "NY"), (28, "NZ"), (20, "AR"), (21, "AG"), (22, "AB"), (23, "AO"), (24, "RO"), (25, "ME"), (29, "VX"), (30, "VY"), (31, "VZ"), (15, "VIS"), (14, "NL"), (8, "GX")):
        b.vfcvtn_4h(v, v); b.sd(v, 1, F[n])
    b.str_u(16, 1, R_OFF); b.add_reg(2, 14, 0, lsl=4); b.ldr_q(1, 31, T["SP_MASK"]); b.str_q(1, 2, R_MASK); b.ldr_q(1, 31, PK.SP_POFF); b.str_q(1, 2, R_POFF); b.add_reg(2, 14, 0, lsl=2)
    b.ldr_u(1, 31, T["SP_FULL"], w=True); b.ldr_u(3, 31, T["SP_MODE8"], w=True); b.str_u(3, 2, R_PK, w=True); b.cmp_imm(3, 0, w=True); b.csel(1, 1, 31, 0, w=True); b.str_u(1, 2, R_FULL, w=True)
    st_ldr(1, T["ST_TAA_FRAME"], w=True); b.lsr_imm(3, 16, 4, w=True); b.add_reg(1, 1, 3, w=True); b.add_reg(1, 1, 7, lsl=1, w=True); b.movz(3, 3, w=True); b.and_reg(1, 1, 3, w=True); b.str_u(1, 2, R_PHASE, w=True)
    b.cbnz(0, "s8r_pair", w=True); b.movz(1, 1, w=True); b.str_u(1, 14, R_N, w=True); b.b("p4q_st_chk")
    b.label("s8r_pair"); b.str_u(31, 14, R_N, w=True); b.bl("s8"); b.b("p4q_st_chk")


def emit_shade(b, e):
    """x14 = REC with two records, x17 = pool. Keeps x4, x6..x11, x13, x16, x18.."""
    ops(b); KH, st_ldr = e["KH"], e["st_ldr"]
    def KHV(d, *v):
        raw = struct.pack("<8e", *(list(v) + [0.0] * (8 - len(v))))
        if raw not in e["P4Q_POOL"]: e["P4Q_POOL"].append(raw)
        b.ldr_q(d, 17, e["P4Q_POOL"].index(raw) * 16)
    def KHI(d, x): e["KI"](d, x << 16 | x)
    mul, mla, mls, add, sub, mx, mn, mel, mlel = b.vfmul_8h, b.vfmla_8h, b.vfmls_8h, b.vfadd_8h, b.vfsub_8h, b.vfmax_8h, b.vfmin_8h, b.vfmul_el_8h, b.vfmla_el_8h
    def fld(d, n): b.ldr_q(d, 14, F[n])
    def rsqrt(d, n, t): b.vfrsqrte_8h(d, n); mul(t, d, d); b.hrsqrts(t, n, t); mul(d, d, t)       # FP16 estimates have 8 bits: one Newton step
    b.align(16); b.label("s8"); b.mov(15, 30)
    for v, n in zip((26, 27, 28, 20, 21, 22, 23, 24, 25, 4, 5, 6), F): fld(v, n)
    b.vfabs_8h(23, 23); KH(29, 1.0); mul(0, 4, 4); mla(0, 5, 5); mla(0, 6, 6); rsqrt(1, 0, 2)
    for v in (4, 5, 6): mul(v, v, 1)
    mul(30, 26, 4); mla(30, 27, 5); mla(30, 28, 6); KH(13, 0.05); mx(13, 30, 13)                                               # N.V
    for v, (lo, sp) in zip((10, 11, 12), e["FPS_AMB"]): KH(v, lo + sp / 2); KH(0, sp / 2); mla(v, 27, 0)                        # bounce light from below and above
    sub(0, 29, 13); mul(9, 0, 0); mul(9, 9, 9); mul(9, 9, 0); sub(0, 29, 24); mul(0, 0, 0); mul(9, 9, 0)                          # Fresnel, less on rough surfaces
    fld(0, "VIS"); KH(1, 0.68); KH(15, 0.32); mla(15, 0, 1)
    add(3, 13, 13)
    for r, n, v in ((16, 26, 4), (17, 27, 5), (18, 28, 6)): mul(r, 3, n); sub(r, r, v)                                          # R
    KH(3, 1.4)
    for v, a in ((4, 10), (5, 11), (6, 12)): mul(v, a, 3)                                                                        # matte: a stand-in for the light probe
    KH(0, 0.08); b.vfcmgt_8h(31, 0, 25); KH(0, 0.62); b.vfcmgt_8h(0, 24, 0); b.vand(31, 31, 0)
    b.ldp_q(0, 1, 14, R_MASK); b.huzp1(0, 0, 1); b.vbic(0, 0, 31); b.vumaxv_8h(0, 0); b.fmov_w_s(0, 0); b.cbz(0, "s8_env_ok", w=True)
    # ---- light probe along R. The texel and the level are picked at random around the exact spot, TAA averages that into a trilinear lookup
    b.label("s8_env"); b.adr(1, "s8_jit"); b.ldr_u(0, 14, R_PHASE, w=True); b.add_reg(0, 1, 0, lsl=4); b.ldr_q(7, 0, 0); b.ldr_u(0, 14, R_PHASE + 4, w=True); b.add_reg(0, 1, 0, lsl=4); b.ldr_q(8, 0, 0); b.vtrn1_2d(14, 7, 8); b.vtrn2_2d(19, 7, 8)
    b.vfabs_8h(0, 16); b.vfabs_8h(1, 18); mn(2, 0, 1); mx(3, 0, 1); KH(7, 1e-4); add(3, 3, 7); b.vfcmgt_8h(0, 0, 1); b.vfrecpe_8h(7, 3); mul(2, 2, 7)
    sub(3, 2, 29); KH(7, 0.125); KH(1, -0.03415); mla(7, 3, 1); mul(2, 2, 7); KH(3, 0.25); sub(3, 3, 2); b.vbit(2, 3, 0)
    KH(1, 0.5); sub(3, 1, 2); b.vfcmlt_z_8h(0, 18); b.vbit(2, 3, 0); b.vfneg_8h(3, 2); b.vfcmlt_z_8h(0, 16); b.vbit(2, 3, 0)
    add(8, 14, 1); KH(3, 256.0); mul(2, 2, 3); add(2, 2, 14); b.hcvtms(2, 2); KHI(3, 255); b.vand(2, 2, 3)                        # column
    sub(1, 29, 17); KH(3, 64.0); mul(1, 1, 3); add(1, 1, 19); b.hcvtms(1, 1); KHI(3, 0); b.hsmax(1, 1, 3); KHI(7, 127); b.hsmin(1, 1, 7); b.hshl(1, 1, 8); b.vorr(2, 2, 1)   # row
    KH(0, 0.08); sub(0, 24, 0); KH(1, 1.0 / 0.22); mla(8, 0, 1); b.hcvtms(8, 8); b.hsmax(8, 8, 3); KHI(7, 3); b.hsmin(8, 8, 7)     # level
    b.vzip1_8h(17, 2, 8); b.vzip2_8h(18, 2, 8); st_ldr(1, e["ST_ENV16"])
    T = (0, 1, 2, 3, 7, 14, 19, 16)
    for i, t in enumerate(T):
        if i % 2 == 0: b.umov_d(0, 17 + i // 4, i // 2 % 2)
        else: b.lsr_imm(0, 0, 32)
        b.ldr_d_u3(t, 1, 0)
    b.vzip1_8h(0, 0, 1); b.vzip1_8h(2, 2, 3); b.vzip1_8h(7, 7, 14); b.vzip1_8h(19, 19, 16)
    b.vzip1_4s(1, 0, 2); b.vzip2_4s(3, 0, 2); b.vzip1_4s(14, 7, 19); b.vzip2_4s(16, 7, 19); b.vtrn1_2d(0, 1, 14); b.vtrn2_2d(2, 1, 14); b.vtrn1_2d(3, 3, 16)
    # The four lanes of a group sample four strata of one neighbourhood: their mean is the filtered lookup. Metal keeps the sharp one. The lamps in the map shine as
    # direct lights already, so they are capped here
    KH(16, e["ENV_CAP"]); mn(17, 0, 16); mn(18, 2, 16); mn(19, 3, 16); b.haddp(17, 17, 18); b.haddp(19, 19, 19); b.haddp(17, 17, 19); KH(16, 0.25); mul(17, 17, 16); KH(1, 0.10); b.vfcmgt_8h(1, 1, 25)
    for v, k in ((0, 0), (2, 2), (3, 4)): e["KB"](7, *([2 * k, 2 * k + 1] * 4 + [2 * k + 2, 2 * k + 3] * 4)); b.vtbl_16b(7, 17, 7); b.vbit(v, 7, 1)
    KH(1, e["ENV_GAIN"])
    for v, s in ((4, 0), (5, 2), (6, 3)): mul(s, s, 1); b.vbif(v, s, 31)
    b.label("s8_env_ok")
    # ---- sum of the material: v4..v6 = environment -> light towards the eye
    fld(14, "NL"); fld(8, "GX"); KH(0, 0.40); KH(1, 0.60); mla(0, 23, 1); mul(13, 0, 15); mul(15, 23, 15); KH(0, 0.48); mul(14, 14, 0)
    sub(16, 29, 25); KH(0, 0.04); mul(17, 16, 0); KHV(7, *e["FPS_SUN"])
    for i, (v, a, al) in enumerate(((4, 10, 20), (5, 11, 21), (6, 12, 22))):
        b.vorr(1, 17, 17); mla(1, al, 25); sub(2, 29, 1); mla(1, 2, 9); sub(2, 29, 1); mul(2, 2, 16)                               # F, share of the diffuse light
        mul(3, a, 15); mlel(3, 14, 7, i); mul(3, 2, 3); mul(0, v, 13); mlel(0, 8, 7, i); mul(v, 3, al); mla(v, 1, 0)
    # ---- polished and bright: strips burn white, lanterns keep their amber. Metal is not a lamp
    fld(0, "AO"); b.vfcmlt_z_8h(0, 0); b.vumaxv_8h(1, 0); b.fmov_w_s(0, 1); b.cbz(0, "s8_em_ok", w=True); st_ldr(0, e["ST_EMISSIVE_ON"], w=True); b.cbz(0, "s8_em_ok", w=True)
    add(1, 20, 21); add(1, 1, 22); KH(2, 1.05); KH(7, 5.9); KH(3, 0.55); mla(3, 22, 7); b.vfcmge_8h(1, 1, 2); b.vand(1, 1, 0); b.vand(8, 3, 1)
    KH(2, 0.55); b.vfcmge_8h(2, 20, 2); KH(3, 0.035); b.vfcmge_8h(3, 3, 21); b.vand(2, 2, 3); b.vand(2, 2, 0); b.vbic(2, 2, 1); KH(7, 1.35); b.vand(7, 7, 2); b.vorr(3, 8, 7)
    for v, a in ((4, 20), (5, 21), (6, 22)): mla(v, a, 3)
    b.label("s8_em_ok"); b.vorr(16, 4, 4); b.vorr(17, 5, 5); b.vorr(18, 6, 6)
    # ---- lamps
    b.ldr_u(12, 14, R_N + 4, w=True); b.cbz(12, "s8_tone", w=True)
    KH(19, 0.16); KH(0, 0.58); mla(19, 25, 0); KH(0, 1.12); sub(0, 0, 24); mul(19, 19, 0)                                          # tint of the broad lobe
    KH(1, 1.9); e["KI"](31, 0); mls(29, 24, 1); mx(29, 29, 31); mul(29, 29, 29); KH(0, 2.6); mul(29, 29, 0)                          # and of the tight one: wet concrete, steel
    KH(0, 0.32); KH(1, 1.0); sub(1, 1, 25); mul(0, 1, 0)
    for v in (20, 21, 22): mul(v, v, 0)
    for v in (23, 24, 25): b.vorr(v, 31, 31)
    b.vumaxv_8h(0, 29); b.fmov_w_s(3, 0)                                                                                       # w3 = 0: nothing polished here
    fld(0, "VX"); fld(1, "VY"); fld(2, "VZ"); b.haddp(0, 0, 1); b.haddp(2, 2, 2); b.haddp(0, 0, 2); KH(1, -0.25); mul(0, 0, 1)     # middle of either group - eye: xA xB yA yB zA zB
    b.vtrn1_8h(8, 0, 0); b.vtrn2_8h(9, 0, 0); sub(1, 8, 9); b.vfabs_8h(1, 1); b.vfabs_8h(2, 8); b.hmaxv(1, 1); b.hmaxv(2, 2); KH(3, 0.02); b.hmul(2, 2, 3); b.hcmp(1, 2); b.bcc("gt", "s8_far")
    add(8, 8, 9); KH(1, 0.5); mul(8, 8, 1); b.bl("s8_lamps"); b.label("s8_lit")
    for c, l, a in ((16, 23, 20), (17, 24, 21), (18, 25, 22)): mla(c, l, a)
    b.b("s8_tone")
    b.label("s8_far")                                                       # apart: a pass for each group
    b.stp_q(16, 17, 14, R_TMP); b.stp_q(18, 9, 14, R_TMP + 32); b.bl("s8_lamps"); b.ldp_q(0, 1, 14, R_TMP); b.ldp_q(2, 8, 14, R_TMP + 32)
    b.stp_q(16, 17, 14, R_TMP); b.str_q(18, 14, R_TMP + 32); b.stp_q(23, 24, 14, R_TMP + 64); b.str_q(25, 14, R_TMP + 96)
    b.vorr(16, 0, 0); b.vorr(17, 1, 1); b.vorr(18, 2, 2)
    for v in (23, 24, 25): b.vorr(v, 31, 31)
    b.bl("s8_lamps")
    b.ldp_q(0, 1, 14, R_TMP); b.ldr_q(2, 14, R_TMP + 32); b.ldp_q(3, 4, 14, R_TMP + 64); b.ldr_q(5, 14, R_TMP + 96)
    for d, s in ((16, 0), (17, 1), (18, 2), (23, 3), (24, 4), (25, 5)): b.insd0(d, s)
    b.b("s8_lit")
    # ---- tone curve (ACES), gamma 2, pack, store
    b.label("s8_tone"); e["KI"](1, 0); KH(7, 64.0); C = ((16, 12, 13, 14), (17, 19, 20, 21), (18, 22, 23, 24))
    KH(2, 2.51); KH(3, 0.03); KH(8, 2.43); KH(9, 0.59); KH(10, 0.14); KH(5, 1.0); KH(11, 255.0); KH(15, 0.0001)
    for c, *_ in C: mx(c, c, 1); mn(c, c, 7)
    for c, p, q, r in C: b.vorr(p, 3, 3); mla(p, c, 2); b.vorr(q, 9, 9); mla(q, c, 8)
    for c, p, q, r in C: mul(p, c, p); b.vorr(r, 10, 10); mla(r, c, q)
    for c, p, q, r in C: b.vfrecpe_8h(r, r)
    for c, p, q, r in C: mul(c, p, r); mn(c, c, 5)
    for c, p, q, r in C: mx(q, c, 15); b.vfrsqrte_8h(q, q)
    for c, p, q, r in C: mul(c, c, q); mul(c, c, 11); b.vfcvtzu_8h(c, c)
    b.vuqxtn_8b(4, 16); b.vuqxtn2_16b(4, 17); b.vuqxtn_8b(6, 18); b.vuzp1_4s(0, 4, 6); b.vuzp2_4s(2, 4, 6)
    e["KB"](1, 8, 4, 0, 15, 9, 5, 1, 15, 10, 6, 2, 15, 11, 7, 3, 15); e["KI"](3, 0xFF000000); b.vtbl_16b(0, 0, 1); b.vorr(0, 0, 3); b.vtbl_16b(2, 2, 1); b.vorr(2, 2, 3)
    b.ldr_u(0, 14, R_OFF); b.ldr_u(1, 14, R_OFF + 8); b.ldr_u(2, 14, R_FULL); P = e["_R_P4"]
    b.lsr_imm(3, 2, 32); b.and_reg(3, 3, 2, w=True); b.cbz(3, "s8_part", w=True); b.str_q_reg(0, P, 0); b.str_q_reg(2, P, 1); b.emit(0xD65F0000 | 15 << 5, "ret x15")
    b.label("s8_part")                                                      # part of the lanes, or pixels that lie anywhere
    for k, v in ((0, 0), (1, 2)):
        b.ldr_u(2, 14, R_PK + 4 * k, w=True); b.cbnz(2, f"s8_sc{k}", w=True); b.ldr_q(1, 14, R_MASK + 16 * k); b.ldr_u(1, 14, R_OFF + 8 * k); b.ldr_q_reg(3, P, 1); b.vbsl(1, v, 3); b.str_q_reg(1, P, 1); b.b(f"s8_sd{k}")
        b.label(f"s8_sc{k}"); b.ldr_q(4, 14, R_POFF + 16 * k); PK.scatter(b, v, P, 4, 5); b.label(f"s8_sd{k}")
    b.emit(0xD65F0000 | 15 << 5, "ret x15")
    b.ldr_q(1, 14, R_MASK + 16); b.umaxv_4s(3, 1); b.fmov_w_s(2, 3); b.cbz(2, "s8_one", w=True); b.ldr_q_reg(3, P, 1); b.vbsl(1, 2, 3); b.str_q_reg(1, P, 1); b.label("s8_one"); b.emit(0xD65F0000 | 15 << 5, "ret x15")

    # ---- s8_lamps: v8 = (x x y y z z . .) of the middle - eye, v26..v28 = N, v30 = N.V, v19, v29 = tints of the two lobes, w3 = 0 without the tight one, v31 = 0
    #      -> v16..v18 += highlights, v23..v25 += diffuse light. Clobbers v0..v15, x0..x2, x5
    b.align(16); b.label("s8_lamps")
    b.hdup(10, 8, 0); b.hdup(11, 8, 2); b.hdup(12, 8, 4); mul(0, 10, 10); mla(0, 11, 11); mla(0, 12, 12); rsqrt(1, 0, 2); b.vfneg_8h(8, 8); mul(13, 8, 1) # v13 = towards the eye
    raw = struct.pack("<8H", *[1 << i for i in range(8)]); raw in e["P4Q_POOL"] or e["P4Q_POOL"].append(raw); b.ldr_q(14, 17, e["P4Q_POOL"].index(raw) * 16)
    b.add_imm(1, 20, LIST, shift12=1); b.mov(2, 12, w=True); assert LIST == REC + 1
    b.label("s8_grp"); lf = lambda d, n: b.ldr_q(d, 1, L_F[n])
    for d, n, c in ((0, "X", 10), (1, "Y", 11), (2, "Z", 12)): lf(d, n); sub(d, d, c)
    mul(7, 0, 0); mla(7, 1, 1); mla(7, 2, 2); KH(9, 1.0); lf(8, "IR2"); mls(9, 7, 8); mx(9, 9, 31); mul(9, 9, 9)                   # (1 - d^2 / r^2)^2
    KH(8, 0.65); add(8, 7, 8); b.vfrecpe_8h(15, 8); b.vfrecps_8h(3, 8, 15); mul(15, 15, 3); mul(9, 9, 15)                         # / (d^2 + 0.65)
    KH(8, 1e-3); mx(7, 7, 8); rsqrt(3, 7, 8)
    for v in (0, 1, 2): mul(v, v, 3)                                        # unit direction
    lf(8, "NCOS")
    for v, n in ((0, "DX"), (1, "DY"), (2, "DZ")): lf(3, n); mls(8, v, 3)
    lf(3, "SCALE"); mul(8, 8, 3); mx(8, 8, 31); KH(3, 1.0); mn(8, 8, 3); mul(8, 8, 8); mul(9, 9, 8)                                 # spot cone
    b.vfcmgt_z_8h(8, 9); b.vand(8, 8, 14); b.haddv(8, 8); b.fmov_w_s(5, 8); b.cbz(5, "s8_gnext", w=True)
    mel(8, 0, 13, 0); mlel(8, 1, 13, 2); mlel(8, 2, 13, 4); add(8, 8, 3); add(8, 8, 8); KH(7, 1e-3); mx(8, 8, 7); rsqrt(3, 8, 7)     # 1 / |L + V|
    for v, n in ((4, "R"), (5, "G"), (6, "B")): lf(v, n); mul(v, v, 9)
    b.cbnz(3, "s8_gl0", w=True)
    for tag, tight in (("s8_br", 0), ("s8_gl", 1)):
        for i in range(8):
            b.label(f"{tag}{i}"); b.tbz(5, i, f"{tag}{i + 1}" if i < 7 else "s8_gnext")
            mel(7, 26, 0, i); mlel(7, 27, 1, i); mlel(7, 28, 2, i); add(8, 7, 30); mel(8, 8, 3, i); mx(8, 8, 31); b.vfcmgt_z_8h(15, 7)
            for _ in range(4): mul(8, 8, 8)
            b.vand(8, 8, 15); mx(7, 7, 31)
            if tight: mul(9, 8, 8); mul(9, 9, 9); mul(9, 9, 9); mul(8, 8, 19); mla(8, 9, 29)
            else: mul(8, 8, 19)
            for l, c, a in ((23, 16, 4), (24, 17, 5), (25, 18, 6)): mlel(l, 7, a, i); mlel(c, 8, a, i)
        if not tight: b.b("s8_gnext")
    b.label("s8_gnext"); b.add_imm(1, 1, L_BLK); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "s8_grp", w=True); b.ret()
    b.align(16); b.label("s8_jit")
    for q in ((0, 2, 3, 1), (3, 1, 0, 2), (1, 3, 2, 0), (2, 0, 1, 3)): b.data(struct.pack("<8e", *[(k + .5) / 4 - .5 for k in q], *[((k * 2 + 1) % 4 + .5) / 4 - .5 for k in q[::-1]]), "jitter")
