#!/usr/bin/env python3
"""
Bullet marks for NEON-3D in AArch64 machine code: craters, splinters, lead splashes and holes with relief, painted by scripts/decal_assets.py.

  decal_load     copies the tiles out of the .ecs file and builds their smaller versions
  mark_prepare   (inside fx_prepare) one mark to camera space: scaled tangents, light direction on the surface, tile size on screen
  mark_pixels    (inside p11_records) four pixels at a time: position from depth -> tile -> change what is lit there

A mark multiplies the picture instead of covering it and mixes in fresh material at the brightness around it, so it needs no lights of its own and
never glows in the dark. The relief leans on one direction, down from the strips at the ceiling.
"""
import struct
from emit_cloth import Vec, _f

SIZE, LEVELS, MAX_TILES = 128, 6, 16
CHUNK_MAGIC = struct.unpack("<I", b"DCAL")[0]
OFF_DECAL = 0x5EE00000                                    # tiles x 16 B of look, count at +0x3F0, texels at +0x400
TEX, COUNT = 0x400, 0x3F0
CHAIN = sum((SIZE >> i) ** 2 * 4 for i in range(LEVELS))  # one tile with its smaller versions
LIGHT = (.24, .92, -.31)
# record at OFF_FX_CAM: +8 texels across, +12 offset of the texels | +16 box | +32 centre | +48 normal | +76 opacity | +80 T, light.T | +96 B, light.B | +112 look
M_C, M_N, M_A, M_T, M_B, M_LOOK = 32, 48, 76, 80, 96, 112


def emit_decal_load(b, g):
    b.align(16); b.label("decal_load")
    g["st_ldr"](0, g["ST_ECS_ON"], w=True); b.cbz(0, "dcl_ret")
    b.mov_imm64(11, g["OFF_ECS_RAW"]); b.add_reg(11, 19, 11); b.ldr_u(0, 11, 28, w=True); b.cbz(0, "dcl_ret"); b.add_reg(12, 11, 0)
    b.ldr_u(0, 12, 0, w=True); b.mov_imm32(1, CHUNK_MAGIC); b.cmp_reg(0, 1, w=True); b.bcc("ne", "dcl_ret")
    b.ldr_u(4, 12, 4, w=True); b.cmp_imm(4, MAX_TILES, w=True); b.bcc("hi", "dcl_ret")
    b.mov_imm64(13, OFF_DECAL); b.add_reg(13, 19, 13); b.str_u(4, 13, COUNT, w=True); b.add_imm(12, 12, 16); b.mov(0, 13); b.mov(1, 4, w=True)
    b.label("dcl_look"); b.ldr_q(0, 12, 0); b.str_q(0, 0, 0); b.add_imm(12, 12, 16); b.add_imm(0, 0, 16); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "dcl_look", w=True)
    b.add_imm(13, 13, TEX)
    b.label("dcl_tile")
    b.mov(5, 13); b.movz(1, SIZE * SIZE * 4 // 32, w=True)
    b.label("dcl_cp"); b.ldp_q_post(0, 1, 12, 32); b.stp_q_post(0, 1, 13, 32); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "dcl_cp", w=True)
    b.movz(6, SIZE // 2, w=True)                                                              # each level: the mean of 2 x 2 texels of the one before
    b.label("dcl_level"); b.mov(7, 6, w=True)
    b.label("dcl_row"); b.add_reg(8, 5, 6, lsl=3); b.mov(9, 6, w=True)
    b.label("dcl_px"); b.ldp_q_post(0, 1, 5, 32); b.ldp_q_post(2, 3, 8, 32); b.vurhadd_16b(0, 0, 2); b.vurhadd_16b(1, 1, 3); b.vuzp1_4s(2, 0, 1); b.vuzp2_4s(3, 0, 1); b.vurhadd_16b(0, 2, 3); b.str_q(0, 13, 0); b.add_imm(13, 13, 16)
    b.sub_imm(9, 9, 4, w=True); b.cbnz(9, "dcl_px", w=True)
    b.mov(5, 8); b.sub_imm(7, 7, 1, w=True); b.cbnz(7, "dcl_row", w=True)
    b.lsr_imm(6, 6, 1, w=True); b.cmp_imm(6, SIZE >> LEVELS, w=True); b.bcc("ne", "dcl_level")
    b.sub_imm(4, 4, 1, w=True); b.cbnz(4, "dcl_tile", w=True)
    b.label("dcl_ret"); b.ret()


def emit_mark_prepare(b, g, rot):
    """x1 = queue record (FX_RGB holds the tangent, FX_SOFT the tile), x3 = output, s0..s2 = centre in camera space, s3..s5 = world normal, s8 = radius, s9 = opacity, s24 = focal y, s27 = 1.
    Leaves s0..s5, s8, s9 as the plain decal path expects them (normal still in the world)."""
    b.label("fxp_mark")
    b.mov_imm64(11, OFF_DECAL); b.add_reg(11, 19, 11); b.ldr_s(6, 1, g["FX_SOFT"]); b.fcvtzs_w_s(10, 6); b.ldr_u(12, 11, COUNT, w=True); b.cmp_reg(10, 12, w=True); b.bcc("hs", "fxp_lp")
    b.add_reg(12, 11, 10, lsl=4); b.ldr_q(6, 12, 0); b.str_q(6, 3, M_LOOK)
    b.ldp_s(10, 11, 1, g["FX_RGB"]); b.ldr_s(12, 1, g["FX_RGB"] + 8)
    for i, (p, q) in enumerate(((1, 2), (2, 0), (0, 1))): b.fmul(13 + i, 3 + p, 10 + q); b.fmsub(13 + i, 3 + q, 10 + p, 13 + i)      # B = N x T
    for v, at in ((10, M_T), (13, M_B)):
        b.load_f32(30, LIGHT[0], tmp_w=12); b.fmul(6, v, 30)
        for i in (1, 2): b.load_f32(30, LIGHT[i], tmp_w=12); b.fmadd(6, v + i, 30, 6)
        b.str_s(6, 3, at + 12)
    # size on screen -> level: 64 texels per radius
    b.fsub(6, 2, 8); b.load_f32(7, .12, tmp_w=12); b.fmax(6, 6, 7); b.fmul(7, 8, 24); b.fdiv(6, 6, 7); b.load_f32(7, SIZE / 2., tmp_w=12); b.fmul(6, 6, 7); b.fcvtzs_w_s(12, 6)
    b.movz(13, 1, w=True); b.orr_reg(12, 12, 13, w=True); b.clz(12, 12); b.movz(13, 31, w=True); b.sub_reg(12, 13, 12, w=True); b.movz(13, LEVELS - 1, w=True); b.cmp_reg(12, 13, w=True); b.csel(12, 12, 13, 3, w=True)
    b.movz(13, SIZE, w=True); b.emit(0x1ACC25AD, "lsr w13, w13, w12"); b.str_u(13, 3, 8, w=True); b.scvtf_s_w(6, 13)
    b.add_imm(12, 12, 0, w=True); b.lsl_imm(12, 12, 1, w=True); b.mov_imm32(13, SIZE * SIZE * 4 * 4); b.emit(0x1ACC25AC, "lsr w12, w13, w12"); b.sub_reg(12, 13, 12, w=True); b.movz(13, 3, w=True); b.udiv(12, 12, 13, w=True)
    b.mov_imm32(13, CHAIN); b.madd(12, 10, 13, 12, w=True); b.str_u(12, 3, 12, w=True)
    b.fadd(7, 8, 8); b.fdiv(6, 6, 7)                                                           # texels per metre
    for v, at in ((10, M_T), (13, M_B)):
        for i in range(3): b.fmul(v + i, v + i, 6)
        rot(v, v + 1, v + 2)
        for i in range(3): b.str_s(v + i, 3, at + 4 * i)
    b.b("fxp_dec")


def emit_mark_pixels(b, g):
    """x5..x8 = clipped box (x0 a multiple of 4), x3 = record, x20 = picture, x21 = depth, w22 = width. Ends at p11r_lp."""
    b.align(16); b.label("dcl_lanes"); b.data(struct.pack("<4f", .5, 1.5, 2.5, 3.5), "pixel centres")
    b.align(16); b.label("p11r_mark"); k = Vec(b)
    b.mov_imm64(13, OFF_DECAL + TEX); b.add_reg(13, 19, 13); b.ldr_u(14, 3, 12, w=True); b.add_reg(13, 13, 14); b.ldr_u(14, 3, 8, w=True)        # x13 = texels, w14 = their number across
    b.label("p11k_y"); b.cmp_reg(6, 8, w=True); b.bcc("gt", "p11r_lp"); b.mul(10, 6, 22, w=True); b.mov(11, 5, w=True)
    b.label("p11k_x"); b.cmp_reg(11, 7, w=True); b.bcc("gt", "p11k_ny"); b.add_reg(12, 10, 11, w=True); b.lsl_imm(12, 12, 2)
    def par(off): r = k.new(); b.ldr_s(r.r, 3, off); b.dup_4s_s(r.r, r.r); return r
    def state(off): r = k.new(); g["st_ldr_s"](r.r, off); b.dup_4s_s(r.r, r.r); return r
    def conv(wn): r = k.new(); b.dup_4s(r.r, wn); b.vscvtf_4s(r.r, r.r); return r
    z = k.new(); b.ldr_q_reg(z.r, 21, 12); ln = k.new(); b.adr(15, "dcl_lanes"); b.ldr_q(ln.r, 15, 0)
    fx, fy = state(g["ST_FOCAL_X"]), state(g["ST_FOCAL_Y"]); one = k.c(1.0); x = _f((conv(11) + ln - state(g["ST_CX"])) * k.rcp(fx)); y = _f((state(g["ST_CY"]) - conv(6) - k.c(.5)) * k.rcp(fy)); del fx, fy, ln
    P = [_f(x * z) - par(M_C), _f(y * z) - par(M_C + 4), z - par(M_C + 8)]; del x, y
    h = k.abs(_f(P[0] * par(M_N) + P[1] * par(M_N + 4) + P[2] * par(M_N + 8))); on = k.gt(k.c(.035), h) & k.gt(z, k.c(.98)); del h, z
    n = conv(14); mid = _f(n * k.c(.5)) - k.c(.5); u, v = [_f(mid + P[0] * par(a) + P[1] * par(a + 4) + P[2] * par(a + 8)) for a in (M_T, M_B)]; del mid, P
    top = n - k.c(1.01); zero = k.c(0.0); on = on & k.gt(u, zero) & k.gt(v, zero) & k.gt(top, u) & k.gt(top, v); del top
    b.umaxv_4s(zero.r, on.r); b.umov_s(0, zero.r, 0); del zero; b.cbz(0, "p11k_nx", w=True)
    u, v = u & on, v & on
    def floor(a): i = k.new(); b.vfcvtms_4s(i.r, a.r); b.vscvtf_4s(i.r, i.r); return i
    iu, iv = floor(u), floor(v); u, v = u - iu, v - iv; at = _f(iu + iv * n); b.vfcvtzs(at.r, at.r); del iu, iv, n
    q = [k.new() for _ in range(4)]                                                            # row 0 lanes 01, 23, row 1 lanes 01, 23: two neighbours each
    for i in range(4):
        b.umov_s(0, at.r, i); b.add_reg(0, 13, 0, lsl=2); b.add_reg(1, 0, 14, lsl=2)
        for row, rn in ((0, 0), (2, 1)): (b.ld1_d1 if i & 1 else b.ldr_d)(q[row + i // 2].r, rn)
    del at; t = []
    for row in (0, 2):
        for op in (b.vuzp1_4s, b.vuzp2_4s): r = k.new(); op(r.r, q[row].r, q[row + 1].r); t.append(r)
    del q, r; low = k.new(); b.movz(0, 255, w=True); b.dup_4s(low.r, 0)
    nu, nv = one - u, one - v; w = [_f(nu * nv), _f(u * nv), _f(nu * v), _f(u * v)]; del nu, nv, u, v
    def ch(c):
        s = None
        for tx, wt in zip(t, w):
            r = k.new()
            if c: b.vushr_4s(r.r, tx.r, 8 * c); b.vand(r.r, r.r, low.r)
            else: b.vand(r.r, tx.r, low.r)
            b.vucvtf_4s(r.r, r.r); s = _f(r * wt) if s is None else s + r * wt
        return s
    gain, su, sv, new = _f(ch(0) * k.c(1 / 128.)), ch(1) - k.c(128.0), ch(2) - k.c(128.0), _f(ch(3) * k.c(1 / 255.)); del t, w
    rel = one - _f(_f(su * par(M_T + 12) + sv * par(M_B + 12)) * _f(par(M_LOOK + 12) * k.c(1 / 127.))); del su, sv
    gain = _f(gain * k.min(k.max(rel, k.c(.35)), k.c(1.9))); del rel
    al = par(M_A) & on; del on
    px = k.new(); b.ldr_q_reg(px.r, 20, 12); c = []
    for s in (16, 8, 0):
        r = k.new()
        if s: b.vushr_4s(r.r, px.r, s); b.vand(r.r, r.r, low.r)
        else: b.vand(r.r, px.r, low.r)
        b.vucvtf_4s(r.r, r.r); c.append(r)
    del px, r, low; lum = _f(c[0] * k.c(.30) + c[1] * k.c(.52) + c[2] * k.c(.18)) + k.c(5.0); lum = _f(lum); full, zero = k.c(255.0), k.c(0.0); out = None
    for i, s in enumerate((16, 8, 0)):
        o = c[i] + _f(lum * par(M_LOOK + 4 * i) - c[i]) * new; o = _f(o * gain); o = c[i] + (o - c[i]) * al; o = k.min(k.max(o, zero), full); b.vfcvtzs(o.r, o.r)
        if s: b.vshl_4s(o.r, o.r, s)
        out = o if out is None else (b.vorr(out.r, out.r, o.r), out)[1]
    del c, lum, new, gain, al, full, zero, o; r = k.new(); b.mov_imm32(0, 0xFF000000); b.dup_4s(r.r, 0); b.vorr(out.r, out.r, r.r); b.str_q_reg(out.r, 20, 12); del r, out, one
    b.label("p11k_nx"); b.add_imm(11, 11, 4, w=True); b.b("p11k_x")
    b.label("p11k_ny"); b.add_imm(6, 6, 1, w=True); b.b("p11k_y")
