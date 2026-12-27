#!/usr/bin/env python3
"""
Four vertices at a time for everything in the hall (AArch64 machine code, Oryon, first person).

Hall, bodies at rest, moving bodies and cloth lie in long runs of the same kind. Same operations in the same order as the path for a single vertex in phase1_vtx, so the
same bits. A group that is of two kinds, crosses the end of the chunk, belongs to the gun or is out of view as a whole body goes the old way.
Per phase 1 chunk: x10 position, x11 normal, x12 transformed, x13 normal out, x16 light space, x17 not used, x18 last frame's position, x14 vertex, x7 end.
"""
STATIC, ASLEEP, CLOTH, MOVING = "static", "asleep", "cloth", "moving"
FRAME = 48      # columns of the body's rotation


def turn(b, s, d, t):
    """4 x 4: rows s to columns d; t = 4 free ones (d may be s)"""
    b.vtrn1_4s(t[0], s[0], s[1]); b.vtrn2_4s(t[1], s[0], s[1]); b.vtrn1_4s(t[2], s[2], s[3]); b.vtrn2_4s(t[3], s[2], s[3])
    b.vtrn1_2d(d[0], t[0], t[2]); b.vtrn1_2d(d[1], t[1], t[3]); b.vtrn2_2d(d[2], t[0], t[2]); b.vtrn2_2d(d[3], t[1], t[3])


def emit(b, e):
    """At p1_lp: falls through to the single vertex"""
    ld = e["st_ldr"]
    def base(x, off, sh=None): b.mov_imm64(x, off); b.add_reg(x, 19, x); sh is not None and b.add_reg(x, x, 14, lsl=sh)
    b.movz(0, 3, w=True); b.and_reg(0, 14, 0, w=True); b.cbnz(0, "p1_one")
    ld(0, e["ST_FPS_ON"], w=True); b.cbz(0, "p1_one"); ld(0, e["ST_ECS_ON"], w=True); b.cbz(0, "p1_one"); ld(0, e["ST_VM_VERTS"], w=True); b.cmp_reg(14, 0); b.bcc("lo", "p1_one")
    b.cmp_reg(7, 9); b.csel(3, 7, 9, 3); b.add_imm(0, 14, 4); b.cmp_reg(0, 3); b.bcc("hi", "p1_one")          # x3 = end
    base(6, e["OFF_VERT_EID"], 2); b.ldr_u(4, 6, 0, w=True); b.orr_reg(2, 4, 4, lsl=32)                       # w4 = whose, x2 = twice
    same(b, "p1_one")
    # constants for all four
    ld_s = e["st_ldr_s"]
    for v, n in ((8, "ST_PLR_X"), (9, "ST_PLR_Y"), (10, "ST_PLR_Z"), (11, "ST_PLR_X_P"), (12, "ST_PLR_Y_P"), (13, "ST_PLR_Z_P")): ld_s(v, e[n]); b.dup_4s_s(v, v)
    for i, n in enumerate(("ST_CAM_COSP", "ST_CAM_SINP", "ST_CAM_COSP_P", "ST_CAM_SINP_P")): ld_s(0, e[n]); b.ins_s(26, i, 0)
    for i, n in enumerate(("ST_COSY_PREV", "ST_SINY_PREV")): ld_s(0, e[n]); b.ins_s(27, i, 0)
    b.load_f32(14, 0.08, tmp_w=0); b.dup_4s_s(14, 14); b.load_f32(21, -1.0, tmp_w=0); b.dup_4s_s(21, 21); b.load_f32(22, 0.14, tmp_w=0); b.dup_4s_s(22, 22)
    b.dup_4s_s(30, 30); b.dup_4s_s(31, 31)                                                                    # lane 0 stays what the single path reads
    base(5, e["OFF_WPOS"], 4); ld(1, e["ST_SMAP_CACHED"], w=True); ld(15, e["ST_CAM_STILL"], w=True)
    b.add_imm(31, 4, 1, w=True, s=True); b.bcc("ne", "v4_ns"); b.cbz(1, "p1_one"); b.cbnz(15, f"v4_{STATIC}1"); b.b(f"v4_{STATIC}0")
    b.label("v4_ns"); b.add_imm(31, 4, 2, w=True, s=True); b.bcc("eq", f"v4_{CLOTH}0")
    b.cbz(1, f"v4_{MOVING}0"); base(0, e["OFF_ECS_COMP"] + e["ECS_MOVED"]); b.ldr_w_lsl2(0, 0, 4); b.cbnz(0, f"v4_{MOVING}0")
    b.lsr_imm(1, 4, 5, w=True); base(0, e["OFF_ECS_COMP"] + e["ECS_VIS_MASK"]); b.ldr_w_lsl2(0, 0, 1); b.emit(0x1AC02400 | (4 << 16), "lsr w0, w0, w4"); b.movz(1, 1, w=True); b.and_reg(0, 0, 1, w=True); b.cbz(0, "p1_one")
    b.cbnz(15, f"v4_{ASLEEP}1"); b.b(f"v4_{ASLEEP}0")
    for kind, still in ((STATIC, 0), (STATIC, 1), (ASLEEP, 0), (ASLEEP, 1), (CLOTH, 0), (MOVING, 0)): loop(b, e, kind, still, base)
    b.label("p1_one")


def same(b, other):
    """x6 = at whose the next four are: all like x2, or go"""
    b.ldr_u(0, 6, 0); b.ldr_u(1, 6, 8); b.cmp_reg(0, 2); b.emit(0xFA400000 | (2 << 16) | (0 << 12) | (1 << 5), "ccmp x1, x2, #0, eq"); b.bcc("ne", other)


def loop(b, e, kind, still, base):
    L = f"v4_{kind}{still}"; full = kind in (CLOTH, MOVING)
    b.label(L)
    if kind == MOVING:   # rotation: rows to columns, bottom row 0
        base(0, e["OFF_ECS_COMP"] + e["ECS_ROT_MAT"]); b.add_reg(0, 0, 4, lsl=6); b.sub_imm(31, 31, FRAME)
        b.ldp_q(0, 1, 0, 0); b.ldr_q(2, 0, 32); b.vsub_4s(3, 3, 3); turn(b, (0, 1, 2, 3), (0, 1, 2, 3), (4, 5, 6, 7)); b.add_imm(1, 31, 0); b.stp_q(0, 1, 1, 0); b.str_q(2, 1, 32)
    if kind == MOVING: base(1, e["OFF_ECS_COMP"] + e["ECS_PREV_MAT"]); b.add_reg(1, 1, 4, lsl=6); base(8, e["OFF_ECS_COMP"] + e["ECS_POS"]); b.add_reg(8, 8, 4, lsl=4); base(15, e["OFF_ECS_COMP"] + e["ECS_PREV_POS"]); b.add_reg(15, 15, 4, lsl=4)
    if kind == CLOTH:
        base(1, e["OFF_CLOTH_CTL"]); b.ldr_u(1, 1, e["CC_V0"], w=True); b.sub_reg(1, 14, 1); base(8, e["OFF_CLOTH_PREV"]); b.add_reg(8, 8, 1, lsl=4)
    b.label(L + "n")
    # position: v3, v5, v6 in the world, v20 = u. Moving: v0, v1, v2 = its own, kept for the last frame
    b.ldp_q(0, 1, 10, 0); b.ldp_q(2, 3, 10, 32)
    if kind == MOVING:
        turn(b, (0, 1, 2, 3), (0, 1, 2, 20), (4, 5, 6, 7)); b.ldr_q(7, 8, 0); b.ldp_q(15, 16, 0, 0); b.ldr_q(17, 0, 32)
        for d, i, r in ((3, 0, 15), (5, 1, 16), (6, 2, 17)): b.dup_4s_el(d, 7, i); [b.vfmla_el(d, l, r, l) for l in range(3)]
    elif kind == ASLEEP:
        b.vtrn2_4s(4, 0, 1); b.vtrn2_4s(5, 2, 3); b.vtrn2_2d(20, 4, 5); b.ldp_q(0, 1, 5, 0); b.ldp_q(2, 3, 5, 32); turn(b, (0, 1, 2, 3), (3, 5, 6, 7), (4, 15, 16, 17))
    else: turn(b, (0, 1, 2, 3), (3, 5, 6, 20), (4, 15, 16, 17))
    if full: b.vsub_4s(7, 7, 7); turn(b, (3, 5, 6, 7), (4, 15, 16, 17), (18, 19, 23, 7)); b.stp_q(4, 15, 5, 0); b.stp_q(16, 17, 5, 32)
    # camera
    def view(x, y, z, yaw, cy, sy, cp, sp, out):
        """(x, y, z) relative to the eye -> out = side, up, depth. t = depth before the tilt"""
        rx, up, dp, t = out
        b.vfmul_el(rx, x, yaw, cy); b.vfmls_el(rx, z, yaw if sy else 25, sy if sy else 0); b.vfmul_el(t, x, yaw if sy else 25, sy if sy else 0); b.vfmla_el(t, z, yaw, cy)
        b.vfmul_el(up, y, 26, cp); b.vfmla_el(up, t, 26, sp); b.vfmul_el(dp, t, 26, cp); b.vfmls_el(dp, y, 26, sp)
    b.vfsub(4, 3, 8); b.vfsub(7, 5, 9); b.vfsub(15, 6, 10); view(4, 7, 15, 24, 0, 0, 0, 1, (16, 17, 18, 19))
    b.vfrecpe(23, 18); b.vfrecps(4, 18, 23); b.vfmul(23, 23, 4); b.vfcmgt(4, 14, 18); b.vbit(23, 21, 4)                       # v23 = 1/z, -1 behind the eye
    b.vfmul_el(16, 16, 28, 0); b.vorr(4, 30, 30); b.vfmla(4, 16, 23); b.vfmul_el(17, 17, 29, 0); b.vorr(7, 31, 31); b.vfmls(7, 17, 23); b.vfmul(20, 20, 23)
    turn(b, (4, 7, 23, 20), (4, 7, 15, 16), (17, 18, 19, 20)); b.stp_q(4, 7, 12, 0); b.stp_q(15, 16, 12, 32)
    # where it was in the last frame
    if not still:
        if kind == CLOTH: b.ldp_q(0, 1, 8, 0); b.ldp_q(2, 4, 8, 32); turn(b, (0, 1, 2, 4), (0, 1, 2, 4), (7, 15, 16, 17)); b.add_imm(8, 8, 64); o = (0, 1, 2)
        elif kind == MOVING:
            b.ldr_q(7, 15, 0); b.ldp_q(16, 17, 1, 0); b.ldr_q(18, 1, 32)
            for d, i, r in ((4, 0, 16), (15, 1, 17), (19, 2, 18)): b.dup_4s_el(d, 7, i); [b.vfmla_el(d, l, r, l) for l in range(3)]
            o = (4, 15, 19)
        else: o = (3, 5, 6)
        b.vfsub(4, o[0], 11); b.vfsub(7, o[1], 12); b.vfsub(15, o[2], 13); view(4, 7, 15, 27, 0, 1, 2, 3, (16, 17, 18, 19)); b.vfmax(18, 18, 22)
        b.vfmul_el(16, 16, 28, 0); b.vfmul(16, 16, 23); b.vfmul_el(17, 17, 29, 0); b.vfmul(17, 17, 23); b.vfmul(18, 18, 23); b.vsub_4s(19, 19, 19)
        P1 = e["_R_P1"]
        turn(b, (16, 17, 18, 19), (4, 7, 15, 16), (0, 1, 2, 20)); b.stp_q(4, 7, P1, 0); b.stp_q(15, 16, P1, 32); b.add_imm(P1, P1, 64)
    else: P1 = e["_R_P1"]; b.add_imm(P1, P1, 64)
    # light space and normal. Hall and bodies at rest: what is there from before is still right
    if full:
        x = 2
        b.adr(x, "p1_sm_fps"); b.ldp_q(0, 1, x, 0); b.ldp_q(2, 4, x, 32); b.orr_reg(2, 4, 4, lsl=32)
        for i, d in enumerate((7, 15, 16, 17)): b.vorr(d, 4, 4); b.vfmla_el(d, 0, 3, i); b.vfmla_el(d, 1, 5, i); b.vfmla_el(d, 2, 6, i)
        b.stp_q(7, 15, 16, 0); b.stp_q(16, 17, 16, 32)
        # normal
        b.ldp_q(0, 1, 11, 0); b.ldp_q(2, 3, 11, 32); n = (0, 1, 2, 3)
        if kind == MOVING:
            b.add_imm(2, 31, 0); b.ldp_q(4, 5, 2, 0); b.ldr_q(6, 2, 32); b.orr_reg(2, 4, 4, lsl=32); m = (7, 15, 16, 17)
            for s, d in zip(n, m): b.vfmul_el(d, 4, s, 0); b.vfmla_el(d, 5, s, 1); b.vfmla_el(d, 6, s, 2); b.emit(0x6E1C6400 | (s << 5) | d, f"mov v{d}.s[3], v{s}.s[3]")
            n = m
        b.stp_q(n[0], n[1], 13, 0); b.stp_q(n[2], n[3], 13, 32)
    for r in (10, 11, 12, 13, 16, 17, 5): b.add_imm(r, r, 64)
    b.add_imm(6, 6, 16); b.add_imm(14, 14, 4)
    # x0, x1 are taken in the loop of moving bodies: compare with the others
    b.add_imm(4, 14, 4); b.cmp_reg(4, 3); b.lsr_imm(4, 2, 32); b.bcc("hi", L + "x")
    if kind == MOVING: b.ldr_u(4, 6, 0); b.cmp_reg(4, 2); b.ldr_u(4, 6, 8); b.emit(0xFA400000 | (2 << 16) | (0 << 12) | (4 << 5), "ccmp x4, x2, #0, eq"); b.lsr_imm(4, 2, 32); b.bcc("eq", L + "n")
    else: same(b, L + "x"); b.b(L + "n")
    b.label(L + "x")
    if kind == MOVING: b.add_imm(31, 31, FRAME)
    b.b("p1_lp")
