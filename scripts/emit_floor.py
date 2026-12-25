#!/usr/bin/env python3
"""
Reflections in the wet floor of the range, in AArch64 machine code: one jittered ray per cell of 2 x 2 pixels (`emit_rays`), then a wide blur that lays them on the
floor (`emit_gloss`). From 1440p up Oryon takes cells of 4 x 4: the blur is 5 x 9 cells wide either way, so 4K traced nine times the rays of 720p for a picture
that is blurred at once. On screen the cells are still finer than those of 720p. c = log2 of the cell.
"""
import struct
import emit_air as AIR
SSR_STEPS = 20


def row0(b, e, c):
    """x8 = OFF_REFL texel of the tile's first cell, x9 = row stride in bytes"""
    b.mov_imm64(8, e["OFF_REFL"]); b.add_reg(8, 19, 8); b.ldr_u(9, 8, 4, w=True); b.add_imm(8, 8, 1, shift12=1)
    b.lsr_imm(0, 28, c, w=True); b.add_imm(0, 0, 4, w=True); b.mul(0, 0, 9); b.add_reg(8, 8, 0); b.add_reg(8, 8, 26, lsl=2 - c); b.add_imm(8, 8, 32)


def emit_rays(b, e, c):
    """glossy wet-concrete reflections: mirror rays marched in screen space against the depth buffer (ray depth grows 1.3x per step). The result waits in OFF_REFL"""
    K, KI, KV, st_ldr, st_ldr_s = (e[n] for n in "K KI KV st_ldr st_ldr_s".split()); T = "" if c == 1 else c; N = 1 << c; sh = 2 - c
    umaxp = lambda d, n, m: b.emit(0x6EA0A400 | m << 16 | n << 5 | d, "umaxp .4s")
    b.label(f"p11{T}_floor")
    if e["IS_N1X"]: b.sve_ptrue_s(0)
    st_ldr_s(0, e["ST_FOCAL_X"]); st_ldr_s(1, e["ST_FOCAL_Y"]); st_ldr_s(2, e["ST_CX"]); st_ldr_s(3, e["ST_CY"])
    b.ins_s(26, 0, 0); b.ins_s(26, 1, 1); b.ins_s(26, 2, 2); b.ins_s(26, 3, 3)  # v26 = (FX, FY, CX, CY)
    row0(b, e, c)
    KI(0, 0); b.movz(1, 64 // N, w=True); b.mov(2, 8)                            # this tile's texels: no floor so far
    b.label(f"p11f{T}_clr")
    for i in range(0, 256 // N, 32): b.stp_q(0, 0, 2, i)
    b.add_reg(2, 2, 9); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, f"p11f{T}_clr")
    b.mov(10, 28, w=True)
    b.label(f"p11f{T}_y")
    b.add_imm(0, 10, N - 1, w=True); b.cmp_reg(0, 25, w=True); b.bcc("gt", f"p11f{T}_ret")
    # Row constants: k = world dy per unit view z; floor depth z = (floor - eye) / k
    st_ldr_s(8, e["ST_CAM_COSP"]); st_ldr_s(9, e["ST_CAM_SINP"]); st_ldr_s(10, e["ST_PLR_Y"]); b.load_f32(11, e["FX_FLOOR_Y"], tmp_w=0); b.fsub(10, 11, 10)
    st_ldr_s(12, e["ST_FOCAL_Y"]); st_ldr_s(13, e["ST_CY"]); b.scvtf_s_w(0, 10)
    def floor_row(dy, s_yd, s_k, s_z):
        b.load_f32(14, dy, tmp_w=0); b.fadd(14, 0, 14); b.fsub(s_yd, 13, 14); b.fdiv(s_yd, s_yd, 12)
        b.fnmsub(s_k, s_yd, 8, 9); b.fdiv(s_z, 10, s_k)
    floor_row(N / 2, 17, 27, 20)                                                # sample row (middle of the cell)
    b.load_f32(14, -0.035, tmp_w=0); b.fcmp(27, 14); b.bcc("gt", f"p11f{T}_ny")     # at / above the horizon
    floor_row(N / 2 - 0.5, 1, 2, 28); floor_row(N / 2 + 0.5, 1, 2, 29)          # s28, s29 = exact floor depth of the two middle rows
    # tolerance = 0.4% z + 0.35 px worth of depth slope
    b.fmul(1, 20, 20); b.fabs(2, 10); b.fmul(2, 2, 12); b.fdiv(1, 1, 2); b.load_f32(2, 0.35, tmp_w=0); b.fmul(1, 1, 2)
    b.load_f32(2, 0.004, tmp_w=0); b.fmadd(1, 20, 2, 1); b.dup_4s_s(30, 1)      # v30 = eps
    b.dup_4s_s(28, 28); b.dup_4s_s(29, 29); b.dup_4s_s(20, 20); b.dup_4s_s(17, 17)
    b.fadd(1, 27, 27); b.fmsub(18, 1, 8, 17); b.dup_4s_s(18, 18)                # My = Yd - 2k cosP
    b.load_f32(2, 1.0, tmp_w=0); b.fmadd(19, 1, 9, 2); b.dup_4s_s(19, 19)       # Mz = 1 + 2k sinP
    b.dup_4s_s(27, 27)
    b.mul(14, 10, 22, w=True); b.lsl_imm(14, 14, 2); b.lsl_imm(15, 22, 2)       # x14 = row byte offset, x15 = stride
    b.mov(11, 26, w=True)
    if not e["IS_N1X"]: st_ldr(5, e["ST_TAA_FRAME"], w=True); b.lsr_imm(5, 5, 1, w=True); b.lsr_imm(0, 10, c, w=True); b.add_reg(5, 5, 0, w=True); b.movz(0, 1, w=True); b.and_reg(5, 5, 0, w=True)
    b.label(f"p11f{T}_x")
    b.cmp_reg(11, 24, w=True); b.bcc("gt", f"p11f{T}_ny")
    b.add_reg(12, 14, 11, lsl=2); b.add_reg(13, 21, 12)
    if not e["IS_N1X"]:                                                     # every other cell of eight, a chequered pattern that changes sides every second frame: the blur averages the cells that have a ray
        KI(6, 0)
        for h in (0, 1):
            if N == 2:
                b.ldp_q(0, 1, 13, 32 * h); b.add_reg(12, 13, 15); b.ldp_q(2, 3, 12, 32 * h)
                for v, zf in ((0, 28), (1, 28), (2, 29), (3, 29)): b.vfsub(v, v, zf); b.vfabs(v, v); b.vfcmge(v, 30, v)
                b.vorr(0, 0, 2); b.vorr(1, 1, 3); umaxp(4 + h, 0, 1)
            else:
                b.add_reg(12, 13, 15); b.ldp_q(0, 1, 12, 64 * h); b.ldp_q(2, 3, 12, 64 * h + 32); b.add_reg(12, 12, 15); b.ldp_q(16, 17 + 8, 12, 64 * h); b.ldp_q(22, 23, 12, 64 * h + 32)
                for v, zf in ((0, 28), (1, 28), (2, 28), (3, 28), (16, 29), (25, 29), (22, 29), (23, 29)): b.vfsub(v, v, zf); b.vfabs(v, v); b.vfcmge(v, 30, v)
                for v, w in ((0, 16), (1, 25), (2, 22), (3, 23)): b.vorr(v, v, w)
                umaxp(0, 0, 1); umaxp(2, 2, 3); umaxp(4 + h, 0, 2)
        b.vuzp1_4s(0, 4, 5); b.vuzp2_4s(1, 4, 5); b.dup_4s(2, 5); b.vcmtst_4s(2, 2, 2); b.vorr(25, 2, 2); b.vbsl(25, 1, 0)       # w5 = side of this row
    elif N == 2:
        b.ldp_q(0, 1, 13, 0); b.add_reg(13, 13, 15); b.ldp_q(2, 3, 13, 0)
        for v, zf in ((0, 28), (1, 28), (2, 29), (3, 29)): b.vfsub(v, v, zf); b.vfabs(v, v); b.vfcmge(v, 30, v)
        b.vuzp1_4s(4, 0, 1); b.vuzp2_4s(5, 0, 1); b.vorr(4, 4, 5); b.vuzp1_4s(5, 2, 3); b.vorr(4, 4, 5); b.vuzp2_4s(5, 2, 3); b.vorr(25, 4, 5)
    else:                                                                   # any of the eight pixels in the two middle rows
        b.add_reg(13, 13, 15); b.ldp_q(0, 1, 13, 0); b.ldp_q(2, 3, 13, 32); b.add_reg(13, 13, 15); b.ldp_q(4, 5, 13, 0); b.ldp_q(6, 7, 13, 32)
        for v in range(8): b.vfsub(v, v, 28 + v // 4); b.vfabs(v, v); b.vfcmge(v, 30, v)
        for v in range(4): b.vorr(v, v, v + 4)
        umaxp(0, 0, 1); umaxp(2, 2, 3); umaxp(25, 0, 2)
    b.umaxv_4s(0, 25); b.fmov_w_s(0, 0); b.cbz(0, f"p11f{T}_nx")
    b.dup_4s(0, 11); b.vscvtf_4s(0, 0); KV(1, *[(i * (1 if e["IS_N1X"] else 2) + 0.5) * N for i in range(4)]); b.vfadd(31, 0, 1) # v31 = px
    if not e["IS_N1X"]: b.lsl_imm(0, 5, c, w=True); b.dup_4s(1, 0); b.vscvtf_4s(1, 1); b.vfadd(31, 31, 1)
    b.dup_4s_el(1, 26, 2); b.vfsub(16, 31, 1); st_ldr_s(2, e["ST_FOCAL_X"]); b.load_f32(3, 1.0, tmp_w=0); b.fdiv(2, 3, 2); b.vfmul_el(16, 16, 2, 0) # Xd
    # interleaved-gradient noise, rotated every TAA frame
    b.scvtf_s_w(1, 10); b.load_f32(2, 0.00583715, tmp_w=0); b.fmul(1, 1, 2)
    st_ldr(0, e["ST_TAA_FRAME"], w=True)
    if e["IS_N1X"]: b.movz(1, 15, w=True); b.and_reg(0, 0, 1, w=True)
    else: b.movz(1, 1, w=True); b.and_reg(1, 0, 1, w=True); b.lsr_imm(0, 0, 2, w=True); b.movz(2, 15, w=True); b.and_reg(0, 0, 2, w=True); b.add_reg(0, 1, 0, lsl=1, w=True)    # a cell has its turn in two frames of four: count its turns, or its jitter falls into two heaps
    b.scvtf_s_w(2, 0); b.load_f32(3, 0.38196, tmp_w=0); b.fmadd(1, 2, 3, 1)
    b.dup_4s_s(1, 1); K(2, 0.06711056); b.vfmla(1, 31, 2); b.vfcvtms_4s(2, 1); b.vscvtf_4s(2, 2); b.vfsub(1, 1, 2)
    K(2, 52.9829189); b.vfmul(1, 1, 2); b.vfcvtms_4s(2, 1); b.vscvtf_4s(2, 2); b.vfsub(1, 1, 2)                 # v1 = u [0..1)
    K(2, 0.014); K(3, 0.0030); b.vorr(21, 2, 2); b.vfmla(21, 1, 3)                                              # v21 = first step
    K(2, 0.5); b.vfsub(1, 1, 2); K(2, 0.007); b.vorr(15, 16, 16); b.vfmla(15, 1, 2)                              # v15 = Mx (rough spread)
    KI(22, 0); KI(23, 0); K(24, -1.0)
    b.movz(1, SSR_STEPS, w=True)
    b.label(f"p11f{T}_step")
    K(0, 1.0); b.vorr(2, 0, 0); b.vfmla(2, 21, 19)                              # w = 1 + s Mz
    b.vfrecpe(3, 2); b.vfrecps(4, 2, 3); b.vfmul(3, 3, 4)
    b.vorr(4, 16, 16); b.vfmla(4, 21, 15); b.vfmul(4, 4, 3); b.vfmul_el(4, 4, 26, 0); b.dup_4s_el(5, 26, 2); b.vfadd(4, 4, 5) # sx
    b.vorr(6, 17, 17); b.vfmla(6, 21, 18); b.vfmul(6, 6, 3); b.vfmul_el(6, 6, 26, 1); b.dup_4s_el(5, 26, 3); b.vfsub(5, 5, 6) # sy
    b.vfcvtms_4s(4, 4); b.vfcvtms_4s(5, 5)
    b.dup_4s(6, 22); b.dup_4s(7, 23); b.vcmhi_4s(8, 6, 4); b.vcmhi_4s(9, 7, 5); b.vand(8, 8, 9); b.vand(8, 8, 25)
    b.vmul_4s(9, 5, 6); b.vadd_4s(9, 9, 4); b.vand(9, 9, 8)
    if e["IS_N1X"]: b.sve_ld1w_uxtw_lsl2(10, 0, 21, 9)
    else:
        b.vshl_4s(9, 9, 2)
        for lane in range(4): b.umov_s(0, 9, lane); b.ldr_reg(2, 21, 0, w=True); b.ins_s_w(10, lane, 2)
    b.vfmul(11, 20, 2); b.vfsub(11, 11, 10)                                     # delta = ray z - scene z
    b.vfcmgt_z(12, 11); b.vand(12, 12, 8); K(0, 0.98); b.vfcmgt(0, 10, 0); b.vand(12, 12, 0); b.vbic(12, 12, 22)
    K(0, 0.50); K(3, 0.02); b.vfmla(3, 21, 0); b.vfmul(3, 3, 20); b.vfcmgt(3, 3, 11); b.vand(12, 12, 3)         # thickness
    if not e["IS_N1X"]:                                                         # most steps hit nothing: only those that do need the secant. A ray that left the screen never comes back
        b.vbic(0, 8, 22); umaxp(0, 12, 0); b.umov_d(0, 0, 0); b.umov_d(2, 0, 1); b.cbnz(0, f"p11f{T}_sec"); b.label(f"p11f{T}_go"); b.vorr(24, 11, 11); b.cbz(2, f"p11f{T}_hit")
        K(0, 1.3); b.vfmul(21, 21, 0); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, f"p11f{T}_step"); b.b(f"p11f{T}_hit"); b.label(f"p11f{T}_sec")
    # secant between the previous sample (s / 1.3, delta v24) and this one
    K(0, 1.0 / 1.3); b.vfmul(3, 21, 0); b.vfsub(4, 21, 3); b.vfsub(5, 24, 11); K(0, -1e-4); b.vfmin(5, 5, 0)
    b.vfrecpe(6, 5); b.vfmul(6, 6, 24); K(0, 1.0); b.vfmin(6, 6, 0); KI(7, 0); b.vfmax(6, 6, 7); b.vfmla(3, 4, 6)
    b.vbit(23, 3, 12); b.vorr(22, 22, 12)
    if not e["IS_N1X"]: b.vbic(0, 8, 22); b.umaxv_4s(0, 0); b.fmov_w_s(2, 0); b.b(f"p11f{T}_go")
    else: b.vorr(24, 11, 11)
    if e["IS_N1X"]:
        b.vbic(0, 25, 22); b.umaxv_4s(0, 0); b.fmov_w_s(0, 0); b.cbz(0, f"p11f{T}_hit")
        K(0, 1.3); b.vfmul(21, 21, 0)
        b.sub_imm(1, 1, 1, w=True); b.cbnz(1, f"p11f{T}_step")
    b.label(f"p11f{T}_hit")
    # Fresnel + puddle mask at the floor point
    K(0, 1.0); b.vorr(1, 0, 0); b.vfmla(1, 16, 16); b.vfmla(1, 17, 17); b.vfrsqrte(1, 1); b.vfmla(0, 27, 1); KI(2, 0); b.vfmax(0, 0, 2)
    b.vfmul(1, 0, 0); b.vfmul(0, 0, 1)                                          # (1 - cos)^3
    K(13, 0.17); K(1, 0.95); b.vfmla(13, 0, 1)
    st_ldr_s(0, e["ST_CAM_SINP"]); st_ldr_s(1, e["ST_CAM_COSP"]); b.fmadd(0, 17, 0, 1)    # rz per unit z
    st_ldr_s(1, e["ST_SINY"]); st_ldr_s(2, e["ST_COSY"]); b.fmul(3, 0, 1); b.fmul(4, 0, 2)
    b.dup_4s_s(5, 3); b.vfmla_el(5, 16, 2, 0); b.dup_4s_s(6, 4); b.vfmls_el(6, 16, 1, 0); b.vfmul(5, 5, 20); b.vfmul(6, 6, 20)
    st_ldr_s(1, e["ST_PLR_X"]); b.dup_4s_s(1, 1); b.vfadd(5, 5, 1); st_ldr_s(1, e["ST_PLR_Z"]); b.dup_4s_s(1, 1); b.vfadd(6, 6, 1) # world x, z
    def wav(vd, vs, t0=0):
        """parabolic sine of (vs turns) -> [-1, 1]"""
        K(t0, 0.5); b.vfadd(t0, t0, vs); b.vfcvtms_4s(t0, t0); b.vscvtf_4s(t0, t0); b.vfsub(vd, vs, t0)
        b.vfabs(t0, vd); K(1, 16.0); K(2, 8.0); b.vfmls(2, t0, 1); b.vfmul(vd, vd, 2)
    K(3, 0.31); b.vfmul(3, 6, 3); wav(7, 3); K(3, 0.23); b.vfmul(3, 5, 3); K(4, 0.17); b.vfmla(3, 7, 4); wav(8, 3)
    K(3, 0.47); b.vfmul(3, 5, 3); wav(7, 3); K(3, 0.29); b.vfmul(3, 6, 3); K(4, 0.21); b.vfmla(3, 7, 4); wav(9, 3)
    K(0, 0.56); K(1, 0.34); b.vfmla(0, 8, 1); b.vfmla(0, 9, 1); K(1, 0.26); b.vfmax(0, 0, 1); K(1, 1.0); b.vfmin(0, 0, 1)
    b.vfmul(13, 13, 0)                                                          # v13 = reflectance
    # Fetch the reflected colour
    K(0, 1.0); b.vorr(2, 0, 0); b.vfmla(2, 23, 19); b.vfrecpe(3, 2); b.vfrecps(4, 2, 3); b.vfmul(3, 3, 4)
    b.vorr(4, 16, 16); b.vfmla(4, 23, 15); b.vfmul(4, 4, 3); b.vfmul_el(4, 4, 26, 0); b.dup_4s_el(5, 26, 2); b.vfadd(4, 4, 5)
    b.vorr(6, 17, 17); b.vfmla(6, 23, 18); b.vfmul(6, 6, 3); b.vfmul_el(6, 6, 26, 1); b.dup_4s_el(5, 26, 3); b.vfsub(5, 5, 6)
    b.scvtf_s_w(0, 22); b.dup_4s_s(0, 0); b.vfsub(1, 0, 4); b.vfmin(1, 1, 4); b.vfmin(1, 1, 5)                  # px from the screen edge
    b.scvtf_s_w(0, 22); b.load_f32(2, 14.0, tmp_w=0); b.fdiv(0, 2, 0); b.vfmul_el(1, 1, 0, 0); K(0, 1.0); b.vfmin(1, 1, 0); KI(2, 0); b.vfmax(1, 1, 2)
    b.vand(1, 1, 22); b.vfmul(14, 13, 1)                                        # v14 = weight (0 = miss)
    b.vfcvtms_4s(4, 4); b.vfcvtms_4s(5, 5); KI(2, 0); b.vsmax_4s(4, 4, 2); b.vsmax_4s(5, 5, 2)
    b.sub_imm(0, 22, 1, w=True); b.dup_4s(2, 0); b.vsmin_4s(4, 4, 2); b.sub_imm(0, 23, 1, w=True); b.dup_4s(2, 0); b.vsmin_4s(5, 5, 2)
    b.dup_4s(2, 22); b.vmul_4s(5, 5, 2); b.vadd_4s(5, 5, 4)
    if e["IS_N1X"]: b.sve_ld1w_uxtw_lsl2(4, 0, 20, 5)
    else:
        b.vshl_4s(5, 5, 2)
        for lane in range(4): b.umov_s(0, 5, lane); b.ldr_reg(2, 20, 0, w=True); b.ins_s_w(4, lane, 2)
    KI(2, 0xFF); K(3, 1.0 / 255.0)
    b.vushr_4s(5, 4, 16); b.vand(5, 5, 2); b.vushr_4s(6, 4, 8); b.vand(6, 6, 2); b.vand(7, 4, 2)
    for c in (5, 6, 7): b.vucvtf_4s(c, c); b.vfmul(c, c, 3); b.vfmul(c, c, c)
    b.vfmax(0, 5, 6); b.vfmax(0, 0, 7); b.vfmul(0, 0, 0); b.vfmul(0, 0, 0); K(1, 0.45); K(2, 2.15); b.vfmla(1, 0, 2); b.vfmul(1, 1, 14) # lamps carry HDR punch
    KV(3, 0.016, 0.020, 0.030, 0.0); b.vfsub(0, 13, 14)                         # misses reflect the dim hall
    for i, c in enumerate((5, 6, 7)): b.vfmul(c, c, 1); b.vfmla_el(c, 0, 3, i)
    # Store the added light and the reflectance; pass 2 does the rest
    KI(8, 0); K(3, 255.0); K(2, 255.0 * 255.0 / 3.0); K(1, 1e-6)
    for i, c in enumerate((5, 6, 7)):
        b.vfmul(c, c, 2); b.vfmax(c, c, 1); b.vfrsqrte(4, c); b.vfmul(0, 4, 4); b.vfrsqrts(0, 0, c); b.vfmul(4, 4, 0); b.vfmul(c, c, 4); b.vfmin(c, c, 3)
        b.vfcvtzs(c, c); (b.vshl_4s(c, c, 16 - 8 * i) if i < 2 else None); b.vorr(8, 8, c)
    K(2, 255.0 / 1.1); b.vfmul(2, 13, 2); b.vfmin(2, 2, 3); b.vfcvtzs(2, 2); b.vshl_4s(2, 2, 24); b.vorr(8, 8, 2); b.vand(8, 8, 25)
    b.sub_reg(0, 11, 26, w=True); b.add_reg(0, 8, 0, lsl=sh)
    if e["IS_N1X"]: b.str_q(8, 0, 0)
    else: b.dup_4s(2, 5); b.vcmtst_4s(2, 2, 2); b.vbic(0, 8, 2); b.vand(1, 8, 2); b.vzip1_4s(2, 0, 1); b.vzip2_4s(3, 0, 1); b.stp_q(2, 3, 0, 0)
    b.label(f"p11f{T}_nx")
    b.add_imm(11, 11, (4 if e["IS_N1X"] else 8) * N, w=True); b.b(f"p11f{T}_x")
    b.label(f"p11f{T}_ny")
    b.add_reg(8, 8, 9)
    b.add_imm(10, 10, N, w=True); b.b(f"p11f{T}_y")
    b.label(f"p11f{T}_ret"); b.ret()


def emit_gloss(b, e, c):
    """rough concrete smears its reflections, mostly along the line of sight: 5 x 9 tent over the rays"""
    K, KI, KV, st_ldr, st_ldr_s = (e[n] for n in "K KI KV st_ldr st_ldr_s".split()); T = "" if c == 1 else c; N = 1 << c; sh = 2 - c; F = 80 if c == 1 else 256
    ZR = (28, 29) if N == 2 else (28, 29, 21, 22)                            # exact floor depth of every row of the cell
    b.label(f"p11{T}_gloss")
    row0(b, e, c)
    b.sub_imm(31, 31, F)
    b.mov(10, 28, w=True)
    b.label(f"p11g{T}_y")
    b.add_imm(0, 10, N - 1, w=True); b.cmp_reg(0, 25, w=True); b.bcc("gt", f"p11g{T}_ret")
    # Row constants: k = world dy per unit view z; floor depth z = (floor - eye) / k
    st_ldr_s(8, e["ST_CAM_COSP"]); st_ldr_s(9, e["ST_CAM_SINP"]); st_ldr_s(10, e["ST_PLR_Y"]); b.load_f32(11, e["FX_FLOOR_Y"], tmp_w=0); b.fsub(10, 11, 10)
    st_ldr_s(12, e["ST_FOCAL_Y"]); st_ldr_s(13, e["ST_CY"]); b.scvtf_s_w(0, 10)
    def floor_row(dy, s_yd, s_k, s_z):
        b.load_f32(14, dy, tmp_w=0); b.fadd(14, 0, 14); b.fsub(s_yd, 13, 14); b.fdiv(s_yd, s_yd, 12)
        b.fnmsub(s_k, s_yd, 8, 9); b.fdiv(s_z, 10, s_k)
    floor_row(N / 2, 17, 27, 20)                                                # sample row (middle of the cell)
    b.load_f32(14, -0.035, tmp_w=0); b.fcmp(27, 14); b.bcc("gt", f"p11g{T}_ny")     # at / above the horizon
    for i, v in enumerate(ZR): floor_row(i + 0.5, 1, 2, v)
    # tolerance = 0.4% z + 0.35 px worth of depth slope
    b.fmul(1, 20, 20); b.fabs(2, 10); b.fmul(2, 2, 12); b.fdiv(1, 1, 2); b.load_f32(2, 0.35, tmp_w=0); b.fmul(1, 1, 2)
    b.load_f32(2, 0.004, tmp_w=0); b.fmadd(1, 20, 2, 1); b.dup_4s_s(30, 1)      # v30 = eps
    for v in (*ZR, 20, 17): b.dup_4s_s(v, v)
    b.fadd(1, 27, 27); b.fmsub(18, 1, 8, 17); b.dup_4s_s(18, 18)                # My = Yd - 2k cosP
    b.load_f32(2, 1.0, tmp_w=0); b.fmadd(19, 1, 9, 2); b.dup_4s_s(19, 19)       # Mz = 1 + 2k sinP
    b.dup_4s_s(27, 27)
    b.mul(14, 10, 22, w=True); b.lsl_imm(14, 14, 2); b.lsl_imm(15, 22, 2)       # x14 = row byte offset, x15 = stride
    b.mov(11, 26, w=True)
    b.label(f"p11g{T}_x")
    b.cmp_reg(11, 24, w=True); b.bcc("gt", f"p11g{T}_ny")
    b.add_reg(12, 14, 11, lsl=2); b.add_reg(13, 21, 12)
    if N == 2:
        b.ldp_q(0, 1, 13, 0); b.add_reg(13, 13, 15); b.ldp_q(2, 3, 13, 0)
        for v, zf in ((0, 28), (1, 28), (2, 29), (3, 29)): b.vfsub(v, v, zf); b.vfabs(v, v); b.vfcmge(v, 30, v)
        b.stp_q(0, 1, 31, 0); b.stp_q(2, 3, 31, 32)                           # per-pixel floor masks
        b.vuzp1_4s(4, 0, 1); b.vuzp2_4s(5, 0, 1); b.vorr(4, 4, 5); b.vuzp1_4s(5, 2, 3); b.vorr(4, 4, 5); b.vuzp2_4s(5, 2, 3); b.vorr(25, 4, 5)
    else:
        KI(25, 0)
        for r in range(4):
            b.ldp_q(0, 1, 13, 0); b.ldp_q(2, 3, 13, 32); b.add_reg(13, 13, 15)
            for v in range(4): b.vfsub(v, v, ZR[r]); b.vfabs(v, v); b.vfcmge(v, 30, v); b.vorr(25, 25, v)
            b.stp_q(0, 1, 31, 64 * r); b.stp_q(2, 3, 31, 64 * r + 32)
    b.umaxv_4s(0, 25); b.fmov_w_s(0, 0); b.cbz(0, f"p11g{T}_nx")
    b.sub_reg(0, 11, 26, w=True); b.add_reg(0, 8, 0, lsl=sh); b.sub_reg(0, 0, 9, lsl=2)   # x0 = texel (x, y - 4)
    KI(16, 0); KI(18, 0); KI(19, 0)
    for r in range(9):
        wr = 5 - abs(r - 4)
        KI(24, wr)
        for t, wt in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1)):
            KV(23, *([wr * wt * 0x10001] * 4), fmt="I")
            b.ldur_q(0, 0, t * 4); b.vuxtl_8h(1, 0); b.vuxtl2_8h(2, 0); b.vmla_8h(16, 1, 23); b.vmla_8h(18, 2, 23)
            b.vcmtst_4s(0, 0, 0); KI(1, wr * wt); b.vand(0, 0, 1); b.vadd_4s(19, 19, 0)
        if r < 8: b.add_reg(0, 0, 9)
    b.vucvtf_4s(19, 19); K(0, 1.0); b.vfmax(19, 19, 0); b.vfrecpe(1, 19); b.vfrecps(2, 19, 1); b.vfmul(1, 1, 2); K(2, 1.0 / 255.0); b.vfmul(19, 1, 2)
    KI(3, 0xFFFF)
    b.vuzp1_4s(1, 16, 18); b.vuzp2_4s(2, 16, 18)                                # (B | G << 16), (R | A << 16)
    b.vand(7, 1, 3); b.vushr_4s(6, 1, 16); b.vand(5, 2, 3); b.vushr_4s(13, 2, 16)
    for c in (5, 6, 7, 13): b.vucvtf_4s(c, c); b.vfmul(c, c, 19)
    K(1, 3.0)
    for c in (5, 6, 7): b.vfmul(c, c, c); b.vfmul(c, c, 1)
    K(1, 1.1); b.vfmul(13, 13, 1)
    # Apply to both rows, two quads each
    K(12, 1.0); K(0, 0.40); b.vfmls(12, 13, 0)                                  # energy lost from the diffuse floor
    KI(2, 0xFF); K(3, 1.0 / 255.0)
    b.add_reg(12, 20, 12)
    for row in range(N):
        for h in range(N):
            z = (b.vzip2_4s if h else b.vzip1_4s) if N == 2 else (lambda d, n, m: b.dup_4s_el(d, n, h))       # the cell of each pixel
            b.ldr_q(0, 12, h * 16)
            for i, (bit, rv, out) in enumerate(((16, 5, 8), (8, 6, 9), (0, 7, 10))):
                if bit: b.vushr_4s(out, 0, bit); b.vand(out, out, 2)
                else: b.vand(out, 0, 2)
                b.vucvtf_4s(out, out); b.vfmul(out, out, 3); b.vfmul(out, out, out); z(1, 12, 12); b.vfmul(out, out, 1); z(1, rv, rv); b.vfadd(out, out, 1)
                K(1, 1.0); b.vfmin(out, out, 1); K(1, 1e-6); b.vfmax(out, out, 1); b.vfrsqrte(1, out); b.vfmul(out, out, 1); K(1, 255.0); b.vfmul(out, out, 1); b.vfcvtzs(out, out)
            b.vshl_4s(8, 8, 16); b.vshl_4s(9, 9, 8); b.vorr(8, 8, 9); b.vorr(8, 8, 10); KI(1, 0xFF000000); b.vorr(8, 8, 1)
            b.ldr_q(1, 31, row * 16 * N + h * 16); b.vbif(8, 0, 1); b.str_q(8, 12, h * 16)
        b.add_reg(12, 12, 15)
    b.label(f"p11g{T}_nx")
    b.add_imm(11, 11, 4 * N, w=True); b.b(f"p11g{T}_x")
    b.label(f"p11g{T}_ny")
    b.add_reg(8, 8, 9)
    b.add_imm(10, 10, N, w=True); b.b(f"p11g{T}_y")
    b.label(f"p11g{T}_ret"); b.add_imm(31, 31, F); b.ret()


def emit_pick(b, e, name):
    """big pictures take the coarse cells, if whole cells fill the frame. w22, w23 = size of the frame"""
    b.cmp_imm(22, 2560, w=True); b.bcc("lo", name + "_fine"); b.movz(1, 15, w=True); b.and_reg(0, 22, 1, w=True); b.movz(1, 3, w=True); b.and_reg(1, 23, 1, w=True); b.orr_reg(0, 0, 1, w=True); b.cbnz(0, name + "_fine", w=True)
    b.bl(name.replace("p11", "p112")); b.b(name + "_end"); b.label(name + "_fine"); b.bl(name); b.label(name + "_end")


def emit_lay(b, e, c):
    """Oryon: the same tent, first along the rows of cells, then down the columns (14 samples instead of 45), and every pixel mixes the four cells around it. FP16, eight pixels at a time;
    colours are 0..255, their squares just fit. x20 picture, x21 depth, x22 width, x24..x26, x28 tile"""
    u = b.emit; F = AIR.fp16(b); sub, mul, mla, mls, fmax, fmin, add, recpe, recps, rsqrte, rsqrts, ucvtf, cvtzu = (F[n] for n in "sub mul mla mls fmax fmin add recpe recps rsqrte rsqrts ucvtf cvtzu".split())
    KI, st_ldr_s = e["KI"], e["st_ldr_s"]; KW, KH = AIR.pool16(b, e); T = "" if c == 1 else c; N = 1 << c; lb = lambda n: f"p11g{T}_{n}"
    CELLS = 64 // N; COLS = CELLS + 4; RB = 2 * (COLS + 4)                  # columns -2 .. CELLS + 1, a row of one channel
    HR = (COLS * 10 + 15) & ~15; PL = (CELLS + 10) * HR; LN = PL + (CELLS + 2) * 4 * RB; FRAME = LN + 4 * RB
    def KHI(d, x): KI(d, x << 16 | x)
    ldrd = lambda t, n, o: u(0xFD400000 | o // 8 << 10 | n << 5 | t, f"ldr d{t}, [x{n}, #{o}]"); strd = lambda t, n, o: u(0xFD000000 | o // 8 << 10 | n << 5 | t, f"str d{t}, [x{n}, #{o}]")
    addl = lambda d, n, m, h=0: u((0x6E200000 if h else 0x2E200000) | m << 16 | n << 5 | d, "uaddl .8h"); mlal = lambda d, n, m, h=0: u((0x6E208000 if h else 0x2E208000) | m << 16 | n << 5 | d, "umlal .8h")
    shl8h = lambda d, n, s: u(0x4F105400 | s << 16 | n << 5 | d, "shl .8h"); mlai = lambda d, n, m, i: u(0x6F400000 | (i & 1) << 20 | (i >> 1 & 1) << 21 | (i >> 2) << 11 | m << 16 | n << 5 | d, "mla .8h by element")
    uzp1h, uzp2h, uzp1b, uzp2b = (lambda op: lambda d, n, m: b._v3(op, "uzp", d, n, m))(0x4E401800), (lambda op: lambda d, n, m: b._v3(op, "uzp", d, n, m))(0x4E405800), (lambda op: lambda d, n, m: b._v3(op, "uzp", d, n, m))(0x4E001800), (lambda op: lambda d, n, m: b._v3(op, "uzp", d, n, m))(0x4E005800)
    xtn = lambda d, n: u(0x0E612800 | n << 5 | d, "xtn .4h"); ushr8 = lambda d, n: u(0x6F180400 | n << 5 | d, "ushr .8h, #8")
    b.label(f"p11{T}_gloss"); row0(b, e, c)
    b.mov(2, 8); b.movz(1, CELLS, w=True); KI(0, 0); b.label(lb("any"))                                        # no floor in this tile: done
    for i in range(0, CELLS * 4, 32): b.ldp_q(1, 2, 2, i); b.vorr(0, 0, 1); b.vorr(0, 0, 2)
    b.add_reg(2, 2, 9); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, lb("any"), w=True); b.umaxv_4s(0, 0); b.fmov_w_s(0, 0); b.cbnz(0, lb("go"), w=True); b.ret(); b.label(lb("go"))
    b.mov_imm32(0, FRAME); u(0xCB2063FF, "sub sp, sp, x0")
    # ---- along the rows: rows -5 .. CELLS + 4, weights 1 2 3 2 1. Sums of B G R A, then how much of the weight lay on the floor
    b.sub_reg(3, 8, 9, lsl=2); b.sub_reg(3, 3, 9); b.sub_imm(3, 3, 8); b.add_imm(4, 31, 0); b.movz(5, CELLS + 10, w=True); KI(30, 0x03030303)
    b.label(lb("h")); b.mov(2, 3); b.mov(1, 4); b.add_imm(0, 4, COLS * 8); b.movz(6, COLS // 4, w=True)
    b.label(lb("hx"))
    for i in range(5): b.ldur_q(i, 2, 4 * i - 8)
    for h, d in ((0, 5), (1, 6)): addl(d, 0, 4, h); addl(7, 1, 3, h); shl8h(7, 7, 1); b.vadd_8h(d, d, 7); mlal(d, 2, 30, h)
    for i in range(5): b.vcmtst_4s(i, i, i)
    b.vadd_4s(0, 0, 4); b.vadd_4s(1, 1, 3); b.vadd_4s(1, 1, 2); b.vadd_4s(0, 0, 2); b.vadd_4s(1, 1, 1); b.vadd_4s(0, 0, 1); u(0x6EA0B800, "neg v0.4s, v0.4s"); xtn(0, 0)
    b.stp_q_post(5, 6, 1, 32); strd(0, 0, 0); b.add_imm(0, 0, 8); b.add_imm(2, 2, 16); b.sub_imm(6, 6, 1, w=True); b.cbnz(6, lb("hx"), w=True)
    b.add_imm(4, 4, HR); b.add_reg(3, 3, 9); b.sub_imm(5, 5, 1, w=True); b.cbnz(5, lb("h"), w=True)
    # ---- down the columns: rows -1 .. CELLS, weights 1 2 3 4 5 4 3 2 1 -> light added (0 .. 65025) and what the floor keeps of its own
    e["KV"](15, 2 << 16 | 1, 4 << 16 | 3, 5, 0, fmt="I"); KH(31, 1.0); KH(30, 3.0); KH(29, 65025.0); KH(28, -0.44 / 255)
    b.add_imm(3, 31, 0); b.mov_imm32(4, PL); b.add_imm(0, 31, 0); b.add_reg(4, 0, 4); b.movz(5, CELLS + 2, w=True)
    b.label(lb("v")); b.mov(1, 3); b.add_imm(0, 3, COLS * 8); b.mov(2, 4); b.movz(6, COLS // 4, w=True)
    b.label(lb("vx")); b.ldp_q(0, 1, 1, 0); ldrd(2, 0, 0)
    for r in range(1, 9):
        b.ldr_q(3, 1, r * HR); b.ldr_q(4, 1, r * HR + 16); ldrd(5, 0, r * HR); w = 4 - abs(r - 4)
        for d, n in ((0, 3), (1, 4), (2, 5)): mlai(d, n, 15, w)
    for v in (0, 1, 2): ucvtf(v, v)
    fmax(2, 2, 31); recpe(3, 2); recps(4, 2, 3); mul(3, 3, 4); b.vzip1_8h(4, 3, 3); b.vzip1_4s(5, 4, 4); b.vzip2_4s(6, 4, 4); mul(0, 0, 5); mul(1, 1, 6)
    uzp1h(2, 0, 1); uzp2h(3, 0, 1); uzp1h(0, 2, 3); uzp2h(1, 2, 3)                                             # B B B B G G G G, R R R R A A A A
    b.vorr(4, 31, 31); mla(4, 1, 28)
    for v in (0, 1): mul(v, v, v); mul(v, v, 30); fmin(v, v, 29)
    strd(0, 2, 0); b.vext_16b(0, 0, 0, 8); strd(0, 2, RB); strd(1, 2, 2 * RB); b.vext_16b(4, 4, 4, 8); strd(4, 2, 3 * RB)
    b.add_imm(1, 1, 32); b.add_imm(0, 0, 8); b.add_imm(2, 2, 8); b.sub_imm(6, 6, 1, w=True); b.cbnz(6, lb("vx"), w=True)
    b.add_imm(3, 3, HR); b.add_imm(4, 4, 4 * RB); b.sub_imm(5, 5, 1, w=True); b.cbnz(5, lb("v"), w=True)
    # ---- on the floor
    b.adr(1, lb("tab")); b.ldp_q(26, 27, 1, 0); b.ldr_q(28, 1, 32); KH(23, 1e-3); KH(24, 0.5); KHI(30, 0x00FF); KHI(31, 0xFF00); b.lsl_imm(15, 22, 2)
    b.mov(10, 28, w=True); b.mul(14, 10, 22, w=True); b.lsl_imm(14, 14, 2)
    b.label(lb("y")); b.cmp_reg(10, 25, w=True); b.bcc("gt", lb("ret"))
    st_ldr_s(1, e["ST_CY"]); st_ldr_s(2, e["ST_FOCAL_Y"]); st_ldr_s(3, e["ST_CAM_COSP"]); st_ldr_s(4, e["ST_CAM_SINP"]); st_ldr_s(5, e["ST_PLR_Y"]); b.load_f32(6, e["FX_FLOOR_Y"], tmp_w=0); b.fsub(5, 6, 5)     # s5 = floor - eye
    b.scvtf_s_w(0, 10); b.load_f32(6, 0.5, tmp_w=0); b.fadd(0, 0, 6); b.fsub(0, 1, 0); b.fdiv(0, 0, 2); b.fnmsub(7, 0, 3, 4); b.load_f32(6, -0.035, tmp_w=0); b.fcmp(7, 6); b.bcc("gt", lb("ny"))      # at / above the horizon
    b.fdiv(6, 5, 7); b.dup_4s_s(21, 6)                                                                         # depth of the floor in this row; tolerance = 0.4 % of it + 0.35 px worth of its slope
    b.fmul(0, 6, 6); b.fabs(1, 5); b.fmul(1, 1, 2); b.fdiv(0, 0, 1); b.load_f32(1, 0.35, tmp_w=0); b.fmul(0, 0, 1); b.load_f32(1, 0.004, tmp_w=0); b.fmadd(0, 6, 1, 0); b.dup_4s_s(22, 0)
    b.sub_reg(0, 10, 28, w=True); b.movz(1, N - 1, w=True); b.and_reg(1, 0, 1, w=True); b.lsr_imm(0, 0, c, w=True); b.add_imm(0, 0, 1, w=True); b.movz(2, 4 * RB, w=True); b.mov_imm32(3, PL); b.madd(3, 0, 2, 3); b.add_imm(0, 31, 0); b.add_reg(3, 0, 3)
    b.sub_reg(4, 3, 2); b.add_reg(5, 3, 2); b.cmp_imm(1, N // 2, w=True); b.csel(4, 4, 5, 3); b.adr(2, lb("tab")); b.add_reg(2, 2, 1, lsl=1); u(0x7D400000 | 48 // 2 << 10 | 2 << 5 | 16, "ldr h16, [x2, #48]"); u(0x4E020400 | 16 << 5 | 16, "dup v16.8h, v16.h[0]")
    b.mov_imm32(1, LN); b.add_reg(13, 0, 1)                                                                    # x13 = this row, between two rows of cells
    for o in range(0, 4 * RB, 32): b.ldp_q(0, 1, 3, o); b.ldp_q(2, 3, 4, o); [(sub(2 + i, 2 + i, i), mla(i, 2 + i, 16)) for i in (0, 1)]; b.stp_q(0, 1, 13, o)
    b.add_imm(13, 13, 2); b.mov(11, 26, w=True)
    b.label(lb("x")); b.cmp_reg(11, 24, w=True); b.bcc("gt", lb("ny")); b.add_reg(12, 14, 11, lsl=2)
    b.add_reg(0, 21, 12); b.ldp_q(0, 1, 0, 0)
    for v in (0, 1): b.vfsub(v, v, 21); b.vfabs(v, v); b.vfcmge(v, 22, v)
    uzp1h(25, 0, 1); b.umaxv_4s(2, 25); b.fmov_w_s(0, 2); b.cbz(0, lb("nx"), w=True)
    b.add_reg(12, 20, 12); b.ldp_q(17, 18, 12, 0); uzp1b(0, 17, 18); uzp2b(1, 17, 18); ushr8(2, 0); b.vand(0, 0, 30); b.vand(1, 1, 30)
    for p in range(4): b.ldur_q(4, 13, p * RB); b.vtbl_16b(8 + p, 4, 26); b.vtbl_16b(5, 4, 27); sub(5, 5, 8 + p); mla(8 + p, 5, 28)
    for v in range(3): ucvtf(v, v); mul(v, v, v); mla(8 + v, v, 11); fmin(v, 8 + v, 29); fmax(v, v, 23); rsqrte(4, v); mul(v, v, 4); rsqrts(5, v, 4); b.vorr(6, 24, 24); mla(6, v, 5); cvtzu(v, 6)
    shl8h(2, 2, 8); b.vorr(0, 0, 2); b.vorr(1, 1, 31); b.vzip1_16b(2, 0, 1); b.vzip2_16b(3, 0, 1); b.vzip1_8h(4, 25, 25); b.vzip2_8h(5, 25, 25); b.vbif(2, 17, 4); b.vbif(3, 18, 5); b.stp_q(2, 3, 12, 0)
    b.label(lb("nx")); b.add_imm(11, 11, 8, w=True); b.add_imm(13, 13, 16 // N); b.b(lb("x"))
    b.label(lb("ny")); b.add_imm(10, 10, 1, w=True); b.add_reg(14, 14, 15); b.b(lb("y"))
    b.label(lb("ret")); b.mov_imm32(0, FRAME); u(0x8B2063FF, "add sp, sp, x0"); b.ret()
    b.align(16); b.label(lb("tab"))                                                                            # cell under each of 8 pixels, its neighbour on the nearer side, share of that; then the same down a column
    A = [1 + i // N for i in range(8)]; B = [a + (1 if i % N >= N // 2 else -1) for i, a in enumerate(A)]; W = [abs((i % N + 0.5) / N - 0.5) for i in range(8)]
    for l in (A, B): b.data(bytes(x for i in l for x in (2 * i, 2 * i + 1)), "cells")
    b.data(struct.pack("<8e", *W), "shares"); b.data(struct.pack("<8e", *W), "shares")
