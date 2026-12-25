#!/usr/bin/env python3
"""
Level of detail for dense showroom models (no first person, no ECS, no skeleton), in AArch64 machine code. When the camera is far enough away that many
triangles are smaller than a pixel, the vertices are snapped to a grid whose cells are about one pixel wide (--lod <pixels>, default 1, 0 = off):

    vertices in the same cell with the same texture coordinate and normal direction (sign octant) become one; vertices that only share the cell stay apart
    but move to one common position, so no cracks open; triangles with two corners in one cell vanish; triangles that became identical are kept once

The original mesh is copied on first use into the memory the .obj parser no longer needs. The mesh is rebuilt only when the wanted grid leaves a 1.6x band
(~10 ms, on the main thread). Vertex and triangle counts are rounded up to whole work items: the workers know only the counts of the full mesh.
"""
MIN_TRIS, MAX_TRIS, MAX_VERTS = 60000, 500000, 1 << 19
B_V, B_N, B_T = 0x00000000, 0x00A00000, 0x01400000             # copies of vertices, normals, triangles (arena offsets, OFF_OBJ_RAW)
H_K, H_C, H_T, B_KEY, B_MAP = 0x01C00000, 0x02000000, 0x02400000, 0x02800000, 0x02D00000   # hash tables (key, cell, triangle), keys, old -> new vertex
B_ST = 0x03000000                                              # f32 min[4], longest side, radius; u32 vertices, triangles, vertices / triangles without floor
T_V, T_N, B_FIN = 0x03010000, 0x03810000, 0x04010000              # merged vertices before unused ones are dropped, merged -> final vertex + 1
GRIDS = (128, 181, 256, 362, 512, 724)                          # finer ones save < 7 % and cost 6 dB (37 instead of 44): up close the full mesh is drawn
KMUL = 0x9E3779B97F4A7C15


def emit_lod(b, e):
    st_ldr, st_str, st_ldr_s, st_str_s = e["st_ldr"], e["st_str"], e["st_ldr_s"], e["st_str_s"]; S = lambda n: e[n]
    def base(r, off, tmp=17): b.mov_imm64(tmp, off); b.add_reg(r, 19, tmp)
    def copy(dst, src, n, lbl):                                # n x 16 bytes (n > 0, clobbers dst, src, n)
        b.label(lbl); b.ldr_q(0, src, 0); b.str_q(0, dst, 0); b.add_imm(src, src, 16); b.add_imm(dst, dst, 16); b.sub_imm(n, n, 1); b.cbnz(n, lbl)
    def probe(tag, table, hr, w, hit, miss):                   # open addressing: w = entry - 1 at hr; miss = empty slot, falls through with a candidate
        b.label(tag); b.ldr_w_lsl2(w, table, hr); b.cbz(w, miss, w=True); b.sub_imm(w, w, 1, w=True)

    b.align(16); b.label("lod_update")
    st_ldr(0, S("ST_LOD_ON"), w=True); b.cmp_imm(0, 1, w=True); b.bcc("eq", "lod_pick"); b.bcc("hi", "lod_off")
    b.movz(0, 2, w=True); st_str(0, S("ST_LOD_ON"), w=True)
    for f in ("ST_FPS_ON", "ST_ECS_ON", "ST_SKEL_ON"): st_ldr(0, S(f), w=True); b.cbnz(0, "lod_off")
    st_ldr_s(0, S("ST_LOD_PX")); b.fcmp_zero(0); b.bcc("le", "lod_off")
    st_ldr(1, S("ST_NOODLE_TRIS"), w=True); b.mov_imm32(0, MIN_TRIS); b.cmp_reg(1, 0, w=True); b.bcc("lo", "lod_off")
    b.mov_imm32(0, MAX_TRIS); b.cmp_reg(1, 0, w=True); b.bcc("hi", "lod_off")
    b.mov_imm32(0, MAX_VERTS); b.cmp_reg(22, 0); b.bcc("hi", "lod_off")
    b.movz(0, 1, w=True); st_str(0, S("ST_LOD_ON"), w=True); st_str(31, S("ST_LOD_G"), w=True)
    base(6, B_ST); b.str_u(22, 6, 32, w=True); b.str_u(23, 6, 36, w=True); st_ldr(0, S("ST_NOODLE_VERTS"), w=True); b.str_u(0, 6, 40, w=True); b.str_u(1, 6, 44, w=True)
    for i, (d, s, n) in enumerate(((B_V, "OFF_VERTS", 22), (B_N, "OFF_VNORMS", 22), (B_T, "OFF_TRIS", 23))): base(1, d); base(2, S(s)); b.mov(3, n); copy(1, 2, 3, f"lod_cp{i}")
    b.ldr_u(3, 6, 40, w=True); base(1, B_V); b.ldr_q(1, 1, 0); b.vorr(2, 1, 1); b.load_f32(5, 0.0)     # box and radius of the model (without the floor)
    b.label("lod_box"); b.ldr_q(0, 1, 0); b.vfmin(1, 1, 0); b.vfmax(2, 2, 0); b.vfmul(3, 0, 0); b.dup_s_el(4, 3, 1); b.fadd(4, 4, 3); b.dup_s_el(3, 3, 2); b.fadd(4, 4, 3)
    b.fmax(5, 5, 4); b.add_imm(1, 1, 16); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "lod_box")
    b.str_q(1, 6, 0); b.vfsub(2, 2, 1); b.dup_s_el(3, 2, 1); b.dup_s_el(4, 2, 2); b.fmax(2, 2, 3); b.fmax(2, 2, 4); b.str_s(2, 6, 16); b.fsqrt(5, 5); b.str_s(5, 6, 20)

    # wanted grid = longest side in pixels at the model's near side / cell size; keep the current one while it is 1 .. 1.6 times that
    b.label("lod_pick"); base(6, B_ST)
    b.ldr_s(0, 6, 16); st_ldr_s(1, S("ST_FOCAL_Y")); b.fmul(0, 0, 1); st_ldr_s(1, S("ST_CAM_Z")); b.ldr_s(2, 6, 20); b.fsub(1, 1, 2); b.load_f32(2, 0.25); b.fmax(1, 1, 2)
    b.fdiv(0, 0, 1); st_ldr_s(1, S("ST_LOD_PX")); b.fdiv(0, 0, 1)
    st_ldr(1, S("ST_LOD_G"), w=True); b.mov_imm32(2, GRIDS[-1]); b.cbz(1, "lod_full_now", w=True)
    b.scvtf_s_w(1, 1); b.fcmp(1, 0); b.bcc("lt", "lod_find"); b.load_f32(2, 1.6); b.fmul(2, 2, 0); b.fcmp(1, 2); b.bcc("le", "lod_off")
    b.cmp_imm(1, GRIDS[0], w=True); b.bcc("eq", "lod_off"); b.b("lod_find")
    b.label("lod_full_now"); b.scvtf_s_w(1, 2); b.load_f32(2, 1.13); b.fmul(2, 2, 0); b.fcmp(1, 2); b.bcc("lt", "lod_off")     # leave the full mesh a little later than we return
    b.label("lod_find"); b.movz(3, 0, w=True)
    for g in reversed(GRIDS): b.mov_imm32(2, g); b.scvtf_s_w(1, 2); b.fcmp(1, 0); b.csel(3, 2, 3, 10, w=True)                 # smallest grid that is fine enough, 0 = full mesh
    b.cmp_reg(3, 1, w=True); b.bcc("eq", "lod_off")
    st_str(3, S("ST_LOD_G"), w=True); b.movz(0, 1, w=True); st_str(0, S("ST_LOD_NEW"), w=True)
    b.cbnz(3, "lod_build", w=True)
    b.ldr_u(22, 6, 32, w=True); b.ldr_u(23, 6, 36, w=True); b.ldr_u(0, 6, 40, w=True); st_str(0, S("ST_NOODLE_VERTS"), w=True); b.ldr_u(0, 6, 44, w=True); st_str(0, S("ST_NOODLE_TRIS"), w=True)
    for i, (d, s, n) in enumerate((("OFF_VERTS", B_V, 22), ("OFF_VNORMS", B_N, 22), ("OFF_TRIS", B_T, 23))): base(1, S(d)); base(2, s); b.mov(3, n); copy(1, 2, 3, f"lod_rs{i}")
    b.label("lod_off"); b.ret()

    # ---- rebuild: x3 = grid cells along the longest side ----
    b.label("lod_build"); b.stp_pre(20, 21, 31, -16); b.stp_pre(24, 25, 31, -16)
    base(0, H_K); b.mov_imm32(1, 3 << 17); b.load_f32(0, 0.0); b.dup_4s_s(0, 0); b.vorr(1, 0, 0)
    b.label("lod_clr"); b.stp_q_post(0, 1, 0, 32); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "lod_clr", w=True)
    base(0, B_FIN); b.mov_imm32(1, 1 << 16)
    b.label("lod_clf"); b.stp_q_post(0, 1, 0, 32); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "lod_clf", w=True)
    b.scvtf_s_w(16, 3); b.ldr_s(0, 6, 16); b.fdiv(16, 16, 0); b.dup_4s_s(16, 16); b.ldr_q(17, 6, 0); b.load_f32(18, 512.0); b.dup_4s_s(18, 18)
    b.movz(0, 1, w=True); b.ins_s_w(19, 0, 0)
    for i in (1, 2, 3): b.movz(0, 1 << i, w=True); b.ins_s_w(19, i, 0)
    base(1, B_V); base(2, B_N); base(7, H_K); base(8, H_C); base(9, B_KEY); base(10, B_MAP); base(11, T_V); base(12, T_N)
    b.ldr_u(3, 6, 40, w=True); b.movz(4, 0, w=True); b.mov_imm64(15, KMUL); b.mov_imm64(16, (1 << 33) - 1)
    b.label("lod_v")
    b.ldr_q(0, 1, 0); b.ldr_q(1, 2, 0); b.add_imm(1, 1, 16); b.add_imm(2, 2, 16)
    b.vfsub(2, 0, 17); b.vfmul(2, 2, 16); b.vfcvtzs(2, 2); b.umov_s(0, 2, 0); b.umov_s(5, 2, 1); b.umov_s(13, 2, 2)
    b.orr_reg(0, 0, 5, lsl=11); b.orr_reg(0, 0, 13, lsl=22)                                       # x0 = cell
    b.vtrn2_4s(3, 0, 1); b.vfmul(3, 3, 18); b.vfcvtns(3, 3); b.umov_s(5, 3, 2); b.umov_s(13, 3, 3); b.movz(14, 1023, w=True); b.and_reg(5, 5, 14); b.and_reg(13, 13, 14)
    b.orr_reg(5, 0, 5, lsl=33); b.orr_reg(5, 5, 13, lsl=43)
    b.vfcmge_z(4, 1); b.vand(4, 4, 19); b.addv_4s(4, 4); b.umov_s(13, 4, 0); b.movz(14, 7, w=True); b.and_reg(13, 13, 14); b.orr_reg(5, 5, 13, lsl=53)   # x5 = key
    b.mul(20, 5, 15); b.lsr_imm(20, 20, 44)
    probe("lod_p1", 7, 20, 13, None, "lod_new"); b.add_reg(14, 9, 13, lsl=3); b.ldr_u(14, 14, 0); b.cmp_reg(14, 5); b.bcc("eq", "lod_have")
    b.add_imm(20, 20, 1); b.movz(14, 0xFFFF); b.movk(14, 0xF, 16); b.and_reg(20, 20, 14); b.b("lod_p1")
    b.label("lod_new"); b.mov(13, 4, w=True); b.add_imm(4, 4, 1, w=True); b.str_w_lsl2(4, 7, 20); b.add_reg(14, 9, 13, lsl=3); b.str_u(5, 14, 0)
    b.add_reg(21, 12, 13, lsl=4); b.str_q(1, 21, 0); b.add_reg(21, 11, 13, lsl=4)
    b.mul(20, 0, 15); b.lsr_imm(20, 20, 44)
    probe("lod_p2", 8, 20, 24, None, "lod_cell"); b.add_reg(14, 9, 24, lsl=3); b.ldr_u(14, 14, 0); b.and_reg(14, 14, 16); b.cmp_reg(14, 0); b.bcc("eq", "lod_share")
    b.add_imm(20, 20, 1); b.movz(14, 0xFFFF); b.movk(14, 0xF, 16); b.and_reg(20, 20, 14); b.b("lod_p2")
    b.label("lod_cell"); b.str_w_lsl2(4, 8, 20); b.str_q(0, 21, 0); b.b("lod_have")
    b.label("lod_share"); b.add_reg(14, 11, 24, lsl=4); b.ldr_q(2, 14, 0); b.umov_s(14, 0, 3); b.ins_s_w(2, 3, 14); b.str_q(2, 21, 0)
    b.label("lod_have"); b.str_u(13, 10, 0, w=True); b.add_imm(10, 10, 4); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "lod_v", w=True)

    # triangles: x4 = vertices written, w5 = triangles written; a vertex gets its place when the first surviving triangle uses it
    base(1, B_T); base(10, B_MAP); base(11, S("OFF_TRIS")); base(12, H_T); b.ldr_u(3, 6, 44, w=True); b.movz(5, 0, w=True); b.movz(4, 0, w=True)
    b.label("lod_t")
    b.ldp_w(0, 2, 1, 0); b.ldp_w(7, 24, 1, 8); b.add_imm(1, 1, 16)
    for r in (0, 2, 7): b.ldr_w_lsl2(r, 10, r)
    for r, k in ((0, 13), (2, 14), (7, 20)): b.add_reg(k, 9, r, lsl=3); b.ldr_u(k, k, 0); b.and_reg(k, k, 16)
    for x, y in ((13, 14), (14, 20), (13, 20)): b.cmp_reg(x, y); b.bcc("eq", "lod_tn")
    base(8, B_FIN)
    for i, x in enumerate((0, 2, 7)):
        b.ldr_w_lsl2(13, 8, x); b.cbnz(13, f"lod_u{i}", w=True); b.add_imm(4, 4, 1, w=True); b.str_w_lsl2(4, 8, x); b.mov(13, 4, w=True)
        for t, o in ((T_V, "OFF_VERTS"), (T_N, "OFF_VNORMS")): base(14, t); b.add_reg(14, 14, x, lsl=4); b.ldr_q(0, 14, 0); base(14, S(o)); b.add_reg(14, 14, 4, lsl=4); b.sub_imm(14, 14, 16); b.str_q(0, 14, 0)
        b.label(f"lod_u{i}"); b.sub_imm(x, 13, 1, w=True)
    b.cmp_reg(0, 2, w=True); b.bcc("hi", "lod_r1"); b.cmp_reg(0, 7, w=True); b.bcc("lo", "lod_r0"); b.b("lod_r2")   # smallest index first, same winding
    b.label("lod_r1"); b.cmp_reg(2, 7, w=True); b.bcc("hi", "lod_r2"); b.mov(13, 0, w=True); b.mov(0, 2, w=True); b.mov(2, 7, w=True); b.mov(7, 13, w=True); b.b("lod_r0")
    b.label("lod_r2"); b.mov(13, 7, w=True); b.mov(7, 2, w=True); b.mov(2, 0, w=True); b.mov(0, 13, w=True)
    b.label("lod_r0"); b.orr_reg(13, 0, 2, lsl=20); b.orr_reg(14, 13, 7, lsl=40); b.mul(20, 14, 15); b.lsr_imm(20, 20, 44)
    probe("lod_p3", 12, 20, 21, None, "lod_tnew"); b.add_reg(21, 11, 21, lsl=4); b.ldr_u(25, 21, 0); b.ldr_u(21, 21, 8, w=True); b.orr_reg(13, 0, 2, lsl=32); b.cmp_reg(25, 13); b.bcc("ne", "lod_p3n")
    b.cmp_reg(21, 7, w=True); b.bcc("eq", "lod_tn")
    b.label("lod_p3n"); b.add_imm(20, 20, 1); b.movz(14, 0xFFFF); b.movk(14, 0xF, 16); b.and_reg(20, 20, 14); b.b("lod_p3")
    b.label("lod_tnew"); b.add_reg(21, 11, 5, lsl=4); b.add_imm(5, 5, 1, w=True); b.str_w_lsl2(5, 12, 20); b.stp_w(0, 2, 21, 0); b.stp_w(7, 24, 21, 8)
    b.label("lod_tn"); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "lod_t", w=True)

    # floor behind the model, then whole work items (never past the counts the workers know)
    b.ldr_u(3, 6, 40, w=True); b.ldr_u(20, 6, 32, w=True); st_str(4, S("ST_NOODLE_VERTS"), w=True); b.sub_reg(24, 3, 4, w=True)          # w24 = how far the floor indices move down
    base(1, B_V); base(2, B_N); base(7, S("OFF_VERTS")); base(8, S("OFF_VNORMS"))
    b.label("lod_fv"); b.cmp_reg(3, 20, w=True); b.bcc("hs", "lod_fvd")
    for s, d in ((1, 7), (2, 8)): b.add_reg(13, s, 3, lsl=4); b.ldr_q(0, 13, 0); b.add_reg(13, d, 4, lsl=4); b.str_q(0, 13, 0)
    b.add_imm(3, 3, 1, w=True); b.add_imm(4, 4, 1, w=True); b.b("lod_fv")
    b.label("lod_fvd"); b.add_imm(22, 4, 1023, w=True); b.lsr_imm(22, 22, 10, w=True); b.lsl_imm(22, 22, 10, w=True); b.cmp_reg(22, 20, w=True); b.csel(22, 22, 20, 3, w=True)
    b.ldr_u(3, 6, 44, w=True); b.ldr_u(20, 6, 36, w=True); st_str(5, S("ST_NOODLE_TRIS"), w=True); base(1, B_T)
    b.label("lod_ft"); b.cmp_reg(3, 20, w=True); b.bcc("hs", "lod_ftd"); b.add_reg(13, 1, 3, lsl=4); b.ldp_w(0, 2, 13, 0); b.ldp_w(7, 8, 13, 8)
    for r in (0, 2, 7): b.sub_reg(r, r, 24, w=True)
    b.add_reg(13, 11, 5, lsl=4); b.stp_w(0, 2, 13, 0); b.stp_w(7, 8, 13, 8); b.add_imm(3, 3, 1, w=True); b.add_imm(5, 5, 1, w=True); b.b("lod_ft")
    b.label("lod_ftd"); b.add_imm(23, 5, 511, w=True); b.lsr_imm(23, 23, 9, w=True); b.lsl_imm(23, 23, 9, w=True); b.cmp_reg(23, 20, w=True); b.csel(23, 23, 20, 3, w=True)
    b.label("lod_pad"); b.cmp_reg(5, 23, w=True); b.bcc("hs", "lod_done"); b.add_reg(13, 11, 5, lsl=4); b.stp_w(31, 31, 13, 0); b.stp_w(31, 31, 13, 8); b.add_imm(5, 5, 1, w=True); b.b("lod_pad")
    b.label("lod_done"); b.ldp_post(24, 25, 31, 16); b.ldp_post(20, 21, 31, 16); b.ret()
