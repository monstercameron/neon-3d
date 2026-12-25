#!/usr/bin/env python3
"""
First-person textures on Oryon, in AArch64 machine code: how they lie in memory and how the shader reads them. (N1X keeps the 4x4 Morton blocks and SVE gathers.)

Every level is cut into tiles of 256x256 texels. A tile is 256 plain rows of ROW bytes: 256 x (R G B roughness | normal x, normal y, occlusion, height), then 256 x
material number. One 16-byte load therefore holds two neighbouring texels with everything that is filtered, two loads hold the whole 2x2 neighbourhood of a pixel, and
UDOT blends its eight channels at once. Normal z follows from x and y. Texel (X, Y) of a level lies at

    8 X + ROW Y + (X >> 8) CTX + (Y >> 8) CTY[level]            (TILE = 256 ROW, tiles in rows of size / 256)

Only a pixel whose neighbourhood crosses a tile edge (one in 128) needs four addresses; the whole group then takes a separate path.
"""
import struct
import emit_half as HALF
ROW = 256 * 9; TILE = 256 * ROW; CTX = TILE - 2048
ENV_LVL = 1 << 19                                                          # light probe in FP16: bytes from level to level (texel index | level << 16, 8 bytes each)
LEVELS = [8192 >> k for k in range(7)]
CTY = [TILE * max(1, s // 256) - TILE for s in LEVELS]
TC_BELOW = 0x1F8                                                           # triangle slot: from the texels of a pixel to those of the pixel two rows down, in bytes
COARSE_TILES = sum(max(1, (s // 256)) ** 2 for s in LEVELS[2:])            # 2048 .. 128, always in memory


def ops(b):
    """Instructions the main emitter has no name for."""
    b.udot_el = lambda d, n, m, i: b.emit(0x6F80E000 | (i & 1) << 21 | m << 16 | (i >> 1) << 11 | n << 5 | d, f"udot v{d}.4s, v{n}.16b, v{m}.4b[{i}]")
    b.ldr_q_uxtw = lambda t, n, m: b.emit(0x3CE04800 | m << 16 | n << 5 | t, f"ldr q{t}, [x{n}, w{m}, uxtw]")
    b.ldr_b_uxtw = lambda t, n, m: b.emit(0x3C604800 | m << 16 | n << 5 | t, f"ldr b{t}, [x{n}, w{m}, uxtw]")
    b.ldr_s_uxtw = lambda t, n, m: b.emit(0xBC604800 | m << 16 | n << 5 | t, f"ldr s{t}, [x{n}, w{m}, uxtw]")
    b.ldr_d_uxtw = lambda t, n, m: b.emit(0xFC604800 | m << 16 | n << 5 | t, f"ldr d{t}, [x{n}, w{m}, uxtw]")


def swizzle_blocks(b, lbl, src, row, mat, n):
    """n 192-byte Morton blocks at src -> four rows of a tile: row[r] = texel pointers, mat[r] = material pointers (all advance). Clobbers v0..v7, v16..v19, v26..v31, x8"""
    b.mov_imm32(8, 0xFF000000); b.dup_4s(30, 8); b.mov_imm32(8, 0x00FF0000); b.dup_4s(31, 8)
    b.label(lbl)
    for k, (p, q) in enumerate(((0, 1), (2, 3), (4, 5), (6, 7), (16, 17), (18, 19))): b.ldp_q(p, q, src, 32 * k)
    for r in range(4):
        z = b.vtrn2_2d if r & 1 else b.vtrn1_2d; k = r & 2
        z(26, k, k + 1); z(27, 4 + k, 5 + k); z(28, 16 + k, 17 + k); b.vshl_4s(29, 27, 16)
        b.vbit(26, 29, 30); b.vbit(28, 29, 31)                              # RGB + roughness; normal x, y + occlusion + height
        b.vzip1_4s(29, 26, 28); b.vzip2_4s(26, 26, 28); b.stp_q_post(29, 26, row[r], 32)
        b.vushr_4s(27, 27, 16); b.emit(0x0E612800 | 27 << 5 | 27, "xtn v27.4h, v27.4s"); b.vxtn_8b(27, 27); b.str_s(27, mat[r], 0); b.add_imm(mat[r], mat[r], 4)
    b.add_imm(src, src, 192); b.sub_imm(n, n, 1, w=True); b.cbnz(n, lbl, w=True)


def ahead(b, *bases):
    """w0, w2, w3 = byte offsets of lanes 0, 2, 3: ask for what lanes 0 and 3 of the next run will read, 8 pixels on (the run in between is a hole). Clobbers x0..x3.
    PRFM with a register offset walks the page tables on this core every time, even for a line that is already here; with an immediate it does not."""
    b.mov(0, 0, w=True); b.mov(2, 2, w=True); b.mov(3, 3, w=True); b.sub_reg(3, 3, 0); b.add_reg(2, 2, 3, lsl=1); b.add_reg(3, 2, 3)
    for r in (2, 3):
        for x in bases: b.add_reg(0, x, r); b.prfm_imm(0, 0, 0)


def below(b, lanes, *bases):
    """the same for the run two rows further down, which is shaded a row of the tile later (the one in between is a hole): its texels lie x15 bytes from these, TC_BELOW. That is early
    enough for memory to answer and also holds at the edges of a triangle. w0..w3 = byte offsets of the lanes. Clobbers x0..x3, x12"""
    for l in lanes:
        b.emit(0x8B204000 | l << 16 | 15 << 5 | l, f"add x{l}, x15, w{l}, uxtw")
        for x in bases[:-1]: b.add_reg(12, x, l); b.prfm_imm(12)
        b.add_reg(l, bases[-1], l); b.prfm_imm(l)


def emit_store(b, e):
    """tex_linear: after the startup loaders, the 2048 .. 128 levels move from Morton blocks into tiles. Does nothing outside first person."""
    ops(b); st_ldr, st_str = e["st_ldr"], e["st_str"]
    b.label("tex_linear"); st_ldr(0, e["ST_FPS_ON"], w=True); b.cbz(0, "txl_none"); st_ldr(0, e["ST_EXT_TEX_PTR"]); b.cbz(0, "txl_none")
    st_ldr(0, e["ST_EXT_TEX_SZ"], w=True); b.cmp_imm(0, 2048, w=True); b.bcc("ne", "txl_none")
    b.movz(0, 0); b.mov_imm64(1, (COARSE_TILES + 1) * TILE + 4 * ENV_LVL); b.movz(2, 3); b.mov_imm32(3, 0x4022); b.movn(4, 0); b.movz(5, 0); b.movz(8, 222); b.svc(0); b.mov(14, 0)
    for k, s in enumerate(LEVELS[2:]):
        n = max(1, s // 256); blk = min(64, s // 4); b.add_imm(15, 27, e["ST_MIPB"] + 16 + 8 * k); b.ldr_u(16, 15, 0); b.str_u(14, 15, 0)      # x16 = Morton level, x14 = its tiles
        b.movz(12, 0, w=True)                                               # tile
        b.label(f"txl_t{k}"); b.movz(13, 0, w=True)                         # block row
        b.label(f"txl_r{k}")
        b.movz(1, n, w=True); b.udiv(2, 12, 1, w=True); b.mul(3, 2, 1, w=True); b.sub_reg(3, 12, 3, w=True)                                      # tile y, x
        b.add_reg(2, 13, 2, lsl=6, w=True); b.mov_imm32(1, s // 4 * 192); b.madd(17, 2, 1, 16); b.mov_imm32(1, 64 * 192); b.madd(17, 3, 1, 17)
        b.mov_imm32(1, 4 * ROW); b.madd(2, 13, 1, 14)
        for r, m in enumerate((9, 10, 11, 0)): b.movz(1, r * ROW); b.add_reg(3 + r, 2, 1); b.movz(1, 2048 + r * ROW); b.add_reg(m, 2, 1)
        b.movz(7, blk, w=True); swizzle_blocks(b, f"txl_b{k}", 17, (3, 4, 5, 6), (9, 10, 11, 0), 7)
        b.add_imm(13, 13, 1, w=True); b.cmp_imm(13, blk, w=True); b.bcc("ne", f"txl_r{k}")
        b.mov_imm32(1, TILE); b.add_reg(14, 14, 1); b.add_imm(12, 12, 1, w=True); b.cmp_imm(12, n * n, w=True); b.bcc("ne", f"txl_t{k}")
    st_str(14, e["ST_ENV16"]); b.mov_imm64(0, e["OFF_ENV"]); b.add_reg(0, 19, 0); b.load_f32(3, 60000.0, tmp_w=1); b.dup_4s_s(3, 3); b.movz(3, 4, w=True)
    b.label("txl_e"); b.mov(1, 14); b.mov_imm32(2, 16384)
    b.label("txl_et"); b.ldp_q(0, 1, 0, 0); b.add_imm(0, 0, 32); b.vfmin(0, 0, 3); b.vfmin(1, 1, 3); b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 1); b.str_q(0, 1, 0); b.add_imm(1, 1, 16); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "txl_et", w=True)
    b.mov_imm32(1, ENV_LVL); b.add_reg(14, 14, 1); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "txl_e", w=True)
    for off, size in ((e["OFF_EXT_ALB"], 0x3000000), (e["OFF_EXT_MIP1"], 0x1000000)):                                                         # nobody reads the blocks any more
        b.mov_imm64(0, off); b.add_reg(0, 19, 0); b.mov_imm64(1, size); b.movz(2, 4); b.movz(8, 233); b.svc(0)
    b.label("txl_none"); b.ret()


def emit_fetch(b, e):
    """v0, v1 = u, v (0..1), v16..v18 = weights, v19 = z, x24 = triangle -> v20..v22 = sqrt albedo, v23 = AO, v24 = roughness, v25 = metal, v8, v9 = normal x, y; falls through"""
    ops(b); K, KI, KV, st_ldr, st_ldr_s, tri_interp, tc_q, v_rcp, v_dot_k = (e[n] for n in "K KI KV st_ldr st_ldr_s tri_interp tc_q v_rcp v_dot_k".split())
    T = {n: e[n] for n in e if n.startswith(("TC_", "SP_", "ST_"))}; STEPS, DEPTH = e["POM_STEPS"], e["POM_DEPTH"]
    def split(v, x):                                                         # four u32 -> w[x .. x+3] (upper halves are junk or zero: use uxtw)
        b.umov_d(x, v, 0); b.umov_d(x + 2, v, 1); b.lsr_imm(x + 1, x, 32); b.lsr_imm(x + 3, x + 2, 32)
    def bytes4(vd, base, x, t):                                              # four single bytes -> vd.4s; t = three temporaries
        b.ldr_b_uxtw(vd, base, x); b.ldr_b_uxtw(t[0], base, x + 1); b.ldr_b_uxtw(t[1], base, x + 2); b.ldr_b_uxtw(t[2], base, x + 3)
        b.vzip1_4s(vd, vd, t[0]); b.vzip1_4s(t[1], t[1], t[2]); b.vtrn1_2d(vd, vd, t[1])
    # ---- footprint of the group (its second lane) as an ellipse in texel space: M M^T = [a b; b c], long axis^2 = larger eigenvalue, short axis^2 = area^2 / long^2
    b.dup_4s_el(3, 0, 1); b.dup_4s_el(4, 1, 1); b.vtrn1_2d(3, 3, 4)                                                              # u u v v
    tc_q(2, T["TC_G"]); b.add_imm(1, 24, T["TC_G"] + 16); b.ldr_d(4, 1); b.vtrn1_2d(4, 4, 4)  # screen gradients of u/z, v/z; 1/z
    b.vfmls(2, 3, 4); b.vfmul_el(2, 2, 19, 1)                                                                                    # du/dx du/dy dv/dx dv/dy, texels of the 8192 level
    if not e["IS_N1X"]: b.vtrn2_4s(3, 2, 2); b.vuzp1_4s(3, 3, 3); b.add_imm(1, 24, TC_BELOW); b.str_d(3, 1)                     # du/dy dv/dy
    b.vfmul(3, 2, 2); b.vfaddp_4s(3, 3, 3); b.dup_s_el(10, 3, 1); b.fmov_s_s(8, 3)                                                # a, c
    b.vext_16b(4, 2, 2, 8); b.vfmul(5, 2, 4); b.faddp_2s(9, 5)                                                                   # b
    b.dup_s_el(5, 2, 3); b.dup_s_el(6, 2, 1); b.dup_s_el(7, 2, 2); b.fmul(11, 2, 5); b.fmsub(11, 6, 7, 11); b.fmul(11, 11, 11)    # area^2
    b.load_f32(12, 0.5, tmp_w=0); b.fsub(13, 8, 10); b.fmul(13, 13, 12); b.fmul(2, 13, 13); b.fmadd(2, 9, 9, 2); b.fsqrt(2, 2); b.fadd(3, 8, 10); b.fmadd(3, 3, 12, 2)  # s3 = long^2
    K(4, 1e-9); b.fadd(3, 3, 4); b.fdiv(4, 11, 3)                                                              # s4 = short^2
    b.fsub(5, 3, 10); b.fsub(7, 3, 8); b.fcmp(8, 10); b.fcsel(5, 5, 9, 10); b.fcsel(7, 9, 7, 10)                                 # long axis: (l - c, b) or (b, l - a)
    b.fmul(12, 5, 5); b.fmadd(12, 7, 7, 12); K(13, 1e-20); b.fadd(12, 12, 13); b.fdiv(12, 3, 12); b.fsqrt(12, 12); b.fmul(5, 5, 12); b.fmul(7, 7, 12)
    st_ldr(0, T["ST_TAA_FRAME"], w=True); b.lsr_imm(2, 16, 4, w=True); b.eor_reg(2, 2, 7, w=True); b.lsr_imm(1, 0, 1, w=True); b.eor_reg(1, 1, 2, w=True); b.eor_reg(0, 0, 2, w=True)
    b.movz(2, 1, w=True); b.and_reg(1, 1, 2, w=True); b.and_reg(0, 0, 2, w=True); b.add_reg(5, 1, 0, lsl=1, w=True); b.scvtf_s_w(14, 5)        # s14: phase 0..3 over four frames
    K(8, 2.6); b.fmul(8, 8, 4); b.fcmp(3, 8); b.csel(2, 2, 31, 12, w=True)                                     # w2 = 0: one tap up to 1.6 : 1, else 1: two
    b.str_u(2, 24, T["TC_AN"] + 20, w=True); b.load_f32(9, 1.0, tmp_w=5); b.load_f32(8, 0.5, tmp_w=5); b.cmp_imm(2, 0, w=True); b.fcsel(9, 9, 8, 0)   # s9 = step 1 / n
    K(13, 1.0 / 36.0); b.fmul(13, 13, 3); b.fmax(4, 4, 13)               # up to 6 : 1 stays as sharp as the short axis allows
    b.load_f32(11, 0.125, tmp_w=5); b.load_f32(10, 0.25, tmp_w=5); b.fmadd(10, 14, 10, 11); b.fmul(10, 10, 9); b.fsub(10, 10, 8)              # first tap at (phase + .5) / 4n - .5
    b.label("p4q_an_n")
    # level 0..6 = 8192..128 texels: floor(log2 rho - 0.44 (- 0.12)); neighbouring groups and frames alternate, TAA turns that into a band of half and half between two levels.
    # A wider band looks the same and costs 5 % of the shading: two levels of the same surface compete for the cache
    b.fmov_w_s(1, 4); b.lsl_imm(0, 0, 21, w=True); b.add_imm(0, 0, 0x300, shift12=1, w=True); st_ldr(2, T["ST_LOD_K"], w=True); b.sub_reg(1, 1, 2, w=True); b.sub_reg(1, 1, 0, w=True); b.asr_imm(1, 1, 24)
    b.ldr_u(0, 24, T["TC_VMIN"], w=True); b.cmp_reg(1, 0, w=True); b.csel(1, 0, 1, 11, w=True); b.movz(0, 6, w=True); b.cmp_reg(1, 0, w=True); b.csel(1, 0, 1, 12, w=True)
    b.str_u(1, 24, T["TC_MIP"], w=True)
    b.add_imm(5, 27, T["ST_MIPB"]); b.add_reg(5, 5, 1, lsl=3); b.ldr_u(5, 5, 0)                                                  # x5 = level
    b.adr(2, "tex_levels"); b.add_reg(2, 2, 1, lsl=4); b.ldr_q(6, 2, 0)                                                          # v6 = (texels f32, texels / 8192 f32, mask u32, CTY u32)
    if not e["IS_N1X"]:
        b.add_imm(0, 24, TC_BELOW); b.ldr_d(2, 0); b.vfmul_el(2, 2, 6, 1)
        b.ldr_u(0, 31, HALF.SP_HALF, w=True); b.emit(0x53051400, "ubfx w0, w0, #5, #1"); b.movz(1, 0x4000, 16, w=True); b.add_reg(0, 1, 0, lsl=23, w=True); b.fmov_s_w(3, 0); b.vfmul_el(2, 2, 3, 0)      # 2.0, or 4.0 in a quarter tile
        b.emit(0x4E21A842, "fcvtns v2.4s, v2.4s"); b.umov_d(0, 2, 0); b.lsr_imm(1, 0, 32)
        b.lsl_imm(0, 0, 3, w=True); b.movz(2, ROW, w=True); b.madd(0, 1, 2, 0, w=True); b.sxtw(0, 0); b.str_u(0, 24, TC_BELOW)
    b.fadd(9, 10, 9); b.dup_s_el(8, 6, 1); b.fmul(5, 5, 8); b.fmul(7, 7, 8)                                                      # axis in texels of this level
    b.fmul(11, 5, 10); b.fmul(12, 7, 10); b.fmul(13, 5, 9); b.fmul(14, 7, 9); [b.str_s(11 + i, 24, T["TC_AN"] + 4 * i) for i in range(4)]   # offsets of both taps
    b.vfmul_el(0, 0, 6, 0); b.vfmul_el(1, 1, 6, 0)                                                                                # texel coordinates
    b.dup_4s_el(31, 6, 2); KI(30, ROW); KI(29, CTX); b.dup_4s_el(27, 6, 3); KI(28, 0); b.vorr(26, 6, 6)                           # v31 mask, v30, v29, v27 address factors; v28 = self-shadow of the relief
    def address(vd, X, Y, sat=False):
        """vd = byte offset of texel (X, Y); both are masked here and end up as tile numbers"""
        b.vand(X, X, 31); b.vand(Y, Y, 31); b.vshl_4s(vd, X, 3); b.vmla_4s(vd, Y, 30); b.vushr_4s(X, X, 8); b.vmla_4s(vd, X, 29); b.vushr_4s(Y, Y, 8); b.vmla_4s(vd, Y, 27)
    def height(vd, u, v):
        """vd = height 0..255 at texel (u, v); clobbers v2..v5, x0..x3"""
        b.vfcvtms_4s(2, u); b.vfcvtms_4s(3, v); address(4, 2, 3)
        if e["IS_N1X"]: b.sve_ld1b_uxtw(vd, 0, 12, 4)
        else: split(4, 0); bytes4(vd, 12, 0, (2, 3, 5))
        b.vucvtf_4s(vd, vd)
    def height_bl(vd, u, v):
        """the same, bilinear; also clobbers v24, v25. In the last row and column of a tile it stops at the edge"""
        K(2, 0.5); b.vfsub(24, u, 2); b.vfsub(25, v, 2); b.vfcvtms_4s(2, 24); b.vfcvtms_4s(3, 25); b.vscvtf_4s(4, 2); b.vscvtf_4s(5, 3); b.vfsub(24, 24, 4); b.vfsub(25, 25, 5)
        b.vand(2, 2, 31); b.vand(3, 3, 31); KI(5, 255)
        for t in (2, 3): b.vand(4, t, 5); b.vcmeq_4s(4, 4, 5); b.vadd_4s(t, t, 4)
        address(4, 2, 3); split(4, 0)
        for l, d in enumerate((2, 3, 4, 5)): b.ldr_q_uxtw(d, 5, l); b.ldr_q_uxtw(23, 14, l); b.vuzp2_4s(d, d, 23)
        # each: (n(x,y), n(x+1,y), n(x,y+1), n(x+1,y+1)), height in the top byte
        for d in (2, 3, 4, 5): b.vushr_4s(d, d, 24); b.vucvtf_4s(d, d)
        b.vtrn1_4s(vd, 2, 3); b.vtrn2_4s(23, 2, 3); b.vtrn1_4s(2, 4, 5); b.vtrn2_4s(3, 4, 5)                                     # vd = h00 (0,1) h01 (0,1) ...
        b.vtrn1_2d(4, vd, 2); b.vtrn2_2d(5, vd, 2); b.vtrn1_2d(vd, 23, 3); b.vtrn2_2d(23, 23, 3)                                 # h00, h01, h10, h11
        b.vfsub(vd, vd, 4); b.vfmla(4, vd, 24); b.vfsub(23, 23, 5); b.vfmla(5, 23, 24); b.vfsub(5, 5, 4); b.vorr(vd, 4, 4); b.vfmla(vd, 5, 25)
    b.add_imm(12, 5, 7); b.movz(14, ROW); b.add_reg(14, 5, 14)                                                                      # heights; the row below
    # ---- parallax: march through the height field. Heights and ray are in units of the 8-bit height, 255 = surface
    st_ldr(1, T["ST_NRM_ON"], w=True); b.cbz(1, "p4q_pom_done"); b.ldr_u(1, 24, T["TC_MIP"], w=True); b.cmp_imm(1, 4, w=True); b.bcc("hi", "p4q_pom_done")
    height(14, 0, 1); b.fminv_4s(2, 14); K(3, 245.0); b.fcmp(2, 3); b.bcc("ge", "p4q_pom_done")                # less than 1.4 mm deep counts as flat: at 0.1 mm the grain of the texture tossed a coin here (23 % mispredicted)
    b.str_q(26, 31, T["SP_ODEL_G"])
    for v, st_f, slot in ((7, "ST_PLR_X", "SP_PWX"), (8, "ST_PLR_Y", "SP_PWY"), (9, "ST_PLR_Z", "SP_PWZ")): st_ldr_s(v, T[st_f]); b.dup_4s_s(v, v); b.ldr_q(2, 31, T[slot]); b.vfsub(v, v, 2)   # V = eye - P
    tri_interp(10, T["TC_NX0"]); tri_interp(11, T["TC_NY0"]); tri_interp(12, T["TC_NZ0"])
    b.vfmul(10, 10, 7); b.vfmla(10, 11, 8); b.vfmla(10, 12, 9)                                                                   # V.N
    tc_q(2, T["TC_TX"]); b.vfmul_el(11, 7, 2, 0); b.vfmla_el(11, 8, 2, 1); b.vfmla_el(11, 9, 2, 2)
    tc_q(3, T["TC_BX"]); b.vfmul_el(12, 7, 3, 0); b.vfmla_el(12, 8, 3, 1); b.vfmla_el(12, 9, 3, 2)
    K(2, 1e-3); b.vfmax(10, 10, 2); v_rcp(13, 10, 2); K(2, 2.4); b.vfneg(3, 2)                                                   # limit the slide on grazing surfaces
    for v, tc in ((11, "TC_PU"), (12, "TC_PV")):
        b.vfmul(v, v, 13); b.vfmin(v, v, 2); b.vfmax(v, v, 3); b.ldr_s(4, 24, T[tc]); K(5, DEPTH); b.fmul(4, 4, 5); b.fmul(4, 4, 26); b.vfmul_el(v, v, 4, 0)   # texels for the full depth
    b.vfmul(2, 7, 7); b.vfmla(2, 8, 8); b.vfmla(2, 9, 9); b.fminv_4s(2, 2); K(3, 2.2); b.fcmp(2, 3); b.bcc("lt", "p4q_pom_near")               # closer than 1.5 m
    for tag, get in (("p4q_pom", height), ("p4q_pomn", height_bl)):
        if tag == "p4q_pomn": b.label("p4q_pom_near"); get(14, 0, 1)
        K(2, 253.98); b.vfcmge(15, 14, 2); K(21, 255.0); b.vfsub(13, 21, 14); KI(20, 0); K(22, 1.0 / STEPS); KI(26, 0)            # v15 = finished lanes, v13 = previous gap, v20 = hit depth, v21 = ray height, v26 = layer
        b.movz(15, STEPS, w=True)
        b.label(tag + "_step")
        b.vfadd(6, 26, 22); b.vorr(7, 0, 0); b.vfmls(7, 11, 6); b.vorr(8, 1, 1); b.vfmls(8, 12, 6); get(9, 7, 8)
        K(2, 255.0 / STEPS); b.vfsub(21, 21, 2); b.vfsub(9, 21, 9)                                                               # gap = ray height - surface height (<= 0: hit)
        KI(2, 0); b.vfcmge(10, 2, 9); b.vbic(10, 10, 15)
        b.vfsub(3, 13, 9); K(4, 0.0255); b.vfmax(3, 3, 4); b.vfdiv(4, 13, 3); b.vorr(3, 26, 26); b.vfmla(3, 4, 22)                  # secant
        b.vbit(20, 3, 10); b.vorr(15, 15, 10); b.uminv_4s(2, 15); b.fmov_w_s(0, 2); b.cbnz(0, "p4q_pom_slide")
        b.vorr(13, 9, 9); b.vorr(26, 6, 6); b.sub_imm(15, 15, 1, w=True); b.cbnz(15, tag + "_step")
        if tag == "p4q_pom": b.b("p4q_pom_slide")
    b.label("p4q_pom_slide")
    b.ldr_q(26, 31, T["SP_ODEL_G"]); b.vfmls(0, 11, 20); b.vfmls(1, 12, 20)
    b.fmaxv_4s(2, 20); K(3, 0.012); b.fcmp(2, 3); b.bcc("lt", "p4q_pom_done")                                  # nearly at the surface: nothing stands higher
    # towards the light: anything between the point and the open surface that stands higher than the ray throws a shadow
    tri_interp(10, T["TC_NX0"]); tri_interp(11, T["TC_NY0"]); tri_interp(12, T["TC_NZ0"])
    v_dot_k(13, 10, 11, 12, 0.16032, 0.96193, -0.22044, 2); K(2, 0.24); b.vfmax(13, 13, 2); v_rcp(14, 13, 2); KV(2, 0.16032, 0.96193, -0.22044, 0.0)
    for vt, tcb, tcp in ((11, "TC_TX", "TC_PU"), (12, "TC_BX", "TC_PV")):
        tc_q(3, T[tcb]); b.vfmul(3, 3, 2); b.dup_s_el(4, 3, 1); b.dup_s_el(5, 3, 2); b.fadd(3, 3, 4); b.fadd(3, 3, 5)
        b.ldr_s(4, 24, T[tcp]); K(5, DEPTH * 0.2); b.fmul(4, 4, 5); b.fmul(3, 3, 4); b.fmul(3, 3, 26); b.vfmul_el(vt, 14, 3, 0); b.vfmul(vt, vt, 20)      # texels per step
    K(21, 255.0); K(22, 51.0); b.vfmls(21, 20, 21); b.vfmul(22, 22, 20); KI(15, 0); b.vorr(7, 0, 0); b.vorr(8, 1, 1)             # v21 = ray height, v22 = climb per step
    for k in range(4): b.vfadd(21, 21, 22); b.vfadd(7, 7, 11); b.vfadd(8, 8, 12); height(9, 7, 8); b.vfsub(9, 9, 21); b.vfmax(15, 15, 9)
    K(2, 9.0 / 255); b.vfmul(28, 15, 2); K(2, 1.0); b.vfmin(28, 28, 2)
    b.label("p4q_pom_done")
    # ---- one or two bilinear taps along the long axis, kept inside the triangle's UV box (neighbours in the atlas never bleed in)
    b.label("p4q_an_tap"); b.ldr_q(7, 24, T["TC_BOX"]); b.vfmul_el(7, 7, 26, 0); b.str_q(28, 31, T["SP_ODEL_G"]); b.ldr_q(20, 24, T["TC_AN"])            # box in texels, offsets of the taps
    KI(28, 15); b.ldr_u(30, 24, T["TC_AN"] + 20, w=True); L = ((21, 22), (23, 24), (25, 2), (3, 5))                             # registers of the rows y and y + 1 of each lane
    for tap in (0, 1):
        for d, lane in ((2, 0), (3, 1)):
            b.dup_4s_el(4, 20, 2 * tap + lane); b.vfadd(d, lane, 4); b.dup_4s_el(4, 7, 2 * lane); b.vfmax(d, d, 4); b.dup_4s_el(4, 7, 2 * lane + 1); b.vfmin(d, d, 4)
        K(4, 0.5); K(5, 16.0)
        for v in (2, 3): b.vfsub(v, v, 4); b.vfmul(v, v, 5); b.vfcvtms_4s(v, v)                                                   # 1/16 texel
        b.vand(4, 2, 28); b.vand(5, 3, 28); KI(6, 255); KI(21, 1048560); b.vmla_4s(6, 4, 21); KI(21, 4080); b.vmla_4s(6, 5, 21); b.vmul_4s(4, 4, 5); KI(21, 16711425); b.vmla_4s(6, 4, 21)
        # v6 = the four weights of each lane as bytes, together 255: (16-x)(16-y) - 1, (16-x) y, x (16-y), x y
        b.vsshr_4s(2, 2, 4); b.vsshr_4s(3, 3, 4); KI(23, 255)
        if tap == 0: b.vand(26, 2, 31); b.vand(26, 26, 23)                                                                        # column within the tile, for the material number
        KI(21, 1); b.vadd_4s(4, 2, 21); b.vadd_4s(5, 3, 21); b.vcmtst_4s(21, 4, 23); b.vcmtst_4s(22, 5, 23); b.vand(21, 21, 22); b.uminv_4s(21, 21); b.fmov_w_s(0, 21)
        b.cbz(0, f"p4q_tap_edge{tap}", w=True)
        address(4, 2, 3); split(4, 0)
        if tap == 0: b.str_q(4, 31, T["SP_DALB_R"])
        for l, (p, q) in enumerate(L): b.ldr_q_uxtw(p, 5, l); b.ldr_q_uxtw(q, 14, l)
        if not e["IS_N1X"]: b.ldr_u(15, 24, TC_BELOW); below(b, range(4), 5, 14)
        b.label(f"p4q_tap_join{tap}")
        if tap == 0: [b.emit(0x6F00E400 | v, f"movi v{v}.2d, #0") for v in range(8, 16)]
        for l, (p, q) in enumerate(L): b.vzip1_16b(4, p, q); b.vzip2_16b(p, p, q); b.vzip1_8h(q, 4, p); b.vzip2_8h(p, 4, p); b.udot_el(8 + l, q, 6, l); b.udot_el(12 + l, p, 6, l)
        if tap == 0: b.str_q(26, 31, T["SP_DALB_G"]); K(26, 1.0 / 65025); b.cbz(30, "p4q_tap_done", w=True)
    K(26, 0.5 / 65025); b.b("p4q_tap_done")
    for tap in (0, 1):                                                       # some lane needs texels of two or four tiles: four addresses each. v2, v3 = corner, v4, v5 = corner + 1
        b.label(f"p4q_tap_edge{tap}"); b.sub_imm(31, 31, 64)
        for k, (v, f, c) in enumerate(((2, None, 29), (4, None, 29), (3, 30, 27), (5, 30, 27))):
            b.vand(v, v, 31)
            if f is None: b.vshl_4s(21 + k, v, 3)
            else: b.vmul_4s(21 + k, v, f)
            b.vushr_4s(v, v, 8); b.vmla_4s(21 + k, v, c); b.str_q(21 + k, 31, 16 * k)
        if tap == 0: b.vadd_4s(4, 21, 23); b.str_q(4, 31, 64 + T["SP_DALB_R"])
        for l, (p, q) in enumerate(L):
            for k in range(4): b.ldr_u(k, 31, 16 * k + 4 * l, w=True)
            for d, y in ((p, 2), (q, 3)): b.add_reg(y, 5, y); b.ldr_d_uxtw(d, y, 0); b.add_reg(y, y, 1); b.ld1_d1(d, y)
        b.add_imm(31, 31, 64); b.b(f"p4q_tap_join{tap}")
    b.label("p4q_tap_done"); b.label("p4q_an_1")
    def soa(s, d):                                                           # four texels (4 x u32 each) -> d = channels, None = not wanted; clobbers v2..v5
        b.vtrn1_4s(2, s, s + 1); b.vtrn2_4s(3, s, s + 1); b.vtrn1_4s(4, s + 2, s + 3); b.vtrn2_4s(5, s + 2, s + 3)
        for i, (f, p, q) in enumerate(((b.vtrn1_2d, 2, 4), (b.vtrn1_2d, 3, 5), (b.vtrn2_2d, 2, 4), (b.vtrn2_2d, 3, 5))):
            if d[i] is not None: f(d[i], p, q); b.vucvtf_4s(d[i], d[i]); b.vfmul(d[i], d[i], 26)
    soa(8, (20, 21, 22, 24)); soa(12, (8, 9, 23, None))
    # material number: never blended, from the corner texel of the first tap. It lies 2048 + x behind the start of the row, the texel at 8 x
    b.ldr_q(4, 31, T["SP_DALB_R"]); b.ldr_q(5, 31, T["SP_DALB_G"]); KI(2, 7); b.vmul_4s(5, 5, 2); b.vsub_4s(4, 4, 5)
    if e["IS_N1X"]: b.add_imm(12, 5, 2048); b.sve_ld1b_uxtw(25, 0, 12, 4)
    else: split(4, 0); b.add_imm(12, 5, 2048); bytes4(25, 12, 0, (2, 3, 4)); below(b, (0, 3), 12)
    b.ldr_q(28, 31, T["SP_ODEL_G"])
    # ---- detail layer: a second tile at 4x density (grain, fibre, scratches, weave) for surfaces within arm's reach. Its number sits in the low three bits
    # of the metal channel, texels are (tone, normal x, normal y), 128 = neutral.
    b.ldr_u(1, 24, T["TC_MIP"], w=True); b.cmp_imm(1, 2, w=True); b.bcc("hi", "p4q_det_done")
    b.fminv_4s(2, 19); b.ldr_s(3, 24, T["TC_PU"]); b.fmul(2, 2, 3); K(3, 2048.0 * e["DETAIL_X"] * 0.62 / 2.02); b.fmul(2, 2, 3); st_ldr_s(3, T["ST_FOCAL_Y"]); b.fcmp(2, 3); b.bcc("gt", "p4q_det_done")      # the fade below is 2 - d / cos * k: gone for sure if z * k > 2
    KI(2, 7); b.vand(6, 25, 2); b.vcmeq_4s(7, 6, 2); KI(3, 3); b.vand(7, 7, 3); b.vsub_4s(6, 6, 7); KI(3, 5); b.vcmhi_4s(7, 3, 6); b.vand(6, 6, 7)   # v6 = tile 1..4 (0 = none)
    b.umaxv_4s(2, 6); b.fmov_w_s(0, 2); b.cbz(0, "p4q_det_done")
    for v, st_f, slot in ((7, "ST_PLR_X", "SP_PWX"), (14, "ST_PLR_Y", "SP_PWY"), (15, "ST_PLR_Z", "SP_PWZ")): st_ldr_s(v, T[st_f]); b.dup_4s_s(v, v); b.ldr_q(2, 31, T[slot]); b.vfsub(v, v, 2)
    tri_interp(10, T["TC_NX0"]); tri_interp(11, T["TC_NY0"]); tri_interp(12, T["TC_NZ0"])
    b.vfmul(10, 10, 7); b.vfmla(10, 11, 14); b.vfmla(10, 12, 15); b.vfabs(10, 10); K(2, 0.02); b.vfmax(10, 10, 2)                  # V.N
    b.vfmul(11, 7, 7); b.vfmla(11, 14, 14); b.vfmla(11, 15, 15); v_rcp(12, 10, 2); b.vfmul(11, 11, 12)                            # d / cos
    b.ldr_s(2, 24, T["TC_PU"]); K(3, 2048.0 * e["DETAIL_X"] * 0.62); b.fmul(2, 2, 3); st_ldr_s(3, T["ST_FOCAL_Y"]); b.fdiv(2, 2, 3) # detail texels per pixel
    b.vfmul_el(11, 11, 2, 0); K(12, 2.0); b.vfsub(12, 12, 11); K(2, 1.0); b.vfmin(12, 12, 2); KI(2, 0); b.vfmax(12, 12, 2)        # v12 = fade: full below 1, gone at 2
    b.fmaxv_4s(2, 12); b.fcmp_zero(2); b.bcc("le", "p4q_det_done")
    b.adr(2, "tex_levels"); b.add_reg(2, 2, 1, lsl=4); b.ldr_s(2, 2, 0); K(3, 2048.0 * e["DETAIL_X"]); b.fdiv(2, 3, 2)
    b.vfmul_el(0, 0, 2, 0); b.vfmul_el(1, 1, 2, 0); b.vfcvtms_4s(0, 0); b.vfcvtms_4s(1, 1); KI(2, 255); b.vand(0, 0, 2); b.vand(1, 1, 2)
    KI(2, 1); b.vsub_4s(3, 6, 2); KI(4, 0); b.vsmax_4s(3, 3, 4); b.vand(4, 3, 2); b.vushr_4s(5, 3, 1); b.vshl_4s(5, 5, 3); b.vadd_4s(4, 4, 5); KI(5, 36); b.vadd_4s(4, 4, 5)   # tiles 36, 37, 44, 45 of the 2048 level
    KI(5, TILE); b.vmul_4s(4, 4, 5); KI(5, ROW); b.vmla_4s(4, 1, 5); b.vshl_4s(0, 0, 3); b.vadd_4s(4, 4, 0)
    if e["IS_N1X"]: st_ldr(12, T["ST_MIPB"] + 16); b.sve_ld1w_uxtw(7, 0, 12, 4)
    else: split(4, 0); st_ldr(12, T["ST_MIPB"] + 16); b.ldr_s_uxtw(7, 12, 0); b.ldr_s_uxtw(2, 12, 1); b.ldr_s_uxtw(3, 12, 2); b.ldr_s_uxtw(4, 12, 3); ahead(b, 12); b.vzip1_4s(7, 7, 2); b.vzip1_4s(3, 3, 4); b.vtrn1_2d(7, 7, 3)
    KI(4, 0xFF); K(5, 128.0); KI(3, 0); b.vcmhi_4s(6, 6, 3); b.vand(12, 12, 6)
    b.vand(13, 7, 4); b.vushr_4s(14, 7, 8); b.vand(14, 14, 4); b.vushr_4s(15, 7, 16); b.vand(15, 15, 4)
    for v in (13, 14, 15): b.vucvtf_4s(v, v); b.vfsub(v, v, 5); b.vfmul(v, v, 12)
    K(2, 1.55 / 128.0); K(3, 1.0); b.vfmla(3, 13, 2)                                                                             # tone, applied before squaring
    for v in (20, 21, 22): b.vfmul(v, v, 3)
    K(5, 1.0 / 255); K(2, 1.0); KI(3, 0)
    for v, d in ((8, 14), (9, 15)): b.vfmla(v, d, 5); b.vfmin(v, v, 2); b.vfmax(v, v, 3)
    b.label("p4q_det_done")
    K(2, 1.0); K(3, 0.46); b.vfmls(2, 28, 3)                                                                                      # relief shadow
    for v in (20, 21, 22): b.vfmul(v, v, 2); b.vfmul(v, v, v)                                                                      # linear albedo
    K(7, 1.0 / 255.0); K(0, 0.08); b.vfmax(24, 24, 0); b.vucvtf_4s(25, 25); b.vfmul(25, 25, 7)
    # ---- normal: interpolated, then the map's in the frame of the triangle
    tri_interp(26, T["TC_NX0"]); tri_interp(27, T["TC_NY0"]); tri_interp(28, T["TC_NZ0"]); e["v_norm3_fast"](26, 27, 28)
    st_ldr(1, T["ST_NRM_ON"], w=True); b.cbz(1, "p4q_tbn_done")
    K(2, 2.0); K(3, 256.0 / 255)
    for v in (8, 9): b.vfmul(v, v, 2); b.vfsub(v, v, 3)
    K(10, 1.0); b.vfmls(10, 8, 8); b.vfmls(10, 9, 9); K(3, 0.0625); b.vfmax(10, 10, 3); b.vfsqrt(10, 10)
    tc_q(3, T["TC_TX"]); tc_q(4, T["TC_BX"])
    for v, lane in ((26, 0), (27, 1), (28, 2)): b.vfmul(v, v, 10); b.vfmla_el(v, 8, 3, lane); b.vfmla_el(v, 9, 4, lane)
    e["v_norm3_fast"](26, 27, 28)


def emit_tables(b):
    b.align(16); b.label("tex_levels")
    for s, c in zip(LEVELS, CTY): b.data(struct.pack("<ffII", float(s), s / 8192.0, s - 1, c), f"level {s}")
