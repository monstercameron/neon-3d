#!/usr/bin/env python3
"""
Shading: expensive tiles first (AArch64 machine code, Oryon).

A tile is about 0.3 ms of work, so a dear one that starts last keeps 17 cores waiting. Every tile notes how long it took; before the next frame each cluster's share of
the screen is sorted by that into 16 classes, dearest first, in screen order inside a class so that neighbours still share texture memory.
"""

AT_FX, AT_TAA, AT_SHADOW = 2560, 3360, 3760     # u32 index into the cost table: effects pass 0, pass 2 is 400 further; temporal filter


def emit_order(b, e):
    """In dispatch_phase: w0 = phase, w1 = items, w9, w10 = where the shares of clusters 1 and 2 begin. Item i used to be tile items - 1 - i; keeps w0, w1, x2, x3, w6, w9, w10."""
    if e["IS_N1X"]: b.cmp_imm(0, 4, w=True); b.bcc("ne", "tso_no")
    else:   # w8 = where in the table the costs of this phase are: shading, effects (pass 0 and 2), temporal filter. The last three only below 400 tiles
        b.movz(8, 0, w=True); b.cmp_imm(0, 4, w=True); b.bcc("eq", "tso_go"); b.mov_imm32(8, 4 * AT_SHADOW); b.cmp_imm(0, 3, w=True); b.bcc("eq", "tso_go"); b.cmp_imm(1, 400, w=True); b.bcc("hs", "tso_no")
        b.mov_imm32(8, 4 * AT_TAA); b.cmp_imm(0, 5, w=True); b.bcc("eq", "tso_go"); b.cmp_imm(0, 11, w=True); b.bcc("ne", "tso_no")
        e["st_ldr"](7, e["ST_FX_PASS"], w=True); b.cmp_imm(7, 1, w=True); b.bcc("eq", "tso_no"); b.movz(8, 800, w=True); b.mul(8, 8, 7, w=True); b.mov_imm32(7, 4 * AT_FX); b.add_reg(8, 8, 7, w=True); b.label("tso_go")
    b.stp_pre(2, 3, 31, -16); b.stp_pre(0, 6, 31, -80)
    b.mov_imm64(4, e["OFF_TILE_COST"]); b.add_reg(4, 19, 4)
    if not e["IS_N1X"]: b.add_reg(4, 4, 8)
    b.mov_imm64(5, e["OFF_TILE_ORDER"]); b.add_reg(5, 19, 5); e["st_ldr"](7, e["ST_NUM_TILES"], w=True)
    if not e["IS_N1X"]: b.cmp_imm(0, 3, w=True); b.csel(7, 1, 7, 0, w=True)
    b.movz(8, 0); b.movz(11, 0, w=True); b.label("tso_sum"); b.ldr_w_lsl2(12, 4, 11); b.add_reg(8, 8, 12); b.add_imm(11, 11, 1, w=True); b.cmp_reg(11, 7, w=True); b.bcc("lo", "tso_sum")
    b.lsl_imm(12, 7, 18); b.add_imm(8, 8, 1); b.udiv(8, 12, 8)               # x8 = 4 / mean, Q16
    b.cmp_imm(7, 400, w=True); b.csel(8, 8, 31, 3)                           # many small tiles (1080p and up): the order matters less than neighbours sharing the L2, all one class
    b.movz(11, 0, w=True); b.movz(17, 0, w=True)                             # w11 = first item of the share, w17 = share

    def klass():
        """w15 = 0 (4 times the mean and more, uploads) .. 15 of item w13; w14 = tile"""
        b.sub_reg(14, 1, 13, w=True); b.sub_imm(14, 14, 1, w=True); b.ldr_w_lsl2(15, 4, 14); b.mul(15, 15, 8); b.lsr_imm(15, 15, 16); b.movz(16, 15, w=True)
        b.cmp_imm(15, 15); b.csel(15, 15, 16, 3); b.cmp_reg(14, 7, w=True); b.csel(15, 15, 16, 3, w=True); b.sub_reg(15, 16, 15, w=True)

    b.label("tso_c"); b.cmp_imm(17, 1, w=True); b.csel(12, 9, 10, 3, w=True); b.csel(12, 1, 12, 8, w=True)        # w12 = its end
    b.add_imm(2, 31, 16)
    for k in range(0, 64, 16): b.str_u(31, 2, k); b.str_u(31, 2, k + 8)
    b.mov(13, 11, w=True); b.b("tso_a1")
    b.label("tso_a"); klass(); b.ldr_w_lsl2(16, 2, 15); b.add_imm(16, 16, 1, w=True); b.str_w_lsl2(16, 2, 15); b.add_imm(13, 13, 1, w=True); b.label("tso_a1"); b.cmp_reg(13, 12, w=True); b.bcc("lo", "tso_a")
    b.mov(13, 11, w=True)
    for k in range(16): b.ldr_u(16, 2, 4 * k, w=True); b.str_u(13, 2, 4 * k, w=True); b.add_reg(13, 13, 16, w=True)
    b.b("tso_b1")
    b.label("tso_b"); b.mov(13, 11, w=True); klass(); b.ldr_w_lsl2(16, 2, 15); b.str_w_lsl2(14, 5, 16); b.add_imm(16, 16, 1, w=True); b.str_w_lsl2(16, 2, 15); b.add_imm(11, 11, 1, w=True)
    b.label("tso_b1"); b.cmp_reg(11, 12, w=True); b.bcc("lo", "tso_b")
    b.add_imm(17, 17, 1, w=True); b.cmp_imm(17, 3, w=True); b.bcc("lo", "tso_c")
    b.ldp_post(0, 6, 31, 80); b.ldp_post(2, 3, 31, 16); b.label("tso_no")


def emit_start(b, e):
    """w25 = item -> tile, and note the time"""
    b.mov_imm64(1, e["OFF_TILE_ORDER"]); b.add_reg(1, 19, 1); b.ldr_w_lsl2(25, 1, 25); b.mrs_cntvct(0); b.mov_imm64(1, e["OFF_TILE_COST"]); b.add_reg(1, 19, 1); b.str_w_lsl2(0, 1, 25)


def emit_stop(b, e):
    b.mrs_cntvct(0); b.mov_imm64(1, e["OFF_TILE_COST"]); b.add_reg(1, 19, 1); b.ldr_w_lsl2(2, 1, 25); b.sub_reg(0, 0, 2, w=True); b.str_w_lsl2(0, 1, 25)


def emit_take(b, e, tile, at, fx, n):
    """Other phases, after claiming (tile = items - 1 - item): the same below 400 tiles, [sp, #4] keeps the tile. Changes x1..x3"""
    e["st_ldr"](1, e["ST_NUM_TILES"], w=True); b.cmp_imm(1, 400, w=True); b.bcc("hs", f"tk{n}")
    if fx: e["st_ldr"](2, e["ST_FX_PASS"], w=True); b.cmp_imm(2, 1, w=True); b.bcc("eq", f"tk{n}")
    b.sub_reg(1, 1, tile, w=True); b.sub_imm(1, 1, 1, w=True); b.mov_imm64(3, e["OFF_TILE_ORDER"]); b.add_reg(3, 19, 3); b.ldr_w_lsl2(tile, 3, 1); b.str_u(tile, 31, 4, w=True)
    _cost(b, e, at, fx); b.mrs_cntvct(1); b.str_w_lsl2(1, 3, tile); b.label(f"tk{n}")


def emit_took(b, e, at, fx, n):
    """Changes x0..x3"""
    e["st_ldr"](1, e["ST_NUM_TILES"], w=True); b.cmp_imm(1, 400, w=True); b.bcc("hs", f"to{n}")
    if fx: e["st_ldr"](2, e["ST_FX_PASS"], w=True); b.cmp_imm(2, 1, w=True); b.bcc("eq", f"to{n}")
    _cost(b, e, at, fx); b.ldr_u(0, 31, 4, w=True); b.ldr_w_lsl2(1, 3, 0); b.mrs_cntvct(2); b.sub_reg(1, 2, 1, w=True); b.str_w_lsl2(1, 3, 0); b.label(f"to{n}")


def _cost(b, e, at, fx):
    """x3 = this phase's costs, w2 = pass"""
    b.mov_imm64(3, e["OFF_TILE_COST"] + 4 * at); b.add_reg(3, 19, 3)
    if fx: b.movz(1, 800, w=True); b.mul(1, 1, 2, w=True); b.add_reg(3, 3, 1)


def emit_take_band(b, e, band):
    """Shadows: always, band = item. The order has it as tile = bands - 1 - item, which is as good a number for a band as any other"""
    b.mov_imm64(3, e["OFF_TILE_ORDER"]); b.add_reg(3, 19, 3); b.ldr_w_lsl2(band, 3, band); b.str_u(band, 31, 4, w=True)
    _cost(b, e, AT_SHADOW, False); b.mrs_cntvct(1); b.str_w_lsl2(1, 3, band)


def emit_took_band(b, e):
    _cost(b, e, AT_SHADOW, False); b.ldr_u(0, 31, 4, w=True); b.ldr_w_lsl2(1, 3, 0); b.mrs_cntvct(2); b.sub_reg(1, 2, 1, w=True); b.str_w_lsl2(1, 3, 0)
