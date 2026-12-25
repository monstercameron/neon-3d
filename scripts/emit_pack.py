#!/usr/bin/env python3
"""
First person, shading: pixels left over at the edges of a triangle are collected until four of them make a full group (AArch64 machine code, Oryon).

The shader works on four pixels in a row. Where a triangle ends inside such a run, the run used to be shaded once per triangle with part of the lanes thrown away: a
quarter of all lanes at 720p. Now those pixels go on a list in the triangle's cache slot. Four of them are shaded together wherever they lie, what remains is shaded
when the slot is handed on or the tile ends. A collected group differs in three places only: it brings its own pixel positions, and depth, motion and colour are stored
lane by lane. Glass and cloth stay on the old path; a group that turns out to be glass is taken apart again.
"""
import struct
TC_PEND, TC_NP, TC_PACK, TC_DN = 0x140, 0x160, 0x164, 0x170                              # u32[8] x | y << 16 within the tile; how many; 1 = may be collected; f32[4] change of the normal from pixel to pixel / z, its square
SP_POFF, SP_PXY, SP_KIND, SP_UNP, SP_S7, SP_S9, SP_PTRI, SP_POK, SP_SLOT, SP_SFULL, SP_SMASK, SP_TC = 304, 320, 336, 340, 344, 348, 352, 356, 360, 364, 368, 384
FRAME = 400                                                                # stack of phase 4 (was 288)
SLOTS = 64                                                                 # triangles a worker keeps ready, 512 bytes each (was 16)
SCATTER = 2                                                                # SP_MODE8 of a collected group (1 = the showroom's 8 pixels)
AFTER_ROW, AFTER_EVICT, AFTER_TILE = 1, 2, 3                               # SP_KIND: what comes after the group


def scatter(b, v, base, off, t):
    """v.s[0..3] -> [base + off.s[0..3]]; clobbers x0..x3, s(t)"""
    b.umov_d(0, off, 0); b.umov_d(2, off, 1); b.lsr_imm(1, 0, 32); b.lsr_imm(3, 2, 32)
    for i in range(4):
        if i: b.dup_s_el(t, v, i)
        b.emit(0xBC204800 | i << 16 | base << 5 | (t if i else v), f"str s{t if i else v}, [x{base}, w{i}, uxtw]")


def emit_tile_start(b, e):
    st_ldr = e["st_ldr"]; b.str_u(31, 31, SP_KIND, w=True); b.movz(0, 0, w=True)
    st_ldr(1, e["ST_FPS_ON"], w=True); b.cbz(1, "pk_ts", w=True); st_ldr(1, e["ST_EXT_TEX_PTR"]); b.cbz(1, "pk_ts"); st_ldr(1, e["ST_EXT_TEX_SZ"], w=True); b.cmp_imm(1, 2048, w=True); b.bcc("ne", "pk_ts")
    b.movz(0, 1, w=True); b.label("pk_ts"); b.str_u(0, 31, SP_POK, w=True)
    b.movn(0, 0, w=True); b.str_u(0, 31, SP_UNP, w=True)


def emit_miss(b, e):
    """x24 = slot about to be handed on: shade what waits there first. w12 = the new triangle"""
    b.ldr_u(1, 24, TC_NP, w=True); b.cbz(1, "pk_ev_ok", w=True); b.str_u(12, 31, SP_PTRI, w=True)
    b.ldr_q(0, 31, e["SP_MASK"]); b.str_q(0, 31, SP_SMASK); b.ldr_u(1, 31, e["SP_FULL"], w=True); b.str_u(1, 31, SP_SFULL, w=True); b.movz(0, AFTER_EVICT, w=True); b.b("pk_go"); b.label("pk_ev_ok")


def emit_filled(b, e):
    """slot filled: neither cloth nor the baked floor may be collected"""
    b.ldr_u(1, 24, e["TC_OBJID"], w=True); b.ldr_u(0, 31, SP_POK, w=True); b.lsr_imm(2, 1, 8, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True); b.cmp_imm(2, 0, w=True); b.csel(0, 0, 31, 0, w=True)
    b.cmp_imm(1, 255, w=True); b.csel(0, 0, 31, 1, w=True); b.str_u(31, 24, TC_NP, w=True); b.str_u(0, 24, TC_PACK, w=True)
    b.ldur_q(0, 24, e["TC_DX0"]); b.ldur_q(1, 24, e["TC_DX2"]); b.vuzp1_4s(0, 0, 1); b.ins_s_w(0, 3, 31)                                      # d(weights)/dx
    for v, n in ((1, "TC_NX0"), (2, "TC_NY0"), (3, "TC_NZ0")): b.ldur_q(v, 24, e[n]); b.vfmul(v, v, 0)
    b.vfaddp_4s(1, 1, 2); b.vfaddp_4s(3, 3, 3); b.vfaddp_4s(1, 1, 3); b.ins_s_w(1, 3, 31); b.vfmul(2, 1, 1); b.vfaddp_4s(2, 2, 2); b.vfaddp_4s(2, 2, 2); b.fmov_w_s(1, 2); b.ins_s_w(1, 3, 1); b.str_q(1, 24, TC_DN)


def emit_collect(b, e):
    """the group is not full: put its pixels on the list. x24 = slot, SP_MASK"""
    KV = e["KV"]
    b.ldr_u(1, 31, SP_FULL := e["SP_FULL"], w=True); b.cbnz(1, "pk_no", w=True); b.ldr_u(1, 24, TC_PACK, w=True); b.cbz(1, "pk_no", w=True)
    b.ldr_q(1, 31, e["SP_MASK"]); KV(2, 1, 2, 4, 8, fmt="I"); b.vand(1, 1, 2); b.addv_4s(1, 1); b.fmov_w_s(3, 1)
    b.add_reg(0, 9, 7, lsl=16, w=True); b.dup_4s(3, 0); KV(2, 0, 1, 2, 3, fmt="I"); b.vadd_4s(3, 3, 2)
    b.adr(2, "pk_tbl"); b.emit(0x3CE37800 | 2 << 5 | 4, "ldr q4, [x2, x3, lsl #4]"); b.vtbl_16b(3, 3, 4); b.add_reg(2, 2, 3); b.ldrb_u(3, 2, 320)
    b.ldr_u(1, 24, TC_NP, w=True); b.add_reg(5, 24, 1, lsl=2); b.add_imm(5, 5, TC_PEND); b.str_q(3, 5, 0)
    b.add_reg(1, 1, 3, w=True); b.str_u(1, 24, TC_NP, w=True); b.cmp_imm(1, 4, w=True); b.bcc("lo", "p4q_st_chk"); b.movz(0, AFTER_ROW, w=True)
    # ---- x24 = slot with one pixel or more: shade up to four of them, w0 = what comes after
    b.label("pk_go"); b.str_u(0, 31, SP_KIND, w=True); b.str_u(7, 31, SP_S7, w=True); b.str_u(9, 31, SP_S9, w=True); b.movz(0, SCATTER, w=True); b.str_u(0, 31, e["SP_MODE8"], w=True)
    b.ldp_q(0, 1, 24, TC_PEND); b.str_q(1, 24, TC_PEND); b.ldr_u(1, 24, TC_NP, w=True); b.sub_imm(2, 1, 4, w=True, s=True); b.csel(2, 2, 31, 10, w=True); b.str_u(2, 24, TC_NP, w=True)
    b.cmp_imm(1, 4, w=True); b.movz(2, 4, w=True); b.csel(1, 1, 2, 3, w=True); b.adr(2, "pk_tbl"); b.add_reg(2, 2, 1, lsl=4); b.ldr_q(1, 2, 256 - 16); b.vtbl_16b(0, 0, 1)       # fewer than four: repeat the last
    b.label("pk_xy"); b.str_q(0, 31, SP_PXY); KV(1, *[0xFFFF] * 4, fmt="I"); b.vand(2, 0, 1); b.vushr_4s(3, 0, 16); b.fmov_w_s(7, 3); b.dup_4s(4, 26); b.dup_4s(5, 28); b.vadd_4s(4, 4, 2); b.vadd_4s(5, 5, 3)
    b.dup_4s(6, 13); b.vshl_4s(7, 4, 2); b.vmla_4s(7, 5, 6); b.str_q(7, 31, SP_POFF); b.fmov_w_s(16, 7); b.movz(0, 15, w=True); b.emit(0x0A200000 | 0 << 16 | 16 << 5 | 16, "bic w16, w16, w0")
    b.movn(0, 0, w=True); b.dup_4s(1, 0); b.str_q(1, 31, e["SP_MASK"]); b.str_u(0, 31, SP_FULL, w=True)
    e["K"](3, 0.5); b.vucvtf_4s(0, 4); b.vfadd(0, 0, 3); b.vucvtf_4s(1, 5); b.vfadd(1, 1, 3); b.b("pk_enter")
    # ---- a group is done and something was waiting for that
    b.label("pk_done"); b.ldr_u(0, 31, SP_UNP, w=True); b.emit(0x36F80000 | 0, "tbz w0, #31, pk_next", ("b14", "pk_next"))
    b.label("pk_end"); b.str_u(31, 31, SP_KIND, w=True); b.str_u(31, 31, e["SP_MODE8"], w=True); b.ldr_u(7, 31, SP_S7, w=True); b.ldr_u(9, 31, SP_S9, w=True); b.add_reg(16, 4, 9, lsl=2)
    b.cmp_imm(1, AFTER_ROW, w=True); b.bcc("eq", "p4q_st_chk"); b.cmp_imm(1, AFTER_TILE, w=True); b.bcc("eq", "pk_tl_next"); b.ldr_u(12, 31, SP_PTRI, w=True); b.ldr_q(0, 31, SP_SMASK); b.str_q(0, 31, e["SP_MASK"]); b.ldr_u(1, 31, SP_SFULL, w=True); b.str_u(1, 31, e["SP_FULL"], w=True); b.b("pk_ev_ok")
    # ---- it was glass: pixel by pixel on the old path
    b.label("pk_glass"); b.ldr_u(0, 31, e["SP_MODE8"], w=True); b.cbz(0, "p4q_tbn_done", w=True); b.str_u(31, 24, TC_PACK, w=True); b.str_u(31, 31, e["SP_MODE8"], w=True); b.str_u(31, 31, SP_UNP, w=True); b.movz(0, 0, w=True); b.b("pk_one")
    b.label("pk_next"); b.add_imm(0, 0, 1, w=True); b.str_u(0, 31, SP_UNP, w=True)
    b.label("pk_one"); b.cmp_imm(0, 4, w=True); b.bcc("eq", "pk_unp_end"); b.add_imm(2, 31, SP_PXY); b.ldr_w_lsl2(3, 2, 0); b.cbz(0, "pk_new", w=True)
    b.sub_imm(1, 0, 1, w=True); b.ldr_w_lsl2(1, 2, 1); b.cmp_reg(1, 3, w=True); b.bcc("eq", "pk_next")                                                                     # a repeated pixel
    b.label("pk_new"); b.add_imm(2, 31, SP_POFF); b.ldr_w_lsl2(16, 2, 0); b.lsr_imm(7, 3, 16, w=True); b.movz(2, 3, w=True); b.and_reg(2, 3, 2, w=True); b.sub_reg(16, 16, 2, lsl=2)
    b.movz(1, 0xFFFC, w=True); b.and_reg(9, 3, 1, w=True); b.adr(1, "pk_one_tbl"); b.add_reg(1, 1, 2, lsl=4); b.ldr_q(1, 1, 0); b.str_q(1, 31, e["SP_MASK"]); b.str_u(31, 31, SP_FULL, w=True); b.b("p4q_px4")
    b.label("pk_unp_end"); b.movn(0, 0, w=True); b.str_u(0, 31, SP_UNP, w=True); b.ldr_u(1, 31, SP_KIND, w=True); b.b("pk_end")
    b.label("pk_no")


def emit_tile_end(b, e):
    """all slots of the tile: shade what still waits"""
    b.ldr_u(0, 31, SP_POK, w=True); b.cbz(0, "pk_tl_out", w=True); b.ldr_u(24, 31, SP_TC); b.movz(0, SLOTS, w=True); b.adr(17, "p4q_pool")
    b.label("pk_tl"); b.ldr_u(1, 24, TC_NP, w=True); b.cbnz(1, "pk_tl_go", w=True)
    b.label("pk_tl_on"); b.add_imm(24, 24, 512); b.sub_imm(0, 0, 1, w=True); b.cbnz(0, "pk_tl", w=True); b.b("pk_tl_out")
    b.label("pk_tl_go"); b.str_u(0, 31, SP_SLOT, w=True); b.movz(0, AFTER_TILE, w=True); b.b("pk_go")
    b.label("pk_tl_next"); b.ldr_u(0, 31, SP_SLOT, w=True); b.b("pk_tl_on"); b.label("pk_tl_out")


def emit_tables(b):
    b.align(16); b.label("pk_tbl")
    lane = lambda i: bytes(range(4 * i, 4 * i + 4))
    for m in range(16): l = [i for i in range(4) if m >> i & 1]; b.data(b"".join(lane(i) for i in l) + b"\xff" * (16 - 4 * len(l)), f"lanes of mask {m}")
    for n in range(1, 5): b.data(b"".join(lane(min(i, n - 1)) for i in range(4)), f"{n} pixels")
    b.data(bytes(bin(m).count("1") for m in range(16)), "count")
    b.label("pk_one_tbl")
    for i in range(4): b.data(b"".join(b"\xff" * 4 if j == i else b"\0" * 4 for j in range(4)), "one lane")
