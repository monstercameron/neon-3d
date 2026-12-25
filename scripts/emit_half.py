#!/usr/bin/env python3
"""
First person: every frame shades half of the picture (AArch64 machine code, Oryon).

Runs of four pixels form a checkerboard; a frame shades one colour of it, the next frame the other. Visibility, depth and motion are exact for every pixel in every
frame, only textures and light are left out. At the end of a tile the holes take the colour between the row above and the row below - of the same surface, going by
depth - so that everything after shading sees a full picture. The temporal resolve then keeps what it has for those pixels and lets the guess in only where its history
does not fit.

Where nothing has moved or changed for a while and the camera stands still, one run in four is enough: what the others show is in the history already, and it stays as it is until it is their turn. The
fresh pixels tell when that is no longer true.

In a fast turn motion blur smears the picture over many pixels. A tile in which everything moves with the camera alone, and far enough for QUARTER pixels of blur, leaves
out every other one of the remaining runs as well. Those get their colour from two rows above and below or from eight pixels left and right, whichever pair agrees better.

The board has to swap sides against the picture, not against the screen: if the hall moves up by a row per frame, a plain swap would skip the same stones for ever. So
every tile swaps, or not, by the way it moved in the last frame, and a group that moves slowly and whose surface was a hole at its last place is shaded whatever the board says (the pistol in
front of a moving hall). Its colour range also takes in what the
pixels left and right of a hole have in common: a line one pixel high would be missing from it otherwise.
"""
import struct
SP_HALF, SP_SKIP = 400, 404                                                # stack of phase 4: 0 or 2 | colour that is left out in this tile; 1 = the group is a hole
FRAME = 416
SLOW = 3 * 16                                                              # up to this speed, 1/16 pixel per frame, no point may be a hole twice in a row
SLACK, SLACK_S = 16, 32                                                           # how far a hole's history may lie outside of the colours around it: its own colour is not among them; moving, still
QUARTER = 12                                                               # motion blur over so many pixels hides that only a quarter is shaded
NEAR_S = 32                                                                # still: how far the last frame of the rows above and below may lie from the guess and yet count
SETTLE = 48                                                                # so many frames nothing may have moved or changed in a tile before it is down to a quarter
CALM_S, CALM_N = 48, 16                                                    # something has changed there: a history so far outside of the colours around, 0..255, in so many fresh pixels
CALM_M, CALM_T = 9, 3                                                      # or 16 x 16 pixels brighter or darker by so much, three colours together, on average over 2^CALM_T frames
CALM_W = 4                                                                 # share of a fresh pixel there: 1 / 2^CALM_W
TOL = 12                                                                   # how far rows may differ and still agree, 0..255
eorlsr = lambda b, d, n, m, s: b.emit(0x4A400000 | m << 16 | s << 10 | n << 5 | d, f"eor w{d}, w{n}, w{m}, lsr #{s}")
orn = lambda b, d, n, m: b.emit(0x4EE01C00 | m << 16 | n << 5 | d, f"orn v{d}.16b, v{n}.16b, v{m}.16b")


def emit_frame(b, e):
    """once per frame, before the camera is set up: ST_HALF = 1 if only half is shaded, ST_HALF_NOW / _WAS = the colours each tile left out (OFF_HALF, two frames), ST_SFRAME = frame number for everything that alternates between shaded frames"""
    st_ldr, st_str = e["st_ldr"], e["st_str"]
    st_ldr(3, e["ST_TAA_FRAME"], w=True); b.movz(0, 0, w=True)
    for f in ("ST_FPS_ON", "ST_TAA_ON", "ST_TAA_VALID"): st_ldr(1, e[f], w=True); b.cbz(1, "hf_set", w=True)
    for f in ("ST_HALF_OFF", "ST_UP_ACT"): st_ldr(1, e[f], w=True); b.cbnz(1, "hf_set", w=True)
    b.movz(0, 1, w=True); b.lsr_imm(3, 3, 1, w=True)
    b.label("hf_set"); st_str(0, e["ST_HALF"], w=True); st_str(3, e["ST_SFRAME"], w=True)
    st_ldr(3, e["ST_TAA_FRAME"], w=True); b.movz(1, 1, w=True); b.and_reg(3, 3, 1, w=True); b.mov_imm64(0, e["OFF_HALF"]); b.add_reg(0, 19, 0); b.add_reg(1, 0, 3, lsl=12); st_str(1, e["ST_HALF_NOW"]); b.movz(1, 1, w=True); b.eor_reg(3, 3, 1, w=True); b.add_reg(1, 0, 3, lsl=12); st_str(1, e["ST_HALF_WAS"])


def odd_step(b, v, d, t):
    """w(v) = motion of a pixel, 12.4 -> bit 0 of w(d): it moved by an odd number of rows and runs of four"""
    b.asr_imm(d, v, 16); b.sxth(t, v); b.add_imm(d, d, 8, w=True); b.add_imm(t, t, 32, w=True); b.lsr_imm(d, d, 4, w=True); b.lsr_imm(t, t, 6, w=True); b.add_reg(d, d, t, w=True)


def emit_tile_start(b, e):
    """x25 = tile: the side it leaves out is the other one than in the last frame, unless it moved by an odd step"""
    st_ldr = e["st_ldr"]
    b.str_u(31, 31, SP_SKIP, w=True); b.movz(0, 0, w=True); st_ldr(1, e["ST_HALF"], w=True); b.cbz(1, "hf_ts", w=True); b.ldr_u(2, 31, e["SP_TILE_H"], w=True); b.cmp_imm(2, 2, w=True); b.bcc("lo", "hf_ts")
    st_ldr(1, e["ST_HALF_WAS"]); b.ldrb_reg(1, 1, 25); eorlsr(b, 0, 1, 1, 2); b.movz(2, 1, w=True); b.eor_reg(0, 0, 2, w=True); b.and_reg(0, 0, 2, w=True); b.add_imm(0, 0, 2, w=True)
    b.label("hf_ts"); b.str_u(0, 31, SP_HALF, w=True); st_ldr(1, e["ST_HALF_NOW"]); b.strb_reg(0, 1, 25)


def emit_quarter(b, e, v):
    """x26, x28 = tile, w6, w8 = its size, v(v) = slowest motion of its pixels, |x| + |y| in 1/16 pixel, four lanes: if the shutter smears all of it over QUARTER pixels and more, only one run in four is shaded.
    Bits 5 and 6 of the tile's entry: that is so; which half of the runs that are left"""
    st_ldr = e["st_ldr"]; b.uminv_4s(v, v); b.fmov_w_s(2, v); st_ldr(0, e["ST_MBLUR_Q8"], w=True); b.mul(2, 2, 0, w=True); b.lsr_imm(2, 2, 12, w=True); b.cmp_imm(2, QUARTER, w=True); b.bcc("lo", "hf_nq")
    b.cmp_imm(6, 64, w=True); b.bcc("ne", "hf_nq"); b.cmp_imm(8, 64, w=True); b.bcc("ne", "hf_nq"); st_ldr(0, e["ST_HALF_SLACK"], w=True); b.cbz(0, "hf_nq", w=True)
    b.ldr_u(0, 31, SP_HALF, w=True); b.cbz(0, "hf_nq", w=True); st_ldr(2, e["ST_TAA_FRAME"], w=True); b.lsr_imm(2, 2, 1, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True); b.add_reg(0, 0, 2, lsl=6, w=True); b.add_imm(0, 0, 32, w=True); b.str_u(0, 31, SP_HALF, w=True)
    b.label("hf_nq")


def emit_calm_quarter(b, e, v):
    """x25 = tile, w6, w8 = its size: the camera stands still and nothing moved here in the last frame; v(v) = all ones if every pixel shows something at rest. After SETTLE such frames only one run in four is shaded.
    Its turn comes in an order that shows every run all 16 places the camera jitters to, left and right alternating"""
    st_ldr = e["st_ldr"]; b.mov_imm64(1, e["OFF_HOLD"]); b.add_reg(1, 19, 1); b.ldrb_reg(2, 1, 25); st_ldr(0, e["ST_HALF_SLACK"], w=True); b.uminv_4s(v, v); b.fmov_w_s(3, v); b.and_reg(0, 0, 3, w=True); b.movz(3, SETTLE, w=True); b.cmp_imm(0, 0, w=True); b.csel(2, 3, 2, 0, w=True); b.veor(v, v, v)
    b.cbz(2, "hf_cq", w=True); b.sub_imm(2, 2, 1, w=True); b.strb_reg(2, 1, 25); b.mov_imm64(1, e["OFF_CALM"]); b.add_reg(1, 19, 1); b.add_reg(1, 1, 25, lsl=6); b.stp_q(29, 29, 1, 0); b.stp_q(29, 29, 1, 32); b.b("hf_ncq"); b.label("hf_cq")
    b.cmp_imm(6, 64, w=True); b.bcc("ne", "hf_ncq"); b.cmp_imm(8, 4, w=True); b.bcc("lo", "hf_ncq")
    b.ldr_u(0, 31, SP_HALF, w=True); b.cbz(0, "hf_ncq", w=True); st_ldr(2, e["ST_TAA_FRAME"], w=True); eorlsr(b, 3, 2, 2, 2); eorlsr(b, 2, 3, 2, 4); b.lsr_imm(2, 2, 1, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True); b.add_reg(0, 0, 2, lsl=6, w=True); b.add_imm(0, 0, 32, w=True); b.str_u(0, 31, SP_HALF, w=True)
    b.label("hf_ncq")


def emit_unsettled(b, e):
    b.mov_imm64(1, e["OFF_HOLD"]); b.add_reg(1, 19, 1); b.movz(2, SETTLE, w=True); b.strb_reg(2, 1, 25)


def third_run(b, d, y, now, t, u):
    """w(d) = first run (0..3) of row w(y) that a tile with the entry w(now) leaves out on top of the board; every fourth from there on is"""
    b.lsr_imm(d, now, 6, w=True); eorlsr(b, d, d, y, 1); b.movz(t, 1, w=True); b.eor_reg(d, d, t, w=True); b.and_reg(d, d, t, w=True); b.lsl_imm(d, d, 1, w=True); b.eor_reg(u, now, y, w=True); b.and_reg(u, u, t, w=True); b.add_reg(d, d, u, w=True)


def emit_vote(b, e):
    """end of the tile, x3 = its corner in the frame buffers: bit 2 of its entry = the picture moved by an odd step here, going by three pixels. (The motion buffer is somebody else's scratch memory later in the frame)"""
    st_ldr = e["st_ldr"]; st_ldr(16, e["ST_VEL_PTR"]); b.add_reg(3, 16, 3); b.ldr_u(1, 31, e["SP_TILE_W"], w=True); b.ldr_u(2, 31, e["SP_TILE_H"], w=True); b.lsr_imm(1, 1, 2, w=True); b.lsr_imm(2, 2, 2, w=True); b.mul(2, 2, 13); b.movz(0, 0, w=True); b.movz(15, 1, w=True)
    for kx, ky in ((1, 2), (2, 1), (3, 3)):
        b.movz(5, ky, w=True); b.madd(5, 5, 2, 3); b.movz(12, kx, w=True); b.mul(12, 12, 1, w=True); b.add_reg(5, 5, 12, lsl=2); b.ldr_u(5, 5, 0, w=True); odd_step(b, 5, 12, 14); b.and_reg(12, 12, 15, w=True); b.add_reg(0, 0, 12, w=True)
    b.lsr_imm(0, 0, 1, w=True); b.ldr_u(1, 31, SP_HALF, w=True); b.add_reg(0, 1, 0, lsl=2, w=True); st_ldr(1, e["ST_HALF_NOW"]); b.strb_reg(0, 1, 25)


def emit_lights(b, e):
    """after the dynamic lights of the frame are known: ST_HALF_SLACK = 0 while their sum jumps (muzzle flash, explosion), else all ones"""
    st_ldr = e["st_ldr"]; b.mov_imm64(0, e["OFF_LIGHTS"]); b.add_reg(0, 19, 0); st_ldr(1, e["ST_NUM_LIGHTS"], w=True); b.veor(0, 0, 0); b.movz(2, 8, w=True); b.cmp_reg(1, 2, w=True); b.csel(1, 2, 1, 8, w=True); b.cbz(1, "hf_l0", w=True)
    b.label("hf_l"); b.ldr_q(1, 0, 16); b.vfadd(0, 0, 1); b.add_imm(0, 0, 64); b.sub_imm(1, 1, 1, w=True); b.cbnz(1, "hf_l", w=True); b.label("hf_l0")
    b.ins_s_w(0, 3, 31); b.vfaddp_4s(0, 0, 0); b.vfaddp_4s(0, 0, 0); e["st_ldr_s"](1, e["ST_HALF_LUX"]); e["st_str_s"](0, e["ST_HALF_LUX"])
    b.fsub(1, 0, 1); b.fabs(1, 1); b.load_f32(2, 0.05, tmp_w=0); b.fmul(0, 0, 2); b.fadd(0, 0, 2); b.fcmp(1, 0); b.movn(0, 0, w=True); b.csel(0, 31, 0, 12, w=True); e["st_str"](0, e["ST_HALF_SLACK"], w=True)


def emit_group(b, e, P):
    """v0 = triangles of the four pixels at x = w9, y = w7, emit_motion.py has seen that it is a hole (SP_SKIP): its colours are 0 until the end of the tile, but for the sky"""
    b.ldr_u(2, 31, SP_SKIP, w=True); b.cbz(2, "hf_go", w=True)
    b.veor(1, 1, 1); b.vcmeq_4s(1, 0, 1); b.ldr_q_reg(2, P, 16); b.vand(1, 1, 2); b.str_q_reg(1, P, 16); b.label("hf_go")


def emit_again(b, e, v, no):
    """v(v) = motion of the four pixels at w9, w7, which are a hole: was their surface one in the last frame, too? Else it goes on at no. Clobbers w0..w3, v2 (v3 if v is 2)"""
    st_ldr = e["st_ldr"]
    t = 5 - v if v == 2 else 2; b.umaxv_4s(t, v); b.fmov_w_s(1, t); b.sxth(0, 1); b.asr_imm(1, 1, 16)                                                                      # motion of one of its pixels
    b.cmp_imm(0, 0, w=True); b.emit(0x5A80A400 | 0 << 16 | 0 << 5 | 2, "cneg w2, w0, lt"); b.cmp_imm(1, 0, w=True); b.emit(0x5A81A400 | 1 << 5 | 3, "cneg w3, w1, lt"); b.add_reg(2, 2, 3, w=True); b.cmp_imm(2, SLOW, w=True); b.bcc("hi", no)      # fast: no point is skipped for long
    b.add_reg(2, 26, 9, w=True); b.lsl_imm(2, 2, 4, w=True); b.add_imm(2, 2, 32, w=True); b.sub_reg(2, 2, 0, w=True); b.asr_imm(2, 2, 4)       # x, y where that was
    b.add_reg(3, 28, 7, w=True); b.lsl_imm(3, 3, 4, w=True); b.add_imm(3, 3, 8, w=True); b.sub_reg(3, 3, 1, w=True); b.asr_imm(3, 3, 4)
    st_ldr(0, e["ST_RENDER_W"], w=True); b.cmp_reg(2, 0, w=True); b.bcc("hs", no); st_ldr(0, e["ST_RENDER_H"], w=True); b.cmp_reg(3, 0, w=True); b.bcc("hs", no)
    st_ldr(0, e["ST_TILES_X"], w=True); b.lsr_imm(1, 3, 6, w=True); b.mul(1, 1, 0, w=True); b.lsr_imm(0, 2, 6, w=True); b.add_reg(1, 1, 0, w=True); st_ldr(0, e["ST_HALF_WAS"]); b.ldrb_reg(0, 0, 1)
    b.eor_reg(1, 0, 3, w=True); eorlsr(b, 1, 1, 2, 2); b.emit(0x0A400000 | 0 << 16 | 1 << 10 | 1 << 5 | 1, "and w1, w1, w0, lsr #1"); b.emit(0x36000000 | 1, f"tbz w1, #0, {no}", ("b14", no))


def emit_attr(b, e):
    """depth and motion (v2, 0 outside of the triangle) are stored: a hole needs no more - unless its surface was one in the last frame, too.
    (A list of left-over pixels may be on its way in between, that is not one)"""
    st_ldr = e["st_ldr"]
    b.ldr_u(0, 31, SP_SKIP, w=True); b.cbz(0, "hf_do", w=True); b.ldr_u(1, 31, e["PK"].SP_KIND, w=True); b.cbnz(1, "hf_do", w=True)
    emit_again(b, e, 2, "p4q_st_chk")
    b.label("hf_again"); st_ldr(1, e["ST_VEL_PTR"]); b.ldr_q_reg(2, 1, 16); b.movz(0, 1, w=True); b.dup_4s(3, 0); b.vorr(3, 2, 3); b.ldr_q(4, 31, e["SP_MASK"]); b.vbit(2, 3, 4); b.str_q_reg(2, 1, 16); b.label("hf_do")      # shaded: the resolve is told so


def emit_fill(b, e, P):
    """end of the tile: x26, x28 = its corner, x13 = row stride"""
    st_ldr = e["st_ldr"]
    def K(v, x): b.load_f32(v, x, tmp_w=0); b.dup_4s_s(v, v)
    b.ldr_u(0, 31, SP_HALF, w=True); b.cbz(0, "hf_none", w=True)
    b.mul(3, 28, 13); b.add_reg(3, 3, 26, lsl=2); b.add_reg(1, P, 3); st_ldr(2, e["ST_DEPTH_PTR"]); b.add_reg(2, 2, 3); st_ldr(16, e["ST_VEL_PTR"]); b.add_reg(16, 16, 3); b.ldr_u(10, 31, e["SP_MAX_VEL"], w=True); b.movz(4, 1, w=True); b.dup_4s(28, 4); b.movn(4, 0, w=True); b.dup_4s(27, 4); b.movz(4, TOL * 257, w=True); b.dup_4s(26, 4); b.emit(0x6F305400 | 26 << 5 | 26, "sli v26.4s, v26.4s, #16"); b.ldr_u(5, 31, e["SP_TILE_H"], w=True); b.ldr_u(6, 31, e["SP_TILE_W"], w=True); b.lsl_imm(6, 6, 2, w=True)
    K(30, 0.01); K(29, 4.0); b.ldr_u(0, 31, SP_HALF, w=True); b.movz(7, 0, w=True)
    b.tbz(0, 5, "hf_y"); b.mov(3, 1); b.mov(4, 2)
    # a quarter: first the runs left out on top. Two rows above and below there are shaded pixels, eight to the left and right as well; the pair that agrees better is right. Then the others follow like in any tile
    b.emit(0x4F00E420 | 19, "movi v19.16b, #1")
    b.label("hf_qy"); third_run(b, 14, 7, 0, 15, 12); b.lsl_imm(14, 14, 4, w=True)
    b.sub_reg(8, 3, 13, lsl=1); b.add_reg(9, 3, 13, lsl=1); b.sub_reg(11, 4, 13, lsl=1); b.add_reg(12, 4, 13, lsl=1); b.cmp_imm(7, 2, w=True); b.csel(8, 9, 8, 3); b.csel(11, 12, 11, 3); b.add_imm(10, 7, 2, w=True); b.cmp_reg(10, 5, w=True); b.csel(9, 8, 9, 2); b.csel(12, 11, 12, 2)
    for k in range(4):
        b.ldr_q_reg(3, 4, 14); b.vfmul(6, 3, 30)
        for g, err in ((20, 21), (22, 23)):                                  # guess, how far its two sources are apart
            if g == 20:
                for v, r in ((1, 8), (2, 9), (4, 11), (5, 12)): b.ldr_q_reg(v, r, 14)
            else:
                b.sub_imm(10, 14, 32, w=True); b.add_imm(15, 14, 32, w=True)
                if k == 0: b.cmp_imm(14, 32, w=True); b.csel(10, 15, 10, 3)
                if k == 3: b.cmp_imm(14, 224, w=True); b.csel(15, 10, 15, 2)
                for v, r, o in ((1, 3, 10), (2, 3, 15), (4, 4, 10), (5, 4, 15)): b.ldr_q_reg(v, r, o)
            b.vfsub(4, 4, 3); b.vfabs(4, 4); b.vfsub(5, 5, 3); b.vfabs(5, 5); b.vorr(7, 6, 6); b.vorr(16, 6, 6); b.vfmla(7, 5, 29); b.vfmla(16, 4, 29)
            b.vfcmge(7, 7, 4); b.vfcmge(16, 16, 5); b.vurhadd_16b(g, 1, 2); b.vbif(g, 2, 7); b.vbif(g, 1, 16)
            b.veor(err, err, err); b.vuabd_16b(17, 1, 2); b.vudot_4s(err, 17, 19); b.vand(7, 7, 16); orn(b, err, err, 7)
        b.vcmhi_4s(21, 21, 23); b.vbit(20, 22, 21); b.str_q_reg(20, 3, 14); b.add_imm(14, 14, 64, w=True)
    b.ldr_u(10, 31, e["SP_MAX_VEL"], w=True); b.cbz(10, "hf_qc", w=True); b.mul(10, 7, 13); b.add_reg(10, 16, 10)
    for k in range(8): b.ldp_q(1, 2, 10, 32 * k); b.vbic(1, 1, 28); b.vbic(2, 2, 28); b.stp_q(1, 2, 10, 32 * k)
    b.label("hf_qc"); b.add_reg(3, 3, 13); b.add_reg(4, 4, 13); b.add_imm(7, 7, 1, w=True); b.cmp_reg(7, 5, w=True); b.bcc("lo", "hf_qy"); b.movz(7, 0, w=True); b.movz(10, 0, w=True)      # and no hole may use its guess like a shaded pixel
    b.label("hf_y"); b.sub_reg(8, 1, 13); b.add_reg(9, 1, 13); b.sub_reg(11, 2, 13); b.add_reg(12, 2, 13)
    b.cmp_imm(7, 0, w=True); b.csel(8, 9, 8, 0); b.csel(11, 12, 11, 0); b.add_imm(7, 7, 1, w=True); b.cmp_reg(7, 5, w=True); b.csel(9, 8, 9, 0); b.csel(12, 11, 12, 0)       # rows of the tile only
    b.eor_reg(14, 0, 7, w=True); b.movz(15, 1, w=True); b.and_reg(14, 14, 15, w=True); b.lsl_imm(14, 14, 4, w=True)                                                         # (w7 is y + 1 by now)
    b.label("hf_x"); b.cmp_reg(14, 6, w=True); b.bcc("hs", "hf_ny")
    for v, r in ((0, 1), (1, 8), (2, 9), (3, 2), (4, 11), (5, 12)): b.ldr_q_reg(v, r, 14)
    b.veor(6, 6, 6); b.vcmeq_4s(6, 0, 6); b.vfsub(4, 4, 3); b.vfabs(4, 4); b.vfsub(5, 5, 3); b.vfabs(5, 5); b.vfmul(7, 3, 30); b.vorr(16, 7, 7); b.vfmla(7, 5, 29); b.vfmla(16, 4, 29)
    b.vfcmge(7, 7, 4); b.vfcmge(16, 16, 5); b.vurhadd_16b(3, 1, 2); b.vbif(3, 2, 7); b.vbif(3, 1, 16); b.vbit(0, 3, 6); b.str_q_reg(0, 1, 14); b.cbz(10, "hf_nv", w=True)
    # moving tile: the resolve may use the guess like a shaded pixel (it learns so from the lowest bit of the motion, 1/16 pixel)
    #   - if the rows above and below agree and the pixels left and right do not say otherwise: a vertical edge, or nothing at all
    #   - if left and right agree much better than above and below: a horizontal edge, the colour comes from there
    #   - if an outline runs past the hole: one of its four neighbours lies much further away or nearer
    abd = b.vuabd_16b; cmhs = lambda d, n, m: b._v3(0x6E203C00, "cmhs.16b", d, n, m); ld1r = lambda v, n: b.emit(0x4D40C800 | n << 5 | v, f"ld1r {{v{v}.4s}}, [x{n}]")
    b.vand(7, 7, 16); b.add_reg(4, 1, 14); b.add_imm(15, 14, 16, w=True); b.cmp_reg(15, 6, w=True); b.sub_imm(3, 4, 4); b.add_imm(4, 4, 16); b.csel(4, 3, 4, 2); b.cmp_imm(14, 0, w=True); b.csel(3, 4, 3, 0); ld1r(17, 3); ld1r(18, 4); b.cmp_reg(3, 4); b.emit(0x5A9F03E0 | 0 << 12 | 3, "csetm w3, ne"); b.dup_4s(22, 3)      # v22 = 0 at the borders of the tile: one of the two is missing there
    udot = b.vudot_4s; b.emit(0x4F00E420 | 19, "movi v19.16b, #1"); b.veor(20, 20, 20); b.veor(21, 21, 21); abd(16, 1, 2); udot(20, 16, 19); abd(16, 17, 18); udot(21, 16, 19); b.vadd_4s(21, 21, 21); b.vcmhi_4s(20, 20, 21); b.vand(20, 20, 7); b.vand(20, 20, 6); b.vand(20, 20, 22)
    b.vurhadd_16b(16, 17, 18); b.vbit(3, 16, 20); b.vbit(0, 16, 20); b.str_q_reg(0, 1, 14)                                                  # v20 = above and below differ, left and right do not: a horizontal edge
    b.vumin_b(16, 17, 18); b.vumax_b(17, 17, 18); b._v3(0x6E202C00, "uqsub.16b", 16, 16, 26); b._v3(0x6E200C00, "uqadd.16b", 17, 17, 26); abd(18, 1, 2); cmhs(18, 26, 18); cmhs(16, 3, 16); cmhs(17, 17, 3); b.vand(18, 18, 16); b.vand(18, 18, 17); b.vcmeq_4s(18, 18, 27)
    b.add_reg(3, 2, 14); b.cmp_reg(15, 6, w=True)
    b.add_imm(4, 3, 4); b.csel(4, 3, 4, 2); b.ldr_q(4, 4, 0); b.cmp_imm(14, 0, w=True); b.sub_imm(4, 3, 4); b.csel(4, 3, 4, 0); b.ldr_q(5, 4, 0)
    b.ldr_q(3, 3, 0); b.vfsub(4, 4, 3); b.vfabs(4, 4); b.vfsub(5, 5, 3); b.vfabs(5, 5); b.vfmul(16, 3, 30); b.vorr(17, 16, 16); b.vfmla(16, 5, 29); b.vfmla(17, 4, 29); b.vfcmge(16, 16, 4); b.vfcmge(17, 17, 5); b.vand(7, 7, 16); b.vand(7, 7, 17)
    b.ldr_q_reg(1, 16, 14); b.vand(2, 6, 28); b.vbic(1, 1, 2); b.vbic(7, 7, 18); b.vbic(7, 7, 20); b.vbic(2, 2, 7); b.vorr(1, 1, 2); b.str_q_reg(1, 16, 14)
    b.label("hf_nv"); b.add_imm(14, 14, 32, w=True); b.b("hf_x")
    b.label("hf_ny"); b.add_reg(1, 1, 13); b.add_reg(2, 2, 13); b.add_reg(16, 16, 13); b.cmp_reg(7, 5, w=True); b.bcc("lo", "hf_y")
    b.ldr_u(0, 31, e["SP_MAX_VEL"], w=True); b.cbz(0, "hf_calm", w=True); b.mul(3, 28, 13); b.add_reg(3, 3, 26, lsl=2); emit_vote(b, e); b.b("hf_none")
    b.label("hf_calm"); st_ldr(1, e["ST_HALF_NOW"]); b.ldr_u(0, 31, SP_HALF, w=True); b.add_imm(0, 0, 16, w=True); b.strb_reg(0, 1, 25)               # bit 4: nothing in the tile moves
    b.label("hf_none")


def emit_lazy(b, e, skip):
    """fx gather, tile at x26, x28: floor reflections, light in the air and contact shadows of a tile are good for two frames if nothing moved in it for two frames; the tiles take turns like the runs do.
    (Slow motion will not do: shadows of the last frame next to an edge of this one are a black strip. It saved 0.7 % there)"""
    st_ldr = e["st_ldr"]; st_ldr(0, e["ST_HALF"], w=True); b.cbz(0, "hf_eager", w=True); st_ldr(0, e["ST_HALF_SLACK"], w=True); b.cbz(0, "hf_eager", w=True)
    st_ldr(0, e["ST_TILES_X"], w=True); b.lsr_imm(1, 28, 6, w=True); b.lsr_imm(2, 26, 6, w=True); b.madd(0, 1, 0, 2); b.add_reg(1, 1, 2, w=True); st_ldr(2, e["ST_TAA_FRAME"], w=True); b.add_reg(1, 1, 2, w=True)
    st_ldr(3, e["ST_HALF_NOW"]); b.ldrb_reg(2, 3, 0); st_ldr(3, e["ST_HALF_WAS"]); b.ldrb_reg(3, 3, 0); b.and_reg(2, 2, 3, w=True); b.lsr_imm(2, 2, 4, w=True)
    b.and_reg(0, 1, 2, w=True); b.emit(0x37000000, f"tbnz w0, #0, {skip}", ("b14", skip)); b.label("hf_eager")


# ---- temporal resolve
def emit_calm(b, e, P):
    """w10 = tile in which nothing moved, w26, w28 = its corner, x20 = colours, x24, x25 = history to read, to write, w12 = rows, w13 = stride, w15 = height. If only a quarter is shaded, the rest keeps its history as it is. The fresh pixels
    also tell if something has changed, a shadow or a bullet mark: then the tile goes back to half for a while"""
    st_ldr = e["st_ldr"]; st_ldr(1, e["ST_HALF_NOW"]); b.ldrb_reg(6, 1, 10); b.tbz(6, 5, "hf_nc"); b.mov_imm64(5, e["OFF_HOLD"]); b.add_reg(5, 19, 5); b.add_reg(5, 5, 10); b.stp_pre(23, 24, 31, -16); b.mov_imm64(23, e["OFF_CALM"]); b.add_reg(23, 19, 23); b.add_reg(23, 23, 10, lsl=6)
    b.veor(30, 30, 30); b.veor(22, 22, 22); [b.veor(v, v, v) for v in range(16, 20)]; b.emit(0x4F00E420 | 20, "movi v20.16b, #1"); b.emit(0x6F07E7E0 | 21, "movi v21.2d, #-1"); b.emit(0x4F00E400 | (CALM_S >> 5) << 16 | (CALM_S & 31) << 5 | 29, "movi v29.16b"); b.movz(7, 0, w=True); W = (1 << CALM_W) - 1; b.movz(0, (64 * CALM_M) << CALM_T, w=True); b.dup_4s(31, 0); usdot = lambda d, n, m: b.emit(0x4E809C00 | m << 16 | n << 5 | d, f"usdot v{d}.4s, v{n}.16b, v{m}.16b"); b.emit(0x4F00E400 | W << 5 | 26, f"movi v26.16b, #{W}"); st_ldr(4, e["ST_TAA_FRAME"], w=True); b.lsr_imm(4, 4, 2, w=True); b.movz(0, 7, w=True); b.mul(4, 4, 0, w=True)
    b.adr(0, "hf_dith"); b.ldp_q(24, 25, 0, 0); b.emit(0x4F008400 | W << 5 | 23, f"movi v23.8h, #{W}")
    b.label("hf_cy"); b.add_reg(0, 7, 7, lsl=2, w=True); b.add_reg(0, 0, 4, w=True); b.dup_8h(28, 0)      # the history has eight bits: what the blend rounds off would never arrive. So it rounds at another place each time
    for d, t in ((27, 24), (28, 25)): b.vadd_8h(d, 28, t); b.vand(d, d, 23)
    b.add_reg(8, 28, 7, w=True); b.mul(16, 8, 13); b.add_reg(16, 16, 26, lsl=2)
    if not e["IS_N1X"]:                                                     # history and colours, four rows on
        b.add_reg(0, 16, 13, lsl=2)
        for r in (24, 20):
            b.add_reg(1, r, 0); [b.prfm_imm(1, 64 * i, 0) for i in range(4)]
    b.cmp_imm(8, 0, w=True); b.sub_reg(10, 16, 13); b.csel(10, 16, 10, 0); b.add_imm(0, 8, 1, w=True); b.cmp_reg(0, 15, w=True); b.add_reg(29, 16, 13); b.csel(29, 16, 29, 2)
    b.add_reg(1, 24, 16); b.add_reg(2, P, 16); b.add_reg(3, 25, 16)
    for k in range(4): b.ldp_q(0, 1, 1, 64 * k); b.ldp_q(2, 3, 1, 64 * k + 32); b.stp_q(0, 1, 2, 64 * k); b.stp_q(2, 3, 2, 64 * k + 32); b.stp_q(0, 1, 3, 64 * k); b.stp_q(2, 3, 3, 64 * k + 32)
    third_run(b, 0, 7, 6, 8, 9); b.movz(8, 2, w=True); b.eor_reg(0, 0, 8, w=True); b.lsl_imm(0, 0, 4, w=True)      # the one that is shaded
    for x in (1, 2, 3, 16, 10, 29): b.add_reg(x, x, 0)
    for x in (16, 10, 29): b.add_reg(x, x, 20)
    for k in range(4):
        o = 64 * k; b.ldr_q(0, 16, o); b.vorr(10, 0, 0); b.vorr(11, 0, 0)
        for v, (r, d) in enumerate(((16, -4), (16, 4), (10, -4), (10, 0), (10, 4), (29, -4), (29, 0), (29, 4)), 1): b.ldur_q(v, r, o + d); b.vumin_b(10, 10, v); b.vumax_b(11, 11, v)
        b._v3(0x6E202C00, "uqsub.16b", 10, 10, 29); b._v3(0x6E200C00, "uqadd.16b", 11, 11, 29); b.ldr_q(9, 1, o); usdot(16 + k, 0, 20); usdot(16 + k, 9, 21); b.vumax_b(12, 9, 10); b.vumin_b(12, 12, 11); b.vuabd_16b(13, 9, 12); b.vcmtst_4s(13, 13, 13); b.vsub_4s(30, 30, 13)
        b.emit(0x2E20C000 | 26 << 16 | 9 << 5 | 14, "umull v14.8h, v9.8b, v26.8b"); b.emit(0x6E20C000 | 26 << 16 | 9 << 5 | 15, "umull2 v15.8h, v9.16b, v26.16b"); b.emit(0x2E201000 | 0 << 16 | 14 << 5 | 14, "uaddw v14.8h, v14.8h, v0.8b"); b.emit(0x6E201000 | 0 << 16 | 15 << 5 | 15, "uaddw2 v15.8h, v15.8h, v0.16b")
        b.vadd_8h(14, 14, 27); b.vadd_8h(15, 15, 28); b.emit(0x0F008400 | (16 - CALM_W) << 16 | 14 << 5 | 14, f"shrn v14.8b, v14.8h, #{CALM_W}"); b.emit(0x4F008400 | (16 - CALM_W) << 16 | 15 << 5 | 14, f"shrn2 v14.16b, v15.8h, #{CALM_W}"); b.str_q(14, 2, o); b.str_q(14, 3, o)
    b.add_imm(7, 7, 1, w=True); b.movz(0, 15, w=True); b.emit(0x6A00001F | 0 << 16 | 7 << 5, "tst w7, w0"); b.bcc("ne", "hf_cr")                    # 16 x 16 pixels: brighter or darker as a whole? The jitter cancels out in the sum, a soft shadow or a reflection that wanders does not
    addp = lambda d, n, m: b.emit(0x4EA0BC00 | m << 16 | n << 5 | d, f"addp v{d}.4s, v{n}.4s, v{m}.4s"); addp(16, 16, 17); addp(18, 18, 19); addp(16, 16, 18); b.sub_imm(0, 7, 1, w=True); b.lsr_imm(0, 0, 4, w=True); b.add_reg(0, 23, 0, lsl=4); b.ldr_q(17, 0, 0); b.emit(0x4F200400 | (32 - CALM_T) << 16 | 17 << 5 | 18, f"sshr v18.4s, v17.4s, #{CALM_T}"); b.vsub_4s(17, 17, 18); b.vadd_4s(17, 17, 16); b.str_q(17, 0, 0); b.vabs_4s(16, 17); b.vcmhi_4s(16, 16, 31); b.vorr(22, 22, 16); [b.veor(v, v, v) for v in range(16, 20)]; b.label("hf_cr")
    b.cmp_reg(7, 12, w=True); b.bcc("lo", "hf_cy")
    b.addv_4s(30, 30); b.fmov_w_s(0, 30); b.ldp_post(23, 24, 31, 16); b.umaxv_4s(22, 22); b.fmov_w_s(1, 22); b.cmp_imm(1, 0, w=True); b.movz(1, CALM_N, w=True); b.csel(0, 0, 1, 0, w=True); b.cmp_imm(0, CALM_N, w=True); b.bcc("lo", "p5_tile_done"); b.movz(0, SETTLE, w=True); b.strb_u(0, 5, 0); b.b("p5_tile_done"); b.align(16); b.label("hf_dith"); b.data(struct.pack("<16H", *[i * 11 & 15 for i in range(4) for _ in range(4)]), "rounding of four pixels"); b.label("hf_nc")


def emit_static_row(b, e):
    """w8 = y, w26, w28 = corner of the tile -> v20, v21: all ones where the first / second four of eight pixels are holes in this row, v28 = ST_HALF_SLACK"""
    st_ldr = e["st_ldr"]; b.lsr_imm(0, 28, 6, w=True); st_ldr(1, e["ST_TILES_X"], w=True); b.mul(0, 0, 1, w=True); b.lsr_imm(1, 26, 6, w=True); b.add_reg(0, 0, 1, w=True); st_ldr(1, e["ST_HALF_WAS"]); b.ldrb_reg(3, 1, 0); st_ldr(1, e["ST_HALF_NOW"]); b.ldrb_reg(0, 1, 0)
    b.lsr_imm(3, 3, 4, w=True); b.movz(1, 1, w=True); b.and_reg(3, 3, 1, w=True); b.sub_reg(3, 31, 3, w=True); b.mov(6, 0, w=True)                    # bit 4: nothing moved in the tile in the last frame either
    b.eor_reg(1, 0, 8, w=True); b.movz(2, 1, w=True); b.and_reg(1, 1, 2, w=True); b.lsr_imm(0, 0, 1, w=True); b.and_reg(0, 0, 2, w=True); b.eor_reg(2, 1, 0, w=True); b.and_reg(1, 1, 0, w=True); b.and_reg(2, 2, 0, w=True)
    b.sub_reg(1, 31, 1, w=True); b.sub_reg(2, 31, 2, w=True); b.dup_4s(20, 1); b.dup_4s(21, 2); st_ldr(0, e["ST_HALF_SLACK"], w=True); b.and_reg(0, 0, 3, w=True); b.dup_4s(28, 0)
    b.vext_16b(29, 20, 21, 12); b.vext_16b(30, 21, 20, 12); b.emit(0x4F00E400 | (NEAR_S >> 5) << 16 | (NEAR_S & 31) << 5 | 31, "movi v31.16b"); b.dup_4s(17, 3); b.vand(29, 29, 17); b.vand(30, 30, 17); b.vand(31, 31, 28)      # holes of the rows above and below, from column x - 1 on


def emit_static_next(b, r):
    """x(r) = the row above or below from column x - 1 on, v2..v4 = its colours. A pixel in the middle of a run sees nothing but guesses there, and a line one pixel high that the jitter moves
    to and fro would be cut off: its holes count with what they showed in the last frame, as far as that is close to the guess"""
    b.sub_reg(0, r, 20); b.add_reg(0, 24, 0); b.ldp_q(17, 18, 0, 0); b.add_imm(0, 0, 32); b.ldr_d(19, 0)
    for c, h, m in ((2, 17, 29), (3, 18, 30), (4, 19, 29)):
        b._v3(0x6E202C00, "uqsub.16b", 26, c, 31); b._v3(0x6E200C00, "uqadd.16b", 27, c, 31); b.vumax_b(h, h, 26); b.vumin_b(h, h, 27); b.vbit(c, h, m)


def emit_static_wide(b):
    """v5..v7 = pixels x-1 .. x+8 of the row -> v22, v23 | v24, v25: what the range of either hole must reach: a colour both pixels next to it have in common"""
    for (l, li), (r, ri), m, lo in (((5, 0), (6, 1), 20, 22), ((6, 0), (7, 1), 21, 24)):
        b.dup_4s_el(26, l, li); b.dup_4s_el(27, r, ri); b.vumax_b(lo, 26, 27); orn(b, lo, lo, m); b.vumin_b(lo + 1, 26, 27); b.vand(lo + 1, lo + 1, m)


def emit_static_range(b):
    for d, s, f in ((2, 22, b.vumin_b), (3, 23, b.vumax_b), (4, 24, b.vumin_b), (5, 25, b.vumax_b)): f(d, d, s)
    b.emit(0x4F00E400 | (SLACK_S >> 5) << 16 | (SLACK_S & 31) << 5 | 22, "movi v22.16b"); b.vand(22, 22, 28); b.vand(23, 22, 20); b.vand(24, 22, 21)
    for lo, hi, m in ((2, 3, 23), (4, 5, 24)): b._v3(0x6E202C00, "uqsub.16b", lo, lo, m); b._v3(0x6E200C00, "uqadd.16b", hi, hi, m)


def emit_static_keep(b):
    """v0, v1 = colours, v6, v7 = clamped history: a hole keeps its history"""
    b.vand(26, 20, 28); b.vand(27, 21, 28); b.vbit(0, 6, 26); b.vbit(1, 7, 27)


def emit_static_edge_range(b):
    """the same for a single pixel at the border of the picture: w9 = column in the tile, v1, v2 = range -> v6 = all ones for a hole"""
    b.vorr(6, 20, 20); b.emit(0x36000000 | 2 << 19 | 9, "tbz w9, #2, hf_e", ("b14", "hf_e")); b.vorr(6, 21, 21); b.label("hf_e")
    b.emit(0x4F00E400 | (SLACK_S >> 5) << 16 | (SLACK_S & 31) << 5 | 5, "movi v5.16b"); b.vand(5, 5, 28); b.vand(5, 5, 6); b._v3(0x6E202C00, "uqsub.16b", 1, 1, 5); b._v3(0x6E200C00, "uqadd.16b", 2, 2, 5); b.vand(6, 6, 28)
