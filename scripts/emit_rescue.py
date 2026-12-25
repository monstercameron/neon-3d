#!/usr/bin/env python3
"""
One core per worker, and a way out when another program takes it (AArch64 machine code, Oryon).

The kernel shares time out per program. The game is spread over 17 cores, so on any single one it weighs about 1/17 of a program that runs only there: a browser tab that is
busy for 100 ms leaves the worker on that core next to nothing, and 16 cores wait for its tile. With -j 17 core 0 is free. Whoever waits looks at the processor time of
those still at work; if it stands still, the worker is moved to core 0 and goes home after AWAY frames. The first one works on from there. Any further one only finishes its
job there and then sits out until it goes home, above 1440p no longer than OUT_MS, at most MAX_OUT at a time: two on one core would hold each other up.

Table, 64 bytes per thread: +0 u32 busy, +4 u32 kernel thread id, +8 u64 processor time seen last, +16 u32 frames until it goes home, +20 u32 sits out (line 0: a picture is being drawn), +32 u32 looks in a row at which it had not run,
+40 u64 counter, +48 u64 processor time, +56 u32 looks: what a watcher last saw of the main thread. In line 0: counter and looks of the main thread's own waiting for banners
"""
TAB, SPARE, ANY = 0x11303000, 0x11303600, 0x11303640     # SPARE u64 = thread on core 0 + 1, ANY u32 = somebody is away
AWAY, LOOK, MAX_OUT, LOOKS, OUT_MS = 6, 960, 5, 3, 20                                     # frames, 3 of them above 1440p; counter ticks of 1/19.2 us before the first look


def tab(b, r, tid=None):
    b.mov_imm64(r, TAB); b.add_reg(r, 19, r)
    if tid is not None: b.add_reg(r, r, tid, lsl=6)


def emit_busy(b, e, on, n=0):
    """In the worker loop, x28 = thread: its own cache line, x7 is free"""
    tab(b, 7, 28); b.str_u(28 if on else 31, 7, 0, w=True)
    if on: return
    b.label(f"so_lp{n}"); b.add_imm(0, 7, 20); b.ldar(1, 0, w=True); b.cbz(1, f"so_no{n}", w=True)            # sits out: futex(&out, FUTEX_WAIT_PRIVATE, 1)
    b.sub_imm(31, 31, 16); b.str_u(31, 31, 0); b.mov_imm32(1, OUT_MS * 1000000); b.mov_imm32(2, 500 * 1000000); e["st_ldr"](3, e["ST_NUM_TILES"], w=True); b.mov_imm32(4, 1200); b.cmp_reg(3, 4, w=True); b.csel(1, 1, 2, 8); b.str_u(1, 31, 8)
    b.movz(1, 128, w=True); b.movz(2, 1, w=True); b.add_imm(3, 31, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0); b.add_imm(31, 31, 16); b.add_imm(0, 0, 110); b.cbnz(0, f"so_lp{n}")
    b.add_imm(4, 7, 16); b.ldar(0, 4); b.lsr_imm(1, 0, 32); b.cbz(1, f"so_no{n}"); b.mov(5, 0); b.casal(0, 31, 4); b.cmp_reg(0, 5); b.bcc("ne", f"so_lp{n}")      # time is up: home, on its own
    b.mov(0, 28); home_mask(b); b.sub_imm(31, 31, 16); b.str_u(3, 31, 0); b.movz(0, 0); b.movz(1, 8); b.add_imm(2, 31, 0); b.movz(8, 122); b.svc(0); b.add_imm(31, 31, 16); b.label(f"so_no{n}")


def emit_watch_main(b, e):
    """Worker 1 or 12 waits inside a frame, w6 = how long: is it the main thread that got stuck?"""
    b.cmp_imm(28, 1, w=True); b.bcc("eq", "wm_me"); b.cmp_imm(28, 12, w=True); b.bcc("ne", "wm_no"); b.label("wm_me"); b.cmp_imm(6, e["WL_HOT"], w=True); b.bcc("lo", "wm_no"); b.bl("watch_main"); b.label("wm_no")


def emit(b, e):
    st_ldr, st_str = e["st_ldr"], e["st_str"]

    def clock():
        """x0 = processor time in ns of the thread in table line x14, needs 16 bytes at sp; flags: ne = failed"""
        b.ldr_u(1, 14, 4, w=True); b.movn(0, 0, w=True); b.eor_reg(0, 0, 1, w=True); b.lsl_imm(0, 0, 3, w=True); b.movz(1, 6, w=True); b.orr_reg(0, 0, 1, w=True)
        b.add_imm(1, 31, 0); b.movz(8, 113); b.svc(0); b.mov(2, 0); b.ldr_u(0, 31, 0); b.mov_imm64(1, 1000000000); b.mul(0, 0, 1); b.ldr_u(1, 31, 8); b.add_reg(0, 0, 1); b.cmp_imm(2, 0)

    def stood(no, line=14, looks=32):
        """x0 = clock now, x1 = clock at the last look, x12 = counter ticks between them. Goes on if the thread ran for less than 1/8 of the time, LOOKS times in a row: short visitors are none of our business"""
        b.sub_reg(0, 0, 1); b.movz(1, 6); b.mul(1, 12, 1); b.ldr_u(2, line, looks, w=True); b.add_imm(2, 2, 1, w=True); b.cmp_reg(0, 1); b.csel(2, 2, 31, 3, w=True); b.str_u(2, line, looks, w=True)
        b.cmp_imm(2, LOOKS, w=True); b.bcc("lo", no); b.str_u(31, line, looks, w=True)

    # rescue(x14 = table line, w15 = thread): to core 0. Changes x0..x3, x8
    b.label("rescue"); b.sub_imm(31, 31, 16)
    b.mov_imm64(1, SPARE); b.add_reg(1, 19, 1); b.movz(0, 0); st_ldr(2, e["ST_NTHREADS"], w=True); b.cmp_imm(2, 18, w=True); b.bcc("hs", "rs_out")
    b.add_imm(2, 15, 1); b.casal(0, 2, 1); b.cbz(0, "rs_go"); b.cmp_reg(0, 2); b.bcc("eq", "rs_ret")                                    # free: it works on from there
    b.cbnz(15, "rs_out", w=True); b.movz(2, 1); b.stlr(2, 1); tab(b, 2); b.add_reg(2, 2, 0, lsl=6); b.sub_imm(2, 2, 64); b.b("rs_flag")     # the main thread goes first, the worker there sits out
    b.label("rs_out"); b.cbz(15, "rs_go", w=True); b.mov(2, 14)
    tab(b, 1); b.movz(3, 0, w=True); b.movz(8, 17, w=True); b.label("rs_cnt"); b.add_imm(1, 1, 64); b.ldr_u(0, 1, 20, w=True); b.add_reg(3, 3, 0, w=True); b.sub_imm(8, 8, 1, w=True); b.cbnz(8, "rs_cnt", w=True)
    b.cmp_imm(3, MAX_OUT, w=True); b.bcc("hs", "rs_ret")
    b.label("rs_flag"); b.movz(3, 1, w=True); b.str_u(3, 2, 20, w=True)
    b.label("rs_go"); b.movz(0, AWAY, w=True); b.str_u(0, 14, 16, w=True); b.mov_imm64(1, ANY); b.add_reg(1, 19, 1); b.str_u(0, 1, 0, w=True)
    b.movz(3, 1); b.str_u(3, 31, 0); b.ldr_u(0, 14, 4, w=True); b.movz(1, 8); b.add_imm(2, 31, 0); b.movz(8, 122); b.svc(0)
    b.label("rs_ret"); b.add_imm(31, 31, 16); b.ret()

    # rescue_scan(w10 = looks so far in this wait, x12 = counter ticks since the last one). Keeps x4, x5, x6, x9..x12
    b.label("rescue_scan"); b.stp_pre(29, 30, 31, -32); tab(b, 14); b.movz(15, 1, w=True); st_ldr(16, e["ST_NTHREADS"], w=True); b.b("sc_1")
    b.label("sc_lp"); b.add_imm(14, 14, 64); b.ldr_u(0, 14, 0, w=True); b.cbz(0, "sc_nx", w=True); b.ldr_u(0, 14, 16, w=True); b.cbnz(0, "sc_nx", w=True)
    b.sub_imm(31, 31, 16); clock(); b.add_imm(31, 31, 16); b.bcc("ne", "sc_nx")
    b.ldr_u(1, 14, 8); b.str_u(0, 14, 8); b.cbnz(10, "sc_old", w=True); b.str_u(31, 14, 32, w=True); b.b("sc_nx"); b.label("sc_old"); stood("sc_nx"); b.bl("rescue")
    b.label("sc_nx"); b.add_imm(15, 15, 1, w=True); b.label("sc_1"); b.cmp_reg(15, 16, w=True); b.bcc("lo", "sc_lp")
    b.ldp_post(29, 30, 31, 32); b.ret()

    # watch_main: worker 1 or 12 (x28), inside a frame, without work. The main thread counts as stuck if it is neither waiting for us nor for the display and its clock stands still. Keeps w6
    b.label("watch_main"); b.stp_pre(29, 30, 31, -16); b.sub_imm(31, 31, 16); tab(b, 14); b.add_reg(17, 14, 28, lsl=6); b.mrs_cntvct(11); b.ldr_u(9, 17, 40); b.sub_reg(12, 11, 9)
    b.cmp_imm(6, e["WL_HOT"], w=True); b.bcc("eq", "wm_note"); b.mov_imm32(0, 2 * LOOK); b.cmp_reg(12, 0); b.bcc("lo", "wm_ret")
    b.ldr_u(0, 14, 16, w=True); b.cbnz(0, "wm_ret", w=True); b.ldr_u(0, 14, 20, w=True); b.cbz(0, "wm_ret", w=True)
    for f in ("ST_IDLE_SLEEP", "ST_MAIN_WAIT"): b.add_imm(1, 27, e[f]); b.ldar(0, 1, w=True); b.cbnz(0, "wm_ret", w=True)
    clock(); b.bcc("ne", "wm_ret"); b.ldr_u(1, 17, 48); b.str_u(0, 17, 48); b.str_u(11, 17, 40); stood("wm_ret", 17, 56)
    b.movz(15, 0, w=True); b.bl("rescue"); b.b("wm_ret")
    b.label("wm_note"); clock(); b.str_u(0, 17, 48); b.str_u(31, 17, 56, w=True); b.str_u(11, 17, 40)
    b.label("wm_ret"); b.add_imm(31, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()

    # rescue_poll: main thread, over and over while it waits for something else than a phase (the banners). Changes x0..x3, x8..x16
    b.label("rescue_poll"); b.stp_pre(29, 30, 31, -16); tab(b, 13); b.mrs_cntvct(11); b.ldr_u(9, 13, 40); b.sub_reg(12, 11, 9); b.cmp_imm(12, LOOK); b.bcc("lo", "rp_ret")
    b.str_u(11, 13, 40); b.ldr_u(10, 13, 56, w=True); b.movz(0, 1, w=True); b.mov_imm32(1, 8 * LOOK); b.cmp_reg(12, 1); b.csel(0, 0, 31, 3, w=True); b.str_u(0, 13, 56, w=True)
    b.cbz(0, "rp_ret", w=True); b.bl("rescue_scan")                                               # the last look is from another wait: start anew
    b.label("rp_ret"); b.ldp_post(29, 30, 31, 16); b.ret()

    # rescue_home: main thread, once per frame while somebody is away
    b.label("rescue_home"); b.sub_imm(31, 31, 16); tab(b, 14); b.movz(15, 0, w=True); st_ldr(16, e["ST_NTHREADS"], w=True); b.movz(17, 0, w=True)
    b.label("rh_lp"); b.ldr_u(0, 14, 16, w=True); b.cbz(0, "rh_nx", w=True); b.lsr_imm(1, 0, 1, w=True); st_ldr(2, e["ST_NUM_TILES"], w=True); b.mov_imm32(3, 1200); b.cmp_reg(2, 3, w=True); b.sub_imm(0, 0, 1, w=True); b.csel(0, 1, 0, 8, w=True); b.str_u(0, 14, 16, w=True); b.orr_reg(17, 17, 0, w=True); b.cbnz(0, "rh_nx", w=True)
    b.mov(0, 15); home_mask(b); b.str_u(3, 31, 0); b.ldr_u(0, 14, 4, w=True); b.movz(1, 8); b.add_imm(2, 31, 0); b.movz(8, 122); b.svc(0)
    b.cbz(15, "rh_in", w=True); b.ldr_u(0, 14, 20, w=True); b.cbz(0, "rh_in", w=True); b.add_imm(0, 14, 20); b.stlr(31, 0, w=True)
    b.movz(1, 129, w=True); b.movz(2, 1, w=True); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0)      # and wake it
    b.label("rh_in"); b.mov_imm64(1, SPARE); b.add_reg(1, 19, 1); b.ldr_u(0, 1, 0); b.add_imm(2, 15, 1); b.cmp_reg(0, 2); b.bcc("ne", "rh_nx"); b.stlr(31, 1)
    b.label("rh_nx"); b.add_imm(14, 14, 64); b.add_imm(15, 15, 1, w=True); b.cmp_reg(15, 16, w=True); b.bcc("lo", "rh_lp")
    b.mov_imm64(1, ANY); b.add_reg(1, 19, 1); b.str_u(17, 1, 0, w=True); b.add_imm(31, 31, 16); b.ret()


def home_mask(b):
    """x3 = mask of the one core of thread w0: tid + 6 on the fast cores, then 1..5; core 0 last, the kernel ties its interrupts and the temperature sensors to it. Changes x1, x2"""
    b.add_imm(1, 0, 6, w=True); b.sub_imm(2, 0, 11, w=True); b.cmp_imm(0, 12, w=True); b.csel(1, 1, 2, 3, w=True); b.cmp_imm(0, 17, w=True); b.csel(1, 1, 31, 3, w=True); b.movz(3, 1); b.lsl_reg(3, 3, 1)


def emit_drawing(b, on):
    """Main thread around render_frame: only then is it watched. Once the picture is out, whoever receives it may well run on the main thread's core. Changes x0, x1"""
    tab(b, 1); b.movz(0, int(on), w=True); b.add_imm(1, 1, 20); b.stlr(0, 1, w=True)
