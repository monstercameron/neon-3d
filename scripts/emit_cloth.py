#!/usr/bin/env python3
"""
NeDO cloth for NEON-3D: a learned optimiser (Neural Deformable Optimizer) that solves cloth, in AArch64 machine code.

The network and its physics come from dungeonflux (crates/df-battlefield/src/cloth_sim.wgsl, a compute shader). Per iteration:
  energy gradient (inertia, wind, stretch, bending) -> 9 features per vertex -> 9:96:96 encoder -> mean over the mesh neighbours
  -> 96:96 projection -> 96:384:96 block -> 96:96:3 direction, plus one pooled 96:96:3 head for the step length.
10 iterations at 60 Hz on a 16 x 24 grid are 394 million multiply-adds per banner and tick.

Two kernels for the matrix products, same weights, same data layout:
  SME   (Oryon X2)   FMOPA ZA.S, Zn.H, Zm.H: 32 vertices x 32 channels x 2 inputs per four instructions, summed in FP32.
                     The weight file already stores its half floats in the pairs this instruction wants, so nothing is repacked.
  NEON  (everything) FMLA .8H by element: 16 vertices x 12 channels, 24 accumulators.
All network data is laid out [channel][32 vertices] in FP16: one vector register per channel under SME, four under NEON,
and layer norm, activations and the neighbour mean are plain vertical vector code.
"""
import struct

OFF_CLOTH     = 0x5E900000     # 8 banners x 512 KiB
CL_STRIDE     = 0x80000
CL_MAX        = 8
OFF_CLOTH_NET = OFF_CLOTH + CL_MAX * CL_STRIDE            # 224 KiB of weights
OFF_CLOTH_CTL = OFF_CLOTH_NET + 0x40000                   # 4 KiB: count, clock, SME flag, draught

NX, NY = 16, 24
NV = NX * NY
ROW = NX * 4

# --- banner block: header, then f32 arrays [24][16] with one spare row on each side ---
_h = {}
def _fields(*names, at=0):
    for i, n in enumerate(names): _h[n] = at + 4 * i
_fields("v_start", "v_back", "flags", "iters", "ox", "oy", "oz", "cosy", "siny", "wall",                                   # placement
        "idx", "idy", "mu", "lam", "lm", "aidx", "aidy", "k_diag", "k_hor", "k_ver",                                       # stretch, bending
        "dt", "idt", "dt2", "idt2", "dampdt", "lift", "drag", "turb", "gain", "u0", "u1", "v0", "v1", "su", "hole_n", "sv")
_fields("t", "wx", "wy", "wz", "hole_w", "tether", "pad1", "pad2", "ls0", "ls1", "ls2", "pad3", "rms", "speed", "phase", "tick", at=0x100)      # state; phase = seconds since the second last tick, tick = ticks to run
HDR = _h
H_PIN = 0x200                   # f32 [3][16] rod positions
H_HOLES = 0x300                 # 16 x (u, v in the atlas, radius in metres, 0); su, sv = metres per atlas unit
CLOTH_OID = 0x100               # object id of banner 0: bit 8 tells the pixel shader that this is cloth
_A0, _AS = 0x440, 0x680
ARR = {n: _A0 + i * _AS for i, n in enumerate("px py pz qx qy qz vx vy vz ix iy iz ax ay az x y z gx gy gz hx hy hz ux uy uz nx ny nz m".split())}
# p = this tick, q = last tick, v = velocity, i = inertial target, a = acceleration, x = iterate, g = gradient, h = last gradient, u = last update, n = normal, m = mass
SC      = 0x10000               # network scratch
SC_FEAT = SC                    # [10][32] f16
SC_T0   = SC + 0x0800           # [96][32]
SC_T1   = SC + 0x2000           # [96][32]
SC_R    = SC + 0x3800           # [96][32]
SC_W    = SC + 0x5000           # [384][32]
SC_ZERO = SC + 0xB000           # [96][32] zeros
SC_POOL = SC + 0xC800           # f32 [96]
SC_DIR  = SC + 0xCA00           # f32 [3][24][16]
SC_ZIP  = SC + 0xE000           # [384][32] pairs
SC_H0   = SC + 0x18000          # [12][96][32]
SC_L0   = SC + 0x30000          # [12][96][32]
BLK     = 96 * 64

# --- weight file (words from its 32-byte header on): matrices [inputs / 2][outputs] pairs of f16, biases and the last layers f32 ---
NET = dict(W1=0, B1=480, W2=576, B2=5184, PW=5280, BP=9888, W3=9984, B3=28416, W4=28800, B4=47232, D1=47328, BD1=51936, D2=52032, BD2=52320, S1=52324, BS1=56932, S2=57028, BS2=57316)
NET_WORDS = 57320


class _M:                       # a * b, not computed yet: fuses into the next add or subtract
    __slots__ = ("a", "b")
    def __init__(s, a, b): s.a, s.b = a, b
    def f(s): k = s.a.k; r = k.new(); k.b.vfmul(r.r, s.a.r, s.b.r); return r
    def __add__(s, o): return (o + s) if isinstance(o, _V) else s.f()._acc(o, k_sub=False)
    def __sub__(s, o): return s.f()._acc(o, True) if isinstance(o, _M) else s.f() - o
    def __mul__(s, o): return s.f() * o
    def __neg__(s): return -s.f()


class _V:                       # one .4S register, freed when the last reference goes
    __slots__ = ("k", "r")
    def __init__(s, k, r): s.k, s.r = k, r
    def __del__(s): s.k.free.append(s.r); s.k.free.sort(reverse=True)
    def _acc(s, m, k_sub): (s.k.b.vfmls if k_sub else s.k.b.vfmla)(s.r, m.a.r, m.b.r); return s
    def _un(s, op): r = s.k.new(); op(r.r, s.r); return r
    def _bi(s, op, o):
        if isinstance(o, _M): o = o.f()
        r = s.k.new(); op(r.r, s.r, o.r); return r
    def copy(s): r = s.k.new(); s.k.b.vorr(r.r, s.r, s.r); return r
    def __add__(s, o): return s.copy()._acc(o, False) if isinstance(o, _M) else s._bi(s.k.b.vfadd, o)
    def __sub__(s, o): return s.copy()._acc(o, True) if isinstance(o, _M) else s._bi(s.k.b.vfsub, o)
    def __mul__(s, o): return _M(s, o.f() if isinstance(o, _M) else o)
    def __neg__(s): return s._un(s.k.b.vfneg)
    def __and__(s, o): return s._bi(s.k.b.vand, o)
    def f(s): return s


def _f(x): return x.f()


class Vec:
    """Straight-line .4S arithmetic written as expressions."""
    def __init__(s, b, reserve=()): s.b = b; s.free = sorted((r for r in range(32) if r not in reserve), reverse=True); s.peak = len(s.free)
    def new(s): assert s.free, "out of vector registers"; return _V(s, s.free.pop())
    def c(s, x): r = s.new(); s.b.mov_imm32(16, struct.unpack("<I", struct.pack("<f", x))[0]); s.b.dup_4s(r.r, 16); return r
    def ld(s, rn, off): r = s.new(); (s.b.ldr_q if off % 16 == 0 and off >= 0 else s.b.ldur_q)(r.r, rn, off); return r
    def st(s, v, rn, off): v = _f(v); s.b.str_q(v.r, rn, off)
    def par(s, rn, name): r = s.new(); s.b.ldr_s(r.r, rn, HDR[name]); s.b.dup_4s_s(r.r, r.r); return r
    def max(s, a, b_): return _f(a)._bi(s.b.vfmax, b_)
    def min(s, a, b_): return _f(a)._bi(s.b.vfmin, b_)
    def abs(s, a): return _f(a)._un(s.b.vfabs)
    def gt(s, a, b_): return _f(a)._bi(s.b.vfcmgt, b_)
    def sel(s, m, a, b_): r = m.copy(); s.b.vbsl(r.r, _f(a).r, _f(b_).r); return r          # m ? a : b
    def dot(s, a, b_): return a[0] * b_[0] + a[1] * b_[1] + a[2] * b_[2]
    def cross(s, a, b_): return [a[i] * b_[j] - a[j] * b_[i] for i, j in ((1, 2), (2, 0), (0, 1))]
    def rsqrt(s, a):                                                                          # two Newton steps: 23 bits
        a = _f(a); e = a._un(s.b.vfrsqrte)
        for _ in range(2): t = s.new(); q = _f(a * e); s.b.vfrsqrts(t.r, q.r, e.r); e = _f(e * t)
        return e
    def rcp(s, a):
        a = _f(a); e = a._un(s.b.vfrecpe)
        for _ in range(2): t = s.new(); s.b.vfrecps(t.r, a.r, e.r); e = _f(e * t)
        return e
    def poly(s, x, cs):                                                                       # Horner, highest first
        r = s.c(cs[0])
        for c in cs[1:]: r = s.c(c) + r * x
        return r
    def rint(s, a): r = s.new(); s.b.emit(0x4E218800 | (_f(a).r << 5) | r.r, "frintn .4s"); return r
    def exp2(s, t):                                                                           # 2^t for |t| < 126
        t = _f(t); n = s.rint(t); f = t - n; p = s.poly(f, (1.3333558e-3, 9.6181291e-3, 5.5504109e-2, 0.24022651, 0.69314718, 1.0))
        i = n._un(s.b.vfcvtzs); s.b.vshl_4s(i.r, i.r, 23); return p._bi(s.b.vadd_4s, i)
    def tanh(s, x):                                                                           # 1 - 2 / (1 + e^2x)
        t = s.min(s.max(_f(x) * s.c(2 * 1.44269504), s.c(-40.0)), s.c(40.0)); return s.c(1.0) - s.c(2.0) * s.rcp(s.exp2(t) + s.c(1.0))
    def sin(s, x):
        x = _f(x); n = s.rint(x * s.c(0.31830989)); r = x - n * s.c(3.14159265); i = n._un(s.b.vfcvtzs); s.b.vshl_4s(i.r, i.r, 31)
        q = _f(r * r); p = _f(s.poly(q, (2.60831e-6, -1.980746e-4, 8.3330256e-3, -0.16666657, 1.0)) * r); return p._bi(s.b.veor, i)


def cap(k, v): m = k.min(k.rsqrt(k.dot(v, v) + k.c(1e-12)) * k.c(V_CAP), k.c(1.0)); return [_f(c * m) for c in v]
def _coef_exp2():               # 2^f on [-1/2, 1/2], cubic, relative error 1e-4 (enough for half precision)
    return (0.05587, 0.24153, 0.69313, 0.99995)


def emit_cloth(b, is_n1x, sme=True):
    """Emits cloth_step(x0 = banner, x1 = weights, w2 = use SME) and what it needs."""
    if is_n1x: sme = False
    S = [0]
    def lab(p): S[0] += 1; return f"cl_{p}_{S[0]}"
    def h_dup(v, x):            # v.8h = constant
        b.movz(16, struct.unpack("<H", struct.pack("<e", x))[0], w=True); b.dup_8h(v, 16)
    def addr(rd, rn, off):      # rd = rn + off, off < 2^24
        lo, hi = off & 0xFFF, off >> 12
        if hi: b.add_imm(rd, rn, hi, shift12=1); rn = rd
        if lo or not hi: b.add_imm(rd, rn, lo)

    # ---------------------------------------------------------------- matrix product
    # out[c][v] = bias[c] + sum_k w[k/2][c].pair(k) in[k][v];  x0 = in, x1 = weights, w2 = inputs / 2, x3 = bias, x4 = out, w5 = outputs / 32
    if sme:
        _E = b.emit
        b.align(64); b.label("cloth_mm_sme")
        _E(0xD503477F, "smstart"); _E(0x2518E3E0, "ptrue p0.b")
        b.lsl_imm(6, 5, 7)                                                                    # weight row stride = outputs * 4
        b.label("cl_ms_blk")
        _E(0xC00800FF, "zero {za}")
        def ldz(z, rn, mul=0): _E(0x85804000 | ((mul & 7) << 10) | ((mul >> 3) << 16) | (rn << 5) | z, f"ldr z{z}, [x{rn}, #{mul}, mul vl]")
        def stz(z, rn, mul=0): _E(0xE5804000 | ((mul & 7) << 10) | ((mul >> 3) << 16) | (rn << 5) | z, f"str z{z}, [x{rn}, #{mul}, mul vl]")
        def fmopa(za, zn, zm, half=True): _E((0x81A00000 if half else 0x80800000) | (zm << 16) | (zn << 5) | za, f"fmopa za{za}.s, p0/m, p0/m, z{zn}.{'h' if half else 's'}, z{zm}.{'h' if half else 's'}")
        ldz(0, 3, 0); ldz(1, 3, 1); _E(0x25B9CE02, "fmov z2.s, #1.0")
        for za, z in ((0, 0), (1, 1), (2, 0), (3, 1)): fmopa(za, 2, z, half=False)            # start from the bias
        b.mov(7, 0); b.mov(8, 1); b.mov(9, 2, w=True)
        b.label("cl_ms_k")
        ldz(0, 7, 0); ldz(1, 7, 1); ldz(4, 8, 0); ldz(5, 8, 1)
        _E(0x05616002, "zip1 z2.h, z0.h, z1.h"); _E(0x05616403, "zip2 z3.h, z0.h, z1.h")     # vertices 0-15 and 16-31, inputs k and k+1 side by side
        fmopa(0, 2, 4); fmopa(1, 2, 5); fmopa(2, 3, 4); fmopa(3, 3, 5)
        b.add_imm(7, 7, 128); b.add_reg(8, 8, 6); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "cl_ms_k", w=True)
        for lo, hi in ((0, 2), (1, 3)):                                                       # columns of the tiles are channels
            b.movz(12, 0, w=True); lp = lab("ms_o"); b.label(lp)
            for i in range(4):
                _E(0xC0828000 | (lo << 7) | (i << 5) | (8 + i), f"mov z{8+i}.s, p0/m, za{lo}v.s[w12, {i}]"); _E(0xC0828000 | (hi << 7) | (i << 5) | (12 + i), f"mov z{12+i}.s, p0/m, za{hi}v.s[w12, {i}]")
            for i in range(8): _E(0x6588A000 | ((8 + i) << 5) | (8 + i), f"fcvt z{8+i}.h, p0/m, z{8+i}.s")
            for i in range(4): _E(0x05606800 | ((12 + i) << 16) | ((8 + i) << 5) | (8 + i), f"uzp1 z{8+i}.h, z{8+i}.h, z{12+i}.h"); stz(8 + i, 4, i)
            b.add_imm(4, 4, 256); b.add_imm(12, 12, 4, w=True); b.cmp_imm(12, 16, w=True); b.bcc("lo", lp)
        b.add_imm(3, 3, 128); b.add_imm(1, 1, 128); b.sub_imm(5, 5, 1, w=True); b.cbnz(5, "cl_ms_blk", w=True)
        _E(0xD503467F, "smstop"); b.ret()

    b.align(64); b.label("cloth_mm_neon")
    if is_n1x:
        # N1X X925 single-pass 32-vertex x 6-channel GEMM (24 accumulators v8..v31):
        # reads weight matrix ONCE instead of TWICE (2x less W3/W4 traffic), uses 64B sequential LDP Q / STP Q!
        b.lsl_imm(6, 5, 7); b.lsl_imm(5, 5, 5, w=True)                                        # x6 = row stride, w5 = outputs (96 or 384)
        b.label("cl_mn_blk")
        b.ldr_q(0, 3, 0); b.emit(0xFD400800 | (3 << 5) | 1, "ldr d1, [x3, #16]")              # 6x f32 biases
        b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 1)                                                 # v0.8h[0..5] = 6x f16 biases
        for c in range(6):
            r0 = 8 + 4 * c
            b.emit(0x4E000400 | ((c << 2 | 2) << 16) | r0, "dup .8h")
            b.vorr(r0 + 1, r0, r0); b.vorr(r0 + 2, r0, r0); b.vorr(r0 + 3, r0, r0)
        b.mov(7, 0); b.mov(8, 1); b.mov(9, 2, w=True)
        lp = lab("mn_k"); b.label(lp)
        b.ldr_q(0, 8, 0); b.emit(0xFD400800 | (8 << 5) | 1, "ldr d1, [x8, #16]")              # 6 channels x 2 k-weights (24B)
        b.ldp_q(4, 5, 7, 0); b.ldp_q(6, 7, 7, 32)                                             # in[k][0..31] (64B sequential)
        for c in range(6):
            for h in range(4): b.vfmla_el_8h(8 + 4 * c + h, 4 + h, c >> 2, (c & 3) * 2)
        b.ldp_q(4, 5, 7, 64); b.ldp_q(6, 7, 7, 96)                                            # in[k+1][0..31] (64B sequential)
        for c in range(6):
            for h in range(4): b.vfmla_el_8h(8 + 4 * c + h, 4 + h, c >> 2, (c & 3) * 2 + 1)
        b.add_imm(7, 7, 128); b.add_reg(8, 8, 6); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, lp, w=True)
        for c in range(6):
            b.stp_q(8 + 4 * c, 9 + 4 * c, 4, 64 * c)
            b.stp_q(10 + 4 * c, 11 + 4 * c, 4, 64 * c + 32)
        b.add_imm(4, 4, 384); b.add_imm(3, 3, 24); b.add_imm(1, 1, 24); b.sub_imm(5, 5, 6, w=True); b.cbnz(5, "cl_mn_blk", w=True)
        b.ret()
    else:
        b.lsl_imm(6, 5, 7); b.lsl_imm(5, 5, 5, w=True)                                        # x6 = row stride, w5 = outputs
        b.label("cl_mn_blk")
        for half in (0, 1):
            b.ldp_q(0, 1, 3, 0); b.ldr_q(2, 3, 32); b.vfcvtn_4h(0, 0); b.vfcvtn2_8h(0, 1); b.vfcvtn_4h(1, 2)
            for c in range(12): b.emit(0x4E000400 | (((c & 7) << 2 | 2) << 16) | ((c >> 3) << 5) | (8 + 2 * c), "dup .8h"); b.vorr(9 + 2 * c, 8 + 2 * c, 8 + 2 * c)
            b.add_imm(7, 0, 32 * half); b.mov(8, 1); b.mov(9, 2, w=True)
            lp = lab("mn_k"); b.label(lp)
            b.ldr_q(4, 7, 0); b.ldr_q(5, 7, 16); b.ldr_q(6, 7, 64); b.ldr_q(7, 7, 80); b.ldp_q(0, 1, 8, 0); b.ldr_q(2, 8, 32)
            for odd in (0, 1):
                for c in range(12):
                    for h in (0, 1): b.vfmla_el_8h(8 + 2 * c + h, 4 + 2 * odd + h, c >> 2, (c & 3) * 2 + odd)
            b.add_imm(7, 7, 128); b.add_reg(8, 8, 6); b.sub_imm(9, 9, 1, w=True); b.cbnz(9, lp, w=True)
            for c in range(12): b.stp_q(8 + 2 * c, 9 + 2 * c, 4, 64 * c + 32 * half)
        b.add_imm(4, 4, 768); b.add_imm(3, 3, 48); b.add_imm(1, 1, 48); b.sub_imm(5, 5, 12, w=True); b.cbnz(5, "cl_mn_blk", w=True)
        b.ret()

    # ---------------------------------------------------------------- activations, in place: x0 = data, w1 = channels.  x * sigmoid(x) or, as GELU, x * sigmoid(1.596 x + 0.0714 x^3)
    for name, gelu in (("cloth_silu", 0), ("cloth_gelu", 1)):
        b.align(32); b.label(name)
        c3, c2, c1, c0 = _coef_exp2()
        for v, x in ((24, -1.44269504), (25, 14.0), (26, -14.0), (27, c3), (28, c2), (29, c1), (30, c0), (31, 1.0), (23, 0.0713548 * -1.44269504), (22, 1.5957691 * -1.44269504)): h_dup(v, x)
        b.label(name + "_l")
        b.ldp_q(0, 1, 0, 0); b.ldp_q(2, 3, 0, 32)
        R = range(4); X, T, P = (lambda i: i), (lambda i: 4 + i), (lambda i: 8 + i)
        if gelu:
            for i in R: b.vfmul_8h(T(i), X(i), X(i))
            for i in R: b.vorr(P(i), 22, 22); b.vfmla_8h(P(i), T(i), 23)
            for i in R: b.vfmul_8h(T(i), X(i), P(i))
        else:
            for i in R: b.vfmul_8h(T(i), X(i), 24)
        for i in R: b.vfmin_8h(T(i), T(i), 25)
        for i in R: b.vfmax_8h(T(i), T(i), 26)
        for i in R: b.emit(0x4E798800 | (T(i) << 5) | (12 + i), "frintn .8h")
        for i in R: b.vfsub_8h(T(i), T(i), 12 + i); b.vfcvtzs_8h(12 + i, 12 + i)
        for i in R: b.vorr(P(i), 28, 28); b.vfmla_8h(P(i), T(i), 27); b.emit(0x4F1A5400 | ((12 + i) << 5) | (12 + i), "shl .8h, #10")
        for i in R: b.vorr(16 + i, 29, 29); b.vfmla_8h(16 + i, T(i), P(i))
        for i in R: b.vorr(P(i), 30, 30); b.vfmla_8h(P(i), T(i), 16 + i)
        for i in R: b.vadd_8h(P(i), P(i), 12 + i)
        for i in R: b.vfadd_8h(P(i), P(i), 31)
        for i in R: b.vfrecpe_8h(T(i), P(i))
        for i in R: b.vfrecps_8h(P(i), P(i), T(i))
        for i in R: b.vfmul_8h(T(i), T(i), P(i))
        for i in R: b.vfmul_8h(X(i), X(i), T(i))
        b.stp_q(0, 1, 0, 0); b.stp_q(2, 3, 0, 32); b.add_imm(0, 0, 64)
        b.sub_imm(1, 1, 1, w=True); b.cbnz(1, name + "_l", w=True); b.ret()

    # ---------------------------------------------------------------- layer norm over 96 channels: x0 = in, x1 = out; statistics in FP32
    b.align(32); b.label("cloth_ln")
    for v in range(16, 32): b.veor(v, v, v)                                                   # 16-23 sum, 24-31 sum of squares
    h_dup(4, 1.0); b.mov(2, 0); b.movz(3, 96, w=True)
    def fmlal(d, n, m): b.emit(0x4E20EC00 | (m << 16) | (n << 5) | d, "fmlal .4s")
    def fmlal2(d, n, m): b.emit(0x6E20CC00 | (m << 16) | (n << 5) | d, "fmlal2 .4s")
    b.label("cl_ln_a"); b.ldp_q(0, 1, 2, 0); b.ldp_q(2, 3, 2, 32)
    for i in range(4): fmlal(16 + 2 * i, i, 4); fmlal2(17 + 2 * i, i, 4); fmlal(24 + 2 * i, i, i); fmlal2(25 + 2 * i, i, i)
    b.add_imm(2, 2, 64); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "cl_ln_a", w=True)
    b.load_f32(0, 1.0 / 96.0, tmp_w=16); b.mov_imm32(16, struct.unpack("<I", struct.pack("<f", 1e-5))[0]); b.dup_4s(1, 16)
    for i in range(8):
        b.vfmul_el(16 + i, 16 + i, 0, 0); b.vfmul_el(24 + i, 24 + i, 0, 0); b.vfmls(24 + i, 16 + i, 16 + i); b.vfmax(24 + i, 24 + i, 1); b.vfadd(24 + i, 24 + i, 1)
        b.vfrsqrte(2, 24 + i); b.vfmul(3, 2, 2); b.vfrsqrts(3, 24 + i, 3); b.vfmul(24 + i, 2, 3)
    for i in range(4): b.vfcvtn_4h(4 + i, 16 + 2 * i); b.vfcvtn2_8h(4 + i, 17 + 2 * i); b.vfcvtn_4h(16 + i, 24 + 2 * i); b.vfcvtn2_8h(16 + i, 25 + 2 * i)
    b.movz(3, 96, w=True)
    b.label("cl_ln_b"); b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 3, 0, 32)
    for i in range(4): b.vfsub_8h(i, i, 4 + i)
    for i in range(4): b.vfmul_8h(i, i, 16 + i)
    b.stp_q_post(0, 1, 1, 32); b.stp_q_post(2, 3, 1, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "cl_ln_b", w=True); b.ret()

    # ---------------------------------------------------------------- x0 += x1, 96 channels
    b.label("cloth_add"); b.movz(3, 96, w=True); b.label("cl_add_l")
    b.ldp_q(0, 1, 0, 0); b.ldp_q(2, 3, 0, 32); b.ldp_q_post(4, 5, 1, 32); b.ldp_q_post(6, 7, 1, 32)
    for i in range(4): b.vfadd_8h(i, i, 4 + i)
    b.stp_q_post(0, 1, 0, 32); b.stp_q_post(2, 3, 0, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "cl_add_l", w=True); b.ret()

    # ---------------------------------------------------------------- one solver tick
    # x19 banner, x20 weights, x21 row pointer, x22 = x21 - 4, x23 = x21 + 4, x24 column byte, x25 row / block, x26 iteration, x28 use SME
    A = ARR
    def rows(r0, r1, body, masks=()):
        """body() per four vertices, x21 at (row, column), for rows r0..r1-1; x24 = byte offset of the column"""
        addr(21, 19, r0 * ROW); b.movz(25, r1 - r0, w=True); lr, lc = lab("r"), lab("c"); b.label(lr); b.movz(24, 0)
        b.label(lc); b.sub_imm(22, 21, 4); b.add_imm(23, 21, 4); body()
        b.add_imm(21, 21, 16); b.add_imm(24, 24, 16); b.cmp_imm(24, ROW); b.bcc("lo", lc)
        b.sub_imm(25, 25, 1, w=True); b.cbnz(25, lr, w=True)
    def P(k, arr, di=0, dj=0): return [k.ld({-1: 22, 0: 21, 1: 23}[di], A[arr + c] + dj * ROW) for c in "xyz"] if arr != "" else [k.ld({-1: 22, 0: 21, 1: 23}[di], A[c] + dj * ROW) for c in "xyz"]
    def add_to(k, arr, vec, di=0, dj=0, neg=False):
        rn = {-1: 22, 0: 21, 1: 23}[di]
        for c, v in zip("xyz", vec):
            t = k.ld(rn, A[arr + c] + dj * ROW); t = t - v if neg else t + v; stu(t, rn, A[arr + c] + dj * ROW)
    def stu(v, rn, off): b.str_q(v.r, rn, off)                                               # x22/x23 are unaligned, the scaled form does not mind
    def mask(k, name): r = k.new(); b.adr(9, name); b.ldr_q_reg(r.r, 9, 24); return r

    b.align(16)
    b.label("cl_mask_15"); b.data(struct.pack("<16I", *[0xFFFFFFFF] * 15, 0), "columns 0..14")
    b.label("cl_mask_mid"); b.data(struct.pack("<16I", 0, *[0xFFFFFFFF] * 14, 0), "columns 1..14")
    b.label("cl_cnt")                                                                         # 1 / neighbours (self included): top, inner, bottom row
    for first, mid, last in ((3, 5, 4), (5, 7, 5), (4, 5, 3)): b.data(struct.pack("<16e", 1 / first, *[1 / mid] * 14, 1 / last), "1/n")

    b.align(64); b.label("cloth_step")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(19, 20, 31, -16); b.stp_pre(21, 22, 31, -16); b.stp_pre(23, 24, 31, -16); b.stp_pre(25, 26, 31, -16); b.stp_pre(27, 28, 31, -16)
    b.mov(19, 0); b.mov(20, 1); b.mov(28, 2, w=True)
    k = Vec(b)
    # normals from both triangles of every cell
    z = k.c(0.0)
    def clr(names):
        for n in names: addr(9, 19, A[n]); b.movz(10, NY, w=True); l = lab("z"); b.label(l); b.stp_q_post(z.r, z.r, 9, 32); b.stp_q_post(z.r, z.r, 9, 32); b.sub_imm(10, 10, 1, w=True); b.cbnz(10, l, w=True)
    clr(("nx", "ny", "nz")); del z
    def nrm():
        m = mask(k, "cl_mask_15")
        for tri in (0, 1):
            o, u, v = (P(k, "p", 1, 1), P(k, "p", 1, 0), P(k, "p", 0, 1)) if tri else (P(k, "p"), P(k, "p", 0, 1), P(k, "p", 1, 0))
            n = [_f(c) & m for c in k.cross([a - c for a, c in zip(u, o)], [a - c for a, c in zip(v, o)])]; del o, u, v
            for d in (((1, 1), (1, 0), (0, 1)) if tri else ((0, 0), (0, 1), (1, 0))): add_to(k, "n", n, *d)
    rows(0, NY - 1, nrm)
    # air: gusts and eddies running down the draught, pressure along the cloth normal, a little skin drag; then the inertial target and the first guess
    b.ldr_s(0, 19, HDR["t"]); b.ldr_s(1, 19, HDR["dt"]); b.fadd(0, 0, 1); b.str_s(0, 19, HDR["t"])
    def air():
        p = P(k, "p"); wx, wz = k.par(19, "wx"), k.par(19, "wz"); s2 = wx * wx + wz * wz; inv = k.rsqrt(_f(s2) + k.c(1e-10));
        ax, az = _f(wx * inv), _f(wz * inv); d = p[0] * ax + p[2] * az; q = p[2] * ax - p[0] * az; t = k.par(19, "t"); del wx, wz
        sw = k.sin(t * k.c(1.65) - d * k.c(1.35) + p[1] * k.c(1.3)); ph = t * k.c(3.6) - d * k.c(2.5) + p[1] * k.c(4.1) + q * k.c(1.5); del d, q, t, p
        ed = k.sin(ph); co = k.sin(ph + k.c(1.57079633)); del ph
        speed = k.rcp(inv); amp = _f(speed * k.par(19, "turb")); del inv, speed
        gu = k.c(1.0) + _f(sw * k.c(0.55) + ed * k.c(0.24)) * k.par(19, "turb"); tr = _f(sw * k.c(0.29) + ed * k.c(0.22)) * amp; tr = _f(tr); del sw, ed
        gain = k.par(19, "gain")
        fx = _f(_f(k.par(19, "wx") * gu - az * tr) * gain); fz = _f(_f(k.par(19, "wz") * gu + ax * tr) * gain); fy = _f(_f(_f(co * k.c(0.16)) * amp) * gain); del co, amp, gu, tr, ax, az, gain
        fx = fx - k.ld(21, A["vx"]); fy = fy - k.ld(21, A["vy"]); fz = fz - k.ld(21, A["vz"])
        n = P(k, "n"); i = k.rsqrt(k.dot(n, n) + k.c(1e-18)); n = [_f(c * i) for c in n]; del i
        un = _f(fx * n[0] + fy * n[1] + fz * n[2]); pr = _f(_f(un * (k.abs(un) * k.c(0.5) + k.c(0.8))) * k.par(19, "lift")); del un
        dr = k.par(19, "drag"); a = [_f(c * pr + f_ * dr) for c, f_ in zip(n, (fx, fy, fz))]; del fx, fy, fz, n, pr, dr
        a[1] = a[1] - k.c(9.81)
        dd = k.par(19, "dampdt")
        for c, ac in zip("xyz", a):
            p = k.ld(21, A["p" + c]); i = p + k.ld(21, A["v" + c]) * dd; g = p - k.ld(21, A["i" + c]); k.st(ac, 21, A["a" + c]); k.st(i, 21, A["i" + c]); k.st(i + g, 21, A[c])   # first guess: the correction of the last tick
    rows(0, NY, air)
    addr(9, 19, H_PIN)                                                                        # the rod holds the first row
    for c in "xyz":
        b.ldp_q_post(0, 1, 9, 32); b.ldp_q_post(2, 3, 9, 32)
        for dst in (c, "i" + c): addr(10, 19, A[dst]); b.stp_q(0, 1, 10, 0); b.stp_q(2, 3, 10, 32)
    z = k.c(0.0); clr([a + c for a in "hu" for c in "xyz"]); del z
    ls = k.ld(19, HDR["ls0"]); ls = ls + (k.c(-7.6) - ls) * k.c(0.45); b.str_q(ls.r, 19, HDR["ls0"]); del ls
    b.ldr_u(26, 19, HDR["iters"], w=True)

    b.label("cl_iter")
    # --- energy gradient
    def inert():
        m = k.ld(21, A["m"]); h2 = k.par(19, "idt2")
        for c in "xyz": k.st(_f((k.ld(21, A[c]) - k.ld(21, A["i" + c])) * h2 - k.ld(21, A["a" + c])) * m, 21, A["g" + c])
    rows(0, NY, inert)
    def stretch():                                                                            # Neo-Hookean, F = edges / rest lengths
        for tri in (0, 1):
            m = mask(k, "cl_mask_15"); iu, iv = k.par(19, "idx") & m, k.par(19, "idy") & m; del m
            if tri: e = P(k, "", 1, 1); d = P(k, "", 0, 1); f0 = [_f((x - y) * iu) for x, y in zip(e, d)]; del d; c = P(k, "", 1, 0); f1 = [_f((x - y) * iv) for x, y in zip(e, c)]; del e, c
            else:   e = P(k, ""); d = P(k, "", 1, 0); f0 = [_f((x - y) * iu) for x, y in zip(d, e)]; del d; c = P(k, "", 0, 1); f1 = [_f((x - y) * iv) for x, y in zip(c, e)]; del e, c
            del iu, iv
            n = [_f(c) for c in k.cross(f0, f1)]; dv = k.par(19, "lam") - k.par(19, "lm") * k.rsqrt(k.max(k.dot(n, n), k.c(1e-20))); mu = k.par(19, "mu")
            s0 = k.par(19, "aidx"); p0 = [_f(_f(a * mu + _f(c) * dv) * s0) for a, c in zip(f0, k.cross(f1, n))]; del s0
            s1 = k.par(19, "aidy"); p1 = [_f(_f(a * mu + _f(c) * dv) * s1) for a, c in zip(f1, k.cross(n, f0))]; del s1, mu, dv, n, f0, f1
            add_to(k, "g", p0, *((0, 1) if tri else (1, 0)), neg=bool(tri)); add_to(k, "g", p1, *((1, 0) if tri else (0, 1)), neg=bool(tri))
            add_to(k, "g", [x + y for x, y in zip(p0, p1)], *((1, 1) if tri else (0, 0)), neg=not tri); del p0, p1
    rows(0, NY - 1, stretch)
    def hinge(h0, h1, h2, h3, coef, msk):                                                     # bending: angle between the two triangles over an edge h2-h3
        def body():
            x2, x3 = P(k, "", *h2), P(k, "", *h3); e = [a - c for a, c in zip(x3, x2)]; ee = _f(k.dot(e, e) + k.c(1e-20)); il = k.rsqrt(ee); r = k.rcp(ee); del ee
            x0 = P(k, "", *h0); a = [p - q for p, q in zip(x2, x0)]; bb = [p - q for p, q in zip(x3, x0)]; del x0
            A1 = [_f(c) for c in k.cross(a, bb)]; del bb; u0 = _f(-_f(k.dot(a, e)) * r); del a
            x1 = P(k, "", *h1); c_ = [p - q for p, q in zip(x3, x1)]; d = [p - q for p, q in zip(x2, x1)]; del x1, x2, x3
            A2 = [_f(c) for c in k.cross(c_, d)]; del c_; u1 = _f(-_f(k.dot(d, e)) * r); del d, r
            al = k.rsqrt(k.dot(A1, A1) + k.c(1e-20)); bl = k.rsqrt(k.dot(A2, A2) + k.c(1e-20)); n1 = [_f(c * al) for c in A1]; del A1; n2 = [_f(c * bl) for c in A2]; del A2
            co = _f(k.dot(n1, n2)); si = _f(_f(k.dot(e, k_f(k.cross(n1, n2)))) * il); elen = k.rcp(il); del e, il
            # angle = 2 atan2(sin, 1 + cos), octant folded
            y = k.abs(si); x = k.max(co + k.c(1.0), k.c(1e-6)); del co; big = k.gt(y, x); t = _f(k.min(y, x) * k.rcp(k.max(y, x))); del x, y
            q = _f(t * t); at = _f(k.poly(q, (0.0208351, -0.085133, 0.180141, -0.3302995, 0.999866)) * t); del q, t
            at = k.sel(big, k.c(1.57079633) - at, at); del big; b.mov_imm32(16, 0x80000000); sg = k.new(); b.dup_4s(sg.r, 16); at = at._bi(b.vorr, si & sg); del sg, si
            s = _f(_f(at * k.par(19, coef)) * elen) & mask(k, msk); del at, elen
            w0 = _f(s * al); w1 = _f(s * bl); del s, al, bl
            g0 = [_f(c * w0) for c in n1]; g1 = [_f(c * w1) for c in n2]; del n1, n2, w0, w1
            add_to(k, "g", g0, *h0, neg=True); add_to(k, "g", g1, *h1, neg=True)
            t3 = [x * u0 + y * u1 for x, y in zip(g0, g1)]; add_to(k, "g", t3, *h3); add_to(k, "g", [x + y - t for x, y, t in zip(g0, g1, t3)], *h2)
        return body
    k_f = lambda l: [_f(c) for c in l]
    rows(0, NY - 1, hinge((0, 0), (1, 1), (1, 0), (0, 1), "k_diag", "cl_mask_15"))
    rows(1, NY - 1, hinge((1, -1), (0, 1), (0, 0), (1, 0), "k_hor", "cl_mask_15"))
    rows(0, NY - 1, hinge((1, 0), (-1, 1), (0, 1), (0, 0), "k_ver", "cl_mask_mid"))
    z = k.c(0.0)
    for c in "xyz": addr(9, 19, A["g" + c]); b.stp_q(z.r, z.r, 9, 0); b.stp_q(z.r, z.r, 9, 32)
    s = z.copy(); del z                                                                       # root mean square of the free rows scales the features
    def sq():
        for c in "xyz": g = k.ld(21, A["g" + c]); b.vfmla(s.r, g.r, g.r)
    rows(1, NY, sq)
    b.vfaddp_4s(s.r, s.r, s.r); b.faddp_2s(s.r, s.r); b.dup_4s_s(s.r, s.r); s = k.max(s * k.c(1.0 / (3 * (NV - NX))), k.c(1e-30)); ir = k.rsqrt(s); rms = _f(s * ir); b.str_s(rms.r, 19, HDR["rms"]); del s, rms
    ls = k.ld(19, HDR["ls0"]); ie = k.exp2(ls * k.c(-1.44269504)); del ls
    ie = _f(ie * k.c(0.1)); ir = _f(ir * k.c(0.1)); addr(9, 19, 0x1C0); b.str_q(ir.r, 9, 0); b.str_q(ir.r, 9, 16)      # nine feature scales: 1 / rms, 1 / rms, e^-scale per axis
    b.add_imm(9, 9, 24); b.emit(0x3C800000 | (9 << 5) | ie.r, "stur q"); del ie, ir
    # --- encoder, two grid rows at a time
    addr(21, 19, 0); addr(27, 19, SC_FEAT); b.movz(25, 0, w=True)
    b.label("cl_enc")
    addr(13, 21, A["gx"]); addr(14, 19, 0x1C0); b.mov(15, 27); b.movz(10, 9, w=True); b.label("cl_ft_c")   # 10 tanh(value x scale / 10): gradient, last gradient, last update
    c1, c2, c10 = k.c(1.0), k.c(2.0), k.c(10.0); sc = k.new(); b.ldr_s(sc.r, 14, 0); b.dup_4s_s(sc.r, sc.r); b.add_imm(14, 14, 4); b.movz(11, 4, w=True); b.label("cl_ft_q")
    lo, hi = (_f(k.tanh(k.ld(13, o) * sc) * c10) for o in (0, 16)); b.vfcvtn_4h(lo.r, lo.r); b.vfcvtn2_8h(lo.r, hi.r); b.str_q(lo.r, 15, 0); del lo, hi
    b.add_imm(13, 13, 32); b.add_imm(15, 15, 16); b.sub_imm(11, 11, 1, w=True); b.cbnz(11, "cl_ft_q", w=True); del sc, c1, c2, c10
    addr(13, 13, _AS - 128); b.sub_imm(10, 10, 1, w=True); b.cbnz(10, "cl_ft_c", w=True)
    def mm(i, w, k2, out32, bias, o):
        """o = i @ w + bias; i, o = (register, offset)"""
        addr(0, *i); addr(1, 20, NET[w] * 4); b.movz(2, k2, w=True); addr(3, 20, NET[bias] * 4); addr(4, *o); b.movz(5, out32, w=True)
        if sme: a, e = lab("mm"), lab("mm"); b.cbz(28, a, w=True); b.bl("cloth_mm_sme"); b.b(e); b.label(a); b.bl("cloth_mm_neon"); b.label(e)
        else: b.bl("cloth_mm_neon")
    def act(f, p, ch): addr(0, *p); b.movz(1, ch, w=True); b.bl(f)
    def blkptr(rd, off): b.movz(9, BLK, w=True); b.mul(9, 9, 25); addr(rd, 19, off); b.add_reg(rd, rd, 9)
    mm((19, SC_FEAT), "W1", 5, 3, "B1", (19, SC_T0)); act("cloth_silu", (19, SC_T0), 96)
    blkptr(27, SC_H0); mm((19, SC_T0), "W2", 48, 3, "B2", (27, 0))
    b.mov(0, 27); addr(1, 27, SC_L0 - SC_H0); b.bl("cloth_ln"); addr(27, 19, SC_FEAT)
    b.add_imm(21, 21, 2 * ROW); b.add_imm(25, 25, 1, w=True); b.cmp_imm(25, NY // 2, w=True); b.bcc("lo", "cl_enc")
    # --- graph block and heads
    z = k.c(0.0); addr(9, 19, SC_POOL); [b.stp_q(z.r, z.r, 9, 32 * i) for i in range(12)]; del z
    b.movz(25, 0, w=True)
    b.label("cl_blk")
    blkptr(10, SC_L0); addr(11, 19, SC_ZERO); addr(12, 10, 0); b.sub_imm(12, 10, 1, shift12=1); b.sub_imm(12, 12, BLK - 0x1000 - 32)   # x12 = row above (second row of the block before)
    b.cmp_imm(25, 0, w=True); b.csel(12, 11, 12, 0); addr(13, 10, BLK); b.cmp_imm(25, NY // 2 - 1, w=True); b.csel(13, 11, 13, 0)
    b.adr(9, "cl_cnt"); b.add_imm(14, 9, 32); b.add_imm(15, 9, 64); b.cmp_imm(25, 0, w=True); b.csel(14, 9, 14, 0); b.add_imm(9, 9, 32); b.cmp_imm(25, NY // 2 - 1, w=True); b.csel(15, 15, 9, 0)
    b.ldp_q(28, 29, 14, 0); b.ldp_q(30, 31, 15, 0); b.veor(27, 27, 27); addr(11, 19, SC_T0); b.movz(14, 96, w=True)
    b.label("cl_mean")
    b.ldp_q_post(0, 1, 10, 32); b.ldp_q_post(2, 3, 10, 32); b.ldp_q(4, 5, 12, 0); b.ldp_q(6, 7, 13, 0); b.add_imm(12, 12, 64); b.add_imm(13, 13, 64)
    for se, up, dn, cn, o in ((0, 4, 2, 28, 16), (2, 0, 6, 30, 18)):                         # self + up + down + right of (self + up) + left of (self + down)
        b.vfadd_8h(20, se, up); b.vfadd_8h(21, se + 1, up + 1); b.vfadd_8h(22, se, dn); b.vfadd_8h(23, se + 1, dn + 1)
        b.vext_16b(24, 20, 21, 2); b.vext_16b(25, 21, 27, 2); b.vext_16b(26, 27, 22, 14); b.vext_16b(23, 22, 23, 14)
        b.vfadd_8h(20, 20, dn); b.vfadd_8h(21, 21, dn + 1); b.vfadd_8h(24, 24, 26); b.vfadd_8h(25, 25, 23); b.vfadd_8h(20, 20, 24); b.vfadd_8h(21, 21, 25)
        b.vfmul_8h(o, 20, cn); b.vfmul_8h(o + 1, 21, cn + 1)
    b.stp_q_post(16, 17, 11, 32); b.stp_q_post(18, 19, 11, 32); b.sub_imm(14, 14, 1, w=True); b.cbnz(14, "cl_mean", w=True)
    mm((19, SC_T0), "PW", 48, 3, "BP", (19, SC_R)); addr(0, 19, SC_R); blkptr(1, SC_H0); b.bl("cloth_add")
    addr(0, 19, SC_R); addr(1, 19, SC_T0); b.bl("cloth_ln")
    mm((19, SC_T0), "W3", 48, 12, "B3", (19, SC_W)); act("cloth_gelu", (19, SC_W), 384)
    mm((19, SC_W), "W4", 192, 3, "B4", (19, SC_T1)); addr(0, 19, SC_T1); addr(1, 19, SC_R); b.bl("cloth_add")
    addr(0, 19, SC_T1); addr(1, 19, SC_T0); b.bl("cloth_ln")
    addr(0, 19, SC_T0); addr(1, 19, SC_POOL); h_dup(4, 1.0); b.movz(2, 24, w=True); b.label("cl_pool")
    for c in range(4):
        b.ldp_q_post(0, 1, 0, 32); b.ldp_q_post(2, 3, 0, 32); d = 16 + c; b.veor(d, d, d)
        for i in range(4): fmlal(d, i, 4); fmlal2(d, i, 4)
    b.vfaddp_4s(16, 16, 17); b.vfaddp_4s(18, 18, 19); b.vfaddp_4s(16, 16, 18); b.ldr_q(0, 1, 0); b.vfadd(0, 0, 16); b.str_q(0, 1, 0); b.add_imm(1, 1, 16); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "cl_pool", w=True)
    mm((19, SC_T0), "D1", 48, 3, "BD1", (19, SC_T1)); act("cloth_silu", (19, SC_T1), 96)
    def head(off_dst, w, bias, verts):                                                        # last layer in FP32: 3 x 96, four vertices a register
        nq = verts // 4
        addr(2, 20, NET[w] * 4); addr(3, 20, NET[bias] * 4); b.ldr_q(0, 3, 0)
        for d in range(3):
            for q in range(nq): b.dup_4s_el(16 + d * 4 + q, 0, d)
        b.movz(4, 24, w=True); l = lab("hd"); b.label(l); b.ldr_q(0, 2, 0); addr(5, 2, 384); b.ldr_q(1, 5, 0); addr(5, 2, 768); b.ldr_q(2, 5, 0); b.add_imm(2, 2, 16)
        for c in range(4):
            b.ldr_q(4, 1, 0); b.vfcvtl2_4s(5, 4); b.vfcvtl_4s(4, 4)
            if nq > 2: b.ldr_q(6, 1, 16); b.vfcvtl2_4s(7, 6); b.vfcvtl_4s(6, 6)
            for d in range(3):
                for q in range(nq): b.vfmla_el(16 + d * 4 + q, 4 + q, d, c)
            b.add_imm(1, 1, 64)
        b.sub_imm(4, 4, 1, w=True); b.cbnz(4, l, w=True)
    for half in (0, 1):
        addr(1, 19, SC_T1 + 32 * half); head(0, "D2", "BD2", 16)
        addr(5, 19, SC_DIR + half * ROW); b.add_reg(5, 5, 25, lsl=7)
        for d in range(3): addr(6, 5, d * NV * 4); b.stp_q(16 + 4 * d, 17 + 4 * d, 6, 0); b.stp_q(18 + 4 * d, 19 + 4 * d, 6, 32)
    addr(5, 19, SC_DIR); b.add_reg(5, 5, 25, lsl=7); b.movz(4, 3, w=True); b.label("cl_dt_d"); b.movz(3, 8, w=True); b.label("cl_dt_q"); v = _f(k.tanh(k.ld(5, 0))); k.st(v, 5, 0); del v
    b.add_imm(5, 5, 16); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "cl_dt_q", w=True); addr(5, 5, NV * 4 - 128); b.sub_imm(4, 4, 1, w=True); b.cbnz(4, "cl_dt_d", w=True)
    b.add_imm(25, 25, 1, w=True); b.cmp_imm(25, NY // 2, w=True); b.bcc("lo", "cl_blk")
    # --- step length per axis, from the pooled features (the same kernel, one value in all lanes)
    addr(0, 19, SC_POOL); addr(1, 19, SC_T0); b.load_f32(4, 1.0 / NV, tmp_w=16); b.movz(2, 24, w=True); b.label("cl_spl"); b.ldr_q(0, 0, 0); b.add_imm(0, 0, 16); b.vfmul_el(0, 0, 4, 0); b.vfcvtn_4h(0, 0)
    for c in range(4): b.emit(0x4E000400 | ((c << 2 | 2) << 16) | (1), "dup .8h"); b.stp_q(1, 1, 1, 0); b.stp_q(1, 1, 1, 32); b.add_imm(1, 1, 64)
    b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "cl_spl", w=True)
    mm((19, SC_T0), "S1", 48, 3, "BS1", (19, SC_T1)); act("cloth_silu", (19, SC_T1), 96); addr(1, 19, SC_T1); head(0, "S2", "BS2", 8)
    b.vzip1_4s(16, 16, 20); b.ins_s(16, 2, 24); b.ins_s(16, 3, 24)
    kk = Vec(b, reserve=(16,)); v = _V(kk, 16); c = kk.tanh(v * kk.c(0.5)) * kk.c(2.0) - kk.c(1.0); l = kk.min(kk.max(kk.ld(19, HDR["ls0"]) + c, kk.c(-14.0)), kk.c(-5.4)); kk.st(l, 19, HDR["ls0"]); e = kk.exp2(l * kk.c(1.44269504)); kk.st(e, 19, 0x1F0); del v, c, l, e
    # --- move, at most 8 mm per iteration, never further from the rod than the threads reach, never through the wall
    def move():
        u = []
        for i in range(3): e = k.new(); b.ldr_s(e.r, 19, 0x1F0 + 4 * i); b.dup_4s_s(e.r, e.r); addr(9, 21, SC_DIR + i * NV * 4); u.append(_f(e * k.ld(9, 0))); del e
        lim = k.min(k.rsqrt(k.dot(u, u) + k.c(1e-20)) * k.c(0.008), k.c(1.0))
        u = [_f(c * lim) for c in u]; del lim; q = [k.ld(21, A[c]) + d for c, d in zip("xyz", u)]
        b.add_imm(10, 19, H_PIN); b.add_reg(10, 10, 24); r = [k.ld(10, ROW * i) for i in range(3)]; e = [a - c for a, c in zip(q, r)]; del q
        b.movz(9, NY, w=True); b.sub_reg(9, 9, 25, w=True); m = k.new(); b.dup_4s(m.r, 9); b.vscvtf_4s(m.r, m.r); m = k.min(k.rsqrt(k.dot(e, e) + k.c(1e-12)) * _f(m * k.par(19, "tether")), k.c(1.0)); q = [a + c * m for a, c in zip(r, e)]; del e, r, m
        for i, c in enumerate("xyz"):
            d, x = u[i], q[i]
            if c == "z": x = k.max(x, k.par(19, "wall"))
            k.st(x, 21, A[c]); k.st(d, 21, A["u" + c]); k.st(k.ld(21, A["g" + c]), 21, A["h" + c])
    rows(1, NY, move)
    b.sub_imm(26, 26, 1, w=True); b.cbnz(26, "cl_iter", w=True)
    # --- commit
    top = k.c(0.0)
    def commit():
        idt = k.par(19, "idt"); s = []
        for c in "xyz": x, p = k.ld(21, A[c]), k.ld(21, A["p" + c]); s.append(_f((x - p) * idt)); k.st(p, 21, A["q" + c]); k.st(x, 21, A["p" + c])
        s = cap(k, s); [k.st(v, 21, A["v" + c]) for c, v in zip("xyz", s)]; s = _f(k.dot(s, s))
        b.vfmax(top.r, top.r, s.r)
    rows(0, NY, commit)
    b.fmaxv_4s(top.r, top.r); b.str_s(top.r, 19, HDR["speed"]); del top
    assert len(k.free) == 32
    b.ldp_post(27, 28, 31, 16); b.ldp_post(25, 26, 31, 16); b.ldp_post(23, 24, 31, 16); b.ldp_post(21, 22, 31, 16); b.ldp_post(19, 20, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()


# ======================================================================================================================
# Engine side: loading, background ticks, mesh, impulses
# ======================================================================================================================
FNX, FNY = 2 * NX - 1, 2 * NY - 1                         # drawn grid: one step of cubic B-spline subdivision, 31 x 47
LAYER = FNX * FNY + 1                                     # vertices of one side; the spare one takes the tail of the last four-wide store
FOLD_SHADE = 2.0
ITER_CALM, ITER_FULL = 6, 10    # solver iterations a tick: hanging quietly (nothing faster than 1 m/s) and otherwise; 6 moves as smoothly as 10, 4 comes apart
V_CAP = 5.0                     # m/s: ticks are 60 a second and the network straightens out 8 cm in one; at 8 m/s a blast under the hem ties the cloth in knots, 6 still recovers
CLOTH_EID = 0xFFFFFFFE                                    # OFF_VERT_EID tag: position and normal are world space, moving
OFF_CLOTH_PREV = 0x5ED80000                               # last frame's positions, float[4] per cloth vertex
CLOTH_PHASE = 12
CHUNK_MAGIC = 0x48544C43                                  # "CLTH", at the file offset in word 3 of the .ecs header
REC_BYTES = 0x400 + 4 * NV * 4                            # header, mass, x, y, z
# control block (OFF_CLOTH_CTL)
CC_N, CC_V0, CC_SME, CC_LAST, CC_READY, CC_NKICK, CC_WX, CC_WZ, CC_DT = 0, 4, 8, 12, 16, 20, 24, 28, 32
CC_DEFER, CC_T0, CC_IDLE, CC_HOLD, CC_LATE = 36, 40, 48, 56, 60      # u32 1 = these jobs wait for the end of the frame | u64 when the last pause between two frames began, how long it was (timer ticks) | u32 frames for which nothing is put off, how often the pause was too short
CC_PEND, CC_LEFT, CC_BUSY, CC_LIST, CC_KICK = 64, 128, 192, 0x180, 0x200          # u64 jobs to hand out | u64 jobs unfinished | u64 per cluster, 64 B apart | u32[8] | impulses
KICK_MAX = 24                                             # f32[8]: centre, 1 / radius^2 | velocity, radial velocity


def emit_cloth_engine(b, is_n1x, g):
    """Labels: cloth_load, cloth_frame, phase12_cloth, cloth_worker (hook of run_phase_work), cloth_hit, cloth_kick."""
    st_ldr, st_str, st_ldr_s = g["st_ldr"], g["st_str"], g["st_ldr_s"]
    S = [0]
    def lab(p): S[0] += 1; return f"ce_{p}_{S[0]}"
    def addr(rd, rn, off):
        lo, hi = off & 0xFFF, off >> 12
        if hi: b.add_imm(rd, rn, hi, shift12=1); rn = rd
        if lo or not hi: b.add_imm(rd, rn, lo)
    def arena(rd, off): b.mov_imm64(rd, off); b.add_reg(rd, 19, rd)
    def save(): b.stp_pre(29, 30, 31, -16); [b.stp_pre(r, r + 1, 31, -16) for r in (19, 21, 23, 25, 27)]
    def load(): [b.ldp_post(r, r + 1, 31, 16) for r in (27, 25, 23, 21, 19)]; b.ldp_post(29, 30, 31, 16)
    def copy(dst, src, n):      # n = bytes (a multiple of 32) in a register; all three move on
        l = lab("cp"); b.label(l); b.ldp_q_post(0, 1, src, 32); b.stp_q_post(0, 1, dst, 32); b.sub_imm(n, n, 32, s=True); b.bcc("ne", l)

    # ------------------------------------------------------------ cloth_load: x22 / x23 = vertices / triangles of the scene, both grow
    b.align(16); b.label("cloth_load")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(24, 25, 31, -16)
    st_ldr(0, g["ST_ECS_ON"], w=True); b.cbz(0, "cld_ret")
    arena(11, g["OFF_ECS_RAW"]); b.ldr_u(0, 11, 12, w=True); b.cbz(0, "cld_ret"); b.add_reg(12, 11, 0)
    b.ldr_u(0, 12, 0, w=True); b.mov_imm32(1, CHUNK_MAGIC); b.cmp_reg(0, 1, w=True); b.bcc("ne", "cld_ret")
    arena(20, OFF_CLOTH_CTL)
    b.ldr_u(24, 12, 4, w=True); b.str_u(24, 20, CC_N, w=True); b.str_u(22, 20, CC_V0, w=True)
    if not is_n1x:              # SME with 512-bit vectors?
        if not g.get("IS_M4"):  # macOS EL0 traps MRS id_aa64pfr1_el1; M4 guarantees FEAT_SME=1 and rdsvl succeeds
            b.emit(0xD5380420, "mrs x0, id_aa64pfr1_el1"); b.lsr_imm(0, 0, 24); b.movz(1, 15); b.and_reg(0, 0, 1); b.cbz(0, "cld_nosme")
        b.emit(0x04BF5820, "rdsvl x0, #1"); b.cmp_imm(0, 64); b.bcc("ne", "cld_nosme"); b.movz(0, 1, w=True); b.str_u(0, 20, CC_SME, w=True)
        b.label("cld_nosme")
    b.ldr_u(2, 12, 8, w=True); b.add_imm(1, 12, 16); arena(0, OFF_CLOTH_NET); copy(0, 1, 2); b.mov(12, 1)
    arena(13, OFF_CLOTH)
    b.movz(25, CLOTH_OID, w=True)
    b.label("cld_b")
    b.mov(0, 13); b.mov(1, 12); b.movz(2, 0x400); copy(0, 1, 2)
    addr(0, 13, ARR["m"]); b.movz(2, NV * 4); copy(0, 1, 2)
    for c in "xyz":
        b.mov(3, 1)
        for d in "pqi": b.mov(1, 3); addr(0, 13, ARR[d + c]); b.movz(2, NV * 4); copy(0, 1, 2)
    b.mov(12, 1)
    b.str_u(22, 13, HDR["v_start"], w=True); addr(0, 22, LAYER); b.str_u(0, 13, HDR["v_back"], w=True)
    arena(0, g["OFF_VERT_EID"]); b.add_reg(0, 0, 22, lsl=2); b.movn(1, 1, w=True); b.movz(2, 2 * LAYER); b.label("cld_eid"); b.str_u(1, 0, 0, w=True); b.add_imm(0, 0, 4); b.sub_imm(2, 2, 1, s=True); b.bcc("ne", "cld_eid")
    arena(0, g["OFF_TRIS"]); b.add_reg(0, 0, 23, lsl=4)
    for back in (0, 1):         # v = first vertex of the cell, two triangles on the solver's diagonal
        ly, lx = lab("iy"), lab("ix")
        addr(1, 22, LAYER * back); b.movz(2, FNY - 1, w=True); b.label(ly); b.movz(3, FNX - 1, w=True); b.label(lx)
        b.add_imm(4, 1, 1, w=True); b.add_imm(5, 1, FNX, w=True); b.add_imm(6, 1, FNX + 1, w=True)
        for t in ((1, 5, 4), (6, 4, 5)):
            if back: t = (t[0], t[2], t[1])
            for i, r in enumerate(t + (25,)): b.str_u(r, 0, 4 * i, w=True)
            b.add_imm(0, 0, 16)
        b.add_imm(1, 1, 1, w=True); b.sub_imm(3, 3, 1, w=True, s=True); b.bcc("ne", lx)
        b.add_imm(1, 1, 1, w=True); b.sub_imm(2, 2, 1, w=True, s=True); b.bcc("ne", ly)
    b.add_imm(25, 25, 1, w=True); addr(22, 22, 2 * LAYER); b.mov_imm32(0, 4 * (FNX - 1) * (FNY - 1)); b.add_reg(23, 23, 0)
    b.add_imm(13, 13, CL_STRIDE >> 12, shift12=1); b.sub_imm(24, 24, 1, w=True, s=True); b.bcc("ne", "cld_b")
    st_str(22, g["ST_NOODLE_VERTS"], w=True); st_str(23, g["ST_NOODLE_TRIS"], w=True)
    b.label("cld_ret"); b.ldp_post(24, 25, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()

    # ------------------------------------------------------------ background ticks
    # cloth_run: take one job if there is one -> w0 = 1 if it ran one. x19 = arena
    b.align(16); b.label("cloth_run")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(20, 21, 31, -16); b.stp_pre(22, 23, 31, -16)
    arena(20, OFF_CLOTH_CTL); b.add_imm(9, 20, CC_PEND)
    b.label("clr_cas"); b.ldar(0, 9); b.cbz(0, "clr_ret"); b.sub_imm(1, 0, 1); b.mov(2, 0); b.casal(2, 1, 9); b.cmp_reg(2, 0); b.bcc("ne", "clr_cas")
    b.add_reg(2, 20, 1, lsl=2); b.ldr_u(0, 2, CC_LIST, w=True); arena(21, OFF_CLOTH); b.movz(1, CL_STRIDE >> 16, 16); b.madd(21, 0, 1, 21)
    b.ldr_u(22, 21, HDR["tick"], w=True); b.bl("cloth_ticks")
    b.add_imm(9, 20, CC_LEFT); b.movn(0, 0); b.ldaddal(0, 1, 9); b.movz(0, 1, w=True)
    b.label("clr_ret"); b.ldp_post(22, 23, 31, 16); b.ldp_post(20, 21, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()
    b.label("cloth_ticks")      # x21 = banner, w22 = ticks (> 0), x20 = control block
    b.stp_pre(29, 30, 31, -16)
    b.label("clt_l"); b.ldr_s(0, 21, HDR["speed"]); b.load_f32(1, 1.0, tmp_w=0); b.fcmp(0, 1); b.movz(0, ITER_CALM, w=True); b.movz(1, ITER_FULL, w=True); b.csel(0, 1, 0, 12, w=True); b.str_u(0, 21, HDR["iters"], w=True); b.mov(0, 21); arena(1, OFF_CLOTH_NET); b.ldr_u(2, 20, CC_SME, w=True); b.bl("cloth_step"); b.sub_imm(22, 22, 1, w=True, s=True); b.bcc("ne", "clt_l")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # cloth_worker: a worker on its way into a phase found jobs waiting. x3 = control block, w0..w2 = phase arguments, w28 = thread
    b.label("cloth_worker")
    # Oryon: with a pause after the last frame that was long enough for these jobs they are left alone until the picture is out (cloth_rest): in a frame they cost the shading two cores
    if is_n1x:                  # leave the fast cluster to the renderer: threads 5..9 are the other X925 cores
        st_ldr(5, g["ST_NTHREADS"], w=True); b.cmp_imm(5, 5, w=True); b.bcc("ls", "clw_ok"); b.cmp_imm(28, 5, w=True); b.bcc("lo", "rpw_go"); b.cmp_imm(28, 10, w=True); b.bcc("hs", "rpw_go")
        b.label("clw_ok"); b.stp_pre(0, 1, 31, -16); b.stp_pre(2, 30, 31, -16)
        b.label("clw_l"); b.bl("cloth_run"); b.cbnz(0, "clw_l", w=True); b.ldp_post(2, 30, 31, 16)
    elif g.get("IS_M4"):        # Apple M4: ONE shared SME unit across 4 P-cores (E-cores are 8.0x slower on SME!)
        st_ldr(5, g["ST_NTHREADS"], w=True); b.cmp_imm(5, 4, w=True); b.bcc("ls", "clw_any"); b.cmp_imm(28, 4, w=True); b.bcc("hs", "rpw_go"); b.label("clw_any")
        b.add_imm(5, 3, CC_BUSY)
        b.ldr_u(6, 3, CC_SME, w=True); b.cbz(6, "clw_ok", w=True)
        b.mov(4, 31); b.movz(6, 1); b.casal(4, 6, 5); b.cbnz(4, "rpw_go")
        b.label("clw_ok"); b.stp_pre(0, 1, 31, -16); b.stp_pre(2, 30, 31, -16); b.stp_pre(3, 5, 31, -16)
        b.label("clw_l"); b.bl("cloth_run"); b.cbnz(0, "clw_l", w=True)
        b.ldp_post(3, 5, 31, 16); b.ldp_post(2, 30, 31, 16)
        b.ldr_u(6, 3, CC_SME, w=True); b.cbz(6, "clw_nr", w=True); b.stlr(31, 5); b.label("clw_nr")
    else:                       # one SME unit per cluster: one job at a time on each. The unit of the slow cluster needs 2.2 times as long
        st_ldr(5, g["ST_NTHREADS"], w=True); b.cmp_imm(5, 12, w=True); b.bcc("ls", "clw_any"); b.cmp_imm(28, 12, w=True); b.bcc("hs", "rpw_go"); b.label("clw_any")
        b.movz(5, 6, w=True); b.udiv(5, 28, 5, w=True); b.add_reg(5, 3, 5, lsl=6); b.add_imm(5, 5, CC_BUSY)
        b.ldr_u(6, 3, CC_SME, w=True); b.cbz(6, "clw_ok", w=True)
        b.mov(4, 31); b.movz(6, 1); b.casal(4, 6, 5); b.cbnz(4, "rpw_go")
        b.label("clw_ok"); b.stp_pre(0, 1, 31, -16); b.stp_pre(2, 30, 31, -16); b.stp_pre(3, 5, 31, -16)
        b.label("clw_l"); b.bl("cloth_run"); b.cbnz(0, "clw_l", w=True)
        b.ldp_post(3, 5, 31, 16); b.ldp_post(2, 30, 31, 16)
        b.ldr_u(6, 3, CC_SME, w=True); b.cbz(6, "clw_nr", w=True); b.stlr(31, 5); b.label("clw_nr")
    b.ldp_post(0, 1, 31, 16); b.b("rpw_go")

    def rest(begin):
        """main thread, Oryon: the pause between two frames begins or ends. Whoever sleeps already is woken for the jobs that were put off. Clobbers x0..x9"""
        arena(9, OFF_CLOTH_CTL); b.mrs_cntvct(0)
        if not begin: b.ldr_u(1, 9, CC_T0); b.sub_reg(0, 0, 1); b.str_u(0, 9, CC_IDLE); return
        b.str_u(0, 9, CC_T0); b.ldr_u(0, 9, CC_PEND); b.cbz(0, "clr_nowake"); b.add_imm(0, 27, g["ST_EPOCH"]); b.movz(1, 129, w=True); b.mov_imm32(2, 0x7FFFFFFF); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0); b.movz(8, 98); b.svc(0); b.label("clr_nowake")
    if not is_n1x:
        for n in (1, 0): b.label("cloth_rest" if n else "cloth_rest_end"); rest(n); b.ret()

    # ------------------------------------------------------------ cloth_frame: once per frame on the main thread, before the vertex phase
    b.align(16); b.label("cloth_frame")
    arena(0, OFF_CLOTH_CTL); b.ldr_u(1, 0, CC_N, w=True); b.cbnz(1, "clf_go"); b.ret()
    b.label("clf_go"); save(); b.mov(20, 0)
    if not is_n1x:                                                          # put off, and still not done: this thread has to solve them now. For the next 20 frames they go back into the frame
        b.ldr_u(1, 20, CC_HOLD, w=True); b.cmp_imm(1, 0, w=True); b.sub_imm(2, 1, 1, w=True); b.csel(1, 2, 31, 1, w=True)
        b.ldr_u(3, 20, CC_DEFER, w=True); b.cbz(3, "clf_hold", w=True); b.add_imm(9, 20, CC_LEFT); b.ldar(0, 9); b.cbz(0, "clf_hold"); b.movz(1, 20, w=True); b.ldr_u(3, 20, CC_LATE, w=True); b.add_imm(3, 3, 1, w=True); b.str_u(3, 20, CC_LATE, w=True)
        b.label("clf_hold"); b.str_u(1, 20, CC_HOLD, w=True)
    b.label("clf_wait"); b.add_imm(9, 20, CC_LEFT); b.ldar(0, 9); b.cbz(0, "clf_idle"); b.bl("cloth_run")
    if g.get("USE_RESCUE", not is_n1x): b.bl("rescue_poll")
    b.yield_i(); b.b("clf_wait")     # normally long done
    b.label("clf_idle")
    st_ldr_s(0, g["ST_ELAPSED_F32"]); b.ldr_s(1, 20, CC_LAST); b.str_s(0, 20, CC_LAST); b.fsub(0, 0, 1)
    b.load_f32(1, 0.0, tmp_w=0); b.fmax(0, 0, 1); b.load_f32(1, 0.07, tmp_w=0); b.fmin(0, 0, 1); b.str_s(0, 20, CC_DT)
    b.ldr_u(24, 20, CC_N, w=True); arena(21, OFF_CLOTH); b.mov(1, 24, w=True)
    b.label("clf_clk"); b.ldr_s(1, 21, HDR["phase"]); b.fadd(1, 1, 0); b.str_s(1, 21, HDR["phase"]); b.add_imm(21, 21, CL_STRIDE >> 12, shift12=1); b.sub_imm(1, 1, 1, w=True, s=True); b.bcc("ne", "clf_clk")
    b.mov(1, 24, w=True); b.movz(0, CLOTH_PHASE, w=True); b.bl("dispatch_phase")
    b.str_u(31, 20, CC_NKICK, w=True); b.movz(0, 1, w=True); b.str_u(0, 20, CC_READY, w=True)
    # the ticks the next frame will need, solved by the workers while this frame is drawn
    b.ldr_s(4, 20, CC_DT); b.fcmp_zero(4); b.bcc("le", "clf_ret")
    arena(21, OFF_CLOTH); b.movz(1, 0, w=True); b.movz(2, 0, w=True)
    if not is_n1x: b.movz(22, 0, w=True)                                    # ticks of all jobs
    b.label("clf_s"); b.ldr_s(0, 21, HDR["phase"]); b.ldr_s(1, 21, HDR["idt"]); b.fadd(2, 0, 4); b.fmul(2, 2, 1); b.fcvtzs_w_s(3, 2); b.cmp_imm(3, 0, w=True); b.bcc("le", "clf_n")
    b.movz(5, 4, w=True); b.cmp_reg(3, 5, w=True); b.csel(3, 3, 5, 13, w=True); b.str_u(3, 21, HDR["tick"], w=True)
    b.ldr_s(2, 21, HDR["dt"]); b.scvtf_s_w(3, 3); b.fmsub(0, 2, 3, 0); b.str_s(0, 21, HDR["phase"])
    # out of sight and not struck: it waits. (A sphere of 2 m around the middle of the cloth against the two side planes of the view)
    b.ldr_s(2, 21, HDR["speed"]); b.load_f32(3, 1.0, tmp_w=5); b.fcmp(2, 3); b.bcc("gt", "clf_see")
    b.ldr_s(2, 21, HDR["ox"]); st_ldr_s(3, g["ST_PLR_X"]); b.fsub(2, 2, 3); b.ldr_s(3, 21, HDR["oz"]); st_ldr_s(5, g["ST_PLR_Z"]); b.fsub(3, 3, 5); st_ldr_s(5, g["ST_COSY"]); st_ldr_s(6, g["ST_SINY"])
    b.fmul(7, 2, 5); b.fmsub(7, 3, 6, 7); b.fmul(16, 2, 6); b.fmadd(16, 3, 5, 16); b.fabs(7, 7)                                                   # s7 = sideways, s16 = ahead
    st_ldr(5, g["ST_RENDER_W"], w=True); b.scvtf_s_w(5, 5); st_ldr_s(6, g["ST_FOCAL_X"]); b.fadd(6, 6, 6); b.fdiv(5, 5, 6); b.fmsub(7, 16, 5, 7)              # s5 = tangent of half the view
    b.load_f32(6, 1.0, tmp_w=5); b.fmadd(6, 5, 5, 6); b.fsqrt(6, 6); b.load_f32(3, 2.0, tmp_w=5); b.fmul(6, 6, 3); b.fcmp(7, 6); b.bcc("le", "clf_see"); b.ldr_s(2, 21, HDR["dt"]); b.str_s(2, 21, HDR["phase"]); b.b("clf_n"); b.label("clf_see")
    b.add_reg(6, 20, 1, lsl=2); b.str_u(2, 6, CC_LIST, w=True); b.add_imm(1, 1, 1, w=True)
    if not is_n1x: b.ldr_u(3, 21, HDR["tick"], w=True); b.add_reg(22, 22, 3, w=True)
    b.label("clf_n"); b.add_imm(21, 21, CL_STRIDE >> 12, shift12=1); b.add_imm(2, 2, 1, w=True); b.cmp_reg(2, 24, w=True); b.bcc("lo", "clf_s")
    if not is_n1x:                                                          # two SME units, up to 1.2 ms a tick: does it fit into the pause? 0.6 ms a tick + 0.5 ms
        b.emit(0xD53BE000, "mrs x0, cntfrq_el0"); b.lsr_imm(0, 0, 13); b.add_reg(3, 22, 22, lsl=2); b.add_imm(3, 3, 4); b.mul(3, 3, 0); b.ldr_u(4, 20, CC_IDLE); b.cmp_reg(4, 3); b.movz(3, 1, w=True); b.csel(3, 3, 31, 8, w=True); b.ldr_u(4, 20, CC_HOLD, w=True); b.cmp_imm(4, 0, w=True); b.csel(3, 3, 31, 0, w=True); b.str_u(3, 20, CC_DEFER, w=True)
    b.add_imm(9, 20, CC_LEFT); b.stlr(1, 9); b.add_imm(9, 20, CC_PEND); b.stlr(1, 9)
    b.label("clf_ret"); load(); b.ret()

    # ------------------------------------------------------------ phase 12: one item per banner - settle once, take impulses, build the mesh
    MESH = SC_ZIP; T_ = SC_W; RS = 36 * 4; TP = 26 * RS; PP = 49 * RS                             # subdivided rows: one spare vector to the left, one spare column to the right, one spare row above and below
    b.align(16); b.label("phase12_cloth")
    save(); b.stp_pre(0, 1, 31, -16)
    b.label("p12_l"); g["claim"](10, "p12_done"); b.stp_pre(10, 11, 31, -16)
    arena(20, OFF_CLOTH_CTL); arena(21, OFF_CLOTH); b.movz(1, CL_STRIDE >> 16, 16); b.madd(21, 10, 1, 21)
    b.ldr_s(0, 20, CC_WX); b.ldr_s(1, 20, CC_WZ); b.ldr_s(2, 21, HDR["cosy"]); b.ldr_s(3, 21, HDR["siny"])
    b.fmul(4, 0, 2); b.fmsub(4, 1, 3, 4); b.str_s(4, 21, HDR["wx"]); b.fmul(4, 0, 3); b.fmadd(4, 1, 2, 4); b.str_s(4, 21, HDR["wz"])
    b.ldr_u(0, 20, CC_READY, w=True); b.cbnz(0, "p12_warm", w=True); b.movz(22, 90, w=True); b.bl("cloth_ticks"); b.label("p12_warm")
    # impulses
    b.ldr_u(23, 20, CC_NKICK, w=True); b.add_imm(24, 20, CC_KICK); b.cbz(23, "p12_nk", w=True)
    b.label("p12_k")
    k = Vec(b); hit = k.c(0.0)
    def to_local(p, off, at=24):
        c, s = k.par(21, "cosy"), k.par(21, "siny"); v = []
        for i in range(3): r = k.new(); b.ldr_s(r.r, at, off + 4 * i); b.dup_4s_s(r.r, r.r); v.append(r)
        if p: v = [a - k.par(21, n) for a, n in zip(v, ("ox", "oy", "oz"))]
        return [_f(v[0] * c - v[2] * s), v[1], _f(v[0] * s + v[2] * c)]
    def dup(rn, off): r = k.new(); b.ldr_s(r.r, rn, off); b.dup_4s_s(r.r, r.r); return r
    C, D = to_local(True, 0), to_local(False, 16); ir2, rad = dup(24, 12), dup(24, 28); one = k.c(1.0); eps = k.c(1e-6); zero = k.c(0.0)
    b.mov(1, 21); b.movz(2, NV // 4, w=True); l = lab("kv"); b.label(l)
    d = [k.ld(1, ARR["p" + c]) - o for c, o in zip("xyz", C)]; d2 = _f(k.dot(d, d) + eps); w = k.max(one - d2 * ir2, zero); w = _f(w * w); r = _f(_f(k.rsqrt(d2) * rad) * w); del d2; b.vfmax(hit.r, hit.r, w.r)
    v = cap(k, [k.ld(1, ARR["v" + c]) + vc * w + dc * r for c, dc, vc in zip("xyz", d, D)]); [k.st(x, 1, ARR["v" + c]) for c, x in zip("xyz", v)]
    del d, w, r, v
    b.add_imm(1, 1, 16); b.sub_imm(2, 2, 1, w=True); b.cbnz(2, l, w=True); del C, D, ir2, rad, one, eps, zero
    b.fmaxv_4s(hit.r, hit.r); b.fcmp_zero(hit.r); b.bcc("le", "p12_far"); o = k.c(100.0); b.str_s(o.r, 21, HDR["speed"]); b.label("p12_far"); del hit, o      # a banner that was struck gets every iteration
    b.add_imm(24, 24, 32); b.sub_imm(23, 23, 1, w=True); b.cbnz(23, "p12_k", w=True)
    b.label("p12_nk")
    # last frame's positions, for the motion vectors
    b.ldr_u(10, 21, HDR["v_start"], w=True); arena(11, g["OFF_VERTS"]); b.add_reg(11, 11, 10, lsl=4); b.ldr_u(0, 20, CC_V0, w=True); b.sub_reg(0, 10, 0); arena(12, OFF_CLOTH_PREV); b.add_reg(12, 12, 0, lsl=4)
    b.mov(1, 11); b.mov_imm32(2, 2 * LAYER * 16); copy(12, 1, 2)
    # between the last two ticks
    b.ldr_s(0, 21, HDR["phase"]); b.ldr_s(1, 21, HDR["idt"]); b.fmul(0, 0, 1); b.load_f32(1, 0.0, tmp_w=0); b.fmax(0, 0, 1); b.load_f32(1, 1.0, tmp_w=0); b.fmin(0, 0, 1); b.dup_4s_s(31, 0)
    addr(1, 21, ARR["px"]); addr(2, 21, T_); b.movz(3, 3 * _AS // 16, w=True); l = lab("lr"); b.label(l); k = Vec(b, reserve=(31,)); al = k.new(); b.vorr(al.r, 31, 31)
    p, q = k.ld(1, 0), k.ld(1, 3 * _AS); r = _f(q + (p - q) * al); k.st(r, 2, 0); b.add_imm(1, 1, 16); b.add_imm(2, 2, 16); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, l, w=True); del p, q, r, al
    # across: 16 -> 31 columns, the two borders stay where they are
    HH = T_ + 3 * _AS + 0x100; k = Vec(b)
    c18, c34, hf = k.c(0.125), k.c(0.75), k.c(0.5); two = k.c(2.0)
    addr(1, 21, T_ + 4 * 0); addr(2, 21, HH + RS); b.movz(4, 3, w=True); lc, lr, lq = lab("hc"), lab("hr"), lab("hq"); b.label(lc); b.movz(3, NY, w=True); b.label(lr); b.mov(5, 1); b.add_imm(6, 2, 16); b.movz(7, 4, w=True); b.label(lq)
    a, lf, rt = k.ld(5, 0), k.ld(5, -4), k.ld(5, 4); ev = _f(a * c34 + _f(lf + rt) * c18); od = _f(_f(a + rt) * hf); z0, z1 = k.new(), k.new(); b.vzip1_4s(z0.r, ev.r, od.r); b.vzip2_4s(z1.r, ev.r, od.r); b.stp_q(z0.r, z1.r, 6, 0); del a, lf, rt, ev, od, z0, z1
    b.add_imm(5, 5, 16); b.add_imm(6, 6, 32); b.sub_imm(7, 7, 1, w=True); b.cbnz(7, lq, w=True)
    e0, e1, n0, n1 = (k.new() for _ in range(4)); b.ldr_s(e0.r, 1, 0); b.ldr_s(e1.r, 1, 60); b.str_s(e0.r, 2, 16); b.str_s(e1.r, 2, 16 + 120); b.ldr_s(n0.r, 2, 20); b.ldr_s(n1.r, 2, 16 + 116)
    b.str_s(_f(e0 * two - n0).r, 2, 12); b.str_s(_f(e1 * two - n1).r, 2, 16 + 124); del e0, e1, n0, n1
    b.add_imm(1, 1, ROW); b.add_imm(2, 2, RS); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, lr, w=True)
    addr(1, 1, _AS - NY * ROW); addr(2, 2, 2 * RS); b.sub_imm(4, 4, 1, w=True); b.cbnz(4, lc, w=True)
    # down: 24 -> 47 rows
    addr(1, 21, HH); addr(2, 21, MESH); b.movz(4, 3, w=True); lc, lq, lr = lab("vc"), lab("vq"), lab("vr"); b.label(lc); b.movz(7, 9, w=True); b.label(lq)
    addr(5, 1, 0); a0, a1 = k.ld(5, RS), k.ld(5, 2 * RS); k.st(a0 * two - a1, 5, 0); addr(6, 5, NY * RS); a0, a1 = k.ld(6, 0), k.ld(6, -RS); k.st(a0 * two - a1, 6, RS); del a0, a1
    up, me = k.ld(5, 0), k.ld(5, RS); k.st(_f(up + me) * hf, 2, 0); del up, me
    b.add_imm(6, 2, RS); b.movz(3, NY, w=True); b.label(lr); up, me, dn = k.ld(5, 0), k.ld(5, RS), k.ld(5, 2 * RS); k.st(me * c34 + _f(up + dn) * c18, 6, 0); k.st(_f(me + dn) * hf, 6, RS); del up, me, dn
    b.add_imm(5, 5, RS); b.add_imm(6, 6, 2 * RS); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, lr, w=True)
    b.add_imm(1, 1, 16); b.add_imm(2, 2, 16); b.sub_imm(7, 7, 1, w=True); b.cbnz(7, lq, w=True)
    addr(1, 1, TP - RS); addr(2, 2, PP - RS); b.sub_imm(4, 4, 1, w=True); b.cbnz(4, lc, w=True); del c18, c34, hf, two
    # out: normals from central differences, to world space, both sides
    arena(12, g["OFF_VNORMS"]); b.add_reg(12, 12, 10, lsl=4); addr(13, 11, LAYER * 16); addr(14, 12, LAYER * 16)
    k = Vec(b, reserve=(28, 29, 30, 31)); addr(1, 21, MESH + RS + 16); addr(2, 1, PP); addr(3, 2, PP); b.movz(4, 0, w=True)
    cs, sn, ox, oy, oz = (k.par(21, n) for n in ("cosy", "siny", "ox", "oy", "oz")); eps = k.c(1e-12); half = k.c(0.0012)
    lr, lq = lab("or"), lab("oq"); b.label(lr); b.movz(5, 0, w=True); b.label(lq)
    P_ = (1, 2, 3); du = [k.ld(r, 4) - k.ld(r, -4) for r in P_]; dv = [k.ld(r, RS) - k.ld(r, -RS) for r in P_]; n = [_f(c) for c in k.cross(dv, du)]; del du, dv
    fd = k.c(FOLD_SHADE); n = [_f(n[0] * fd), _f(n[1] * fd), n[2]]; del fd                      # the hall's light is soft: steeper normals keep shallow folds readable
    i = k.rsqrt(k.dot(n, n) + eps); n = [_f(c * i) for c in n]; del i; n = [_f(n[0] * cs + n[2] * sn), n[1], _f(n[2] * cs - n[0] * sn)]
    p = [k.ld(r, 0) for r in P_]; p = [_f(ox + p[0] * cs + p[2] * sn), p[1] + oy, _f(oz + p[2] * cs - p[0] * sn)]
    t = k.new(); b.dup_4s(t.r, 5); i4 = k.new(); b.adr(9, "cl_0123"); b.ldr_q(i4.r, 9, 0); b.vadd_4s(t.r, t.r, i4.r); b.vscvtf_4s(t.r, t.r); del i4
    u = _f(k.par(21, "u0") + t * _f(_f(k.par(21, "u1") - k.par(21, "u0")) * k.c(1.0 / (FNX - 1)))); b.dup_4s(t.r, 4); b.vscvtf_4s(t.r, t.r)
    v = _f(k.par(21, "v0") + t * _f(_f(k.par(21, "v1") - k.par(21, "v0")) * k.c(1.0 / (FNY - 1)))); del t
    def st4(vals, rn):
        for j, x in enumerate(vals): b.vorr(28 + j, x.r, x.r)
        b.emit(0x4C9F0800 | (rn << 5) | 28, f"st4 {{v28.4s-v31.4s}}, [x{rn}], #64")
    st4([_f(a + c * half) for a, c in zip(p, n)] + [u], 11); st4(n + [v], 12); st4([_f(a - c * half) for a, c in zip(p, n)] + [u], 13); st4([-c for c in n] + [v], 14); del p, n, u, v
    for r in P_: b.add_imm(r, r, 16)
    b.add_imm(5, 5, 4, w=True); b.cmp_imm(5, 32, w=True); b.bcc("lo", lq)
    for r in P_: b.add_imm(r, r, RS - 128)
    for r in (11, 12, 13, 14): b.sub_imm(r, r, 16)                                               # rows are 31 vertices apart
    b.add_imm(4, 4, 1, w=True); b.cmp_imm(4, FNY, w=True); b.bcc("lo", lr); del cs, sn, ox, oy, oz, eps, half
    b.ldp_post(10, 11, 31, 16); g["item_done"](); b.b("p12_l")
    b.label("p12_done"); b.add_imm(31, 31, 16); load(); b.ret()
    b.align(16); b.label("cl_0123"); b.data(struct.pack("<4I", 0, 1, 2, 3), "lanes")

    # ------------------------------------------------------------ cloth_kick: s0..s2 centre, s3 radius, s4..s6 velocity, s7 radial velocity (m/s). Clobbers x0..x2
    b.label("cloth_kick")
    arena(0, OFF_CLOTH_CTL); b.ldr_u(1, 0, CC_NKICK, w=True); b.cmp_imm(1, KICK_MAX, w=True); b.bcc("hs", "clk_ret"); b.add_imm(2, 1, 1, w=True); b.str_u(2, 0, CC_NKICK, w=True)
    b.add_reg(0, 0, 1, lsl=5); b.add_imm(0, 0, CC_KICK); b.fmul(3, 3, 3); b.load_f32(16, 1.0, tmp_w=1); b.fdiv(3, 16, 3)
    for i in range(8): b.str_s(i, 0, 4 * i)
    b.label("clk_ret"); b.ret()

    # ------------------------------------------------------------ cloth_hit: s0..s2 origin, s3..s5 segment -> w0 = banner or -1; s0 = where along the segment, s1, s2 = where in the cloth (all 0..1)
    b.align(16); b.label("cloth_hit")
    save(); b.sub_imm(31, 31, 96)                                                             # +0 origin | +16 segment | +32 best: t, u, v | +48 lanes t, u, v
    for i in range(6): b.str_s(i, 31, 4 * i + (4 if i > 2 else 0))
    arena(20, OFF_CLOTH_CTL); b.ldr_u(24, 20, CC_N, w=True); arena(21, OFF_CLOTH); b.movz(25, 0, w=True); b.movn(26, 0, w=True)
    b.load_f32(0, 1.0, tmp_w=0); b.str_s(0, 31, 32); b.cbz(24, "clh_ret", w=True)
    b.label("clh_b"); k = Vec(b, reserve=(29, 30, 31)); b.add_imm(10, 31, 0); b.add_imm(11, 31, 32)
    def cur(r_): r = k.new(); b.vorr(r.r, r_, r_); return r
    b.ldr_s(29, 11, 0); b.dup_4s_s(29, 29); O, D = to_local(True, 0, 10), to_local(False, 16, 10); one = k.c(1.0)
    b.mov(1, 21); b.movz(2, 0, w=True); lr, lq = lab("tr"), lab("tq"); b.label(lr); b.movz(3, 0, w=True); b.label(lq); b.add_imm(13, 1, 4)
    for tri in (0, 1):                                                                        # Moeller-Trumbore, the same triangle of four cells
        at = lambda di, dj: [k.ld(13 if di else 1, ARR["p" + c] + dj * ROW) for c in "xyz"]
        A0 = at(tri, tri); X = at(1 - tri, tri); e1 = [_f(x - a) for x, a in zip(X, A0)]; X = at(tri, 1 - tri); e2 = [_f(x - a) for x, a in zip(X, A0)]; del X
        n = [_f(c) for c in k.cross(e1, e2)]; det = _f(k.dot(n, D)); s = [_f(o - a) for o, a in zip(O, A0)]; del A0; inv = k.rcp(det); del det
        t = _f(-_f(k.dot(n, s)) * inv); del n; q = [_f(c) for c in k.cross(s, D)]; del s; u = _f(-_f(k.dot(e2, q)) * inv); v = _f(_f(k.dot(e1, q)) * inv); del e1, e2, q, inv
        zero = k.c(0.0); ok = k.gt(cur(29), t); ok = ok & k.gt(t, zero); ok = ok & k.gt(u, zero); ok = ok & k.gt(v, zero); ok = ok & k.gt(one, u + v); del zero
        m = k.new(); b.adr(9, "cl_mask_15"); b.lsl_imm(12, 3, 2); b.ldr_q_reg(m.r, 9, 12); ok = ok & m; del m
        if tri: u, v = _f(one - u), _f(one - v)
        c = k.new(); b.dup_4s(c.r, 3); i4 = k.new(); b.adr(9, "cl_0123"); b.ldr_q(i4.r, 9, 0); b.vadd_4s(c.r, c.r, i4.r); b.vscvtf_4s(c.r, c.r); u = _f(u + c); b.dup_4s(c.r, 2); b.vscvtf_4s(c.r, c.r); v = _f(v + c); del c, i4
        for r_, x in ((29, t), (30, u), (31, v)): m = ok.copy(); b.vbsl(m.r, x.r, r_); b.vorr(r_, m.r, m.r); del m
        del ok, t, u, v, x
    b.add_imm(1, 1, 16); b.add_imm(3, 3, 4, w=True); b.cmp_imm(3, NX, w=True); b.bcc("lo", lq)
    b.add_imm(2, 2, 1, w=True); b.cmp_imm(2, NY - 1, w=True); b.bcc("lo", lr); del O, D, one
    b.add_imm(4, 31, 48); [b.str_q(29 + i, 4, 16 * i) for i in range(3)]; b.ldr_s(4, 31, 32)
    b.load_f32(5, 1.0 / (NX - 1), tmp_w=0); b.load_f32(6, 1.0 / (NY - 1), tmp_w=0)
    for i in range(4):
        l = lab("hl"); b.ldr_s(0, 4, 4 * i); b.fcmp(0, 4); b.bcc("ge", l); b.fmov_s_s(4, 0); b.str_s(0, 31, 32); b.ldr_s(1, 4, 16 + 4 * i); b.fmul(1, 1, 5); b.str_s(1, 31, 36); b.ldr_s(1, 4, 32 + 4 * i); b.fmul(1, 1, 6); b.str_s(1, 31, 40); b.mov(26, 25, w=True); b.label(l)
    b.add_imm(21, 21, CL_STRIDE >> 12, shift12=1); b.add_imm(25, 25, 1, w=True); b.cmp_reg(25, 24, w=True); b.bcc("lo", "clh_b")
    b.label("clh_ret"); b.mov(0, 26, w=True); b.ldr_s(0, 31, 32); b.ldr_s(1, 31, 36); b.ldr_s(2, 31, 40); b.add_imm(31, 31, 96); load(); b.ret()

    # ------------------------------------------------------------ cloth_shoot: a bullet on the way. s0..s2 origin, s3..s5 segment, s6 velocity given to the cloth (m/s) -> as cloth_hit, plus a hole and a push
    b.label("cloth_shoot")
    b.stp_pre(29, 30, 31, -16); b.stp_pre(12, 28, 31, -16); b.sub_imm(31, 31, 32)
    for i in range(7): b.str_s(i, 31, 4 * i)
    b.bl("cloth_hit"); b.cmp_imm(0, 0, w=True); b.bcc("lt", "cls_ret")
    b.str_u(0, 31, 28, w=True); arena(1, OFF_CLOTH); b.movz(2, CL_STRIDE >> 16, 16); b.madd(1, 0, 2, 1); b.fmov_s_s(16, 0)
    b.ldr_u(2, 1, HDR["hole_w"], w=True); b.add_imm(3, 2, 1, w=True); b.str_u(3, 1, HDR["hole_w"], w=True); b.movz(4, 15, w=True); b.and_reg(2, 2, 4, w=True); b.movz(4, 16, w=True); b.cmp_reg(3, 4, w=True); b.csel(3, 3, 4, 3, w=True); b.str_u(3, 1, HDR["hole_n"], w=True)
    b.add_reg(2, 1, 2, lsl=4); b.add_imm(2, 2, H_HOLES)
    for i, (lo, hi) in enumerate((("u0", "u1"), ("v0", "v1"))): b.ldr_s(4, 1, HDR[lo]); b.ldr_s(5, 1, HDR[hi]); b.fsub(5, 5, 4); b.fmadd(4, 5, 1 + i, 4); b.str_s(4, 2, 4 * i)
    b.load_f32(4, 0.0085, tmp_w=4); b.str_s(4, 2, 8)
    b.ldr_s(17, 31, 24); b.ldp_s(3, 4, 31, 12); b.ldr_s(5, 31, 20)
    for i in range(3): b.ldr_s(i, 31, 4 * i); b.fmadd(i, 3 + i, 16, i)                        # where it went through
    b.fmul(6, 3, 3); b.fmadd(6, 4, 4, 6); b.fmadd(6, 5, 5, 6); b.fsqrt(6, 6); b.fdiv(17, 17, 6)
    b.fmul(6, 5, 17); b.fmul(5, 4, 17); b.fmul(4, 3, 17); b.load_f32(3, 0.35, tmp_w=4); b.load_f32(7, 0.0, tmp_w=4); b.bl("cloth_kick")
    b.fmov_s_s(0, 16); b.ldr_u(0, 31, 28, w=True)
    b.label("cls_ret"); b.add_imm(31, 31, 32); b.ldp_post(12, 28, 31, 16); b.ldp_post(29, 30, 31, 16); b.ret()
    b.label("cloth_mend"); arena(1, OFF_CLOTH); b.movz(0, CL_MAX, w=True); b.label("clm_l"); b.str_u(31, 1, HDR["hole_n"], w=True); b.str_u(31, 1, HDR["hole_w"], w=True); b.add_imm(1, 1, CL_STRIDE >> 12, shift12=1); b.sub_imm(0, 0, 1, w=True, s=True); b.bcc("ne", "clm_l"); b.ret()
