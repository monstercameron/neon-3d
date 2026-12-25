#!/usr/bin/env python3
"""
Benchmarks for the engine: phase profile, A/B rounds, image difference. Runs the real interactive binary through harness.py.

    NEON3D_PROF=1 NEON3D_OUT=/tmp/a python3 scripts/emit_m1_hex.py            # a build with phase timers, the shipped files stay untouched
    NEON3D_PROF=1 NEON3D_FIXDT=1 NEON3D_OUT=/tmp/af python3 scripts/emit_m1_hex.py   # the same with a fixed 1/60 s step, for comparing images
    python3 tests/range/bench.py profile /tmp/a --res 1280x720 3840x2160
    python3 tests/range/bench.py ab /tmp/a /tmp/b --res 3840x2160 --rounds 5
    python3 tests/range/bench.py image /tmp/af /tmp/bf --res 1280x720

Every number is the time from the vblank callback to the next finished frame (game logic + rendering), uncapped. Run it on a quiet machine.
"""
import argparse, glob, json, math, os, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Game, SCENE, ARENA, write_png

OFF_PROF, MAGIC = 0x11302000, 0x31464F52504E3344
SLOTS = {1: "vertices", 2: "sort", 3: "shadows", 4: "shade", 15: "fx gather", 17: "fx mix", 5: "TAA", 6: "motion blur", 9: "GTAO", 8: "DoF", 16: "particles",
         10: "bloom 0", 11: "bloom 1", 12: "bloom 2", 13: "bloom 3", 14: "bloom 4", 7: "grade", 18: "banners", 20: "upscale"}


class Bench(Game):
    """A Game whose arena is found by the profiler's magic number, so it also works without an .ecs scene."""
    def find(self):
        self.mfd = os.open(f"/proc/{self.p.pid}/mem", os.O_RDONLY)
        for a in self.arenas():
            if struct.unpack("<Q", os.pread(self.mfd, 8, a + OFF_PROF + 31 * 16))[0] == MAGIC: self.base = a; return
        raise SystemExit("no phase timers in this binary: build it with NEON3D_PROF=1")

    def prof(self):
        if self.mfd is None: self.find()
        return np.frombuffer(self.rd(OFF_PROF, 512), np.uint64).reshape(32, 2).astype(np.int64)

    def rss(self): return int(next(l for l in open(f"/proc/{self.p.pid}/smaps_rollup") if l.startswith("Rss")).split()[1]) / 1024


def temp():
    v = [int(open(p).read()) / 1000 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp") if os.access(p, os.R_OK)]
    return max([x for x in v if 0 < x < 130] or [0])


def watts():
    """What the battery delivers, or None on mains power: then it only covers what the charger can't, and says nothing about the engine."""
    if any(open(p).read().strip() == "1" for p in glob.glob("/sys/class/power_supply/*/online") if "battmgr" in p): return None
    for p in glob.glob("/sys/class/power_supply/*/power_now"):
        try:
            v = -int(open(p).read()) / 1e6
            if v > 1: return v
        except OSError: pass


def moving(g, i):
    """Scripted walk: a slow pan over the whole hall, a nod, and steps to and fro. The same input at the same frame every time."""
    g.mouse(9.0 * math.cos(i * 2 * math.pi / 240) * 2.2, 3.0 * math.sin(i * 2 * math.pi / 90))
    k = i % 160
    if k in (0, 80): g.key("WS"[k // 80], 1)
    if k in (60, 140): g.key("WS"[k // 80], 0)


def slow(g, i): g.mouse(0.35, 0.12)              # about a pixel per frame at 4K: the speed where ghosts show, motion blur hides nothing
WALK = dict(still=None, slow=slow, fast=moving)


def measure(binary, res, move, n=240, warm=60, threads=17, scene=None, extra=(), each=None):
    with Bench(binary, res=res, hz=0, threads=threads, scene=scene, extra=extra, audio=scene is None) as g:
        for i in range(warm): move and moving(g, i); each and each(g, i); g.step()
        p0, a, t0, w = g.prof(), len(g.cpu_ms), time.perf_counter(), []
        for i in range(warm, warm + n):
            move and moving(g, i); each and each(g, i); g.step()
            if i % 60 == 0: w.append(watts())
        wall = time.perf_counter() - t0; p = g.prof() - p0; ms = np.array(g.cpu_ms[a:]); out = dict(ms=ms, rss=g.rss(), temp=temp())
        k = ms.sum() / max(1, (p[0, 0] + p[19, 0]))                       # ticks -> ms: the two slots cover the whole frame but the hand-over
        f = 1e3 / freq(); out["phase"] = {name: p[s, 0] * f / n for s, name in SLOTS.items() if p[s, 0]}
        out["wait"] = {name: p[s, 1] * f / n for s, name in SLOTS.items() if p[s, 0]}
        out["frame"], out["logic"] = p[0, 0] * f / n, p[19, 0] * f / n; out["serial"] = out["frame"] - sum(out["phase"].values())
        out["watts"] = np.mean([x for x in w if x]) if any(w) else None
    return out


_F = None
def freq():
    """Ticks per second of the architected timer, measured with four instructions in an executable page."""
    global _F
    if _F is None:
        import ctypes, mmap
        m = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC); m.write(struct.pack("<2I", 0xD53BE000, 0xD65F03C0))   # mrs x0, cntfrq_el0; ret
        _F = ctypes.CFUNCTYPE(ctypes.c_uint64)(ctypes.addressof(ctypes.c_char.from_buffer(m)))()
    return _F


def p99(ms): return float(np.percentile(ms, 99))
def line(r): return f"{np.median(r['ms']):7.2f} ms  {1e3 / np.median(r['ms']):6.1f} FPS  slowest 1% {p99(r['ms']):7.2f} ms  {r['rss']:6.0f} MiB  {r['temp']:.0f} °C" + (f"  {r['watts']:.1f} W" if r["watts"] else "")
def res(s): return tuple(map(int, s.split("x")))


def show(r):
    print(f"    logic {r['logic']:.2f}  main thread alone {r['serial']:.2f}  " + "  ".join(f"{k} {v:.2f}" for k, v in sorted(r["phase"].items(), key=lambda x: -x[1]) if v > .005))
    print(f"    waiting for the last worker: {sum(r['wait'].values()):.2f} ms  (" + "  ".join(f"{k} {v:.2f}" for k, v in sorted(r["wait"].items(), key=lambda x: -x[1])[:5]) + ")")


def ab(a, b, rs, rounds, n, extra_a=(), extra_b=()):
    out = {}
    for r in rs:
        for mv in (0, 1):
            A, B = [], []
            for k in range(rounds):
                for w in ((0, 1) if k % 2 == 0 else (1, 0)): (A, B)[w].append(measure((a, b)[w], r, mv, n=n, extra=(extra_a, extra_b)[w]))
            ma, mb = (np.array([np.median(x["ms"]) for x in X]) for X in (A, B)); qa, qb = (np.array([p99(x["ms"]) for x in X]) for X in (A, B))
            d = (mb / ma - 1) * 100
            print(f"{r[0]}x{r[1]} {'moving' if mv else 'still '}  A {np.median(ma):.2f} ms  B {np.median(mb):.2f} ms  {np.median(mb) / np.median(ma) * 100 - 100:+.1f}%  rounds " +
                  " ".join(f"{x:+.1f}" for x in d) + f"  slowest 1%: {np.median(qa):.2f} -> {np.median(qb):.2f}  RSS {A[0]['rss']:.0f} -> {B[0]['rss']:.0f} MiB  {B[-1]['temp']:.0f} °C", flush=True)
            show(A[-1]); show(B[-1]); out[f"{r[0]}x{r[1]}_{mv}"] = (ma.tolist(), mb.tolist(), qa.tolist(), qb.tolist())
    return out


def clip(binary, r, frames, extra=(), move="fast"):
    """The frames with these numbers from the scripted walk (needs a NEON3D_FIXDT=1 build)."""
    with Bench(binary, res=r, hz=0, extra=("--grain", "0", *extra)) as g:
        got = []; g.look_at(0.0, 0.2, 9.0) if move != "fast" else None
        for i in range(max(frames) + 1): WALK[move] and WALK[move](g, i); g.step(); i in frames and got.append(g.rgb())
    return got


def psnr(x, y): e = np.mean((x.astype(np.float32) - y) ** 2); return 99.0 if e == 0 else 10 * math.log10(255 ** 2 / e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("profile", "ab", "image")); ap.add_argument("bins", nargs="+")
    ap.add_argument("--res", nargs="+", default=["1280x720"]); ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--a", default="", help="extra options for build A"); ap.add_argument("--b", default=""); ap.add_argument("--out"); o = ap.parse_args()
    if o.mode == "profile":
        for r in map(res, o.res):
            for mv in (0, 1): m = measure(o.bins[0], r, mv, n=o.n, extra=o.a.split()); print(f"{r[0]}x{r[1]} {'moving' if mv else 'still '} {line(m)}"); show(m)
    elif o.mode == "ab": ab(o.bins[0], o.bins[-1], list(map(res, o.res)), o.rounds, o.n, o.a.split(), o.b.split())
    else:
        fr = [30, 75, 120, 165, 210]
        for r in map(res, o.res):
            for mv in WALK:
                A, B = clip(o.bins[0], r, fr, o.a.split(), mv), clip(o.bins[-1], r, fr, o.b.split(), mv); print(f"{r[0]}x{r[1]} {mv:5s} PSNR " + "  ".join(f"#{f} {psnr(x, y):.1f} dB" for f, x, y in zip(fr, A, B)), flush=True)
                if o.out: [write_png(f"{o.out}_{r[1]}_{mv}_{f}_{n}.png", x) for n, X in (("a", A), ("b", B)) for f, x in zip(fr[2:3], X[2:3])]
