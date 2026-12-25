#!/usr/bin/env python3
"""
Where the cycles go, instruction by instruction: samples the engine's own threads with the CPU's hardware counters (perf_event_open, user mode only, no root).

    NEON3D_PROF=1 NEON3D_OUT=/tmp/a python3 scripts/emit_m1_hex.py
    python3 tests/range/pmu.py top /tmp/a --res 1280x720 [--move]            # share per routine (label)
    python3 tests/range/pmu.py lines /tmp/a p4_vx [p4_vx_end]                # share per instruction from one label to another
    python3 tests/range/pmu.py count /tmp/a                                  # instructions per cycle, cache misses, stalls

`event` can be any raw event number: 0x11 cycles (default), 0x03 L1 refills, 0x17 L2 refills, 0x10 mispredicted branches ...
"""
import argparse, bisect, ctypes, mmap, os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench

libc = ctypes.CDLL(None, use_errno=True)
COUNT = {"cycles": 0x11, "instructions": 0x08, "L1D refill": 0x03, "L2 refill": 0x17, "L2 access": 0x16, "L1D access": 0x04, "mispredicts": 0x10, "stall backend": 0x24, "stall frontend": 0x23,
         "backend memory": 0x4005, "TLB walks": 0x34, "L1I refill": 0x01, "bus": 0x19}


def perf_open(tid, ev, period=0):
    """A raw event of one thread, user mode only. With a period: a sample of the program counter every so many events."""
    a = ctypes.create_string_buffer(128); struct.pack_into("<IIQQQQQ", a, 0, 4, 128, ev, period, 1 if period else 0, 0, 1 << 5 | 1 << 6)
    fd = libc.syscall(241, a, tid, -1, -1, 0)
    if fd < 0: raise OSError(ctypes.get_errno(), "perf_event_open")
    return fd


PG = mmap.PAGESIZE
class Ring:
    def __init__(self, tid, ev, period, pages=64): self.fd = perf_open(tid, ev, period); self.m = mmap.mmap(self.fd, (pages + 1) * PG); self.n = pages * PG; self.lost = 0
    def drain(self):
        head, tail = struct.unpack_from("<QQ", self.m, 1024); out = []
        while tail < head:
            o = tail % self.n; h = (self.m[PG + o:PG + min(self.n, o + 16)] + self.m[PG:PG + 16])[:16]; ty, _, sz = struct.unpack_from("<IHH", h)
            if ty == 9: out.append(struct.unpack_from("<Q", h, 8)[0])
            elif ty == 2: self.lost += 1
            tail += sz
        struct.pack_into("<Q", self.m, 1032, tail); return out


def tids(pid): return [int(t) for t in os.listdir(f"/proc/{pid}/task")]


def sample(binary, res, move, frames=200, ev=0x11, period=200003, scene=None, extra=(), warm=60):
    ips = []; info = {}
    def each(g, i):
        if i == warm: info["r"] = [Ring(t, ev, period) for t in tids(g.p.pid)]; info["base"] = int(next(l for l in open(f"/proc/{g.p.pid}/maps") if l.rstrip().endswith(os.path.basename(binary)) and " r-xp " in l).split("-")[0], 16)
        if i > warm and i % 8 == 0: [ips.extend(r.drain()) for r in info["r"]]
    r = bench.measure(binary, res, move, n=frames, warm=warm, scene=scene, extra=extra, each=each); return np.array(ips, np.int64), info["base"], r, sum(x.lost for x in info["r"])


def count(binary, res, move, frames=120, scene=None, extra=(), warm=60):
    names = list(COUNT); tot = {}; st = {}
    def each(g, i):
        if i < warm: return
        k = (i - warm) // (frames // ((len(names) + 3) // 4)); grp = names[k * 4:k * 4 + 4]
        if st.get("k") != k:
            close(); st.update(k=k, f=[(n, perf_open(t, COUNT[n])) for t in tids(g.p.pid) for n in grp], n=0)
        st["n"] += 1
    def close():
        for n, fd in st.get("f", []): tot[n] = tot.get(n, 0) + struct.unpack("<Q", os.read(fd, 8))[0] / st["n"]; os.close(fd)
        st["f"] = []
    r = bench.measure(binary, res, move, n=frames, warm=warm, scene=scene, extra=extra, each=each); close(); return tot, r


class Listing:
    """The commented listing that is written next to a test build: what stands at which offset."""
    def __init__(self, binary):
        self.text, self.la, self.ln = {}, [], []; pend = []
        for l in open(binary + ".hex"):
            if m := re.match(r"; ([\w.$]+):$", l): pend.append(m[1])
            elif m := re.match(r"([0-9a-f]+): (?:[0-9a-f]{2} ){4} ; (.*)", l):
                a = int(m[1], 16); self.text[a] = m[2]
                for n in pend: self.la.append(a); self.ln.append(n)
                pend = []
    def label(self, a): i = bisect.bisect_right(self.la, a) - 1; return self.ln[i] if i >= 0 else "?"
    def at(self, name): return self.la[self.ln.index(name)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("top", "lines", "count")); ap.add_argument("binary"); ap.add_argument("labels", nargs="*")
    ap.add_argument("--res", default="1280x720"); ap.add_argument("--move", action="store_true"); ap.add_argument("--frames", type=int, default=240); ap.add_argument("--event", type=lambda x: int(x, 0), default=0x11)
    ap.add_argument("--period", type=int, default=1000003); ap.add_argument("--n", type=int, default=60); ap.add_argument("--scene"); ap.add_argument("--min", type=float, default=0); o = ap.parse_args()
    sc = o.scene.split() if o.scene else None; rs = bench.res(o.res)
    if o.mode == "count":
        t, r = count(o.binary, rs, o.move, o.frames, sc); print(bench.line(r)); px = rs[0] * rs[1]
        for k, v in t.items(): print(f"  {k:16s} {v / 1e6:10.3f} M per frame  {v / px:9.2f} per pixel")
        print(f"  instructions per cycle {t['instructions'] / t['cycles']:.2f}"); return
    ip, base, r, lost = sample(o.binary, rs, o.move, o.frames, o.event, o.period, sc); L = Listing(o.binary); off = ip - base; print(bench.line(r), f" {len(ip)} samples, {lost} lost"); T = len(ip)
    u, c = np.unique(off, return_counts=True); hit = dict(zip(u.tolist(), c.tolist()))
    if o.mode == "top":
        by = {}
        for a, n in hit.items(): k = L.label(a); by[k] = by.get(k, 0) + n
        for k, n in sorted(by.items(), key=lambda x: -x[1])[:o.n]: print(f"{n / T * 100:6.2f} %  {k}")
    else:
        a, e = L.at(o.labels[0]), L.at(o.labels[1]) if len(o.labels) > 1 else 1 << 40; lab = dict(); [lab.setdefault(x, []).append(n) for x, n in zip(L.la, L.ln)]; tot = 0
        for x in sorted(L.text):
            if a <= x < e:
                n = hit.get(x, 0); tot += n
                for l in lab.get(x, []): print(f"        {l}:")
                if n / T * 100 >= o.min: print(f"{n / T * 100:6.2f}  {x:05x}  {L.text[x]}")
        print(f"{tot / T * 100:.2f} % of all samples")


if __name__ == "__main__": main()
