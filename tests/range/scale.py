#!/usr/bin/env python3
"""
How the frame time grows: sweeps over resolution, cores, triangles, objects and lights, with generated scenes. Prints every point, writes JSON and charts.

    NEON3D_PROF=1 NEON3D_OUT=/tmp/a python3 scripts/emit_m1_hex.py
    python3 tests/range/scale.py /tmp/a out_dir [resolution cores triangles objects lights]
    python3 tests/range/scale.py chart out_dir docs/images/scaling.png        # draws what is in out_dir

Each point is the median of three separate runs, taken in rounds (all points, then all points again), so that a warming machine doesn't tilt the curve.
Watts are only reported on battery power.
"""
import json, math, os, re, struct, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import measure, p99
from harness import ROOT
R0 = (1280, 720); FPS = ["--fps", "--fx-ultra"]


def lua(d, name, src):
    l = os.path.join(d, name); open(l + ".lua", "w").write(src)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/luac_nlua.py"), l + ".lua", l + ".nlua"], check=True, stdout=subprocess.DEVNULL); return l + ".nlua"


def sphere_scene(d, tris):
    """Spheres in a 3 x 3 pattern, `tris` triangles in total, 60 % of the picture."""
    m = max(3, round(math.sqrt(tris / 9 / 4))); n = 2 * m; p = os.path.join(d, f"s{tris}.obj")
    th, ph = np.linspace(0, math.pi, m + 1), np.linspace(0, 2 * math.pi, n + 1); st = np.sin(th)[:, None]
    s = np.stack([st * np.cos(ph), np.cos(th)[:, None] * np.ones(n + 1), st * np.sin(ph)], 2).reshape(-1, 3); w = n + 1; f = []
    for i in range(m):
        for j in range(n): a = i * w + j; f += [(a, a + 1, a + w + 1), (a, a + w + 1, a + w)]
    f = np.array(f) + 1; uv = np.stack(np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1)), 2).reshape(-1, 2)
    with open(p, "w") as o:
        for k in range(9):
            c = np.array([(k % 3 - 1) * 1.5, (k // 3 - 1) * 1.1 + .1, 0]); o.write(f"o part_{k}\n")
            o.write("".join("v %.5f %.5f %.5f\n" % tuple(v) for v in s * .62 + c)); o.write("".join("vt %.5f %.5f\n" % tuple(v) for v in uv))
            o.write("".join("f %d/%d %d/%d %d/%d\n" % (a, a, b, b, c_, c_) for a, b, c_ in f + k * len(s)))
    return [p, "--spin", "0.3"], len(f) * 9


def box_scene(d, n, awake=True):
    """n crates of 30 cm in a tight block that is flung apart, all awake and touching while it is measured (at rest they sleep and cost nothing)."""
    v, t, f, recs = [], [], [], []; h = .15; rng = np.random.default_rng(5)
    def box(c, e, o):
        b = len(v)
        for ax in range(3):
            for sg in (-1, 1):
                q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; k = len(v)
                for a, b_ in q: x = [0, 0, 0]; x[ax] = sg; x[(ax + 1) % 3] = a; x[(ax + 2) % 3] = b_; v.append([c[i] + x[i] * e[i] for i in range(3)]); t.append(((a + 1) / 2, (b_ + 1) / 2))
                f.append((o, k, k + 1, k + 2) if sg > 0 else (o, k, k + 2, k + 1)); f.append((o, k, k + 2, k + 3) if sg > 0 else (o, k, k + 3, k + 2))
        return b
    side = max(1, math.ceil(math.sqrt(n / 5)))
    for i in range(n):
        x, z, y = (i % side - (side - 1) / 2) * .32, 6 + (i // side % side) * .32, h + .02 + (i // (side * side)) * .31; j = rng.uniform(-.01, .01, 2); vel = rng.uniform(-1.5, 1.5, 3); c = (x + j[0], y - 1.95, z + j[1])
        b = box(c, (h,) * 3, i); recs.append(struct.pack("<4I4f4f4f4f4f4f", 15, 1, b, 24, *c, 1, 0, 0, 0, 1, *vel, 1 / 12, 0, 0, 0, .2, h, h, h, 0, 12, .5, .5, .5))
    box((0, -2.05, 12), (12, .1, 14), n); nf = len(f)
    o, e = os.path.join(d, f"b{n}.obj"), os.path.join(d, f"b{n}.ecs")
    with open(o, "w") as w:
        w.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in v) + "".join("vt %.5f %.5f\n" % x for x in t)); last = -1
        for k, a, b, c in f:
            if k != last: w.write(f"o part_{k}\n"); last = k
            w.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
    open(e, "wb").write(struct.pack("<4I2f2I", 0x5343454E, n, n, 0, -9.81, -1.95, 1, 0) + b"".join(recs))
    return [o, *FPS, "--ecs", e, "--lua", lua(d, "idle", "function on_update(dt, t)\nend\n")], nf


def light_scene(d, n, spread):
    """The range with its own lamps replaced by n equal ones along the hall: spread = radius 3 m each, else 9 m (nearly every tile sees every lamp)."""
    src = open(os.path.join(ROOT, "scripts/range_game.lua")).read(); r = 3.0 if spread else 9.0
    src = src.replace("function update_lights(dt)", f"""function update_lights(dt)
    light.count({max(1, n)})
    light.set_color(0, 0, 0, 0)
    for i = 0, {n - 1} do
        light.set_pos(i, (i % 4) * 2.6 - 3.9, 2.6, 4 + math.floor(i / 4) * 4.2, {r})
        light.set_color(i, 4, 4, 4)
    end
end
function update_lights_off(dt)""", 1)
    from harness import SCENE
    s = list(SCENE); s[s.index("--lua") + 1] = lua(d, f"l{n}{spread}", src); return s, None


def points(d, what):
    if what == "resolution": return [(w * h / 1e6, dict(res=(w, h), scene=None)) for w, h in ((640, 360), (1280, 720), (1920, 1080), (2560, 1440), (3200, 1800), (3840, 2160))]
    if what == "cores": return [(j, dict(threads=j, scene=None)) for j in (1, 2, 4, 6, 8, 11, 14, 17)]
    if what == "triangles": return [(n, dict(scene=s + ["--lod", "0"])) for s, n in (sphere_scene(d, t) for t in (2000, 10000, 50000, 100000, 200000, 350000, 500000))]
    if what == "objects": return [(n, dict(scene=box_scene(d, n)[0])) for n in (1, 16, 32, 64, 128, 192, 250)]
    if what == "lights": return [(n, dict(scene=light_scene(d, n, s)[0], tag=("large", "small")[s])) for s in (0, 1) for n in (1, 4, 8, 12, 16, 20)]


def sweep(binary, what, rounds=3, n=150):
    out = {}
    with tempfile.TemporaryDirectory() as d:
        pts = points(d, what)
        for k in range(rounds):
            for i, (x, o) in enumerate(pts if k % 2 == 0 else pts[::-1]):
                i = i if k % 2 == 0 else len(pts) - 1 - i
                m = measure(binary, o.get("res", R0), 0, n=min(n, 60) if o.get('threads', 17) < 6 or o.get('res', R0)[0] > 2560 else n, warm=8 if what == "objects" else 25, threads=o.get("threads", 17), scene=o["scene"]); out.setdefault(i, []).append(m)
    rows = []
    for i, (x, o) in enumerate(pts):
        ms = out[i]; med = lambda f: float(np.median([f(m) for m in ms])); names = ms[0]["phase"]
        rows.append(dict(x=x, series=o.get("tag", ""), ms=med(lambda m: np.median(m["ms"])), p99=med(lambda m: p99(m["ms"])), logic=med(lambda m: m["logic"]), serial=med(lambda m: m["serial"]), rss=med(lambda m: m["rss"]),
                         wait=med(lambda m: sum(m["wait"].values())), temp=ms[-1]["temp"], watts=ms[-1]["watts"], phase={k: med(lambda m: m["phase"].get(k, 0)) for k in names}))
        r = rows[-1]; top = sorted(r["phase"].items(), key=lambda v: -v[1])[:5]
        print(f"{what:10s} {x:10.6g} {r['series']:5s} {r['ms']:7.2f} ms  slowest 1% {r['p99']:7.2f}  logic {r['logic']:.3f}  RSS {r['rss']:5.0f}  wait {r['wait']:.2f}  " + "  ".join(f"{k} {v:.2f}" for k, v in top), flush=True)
    return rows


INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
PANELS = [("resolution", "Resolution", "million pixels", "the range, still camera"), ("cores", "Cores", "worker threads", "the range, 720p"), ("triangles", "Triangles", "thousand", "nine spheres, 720p, full mesh"),
          ("objects", "Objects", "crates, all awake and touching", "720p"), ("lights", "Lights", "lamps", "the range, 720p")]


def ticks(m, n=4):
    s = next(s for e in range(-3, 6) for k in (1, 2, 5) if (s := k * 10 ** e) * n >= m); return [s * i for i in range(int(math.ceil(m / s - 1e-9)) + 1)]


def chart(src, dst):
    """Small multiples as one picture: typical frame and slowest 1 %."""
    o, W, H = [], 560, 330; T = lambda x, y, t, sz=14, c=INK2, a="start", w=400: o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}">{t}</text>')
    def key(x, y, c, t): o.append(f'<path d="M{x} {y - 5}h22" stroke="{c}" stroke-width="2"/><circle cx="{x + 11}" cy="{y - 5}" r="4" fill="{c}"/>'); T(x + 30, y, t)
    for i, (f, title, unit, note) in enumerate(PANELS):
        rows = json.load(open(os.path.join(src, f + ".json"))); X0, Y0 = 40 + i % 2 * (W + 40), 96 + i // 2 * (H + 34); px, py, pw, ph = X0 + 44, Y0 + 40, W - 120, H - 110
        k = 1e3 if f == "triangles" else 1; names = sorted({r["series"] for r in rows}); two = len(names) > 1
        lines = [([(r["x"] / k, r["ms"]) for r in rows if r["series"] == n], c, l) for n, c, l in (("large", "#6a4ce2", "9 m reach"), ("small", "#00b894", "3 m reach"))] if two else \
                [([(r["x"] / k, r[q]) for r in rows], c, l) for q, c, l in (("p99", ORANGE, "slowest 1 %"), ("ms", BLUE, "typical"))]
        yt, xm = ticks(max(v for L, _, _ in lines for _, v in L) * 1.02), max(x for L, _, _ in lines for x, _ in L); xt = [t for t in ticks(xm, 6) if t <= xm * 1.001]
        fx, fy = (lambda x: px + x / xm * pw), (lambda y: py + ph - y / yt[-1] * ph)
        T(X0, Y0, title, 19, INK, w=600); T(X0 + 12 + len(title) * 10.5, Y0, note, 14)
        for t in yt: o.append(f'<path d="M{px} {fy(t):.1f}h{pw}" stroke="{GRID}"/>'); T(px - 8, fy(t) + 5, f"{t:g}", 13, a="end")
        T(px - 8, Y0 + 22, "ms", 13, a="end")
        for t in xt: T(fx(t), py + ph + 20, f"{t:g}", 13, a="middle")
        T(px + pw / 2, py + ph + 42, unit, 13, a="middle"); ends = []
        for L, c, l in lines:
            o.append(f'<path d="M' + "L".join(f"{fx(x):.1f} {fy(y):.1f}" for x, y in L) + f'" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            o += [f'<circle cx="{fx(x):.1f}" cy="{fy(y):.1f}" r="4" fill="{c}" stroke="#fff" stroke-width="2" paint-order="stroke"/>' for x, y in L]; ends.append([fy(L[-1][1]), L[-1][1]])
        ends.sort(); d = max(0, 17 - (ends[1][0] - ends[0][0])) / 2; ends[0][0] -= d; ends[1][0] += d
        for y, v in ends: T(px + pw + 10, y + 5, f"{v:.1f}", 14, INK)
        if two: key(X0 + 235, Y0, *lines[0][1:]); key(X0 + 365, Y0, *lines[1][1:])
    T(40, 44, "How the frame time grows", 26, INK, w=600); key(400, 42, BLUE, "typical frame"); key(560, 42, ORANGE, "slowest 1 % of frames")
    X, Y = 40 + W + 40, 96 + 2 * (H + 34); T(X, Y, "What one more costs", 19, INK, w=600)
    D = {f: json.load(open(os.path.join(src, f + ".json"))) for f, *_ in PANELS}; slope = lambda R, q="ms": np.polyfit([x["x"] for x in R], [x[q] for x in R], 1)[0]
    L = [x for x in D["lights"] if x["series"] == "large"]; M = [x for x in D["lights"] if x["series"] == "small"]; C = D["cores"]
    for j, (a, l) in enumerate(((f"{slope(D['resolution']):.1f} ms", "per million pixels"), (f"{C[0]['ms'] / C[-1]['ms']:.1f} x", f"faster with {C[-1]['x']} threads than with one"), (f"{slope(D['triangles'][2:]) * 1e5:.2f} ms", "per 100,000 triangles"),
                                (f"{D['objects'][-1]['logic']:.2f} ms", f"of physics for {D['objects'][-1]['x']} crates, on one core"), (f"{slope(L):.3f} ms", "per lamp that reaches most of the picture"), (f"{slope(M):.3f} ms", "per lamp with a 3 m reach"))):
        T(X, Y + 44 + j * 34, a, 20, INK, w=600); T(X + 112, Y + 44 + j * 34, l, 15)
    h = 96 + 3 * (H + 34) - 20; svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * W + 120}" height="{h}" font-family="Inter, Liberation Sans, sans-serif"><rect width="100%" height="100%" fill="#fff"/>' + "".join(o) + "</svg>"
    subprocess.run(["rsvg-convert", "-z", "1.5", "-o", dst, "/dev/stdin"], input=svg.encode(), check=True)


if __name__ == "__main__":
    if sys.argv[1] == "chart": chart(*sys.argv[2:4]); sys.exit()
    binary, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    for w in sys.argv[3:] or ("resolution", "cores", "triangles", "objects", "lights"): json.dump(sweep(binary, w), open(os.path.join(dst, w + ".json"), "w"), indent=1)
