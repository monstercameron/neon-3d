#!/usr/bin/env python3
"""
Play-test of the interactive shooting range: drives the real binary with key / mouse events (see harness.py) and
checks what the player would see - every number below comes from the running game's memory or its presented frames.

    python3 tests/range/test_range.py [outdir] [--only name,name] [--cpus 0-8]      (exit code 1 when a check fails)

--cpus keeps one run on those cores, so that two halves of the suite can run side by side.
"""
import argparse, re, sys
import scipy.ndimage
from harness import *

_a = argparse.ArgumentParser(); _a.add_argument("out", nargs="?"); _a.add_argument("--only"); _a.add_argument("--cpus"); _a = _a.parse_args()
OUT, ONLY = _a.out, _a.only.split(",") if _a.only else None
SRC = open(os.path.join(ROOT, "scripts/range_game.lua")).read()
ARR = re.findall(r"^local (\w+) = \{\}", SRC, re.M)
CPUS = set(range(int(_a.cpus.split("-")[0]), int(_a.cpus.split("-")[1]) + 1)) if _a.cpus else None
TESTS, FAILS, G = [], [], None
def test(f): TESTS.append(f); return f
def arr(g, n): return np.array(g.f32(OFF_LUA_VM + 0x10000 + ARR.index(n) * 1024, 256))
def kinds(g): return (g.ents()["mask"] >> 10) & 63
def of(g, *k): kk = kinds(g); return [int(i) for i in np.nonzero(np.isin(kk, k))[0]]
def check(ok, what): print(f"   {'PASS' if ok else 'FAIL'}  {what}"); ok or FAILS.append(what); return ok
def snap(g, name):
    if OUT: os.makedirs(OUT, exist_ok=True); g.png(os.path.join(OUT, name + ".png"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from luac_nlua import LuaCompiler
from gen_elevenlabs_sfx import loudest
_c = LuaCompiler(SRC); _c.compile(); GLOB = _c.globals
def glob(g, n): return g.f32(OFF_LUA_VM + GLOB[n] * 4)
def ammo(g): return g.stu(0x790), g.stu(0x794)
def shoot(g, e, dy=0.0, aim=True, settle=.25):
    """Aim down sights at the live position of entity e, correct for its motion, fire once."""
    if aim: g.button(1, 273); g.run(.35)
    for _ in range(4): p = g.ent(e)["pos"]; g.look_at(p[0], p[1] + dy, p[2])
    g.click(); g.run(settle)
    if aim: g.button(0, 273)
def mass(g): return np.frombuffer(g.rd(OFF_ECS_COMP + 0x19000, 256 * 16), np.float32).reshape(256, 4)
def debris(g): k = kinds(g); t = arr(g, "tm")[:len(k)]; return int(((k >= 32) & (t > 0)).sum())

def ang(q): return 2 * math.degrees(math.atan2(math.hypot(q[0], q[1], q[2]), abs(q[3])))
def near(g, ids, x, z): p = g.ents()["pos"]; return min(ids, key=lambda i: math.hypot(p[i][0] - x, p[i][2] - z))
def intact(g, ids): s = arr(g, "st"); p = g.ents()["pos"]; return [i for i in ids if s[i] == 0 and p[i][1] > -5]


@test
def rest(g):
    """Props stand still on their own; only the machines move."""
    p0 = g.ents()["pos"].copy(); g.run(4); e = g.ents(); k = kinds(g); d = np.linalg.norm(e["pos"] - p0, axis=1)
    belt = (p0[:, 0] < -3.6) & (p0[:, 2] < 10.9) & (p0[:, 1] > -.2)
    loose = np.nonzero((k >= 1) & (k <= 13) & ~belt | np.isin(k, (23, 26, 27, 28)))[0]
    check(d[loose].max() < .03, f"{len(loose)} loose props stay put for 4 s (worst drift {d[loose].max()*100:.1f} cm, entity {loose[d[loose].argmax()]} kind {k[loose[d[loose].argmax()]]})")
    check(len(loose) >= 40 and len(set(k[loose])) >= 12, f"{len(loose)} shootable props of {len(set(k[loose]))} kinds"); snap(g, "rest")


@test
def move(g):
    """Walk, strafe, sprint, crouch, jump, collide."""
    def speed(keys, t=.8): g.run(.4, keys); a = g.player(); [g.key(k, 1) for k in keys.split("+")]; g.run(.3); a = g.player(); g.run(t); b = g.player(); [g.key(k, 0) for k in keys.split("+")]; g.run(.3); return math.hypot(b[0] - a[0], b[2] - a[2]) / t
    g.walk_to(0, 2.2); g.look_to(math.pi, 0); w = speed("W", .3); g.walk_to(0, -2.2, .12); g.look_to(0, 0); sp = speed("W+SHIFT", .4); check(2.8 < w < 3.6, f"walk {w:.2f} m/s"); check(sp > 5, f"sprint {sp:.2f} m/s")
    g.walk_to(0, 0); g.look_to(0, 0); y0 = g.player()[1]; g.key("SPACE", 1); g.step(); g.key("SPACE", 0); ys = []; g.run(1.2, each=lambda g, i: ys.append(g.player()[1])); check(max(ys) - y0 > .6 and abs(ys[-1] - y0) < .02, f"jump rises {max(ys)-y0:.2f} m and lands")
    g.key("CTRL", 1); g.run(.5); yc = g.player()[1]; g.key("CTRL", 0); g.run(.5); check(y0 - yc > .2, f"crouch lowers the eye {y0-yc:.2f} m")
    g.walk_to(-2, 3.0); g.look_to(0, 0); g.run(1.5, "W"); z = g.player()[2]; check(z < 4.5, f"the table blocks the way (z = {z:.2f})")
    route = [(0, 2.3), (0, 6.2), (-1.6, 7.5), (-5.6, 8.0), (-6.5, 12.9), (-1.9, 11.0), (-1.9, 14.0), (0, 18.0), (-3.7, 17.4), (-1.0, 23.2), (3.5, 26.2), (5.6, 19.5), (5.8, 14.1), (5.9, 9.3), (2.0, 7.4), (0, 4.8), (0, 0), (3.6, -1.5), (-3.6, -1.5), (0, 0)]
    ok = [g.walk_to(*q, sprint=i % 2 == 0, timeout=9) for i, q in enumerate(route)]; miss = [q for q, o in zip(route, ok) if not o]
    check(not miss, f"walked the whole hall: {sum(ok)}/{len(ok)} way-points{' missed ' + str(miss) if miss else ''}"); check(g.p.poll() is None and np.isfinite(g.player()).all(), "no crash, finite state")


@test
def sights(g):
    """Aiming down sights: the front post covers the point of impact."""
    g.run(1.7); f = g.st(0x7B8); g.look_at(0, 1.0, 28.5); snap(g, "hip"); g.button(1, 273); g.run(.6); z = g.st(0x7B8); check(z > 1.3 and glob(g, "ads") == 1, f"zoom {f:.2f} -> {z:.2f}, ads = {glob(g,'ads'):.2f}")
    im = g.rgb().astype(int); h, w, _ = im.shape; c = im[h//2-14:h//2+18, w//2-14:w//2+14]; c = np.minimum(c[..., 1] - c[..., 0], c[..., 1] - c[..., 2]); ys, xs = np.unravel_index(np.argsort(c.ravel())[-4:], c.shape); snap(g, "ads")      # the green dot on the post
    check(abs(xs.mean() - 14) < 4 and abs(ys.mean() - 14) < 7 and c.max() > 2, f"lit front post sits on the point of aim (dx = {xs.mean()-14:.1f} px, dy = {ys.mean()-14:.1f} px)")
    g.button(0, 273); g.run(.5); check(glob(g, "ads") < .02, "releases back to the hip")
sights.extra = ("--grade", "off")       # the check looks for the green dot; the film grade turns it teal, like the wall behind it


@test
def magazine(g):
    """15 rounds, empty and tactical reloads with their own clips."""
    g.run(1.7); g.look_at(0, 1.2, 29.2); check(ammo(g) == (15, 60), f"starts with {ammo(g)}")
    n = 0
    for _ in range(15): g.click(); g.run(.14); n += 1
    m = ammo(g); check(m[0] == 0, f"{n} shots empty the magazine: {m}")
    fr = []; t0 = None
    for i in range(300):
        g.step(); r = glob(g, "reload_t")
        if r > 0 and t0 is None: t0 = i
        if r > 0 and i % 18 == 0: fr.append(g.rgb())
        if t0 is not None and r == 0: break
    check(t0 is not None and ammo(g) == (15, 45), f"reloads by itself in {(i-(t0 or 0))/60:.2f} s -> {ammo(g)}")
    if OUT and fr: sheet(fr[:9], 3, os.path.join(OUT, "reload_empty.png"), 2)
    g.click(); g.run(.2); g.click(); g.run(.6); g.tap("R"); fr = []; g.run(1.2, each=lambda g, i: i % 12 == 0 and fr.append(g.rgb())); mid = glob(g, "reload_t"); g.run(2.0); check(mid > 0 and ammo(g) == (15, 43), f"tactical reload on R -> {ammo(g)}")
    d = np.abs(fr[0].astype(int) - fr[-1]).mean(); check(d > 1.0, f"the reload animates (frame difference {d:.1f})")
    if OUT: sheet(fr[:6], 3, os.path.join(OUT, "reload_tactical.png"), 2)


@test
def feel(g):
    """The gun answers the same way at 30 and at 60 frames a second."""
    g._configure(640, 360); g.run(1.7); r = []
    for hz in (30, 60):
        g.hz = hz; g.next_t = 0; g.look_to(0, 0); g.run(.6); sway = 0                      # a steady turn of 2 rad/s
        for _ in range(hz // 2): g.mouse(2 / hz / .0022, 0); g.step(); sway = max(sway, abs(glob(g, "sway_x")))
        g.run(.5); g.look_to(0, 0); g.run(.6); a = ammo(g)[0]                              # twelve clicks in a second
        for i in range(hz):
            now, was = i * 12 / hz % 1 < .5, (i - 1) * 12 / hz % 1 < .5 and i > 0
            if now != was: g.button(int(now))
            g.step()
        g.button(0); g.run(.3); shots = a - ammo(g)[0]; g.run(.8); g.button(1, 273); t = 0
        while glob(g, "ads") < 1 and t < hz: g.step(); t += 1
        g.button(0, 273); g.run(.4); r.append((sway, shots, t / hz)); g.tap("R"); g.run(.2); t = 0
        while glob(g, "reload_t") > 0 and t < 3 * hz: g.step(); t += 1
    (s0, n0, a0), (s1, n1, a1) = r
    check(abs(s1 / s0 - 1) < .06, f"sway in a turn {s0:.4f} / {s1:.4f}"); check(min(n0, n1) >= 11, f"12 clicks in a second -> {n0} / {n1} shots"); check(max(a0, a1) < .22, f"aiming takes {a0*1000:.0f} / {a1*1000:.0f} ms")
    g.hz = 60; g.next_t = 0; g.walk_to(0, 0); g.look_to(0, .05); g.run(.4); p0 = np.array(g.player()[3:]); g.tap("G"); d = []
    g.run(3.0, each=lambda g, i: d.append(np.array(g.player()[3:]) - p0)); d = np.abs(np.array(d)) * 1000; check(d.max() > 3 and d[-1].max() < .3, f"a blast shakes the view by {d.max():.1f} mrad and leaves the aim alone ({d[-1].max():.2f})")


@test
def breakables(g):
    """Glass, ceramic, wood, card and lanterns shatter into their own debris; metal keeps its shape and is knocked about."""
    g.run(1.7)
    for k, nm in ((1, "green bottle"), (2, "amber bottle"), (3, "blue bottle"), (5, "vase"), (6, "terracotta pot"), (26, "lantern")):
        ids = [i for i in intact(g, of(g, k)) if g.ents()["pos"][i][2] < 6]
        if not ids: check(False, f"no {nm} on the front tables"); continue
        s0, d0 = g.score(), debris(g); e = ids[0]; g.walk_to(float(np.clip(g.ent(e)["pos"][0] * .5, -2.4, 2.4)), 1.6)
        shoot(g, e, settle=.12); snap(g, "break_" + nm.replace(" ", "_")); g.run(.15); check(arr(g, "st")[e] == 1 and debris(g) - d0 >= 5 and g.score() > s0, f"{nm}: gone, {debris(g)-d0} pieces, +{g.score()-s0} pts")
        if ammo(g)[0] < 4: g.tap("R"); g.run(3)
    g.walk_to(-2.0, 11.4); e = max(of(g, 10), key=lambda i: g.ents()["pos"][i][0] if g.ents()["pos"][i][2] > 13 else -99); hits = 0
    while arr(g, "st")[e] == 0 and hits < 6: shoot(g, e, settle=.3); hits += 1
    check(arr(g, "st")[e] == 1 and 2 <= hits <= 4, f"wood crate splinters after {hits} hits")
    g.run(1.5); p = g.ents(); k = kinds(g); t = arr(g, "tm")[:len(k)]; act = (k >= 32) & (t > 0); low = p["pos"][act][:, 1]
    check(act.sum() > 5 and low.min() > -1.35, f"{act.sum()} shards came to rest on surfaces (lowest y {low.min():.2f}, floor -1.25)")


@test
def cans_and_metal(g):
    """Cans hop, spin and spray; drums, cases, cones and crates shove by mass."""
    g.run(1.7); e = [i for i in of(g, 7) if g.ents()["pos"][i][2] < 6][0]; p0 = g.ent(e)["pos"].copy(); g.walk_to(-1, 1.6); y = []; sp = []
    shoot(g, e, settle=.02); snap(g, "can"); g.run(1.0, each=lambda g, i: (y.append(g.ent(e)["pos"][1]), sp.append(np.linalg.norm(g.ent(e)["ang"][:3]))))
    check(max(y) - p0[1] > .12 and max(sp) > 4, f"can hops {max(y)-p0[1]:.2f} m, spins {max(sp):.0f} rad/s"); d = g.ent(e)["pos"] - p0; check(np.linalg.norm(d) > .25, f"can ends {np.linalg.norm(d):.2f} m away")
    res = {}
    for k, nm in ((9, "drum"), (27, "case"), (13, "cone")):
        ids = of(g, k); g.walk_to(-.2, 2.6); e = near(g, ids, -1.6 if k != 9 else -4, 5.0); p0 = g.ent(e)["pos"].copy(); shoot(g, e); g.run(1.2); q = g.ent(e); res[nm] = float(np.linalg.norm(q["pos"] - p0))
    m = {nm: mass(g)[of(g, k)[0]][0] for k, nm in ((9, "drum"), (27, "case"), (13, "cone"))}
    check(res["cone"] > res["drum"] and res["cone"] > .004 and res["drum"] < .05 and res["case"] < .05, "one round against real weight: " + ", ".join(f"{a} ({m[a]:.0f} kg) moves {b*100:.1f} cm" for a, b in res.items()))
    ids = of(g, 11); p0 = g.ents()["pos"][ids].copy(); g.walk_to(-.4, 4.4); e = max(ids, key=lambda i: g.ent(i)["pos"][1])
    for _ in range(4): shoot(g, e, dy=.08, settle=.35)
    g.run(1.5); d = np.linalg.norm(g.ents()["pos"][ids] - p0, axis=1); check(d.max() < .10 and mass(g)[ids[0]][0] > 20, f"a stack of {mass(g)[ids[0]][0]:.0f} kg ammunition crates shrugs off four rounds (moves {d.max()*100:.1f} cm)"); snap(g, "crates")


@test
def propane(g):
    """A punctured bottle vents fire, blows up, throws and chains to its neighbours."""
    g.run(1.7); g.walk_to(.4, 0); ids = of(g, 8); e = near(g, ids, 2.8, 4.8); st0 = arr(g, "st"); near_ids = [i for i in of(g, 1, 2, 3, 7) if g.ents()["pos"][i][2] < 6 and g.ents()["pos"][i][0] > .5]; p0 = g.ents()["pos"].copy(); s0 = g.score()
    shoot(g, e, settle=.05); check(arr(g, "st")[e] == 2, "hole vents: fuse lit"); g.run(.25); snap(g, "propane_jet"); t = 0
    while arr(g, "st")[e] == 2 and t < 90: g.step(); t += 1
    for i in range(3): g.run(.06); snap(g, f"propane_blast_{i}")
    g.run(1.2); s1 = arr(g, "st"); p1 = g.ents()["pos"]; gone = [i for i in near_ids if s1[i] == 1]; moved = [i for i in near_ids if s1[i] == 0 and np.linalg.norm(p1[i] - p0[i]) > .3]
    check(s1[e] == 1 and len(gone) >= 2, f"explodes {t/60+.3:.2f} s later; {len(gone)} bottles shattered, {len(moved)} cans thrown, +{g.score()-s0} pts"); chain = [i for i in ids if i != e and s1[i] in (1, 2)]; check(len(chain) >= 1, f"chain reaction reached {len(chain)} more propane bottles"); snap(g, "propane_after")


@test
def steel(g):
    """Rack plates, gongs, bullseye, rail targets, wheel and silhouettes answer in their own way."""
    g.run(1.7); g.walk_to(-.4, 3.6); s = g.score
    g.button(1, 273); g.run(.4)
    e = of(g, 15)[0]; a = s(); shoot(g, e, aim=False, settle=.02); m = []; g.run(1.5, each=lambda g, i: m.append(ang(g.ent(e)["rot"]))); check(s() > a and np.ptp(m) > 6, f"gong swings through {np.ptp(m):.0f} deg, +{s()-a}")
    e = of(g, 15)[1]; g.run(4); a = s(); p = g.ent(e)["pos"]; m = []; g.look_at(p[0], p[1] + .45, p[2]); g.click(); g.run(1.5, each=lambda g, i: m.append(ang(g.ent(e)["rot"]))); check(0 < s() - a < 100 and np.ptp(m) > 1.5, f"a round into the chain swings its gong {np.ptp(m):.1f} deg, +{s()-a}")
    e = of(g, 16)[0]; a = s(); x = []; g.run(3, each=lambda g, i: x.append(g.ent(e)["pos"][0])); check(np.ptp(x) > .3, f"bullseye swings {np.ptp(x):.2f} m on its own"); z0 = g.ent(e)["pos"][2]; shoot(g, e, aim=False, settle=.02); z = []; g.run(1, each=lambda g, i: z.append(g.ent(e)["pos"][2])); check(s() > a and max(z) - z0 > .03, f"hit pushes it {max(z)-z0:.2f} m downrange, +{s()-a}")
    for e, nm in zip(of(g, 18), ("front", "rear")):
        x = []; a = s(); g.run(4.5, each=lambda g, i: x.append(g.ent(e)["pos"][0])); shoot(g, e, aim=False, settle=.35); f = ang(g.ent(e)["rot"]); snap(g, f"rail_{nm}"); g.run(3.2); b = ang(g.ent(e)["rot"]); check(np.ptp(x) > .8 and s() > a and f > 40 and b < 15, f"{nm} rail target travels {np.ptp(x):.2f} m, folds {f:.0f} deg when hit, returns to {b:.0f}")
    if ammo(g)[0] < 7: g.button(0, 273); g.tap("R"); g.run(3); g.button(1, 273); g.run(.4)
    v0 = glob(g, "wheel_v"); hub = g.ent(of(g, 21)[0])["pos"]; d = of(g, 20); hpv = arr(g, "hp"); red = [i for i in d if hpv[i] == 1]; a = s()
    def hit_disc(ids):
        for _ in range(6):
            e = ids[0]; p = g.ent(e)["pos"]; w = glob(g, "wheel_v") / 60 * 3; r = p - hub; q = hub + np.array([r[0] * math.cos(w) + r[1] * math.sin(w), r[1] * math.cos(w) - r[0] * math.sin(w), 0]); g.look_at(q[0], q[1], p[2]); v = glob(g, "wheel_v"); g.click(); g.run(.2)
            if abs(glob(g, "wheel_v") - v) > .12: return v, glob(g, "wheel_v")
        return v, v
    v = hit_disc(red); snap(g, "wheel"); check(v[1] > v[0] + .15, f"red disc drives the wheel {v[0]:.1f} -> {v[1]:.1f} rad/s"); g.run(.3)
    if ammo(g)[0] < 7: g.button(0, 273); g.tap("R"); g.run(3); g.button(1, 273); g.run(.4)
    v = hit_disc([i for i in d if hpv[i] == 0]); check(v[1] < v[0] - .15, f"white disc brakes it {v[0]:.1f} -> {v[1]:.1f} rad/s")
    g.button(0, 273); g.tap("R"); g.run(3.2); g.walk_to(-.5, 8.0); g.button(1, 273); g.run(.4)
    e = of(g, 22)[0]; a = s(); shoot(g, e, dy=.2, aim=False, settle=.9); f = ang(g.ent(e)["rot"]); snap(g, "silhouette"); g.run(4.5); check(s() > a and f > 70 and ang(g.ent(e)["rot"]) < 5, f"silhouette drops {f:.0f} deg, stands up again")
    g.button(0, 273); g.walk_to(4.9, 8.6); g.button(1, 273); g.run(.4); e = of(g, 14)[2]; a = s(); shoot(g, e, dy=-.2, aim=False, settle=.02); m = []; g.run(1.5, each=lambda g, i: m.append(ang(g.ent(e)["rot"]))); snap(g, "plates"); check(s() > a and max(m) > 5, f"rack plate kicks {max(m):.0f} deg against its board and settles, +{s()-a}")


@test
def ballistics(g):
    """Bullets, brass and slugs are entities: flight time, momentum loss through targets, falling, bouncing, coming to rest."""
    g.run(1.5); B, C, S = of(g, 39), of(g, 48), of(g, 49); live = lambda ids: [i for i in ids if g.ents()["pos"][i][1] > -5]
    check(len(B) >= 4 and len(C) >= 10 and len(S) >= 5 and abs(mass(g)[B[0]][0] - .008) < 1e-4, f"{len(B)} bullet, {len(C)} case and {len(S)} slug entities")
    g.look_at(.3, .6, 30.6); g.click(); zs = []; by = []; sy = []; hit = None
    for f in range(170):
        g.step(); P = g.ents()["pos"]; b, c, s = live(B), live(C), live(S)
        if b: zs.append(float(P[b[0]][2]))
        if s and hit is None: hit = f
        if c: by.append(float(P[c[0]][1]))
        if s: sy.append(float(P[s[0]][1]))
    dz = np.diff(zs); check(len(zs) >= 2 and 5 < dz.max() < 7 and hit is not None and 4 <= hit <= 8, f"the round covers {dz.max():.1f} m per frame and reaches the back wall after {hit} frames")
    k = int(np.argmin(by[:70])); lo = min(by); check(-1.26 < lo < -1.2 and max(by[k:]) - lo > .05 and abs(by[-1] - by[-5]) < .01, f"brass falls {by[0]-lo:.2f} m, bounces {max(by[k:])-lo:.2f} m and lies still at y = {by[-1]:.2f}")
    rest = -1.26 < sy[-1] < -1.2 or -.72 < sy[-1] < -.68; check(rest and abs(sy[-1] - sy[-5]) < .01 and sy[0] > 0, f"the flattened slug drops from {sy[0]:.2f} to the floor or the sill of the bullet trap ({sy[-1]:.2f})"); snap(g, "ballistics")
    for i in range(12): g.click(); g.run(.16)
    g.run(1.5); check(len(live(C)) == 12 and all(-1.26 < g.ents()["pos"][i][1] < .2 for i in live(C)), f"{len(live(C))} spent cases lie around the shooter"); g.look_at(.9, -1.25, .5); g.run(.4); snap(g, "brass")

@test
def muzzle(g):
    """The flash adds light: no lamp goes out while it burns, hip or aimed, and the aimed flash shows over the slide."""
    g.run(1.7); g.look_to(0, -.1); g.run(.3); beam = lambda: g.rgb()[40:110, 300:980].astype(float).mean(); base = beam(); d = []
    g.click(); [(g.step(), d.append(beam())) for _ in range(12)]; check(min(d) > base * .93, f"the steel overhead never dims after a shot ({min(d)/base*100:.0f} % of its idle brightness)")
    g.button(1, 273); g.look_at(0, 1.0, 28.5); g.run(.8); hot = lambda: int(((im := g.rgb()[200:380, 520:760].astype(int))[..., 0] > 235).__and__(im[..., 2] < 150).sum()); a = hot(); g.button(1); g.step(); b = hot(); g.button(0); snap(g, "ads_flash"); check(b > a + 60, f"aimed flash: {b - a} blazing pixels round the front sight")


@test
def shockwave(g):
    """The blast travels: things react when the front reaches them, near ones first."""
    g.run(1.7); g.walk_to(.4, 0); e = near(g, of(g, 8), 2.8, 4.8); P0 = g.ents()["pos"].copy(); c = P0[e].copy(); shoot(g, e, settle=.05)
    while arr(g, "st")[e] == 2: g.step()
    ids = [i for i in of(g, 7, 1, 2, 3, 27, 6) if P0[i][2] < 6 and P0[i][1] > -1.2]; dist = np.linalg.norm(P0[ids] - c, axis=1); when = {}
    for f in range(12):
        P = g.ents()["pos"]
        for i, d in zip(ids, dist):
            if i not in when and np.linalg.norm(P[i] - P0[i]) > .004: when[i] = f
        g.step()
    n = [when[i] for i, d in zip(ids, dist) if i in when and d < 1.5]; m = [when[i] for i, d in zip(ids, dist) if i in when and 3.5 < d < 5]
    check(n and m and min(m) >= min(n) + 3, f"near props (< 1.5 m) move after {min(n) if n else '-'} frames, the far table (4 m) after {min(m) if m else '-'}")
    snap(g, "shockwave")

@test
def containment(g):
    """Nothing leaves the hall, whatever goes off; crates are a wall; the floor is one floor."""
    g.run(1.7); worst = 0; out = 0
    for r in range(3):
        g.walk_to(0, .5); [(g.look_at(x, .4, 4.8), g.tap("G"), g.run(1.0)) for x in (1.9, -1.9, 0, 1.5)]
        for f in range(50):
            g.step(); e = g.ents(); act = (e["flag"] == 1) & (e["pos"][:, 1] > -5); P = e["pos"][act]; v = np.linalg.norm(e["vel"][act][:, :3], axis=1); worst = max(worst, float(v.max()) if len(v) else 0)
            out = max(out, int(((P[:, 1] > 3.1) | (np.abs(P[:, 0]) > 7.9) | (P[:, 2] < -3.4) | (P[:, 2] > 31.0)).sum()))
        g.tap("X"); g.run(.5)
    check(out == 0 and worst < 40, f"twelve grenades: {out} bodies outside the hall, fastest fragment {worst:.0f} m/s")
    g.walk_to(-.75, 7.14); g.look_to(math.pi / 2, 0); y = []; g.run(1.5, "W", each=lambda g, i: y.append(g.player()[1])); check(max(y) < .55, f"walking into the crate stack stops you (eye {max(y):.2f})")
    g.walk_to(0, 18); d = []
    for p in np.linspace(-.05, .3, 7): g.look_to(0, float(p)); g.run(.25); im = g.rgb().astype(float)[640:718, 60:560]; d.append(float((im[..., 2] - im[..., 0]).mean()))
    check(max(d) - min(d) < 9, f"the floor keeps its look through a pitch sweep (tint spread {max(d)-min(d):.1f})")

@test
def conveyor(g):
    """Belt carries real bodies, drops them into the bin and feeds them back."""
    g.run(1); p0 = g.ents()["pos"].copy(); k = kinds(g); items = [i for i in range(len(k)) if k[i] in (1, 2, 3, 7, 12) and p0[i][0] < -3.6 and p0[i][2] < 10.9 and p0[i][1] > -.2]; g.run(2); p1 = g.ents(); v = (p1["pos"][items] - p0[items])[:, 0] / 2; on = [i for i in items if p1["pos"][i][1] > -.2]
    up = [ang(p1["rot"][i]) if False else abs(1 - 2 * (p1["rot"][i][0] ** 2 + p1["rot"][i][2] ** 2)) for i in on if k[i] != 12]; check(len(items) >= 7 and abs(np.median(v) - .42) < .04, f"{len(items)} objects ride at {np.median(v):.2f} m/s"); check(min(up) > .95, f"bottles and cans stay upright (min up.y {min(up):.2f})")
    seen = {i: 0 for i in items}; last = {i: p1["pos"][i][0] for i in items}
    def w(g, n):
        if n % 6: return
        p = g.ents()["pos"]
        for i in items:
            if p[i][0] < last[i] - 1.5 and p[i][1] > -.3: seen[i] += 1
            last[i] = p[i][0]
    g.run(24, each=w); check(sum(seen.values()) >= 8, f"{sum(seen.values())} items recirculated in 24 s"); on = sum(1 for i in items if g.ent(i)["pos"][1] > -.2); check(on >= 5, f"belt still populated: {on} items"); snap(g, "conveyor")
    g.walk_to(-4.6, 8.3); e = max((i for i in items if g.ent(i)["pos"][1] > -.2 and k[i] < 5), key=lambda i: -abs(g.ent(i)["pos"][0] + 5.2)); s0 = g.score(); shoot(g, e, settle=.1); snap(g, "conveyor_hit"); check(arr(g, "st")[e] in (1, 3) and g.score() > s0, "a moving bottle can be shot off the belt")


@test
def toys(g):
    """Moon gravity, grenade, push and range reset."""
    g.run(1.5); g.tap("V"); p0 = g.ents()["pos"].copy(); g.run(1.2); p = g.ents()["pos"]; k = kinds(g); li = [i for i in of(g, 1, 2, 3, 7, 6) if p0[i][2] < 6]; r = (p[li] - p0[li])[:, 1].max(); check(r > .1, f"a nudge in moon gravity lifts props {r:.2f} m"); snap(g, "moon"); g.tap("V"); g.run(1.5)
    s0 = g.score(); g.walk_to(0, .5); g.look_at(-1.9, -.5, 4.8); g.tap("G"); g.run(.3); snap(g, "grenade"); G = of(g, 30); y = []; g.run(1.1, each=lambda g, i: y.extend(float(v) for v in g.ents()["pos"][G][:, 1] if v > -5)); check(min(y) > -1.26, "the grenade flies, bounces and rolls as a body before it goes off"); g.run(1.5); check(g.score() > s0 or np.linalg.norm(g.ents()["pos"][li] - p[li], axis=1).max() > .3, "grenade wrecks the table"); g.click(); g.run(.3)
    g.tap("X"); g.run(1.0); p1 = g.ents()["pos"]; d = np.linalg.norm(p1[li] - p0[li], axis=1); check(g.score() == 0 and d.max() < .06 and ammo(g) == (15, 60), f"X resets the range (props back within {d.max()*100:.1f} cm, score {g.score()}, ammo {ammo(g)})")


@test
def picture(g):
    """No dots: lamps mirrored in the floor do not sparkle, and a fast turn smears details instead of repeating them."""
    g.run(.8); g.walk_to(-1.6, 8.2, timeout=9); g.look_at(-4.6, -.1, 10.1); g.run(.4); W, H = g.res; a = g.rgb().astype(float).mean(2)[int(H * .70):int(H * .89), int(W * .68):int(W * .90)]; h, w = a.shape
    n = np.stack([a[1 + j:h - 1 + j, 1 + i:w - 1 + i] for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j]); c = a[1:-1, 1:-1]; k = int(((c > n.max(0)) & (c - n.mean(0) > 18)).sum()); check(k < 85, f"{k} sparkling pixels on {w} x {h} pixels of floor")
    snap(g, "picture_floor"); g.walk_to(0, 0); g.look_to(-.35, .05); g.run(.4)
    for f in range(8): g.mouse(40, 0); g.step()
    a = g.rgb().astype(float).mean(2)[int(H * .3):int(H * .7), int(W * .1):int(W * .46)]; d = a[:, 2:] - 2 * a[:, 1:-1] + a[:, :-2]; r = float(np.sqrt((d ** 2).mean())); snap(g, "picture_pan"); check(r < 2.5, f"detail left along the motion of a fast turn: {r:.2f} levels")


@test
def audio(g):
    """What the player hears, recorded from the game's own output stream: every action has its sound, on time and from the right side."""
    def heard(act, t=.45):
        """-> samples, loudness of the loudest 50 ms as the ear weighs it (dB)"""
        i = len(g.sink.pcm()); act(); g.run(t); q = g.sink.pcm()[i:].astype(float) / 32768; return q, float(loudest(np, q.mean(1)))
    def voices(): v = [g.u32(0x5C801000 + i * 128, 13) for i in range(16)]; return [x[12] for x in v if x[0]]
    g.run(1.5); check([c for c, _ in g.sink.hello] == [8, 9, 3] and g.sink.err is None, f"connects to the sound server ({g.sink.err or 'protocol ok'})")
    check({13, 14} <= set(voices()) <= {13, 14, 15, 16}, f"hall ambience and music are playing (clips {voices()})"); g.tap("M"); g.run(4); _, quiet = heard(lambda: None, 1)
    g.look_at(0, 1.2, 29.2); q, l = heard(g.click); on = np.argmax(np.abs(q).max(1) > .2) / 48; check(l > quiet + 12 and on < 110, f"a shot is {l-quiet:.0f} dB above the room, heard {on:.0f} ms after the click"); check(np.abs(q).max() < .97, f"no clipping (peak {np.abs(q).max():.2f})")
    seen = set(); g.run(.6); g.tap("R"); g.run(2.8, each=lambda g, i: seen.update(voices())); check({5, 12} <= seen and 6 not in seen, f"reload with a round in the chamber: magazine out, in (clips {sorted(seen)})")
    for _ in range(15): g.click(); g.run(.14)
    seen = set(); g.run(2.8, each=lambda g, i: seen.update(voices())); check({5, 12, 6} <= seen, f"from empty: magazine out, in, slide (clips {sorted(seen)})")
    seen = set(); g.click(); g.run(1.6, each=lambda g, i: seen.update(voices())); check({0, 1, 2} <= seen, f"shot, slide and the case ringing on the floor (clips {sorted(seen)})")
    seen = set(); g.run(1.2, "W", each=lambda g, i: seen.update(voices())); check(7 in seen, "footsteps while walking"); g.walk_to(0, 0)
    side = {}
    for nm, sgn in (("left", -1), ("right", 1)):
        ids = [i for i in intact(g, of(g, 1, 2, 3, 4)) if 1 < g.ents()["pos"][i][0] * sgn and g.ents()["pos"][i][2] < 6]
        if not ids: check(False, f"no bottle on the {nm}"); continue
        e = ids[0]; g.look_at(*g.ent(e)["pos"]); p = g.player(); seen = set(); g.button(1, 273); g.run(.4); g.look_at(*g.ent(e)["pos"]); g.click(); g.run(.3, each=lambda g, i: seen.update(voices())); g.button(0, 273); g.run(.3); check(bool({17, 18} & seen), f"the {nm} bottle breaks like glass")
    # pan: the same grenade blast on either side of the listener
    for nm, yaw in (("left", -1.2), ("right", 1.2)):
        g.walk_to(0, 0); g.look_to(yaw, .1); g.tap("G"); g.run(1.2); g.look_to(0, 0); q, l = heard(lambda: None, .6); side[nm] = 20 * np.log10(np.sqrt((q[:, 1] ** 2).mean()) / np.sqrt((q[:, 0] ** 2).mean())); check(l > quiet + 12, f"grenade on the {nm}: {l-quiet:.0f} dB above the room")
    check(side["left"] < -1 and side["right"] > 1, f"it is heard on its side (right minus left: {side['left']:.1f} / {side['right']:.1f} dB)")
    g.tap("K"); g.run(.3); _, l = heard(lambda: None, .4); check(l < -80, f"K mutes everything ({l:.0f} dB)"); g.tap("K")
    if OUT: os.makedirs(OUT, exist_ok=True); g.sink.wav(os.path.join(OUT, "audio.wav"))


import emit_cloth as CL
def banner(g, k):
    """Header of banner k and its grid in the world: (dict, [3][24][16] positions, [3][24][16] velocities)."""
    raw = g.rd(CL.OFF_CLOTH + k * CL.CL_STRIDE, 0x400 + 34 * CL._AS); f = np.frombuffer(raw, "<f4"); u = np.frombuffer(raw, "<u4"); h = {n: float(f[o // 4]) for n, o in CL.HDR.items()}; h["holes"] = int(u[CL.HDR["hole_n"] // 4])
    a = lambda n: f[CL.ARR[n] // 4:][:CL.NV].reshape(CL.NY, CL.NX); w = lambda q: (q[0] * h["cosy"] + q[2] * h["siny"], q[1], q[2] * h["cosy"] - q[0] * h["siny"])
    L = [a("p" + c) for c in "xyz"]; h["local"] = np.stack(L); P = np.stack([c + o for c, o in zip(w(L), (h["ox"], h["oy"], h["oz"]))]); return h, P, np.stack(w([a("v" + c) for c in "xyz"]))
def stretch(h): p = h["local"]; return max(float((np.linalg.norm(np.diff(p, axis=2), axis=0) * h["idx"]).max()), float((np.linalg.norm(np.diff(p, axis=1), axis=0) * h["idy"]).max()))

@test
def banners(g):
    """NeDO cloth: hangs quietly, keeps its size, takes bullet holes and a punch, blows about in a blast, is whole again after a reset."""
    g.run(1.0); n = g.u32(CL.OFF_CLOTH_CTL); check(n == 7, f"{n} banners hang in the hall"); st, sp, wall = 0, 0, 1
    for f in range(12):
        g.run(.1); B = [banner(g, k) for k in range(n)]; st = max(st, max(stretch(b[0]) for b in B)); sp = max(sp, max(float(np.linalg.norm(b[2], axis=0).mean()) for b in B)); wall = min([wall] + [float((b[0]["local"][2] - b[0]["wall"]).min()) for b in B if b[0]["wall"] > -5])
    check(st < 1.12 and wall > -1e-3, f"at rest: threads within {100*(st-1):.1f} % of their length, never behind the wall ({1000*wall:.0f} mm)"); check(.005 < sp < .8, f"they stir in the draught ({sp:.2f} m/s on average)"); snap(g, "banners")
    g.walk_to(-3.2, 9.0); g.run(1.2); h, P, _ = banner(g, 1); c = P[:, 11, 8]; g.look_at(*c); g.run(.4); h, P0, _ = banner(g, 1); g.click(); v = d = 0
    for i in range(14): g.step(); h, P, V = banner(g, 1); v = max(v, float(np.linalg.norm(V, axis=0).max())); d = max(d, float(np.linalg.norm(P - P0, axis=0).max())); i == 5 and snap(g, "banner_hit")
    check(h["holes"] == 1 and v > 1, f"a bullet leaves {h['holes']} hole and a punch ({v:.1f} m/s, {100*d:.0f} cm)"); others = [banner(g, k)[0]["holes"] for k in range(n) if k != 1]
    for i in range(6): h, P, _ = banner(g, 1); q = P[:, 7 + 2 * i, 5 + i % 3 * 3]; g.look_at(*q); g.run(.25); g.click(); g.run(.05)
    h = banner(g, 1)[0]; check(h["holes"] >= 6, f"{h['holes']} holes after seven shots"); g.run(.6); snap(g, "banner_holes")
    g.run(1.5); e = min(of(g, 8), key=lambda i: np.linalg.norm(g.ents()["pos"][i] - c)); v = 0; dist = float(np.linalg.norm(g.ents()["pos"][e] - c)); shoot(g, e, settle=.05); st = 0
    for f in range(150): g.step(); h, P, V = banner(g, 1); v = max(v, float(np.linalg.norm(V, axis=0).max())); st = max(st, stretch(h)); f == 100 and snap(g, "banner_blast")
    check(v > 3 and np.isfinite(P).all(), f"a gas bottle going off {dist:.1f} m away throws the cloth about ({v:.1f} m/s, threads stretch {100*(st-1):.0f} % for a moment)")
    g.run(3.0); h, _, V = banner(g, 1); v = float(np.linalg.norm(V, axis=0).mean()); check(v < 1 and stretch(h) < 1.12, f"and it hangs quietly again three seconds later ({v:.2f} m/s)")
    g.tap("X"); g.run(.4); H = [banner(g, k)[0]["holes"] for k in range(n)]; check(not any(H), "a reset mends every hole")

import emit_lua_vm as VM, decal_assets as DA
def marks(g):
    """Bullet marks drawn this frame: tile numbers, centres, normals, radii."""
    n = g.u32(VM.OFF_FX); r = np.frombuffer(g.rd(VM.OFF_FX + 64, max(n, 1) * 64), "<f4").reshape(-1, 16)[:n]; m = r[r[:, 0].copy().view("<u4") == VM.FX_KIND_MARK]; return m[:, 12].astype(int), m[:, 1:4], m[:, 4:7], m[:, 7]

@test
def marks_on_everything(g):
    """Every material keeps its own bullet mark, where the bullet went in, also when it swings; a reset clears them."""
    name = lambda t: next(k for k, (a, n, _) in DA.KINDS.items() if a <= t < a + n)
    def hit(what, x, z, p, want, wait=1.6):
        g.walk_to(x, z, sprint=True, timeout=14); g.run(.5); g.look_at(*p); g.run(.3); n0 = len(marks(g)[0]); a = g.rgb().astype(int); g.click(); g.run(wait); t, c, nrm, r = marks(g); g.look_at(*p); g.run(.3); b_ = g.rgb().astype(int); h, w = a.shape[0] // 2, a.shape[1] // 2
        D = np.linalg.norm(c[n0:] - np.array(p), axis=1); ok = len(D) > 0; i = n0 + int(D.argmin()) if ok else 0; d = float(D.min()) if ok else 9          # a bullet goes through paper and marks what is behind it too
        ch = int((np.abs(a - b_)[h - 40:h + 40, w - 40:w + 40].max(-1) > 25).sum()); check(ok and name(t[i]) == want and d < .15 and ch > 15, f"{what}: {name(t[i]) if ok else 'nothing'}, {100*d:.0f} cm from the aim point, {ch} pixels changed"); snap(g, "mark_" + what.replace(" ", "_"))
    g.run(.5); hit("plank wall", -1.7, 2.4, (-3.02, .7, 2.6), "wood"); hit("bench top", -2, 3.4, (-1.9, -.35, 4.70), "wood"); hit("floor", 0, 8.2, (.3, -1.25, 9.3), "concrete"); hit("back wall", 3.2, 28, (3.2, .4, 30.6), "concrete")
    e = of(g, 22)[0]; p = g.ents()["pos"][e]; hit("silhouette", float(p[0]), float(p[2]) - 1.8, (float(p[0]), float(p[1]), float(p[2]) - .02), "paper", .1)      # it falls over and takes its hole along
    e = of(g, 15)[0]; g.walk_to(-2.7, 3.6, sprint=True, timeout=14); p = g.ent(e)["pos"]; n0 = len(marks(g)[0]); shoot(g, e, aim=False, settle=.05); off = []; sw = []
    for f in range(40): g.step(); t, c, nrm, r = marks(g); P = g.ent(e)["pos"]; off.append(float(np.linalg.norm(c[-1] - P))); sw.append(float(P[2]))
    check(len(t) == n0 + 1 and name(t[-1]) == "steel" and max(off) - min(off) < .02 and max(sw) - min(sw) > .03, f"lead splash rides on the swinging gong ({100*(max(sw)-min(sw)):.0f} cm of swing, {1000*(max(off)-min(off)):.0f} mm of slip)")
    g.tap("X"); g.run(.3); check(len(marks(g)[0]) == 0, "a reset clears them")

@test
def impacts(g):
    """A bullet throws off what the material is made of and sounds like it; a glancing one whines away."""
    voice = lambda: {v[12] for v in (g.u32(0x5C801000 + i * 128, 13) for i in range(16)) if v[0]}; NAME = {1: "sparks", 3: "drops", 4: "grit", 5: "splinters", 8: "flakes", 9: "dust"}
    def hit(what, stand, p, parts, clips):
        g.walk_to(*stand, sprint=True, timeout=14); g.run(1.6); g.look_at(*p); g.run(.3); n0 = arr(g, "lf") > 0; old = voice(); g.click(); snd = set(); got = {}
        for f in range(10):
            g.step(); snd |= voice(); k = arr(g, "pk")[(arr(g, "lf") > 0) & ~n0].astype(int)
            for t in NAME: got[t] = max(got.get(t, 0), int((k == t).sum()))
            if f == 5: snap(g, "impact_" + what.replace(" ", "_"))
        new = snd - old - {0, 1}; check(all(got[t] >= n for t, n in parts.items()) and clips & new, f"{what}: {', '.join(f'{got[t]} {NAME[t]}' for t in NAME if got[t])}; clips {sorted(new)}")
    obj = lambda k: min((i for i in intact(g, of(g, k))), key=lambda i: g.ents()["pos"][i][2]); at = lambda i, dy=0: tuple(float(v) + (dy if a == 1 else 0) for a, v in enumerate(g.ents()["pos"][i]))
    g.run(.5); hit("plank wall", (-1.4, 2.2), (-3.02, .7, 2.6), {5: 8, 9: 3, 4: 4}, {33})
    for what, k, parts, clips in (("can", 7, {1: 4, 8: 6, 3: 6}, {35}), ("crate", 10, {5: 8, 9: 3}, {33}), ("gong", 15, {1: 15, 9: 2}, {41}), ("drum", 9, {1: 6, 8: 6, 9: 2}, {34}), ("cone", 13, {4: 10, 9: 2}, {37}), ("silhouette", 22, {8: 10, 9: 3}, {36})):
        p = at(obj(k)); hit(what, (p[0], p[2] - 1.9), p, parts, clips)
    _, P, _ = banner(g, 1); c = tuple(map(float, P[:, 11, 8])); hit("banner", (c[0], c[2] - 2.0), c, {8: 10, 9: 5}, {38}); hit("floor", (0, 8.0), (.3, -1.25, 9.4), {9: 5, 4: 12, 1: 2}, {31, 32}); hit("glancing", (0, 20.0), (0, -1.25, 25.5), {9: 5, 1: 3}, {39, 40})

@test
def upscale(g):
    """--upscale 1.5: the rebuilt frame is sharper than an enlarged small one, leaves no trails, follows window resizes."""
    g.run(1.7); g.look_at(0, 1.2, 12); g.run(.6); a = g.rgb().astype(float).mean(2); H, W = a.shape; c = a[H // 4:H * 3 // 4, W // 4:W * 3 // 4]
    lo = scipy.ndimage.zoom(scipy.ndimage.zoom(c, 2 / 3, order=1), 1.5, order=1)[:c.shape[0], :c.shape[1]]; k = c[:lo.shape[0], :lo.shape[1]]; hf = float(np.abs(k - lo)[4:-4, 4:-4].mean())
    check((H, W) == (g.res[1], g.res[0]) and hf > 1.2, f"{W}x{H} frame holds detail a 2/3 size one cannot ({hf:.2f} levels)")
    crop = lambda: g.rgb().astype(float).mean(2)[H // 4:H * 3 // 4, W // 4:W * 3 // 4]; g.run(.6); w = float(np.abs(crop() - c).mean())         # what moves in the hall anyway
    for i in range(12): g.mouse(60, 0); g.step()
    for i in range(12): g.mouse(-60, 0); g.step()
    g.run(.6); d = float(np.abs(crop() - c).mean()); check(d < 1.3 * w, f"nothing left behind after a fast turn and back ({d:.2f} levels, {w:.2f} without turning)")
    for w, h in ((900, 500), (1920, 1080), (640, 360), (1280, 720)):
        g._configure(w, h); g.run(.4); im = g.rgb(); a = im.shape[1] / im.shape[0]; check(abs(a * h / w - 1) < .02 and im.std() > 12 and im[:, -8:].std() > 2 and im[-8:].std() > 2, f"{w}x{h} window: {im.shape[1]}x{im.shape[0]} picture, filled to the edges")
    snap(g, "upscale")
upscale.extra = ("--upscale", "1.5")


@test
def showroom(g):
    """A model without a game: it turns, the mesh gets coarser with distance and comes back, no first frame that hangs."""
    u = lambda o: g.u32(0x0D920000 + o)
    g.run(.5); a = g.rgb().astype(int); g.run(.5); b = g.rgb().astype(int); check(np.abs(a - b).mean() > .3, f"the car turns ({np.abs(a - b).mean():.2f} levels in half a second)")
    n0, g0 = u(0x1AC), u(0x8F0); check(g0 == 0 and n0 > 300000, f"near: full mesh, {n0} triangles"); g.run(3.0, "Q"); n1, g1 = u(0x1AC), u(0x8F0); g.run(.3); far = g.rgb()
    check(0 < g1 <= 724 and n1 < .75 * n0, f"far: grid {g1}, {n1} triangles"); red = far.astype(int); red = int(((red[..., 0] > 90) & (red[..., 0] > 1.7 * red[..., 1])).sum()); check(red > 1500, f"the car is still there ({red} red pixels)"); snap(g, "showroom_far")
    g.run(4.5, "E"); check(u(0x8F0) == 0 and u(0x1AC) == n0, f"near again: {u(0x1AC)} triangles")
showroom.scene = ["assets/ferrari_458.obj", "--tex", "assets/ferrari_mat.ppm", "--orm", "assets/ferrari_orm.ppm", "--normal", "assets/ferrari_normal.ppm", "--turntable", "--fx-ultra"]


@test
def soak(g):
    """Forty seconds of careless play: run, spin, spam everything."""
    r = np.random.default_rng(7); bad = 0
    for i in range(80):
        ks = "+".join(r.choice(["W", "A", "S", "D"], r.integers(1, 3), replace=False)) + ("+SHIFT" if r.random() < .5 else ""); g.look_to(r.uniform(-1.1, 1.1) + (math.pi if r.random() < .15 else 0), r.uniform(-.25, .25))
        if r.random() < .3: g.button(int(r.random() < .5), 273)
        if r.random() < .15: g.tap(str(r.choice(["R", "G", "T", "SPACE", "V"])))
        for _ in range(3): g.click(); g.run(.12, ks)
        e = g.ents(); x, y, z, _, _ = g.player(); bad += not (np.isfinite(e["pos"]).all() and np.isfinite(e["rot"]).all() and np.isfinite([x, y, z]).all()); act = (e["flag"] == 1) & (e["pos"][:, 1] > -5); out = act & (np.abs(e["pos"][:, 0]) > 9)
        if not (-7.7 < x < 7.7 and -3.1 < z < 30.8): bad += 1
    C = [banner(g, k) for k in range(g.u32(CL.OFF_CLOTH_CTL))]; check(all(np.isfinite(c[1]).all() and stretch(c[0]) < 1.6 for c in C), f"{len(C)} banners whole ({sum(c[0]['holes'] for c in C)} holes)")
    check(bad == 0 and g.p.poll() is None, f"no NaN, no escape, alive after {g.frames} frames; score {g.score()}"); ms = np.array(g.cpu_ms[120:]); check(np.percentile(ms, 99) < 16.7, f"frame CPU ms p50 {np.median(ms):.2f} p99 {np.percentile(ms,99):.2f} max {ms.max():.2f} at {g.res[0]}x{g.res[1]}"); snap(g, "soak")
    for w, h in ((900, 500), (1920, 1080), (1280, 720)): g._configure(w, h); g.run(.4)
    check(g.p.poll() is None, "survives live window resizes")


if __name__ == "__main__":
    for t in TESTS:
        if ONLY and t.__name__ not in ONLY: continue
        print(f"[{t.__name__}] {t.__doc__.strip()}")
        try:
            with Game(cpus=CPUS, threads=len(CPUS) if CPUS else 17, extra=getattr(t, 'extra', ()), scene=getattr(t, 'scene', None)) as g: t(g)
            check(g.exit in (0, -9), f"clean exit ({g.exit})")
        except Exception as ex: check(False, f"{t.__name__}: {type(ex).__name__}: {ex}")
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed"); sys.exit(bool(FAILS))
