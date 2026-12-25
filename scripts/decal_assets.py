"""Bullet marks for the range (drawn by scripts/emit_decals.py): paints ten 128 x 128 tiles and packs them as the "DCAL" chunk of a .ecs file.

A tile changes what is already lit, so a mark sits in shadow when the wall does. Texel bytes: gain (128 = untouched), slope along u, slope along v (128 = flat), share of freshly exposed material.
Chunk: magic, tiles, size, 0 | per tile: r, g, b of the exposed material (relative to the brightness around it), depth of the relief | texels."""
import struct
import numpy as np
import emit_decals as D

N, SS = D.SIZE, 4; S = N * SS
V, U = np.meshgrid((np.arange(S) + .5) / S * 2 - 1, (np.arange(S) + .5) / S * 2 - 1, indexing="ij"); R = np.hypot(U, V); TH = np.arctan2(V, U)
# name -> (first tile, tiles, half width in metres): the script uses the same numbers
KINDS = dict(concrete=(0, 3, .115), wood=(3, 2, .062), steel=(5, 2, .060), paper=(7, 2, .028), tin=(9, 1, .028))

def step(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def noise(rng, fu, fv=None):
    """Smooth noise, about fu (fv) features across the tile, standard deviation 1."""
    fv = fv or fu; k = np.fft.fftfreq(S) * S / 2; g = np.exp(-(k[None, :] / fu) ** 2 - (k[:, None] / fv) ** 2); n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((S, S))) * g).real; return (n - n.mean()) / n.std()
def ring(rng, lo, hi, fall=.7):
    """Random outline: a function of the angle, standard deviation 1."""
    y = sum(rng.standard_normal() * (k / lo) ** -fall * np.cos(k * TH + rng.uniform(0, 6.3)) for k in range(lo, hi)); return y / y.std()
def cells(rng, n):
    """Nearest of n random points: index and distance to the border with the next one (chips and facets)."""
    p = rng.uniform(-1, 1, (n, 2)); d = np.stack([np.hypot(U - a, V - c) for a, c in p]); i = np.argsort(d, 0)[:2]; e = np.take_along_axis(d, i, 0); return i[0], e[1] - e[0], p

def concrete(rng):
    edge = .40 * (1 + .10 * ring(rng, 2, 6) + .045 * ring(rng, 6, 22, .5)); q = R / edge; inside = step(1.05, .93, q)
    i, b_, p = cells(rng, 120); tilt = rng.normal(0, 1, (120, 2)); facet = .055 * (tilt[i, 0] * (U - p[i, 0]) + tilt[i, 1] * (V - p[i, 1])) * 9
    bowl = -.13 * np.clip(1 - (R / .44) ** 1.6, 0, 1) * inside - .035 * inside; hole = step(.115, .06, R * (1 + .10 * ring(rng, 2, 9)))
    h = bowl + inside * (facet * .52 + .0022 * noise(rng, 45)) - .10 * step(.20, .05, R) + .012 * np.exp(-((q - 1.08) / .10) ** 2)
    L = 1 - inside * (.12 + .34 * step(1, .2, q)) * (1 + .10 * noise(rng, 30)); L *= 1 - .22 * np.exp(-((q - .97) / .05) ** 2); L *= 1 - .90 * hole
    crack = np.zeros_like(R)
    for _ in range(rng.integers(5, 8)):
        a, r0, r1 = rng.uniform(-3.14, 3.14), .30, rng.uniform(.55, .95); w = a + sum(rng.normal(0, .10 / k) * np.sin(k * 5 * R + rng.uniform(0, 6)) for k in (1, 2, 3)); d = np.abs((TH - w + np.pi) % (2 * np.pi) - np.pi) * R
        crack = np.maximum(crack, step(.013 * (1.25 - R / r1), .002, d) * step(r0, r0 + .05, R) * step(r1, r1 - .25, R))
    L *= 1 - .55 * crack * (1 - inside); h -= .012 * crack
    dust = .30 * np.exp(-(np.maximum(R - .3, 0) / .22) ** 2) * np.clip(.8 + .4 * noise(rng, 9), 0, 1.5) * step(.98, .75, R)
    return L, h, np.clip(inside * (.86 + .10 * noise(rng, 40)) * (1 - hole) + dust * (1 - inside), 0, 1)

def wood(rng):
    f = noise(rng, 2.2, 46); g = noise(rng, 5, 70); hole = step(.165, .12, R * (1 + .06 * ring(rng, 2, 9)))
    reach = .60 * (1 + .48 * f); q = np.hypot(U / np.maximum(reach, .12), V / (.30 * (1 + .12 * ring(rng, 2, 6)))); torn = step(1.05, .80, q)
    h = torn * (.030 * g + .02 * f) - .16 * step(.25, .10, R) + .030 * np.exp(-((R - .22) / .07) ** 2) - .03 * step(1.2, .8, q)
    L = 1 - .16 * torn * step(-.2, 1.2, g) - .30 * np.exp(-((q - 1) / .07) ** 2) * step(.12, .3, R); L *= 1 - .55 * step(.26, .15, R); L *= 1 - .92 * hole
    split = step(.016, .003, np.abs(V - .02 * np.sin(6 * U + rng.uniform(0, 6)))) * step(.92, .35, np.abs(U)) * step(.15, .25, np.abs(U)); L *= 1 - .6 * split; h -= .03 * split
    return L, h, np.clip(torn * (.88 + .08 * f), 0, 1) * (1 - hole)

def steel(rng):
    spikes = np.maximum(ring(rng, 9, 60, .25), -1); edge = .40 + .13 * spikes + .05 * ring(rng, 2, 6); splash = step(edge + .05, edge - .06, R)
    drops = np.zeros_like(R)
    for _ in range(26): a, d, s = rng.uniform(-3.14, 3.14), rng.uniform(.55, .92), rng.uniform(.006, .020); drops = np.maximum(drops, step(1.2, .7, np.hypot((U - d * np.cos(a)) * np.cos(a) + (V - d * np.sin(a)) * np.sin(a), 2.2 * ((V - d * np.sin(a)) * np.cos(a) - (U - d * np.cos(a)) * np.sin(a))) / s / 1.6))
    h = -.15 * np.exp(-(R / .20) ** 2) + .032 * np.exp(-((R - .27) / .045) ** 2) + .0035 * splash * noise(rng, 40) + .010 * drops
    ray = .5 + .5 * np.clip(ring(rng, 14, 70, .1), -1.5, 1.5) / 1.5; L = 1 - .20 * splash * ray - .52 * np.exp(-(R / .13) ** 2) - .16 * np.exp(-((R - .52) / .16) ** 2)
    return L, h, np.clip(splash * (.62 + .34 * ray) * (1 - .55 * np.exp(-(R / .12) ** 2)) + .8 * drops, 0, 1)

def paper(rng):
    edge = .36 * (1 + .05 * ring(rng, 2, 6) + .035 * ring(rng, 8, 40, .3)); tear = np.maximum(ring(rng, 3, 8, .2) - 1.1, 0) * .30; hole = step(edge + .03, edge - .03, R); lip = step(edge + .13 + tear, edge + .04 + tear * .5, R) * (1 - hole)
    h = -.10 * step(.75, .30, R) + .005 * lip * noise(rng, 26); L = 1 - .50 * np.exp(-((R - edge - .05) / .09) ** 2) * (1 - .55 * lip * step(.1, .5, tear)); L *= 1 - .95 * hole
    return L, h, .80 * lip * step(.02, .25, tear) + .18 * lip

def tin(rng):
    edge = .34 * (1 + .06 * ring(rng, 2, 6) + .03 * ring(rng, 8, 30, .3)); hole = step(edge + .025, edge - .025, R); lip = np.exp(-((R - edge - .07) / .055) ** 2) * (1 - hole)
    h = -.22 * step(.85, .30, R) + .02 * lip; L = 1 - .30 * np.exp(-((R - .62) / .16) ** 2); L *= 1 - .96 * hole; scratch = step(.8, 1.6, ring(rng, 12, 60, .1)) * step(.80, .50, R)
    return L, h, np.clip(.95 * lip + .5 * scratch * (1 - hole), 0, 1)

#              exposed material (r, g, b), depth of the relief
LOOK = dict(concrete=(1.42, 1.38, 1.30, 1.7), wood=(2.20, 1.72, 1.20, 1.5), steel=(1.62, 1.68, 1.76, 1.8), paper=(1.25, 1.18, 1.05, 1.2), tin=(1.75, 1.80, 1.86, 1.6))

def tiles():
    out, look = [], []
    for name, (at, n, half) in KINDS.items():
        assert at == len(out)
        for k in range(n):
            L, h, t = globals()[name](np.random.default_rng(100 * at + k + 7)); edge = step(1, .90, np.maximum(R, np.maximum(abs(U), abs(V)))); hu, hv = np.gradient(h * edge, 2 / S)[::-1]
            L, t = 1 + (L - 1) * edge, t * edge; px = np.stack([np.clip(L, 0, 1.99) * 128, 128 + 127 * np.clip(hu, -1, 1), 128 + 127 * np.clip(hv, -1, 1), t * 255], -1)
            px = px.reshape(N, SS, N, SS, 4).mean((1, 3)); px[0] = px[-1] = px[:, 0] = px[:, -1] = (128, 128, 128, 0); out.append(np.round(px).astype(np.uint8)); look.append(LOOK[name])
    return out, look

def chunk():
    px, look = tiles(); return struct.pack("<4I", D.CHUNK_MAGIC, len(px), N, 0) + np.array(look, "<f4").tobytes() + b"".join(p.tobytes() for p in px)

def append(path):
    """Attach (or replace) the chunk at the end of a .ecs file; its offset goes into word 7 of the header. It is always the last one."""
    raw = bytearray(open(path, "rb").read()); at = struct.unpack_from("<I", raw, 28)[0] or len(raw); at = (at + 15) & ~15; data = chunk()
    raw = raw[:at].ljust(at, b"\0"); struct.pack_into("<I", raw, 28, at); assert at + len(data) <= 1 << 20, at + len(data); open(path, "wb").write(raw + data)

if __name__ == "__main__":
    import sys
    append(sys.argv[1])
