#!/usr/bin/env python3
"""
Build the interactive shooting range (art-directed from an approved concept render) + P320 viewmodel:
  - assets/pistol_fps.obj     P320/arms viewmodel (31,373 verts) + the range: stalls, tables, mechanisms, props, debris pools
  - assets/pistol.skl         ("NSKL": 79 active joints, 10 clips: 0 idle, 1 walk, 2 run, 3 fire A, 4 empty reload,
                               5 fire B, 6 last round (slide locks), 7 draw, 8 empty hold, 9 tactical reload)
  - assets/pistol_range.n3vt  virtual texture, 8192^2 at its finest: albedo, AO / roughness / metalness, normal and height (vt_pack.py)
                               drawn over CC0 photoscans (fetch_scans.py downloads them on the first run)
  - assets/pistol_range.ecs   ("NECS": static colliders, shootable bodies, kinematic mechanisms, parked debris)

Gameplay is not here: entities only carry a semantic kind in mask bits 10..15 (see K below) for scripts/range_game.lua.
Use `--preview-only` to generate atlas preview PNGs in $TMPDIR/shoothouse_v2 without touching assets/pistol_*.
"""
import json, math, os, struct, subprocess, sys, tempfile
import numpy as np
import vt_pack, env_probe, cloth_assets, decal_assets

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GLB_PATH = os.path.join(ROOT, "assets/raw/pistol.glb")

TMP = tempfile.gettempdir()
PREVIEW_ONLY = "--preview-only" in sys.argv
STAGING_ONLY = "--staging" in sys.argv
OUT_DIR  = os.path.join(TMP, "shoothouse_v2") if (PREVIEW_ONLY or STAGING_ONLY) else os.path.join(ROOT, "assets")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_OBJ  = os.path.join(OUT_DIR, "pistol_fps.obj")
OUT_SKL  = os.path.join(OUT_DIR, "pistol.skl")
OUT_ECS  = os.path.join(OUT_DIR, "pistol_range.ecs")

# --- 4x4 row-major matrix & quaternion helpers ---
def mat4_id():
    return [1.0,0,0,0, 0,1.0,0,0, 0,0,1.0,0, 0,0,0,1.0]

def mat4_mul(a, b):
    o = [0.0]*16
    for r in range(4):
        ar0, ar1, ar2, ar3 = a[r*4], a[r*4+1], a[r*4+2], a[r*4+3]
        for c in range(4):
            o[r*4+c] = ar0*b[c] + ar1*b[4+c] + ar2*b[8+c] + ar3*b[12+c]
    return o

def mat4_from_trs(t, q, s):
    x, y, z, w = q
    ln = math.sqrt(x*x + y*y + z*z + w*w) or 1.0
    x, y, z, w = x/ln, y/ln, z/ln, w/ln
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    sx, sy, sz = s
    return [
        (1 - 2*(yy + zz))*sx, (2*(xy - wz))*sy,     (2*(xz + wy))*sz,     t[0],
        (2*(xy + wz))*sx,     (1 - 2*(xx + zz))*sy, (2*(yz - wx))*sz,     t[1],
        (2*(xz - wy))*sx,     (2*(yz + wx))*sy,     (1 - 2*(xx + yy))*sz, t[2],
        0.0,                  0.0,                  0.0,                  1.0,
    ]

def mat4_rot_xyz(rx, ry, rz, tx=0.0, ty=0.0, tz=0.0):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = [1,0,0,0, 0,cx,-sx,0, 0,sx,cx,0, 0,0,0,1]
    my = [cy,0,sy,0, 0,1,0,0, -sy,0,cy,0, 0,0,0,1]
    mz = [cz,-sz,0,0, sz,cz,0,0, 0,0,1,0, 0,0,0,1]
    m = mat4_mul(my, mat4_mul(mx, mz))
    m[3], m[7], m[11] = tx, ty, tz
    return m

def mat4_from_colmajor(cm):
    return [cm[c*4 + r] for r in range(4) for c in range(4)]

def quat_slerp(q0, q1, t):
    x0, y0, z0, w0 = q0; x1, y1, z1, w1 = q1
    dot = x0*x1 + y0*y1 + z0*z1 + w0*w1
    if dot < 0.0:
        dot = -dot; x1, y1, z1, w1 = -x1, -y1, -z1, -w1
    if dot > 0.9995:
        rx, ry, rz, rw = x0+t*(x1-x0), y0+t*(y1-y0), z0+t*(z1-z0), w0+t*(w1-w0)
    else:
        th0 = math.acos(max(-1.0, min(1.0, dot)))
        th = th0 * t
        s0 = math.sin(th0 - th) / math.sin(th0)
        s1 = math.sin(th) / math.sin(th0)
        rx, ry, rz, rw = s0*x0+s1*x1, s0*y0+s1*y1, s0*z0+s1*z1, s0*w0+s1*w1
    ln = math.sqrt(rx*rx + ry*ry + rz*rz + rw*rw) or 1.0
    return (rx/ln, ry/ln, rz/ln, rw/ln)

def vec3_lerp(a, b, t):
    return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2]))

# --- Load GLB ---
data = open(GLB_PATH, "rb").read()
c0_len, _ = struct.unpack_from("<II", data, 12)
g = json.loads(data[20:20+c0_len].decode("utf-8"))
c1_off = 20 + c0_len
c1_len, _ = struct.unpack_from("<II", data, c1_off)
bin_data = data[c1_off+8 : c1_off+8+c1_len]

def read_acc(idx):
    acc = g["accessors"][idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    ct = {5120:'b', 5121:'B', 5122:'h', 5123:'H', 5125:'I', 5126:'f'}[acc["componentType"]]
    cn = {'SCALAR':1, 'VEC2':2, 'VEC3':3, 'VEC4':4, 'MAT4':16}[acc["type"]]
    esz = struct.calcsize(ct) * cn
    if not stride: stride = esz
    fmt = "<" + ct * cn
    return [struct.unpack_from(fmt, bin_data, off + i*stride) for i in range(acc["count"])]

# ==============================================================================
# 1) MATERIALS. One UV layout (2048 units), drawn at SS texels per unit into a sparse 8192^2 virtual texture:
#    level 0 = 8192 (only where something was drawn that fine), 1 = 4096, 2 = 2048; the engine builds the rest.
#    All drawing code works in layout units, so a shape stays put while its resolution changes.
# ==============================================================================
ATLAS_SZ = 2048; POM_DEPTH = 0.035       # layout size, metres covered by the 8-bit height (parallax mapping)
SS = 4                                   # texels per layout unit of the tile being drawn (1, 2 or 4)
LV = {s: dict(alb=np.zeros((2048*s, 2048*s, 3), np.uint8), orm=np.zeros((2048*s, 2048*s, 3), np.uint8), nxy=np.full((2048*s, 2048*s, 2), 128, np.uint8),
              hgt=np.full((2048*s, 2048*s), 255, np.uint8), have=np.zeros((64, 64), bool)) for s in (1, 2, 4)}       # have: 32-unit cells drawn at this density or finer
def half(a):
    """2x2 box filter of a uint8 image."""
    t = a[0::2, 0::2].astype(np.uint16) + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]; return ((t + 2) >> 2).astype(np.uint8)
def store(ox, oy, **maps):
    """Write uint8 maps drawn at SS into their level and, filtered, into the coarser ones."""
    s = SS; h, w = next(iter(maps.values())).shape[:2]; h //= s; w //= s
    while True:
        for k, a in maps.items(): LV[s][k][oy*s:(oy+h)*s, ox*s:(ox+w)*s] = a
        LV[s]["have"][oy//32:(oy+h+31)//32, ox//32:(ox+w+31)//32] = True
        if s == 1: return
        orm = maps.get("orm"); maps = {k: half(a) for k, a in maps.items()}; s //= 2
        if orm is not None: maps["orm"][..., 2] = orm[0::2, 0::2, 2]                          # metal carries the detail-tile number: never average it
def u8(a): return np.clip(np.round(a), 0, 255).astype(np.uint8)
def slopes_to_nxy(gx, gy): il = 127.0 / np.sqrt(gx*gx + gy*gy + 1); return u8(np.stack([128 - gx * il, 128 - gy * il], -1))

# --- shapes -------------------------------------------------------------------------------------------------------------------
def Z(shape, dt=np.float32): return np.zeros((shape[0]*SS, shape[1]*SS, *shape[2:]), dt)
def Fu(shape, v, dt=np.float32): return np.full((shape[0]*SS, shape[1]*SS, *shape[2:]), v, dt)
def grid(h, w): y, x = np.mgrid[0:h*SS, 0:w*SS].astype(np.float32); return (x + .5) / SS, (y + .5) / SS
def roll(a, n, ax): return np.roll(a, int(round(n * SS)), ax)
def grad(a, axis): return np.gradient(a, axis=axis) * SS
def ss(e0, e1, v):
    if np.isscalar(e0) and np.isscalar(e1) and e0 == -e1: e0 *= 1.5 / SS; e1 *= 1.5 / SS                                              # symmetric about an outline: antialiasing, one texel wide at any density
    t = np.clip((v - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def mix(a, c, m): return a + (np.array(c, np.float32) - a) * m[..., None]
def disc(x, y, cx, cy, r, aa=.75): aa = aa / SS; t = np.clip((np.hypot(x - cx, y - cy) - r + aa) / (2 * aa), 0, 1); return 1 - t * t * (3 - 2 * t)
def ringm(x, y, cx, cy, r, w): return ss(-.6, .6, w - np.abs(np.hypot(x - cx, y - cy) - r))
def boxm(x, y, x0, y0, x1, y1, aa=.5): return ss(-aa, aa, np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)))
def lum(a): return (a @ np.array([.299, .587, .114], np.float32)) / 255.0
def orm3(h, w, ao, rgh, met): return np.stack([np.broadcast_to(np.asarray(v, np.float32), (h*SS, w*SS)) for v in (ao, rgh, met)], -1).copy()
def conv(a, s, ax):
    n = int(3 * s) + 1; k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum(); m = a.shape[ax]
    p = np.pad(a, [(n, n) if i == ax else (0, 0) for i in range(a.ndim)], mode="edge").astype(np.float32); out = np.zeros(a.shape, np.float32); sl = [slice(None)] * a.ndim
    for i, q in enumerate(k): sl[ax] = slice(i, i + m); out += np.float32(q) * p[tuple(sl)]
    return out
def blur(a, sx, sy):
    """Gaussian, sigmas in layout units. Wide kernels run on a decimated copy."""
    a = np.asarray(a, np.float32)
    for ax, s in ((1, sx * SS), (0, sy * SS)):
        if s <= .05: continue
        f = 1
        while s / f > 6 and a.shape[ax] % (f * 2) == 0 and a.shape[ax] // (f * 2) > 8: f *= 2
        if f == 1: a = conv(a, s, ax); continue
        m = a.shape[ax]; b_ = np.moveaxis(a, ax, 0); b_ = b_.reshape(m // f, f, *b_.shape[1:]).mean(1); b_ = conv(b_, s / f, 0)
        t = np.clip((np.arange(m) + .5) / f - .5, 0, m // f - 1); i = np.floor(t).astype(int); q = (t - i).astype(np.float32).reshape(-1, *[1] * (a.ndim - 1)); a = np.moveaxis(b_[i] * (1 - q) + b_[np.minimum(i + 1, m // f - 1)] * q, 0, ax)
    return a
def value_noise_2d(h, w, freqs, seed=1337):
    """Tileable value noise in 0..1, lattice given in layout units."""
    rng = np.random.default_rng(seed); acc = 0; ws = 0.0; H, W = h * SS, w * SS
    for f, amp in freqs:
        fy, fx = f if isinstance(f, tuple) else (f, f); gh, gw = max(2, h // fy), max(2, w // fx); g0 = rng.random((gh, gw), dtype=np.float32); ax = []
        for n, gn in ((H, gh), (W, gw)): p = np.arange(n, dtype=np.float32) * (gn / n); i = np.floor(p).astype(int); q = p - i; ax.append((i % gn, (i + 1) % gn, q * q * (3 - 2 * q)))
        (y0, y1, fy_), (x0, x1, fx_) = ax; fy_ = fy_[:, None]; r0 = g0[:, x0] * (1 - fx_) + g0[:, x1] * fx_; acc = acc + (r0[y0] * (1 - fy_) + r0[y1] * fy_) * amp; ws += amp
    return acc / ws

# --- photoscans (ambientCG, CC0): scripts/fetch_scans.py -------------------------------------------------------------------------
SCAN_DIR = os.path.join(ROOT, "assets/raw/scans"); _scan = {}
def scan(name, h, w, x0=0.0, y0=0.0, fw=1.0, fh=1.0, turn=False):
    """Crop (fractions of the tile) of a scanned material, resampled to h x w layout units -> albedo 0..255, rough 0..255, slopes gx gy, height 0..1.
    turn: rotate by 90 degrees (grain along x <-> y)."""
    H, W = h * SS, w * SS; key = (name, H, W, x0, y0, fw, fh, turn)
    if key in _scan: return _scan[key]
    if not os.path.isdir(os.path.join(SCAN_DIR, name)): import fetch_scans; fetch_scans.fetch(name, fetch_scans.SCANS[name])
    oH, oW = (W, H) if turn else (H, W); out = []
    for m in ("Color", "Roughness", "NormalGL", "Displacement"):
        vf = f"crop=floor(iw*{fw}):floor(ih*{fh}):floor(iw*{x0}):floor(ih*{y0}),scale={oW}:{oH}:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb24"
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(SCAN_DIR, name, f"{name}_{m}.jpg"), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
        a = np.frombuffer(r, np.uint8).reshape(oH, oW, 3).astype(np.float32); out.append(np.rot90(a, 1).copy() if turn else a)
    n = out[2] / 127.5 - 1; nz = np.maximum(n[..., 2], .2); gx, gy = -n[..., 0] / nz, n[..., 1] / nz                    # height gradient, y down
    if turn: gx, gy = gy, -gx
    r_ = (out[0], out[1][..., 0], gx, gy, out[3][..., 0] / 255); _scan[key] = r_; return r_
def tint(a, dark, mid, light, lo=2, hi=98):
    """Recolour a scan by its own luminance: three-stop ramp, percentiles lo..hi mapped to dark..light."""
    l = lum(a); p0, p1 = np.percentile(l[::4, ::4], (lo, hi)); t = np.clip((l - p0) / (p1 - p0), 0, 1); return np.stack([np.interp(t, (0, .5, 1), (d, m, b_)) for d, m, b_ in zip(dark, mid, light)], -1).astype(np.float32)

def put_tile(ox, oy, alb, orm, hgt=None, dep=None, px=.004, rim=3, slope=None, bump=1.0):
    """Store a material tile. dep: relief in metres below the surface (drives normals, cavity AO and parallax), px: metres per layout unit, slope: extra (gx, gy)
    of a scan's normal map, rim: units over which the relief closes at the border so the parallax march never leaves the tile (0 = tileable)."""
    H, W = alb.shape[:2]; h, w = H // SS, W // SS; orm = np.array(orm, np.float32)
    if dep is None and hgt is not None: dep = np.clip(np.max(hgt) - np.broadcast_to(hgt, (H, W)), 0, 2) * px * 2.4
    dep = np.zeros((H, W), np.float32) if dep is None else np.clip(np.broadcast_to(dep, (H, W)), 0, POM_DEPTH).astype(np.float32)
    if rim: x, y = grid(h, w); e_ = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)); dep = dep * np.clip((e_ - 2) / rim, 0, 1)
    orm[..., 0] *= 1 - .55 * np.clip(dep / .02, 0, 1); q = np.pad(-dep / px, 1, mode="wrap" if rim == 0 else "edge") * SS * .5 * bump
    gx, gy = q[1:-1, 2:] - q[1:-1, :-2], q[2:, 1:-1] - q[:-2, 1:-1]
    if slope is not None: gx, gy = gx + slope[0], gy + slope[1]
    o = u8(orm); o[..., 2] = np.where(o[..., 2] == 118, 120, o[..., 2])
    store(ox, oy, alb=u8(alb), orm=o, nxy=slopes_to_nxy(np.clip(gx, -4, 4), np.clip(gy, -4, 4)), hgt=u8(255 * (1 - dep / POM_DEPTH)))

# --- first-person arms and P320: the source textures at their own size ------------------------------------------------------------
VM_LAYOUT = [  # x, y, w, h in layout units, AO, roughness, metalness, gamma, texels per unit of the source
    (   0,   0, 512,  512, 228,  48, 232, 1.15, 2), # 0: blued machined steel magazine
    ( 512,   0, 512,  512, 232, 176,  18, 1.20, 2), # 1: stippled dark-FDE polymer frame
    (1024,   0, 512,  512, 236,  38, 240, 1.15, 2), # 2: DLC brushed gunmetal steel slide
    (1024, 512, 256,  256, 255,  12, 180, 1.00, 2), # 3: glowing green tritium 3-dot night sights
    (1280, 512, 256,  512, 238, 162,   0, 1.18, 1), # 4: forearm skin (under the sleeve)
    ( 512, 512, 512,  512, 230, 218,   0, 1.22, 2), # 5: combat sleeve fabric
    (   0, 512, 512,  512, 230, 152,  28, 1.22, 2), # 6: Oakley hard-knuckle leather/carbon gloves
]
VM_PACK = {0: (0, 0, 2), 4: (256, 0, 4)}; VM_UV = []                                                              # stored this many times denser than drawn: same texels, less layout space (the banners live in what that frees)
VM_GAIN = {6: (.95, .84, .70), 5: (.95, .84, .70), 2: (.66, .63, .61), 1: (.92, .82, .68)}                          # colour match: warm tan glove, near-black slide, dark-earth frame
for ii, (ox, oy, cw, ch, ao_b, rgh_b, met_b, gam, SS) in enumerate(VM_LAYOUT):
    im = g["images"][ii]; bv = g["bufferViews"][im["bufferView"]]; off = bv.get("byteOffset", 0); png_p = os.path.join(TMP, f"pistol_tex_{ii}.png")
    open(png_p, "wb").write(bin_data[off : off + bv["byteLength"]]); H, W = ch * SS, cw * SS
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", png_p, "-vf", f"scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    px = np.frombuffer(r, np.uint8).reshape(H, W, 3).astype(np.float32); px = (px / 255) ** gam * 255; l_ = lum(px)
    px = np.clip(px + (px - blur(px, .35, .35)) * .5, 0, 255)                                                      # undo the softness of the source
    ao = np.clip(ao_b - (1 - l_) * 52, 118, 255); rgh = np.full((H, W), float(rgh_b), np.float32); met = np.full((H, W), float(met_b), np.float32); hg = l_; det = 0
    if ii == 3: dot = l_ > .35; px[dot] = (165, 255, 192); ao[dot] = 255; rgh[dot] = 10; met[dot] = 160
    elif ii == 2: rgh = np.clip(rgh_b + (.42 - l_) * 78, 22, 108) + 78; met[:] = 60; det = 3                         # parkerised slide, edges worn shiny
    elif ii == 6: rgh = np.maximum(np.where(l_ < .16, 62, np.clip(rgh_b - (l_ - .25) * 48, 56, 212)), 150); met[:] = 0; det = 1; hg = l_ * .55 + blur(l_, 1.2, 1.2) * .45   # suede, rib knit and seams of the source; grain on top, no weave
    elif ii == 5: det = 1
    elif ii in (0, 1): det = 3
    met = met // 8 * 8 + det; px = np.clip(px * np.array(VM_GAIN.get(ii, (1, 1, 1)), np.float32), 0, 255)
    q = np.pad(hg, 1, mode="edge") * 2.85 * SS ** .5; gx, gy = q[1:-1, 2:] - q[1:-1, :-2], q[2:, 1:-1] - q[:-2, 1:-1]; x, y = grid(ch, cw)
    if ii == 1: st = np.sin(x * math.pi) * np.sin(y * math.pi); gx += .25 * np.cos(x * math.pi) * np.sin(y * math.pi); gy += .25 * np.sin(x * math.pi) * np.cos(y * math.pi)  # stippled grip
    nx, ny, f_ = VM_PACK.get(ii, (ox, oy, 1)); SS *= f_
    store(nx, ny, alb=u8(px), orm=u8(np.stack([ao, rgh, met], -1)), nxy=slopes_to_nxy(gx, gy)); VM_UV.append((nx, ny, cw / f_, ch / f_, 3.0 / f_))
SS = 4
# ==============================================================================
# 2) SURFACES. Walls, slabs, boards and benches start from photoscans; fasteners, joints, wear and markings are modelled on top as real relief.
# ==============================================================================
def spec(h, w, beta=2.0, seed=0, ax=1.0, ay=1.0, lo=0.0, hi=1.0):
    """Tileable noise with a 1/f^(beta/2) spectrum, zero mean, unit variance. ax/ay > 1 stretch it along x/y, lo..hi = band (fraction of the Nyquist
    frequency at one texel per unit). The coarse part does not depend on SS; higher densities only add finer octaves."""
    r = np.random.default_rng(5000 + seed); H, W = h * SS, w * SS; F = np.fft.rfft2(r.standard_normal((h, w))).astype(np.complex64)
    if SS > 1:
        G = np.fft.rfft2(np.random.default_rng(9000 + seed).standard_normal((H, W)).astype(np.float32)).astype(np.complex64) / SS; n, m = h // 2, w // 2; G[:n, :m] = F[:n, :m]; G[-n+1:, :m] = F[-n+1:, :m]; F = G
    fy, fx = np.meshgrid(np.fft.fftfreq(H) * 2 * SS * ay, np.fft.rfftfreq(W) * 2 * SS * ax, indexing="ij"); f = np.hypot(fx, fy).astype(np.float32)
    A = np.where(f > 0, np.maximum(f, 2 / max(h, w)) ** (-beta / 2), 0) * (f >= lo)
    if hi < 1: A = A * np.exp(-(f / max(hi, 1e-3)) ** 4)
    n = np.fft.irfft2(F * A, (H, W)); return ((n - n.mean()) / n.std()).astype(np.float32)
def lumto(a, rgb): return a * (np.array(rgb, np.float32) / np.maximum(a.mean((0, 1)), 1e-3))      # set the average colour
def walk(h, w, n, step, seed, jit=.35, drift=None, wd=.30):
    """Mask of n wandering hairlines (cracks, scratches) of half width wd units, antialiased, tileable."""
    r = np.random.default_rng(seed); H, W = h * SS, w * SS; m = np.zeros((H, W), np.float32); k_ = max(1, int(math.ceil(wd * SS)))
    for _ in range(n):
        x, y, a = r.uniform(0, w), r.uniform(0, h), r.uniform(0, 6.283) if drift is None else drift + r.normal() * .12; L = max(8, int(r.uniform(.4, 1) * step)); t = np.arange(L)
        an = a + np.cumsum(r.normal(size=L)) * jit; px_, py_ = x + np.cumsum(np.cos(an)) * .7, y + np.cumsum(np.sin(an)) * .7; q = np.minimum(1, np.minimum(t / 12, (L - t) / 12)) * r.uniform(.6, 1, L)
        ti = np.linspace(0, L - 1, L * SS); px_, py_, q = (np.interp(ti, t, v) for v in (px_ * SS, py_ * SS, blur(q[None], 0, 0)[0])); xi, yi = np.floor(px_).astype(int), np.floor(py_).astype(int)
        for j in range(-k_, k_ + 2):
            for i in range(-k_, k_ + 2): np.maximum.at(m, ((yi + j) % H, (xi + i) % W), np.clip(wd * SS + .5 - np.hypot(xi + i - px_, yi + j - py_), 0, 1) * q)
    return m
def specks(h, w, n, rmin, rmax, seed):
    """n small tileable chips with a skewed size distribution and ragged outlines."""
    r = np.random.default_rng(seed); H, W = h * SS, w * SS; m = np.zeros((H, W), np.float32)
    for _ in range(n):
        cx, cy, q = r.uniform(0, W), r.uniform(0, H), (rmin + (rmax - rmin) * r.random() ** 3) * SS; k = int(q * 1.4 + 3); ys = np.arange(int(cy) - k, int(cy) + k + 1); xs = np.arange(int(cx) - k, int(cx) + k + 1)
        dx, dy = xs[None] + .5 - cx, ys[:, None] + .5 - cy; t = np.arctan2(dy, dx); p = r.uniform(0, 6.283, 3); e = .16 * np.sin(2 * t + p[0]) + .12 * np.sin(3 * t + p[1]) + .08 * np.sin(7 * t + p[2])
        ix = np.ix_(ys % H, xs % W); m[ix] = np.maximum(m[ix], np.clip(q * (1 + e) + .5 - np.hypot(dx, dy), 0, 1) * min(1, q * 1.6))
    return m

def timber(h, w, boards, px, seed, tones, ring=.020, knots=.6, wear=1.0, gap=(14, 9, 6), chk=1.0):
    """Sawn boards, grain along x. Every pixel is placed in its own log: the radius from a wandering pith gives cathedral arches,
    straight grain and rings bending round knots without any drawing. px = metres per texel, tones = dark -> light ramp."""
    ph = h / boards; x, y = grid(h, w); out = Z((h, w, 3)); dep = Z((h, w)); rough = Z((h, w)); r = np.random.default_rng(seed)
    fib = spec(h, w, .9, seed + 1, 34, 1); fib2 = spec(h, w, 1.2, seed + 2, 90, 1.4); blot = spec(h, w, 2.6, seed + 3, 3.0, 1); wob = spec(h, w, 3.2, seed + 4, 7, 1.2); chip = spec(h, w, 1.5, seed + 5, 5, 1)
    ramp = np.array(tones, np.float32); tx = np.linspace(0, 1, len(ramp))
    for b in range(boards):
        s = slice(round(b * ph * SS), round((b + 1) * ph * SS)); X, Y = x[s] * px, (y[s] - b * ph - ph / 2) * px; roll = int(r.integers(w)); R_ = lambda n: np.roll(np.roll(n, roll * SS, 1), int(r.integers(h)) * SS, 0)[s]
        W_ = R_(wob); py, pz = r.uniform(-.5, .5) * ph * px, r.uniform(.03, .11); L = w * px; tilt = r.uniform(-.035, .035)
        z = pz + tilt * np.sin(2 * math.pi * (X / L + r.random())) + .010 * W_; rad = np.hypot(Y - py - .012 * np.sin(2 * math.pi * (X / L + r.random())), z)
        kn = np.zeros_like(rad)
        for _ in range(int(r.random() < knots) + int(r.random() < knots * .4)):
            kx, ky, kr = r.uniform(.08, .92) * L, r.uniform(-.28, .28) * ph * px, r.uniform(.007, .014); dx = np.minimum(np.abs(X - kx), L - np.abs(X - kx)); d2 = (dx / 2.4) ** 2 + (Y - ky) ** 2
            rad = rad + .040 * np.exp(-d2 / (kr * 2.6) ** 2); kn = np.maximum(kn, 1 - ss(kr * .55, kr * 1.15, np.sqrt((dx / 1.5) ** 2 + (Y - ky) ** 2)))
        ph_ = rad / ring + .35 * np.interp(rad, np.linspace(0, .5, 60), r.standard_normal(60)); fr = ph_ % 1.0; late = ss(.25, .93, fr) * (1 - ss(.93, 1.0, fr))   # pale spring wood -> dark summer wood -> hard edge
        F, G, B = R_(fib), R_(fib2), R_(blot); v = .58 - .17 * late + .045 * F + .035 * G + .05 * B + r.uniform(-.08, .08) - .38 * kn
        pores = ss(1.25, 2.1, R_(fib)) * (.5 + .5 * late); v -= .09 * pores
        ck = ss(2.0, 2.6, R_(fib2)) * chk; e = np.minimum(y[s] - b * ph, (b + 1) * ph - y[s]); gp = 1 - ss(.5, 1.7, e); arr = ss(1.5, 3.4, e + .6 * R_(chip)); v = v - .18 * ck - .08 * (1 - arr) * wear
        c = np.stack([np.interp(np.clip(v, 0, 1), tx, ramp[:, k]) for k in range(3)], -1); hue = r.uniform(-.05, .05); c = c * np.array([1 + hue * .5, 1, 1 - hue]) * r.uniform(.88, 1.10)
        c = c * (1 + .16 * np.exp(-((e - 2.6) / 1.0) ** 2) * wear)[..., None]; c = mix(c, gap, np.maximum(gp, .55 * ck * wear)); out[s] = c
        dep[s] = np.maximum.reduce([gp * .013, ck * .0045, ((1 - late) * .0016 + np.clip(-F, 0, 2) * .0007 + pores * .0012 + (1 - arr) * .0016) * wear, kn * .0014]); rough[s] = (.5 - late) * 34 - F * 12 + pores * 26 + kn * 24 + B * 9 + ck * 40   # weathered: soft spring wood erodes, hard rings stand proud and polish
    return out, dep, rough

def bolt(a, dep, x, y, cx, cy, r, col=(108, 105, 101), h=.006, head="dome", washer=0.0, sy=1.0, seed=0):
    """A real fastener: the head stands h metres proud (depth 0 at its crown, the surface around it sits h deep), so normal map, cavity AO and
    parallax all see it. head: dome | hex | slot | cross | nail. washer = washer radius / head radius, sy = vertical texel stretch. -> a, dep, mask"""
    dx, dy = x - cx, (y - cy) * sy; t = np.hypot(dx, dy); r0 = np.maximum(np.maximum(np.abs(dx) * .866 + np.abs(dy) * .5, np.abs(dy)), 0) if head == "hex" else t; m = ss(-.5, .5, r - r0); q = np.clip(r0 / r, 0, 1)
    dep = np.maximum(dep, h * ss(-.2 * r - 3.2, -.6, r * max(1, washer) - t) * 1.0); a = a * (1 - .50 * ss(-.55 * r - 1.5, 0, r * max(1, washer) - t) * (1 - ss(-.5, .5, r * max(1, washer) - t)))[..., None]                    # grime in the contact ring
    c = np.array(col, np.float32) * (1 + .10 * np.sin(dx * 1.7 + cy) * np.cos(dy * 2.1 + cx))[..., None]
    if washer: w_ = ss(-.5, .5, r * washer - t); a = a * (1 - w_[..., None]) + c * .82 * w_[..., None]; dep = dep * (1 - w_) + h * .72 * w_; a = a * (1 - .45 * np.exp(-((r0 - r - .7) / .8) ** 2) * w_)[..., None]
    top = {"dome": h * (1 - np.sqrt(np.clip(1 - q * q, 0, 1))), "slot": h * .35 * q ** 4, "cross": h * .5 * q ** 3, "nail": h * .4 * q ** 3, "hex": h * (.55 * ss(.80, 1.0, q) + .12 * ss(.60, .66, t / r))}[head]
    dep = dep * (1 - m) + top * m; a = a * (1 - m[..., None]) + c * m[..., None]; an = .6 + cx * .37 + cy * .71
    if head in ("slot", "cross"):
        for k in range(2 if head == "cross" else 1): u, v = dx * math.cos(an + k * 1.571) + dy * math.sin(an + k * 1.571), -dx * math.sin(an + k * 1.571) + dy * math.cos(an + k * 1.571); s_ = ss(-.5, .5, max(.7, r * .16) - np.abs(v)) * ss(-.5, .5, r * .72 - np.abs(u)); dep = dep * (1 - s_) + h * .85 * s_; a = mix(a, (24, 23, 23), s_ * .8)
    return a, dep, m
def crater(a, dep, x, y, cx, cy, r, depth=.010, lip=.0012, sy=1.0, dark=(20, 19, 20), rag=.0, k=0):
    """Hole with a crushed rim: the lip rises above, the bore drops below the surface (needs dep >= lip around it)."""
    dx, dy = x - cx, (y - cy) * sy; t = np.hypot(dx, dy); rr = r * (1 + rag * np.sin(np.arctan2(dy, dx) * 5 + k)); lp = np.exp(-((t - rr * 1.35) / (rr * .30)) ** 2); b_ = ss(-.6, .6, rr - t)
    dep = np.maximum(dep - lip * lp, 0) * (1 - b_) + depth * (.45 + .55 * np.clip(1 - t / rr, 0, 1)) * b_; return mix(a, dark, b_ * .92), dep
def put(ox, oy, a, ao, rgh, met, dep=0, px=.004, det=0, rim=3, slope=None, vary=1.0):
    """put_tile + PBR rules + shared detail layer: the low three bits of the metal channel pick the detail tile (0 none, 1 mineral, 2 wood fibre, 3 worn paint / metal, 4 weave)."""
    # Coupling measured on CC0 scans (ambientCG): dirt and pits are both darker and rougher; metalness is a yes/no property.
    h, w = a.shape[0] // SS, a.shape[1] // SS; l_ = lum(np.clip(a, 0, 255)); rgh = rgh + vary * (4 * spec(h, w, 1.2, ox + oy) - np.clip((l_ / np.maximum(blur(l_, 12, 12), .02) - 1) * 60, -26, 26))
    met = np.where(np.broadcast_to(np.asarray(met, np.float32), a.shape[:2]) > 100, 248, 0); o = orm3(h, w, ao, rgh, met); o[..., 2] = np.clip(np.round(o[..., 2] / 8), 0, 31) * 8 + det
    put_tile(ox, oy, a, o, None, np.asarray(dep, np.float32), px, rim, slope)
def boards(name, h, w, n, y0, bh, stops, seed, x0=0.0, fw=1.0, gain=1.0):
    """n full-length boards cut out of a scan of planks (first joint at y0, pitch bh, fractions of the tile), each from another place, flipped and toned on its own, so nothing repeats."""
    r = np.random.default_rng(seed); ph = h / n; A = scan(name, h, w, x0, y0, fw, bh * n); cols = tint(A[0], *stops); out = [np.empty_like(m) for m in (cols, *A[1:])]; order = r.permutation(n)
    for b in range(n):
        d, q = slice(round(b * ph * SS), round((b + 1) * ph * SS)), order[b]; s0 = round(q * ph * SS); src = slice(s0, s0 + d.stop - d.start); fx, fy = r.random() < .5, r.random() < .5; sh = int(r.integers(w * SS)); f = r.uniform(.86, 1.12); hue = r.uniform(-.045, .045)
        for k, m in enumerate((cols, *A[1:])):
            v = np.roll(m[src], sh, 1); v = v[:, ::-1] if fx else v; v = v[::-1] if fy else v
            if k == 0: v = v * f * np.array([1 + hue * .5, 1, 1 - hue], np.float32)
            if (k == 2 and fx) or (k == 3 and fy): v = -v
            out[k][d] = v
    return out[0], out[1], out[2] * gain, out[3] * gain, out[4]

# --- stall wall: eight sawn boards, 2.5 x 2.5 m, coach bolts, handled edges -------------------------------------------------
WALLTONES = ((20, 12, 9), (46, 27, 18), (82, 49, 31), (118, 73, 46), (150, 98, 62), (186, 132, 88))
x, y = grid(512, 512); a, rg, gx, gy, ht = boards("Planks007", 512, 512, 8, .0, .1112, ((30, 17, 11), (92, 55, 35), (166, 112, 72)), 31, gain=1.25)
e = np.minimum(y % 64, 64 - y % 64) + .5 * spec(512, 512, 1.7, 34, 5, 1); gp = 1 - ss(.6, 1.9, e); arr = ss(1.6, 4.2, e); a = a * (1 + .14 * np.exp(-((e - 3.2) / 1.1) ** 2) - .20 * (1 - arr))[..., None]; a = mix(a, (14, 9, 6), gp); dep = np.maximum(gp * .014, (1 - arr) * .0018) + .0012 * (1 - ht)
st = spec(512, 512, 2.8, 71, 1.6, 1); a *= (1 - .20 * ss(.4, 1.8, st) - .22 * (1 - ss(0, 44, np.minimum(x, 512 - x))))[..., None]                       # damp stains, dirty ends
sc = walk(512, 512, 26, 60, 72, .03, 0.0); a = mix(a, (176, 132, 94), sc * .30); mt = Z((512, 512)); ao = Fu((512, 512), 244.); rg = (rg - rg.mean()) * .9 + 40 * gp
for p in range(8):
    for bx in (14, 498):
        for by in (.25, .75):
            cy = (p + by) * 64; d = np.hypot(x - bx, y - cy); a *= (1 - .45 * np.exp(-(np.maximum(d - 6, 0) / 3.6) ** 2) - .20 * np.exp(-((x - bx) / 3) ** 2) * ss(0, 6, y - cy) * (1 - ss(14, 30, y - cy)))[..., None]  # contact dirt + rust run
            a, dep, m = bolt(a, dep, x, y, bx, cy, 4.6, (104, 100, 95), .013, "dome", 1.42); w_ = disc(x, y, bx, cy, 6.6); mt = np.maximum(mt, w_ * 176); rg = rg * (1 - w_) - 60 * w_; gx, gy = gx * (1 - w_), gy * (1 - w_)
    for bx in (170, 342):                                                                                            # countersunk nails into the studs
        for by in (.22, .78): cy = (p + by) * 64; a, dep, m = bolt(a, dep, x, y, bx + ((p * 7) % 5 - 2), cy, 1.9, (70, 64, 60), .0035, "nail"); mt = np.maximum(mt, m * 120)
put(0, 1024, a, ao, 164 + rg, mt, dep, .0049, 2, slope=(gx, gy))
# --- bench tops: five planed boards, satin oil, dents and tool marks ---------------------------------------------------------
TABLETONES = ((66, 40, 24), (104, 66, 41), (138, 91, 58), (164, 112, 73), (186, 134, 90), (206, 158, 112))
a, rg, gx, gy, ht = boards("Planks037A", 256, 512, 5, .0, .0625, ((62, 35, 21), (116, 70, 42), (158, 106, 68)), 37, gain=.45); x, y = grid(256, 512); st = spec(256, 512, 2.6, 74)
e = np.minimum(y % 51.2, 51.2 - y % 51.2); gp = 1 - ss(.4, 1.1, e); a = a * (1 + .10 * np.exp(-((e - 2.2) / .8) ** 2))[..., None]; a = mix(a, (40, 25, 16), gp); dep = gp * .006 + .0007 * (1 - ht); rg = (rg - rg.mean()) * .6 + 30 * gp
sc = walk(256, 512, 40, 46, 75, .05, wd=.2); a = mix(a, (92, 60, 40), sc * .42); a *= (1 - .16 * ss(.7, 1.9, st))[..., None]; rng_ = ringm(x, y, 372, 92, 15, 1.4) * .5 + ringm(x, y, 120, 170, 13, 1.2) * .4
a *= (1 - .26 * rng_)[..., None]; put(512, 1024, a, 246, 96 + rg + st * 9, 0, dep, .0035, 2, slope=(gx, gy))

# --- power-trowelled slab floor, 2.5 m, two different slabs -------------------------------------------------------------------
for k, oy, SS in ((0, 0, 4), (1, 512, 2)):
    x, y = grid(512, 512); A = scan("Concrete036", 512, 512) if k == 0 else tuple(m[::-1, ::-1] for m in scan("Concrete036", 512, 512, 0, 0, 1, 1, True)); a, rg, gx, gy, ht = A
    l_ = lum(a); wide = blur(l_, 60, 60); a = tint(a / (wide / wide.mean())[..., None] ** .55, (56, 53, 51), (76, 72, 68), (98, 92, 86), 1, 99); fi = spec(512, 512, .5, 84 + k, lo=.2); a *= (1 + .035 * fi)[..., None]
    if k: gx, gy = -gx, -gy
    ck = walk(512, 512, 2, 420, 94 + k, .22); a = mix(a, (30, 30, 32), ck * .45); sr = walk(512, 512, 60, 90, 96 + k, .03, wd=.16); a = mix(a, (118, 118, 118), sr * .22); sk = blur(walk(512, 512, 7, 260, 98 + k, .012), 1.6, 1.6); a = mix(a, (34, 34, 35), np.clip(sk * 1.4, 0, .45))
    pt = specks(512, 512, 46, .8, 2.3, 100 + k); a = mix(a, (34, 34, 36), pt * .75); oil = ss(1.25, 2.2, spec(512, 512, 3.0, 102 + k)); a *= (1 - .30 * oil)[..., None]
    e = np.minimum(np.minimum(x, 512 - x), np.minimum(y, 512 - y)); jw = 1 - ss(.9, 1.7, e + .10 * spec(512, 512, 1.5, 104 + k)); a *= (1 - .20 * np.exp(-(e / 16) ** 2))[..., None]; a = mix(a, (15, 15, 17), jw * .92); a *= (1 + .10 * np.exp(-((e - 4) / 1.4) ** 2))[..., None]
    wet = ss(.35, 1.5, spec(512, 512, 2.9, 106 + k)); put(1536, oy, a, 246 - jw * 90, 92 + (rg - rg.mean()) * .75 - wet * 36 + jw * 70, 0, np.maximum.reduce([jw * .007, ck * .0022, pt * .0022]), .0049, 1, 0, slope=(gx * .8, gy * .8))

SS = 4
# --- form-cast concrete wall, 3 x 3 m, four panels ------------------------------------------------------------------------------
x, y = grid(512, 512); a, rg, gx, gy, ht = scan("Concrete008", 512, 512, 0, 0, 2 / 3, 2 / 3); wash = ss(.5, 1.9, spec(512, 512, 2.2, 116, 1, 7)); fi = spec(512, 512, .4, 112, lo=.25)
pid = (x // 256 + 2 * (y // 256)).astype(int); a = tint(a, (47, 50, 56), (77, 81, 89), (104, 107, 113), 2, 99) * (1 + np.array([.05, -.06, -.03, .06])[pid] + .03 * fi)[..., None]
a = mix(a, (126, 126, 126), wash * .14); a *= (1 - .22 * ss(.6, 2.0, spec(512, 512, 2.3, 117, 1, 6)))[..., None]                                       # lime runs, dirt runs
bug = specks(512, 512, 420, .45, 2.0, 118) * (.5 + .5 * ss(-.5, 1, spec(512, 512, 2, 119))); a = mix(a, (38, 39, 43), bug * .80); a *= (1 + .22 * roll(bug, 1, 0) * (1 - bug))[..., None]
ck = walk(512, 512, 3, 260, 120, .25); a = mix(a, (44, 45, 49), ck * .6); jx, jy = np.minimum(x % 256, 256 - x % 256), np.minimum(y % 256, 256 - y % 256); e = np.minimum(jx, jy); jw = 1 - ss(1.0, 1.9, e + .08 * fi)
a *= (1 + .13 * np.exp(-((e - 3.6) / 1.2) ** 2) - .12 * np.exp(-(jy / 14) ** 2))[..., None]; a = mix(a, (20, 21, 25), jw * .92); dep = np.maximum.reduce([jw * .008, bug * .0030, ck * .002]); ao = 246 - jw * 100
for qx in (0, 256):
    for qy in (0, 256):
        for cx, cy in ((44, 44), (212, 44), (44, 212), (212, 212)):
            cx += qx; cy += qy; d = np.hypot(x - cx, y - cy); m = disc(x, y, cx, cy, 3.6); a *= (1 + .10 * np.exp(-((d - 5.6) / 1.1) ** 2) - .20 * np.exp(-((x - cx) / 2.6) ** 2) * ss(0, 5, y - cy) * (1 - ss(12, 60, y - cy)))[..., None]; a = mix(a, (21, 22, 26), m * .92); dep = np.maximum(dep, m * .022); ao = ao - 90 * m; lp = np.exp(-((d - 5.2) / 1.2) ** 2); dep = dep + .002 * (1 - m) * (1 - lp) * (1 - ss(6, 34, d))
put(1536, 1024, a, ao, 200 + (rg - rg.mean()) * .6 - wash * 14, 0, dep, .0059, 1, slope=(gx, gy))

# --- corrugated deck 256x256 = 1.25 x 1.25 m, 8 trapezoid ribs: lap joint with screws at the top, dust in the valleys -------------
def deck(size, ribs, base, seed, amt=1.0):
    x, y = grid(size, size); t = (x / size * ribs) % 1.0; tri = np.abs(t - .5) * 2; crown = 1 - ss(.36, .60, tri); fl = 1 - crown; cl = spec(size, size, 2.4, seed); dr = spec(size, size, 1.6, seed + 1, 1, 12); fi = spec(size, size, .6, seed + 2, lo=.15)
    a = np.array(base, np.float32) * ((.46 + .54 * crown) * (1 + .09 * cl + .07 * dr + .03 * fi))[..., None]; a *= (1 + .22 * np.exp(-((tri - .37) / .055) ** 2))[..., None]                                    # rolled edge catches the light
    rs = ss(1.4, 2.6, dr + .5 * cl) * amt; a = mix(a, (80, 64, 54), rs * .30); global cl_; cl_ = cl; return x, y, a, crown, rs, fi
x, y, a, crown, rs, fi = deck(256, 8, (54, 56, 62), 121); lap = np.exp(-((y - 5) / 1.3) ** 2); a *= (1 - .45 * lap)[..., None]; dep = .006 * crown + .034 * (1 - crown) + .004 * ss(6, 8, y) * crown
for i in range(8):
    if i % 2: a, dep, _ = bolt(a, dep, x, y, i * 32, 15, 2.7, (104, 104, 107), .007, "hex", 1.5)                             # self-drilling screws on the crowns
put(512, 1280, a, 246 - (1 - crown) * 96, 112 + rs * 70 + fi * 8 + 10 * cl_, 0, dep, .0049, 3, 0)
x, y, a, crown, rs, fi = deck(128, 4, (56, 60, 68), 125, .7); put(1664, 1920, a, 246 - (1 - crown) * 90, 116 + rs * 60 + 10 * cl_, 0, .030 * (1 - crown), .0078, 3, 0)
# --- painted structural steel 128x256 = .5 x 1 m: brush-out, runs, chips through to primer and bright metal ------------------------
x, y = grid(256, 128); a, rg, gx, gy, ht = scan("Metal021", 256, 128, 0, 0, .5, 1); rust = .7 * ss(16, 48, a[..., 0] - a[..., 2]); l_ = lum(a); cl = spec(256, 128, 2.5, 131); dr = spec(256, 128, 1.7, 132, 1, 8)
steel = np.array([50, 55, 64], np.float32) * (1 + .75 * (l_ / np.maximum(blur(l_, 40, 40), .05) - 1) * (1 - rust) + .07 * cl + .06 * dr)[..., None]; a = steel * (1 - .7 * rust[..., None]) + a * np.array([.62, .56, .54]) * .7 * rust[..., None]
ch = ss(2.35, 2.55, spec(256, 128, 2.0, 134, lo=.02)); a = mix(a, (128, 128, 130), ch * .60); sr = walk(256, 128, 26, 44, 135, .04, wd=.2); a = mix(a, (138, 140, 144), sr * .34)
put(768, 1280, a, 244, 112 + (rg - rg.mean()) * .4 + 60 * rust + dr * 10 - ch * 30, ch * 255, ch * .0010, .0039, 3, slope=(gx * .8, gy * .8))

# --- shared detail tiles, 256x256 each, denser than the surface they sit on: R = tone (128 = unchanged), GB = normal ----
def detail(k, tone, hgt, n_amt):
    gx_ = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * n_amt; gy_ = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * n_amt; ox, oy = 1024 + (k - 1) % 2 * 256, 1024 + (k - 1) // 2 * 256
    store(ox, oy, alb=u8(np.stack([128 + tone, 128 - gx_, 128 - gy_], -1)), orm=np.broadcast_to(np.array([255, 128, 0], np.uint8), (256, 256, 3)).copy())
SS = 1
sp, pt = spec(256, 256, .8, 141, lo=.03), specks(256, 256, 260, .5, 2.4, 142); h_ = .5 * sp + .35 * spec(256, 256, 1.8, 143) - 2.6 * pt; detail(1, 13 * sp + 9 * spec(256, 256, 2, 144) - 46 * pt + 16 * specks(256, 256, 300, .5, 1.6, 145), h_, 15)
f1, f2 = spec(256, 256, .7, 146, 22, 1), spec(256, 256, 1.4, 147, 60, 1.5); po = ss(1.5, 2.3, f1); f1 = .8 * f1 + .6 * spec(256, 256, 1.6, 153, 40, 1); detail(2, 10 * f1 + 8 * f2 - 30 * po, .5 * f1 + .4 * f2 - 1.2 * po, 7)
op, sr, sn = spec(256, 256, 2.4, 148, lo=.05, hi=.5), walk(256, 256, 34, 110, 149, .02), spec(256, 256, .6, 150, lo=.1); detail(3, 5 * op + 4 * sn + 22 * sr - 16 * walk(256, 256, 14, 90, 151, .03), 1.0 * op + .12 * sn - 1.1 * sr, 12)
x, y = grid(256, 256); q = 8.0; ov = ((x // q + y // q) % 2) > 0; wv = np.where(ov, np.cos((y % q / q - .5) * math.pi), np.cos((x % q / q - .5) * math.pi)); sn = spec(256, 256, .8, 152); detail(4, 22 * (wv - .62) + 7 * sn, 1.5 * wv + .2 * sn, 16)
SS = 4
CREAM, NAVY, RED = (214, 203, 184), (34, 40, 54), (186, 38, 34)
_glyph = {}
def text(h, w, s_, cx, cy, cap, squeeze=.86, italic=False):
    """Lettering of cap height `cap` units centred on (cx, cy), rasterised from a real font at the density of the tile."""
    key = (s_, italic)
    if key not in _glyph:
        font = subprocess.run(["fc-match", "-f", "%{file}", "Liberation Sans:bold" + (":italic" if italic else "")], capture_output=True, text=True).stdout or "sans"
        W = 180 * len(s_) + 120; r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={W}x300,format=gray", "-vf", f"drawtext=fontfile={font}:expansion=none:text='{s_}':fontsize=220:fontcolor=white:x=60:y=40", "-frames:v", "1", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
        m = np.frombuffer(r, np.uint8).reshape(300, W); ys, xs = np.where(m > 100); _glyph[key] = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255
    g_ = _glyph[key]; gh, gw = g_.shape; k = gh / cap; x, y = grid(h, w); u, v = (x - cx) * k / squeeze + gw / 2 - .5, (y - cy) * k + gh / 2 - .5
    n = max(1, int(round(k / SS))); out = 0                                                                         # box filter over the texel footprint
    for j in range(n):
        for i in range(n):
            uu, vv = u + ((i + .5) / n - .5) * k / SS / squeeze, v + ((j + .5) / n - .5) * k / SS; ui, vi = np.round(uu).astype(int), np.round(vv).astype(int); ok = (ui >= 0) & (ui < gw) & (vi >= 0) & (vi < gh); out = out + np.where(ok, g_[np.clip(vi, 0, gh - 1), np.clip(ui, 0, gw - 1)], 0)
    return (out / (n * n)).astype(np.float32)
# --- LED tube 64x256 | hazard stripes 64x256 ---
x, y = grid(256, 64); core = 1 - ss(21, 24, np.abs(x - 32)); a = mix(Fu((256, 64, 3), 46.0), (255, 247, 226), core)
put_tile(896, 1280, a, orm3(256, 64, 255, np.where(core > .5, 8, 110), 0), None, (1 - core) * .002, rim=0)
SS = 2; x, y = grid(256, 64); n = spec(256, 64, 1.8, 64); q = ((x + y) % 42) / 21 - 1; s = ss(-.05, .05, np.minimum(np.abs(q), 1 - np.abs(q)) * np.sign(q)); worn = ss(1.1, 1.5, spec(256, 64, 1.6, 65))
a = mix(mix(Fu((256, 64, 3), 26), (206, 150, 22), s) * (1 + .10 * n)[..., None], (74, 74, 76), worn * .8); put_tile(960, 1280, a, orm3(256, 64, 240, 140 + 60 * worn, 0), None, worn * .0004, rim=0); SS = 4

# --- targets --------------------------------------------------------------------------------------------------------------------
def bullseye(a, x, y, cx, cy, R, rings):
    for r, col in rings: a = mix(a, np.array(col), disc(x, y, cx, cy, R * r))
    return a
def board(h, w, base, seed):
    """Painted plywood face: brush marks, handling dirt."""
    return np.array(base, np.float32) * (1 + .030 * spec(h, w, 2.2, seed) + .022 * spec(h, w, .9, seed + 1, 18, 1) - .10 * ss(.9, 2.4, spec(h, w, 2.4, seed + 2)))[..., None]
def shots(a, rg, dep, x, y, pts, r, seed):
    """Bullet holes in painted wood: ragged bore, splintered bare rim, hairline splits."""
    q = np.random.default_rng(seed)
    for i, (cx, cy) in enumerate(pts):
        dx, dy = x - cx, y - cy; t = np.arctan2(dy, dx); d = np.hypot(dx, dy); p = q.uniform(0, 6.28, 3); e = 1 + .22 * np.sin(3 * t + p[0]) + .18 * np.sin(7 * t + p[1]) + .12 * np.sin(13 * t + p[2])
        rimm = 1 - ss(r * 1.5, r * 2.0, d / e); a = mix(a, (176, 140, 98), rimm * .9); a = a * (1 - .25 * rimm * np.abs(np.sin(9 * t + p[1])))[..., None]; b_ = ss(-.5, .5, r * (.8 + .2 * e) - d); a = mix(a, (16, 13, 11), b_)
        dep = np.maximum(dep, np.maximum(b_ * .016, rimm * .0016 * (1 + .5 * np.sin(11 * t)))); rg = rg + 50 * rimm * (1 - b_)
    return a, rg, dep
x, y = grid(256, 256); r = np.hypot(x - 128, y - 128)                                                               # round swinging bullseye
a = board(256, 256, CREAM, 72); a = bullseye(a, x, y, 128, 128, 122, ((.60, NAVY), (.52, CREAM), (.50, NAVY), (.36, CREAM), (.17, RED), (.05, CREAM))); a = mix(a, NAVY, ringm(x, y, 128, 128, 98, 1.0) * .7)
pts = [(128 + 108 * math.cos(k * math.pi / 4 + .3), 128 + 108 * math.sin(k * math.pi / 4 + .3)) for k in range(8)]; dep = Z((256, 256)) + .003 * ss(116, 124, r); rg = Fu((256, 256), 150.)
a, rg, dep = shots(a, rg, dep, x, y, [(150, 92), (92, 158), (170, 148), (116, 62)], 3.4, 5)
for cx, cy in pts: a, dep, _ = bolt(a, dep, x, y, cx, cy, 3.6, (126, 120, 112), .005, "cross", 1.35)
a *= (1 - .55 * ss(117, 126, r))[..., None]; put(256, 1536, a, 246, rg, 0, dep, .0023, 3, 1)
def silhouette(a, x, y, h, w):
    a = mix(a, NAVY, np.maximum(ss(-.5, .5, sdbox(x, y, 92, 12, 164, 76, 14)), np.maximum(disc(x, y, 128, 138, 88), ss(-.5, .5, sdbox(x, y, 40, 138, 216, 250, 10)))))
    a = mix(a, CREAM, ringm(x, y, 128, 138, 80, .5) * .5); return a
def sdbox(x, y, x0, y0, x1, y1, r=0): qx, qy = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + r, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + r; return r - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0)
a = board(256, 256, (208, 200, 184), 73); a = silhouette(a, x, y, 256, 256); a = mix(a, CREAM, ss(-.5, .5, sdbox(x, y, 100, 20, 156, 64, 8))); a = mix(a, RED, ss(-.5, .5, sdbox(x, y, 112, 28, 144, 56, 5)))
a = bullseye(a, x, y, 128, 138, 74, ((1, CREAM), (.80, NAVY), (.60, CREAM), (.40, RED), (.14, CREAM)))
for q, (r_, c) in enumerate(((67, NAVY), (52, CREAM), (37, NAVY))):
    for sx_, sy_ in ((1, 0), (-1, 0), (0, 1), (0, -1)): a = mix(a, c, text(256, 256, str(7 + q), 128 + sx_ * r_, 138 + sy_ * r_, 7))
a = mix(a, (96, 90, 80), text(256, 256, "RX-24", 24, 247, 4.6)); a = mix(a, (96, 90, 80), text(256, 256, "25 M", 234, 247, 4.6))
e = np.minimum(np.minimum(x, 256 - x), np.minimum(y, 256 - y)); a = mix(a, (120, 92, 62), 1 - ss(2.5, 4, e + .5 * spec(256, 256, 1.4, 75))); a, rg, dep = shots(a, Fu((256, 256), 172.), Z((256, 256)), x, y, [(104, 118), (150, 160), (133, 128), (141, 92), (118, 181)], 3, 6)
for cx in (9, 247):
    for cy in (9, 247): a, dep, _ = bolt(a, dep, x, y, cx, cy, 2.6, (120, 116, 108), .004, "cross")
put(512, 1536, a, 246, rg, 0, dep, .0023, 3, 1)

# --- shoji lantern 128x128 and lit paper target 128x256: warm paper behind a wooden frame. Roughness below 16 = light source -------------
def paper(h, w, seed):
    """Glowing washi: long fibres, clouds, a hot centre."""
    f = walk(h, w, int(h * w / 210), 34, seed, .10, wd=.10); c = spec(h, w, 2.4, seed + 1); g_ = spec(h, w, .7, seed + 2); return 1 + .05 * c + .03 * g_ - .10 * f
WOODY3 = ((44, 27, 17), (92, 58, 36), (138, 92, 58))
x, y = grid(128, 128); fr = np.minimum.reduce([-sdbox(x, y, x0, y0, x1, y1, 1.5) for x0, y0, x1, y1 in ((12, 12, 61, 61), (67, 12, 116, 61), (12, 67, 61, 116), (67, 67, 116, 116))]); gl = ss(-.5, .5, -fr)
wv, wr, wx_, wy_, wh_ = scan("Planks037A", 128, 128, .02, .01, .25, .055); wh, *_ = scan("Planks037A", 128, 128, .30, .135, .055, .25, True); bars = np.where(np.minimum(np.abs(x - 6), np.minimum(np.abs(x - 64), np.abs(x - 122)))[..., None] < 6, tint(wh, *WOODY3), tint(wv, *WOODY3))
sh = np.exp(-(np.maximum(-fr, 0) / 7.0)); pp = paper(128, 128, 81) * (1 - .30 * sh); a = bars * (1 - gl[..., None]) + np.array([238, 176, 104], np.float32) * pp[..., None] * gl[..., None]
put_tile(1280, 1664, a, orm3(128, 128, 240 - gl * 150, 128 - gl * 120, 0), None, gl * .010 + (1 - gl) * .0004 * (1 - wh_), .0023, 3)
x, y = grid(256, 128); d = sdbox(x, y, 15, 26, 113, 236, 1); gl = ss(-.5, .5, d); wv, wr, gx_, gy_, wh_ = scan("Planks037A", 256, 128, .52, .26, .055, .5, True); fr_ = tint(wv, (120, 52, 14), (196, 96, 28), (238, 138, 52))
t = np.minimum(np.minimum(x, 128 - x), np.minimum(y, 256 - y)); fr_ = fr_ * (1 - .45 * np.exp(-(t / 2.0) ** 2) - .5 * np.exp(-((d + 1.2) / 1.4) ** 2))[..., None]; pp = paper(256, 128, 84) * (1 - .34 * np.exp(-np.maximum(d, 0) / 9)); a = fr_ * (1 - gl[..., None]) + np.array([236, 172, 100], np.float32) * pp[..., None] * gl[..., None]
rr_ = np.random.default_rng(87); hole = Z((256, 128)); tear = Z((256, 128))
for i in range(46):
    cx, cy, q = 64 + rr_.normal() * 15, 128 + rr_.normal() * 27, rr_.uniform(1.3, 3.6); t_ = np.arctan2(y - cy, x - cx); p = rr_.uniform(0, 6.28, 2); dd = np.hypot(x - cx, y - cy) / (1 + .25 * np.sin(3 * t_ + p[0]) + .2 * np.sin(5 * t_ + p[1])); hole = np.maximum(hole, ss(-.5, .5, q - dd)); tear = np.maximum(tear, np.exp(-((dd - q - .7) / .8) ** 2))
a = a * (1 - .30 * (tear * gl)[..., None]); a = mix(a, (74, 42, 18), hole * gl); g2 = gl * (1 - hole)
for cx, cy in ((7.5, 13), (120.5, 13), (7.5, 245), (120.5, 245)): a, _, _ = bolt(a, hole * 0, x, y, cx, cy, 2.8, (128, 118, 104), .004, "cross")
put_tile(1280, 1792, a, orm3(256, 128, 244 - g2 * 150, 136 - g2 * 128, 0), None, gl * .010 + hole * gl * .012, .0036, 3)

# --- traffic cone 256x128: orange PVC, two reflective honeycomb sleeves, scuffs, black foot ---------------------------------------------
x, y = grid(128, 256); sc = walk(128, 256, 60, 34, 98, .08, wd=.22); n = spec(128, 256, 2.2, 99); a = np.array([232, 84, 20], np.float32) * (1 + .05 * n - .10 * ss(70, 128, y) * ss(-.3, 1.5, spec(128, 256, 2, 100)))[..., None]; a = mix(a, (250, 150, 96), sc * .5)
hx = np.minimum(np.abs(((x + 2 * np.floor(y / 3.4641 % 2)) % 4) - 2), np.abs((y % 3.4641) - 1.732)); band = np.maximum(boxm(x, y, -9, 32, 999, 53), boxm(x, y, -9, 79, 999, 100)); bc = np.array([226, 222, 214], np.float32) * (1 - .10 * (1 - ss(.10, .35, hx)) - .10 * ss(.6, 2, spec(128, 256, 1.8, 101)))[..., None]
a = a * (1 - band[..., None]) + bc * band[..., None]; ed = np.minimum(np.minimum(np.abs(y - 32), np.abs(y - 53)), np.minimum(np.abs(y - 79), np.abs(y - 100))); a *= (1 - .25 * np.exp(-(ed / .8) ** 2))[..., None]; a = mix(a, (28, 28, 30), ss(125, 127, y))
put(1792, 1664, a, 244, 128 + 40 * sc - 46 * band + 8 * n, 0, .0010 * (1 - band) + sc * .0004, .0035, 0, 0)

# --- raw chain steel 64x128 | conveyor belt rubber 64x128 | stand cabinet 128x128 | drain grate 128x64 -------------------------------------
x, y = grid(128, 64); m, rg, gx, gy, ht = scan("Metal037", 128, 64, .1, .1, .12, .25); a = np.array([150, 151, 155], np.float32) * (.55 + .45 * lum(m) / lum(m).mean())[..., None]; ru = ss(1.3, 2.4, spec(128, 64, 1.8, 104)); a = mix(a, (104, 66, 44), ru * .7); put(640, 1920, a, 240, 74 + 90 * ru, 255 * (ru < .5), 0, .006, 3, 0, slope=(gx, gy))
m, rg, gx, gy, ht = scan("Rubber004", 128, 64, 0, 0, .12, .25); cl = 1 - ss(1.2, 2.6, np.abs((y % 16) - 8)); a = np.array([40, 41, 45], np.float32) * (.75 + .30 * lum(m) / lum(m).mean() + .30 * cl)[..., None]; a = mix(a, (96, 92, 86), ss(.8, 2.4, spec(128, 64, 1.9, 105) + cl) * .35); put(704, 1920, a, 236 - 40 * (1 - cl), 176, 0, .004 * (1 - cl), .0094, 0, 0, slope=(gx, gy))

# ==============================================================================
# PROPS, drawn from shapes instead of being cut out of the render: no baked highlights, no mirrored halves, crisp at arm's length.
# ==============================================================================
def edge(h, w): x, y = grid(h, w); return np.minimum(np.minimum(x, w - x), np.minimum(y, h - y))
def enamel(h, w, base, seed, chips=.0, rust=.0, prim=(74, 44, 32), where=None):
    """Sprayed metal: mottled coat, runs, scratches and rubbed-through chips with a raised primer rim, scanned rust bleeding out of them. -> albedo, rough, metal, depth"""
    q = np.random.default_rng(seed); f_ = min(.5, w * SS / 2048), min(.5, h * SS / 2048); pm = scan("PaintedMetal004", h, w, q.uniform(0, 1 - f_[0]), q.uniform(0, 1 - f_[1]), *f_); rs = scan("Rust007", h, w, q.uniform(0, 1 - f_[0]), q.uniform(0, 1 - f_[1]), *f_)
    cl, dr, fi = spec(h, w, 2.4, seed), spec(h, w, 1.8, seed + 1, 1, 6), spec(h, w, .6, seed + 2, lo=.2); pg = (pm[1] - pm[1].mean()) / (pm[1].std() + 1); a = np.array(base, np.float32) * (1 + .06 * cl + .05 * dr + .02 * fi - .03 * pg)[..., None]
    wear = np.minimum(pm[0][..., 1], pm[0][..., 2]) / 255; n = spec(h, w, 2.1, seed + 3, lo=.012); f = n + (where if where is not None else 0) + .9 * ss(.25, .8, wear); th = 3.2 - 2.4 * chips; ch = ss(th, th + .05, f); rim = np.clip(ss(th - .24, th - .06, f) - ch, 0, 1)
    sr = np.clip(wear * 1.6, 0, 1) * (1 - ch) * min(1, .35 + chips); a = a * (1 - .20 * ss(.7, 2, cl))[..., None]; a = a + (np.minimum(np.array(base, np.float32) * 1.25 + 42, 215) - a) * (sr * .55)[..., None]; a = mix(a, prim, rim * .75)
    bare = np.array([148, 147, 146], np.float32) * (1 + .12 * fi)[..., None] * (1 - rust) + rs[0] * np.array([.62, .56, .60], np.float32) * rust; a = a * (1 - ch[..., None]) + bare * ch[..., None]
    bl = np.clip(roll(np.clip(blur(ch, .8, 7) - .1, 0, 1), 7, 0) * 1.5, 0, 1) * rust * ss(-.8, 1.2, spec(h, w, 1.6, seed + 5, 1.5, 9)); a = mix(a, (112, 62, 36), bl * .6 * (1 - ch))
    return a, 96 + 8 * fi + 12 * cl + 8 * dr + 6 * pg + rim * 60 + 26 * sr + ch * (110 * rust - 12 + 30 * rust * (rs[4] - .5)) + 60 * bl, ch * 255 * (rust < .5), ch * (.0011 - .0009 * rust * rs[4]) + sr * .00022 + rim * .0002
def bevel(a, m_dist, w_=2.0, up=.30, dn=.35):
    """Light the upper / shade the lower rim of a raised part given its signed distance field (> 0 inside)."""
    gy_ = grad(blur(m_dist, .7, .7), axis=0); b = np.exp(-((m_dist - w_ * .6) / w_) ** 2) * (m_dist > -.5); return a * (1 + b * (up * np.clip(gy_, 0, 1) - dn * np.clip(-gy_, 0, 1)))[..., None]
def sdbox(x, y, x0, y0, x1, y1, r=0): qx, qy = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + r, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + r; return r - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0)
def part(a, dep, d, col, seed, lift=0.0, drop=2.5, tex=.06):
    """Lay a shape (signed distance d, > 0 inside) over a with a soft contact shadow, a lit bevel and its own colour."""
    h, w = d.shape[0] // SS, d.shape[1] // SS; sh = np.clip(ss(-drop * 1.6, .5, roll(d, 2, 0)), 0, 1) * (1 - ss(-.5, .5, d)); a = a * (1 - .55 * sh)[..., None]; m = ss(-.5, .5, d); c = np.array(col, np.float32) * (1 + tex * spec(h, w, 1.6, seed))[..., None]
    a = a * (1 - m[..., None]) + bevel(np.broadcast_to(c, a.shape).copy(), d, 2.0, .12, .14) * m[..., None]; return a, dep * (1 - m) + (np.maximum(0, .004 - lift) + .0016 * (1 - ss(.3, 2.6, d))) * m, m
def stencil(h, w, tx, cx, cy, s, worn=True):
    """Sprayed lettering, cap height 5 s, thinned by wear."""
    m = text(h, w, tx, cx, cy, 5 * s, .80); return m if not worn else m * (1 - .85 * ss(.9, 1.5, spec(h, w, 1.3, len(tx) * 7 + int(cx)))) * (.86 + .14 * spec(h, w, .8, 3 + int(cy)).clip(-1, 1))

# timber trims: sawn bench apron, dark rack frame, crate boards
a, dep, rg = timber(32, 256, 1, .007, 161, TABLETONES, ring=.022, knots=0, wear=.5, chk=.5); y = grid(32, 256)[1]; a = lumto(a, (96, 58, 36)); a *= (1 + .35 * np.exp(-((y - 2.5) / 1.6) ** 2) - .35 * ss(22, 32, y))[..., None]; put(1024, 1888, a, 246, 140 + rg, 0, dep, .005, 2)
a, dep, rg = timber(64, 256, 2, .0063, 162, WALLTONES, ring=.026, knots=.4, wear=.8, chk=.7); a = lumto(a, (70, 44, 31)); put(1792, 1792, a, 244, 150 + rg, 0, dep, .006, 2)
CRATETONES = ((58, 36, 20), (100, 66, 38), (142, 98, 58), (172, 126, 80), (194, 150, 100))
for k, ox in ((0, 1408), (1, 1536)):
    oy = 1664 if k == 0 else 1920; a, dep, rg = timber(128, 128, 3, .0022, 163 + k, CRATETONES, ring=.013, knots=.5, wear=1, chk=.6); x, y = grid(128, 128)
    if k == 0: a = mix(a, (40, 28, 20), stencil(128, 128, "20-X", 64, 64, 4.2) * .72)
    for bx in (0, 1):
        d = sdbox(x, y, 0 if bx == 0 else 111, 0, 17 if bx == 0 else 128, 128); b2, _, _ = timber(128, 128, 1, .0022, 167 + k + bx, CRATETONES, ring=.012, knots=0, wear=.6); b2 = np.transpose(b2, (1, 0, 2)); m = ss(-.5, .5, d)[..., None]; a = a * (1 - .4 * ss(-5, 0, d) * (1 - m[..., 0]))[..., None]; a = a * (1 - m) + b2 * .92 * m; dep = dep * (1 - m[..., 0])
        for ny in (13, 29, 56, 72, 99, 115): a, dep, _ = bolt(a, dep, x, y, 8 if bx == 0 else 120, ny, 2.1, (74, 69, 65), .0022, "nail")
    put(ox, oy, a, 246, 158 + rg, 0, dep, .0022, 2)

# olive ammunition chest: front 256x128, end 128x128, lid 128x64
OL = (72, 82, 52); x, y = grid(128, 256); a, rg, mt, dep = enamel(128, 256, OL, 171, .34, .2, (52, 46, 30), .9 * np.exp(-edge(128, 256) / 5)); dep = dep + .006
for d in (sdbox(x, y, 3, 31, 253, 34), ): a = mix(a, (18, 20, 13), ss(-.6, .6, d) * .9); dep = np.maximum(dep, ss(-.6, .6, d) * .014)
for x0 in (0, 74, 172, 246): a, dep, _ = part(a, dep, sdbox(x, y, x0, 0, x0 + 10, 128, 1), np.array(OL) * .92, 172 + x0)
for y0 in (0, 119): a, dep, _ = part(a, dep, sdbox(x, y, 0, y0, 256, y0 + 9, 1), np.array(OL) * .95, 180 + y0)
for x0 in (28, 198):                                                                                               # over-centre latches
    a, dep, _ = part(a, dep, sdbox(x, y, x0, 18, x0 + 30, 62, 3), (74, 74, 66), 190 + x0); a, dep, m = part(a, dep, sdbox(x, y, x0 + 7, 25, x0 + 23, 55, 3), (108, 106, 96), 191 + x0, .004); mt = np.maximum(mt, m * 140); a = mix(a, (22, 22, 18), ss(-.5, .5, sdbox(x, y, x0 + 11, 44, x0 + 19, 50, 2)))
for x0 in (98, 150): a, dep, _ = part(a, dep, sdbox(x, y, x0, 44, x0 + 9, 66, 2), (52, 54, 42), 200 + x0)
a, dep, m = part(a, dep, sdbox(x, y, 100, 54, 157, 64, 4), (44, 45, 38), 204, .004); a = mix(a, (178, 168, 118), stencil(128, 256, "5-56", 128, 92, 3.2) * .62)
for bx in (5, 79, 177, 251):
    for by in (10, 26, 44, 60, 78, 96, 116): a, dep, _ = bolt(a, dep, x, y, bx, by, 2.0, (96, 100, 76), .005)
put(1024, 1536, a, 246, rg + 10, mt, dep, .0023, 3)
x, y = grid(128, 128); a, rg, mt, dep = enamel(128, 128, OL, 211, .34, .2, (52, 46, 30), .9 * np.exp(-edge(128, 128) / 5)); dep = dep + .006; a = mix(a, (18, 20, 13), ss(-.6, .6, sdbox(x, y, 0, 31, 128, 34)) * .9)
for x0 in (0, 118): a, dep, _ = part(a, dep, sdbox(x, y, x0, 0, x0 + 10, 128, 1), np.array(OL) * .92, 212 + x0)
a, dep, _ = part(a, dep, sdbox(x, y, 34, 50, 94, 62, 3), (40, 42, 34), 213); a, dep, _ = part(a, dep, sdbox(x, y, 38, 58, 90, 78, 8) - 0, (30, 31, 27), 214); a = mix(a, np.array(OL) * .7, ss(-.5, .5, sdbox(x, y, 46, 62, 82, 71, 4))); put(1536, 1792, a, 246, rg + 10, mt, dep, .0030, 3)
x, y = grid(64, 128); a, rg, mt, dep = enamel(64, 128, np.array(OL) * 1.06, 221, .40, .15, (52, 46, 30), .9 * np.exp(-edge(64, 128) / 4))
for x0 in (34, 90): a, dep, _ = part(a, dep, sdbox(x, y, x0, 0, x0 + 6, 64, 1), np.array(OL) * .96, 222 + x0)
put(1792, 1856, a, 246, rg + 10, mt, dep, .0046, 3)
# stackable green ammunition crate 256x128: pressed panel, yellow lot stripe, carrying slot
GR = (56, 68, 44); x, y = grid(128, 256); a, rg, mt, dep = enamel(128, 256, GR, 231, .40, .1, (30, 36, 24), 1.0 * np.exp(-edge(128, 256) / 5)); d = sdbox(x, y, 13, 11, 243, 117, 7); a = a * (1 - .55 * np.exp(-((d - 1.0) / 1.5) ** 2) + .30 * np.exp(-((d + 2.0) / 1.3) ** 2))[..., None]; dep = dep + ss(0, 3, d) * .007
for yy_ in (58, 78, 98): r_ = sdbox(x, y, 26, yy_ - 3.5, 230, yy_ + 3.5, 3.5); a = bevel(a, r_, 2.2, .34, .40); dep = dep - ss(-1, 2, r_) * .004
a, dep, m = part(a, dep, sdbox(x, y, 48, 17, 202, 33, 3), (222, 172, 34), 233, .001, 1.5, .05); a = mix(a, (24, 24, 22), stencil(128, 256, "M80-762", 125, 25, 2.0) * .9)
for bx in (20, 236):
    for by in (18, 110): a, dep, _ = bolt(a, dep, x, y, bx, by, 4.4, (72, 92, 62), .006, "dome", 1.3)
put(1024, 1664, a, 246, rg + 6, mt, dep, .0022, 3)
# aluminium flight case: front 256x128, end 128x128, lid 128x64
def alu(h, w, seed, ribs):
    x, y = grid(h, w); t = (x / w * ribs) % 1; br = spec(h, w, .9, seed, 1, 26); a = np.array([150, 149, 147], np.float32) * (1 + .035 * br + .05 * spec(h, w, 2.4, seed + 1))[..., None] * (1 - .30 * np.exp(-((t - .5) / .06) ** 2) + .12 * np.exp(-((t - .60) / .04) ** 2))[..., None]; a = mix(a, (92, 90, 88), walk(h, w, 26, 36, seed + 2, .06) * .5); return a, np.exp(-((t - .5) / .07) ** 2) * .003 + .004
x, y = grid(128, 256); a, dep = alu(128, 256, 241, 9)
for d in (sdbox(x, y, 0, 0, 256, 11), sdbox(x, y, 0, 117, 256, 128), sdbox(x, y, 0, 0, 11, 128), sdbox(x, y, 245, 0, 256, 128), sdbox(x, y, 0, 31, 256, 41)): a, dep, _ = part(a, dep, d, (164, 163, 160), 243)
a = mix(a, (24, 24, 26), ss(-.5, .5, sdbox(x, y, 0, 35.3, 256, 36.7))); mt = Z((128, 256))
for x0 in (44, 180): a, dep, m = part(a, dep, sdbox(x, y, x0, 16, x0 + 32, 72, 4), (40, 40, 43), 244 + x0); mt = mt * (1 - m); a, dep, _ = part(a, dep, sdbox(x, y, x0 + 7, 22, x0 + 25, 44, 3), (150, 149, 146), 245 + x0, .003); a, dep, _ = part(a, dep, sdbox(x, y, x0 + 9, 48, x0 + 23, 66, 3), (112, 111, 110), 246 + x0, .003); a = mix(a, (18, 18, 20), disc(x, y, x0 + 16, 57, 2.6))
a, dep, m = part(a, dep, sdbox(x, y, 100, 50, 156, 63, 5), (30, 30, 33), 250); mt = mt * (1 - m)
for bx in (5.5, 250.5):
    for by in (5.5, 122.5): a, dep, _ = bolt(a, dep, x, y, bx, by, 9, (170, 169, 166), .007, "dome")
put(1280, 1536, a, 246, 92, mt, dep, .0018, 3)
x, y = grid(128, 128); a, dep = alu(128, 128, 255, 5)
for d in (sdbox(x, y, 0, 0, 128, 11), sdbox(x, y, 0, 117, 128, 128), sdbox(x, y, 0, 0, 11, 128), sdbox(x, y, 117, 0, 128, 128), sdbox(x, y, 0, 31, 128, 41)): a, dep, _ = part(a, dep, d, (164, 163, 160), 256)
a, dep, _ = part(a, dep, sdbox(x, y, 40, 56, 88, 80, 6), (34, 34, 37), 257); put(1664, 1792, a, 246, 92, 0, dep, .0027, 3)
a, dep = alu(64, 128, 258, 5); x, y = grid(64, 128); a, dep, _ = part(a, dep, 5 - edge(64, 128) + 0, (164, 163, 160), 259); put(1920, 1856, a, 246, 92, 0, dep, .0036, 3)

# steel drum 256x256: blue shell, oxide-red band, two rolling hoops, dents and heavy chipping
x, y = grid(256, 256); hoop = np.maximum(np.exp(-((y - 86) / 4.5) ** 2), np.exp(-((y - 170) / 4.5) ** 2)); lipm = np.exp(-(np.minimum(y, 256 - y) / 4) ** 2); wh = 1.5 * hoop + 1.3 * lipm + .5 * ss(150, 256, y)
b1, r1, m1, d1 = enamel(256, 256, (34, 74, 116), 261, .62, .9, (128, 116, 104), wh); b2, r2, m2, d2 = enamel(256, 256, (150, 54, 32), 266, .52, .95, (92, 52, 38), wh); q = ss(-1.5, 1.5, np.minimum(y - 88, 168 - y) + 1.2 * spec(256, 256, 1.2, 269))[..., None]
a = b1 * (1 - q) + b2 * q; q = q[..., 0]; a *= (1 + .26 * np.exp(-((np.minimum(np.abs(y - 82), np.abs(y - 166))) / 2.2) ** 2) - .40 * np.exp(-((np.minimum(np.abs(y - 92.5), np.abs(y - 176.5))) / 2.6) ** 2))[..., None]
a = mix(a, (206, 200, 184), stencil(256, 256, "RX-20", 60, 128, 5) * .75 + stencil(256, 256, "RX-20", 188, 128, 5) * .75); a *= (1 - .45 * ss(214, 256, y))[..., None]; put(0, 1792, a, 246, r1 * (1 - q) + r2 * q + 16, m1 * (1 - q) + m2 * q, (d1 * (1 - q) + d2 * q) + .004 * (1 - hoop), .0045, 3)
# propane bottle 256x256: brass valve collar, red shell, hazard band, flame placard, weld seam
a, rg, mt, dep = enamel(256, 256, (176, 24, 20), 271, .30, .35, (70, 26, 20), 1.0 * np.exp(-((y - 240) / 9) ** 2)); br = 1 - ss(28, 31, y); bs = np.array([196, 158, 88], np.float32) * (1 + .05 * spec(256, 256, .9, 275, 26, 1) - .25 * (np.sin(y * 1.3) > .55))[..., None]
a = a * (1 - br[..., None]) + bs * br[..., None]; a *= (1 - .45 * np.exp(-((y - 32) / 2.4) ** 2))[..., None]; hz = boxm(x, y, -9, 84, 999, 118); st = ((x + y) % 32) < 16; hzc = np.where(st[..., None], np.array([222, 166, 26]), np.array([22, 21, 21])).astype(np.float32) * (1 + .05 * spec(256, 256, 1.6, 276))[..., None]; nk = ss(1.8, 1.95, spec(256, 256, 2.0, 277, lo=.015)); a = a * (1 - (hz * (1 - nk))[..., None]) + hzc * (hz * (1 - nk))[..., None]
a *= (1 - .30 * np.exp(-((np.minimum(np.abs(y - 82.5), np.abs(y - 119.5))) / 1.4) ** 2))[..., None]; wd = np.exp(-((y - 206) / 2.2) ** 2); a *= (1 + .16 * wd - .20 * np.exp(-((y - 211) / 2) ** 2))[..., None]
for cx in (64, 192):
    d = 27 - (np.abs(x - cx) + np.abs(y - 160)); a = mix(a, (226, 220, 208), ss(-.6, .6, d)); a = mix(a, (178, 26, 22), ss(-.6, .6, d - 3.5)); fl = np.maximum(disc(x, y, cx, 165, 7.0), ss(-.6, .6, (170 - np.abs(x - cx) * 3.4 - 12) - (170 - y) * 0 - (160 - y) * 0 - 141 + (y - 143) * 1.0) * (y > 143) * (y < 166) * (np.abs(x - cx) < (y - 143) * .34 + .4)); fl = fl * (1 - disc(x, y, cx, 167, 3.0)); a = mix(a, (240, 234, 222), fl)
put(256, 1792, a, 248, np.where(br > .5, 74, rg - 32), br * 255 + mt * (1 - br), dep, .0036, 3)
# drinks can 256x128: red shell, white wave and lettering, bare rims
x, y = grid(128, 256); a = np.array([176, 18, 22], np.float32) * (1 + .03 * spec(128, 256, 1.8, 281) + .16 * ss(20, 100, y) - .08)[..., None]; wave = 74 + 13 * np.sin(x / 128 * 2 * np.pi + .6); d = 6.5 + 3.4 * np.sin(x / 128 * 2 * np.pi - .5) - np.abs(y - wave); a = mix(a, (230, 228, 224), ss(-.6, .6, d)); a = mix(a, (196, 198, 202), ss(-.6, .6, 1.4 - np.abs(y - wave - 14)))
for cx in (40, 168): a = mix(a, (236, 234, 230), stencil(128, 256, "RAX", cx + 8, 48, 5.0, False))
rim = np.maximum(1 - ss(20, 23, y), ss(118, 121, y)); al = np.array([172, 174, 178], np.float32) * (1 + .05 * spec(128, 256, .8, 282, 30, 1) + .16 * np.sin(y * .9) * (y < 24))[..., None]; a = a * (1 - rim[..., None]) + al * rim[..., None]; a *= (1 - .35 * np.exp(-((y - 21.5) / 1.3) ** 2) - .30 * np.exp(-((y - 119.5) / 1.2) ** 2))[..., None]
for cx, w_ in ((104, 1), (232, 1)):
    for i, q in enumerate((2, 1, 3, 1, 2, 2, 1, 1, 3, 1, 2)): a = mix(a, (232, 232, 230) if i % 2 else (18, 18, 20), boxm(x, y, cx - 9 + i * 1.7, 96, cx - 9 + (i + 1) * 1.7, 110, .3))
put(512, 1792, a, 250, 58 - rim * 6, rim * 255, 0, .003, 3)
# terracotta 256x128: thrown rings, lime bloom, damp foot
sx = lambda s, b=1.6, **k_: spec(128, 256, b, s, **k_); tr = np.sin(y * .85 + .8 * sx(291, 2.4, ax=8)) * .5 + np.sin(y * 2.1) * .3; a = np.array([158, 78, 46], np.float32) * (1 + .06 * sx(292, 2.4) + .035 * sx(293, .7) + .030 * tr)[..., None]; a = mix(a, (204, 168, 140), ss(.7, 2.2, sx(294, 2.0) + .8 * ss(60, 128, y)) * .42); a = mix(a, (88, 44, 30), ss(1.1, 2.2, sx(295, 2.2)) * .35)
lip = ss(30, 33, y) * (1 - ss(36, 46, y)); a *= (1 - .38 * lip + .10 * (y < 31))[..., None]; pt = specks(128, 256, 200, .4, 1.5, 296); a = mix(a, (80, 40, 28), pt * .6); put(1792, 1536, a, 246, 186, 0, pt * .0015 + .001 * (tr < -.4), .003, 1)
# porcelain jar 256x256: cobalt peony scroll between banded borders, craquelure, iron-brown mouth
x, y = grid(256, 256); wh = np.array([172, 168, 158], np.float32) * (1 + .025 * spec(256, 256, 2.5, 301))[..., None]; ink = Z((256, 256)); U = lambda c: (x - c + 128) % 256 - 128
def flower(cx, cy, R, ph):
    global ink
    dx, dy = U(cx), y - cy; r, t = np.hypot(dx, dy), np.arctan2(dy, dx) + ph
    for k, (n, rr, w_) in enumerate(((8, R, .30), (6, R * .66, .34), (5, R * .36, .5))): pet = rr * (.80 + .20 * np.abs(np.cos(t * n / 2))); ink = np.maximum(ink * (1 - ss(-.8, .8, pet - r)), ss(-.8, .8, pet - r) * (.30 + .45 * ss(pet * (1 - w_), pet, r) + .35 * np.exp(-((pet - r - .8) / 1.0) ** 2) + .25 * (np.abs(np.sin(t * n / 2)) < .14)))
    ink = np.maximum(ink, disc(x, y, cx % 256, cy, R * .14))
def leaf(cx, cy, L, a_):
    global ink
    dx, dy = U(cx), y - cy; u = dx * math.cos(a_) + dy * math.sin(a_); v = -dx * math.sin(a_) + dy * math.cos(a_); w_ = L * .30 * np.clip(np.sin(np.clip(u / L, 0, 1) * math.pi), 0, 1) ** .8; m = ss(-.6, .6, w_ - np.abs(v)) * (u > 0) * (u < L); ink = np.maximum(ink, m * (.62 + .3 * ss(0, L * .3, np.abs(v)) - .45 * np.exp(-(v / .7) ** 2)))
for i in range(4):
    cx = 32 + i * 64; cy = 130 + (14 if i % 2 else -12); st = np.exp(-((y - (131 + 26 * np.sin((x - 32) / 64 * math.pi))) / 1.3) ** 2); ink = np.maximum(ink, st * .8)
    for q in range(5): leaf(cx + 25 * math.cos(q * 1.257 + i), cy + 25 * math.sin(q * 1.257 + i), 19, q * 1.257 + i + .5)
    flower(cx, cy, 21, i * .7); leaf(cx + 32, cy + 34, 15, 1.2); leaf(cx + 32, cy + 34, 15, 2.4); leaf(cx + 32, cy - 40, 14, -1.4)
for y0, y1 in ((52, 70), (196, 214)):
    b_ = boxm(x, y, -9, y0, 999, y1); ln = np.maximum(ringm(x, y, 0, 0, -1, 0) * 0, np.maximum(np.exp(-((y - y0) / 1.1) ** 2), np.exp(-((y - y1) / 1.1) ** 2))); t = (x % 16) - 8; sc_ = ss(-.7, .7, 1.3 - np.abs(np.hypot(t, y - y1 + 2) - 8)) + ss(-.7, .7, 1.2 - np.abs(np.hypot(t, y - y1 + 2) - 4)); ink = np.maximum(ink * (1 - b_), np.maximum(ln, b_ * np.clip(sc_, 0, 1) * .85))
t = (x % 21.333) - 10.667; pt = ss(-.7, .7, 7.6 * np.sqrt(np.clip(1 - (238 - y) / 22, 0, 1)) - np.abs(t)) * (y > 216) * (y < 240); ink = np.maximum(ink, pt * .55 + .4 * np.exp(-((np.abs(t) - 7.4 * np.sqrt(np.clip(1 - (238 - y) / 22, 0, 1))) / 1) ** 2) * (y > 216) * (y < 240))
ink = np.clip(blur(ink, .55, .55), 0, 1) * (.90 + .10 * spec(256, 256, 1.8, 303)); cob = np.array([38, 58, 142], np.float32) * (1 - .45 * ink)[..., None] + np.array([10, 16, 54]) * .45 * ink[..., None]; a = wh * (1 - np.clip(ink * 1.05, 0, 1)[..., None]) + cob * np.clip(ink * 1.05, 0, 1)[..., None]
crz = 1 - ss(.02, .07, np.abs(spec(256, 256, 2.2, 304, lo=.02))); a = mix(a, (170, 158, 138), crz * .16); bn = np.clip(1 - ss(26, 40, y + 4 * spec(256, 256, 2, 305)) + ss(244, 250, y), 0, 1); a = a * (1 - bn[..., None]) + np.array([104, 66, 38], np.float32) * (1 + .12 * spec(256, 256, 1.8, 306))[..., None] * bn[..., None]; put(1536, 1536, a, 248, 78 + 50 * bn, 0, 0, .003, 0)

def lead(t, k):
    """Ragged outline of the paint a bullet knocks off / the lead it leaves: a different star every time."""
    q = np.random.default_rng(900 + int(k) * 7).uniform(0, 6.28, 5); return .86 + .16 * np.sin(2 * t + q[0]) + .13 * np.sin(3 * t + q[1]) + .11 * np.sin(5 * t + q[2]) + .12 * np.sin(9 * t + q[3]) + .10 * np.sin(17 * t + q[4])
# reactive targets: rail board 256x256, hanging gongs 128x128, rack plate 128x128
x, y = grid(256, 256); a, rg, mt, dep = enamel(256, 256, (204, 194, 176), 311, .36, .5, (120, 104, 88), 1.0 * np.exp(-edge(256, 256) / 6)); a = bullseye(a, x, y, 128, 128, 100, ((1, NAVY), (.86, CREAM), (.80, NAVY), (.62, CREAM), (.44, NAVY), (.36, CREAM), (.26, RED), (.09, CREAM)))
hp = [(104, 70), (171, 118), (92, 158), (150, 176), (135, 104), (122, 139), (200, 84)]; spl = np.zeros_like(x)
for i, (cx, cy) in enumerate(hp): d = np.hypot(x - cx, y - cy); t = np.arctan2(y - cy, x - cx); spl = np.maximum(spl, ss(-.8, .8, 6.2 * lead(t, i) - d))
a = a * (1 - spl[..., None] * .92) + np.array([112, 110, 108], np.float32) * (1 + .22 * spec(256, 256, 1, 312))[..., None] * spl[..., None] * .92
dep = dep + .0025 * (1 - spl)
for i, (cx, cy) in enumerate(hp): a, dep = crater(a, dep, x, y, cx, cy, 3.0, .007, .0022, 1, (50, 48, 47), .15, i)
for cx in (17, 239):
    for cy in (17, 239): a, dep, _ = bolt(a, dep, x, y, cx, cy, 6.0, (132, 129, 124), .006, "slot", 1.45)
a = bevel(a, edge(256, 256), 3, .3, .35); put(0, 1536, a, 246, rg + 24, np.maximum(mt, spl * 120), dep, .0023, 3)
x, y = grid(128, 128); r = np.hypot(x - 64, y - 64)
for ox, col, seed in ((768, (178, 34, 30), 321), (896, (206, 196, 178), 326)):
    a, rg, mt, dep = enamel(128, 128, col, seed, .42, .35, (92, 70, 58), 1.0 * np.exp(-np.abs(r - 60) / 4)); 
    if ox == 896: a = bullseye(a, x, y, 64, 64, 30, ((1, NAVY), (.80, CREAM), (.52, RED), (.18, CREAM)))
    else: a = mix(a, (206, 196, 178), ringm(x, y, 64, 64, 22, 1.6) * .75)
    rr_ = np.random.default_rng(seed)
    for i in range(9): cx, cy = 64 + rr_.normal() * 22, 64 + rr_.normal() * 22; t = np.arctan2(y - cy, x - cx); s_ = ss(-.7, .7, 4.8 * lead(t, i) - np.hypot(x - cx, y - cy)); a = a * (1 - s_[..., None] * .9) + np.array([124, 122, 120], np.float32) * (1 + .15 * spec(128, 128, 1, seed + 2))[..., None] * s_[..., None] * .9; dep = dep * (1 - s_) + .001 * s_; a, dep = crater(a, dep, x, y, cx, cy, 2.2, .006, .001, 1, (54, 52, 51), .15, i); mt = np.maximum(mt, s_ * 130)
    for q in range(6): cx, cy = 64 + 49 * math.cos(q * 1.0472 + .26), 64 + 49 * math.sin(q * 1.0472 + .26); a, dep, _ = bolt(a, dep, x, y, cx, cy, 3.6, (124, 122, 118), .006, "hex", 1.35)
    a *= (1 - .5 * ss(59, 63, r))[..., None]; put(ox, 1536, a, 246, rg + 6, mt, dep, .002, 3)
for ox, col, seed in ((768, (172, 30, 28), 331), (896, (204, 194, 176), 336)):                                       # wheel discs: rolled rim, spokes' bolts, strikes
    a, rg, mt, dep = enamel(128, 128, col, seed, .30, .3, (92, 70, 58), 1.1 * np.exp(-np.abs(r - 61) / 3)); rr_ = np.random.default_rng(seed); rm = np.exp(-((r - 56) / 3.2) ** 2); dep = .005 * (1 - rm) + dep; a *= (1 - .30 * np.exp(-((r - 50.5) / 1.6) ** 2))[..., None]
    for i, (cx, cy) in enumerate(((52, 47), (83, 60), (60, 88))): t = np.arctan2(y - cy, x - cx); s_ = ss(-.7, .7, 5.0 * lead(t, i) - np.hypot(x - cx, y - cy)); a = a * (1 - s_[..., None] * .9) + np.array([124, 122, 120], np.float32) * s_[..., None] * .9; a, dep = crater(a, dep, x, y, cx, cy, 2.3, .010, .0015, 1, (54, 52, 51), .15, i); mt = np.maximum(mt, s_ * 130)
    for q in range(6): a, dep, m = bolt(a, dep, x, y, 64 + 45 * math.cos(q * 1.0472 + .5), 64 + 45 * math.sin(q * 1.0472 + .5), 2.9, (124, 122, 118), .011, "hex", 1.4)
    a *= (1 - .5 * ss(60, 63.5, r))[..., None]; put(ox, 1664, a, 246, rg + 4, mt, dep, .0025, 3)
a, rg, mt, dep = enamel(128, 128, (150, 146, 140), 341, .5, .15, (104, 98, 92), .8 * np.exp(-edge(128, 128) / 4)); rr_ = np.random.default_rng(342)
for i in range(9):                                                                                                  # bare steel around a dent, grey lead fanned out over the paint
    cx, cy = rr_.uniform(20, 108), rr_.uniform(26, 108); t = np.arctan2((y - cy) * 1.95, x - cx); d = np.hypot(x - cx, (y - cy) * 1.95); le = lead(t, 40 + i); a = mix(a, (84, 83, 84), np.exp(-(d / (9.5 * le)) ** 2) * (.34 + .16 * np.sin(23 * t + i)))
    s_ = ss(-.6, .6, 4.3 * le - d); a = mix(a, (150, 149, 147), s_ * .8); a, dep = crater(a, dep, x, y, cx, cy, 2.6, .0045, .0010, 1.95, (74, 72, 71), .15, i)
for cx in (12, 116):
    for cy in (7, 121): a, dep, _ = bolt(a, dep, x, y, cx, cy, 5.2, (120, 117, 112), .010, "hex", 1.45, 1.95)
put(512, 1920, a, 246, rg, 0, dep, .0045, 3)

# machinery: conveyor side rail 256x64 (repeats every 1.6 m), trolley 128x128, gear motor 128x128, trolley rail 256x32
x, y = grid(64, 256); br = spec(64, 256, .9, 351, 60, 1); a = np.array([134, 138, 144], np.float32) * (1 + .018 * br + .05 * spec(64, 256, 2.4, 352))[..., None]; dep = Fu((64, 256), .004); mt = Z((64, 256))
for y0, y1, c in ((0, 9, 158), (55, 64, 146)): a, dep, _ = part(a, dep, sdbox(x, y, -4, y0, 260, y1, 1), (c, c + 3, c + 7), 353 + y0)
a = mix(a, (30, 31, 34), ss(-.5, .5, sdbox(x, y, -4, 11, 260, 14)) * .85)
for x0 in (0, 128): a = mix(a, (34, 35, 38), boxm(x, y, x0 - .8, 14, x0 + .9, 55)); [a := bolt(a, dep, x, y, x0 + bx, by, 3.0, (112, 114, 118), .006, "hex", 1.3)[0] for bx in (7, 121) for by in (21, 48)]
a, dep, m = part(a, dep, sdbox(x, y, 20, 19, 74, 50, 3), (30, 32, 36), 357); mt *= (1 - m); a = mix(a, (70, 255, 110), disc(x, y, 31, 34, 4.4)); a = mix(a, (188, 34, 28), disc(x, y, 47, 34, 4.6)); a = mix(a, (210, 160, 30), disc(x, y, 62, 34, 4.0)); s = ((x + y) % 14) < 7; h_ = boxm(x, y, 146, 22, 200, 46); a = a * (1 - h_[..., None]) + np.where(s[..., None], np.array([206, 152, 24]), np.array([24, 24, 25])) * h_[..., None]
sl = np.maximum.reduce([ss(-.5, .5, sdbox(x, y, 88 + i * 7, 22, 91 + i * 7, 47, 1.5)) for i in range(5)] + [ss(-.5, .5, sdbox(x, y, 214 + i * 7, 22, 217 + i * 7, 47, 1.5)) for i in range(5)]); a = mix(a, (22, 23, 26), sl * .92); dep = np.maximum(dep, sl * .010); put(1024, 1792, a, 246, 92 + 5 * br, mt, dep, .0065, 0)
x, y = grid(128, 128); a, rg, mt, dep = enamel(128, 128, (208, 148, 22), 361, .52, .3, (96, 70, 34), 1.0 * np.exp(-edge(128, 128) / 5)); dep = dep + .004
a, dep, m = part(a, dep, sdbox(x, y, 22, 44, 106, 108, 5), (40, 41, 45), 362); a, dep, _ = part(a, dep, sdbox(x, y, 30, 52, 98, 82, 3), (70, 72, 78), 363, .002)
for i in range(5): sl = ss(-.5, .5, sdbox(x, y, 35 + i * 12, 57, 41 + i * 12, 77, 2)); a = mix(a, (14, 14, 16), sl); dep = np.maximum(dep, sl * .010)
for i, c in enumerate(((196, 36, 30), (90, 96, 104), (90, 96, 104))): a, dep, _ = bolt(a, dep, x, y, 42 + i * 22, 95, 4.8, c, .008, "dome", 1.25)
for cx in (12, 116):
    for cy in (14, 64, 114): a, dep, _ = bolt(a, dep, x, y, cx, cy, 4.6, (120, 117, 110), .010, "hex", 1.4)
a = mix(a, (28, 27, 24), stencil(128, 128, "T-02", 64, 22, 3.6) * .85); put(1024, 1920, a, 246, rg + 4, mt, dep, .0034, 3)
a, rg, mt, dep = enamel(128, 128, (96, 100, 108), 371, .40, .2, (60, 52, 46), .9 * np.exp(-edge(128, 128) / 5)); r = np.hypot(x - 64, y - 66); a, dep, _ = part(a, dep, 50 - r, (70, 73, 80), 372); a, dep, _ = part(a, dep, 43 - r, (46, 48, 54), 373)
for i in range(5): rv = 14 + i * 6; g_ = np.exp(-((r - rv) / 1.5) ** 2); a *= (1 - .75 * g_)[..., None]; a *= (1 + .35 * np.exp(-((r - rv - 2.6) / 1.0) ** 2))[..., None]; dep = np.maximum(dep, g_ * .008)
a, dep, _ = part(a, dep, 9 - r, (124, 126, 130), 374); a = mix(a, (36, 36, 40), disc(x, y, 64, 66, 3))
for q in range(8): a, dep, _ = bolt(a, dep, x, y, 64 + 46.5 * math.cos(q * .7854 + .39), 66 + 46.5 * math.sin(q * .7854 + .39), 3.2, (142, 142, 144), .009, "hex")
a, dep, _ = part(a, dep, sdbox(x, y, 84, 6, 122, 20, 2), (214, 206, 188), 383, .003); a = mix(a, (40, 40, 42), stencil(128, 128, "4-6", 103, 13, 2.0)); put(1152, 1920, a, 246, rg - 6, np.maximum(mt, 50), dep, .0045, 3)
x, y = grid(32, 256); a = np.array([128, 131, 138], np.float32) * (1 + .05 * spec(32, 256, .8, 391, 40, 1) + .16 * np.exp(-((y - 10) / 6) ** 2) - .38 * ss(20, 31, y))[..., None]; a = mix(a, (84, 74, 66), ss(1.2, 2.4, spec(32, 256, 2, 392, 3, 1)) * .3); put(1024, 1856, a, 246, 66, 255, 0, .007, 3)

# drum lid 128x128: rolled rim, stamped ring, two bungs; plywood target back 128x128; crate lid and end 128x64; wheel spoke 128x32; hub flange 64x64
x, y = grid(128, 128); r = np.hypot(x - 64, y - 64); a, rg, mt, dep = enamel(128, 128, (34, 74, 116), 401, .58, .9, (128, 116, 104), 1.2 * np.exp(-np.abs(r - 59) / 4)); st = np.exp(-((r - 40) / 2.0) ** 2); dep = dep + .006 * (1 - ss(54, 58, r)) - .004 * st; a *= (1 - .35 * np.exp(-((r - 55) / 1.8) ** 2) - .16 * np.exp(-((r - 43.5) / 1.4) ** 2))[..., None]; a *= (1 - .25 * ss(.9, 2.1, spec(128, 128, 2.6, 404)))[..., None]
a, dep, _ = bolt(a, dep, x, y, 64, 34, 8.5, (30, 62, 98), .010, "hex", 1.25); a, dep, _ = bolt(a, dep, x, y, 86, 84, 5.0, (96, 94, 92), .008, "hex", 1.3); put(1024, 768, a, 246, rg + 12, mt, np.maximum(dep, 0), .0036, 3)
a, dep, rg = timber(128, 128, 1, .0050, 411, ((96, 66, 42), (128, 92, 60), (150, 112, 76), (168, 130, 92)), ring=.045, knots=.9, wear=.5, chk=.5); dep = dep + .006
for d in (sdbox(x, y, 0, 0, 128, 12), sdbox(x, y, 0, 116, 128, 128), sdbox(x, y, 0, 0, 12, 128), sdbox(x, y, 116, 0, 128, 128), sdbox(x, y, 12, 58, 116, 70)): a, dep, _ = part(a, dep, d, (122, 84, 52), 412, .004, 3.0, .10)
for cx in (6, 34, 64, 94, 122):
    for cy in (6, 64, 122): a, dep, _ = bolt(a, dep, x, y, cx, cy, 2.4, (120, 116, 108), .004, "cross")
a = mix(a, (48, 40, 34), stencil(128, 128, "R-3", 64, 36, 4.0) * .55); put(1152, 768, a, 246, 176 + rg, 0, np.maximum(dep, 0), .0040, 2)
x, y = grid(64, 128); a, rg, mt, dep = enamel(64, 128, GR, 421, .44, .1, (30, 36, 24), 1.0 * np.exp(-edge(64, 128) / 4)); d = sdbox(x, y, 8, 6, 120, 58, 5); a = a * (1 - .35 * np.exp(-((d - 1) / 1.4) ** 2))[..., None]; dep = dep + ss(0, 3, d) * .006
for x0 in (30, 54, 78): r_ = sdbox(x, y, x0, 14, x0 + 18, 50, 6); a = bevel(a, r_, 2.0, .16, .20); dep = dep - ss(-1, 2.5, r_) * .005
for cx in (14, 114):
    for cy in (12, 52): a, dep, _ = bolt(a, dep, x, y, cx, cy, 2.6, (74, 92, 62), .006, "dome", 1.3)
put(1024, 896, a, 246, rg + 6, mt, np.maximum(dep, 0), .0044, 3)
a, rg, mt, dep = enamel(64, 128, GR, 431, .42, .1, (30, 36, 24), 1.0 * np.exp(-edge(64, 128) / 4)); d = sdbox(x, y, 6, 5, 122, 59, 5); a = a * (1 - .35 * np.exp(-((d - 1) / 1.4) ** 2))[..., None]; dep = dep + ss(0, 3, d) * .006
d = sdbox(x, y, 40, 16, 88, 36, 6); a = a * (1 - .72 * ss(-.8, 2.5, d))[..., None]; dep = dep + ss(-.5, 3, d) * .016; a, dep, _ = part(a, dep, sdbox(x, y, 37, 19, 91, 25, 3), (58, 60, 54), 432, .004); r_ = sdbox(x, y, 16, 44, 112, 51, 3.5); a = bevel(a, r_, 2.0, .16, .20); dep = dep - ss(-1, 2, r_) * .004
for cx in (13, 115):
    for cy in (12, 52): a, dep, _ = bolt(a, dep, x, y, cx, cy, 2.4, (74, 92, 62), .006, "dome", 1.3)
put(1152, 896, a, 246, rg + 6, mt, np.maximum(dep, 0), .0032, 3)
x, y = grid(32, 128); a, rg, mt, dep = enamel(32, 128, (196, 182, 160), 441, .46, .6, (104, 78, 60), 1.0 * np.exp(-edge(32, 128) / 3)); r_ = sdbox(x, y, 10, 11, 118, 21, 5); dep = dep + ss(-1, 2, r_) * .005; a *= (1 - .22 * np.exp(-((r_ - .5) / 1.3) ** 2))[..., None]
for cx in (5, 123): a, dep, _ = bolt(a, dep, x, y, cx, 16, 3.0, (120, 116, 110), .007, "hex", 1.3)
put(1024, 960, a, 246, rg + 10, mt, dep, .0050, 3)
x, y = grid(64, 64); r = np.hypot(x - 32, y - 32); a, rg, mt, dep = enamel(64, 64, (88, 92, 100), 451, .42, .3, (62, 54, 48), .9 * np.exp(-np.abs(r - 30) / 3)); dep = dep + .006 * ss(16, 18, r); a *= (1 - .4 * np.exp(-((r - 17.5) / 1.3) ** 2))[..., None]
for q in range(6): a, dep, _ = bolt(a, dep, x, y, 32 + 24 * math.cos(q * 1.0472), 32 + 24 * math.sin(q * 1.0472), 3.2, (138, 138, 140), .009, "hex", 1.3)
a, dep, _ = bolt(a, dep, x, y, 32, 32, 9, (150, 148, 142), .010, "dome"); put(1152, 960, a, 246, rg, mt, dep, .0050, 3)

# carton 128x64: corrugated kraft board, packing tape, handling marks, crushed corners; its lid 64x64; ribbed rubber 64x64
def kraft(h, w, seed):
    x, y = grid(h, w); a = np.array([168, 126, 82], np.float32) * (1 + .030 * spec(h, w, .8, seed, 1, 9) + .05 * spec(h, w, 2.4, seed + 1) - .05 * (np.cos(x * 2 * math.pi / 4) * .5 + .5))[..., None]
    e = edge(h, w) + 1.2 * spec(h, w, 1.6, seed + 2); a *= (1 - .30 * np.exp(-(e / 2.2) ** 2))[..., None]; a = mix(a, (206, 170, 124), np.clip(1 - np.abs(e - 3.2) / 1.3, 0, 1) * .35); return a, .0006 * (np.cos(x * 2 * math.pi / 4) * .5 + .5), x, y
a, dep, x, y = kraft(64, 128, 501); tp = boxm(x, y, 53, -2, 75, 17 + 1.5 * np.sin(x * 2.1), .5); a = mix(a, (196, 160, 104), tp * .75); rg = 206 - tp * 120
a = mix(a, (44, 32, 24), np.maximum(stencil(64, 128, "RX-24", 32, 46, 2.0), stencil(64, 128, "12X-330", 32, 55, 1.4)) * .82)
for cx in (92, 108):                                                                                                                                  # this side up
    ar = np.maximum(boxm(x, y, cx - 1.4, 34, cx + 1.4, 47), ss(-.6, .6, 5.5 - np.abs(x - cx) * 1.0 - np.abs(y - 33) * 1.0) * (y < 35)); a = mix(a, (44, 32, 24), ar * .82)
a = mix(a, (44, 32, 24), boxm(x, y, 84, 51, 116, 53) * .82); a = mix(a, (44, 32, 24), np.maximum(ss(-.5, .5, 1 - np.abs(np.maximum(np.abs(x - 100) - 17, np.abs(y - 41) - 15))), 0) * .55)
put(1792, 1920, a, 246, rg, 0, dep, .0028, 2)
a, dep, x, y = kraft(64, 64, 511); fl = np.exp(-((y - 32) / .8) ** 2); a *= (1 - .65 * fl)[..., None]; tp = boxm(x, y, -2, 26, 66, 38, .5); a = mix(a, (196, 160, 104), tp * .72); a *= (1 - .10 * tp * np.clip(spec(64, 64, 1, 514, 6, 1), 0, 2))[..., None]
put(1792, 1984, a, 246, 206 - tp * 120, 0, dep + fl * .003, .0045, 2)
x, y = grid(64, 64); n = spec(64, 64, .9, 521); rib = np.cos(y * 2 * math.pi / 8) * .5 + .5; a = np.array([31, 32, 35], np.float32) * (1 + .10 * n + .10 * spec(64, 64, 2.4, 522) + .35 * rib)[..., None]; a = mix(a, (92, 88, 80), ss(1.3, 2.6, spec(64, 64, 2.0, 523)) * .45)
put(1856, 1984, a, 244, 176 + 10 * n, 0, .003 * (1 - rib), .0050, 1)
a, rg, mt, dep = enamel(32, 128, (38, 39, 43), 531, .45, .2, (52, 46, 40), .9 * np.exp(-edge(32, 128) / 3)); put(1408, 2016, a, 244, rg + 14, 0, dep, .0030, 3)

# --- bottles 128x128 each, whole circumference: green, amber, blue, clear. Material 6 = glass: the texture only holds the colour of the glass and its
#     flaws, light comes through it in the renderer (p4q_no_em). Mould seams, seed bubbles, knurled heel, printed labels, crimped caps ---
def bottle(k, body, thin, fill, label=None, neck=None):
    x, y = grid(128, 128); n = spec(128, 128, 2.2, 610 + k, 1, 3); st = spec(128, 128, 1.8, 620 + k, 14, 1); a = np.broadcast_to(np.array(body, np.float32), (128 * SS, 128 * SS, 3)).copy()
    a = mix(a, thin, np.clip((1 - ss(fill - .7, fill + .7, y)) * .80 + .45 * ss(118, 126, y) + .05 * n + .04 * st, 0, 1)); a *= (1 + .5 * np.exp(-((y - fill) / .5) ** 2) - .5 * np.exp(-((y - fill - 1.2) / .7) ** 2))[..., None]      # empty neck, meniscus
    bb = specks(128, 128, 40, .12, .36, 630 + k); a = mix(a, thin, bb * .7); sc = walk(128, 128, 14, 26, 640 + k, .05, wd=.10); a = mix(a, np.array(thin) * .6 + 90, sc * .18); dep = Fu((128, 128), .0012); rg = Fu((128, 128), 20.) + 40 * sc
    dep = dep - .0004 * np.exp(-(np.minimum(np.abs(x), np.minimum(np.abs(x - 64), np.abs(x - 128))) / .3) ** 2) * (y > 9); mt = Z((128, 128))                                                                                    # mould seams, away from the labels
    for r_, d_ in ((13.2, .0008), (31, .0003), (117, .0005)): dep = dep - d_ * np.exp(-((y - r_) / .5) ** 2)
    if label: hf = 64 * SS; a, rg, dep = (np.roll(q_, hf, 1) for q_ in label(*(np.roll(q_, hf, 1) for q_ in (a, rg, dep)), x, y))                       # front label towards the firing line
    if neck:                                                                                                                                                                                                                      # foil capsule: crinkled, a gilt band at its lower edge
        e = 24.5 + .5 * np.sin(x * 2 * math.pi / 128 * 5) + .25 * spec(128, 128, 1.6, 660 + k); m = ss(7.2, 7.6, y) * (1 - ss(e - .15, e + .15, y)); fo = spec(128, 128, 1.7, 670 + k, 1, 5)
        c = np.array(neck, np.float32) * (1 + .10 * fo)[..., None]; c = mix(c, (206, 170, 92), ss(20.6, 20.9, y) * (1 - ss(22.6, 22.9, y))); a = a * (1 - m[..., None]) + c * m[..., None]; rg = rg * (1 - m) + (96 + 10 * fo) * m; dep = dep * (1 - m) + (.0009 - .0002 * fo) * m; mt = mt + 90 * m
    cp = 1 - ss(7.4, 7.9, y); fl = np.cos(x * 2 * math.pi / 128 * 21); c = np.array(neck or (188, 184, 176), np.float32) * (1 + .20 * fl * ss(3.5, 7, y) - .3 * np.exp(-((y - 7.6) / .5) ** 2) + .05 * n)[..., None]; a = a * (1 - cp[..., None]) + c * cp[..., None]; rg = rg * (1 - cp) + 74 * cp; dep = dep * (1 - cp) + (.0012 - .0010 * fl * ss(3, 7, y)) * cp
    put(768 + k % 2 * 128, 1792 + k // 2 * 128, a, 250, rg, mt, dep, .0019, np.where((rg < 70) & (y > 8), 6, 0), 1, vary=.1)
def star(x, y, cx, cy, r, n=5, q=.42):
    t = (np.arctan2(x - cx, cy - y) * n / (2 * math.pi)) % 1; t = np.abs(t * 2 - 1); return np.hypot(x - cx, y - cy) - r * (q + (1 - q) * np.clip(t * 1.0, 0, 1) ** 1.3)
def sticker(y0, y1, paper, field, ink, name, cap, sq, small, emblem, seed, half=21.0, arch=0.0):
    """Paper labels: a front label with emblem, name on a coloured band and small print, and a back label with text and bar code. Both cover part of the
    glass only, so the bottle stays visible left and right of them. arch: rounded top. Units of the unwrapped bottle, 128 around."""
    def f(a, rg, dep, x, y):
        n = spec(128, 128, 1.8, seed); fi = spec(128, 128, .8, seed + 1, 1, 3); out = a; gl = (176, 134, 62); tot = Z((128, 128))
        def paste(d, c):
            nonlocal out, tot
            m = ss(-.12, .12, -d + .10 * ss(1.2, 2.2, n) * -1); sh = ss(-1.2, 0, -d) * (1 - m); out = out * (1 - .30 * sh[..., None]); out = out * (1 - m[..., None]) + c * m[..., None]; tot = np.maximum(tot, m)
        P = lambda c: np.broadcast_to(np.array(c, np.float32), a.shape) * (1 + .025 * n + .02 * fi)[..., None]
        # front, centred on x = 32
        X = x - 32; top = y0 + arch * (1 - np.sqrt(np.clip(1 - (X / half) ** 2, 0, 1))); d = np.maximum(np.maximum(np.abs(X) - half, top - y), y - y1); d = np.maximum(d, -sdbox(x, y, 32 - half, y0 - 40, 32 + half, y1, 1.6)) if False else d; c = P(paper)
        h_ = y1 - y0; b0, b1 = y0 + h_ * .46, y0 + h_ * .74; bd = np.maximum(b0 - y, y - b1); c = mix(c, field, ss(-.10, .10, -bd)); c = mix(c, gl, ss(.10, .30, .42 - np.abs(bd - .55)))
        c = mix(c, gl, ss(-.08, .08, .20 - np.abs(-d - 1.0)) * (np.abs(bd) > .9)); w_ = text(128, 128, name, 32, (b0 + b1) / 2, cap, sq); c = mix(c, ink, w_)
        w_ = Z((128, 128))
        for tx, fy, cp_ in small: w_ = np.maximum(w_, text(128, 128, tx, 32, y0 + h_ * fy, cp_, 1.0))
        c = mix(c, (44, 36, 30), w_); ey = y0 + h_ * .25 + arch * .08; er = h_ * .135
        c = mix(c, field, ss(-.10, .10, er - np.hypot(X, y - ey))); c = mix(c, gl, ss(-.08, .08, .22 - np.abs(np.hypot(X, y - ey) - er * 1.12))); c = mix(c, paper, ss(-.10, .10, -emblem(x, y, 32, ey, er * .78)))
        for q_ in (-1, 1): c = mix(c, gl, ss(-.08, .08, .20 - np.maximum(np.abs(y - ey), np.abs(X - q_ * (er * 1.6 + 3.6)) - 3.2)))
        paste(d, c)
        # back, centred on x = 96
        X = x - 96; y2, y3 = y0 + h_ * .22, y1; d = sdbox(x, y, 96 - half * .78, y2, 96 + half * .78, y3, 1.2); d = -d if d[0, 0] < 0 else d; c = P(paper); w_ = text(128, 128, name, 96, y2 + 3.2, 2.6, sq)
        for r_ in range(5): w_ = np.maximum(w_, .8 * ss(-.08, .08, .26 - np.abs(y - (y2 + 7.0 + r_ * 1.35))) * (np.abs(X) < (13, 14, 12.5, 14, 8)[r_]) * (np.sin(x * 5.1 + r_ * 2.3) + np.sin(x * 2.3 + r_) > -.9))
        bc = (y > y3 - 6.2) * (y < y3 - 1.6) * (np.abs(X) < 6.5) * (np.sin(np.floor(x * 2.6) * 12.9898) % 1 > .5); c = mix(c, (40, 34, 30), np.maximum(w_, bc)); paste(d, c)
        return out, rg * (1 - tot) + (158 + 8 * n) * tot, dep - .0001 * tot
    return f
hop = lambda x, y, cx, cy, r: np.minimum(np.hypot((x - cx) * 1.35, y - cy - r * .1) - r * .72, np.hypot(x - cx, y - cy + r * .75) - r * .22)
wave = lambda x, y, cx, cy, r: np.maximum(np.hypot(x - cx, y - cy) - r, np.abs((y - cy + .16 * r * np.sin((x - cx) / r * 5)) % (r * .62) - r * .31) - r * .15)
bottle(0, (16, 92, 34), (84, 184, 96), 46, sticker(62, 104, (232, 224, 200), (18, 70, 38), (240, 232, 206), "KIEFER", 6.4, .92, (("PILSNER", .81, 2.7), ("5.0 % VOL   0.33 L", .91, 1.7)), hop, 651, arch=7.0), (26, 84, 44))
bottle(1, (158, 76, 14), (226, 158, 72), 48, sticker(63, 103, (226, 206, 164), (126, 28, 22), (246, 232, 198), "AMBER", 6.8, .98, (("RANGE  ALE", .81, 2.6), ("BREWED 1978", .91, 1.7)), lambda *q: star(*q), 652), (138, 32, 26))
bottle(2, (18, 46, 148), (92, 136, 226), 44, sticker(66, 102, (232, 234, 238), (26, 42, 106), (242, 244, 250), "COBALT", 5.4, .92, (("TONIC WATER", .81, 2.3), ("0.33 L", .91, 1.6)), wave, 654, arch=4.0), (156, 160, 170))
bottle(3, (178, 206, 200), (222, 236, 232), 50, sticker(68, 100, (236, 240, 242), (40, 100, 156), (244, 248, 250), "AQUA", 6.0, 1.05, (("STILL WATER", .82, 2.2),), wave, 653), (66, 124, 176))

# --- dark cabinet 128x128 | drain grate 128x64 ----------------------------------------------------------------------------------
a, rg, mt, dep = enamel(128, 128, (52, 58, 70), 661, .36, .3, (70, 58, 50), .9 * np.exp(-edge(128, 128) / 5)); x, y = grid(128, 128); d = sdbox(x, y, 8, 8, 120, 120, 4); a = a * (1 - .45 * np.exp(-((d - .6) / 1.0) ** 2) + .12 * np.exp(-((d + 1.4) / 1.0) ** 2))[..., None]; put(1920, 1920, a, 244, rg + 20, mt, dep + ss(0, 2, d) * .003, .0040, 3)
x, y = grid(64, 128); q = np.abs(((x % 10) - 5) / 5); s = ss(.26, .40, q); m, rg, gx, gy, ht = scan("Metal037", 64, 128, .3, .3, .25, .12); a = np.array([118, 120, 126], np.float32) * ((.10 + .90 * s) * (.6 + .4 * lum(m) / lum(m).mean()))[..., None]; e = np.minimum(y, 64 - y); fr = 1 - ss(6.6, 7.4, e); a = mix(a, (120, 122, 128), fr)
a *= (1 + .25 * np.exp(-((q - .42) / .05) ** 2) * (1 - fr))[..., None]; put(1408, 1920, a, 220, 84, 255 * np.maximum(s, fr), .034 * (1 - s) * (1 - fr), .004, 3, slope=(gx, gy))
# --- solid swatches 32 px: sconce glow, green LED, brass, orange wood, dark rubber, white glaze, glass chips...
SW = {}; SS = 1
for k, (nm, col, ao, rg, mt) in enumerate((("GLOW", (255, 190, 112), 150, 8, 0), ("LEDG", (90, 255, 110), 160, 8, 0), ("BRASS", (214, 164, 78), 240, 52, 225), ("ORANGE", (196, 96, 26), 240, 130, 0),
        ("DARK", (26, 27, 31), 230, 120, 60), ("GLAZE", (222, 212, 196), 245, 60, 0), ("SGREEN", (40, 168, 66), 250, 20, 6), ("SAMBER", (240, 156, 28), 250, 20, 6),
        ("SBLUE", (44, 84, 232), 250, 20, 6), ("SCLEAR", (196, 220, 216), 250, 20, 6), ("TERRA", (184, 88, 50), 235, 180, 0), ("WOODY", (176, 122, 70), 235, 160, 0),
        ("YLINE", (196, 146, 40), 235, 120, 0), ("GRATE", (128, 130, 134), 240, 92, 90), ("BLACK", (12, 12, 14), 200, 200, 0), ("CARD", (150, 112, 74), 235, 200, 0), ("WOODB", (92, 56, 34), 235, 130, 0), ("STRUT", (168, 150, 130), 240, 110, 30), ("GREY", (120, 122, 126), 240, 110, 60), ("RUST", (120, 58, 34), 235, 170, 0), ("SLATE", (64, 76, 90), 240, 214, 0))):
    n = value_noise_2d(32, 32, [(8, .5), (3, .5)], 130 + k); sx, sy = (1408 + (k % 4) * 32, 1792 + (k // 4) * 32) if k < 16 else (1408 + (k - 16) * 32, 1984) if k < 20 else (1216 + (k - 20) * 32, 960); f = 1.0 if nm in ("GLOW", "LEDG", "SLATE") else (.86 + .28 * n)[..., None]
    put_tile(sx, sy, np.array(col, np.float32) * f * np.ones((32, 32, 1), np.float32), orm3(32, 32, ao, rg, mt), rim=0); SW[nm] = (sx, sy, 32, 32)
SS = 4

# --- banners, 160x256 each: dyed cloth, metal thread, printed or woven emblems. Threads come from the weave detail tile (material number 7 = cloth) ---
GOLD, SILVER = (212, 160, 72), (196, 200, 208); BW, BH = 160, 256; bx, by = grid(BH, BW)
def star(cx, cy, R, r_, n=5, ph=0.0):       # signed distance (units, + inside) of an n-pointed star
    a_ = np.arctan2(bx - cx, cy - by) + ph; d = np.hypot(bx - cx, by - cy); w = math.pi / n; a_ = np.abs((a_ + w) % (2 * w) - w); px_, py_ = d * np.sin(a_), R - d * np.cos(a_)     # tip at the origin, edge runs to the inner corner
    ex, ey = r_ * math.sin(w), R - r_ * math.cos(w); return (ex * py_ - ey * px_) / math.hypot(ex, ey)
def banner_tile(ox, oy, base, rgh, seed, draw, trim=GOLD, trim_m=1, slub=.05, crush=.10):
    ln = spec(BH, BW, 1.2, seed, 26, 1) * .5 + spec(BH, BW, 1.2, seed + 1, 1, 26) * .5; big = spec(BH, BW, 2.4, seed + 2); a = np.array(base, np.float32) * (1 + slub * ln + crush * big)[..., None]
    rg = Fu((BH, BW), float(rgh)) + 10 * big; mt = Z((BH, BW)); dep = Fu((BH, BW), .0012) + .0002 * ln; L = [a, rg, mt, dep]
    def lay(m, col, metal=0, rough=None, up=.0004, stitch=.10):   # cover the mask with other yarn
        m = np.clip(m, 0, 1); c = np.array(col, np.float32) * (1 + .05 * ln + stitch * np.sin((bx + by) * math.pi * .9))[..., None]; L[0] = L[0] * (1 - m[..., None]) + c * m[..., None]
        L[1] = L[1] * (1 - m) + (rough or (104 if metal else 190)) * m; L[2] = np.where(m > .5, 255.0 * metal, L[2]); L[3] = L[3] - up * m
        e = ss(.02, .5, m) * (1 - ss(.5, .98, m)); L[0] = L[0] * (1 - .35 * e)[..., None]
    S_ = lambda d: ss(-.35, .35, d)
    draw(lay, S_)
    d = np.minimum(np.minimum(bx, BW - bx), BH - by)                                                              # border, hem, rod sleeve
    lay(S_(1.6 - np.abs(d - 7.0)), trim, trim_m); lay(S_(.55 - np.abs(d - 10.6)), trim, trim_m)
    a, rg, mt, dep = L; st = ss(.1, .5, np.cos((bx + by) * math.pi / 1.1)); seam = np.exp(-((d - 3.2) / .30) ** 2) + np.exp(-((by - 9) / .35) ** 2); a = a * (1 - .30 * seam * st - .10 * ss(3.4, 3.0, d))[..., None]; dep = dep + .0005 * seam
    dirt = ss(200, 256, by + 14 * big) * .16 + .22 * ss(1.4, .0, d); a = a * (1 - dirt)[..., None]; rg = rg + 30 * dirt
    put(ox, oy, a, 250 - 40 * seam, np.clip(rg, 40, 250), mt, np.maximum(dep, 0), .0078, 7, 3, vary=.3)
def heraldic(col, words, met=1):
    def f(lay, S_):
        cx, cy = 80, 108; d = np.hypot(bx - cx, by - cy)
        lay(S_(1.7 - np.abs(d - 46)), col, met); lay(S_(.6 - np.abs(d - 41.5)), col, met)
        for k in range(24): t = k * math.pi / 12; lay(S_(1.0 - np.hypot(bx - cx - 51.5 * math.cos(t), by - cy - 51.5 * math.sin(t))), col, met)
        cr = np.minimum(np.abs(bx - cx), np.abs(by - cy)); lay(S_(np.minimum(np.minimum(1.0 - cr, 40.5 - d), d - 25)), col, met)
        lay(S_(star(cx, cy, 25, 10.5)), col, met); lay(S_(3.6 - d), (150, 28, 30))
        for q in (-1, 0, 1): lay(S_(4.6 - q * q * 1.2 - (np.abs(bx - cx - q * 17) + np.abs(by - 34) * .8)), col, met)
        lay(text(BH, BW, words[0], cx, 184, 13, .92), col, met); lay(text(BH, BW, words[1], cx, 206, 6.4, 1.1), col, met); lay(S_(np.minimum(.5 - np.abs(by - 195.5), 34 - np.abs(bx - cx))), col, met)
    return f
def chevrons(lay, S_):
    lay(S_(26 - np.abs(bx - 80)), (16, 26, 78), 0, 92, .0001, .02)
    for k in range(4): lay(S_(np.minimum(6.0 - np.abs(by - 104 - k * 27 + (np.abs(bx - 80)) * .55), 52 - np.abs(bx - 80))), SILVER, 0, 88, .0002, .04)
    lay(S_(star(80, 48, 24, 11)), SILVER, 0, 88, .0002, .04); lay(S_(1.0 - np.abs(np.hypot(bx - 80, by - 48) - 30)), SILVER, 0, 88, .0002, .04); lay(text(BH, BW, "02", 80, 222, 17, .95), SILVER, 0, 88, .0002, .04)
def damask(lay, S_):
    u, v = (bx - 80) / 20 * math.pi, (by - 118) / 28 * math.pi; q = np.cos(u) + np.cos(v); dk = (178, 134, 62)       # ogee lattice, a rosette in every other field, a small lozenge between
    lay(S_((.62 - np.abs(q)) * 5), (26, 82, 58), 0, 112, .0003, .03); lay(S_((.13 - np.abs(q)) * 8), GOLD, 1, 104, .0004)
    for ox_, oy_, big_ in ((0, 0, 1), (20, 28, 0)):
        X, Y = (bx - 80 + ox_ + 20) % 40 - 20, (by - 118 + oy_ + 28) % 56 - 28; t = np.arctan2(X, Y); r_ = np.hypot(X, Y * .84)
        if big_: lay(S_(7.0 + 2.2 * np.cos(8 * t) - r_), dk, 1, 118, .0003); lay(S_(3.1 - r_), (18, 62, 44), 0, 170, .0); lay(S_(1.6 - r_), GOLD, 1)
        else: lay(S_(6.0 - np.abs(X) * 1.5 - np.abs(Y) * .9 + 1.2 * np.cos(4 * t)), dk, 1, 118, .0003)
    d = np.hypot(bx - 80, (by - 118)); lay(S_(37 - d), (14, 46, 34), 0, 170, .0); lay(S_(1.5 - np.abs(d - 37)), GOLD, 1); lay(S_(star(80, 118, 33, 15, 8)), GOLD, 1); lay(S_(13 - d), (14, 46, 34), 0, 170, .0); lay(S_(star(80, 118, 11, 4.6, 4)), GOLD, 1)
def roundel(lay, S_):
    d = np.hypot(bx - 80, by - 96); nv, rd = (34, 44, 72), (150, 38, 32)
    for R, c in ((50, nv), (40, (196, 184, 156)), (30, nv), (20, (196, 184, 156)), (11, rd)): lay(S_(R - d), c, 0, 214, .00005, .03)
    lay(S_(np.minimum(.6 - np.minimum(np.abs(bx - 80), np.abs(by - 96)), np.minimum(58 - d, d - 13))), rd, 0, 214, .00005, .03); lay(text(BH, BW, "STEADY", 80, 178, 17, .86), nv, 0, 214, .00005, .03); lay(text(BH, BW, "BREATHE - AIM - SQUEEZE", 80, 200, 5.6, .9), rd, 0, 214, .00005, .03)
    [lay(S_(np.minimum(1.4 - np.abs(by - y_), 56 - np.abs(bx - 80))), nv, 0, 214, .00005, .03) for y_ in (26, 32, 216, 222)]
def numeral(lay, S_):
    og = (206, 104, 30); [lay(S_(np.minimum(h_ - np.abs(by - y_), BW)), og, 0, 226, .0003, .06) for y_, h_ in ((28, 5), (39, 2), (206, 2), (217, 5))]
    lay(text(BH, BW, "20", 80, 110, 74, .98), (206, 198, 180), 0, 226, .0004, .06); lay(text(BH, BW, "RANGE", 80, 180, 17, 1.05), og, 0, 226, .0004, .06)
CLOTH = {}
for nm, cx_, cy_, base_, rg_, dr_, tr_, tm_ in (("CRIMSON", 320, 0, (124, 20, 30), 226, heraldic(GOLD, ("RANGE 20", "EST. 1978")), GOLD, 1), ("MIDNIGHT", 0, 256, (24, 28, 66), 226, heraldic(SILVER, ("RANGE 20", "NIGHT SHIFT")), SILVER, 1),
        ("SILK", 160, 256, (28, 60, 158), 96, chevrons, SILVER, 0), ("BROCADE", 320, 256, (18, 62, 44), 168, damask, GOLD, 1), ("LINEN", 1280, 512, (196, 184, 156), 214, roundel, (34, 44, 72), 0), ("WOOL", 1280, 768, (50, 50, 55), 236, numeral, (206, 104, 30), 0)):
    banner_tile(cx_, cy_, base_, rg_, 700 + cx_ + cy_, dr_, tr_, tm_, .09 if nm in ("LINEN", "WOOL") else .04); CLOTH[nm] = (cx_, cy_, BW, BH)

OUT_VT = os.path.join(OUT_DIR, "pistol_range.n3vt")
if PREVIEW_ONLY:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "4096x4096", "-i", "-", os.path.join(OUT_DIR, "atlas_alb.png")], input=LV[2]["alb"].tobytes(), check=True); sys.exit(0)
vt_pack.write(OUT_VT, LV); ALB1, ORM1 = LV[1]["alb"], LV[1]["orm"]; del LV
np.savez(os.path.join(TMP, "atlas1.npz"), alb=ALB1, orm=ORM1) if os.environ.get("KEEP_ATLAS") else None

# ==============================================================================
# 2) Compact Active Skeleton Joints (79 / 142 -> 0..78, fits in 4 KiB L1d!)
# ==============================================================================
skin = g["skins"][0]
all_joints = list(skin["joints"])
all_ibms = [mat4_from_colmajor(m) for m in read_acc(skin["inverseBindMatrices"])]

used_j = set()
for m in g["meshes"]:
    p = m["primitives"][0]
    for j4, w4 in zip(read_acc(p["attributes"]["JOINTS_0"]), read_acc(p["attributes"]["WEIGHTS_0"])):
        for j, w in zip(j4, w4):
            if w > 1e-4: used_j.add(j)
active_orig = sorted(used_j)
orig_to_compact = {oj: ci for ci, oj in enumerate(active_orig)}
n_joints = len(active_orig)

n_nodes = len(g["nodes"])
parent = [-1]*n_nodes
for ni, n in enumerate(g["nodes"]):
    for ch in n.get("children", []): parent[ch] = ni
base_t = [tuple(n.get("translation", [0.0,0.0,0.0])) for n in g["nodes"]]
base_r = [tuple(n.get("rotation",    [0.0,0.0,0.0,1.0])) for n in g["nodes"]]
base_s = [tuple(n.get("scale",       [1.0,1.0,1.0])) for n in g["nodes"]]

def eval_world_mats(nt, nr, ns):
    local = [mat4_from_trs(nt[i], nr[i], ns[i]) for i in range(n_nodes)]
    world = [None]*n_nodes
    def getw(i):
        if world[i] is None:
            world[i] = local[i] if parent[i] < 0 else mat4_mul(getw(parent[i]), local[i])
        return world[i]
    for i in range(n_nodes): getw(i)
    return world

VM_S = 0.00050
M_vm = [
    -VM_S,  0.0,  0.0,  0.10,
     0.0,  VM_S,  0.0,  0.015,
     0.0,   0.0, VM_S,  0.05,
     0.0,   0.0,  0.0,  1.0,
]

vm_pos, vm_uv, vm_skin, vm_faces = [], [], [], []
for mi, m in enumerate(g["meshes"]):
    p = m["primitives"][0]
    mat_id = p.get("material", 0)
    ox, oy, cw, ch, mg = VM_UV[mat_id]
    u0 = (ox + mg) / ATLAS_SZ; uw = (cw - 2 * mg) / ATLAS_SZ
    v0 = (oy + mg) / ATLAS_SZ; vh = (ch - 2 * mg) / ATLAS_SZ
    base_v = len(vm_pos)
    pos = read_acc(p["attributes"]["POSITION"])
    uv  = read_acc(p["attributes"]["TEXCOORD_0"])
    jnt = read_acc(p["attributes"]["JOINTS_0"])
    wgt = read_acc(p["attributes"]["WEIGHTS_0"])
    idx = [x[0] for x in read_acc(p["indices"])]
    for pt, t_uv, j4, w4 in zip(pos, uv, jnt, wgt):
        vm_pos.append(pt)
        vm_uv.append((u0 + (t_uv[0] % 1.0) * uw, v0 + (t_uv[1] % 1.0) * vh))
        ws = sum(w4) or 1.0
        pairs = [(orig_to_compact.get(j, 0), max(0.0, w/ws)) for j, w in zip(j4, w4)]
        wi = [int(round(w * 255.0)) for _, w in pairs]
        diff = 255 - sum(wi)
        if diff != 0:
            mk = max(range(4), key=lambda k: wi[k])
            wi[mk] = max(0, min(255, wi[mk] + diff))
        vm_skin.append((pairs[0][0], pairs[1][0], pairs[2][0], pairs[3][0], wi[0], wi[1], wi[2], wi[3]))
    for k in range(0, len(idx), 3):
        vm_faces.append((mat_id, base_v + idx[k], base_v + idx[k+2], base_v + idx[k+1]))

n_vm_verts = len(vm_pos)
print(f"Viewmodel P320 + Arms: {n_vm_verts} verts, {len(vm_faces)} tris")

# ==============================================================================
# 3) Sample 5 Real FPS Skeletal Animation Clips: 0=Idle, 1=Walk, 2=Run, 3=Fire, 4=Reload
# ==============================================================================
def sample_local(anim_idx, t, pinned={}):
    anim = g["animations"][anim_idx]
    nt, nr, ns = list(base_t), list(base_r), list(base_s)
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        times = [x[0] for x in read_acc(s["input"])]
        vals  = read_acc(s["output"])
        if len(times) == 1 or t <= times[0]:
            v = vals[0]
        elif t >= times[-1]:
            v = vals[-1]
        else:
            lo, hi = 0, len(times) - 1
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                if times[mid] <= t: lo = mid
                else: hi = mid
            dt = times[hi] - times[lo]
            a = (t - times[lo]) / dt if dt > 1e-8 else 0.0
            v = quat_slerp(vals[lo], vals[hi], a) if ch["target"]["path"] == "rotation" else vec3_lerp(vals[lo], vals[hi], a)
        nid = ch["target"]["node"]; p = ch["target"]["path"]
        if p == "translation": nt[nid] = v
        elif p == "rotation":  nr[nid] = v
        elif p == "scale":     ns[nid] = v
    for nid, src in pinned.items():      # hold a joint at another clip's first pose; joints that clip leaves alone sit at their rest pose
        nt[nid], nr[nid], ns[nid] = base_t[nid], base_r[nid], base_s[nid]
        for ch in g["animations"][src]["channels"]:
            if ch["target"]["node"] == nid:
                v = read_acc(g["animations"][src]["samplers"][ch["sampler"]]["output"])[0]; {"translation": nt, "rotation": nr, "scale": ns}[ch["target"]["path"]][nid] = v
    return nt, nr, ns
def sample_anim_frame(anim_idx, t, pinned={}): return eval_world_mats(*sample_local(anim_idx, t, pinned))
def blend(a, b, k):
    """Between two poses joint by joint, each in its parent's frame, so that hands and fingers keep their size on the way."""
    k = min(1.0, max(0.0, k)); k = k * k * (3 - 2 * k)
    return [vec3_lerp(p, q, k) for p, q in zip(a[0], b[0])], [quat_slerp(p, q, k) for p, q in zip(a[1], b[1])], [vec3_lerp(p, q, k) for p, q in zip(a[2], b[2])]

w_idle = sample_anim_frame(4, 0.0)
idle_jmats = [mat4_mul(w_idle[all_joints[oj]], all_ibms[oj]) for oj in active_orig]

def apply_vm_overlay(jmats, M_overlay):
    M_top = mat4_mul(M_overlay, M_vm)
    return [mat4_mul(M_top, m) for m in jmats]

clip_meta, all_frames = [], []
def add_loop(nf, fps, ov):
    st = len(all_frames)
    for i in range(nf): all_frames.append(apply_vm_overlay(idle_jmats, ov(i / nf * 2.0 * math.pi)))
    clip_meta.append((st, nf, fps, 0))
SLIDE, BARREL = (next(i for i, n in enumerate(g['nodes']) if n.get('name') == nm) for nm in ('j_slide_07', 'j_barrel_06'))
REST, HELD = sample_local(4, 0.0), sample_local(3, 1.499)                                    # at rest; empty, slide locked back
def add_clip(anim, t0, t1, nf, fps, closed=False, head=None, tail=None, stop=9.):
    """head / tail = (pose, frames): the clip grows out of that pose and ends in it, so nothing jumps where clips meet. stop = the source clip holds from here on"""
    st = len(all_frames)
    for i in range(nf):
        q = sample_local(anim, min(stop, t0 + (i / max(1, nf - 1)) * (t1 - t0)), {SLIDE: 4, BARREL: 4} if closed else {})
        if head: q = blend(head[0], q, i / head[1])
        if tail: q = blend(q, tail[0], (i - (nf - 1 - tail[1])) / tail[1])
        w = eval_world_mats(*q)
        all_frames.append(apply_vm_overlay([mat4_mul(w[all_joints[oj]], all_ibms[oj]) for oj in active_orig], mat4_id()))
    clip_meta.append((st, nf, fps, 0))
sn, cs = math.sin, math.cos
add_loop(30, 15.0, lambda p: mat4_rot_xyz(.0008*sn(p), .0006*cs(p), .0004*sn(p), .0003*cs(p), .0006*sn(p), 0.0))                              # 0 idle (breathing; Lua adds sway)
add_loop(36, 60.0, lambda p: mat4_rot_xyz(.018*sn(2*p), .022*sn(p), -.028*sn(p), .024*sn(p), -.022*abs(sn(p)) + .008, -.012*cs(2*p)))   # 1 walk
add_loop(30, 60.0, lambda p: mat4_rot_xyz(-.18 + .045*sn(2*p), -.34 + .055*sn(p), .24 + .06*sn(p), -.06 + .042*sn(p), -.095 + .035*cs(2*p), -.04 + .02*sn(p)))  # 2 run
add_clip(1, 0.0, .46, 28, 60.0, tail=(REST, 16))        # 3 fire A
add_clip(5, 0.0, 2.68, 81, 37.0, head=(HELD, 7), tail=(REST, 13))     # 4 reload (slide locked back -> release)
add_clip(2, 0.0, .46, 28, 60.0, tail=(REST, 16))        # 5 fire B
add_clip(3, 0.0, .46, 28, 60.0, tail=(HELD, 16))        # 6 last round: slide locks open
add_clip(0, 0.0, 1.625, 49, 30.0)      # 7 draw
add_clip(3, 1.499, 1.499, 1, 1.0)      # 8 empty hold (slide open)
add_clip(5, 0.0, 2.32, 70, 37.0, True, head=(REST, 7), tail=(REST, 17), stop=1.80)  # 9 tactical reload: a round is still chambered, so the slide stays shut and the hand goes straight back to the grip
# Iron-sight alignment for ADS: measured on the skinned idle pose, exported so Lua can place the real sights on the crosshair.
def skinned(jm):
    J = np.array(jm).reshape(-1, 4, 4); P = np.c_[np.array(vm_pos), np.ones(len(vm_pos))]; sk = np.array(vm_skin); wt = sk[:, 4:] / 255.0
    return sum(np.einsum("nij,nj->ni", J[sk[:, k]], P) * wt[:, k:k+1] for k in range(4))[:, :3]
# the corner search boxes were read off a pose turned by _ov, the measurement itself uses the neutral one
_idle = skinned(apply_vm_overlay(idle_jmats, mat4_rot_xyz(0, 0, 0, 0, 0, 0))); _ov = np.array(mat4_rot_xyz(0, .003, 0, .0015, 0, 0)).reshape(4, 4); _n = [g["accessors"][m["primitives"][0]["attributes"]["POSITION"]]["count"] for m in g["meshes"]]; _s = _idle[sum(_n[:4]):sum(_n[:5])]
_q = _s @ _ov[:3, :3].T + _ov[:3, 3]; _rear, _front, _rq = _s[_s[:, 2] < .75], _s[_s[:, 2] > .85], _q[_s[:, 2] < .75]
_l, _r = _rear[np.abs(_rq[:, 0] - .1387) < .002], _rear[np.abs(_rq[:, 0] - .1565) < .002]; _lt, _rt = _l[_l[:, 1].argmax()], _r[_r[:, 1].argmax()]
_roll = math.atan2(_rt[1] - _lt[1], _rt[0] - _lt[0])
def _rot(p, y, r): return np.array(mat4_rot_xyz(p, y, r)).reshape(4, 4)[:3, :3]
_z = (_rear @ _rot(0, 0, -_roll).T); _f = (_front @ _rot(0, 0, -_roll).T); _post = _f[_f[:, 1] > _f[:, 1].max() - .004]
_rc = np.array([(_lt @ _rot(0, 0, -_roll).T)[0] * .5 + (_rt @ _rot(0, 0, -_roll).T)[0] * .5, _z[:, 1].max(), _z[:, 2].mean()]); _fc = np.array([(_post[:, 0].min() + _post[:, 0].max()) / 2, _post[:, 1].max(), _post[:, 2].mean()])
_d = _fc - _rc; _yaw = -math.atan2(_d[0], _d[2]); _pit = math.atan2(_d[1], math.hypot(_d[0], _d[2])); _c = _rot(_pit, _yaw, 0) @ _rc
print(f"ADS (camera space): pitch {_pit:.5f} yaw {_yaw:.5f} roll {-_roll:.5f}  rear sight at ({_c[0]:.5f}, {_c[1]:.5f}, {_c[2]:.5f}); front {(_rot(_pit, _yaw, 0) @ _fc).round(5)}")


# ==============================================================================
# 4) RANGE SCENE. Layout is measured from the approved concept render (eye 1.65 m at x=0, z=0, +z downrange; 85 degree lens, so the hall is as deep as the picture says).
#    The builder only supplies meshes, bodies and semantic tags; every behaviour lives in scripts/range_game.lua.
# ==============================================================================
GY = -1.25
w_pos, w_uv, w_faces, ecs_entities = [], [], [], []
COMP_TRANSFORM, COMP_RIGIDBODY, COMP_COLLIDER, COMP_MESH = 1, 2, 4, 8
COMP_TARGET, COMP_GLASS, COMP_EXPLOSIVE, COMP_JUNK, COL_DEBRIS, COL_GHOST = 16, 32, 64, 128, 256, 512
# Entity kind = (mask >> 10) & 63, mirrored by the K_* constants in range_game.lua
K = dict(BOTTLE=1, VASE=5, POT=6, CAN=7, PROPANE=8, DRUM=9, WCRATE=10, ACRATE=11, CARD=12, CONE=13, PLATE=14, GONG=15, PENDULUM=16, CHAIN=17,
         RAILT=18, TROLLEY=19, DISC=20, HUB=21, SILH=22, PAPER=23, BELT=24, SLAT=25, LANTERN=26, CASE=27, TLAMP=28, BLAST=29, GRENADE=30,
         SH_GLASS=32, SH_GLAZE=36, SH_TERRA=37, SH_WOOD=38, BULLET=39, NECK=40, BASE=44, CASING=48, SLUG=49)
# Material component: mean density of the object's bounding volume in kg/m3 (a bottle is mostly air, an ammunition crate is not) or ("kg", mass),
# friction, restitution, share of a bullet's momentum that stays in it, hardness (1 = a jacketed bullet flattens and falls).
MATERIAL = {k: v for ks, v in {
    ("BOTTLE", "BOTTLE1", "BOTTLE2", "BOTTLE3"): (230, .38, .22, .10, 0), ("VASE",): (130, .45, .12, .18, 0), ("POT",): (200, .60, .12, .30, 0),
    ("CAN",): (260, .35, .34, .22, 0), ("PROPANE",): (300, .45, .20, 1.0, .9), ("DRUM",): (125, .45, .18, .75, .8), ("WCRATE",): (260, .50, .12, .45, 0),
    ("ACRATE",): (370, .50, .08, 1.0, 1), ("CARD",): (24, .45, .10, .12, 0), ("CONE",): (("kg", 2.0), .85, .30, .15, 0), ("CASE",): (190, .50, .10, 1.0, .8),
    ("LANTERN",): (55, .50, .12, .15, 0), ("TLAMP",): (("kg", 1.8), .50, .12, .15, 0), ("PAPER",): (("kg", 4.0), .55, .10, .06, 0),
    ("GONG",): (5600, .4, .3, 1.0, 1),
    ("PLATE",): (("kg", 9.3), .4, .3, 1.0, 1), ("PENDULUM",): (("kg", 5.5), .5, .2, .60, 0), ("RAILT",): (("kg", 3.0), .5, .2, .35, 0), ("DISC",): (("kg", 1.2), .4, .3, 1.0, 1),
    ("HUB", "TROLLEY"): (("kg", 6.0), .4, .2, 1.0, 1), ("SILH",): (("kg", 2.5), .5, .2, .35, 0),
    ("SH_GLASS", "SH_GLASS1", "SH_GLASS2", "SH_GLASS3", "SH_GLAZE", "SH_TERRA"): (1100, .40, .28, .0, 0), ("SH_WOOD",): (520, .50, .20, 0, 0), ("NECK", "NECK1", "NECK2", "NECK3", "BASE", "BASE1", "BASE2", "BASE3"): (620, .40, .25, 0, 0),
    ("BULLET", "SLUG"): (("kg", .008), .35, .25, 0, 1), ("GRENADE",): (("kg", .40), .55, .32, 1.0, 1), ("CASING",): (("kg", .006), .30, .46, 0, 0)}.items() for k in ks}
KIND_NAME = {v: k for k, v in K.items()}; KIND_NAME.update({K[b_] + c: f"{b_}{c}" for b_ in ("BOTTLE", "SH_GLASS", "NECK", "BASE") for c in (1, 2, 3)})
def material(kind, half, cyl):
    """-> mass, friction, restitution, absorption, hardness of one entity"""
    rho, fr, re_, ab, hd = MATERIAL.get(KIND_NAME.get(kind), (("kg", 0.0), .55, .2, 1.0, .6)); hx, hy, hz = half; V = (2 * math.pi * hx * hx * hy) if cyl else 8 * hx * hy * hz
    return (rho[1] if isinstance(rho, tuple) else max(.006, rho * V)), fr, re_, ab, hd

def R(x, y, w, h, pad=2.0): return ((x + pad) / ATLAS_SZ, (y + pad) / ATLAS_SZ, (x + w - pad) / ATLAS_SZ, (y + h - pad) / ATLAS_SZ)
def sub(r, a, b, c, d): u0, v0, u1, v1 = r; return (u0 + a*(u1-u0), v0 + b*(v1-v0), u0 + c*(u1-u0), v0 + d*(v1-v0))
class Mat:
    """Repeating surface: rect covers mw x mh metres; faces longer than that are split; 'long' turns the grain along the long side,
    'ribs' = corrugations across the rect: cells are cut on whole ribs so that neighbouring sheets line up;
    'rows' does the same vertically (cast panels: joints run through)."""
    def __init__(s, rect, mw, mh, long=False, ribs=0, rows=0): s.r, s.mw, s.mh, s.long, s.ribs, s.rows = rect, mw, mh, long, ribs, rows
PLANK, TABLE = R(0, 1024, 512, 512), R(512, 1024, 512, 256)
FLOORS, WALL = [R(1536, 512 * k, 512, 512, 1.25) for k in (0, 1)], R(1536, 1024, 512, 512, 1.25)
M_WALL, M_DECK = Mat(WALL, 3.0, 3.0, ribs=2, rows=2), Mat(R(512, 1280, 256, 256, 0), 1.25, 1.25, ribs=8)
M_STEEL, M_WOOD = Mat(R(768, 1280, 128, 256), .5, 1.0), Mat(TABLE, 1.8, .9, True)
M_RAW, M_BELT = Mat(R(640, 1920, 64, 128), .4, .8), Mat(R(704, 1920, 64, 128), .6, 1.2)
LED, HAZ = R(896, 1280, 64, 256), R(960, 1280, 64, 256)
SQT, RNDT, SILT = R(0, 1536, 256, 256), R(256, 1536, 256, 256), R(512, 1536, 256, 256)
GONGR, GONGW, DISCR, DISCW = R(768, 1536, 128, 128), R(896, 1536, 128, 128), R(768, 1664, 128, 128), R(896, 1664, 128, 128)
OLIVE, GREENC, SILVER, LANT, WCRATE = R(1024, 1536, 256, 128), R(1024, 1664, 256, 128), R(1280, 1536, 256, 128), R(1280, 1664, 128, 128), R(1408, 1664, 128, 128)
VASE, TERRA, CONE = R(1536, 1536, 256, 256), R(1792, 1536, 256, 128), R(1792, 1664, 256, 128)
DRUM, PROP, CAN, PLATE = R(0, 1792, 256, 256), R(256, 1792, 256, 256), R(512, 1792, 256, 128), R(512, 1920, 128, 128)
BOT = [R(768 + k % 2 * 128, 1792 + k // 2 * 128, 128, 128, 1) for k in range(4)]
CONV, RAIL, TEDGE = R(1024, 1792, 256, 64), R(1024, 1856, 256, 32), R(1024, 1888, 256, 32)
YELL, MOTOR, LITP = R(1024, 1920, 128, 128), R(1152, 1920, 128, 128), R(1280, 1792, 128, 256)
CARTON, CARTOP, RUBBER = R(1792, 1920, 128, 64), R(1792, 1984, 64, 64), R(1856, 1984, 64, 64)
OLIVE_S, SILVER_S, OLIVE_T, SILVER_T, WCRATE_S, STAND = R(1536, 1792, 128, 128), R(1664, 1792, 128, 128), R(1792, 1856, 128, 64), R(1920, 1856, 128, 64), R(1536, 1920, 128, 128), R(1920, 1920, 128, 128)
M_DARKW, M_DECK2, YCAP = Mat(R(1792, 1792, 256, 64), 1.6, .4, True), Mat(sub(R(1664, 1920, 128, 128, 0), 0, .02, 1, .98), 1.0, .96, ribs=4), sub(YELL, .18, .04, .80, .20)
LID, TBACK, CTOP, CSIDE, SPOKE, HUBF = R(1024, 768, 128, 128), R(1152, 768, 128, 128), R(1024, 896, 128, 64), R(1152, 896, 128, 64), R(1024, 960, 128, 32), R(1152, 960, 64, 64)
GRATE = R(1408, 1920, 128, 64)
S = {k: R(*v, 8) for k, v in SW.items()}; S["DARK"] = R(1408, 2016, 128, 32)      # small dark fittings: painted steel, not a flat swatch

def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def quat(ax, a): s = math.sin(a / 2); return (ax[0] * s, ax[1] * s, ax[2] * s, math.cos(a / 2))
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz)
FACE = quat((1, 0, 0), -math.pi / 2)      # local +Y (disc face) -> -Z (towards the shooter), local +Z -> up
hsh = np.random.default_rng(2024)

class Mesh:
    def __init__(s): s.v, s.t, s.f = [], [], []
    def quad(s, p, uv):
        b = len(s.v); s.v += [tuple(q) for q in p]; s.t += list(uv); s.f += [(b, b+1, b+2), (b, b+2, b+3)]
    def box(s, sx, sy, sz, m, at=(0, 0, 0), rot=None, skip="", **faces):
        """faces: front(-z) back(+z) left(-x) right(+x) top bottom override the default material m."""
        hx, hy, hz = sx / 2, sy / 2, sz / 2; rot = np.eye(3) if rot is None else rot; at = np.array(at, float)
        #            origin (uv 0,1 = lower-left), u axis, v-up axis, width, height
        F = dict(front=((-hx, -hy, -hz), (1, 0, 0), (0, 1, 0), sx, sy), back=((hx, -hy, hz), (-1, 0, 0), (0, 1, 0), sx, sy),
                 left=((-hx, -hy, hz), (0, 0, -1), (0, 1, 0), sz, sy), right=((hx, -hy, -hz), (0, 0, 1), (0, 1, 0), sz, sy),
                 top=((-hx, hy, -hz), (1, 0, 0), (0, 0, 1), sx, sz), bottom=((-hx, -hy, hz), (1, 0, 0), (0, 0, -1), sx, sz))
        for k, (o, u, v, w, h) in F.items():
            if k[0] in skip.split() or k in skip.split(): continue
            mt = faces.get(k, m); o, u, v = map(lambda q: np.array(q, float), (o, u, v))
            P = lambda a, b: rot @ (o + u * a + v * b) + at
            if not isinstance(mt, Mat):
                u0, v0, u1, v1 = mt; s.quad((P(0, 0), P(0, h), P(w, h), P(w, 0)), ((u0, v1), (u0, v0), (u1, v0), (u1, v1))); continue
            turn = mt.long and h > w; tw, th = (mt.mh, mt.mw) if turn else (mt.mw, mt.mh)
            sl = .28 if mt.long else .02; nx, ny = max(1, math.ceil(w / tw - (.02 if turn else sl))), max(1, math.ceil(h / th - (sl if turn else .02))); cw, chh = w / nx, h / ny
            if mt.ribs:
                def cuts(L, tile, n): k = max(1, round(L / tile * n)); return [(a / k * L, min(k, a + n) / k * L, (min(k, a + n) - a) / n) for a in range(0, k, n)]
                u0, v0, u1, v1 = mt.r; rows = cuts(h, th, mt.rows) if mt.rows else [(j * chh, (j + 1) * chh, min(1, chh / th)) for j in range(ny)]
                for xa, xb, fu in cuts(w, tw, mt.ribs):
                    for ya, yb, fv in rows:
                        ua, ub = (u0, u0 + (u1-u0) * fu) if not mt.rows or hsh.random() < .5 else (u1, u1 - (u1-u0) * fu); vb = v1 - (v1-v0) * fv
                        s.quad((P(xa, ya), P(xa, yb), P(xb, yb), P(xb, ya)), ((ua, v1), (ua, vb), (ub, vb), (ub, v1)))
                continue
            fw, fh = min(1, cw / tw), min(1, chh / th); u0, v0, u1, v1 = mt.r
            ra, rb = float(hsh.random()), float(hsh.random())
            for i in range(nx):
                for j in range(ny):
                    a = hsh.uniform(0, 1 - fw) if fw < .999 else 0; b = hsh.uniform(0, 1 - fh) if fh < .999 else 0
                    flip = mt is M_STEEL
                    if flip and hsh.random() < .5 and fw > .5: a, dw = a + fw, -fw
                    else: dw = fw
                    dh = fh
                    if mt.long:                   # boards run on across the joint: every other tile is mirrored instead of starting a new plank
                        a, b = ra * (1 - fw), rb * (1 - fh)
                        if turn and j % 2: b, dh = b + fh, -fh
                        if not turn and i % 2: a, dw = a + fw, -fw
                    if turn: uv = [(u0 + (u1-u0) * y, v0 + (v1-v0) * x) for x, y in ((a, b), (a, b + dh), (a + dw, b + dh), (a + dw, b))]
                    else:    uv = [(u0 + (u1-u0) * x, v1 - (v1-v0) * y) for x, y in ((a, b), (a, b + dh), (a + dw, b + dh), (a + dw, b))]
                    s.quad((P(i*cw, j*chh), P(i*cw, (j+1)*chh), P((i+1)*cw, (j+1)*chh), P((i+1)*cw, j*chh)), uv)
        return s
    def lathe(s, prof, uv, segs=14, at=(0, 0, 0), rot=None, cap=None, capb=None, rep=1):
        """Surface of revolution, prof = [(y, r, v)] bottom -> top; rings are split at hard creases. cap: planar rect for the +Y face."""
        rot = np.eye(3) if rot is None else rot; at = np.array(at, float); u0, v0, u1, v1 = uv
        def ring(y, r, vf):
            b = len(s.v)
            for k in range(segs + 1):
                a = k / segs * 2 * math.pi; s.v.append(tuple(rot @ np.array((math.cos(a) * r, y, math.sin(a) * r)) + at))
                q = (k / segs * rep) % 1.0 if k < segs else 1.0; s.t.append((u0 + q * (u1 - u0), v0 + vf * (v1 - v0)))
            return b
        prev, pd = None, None
        for (y0, r0, a0), (y1, r1, a1) in zip(prof, prof[1:]):
            d = math.atan2(r1 - r0, y1 - y0); lo = prev if prev is not None and abs(d - pd) < .75 else ring(y0, r0, a0); hi = ring(y1, r1, a1)
            for k in range(segs): s.f += [(lo + k, hi + k, hi + k + 1), (lo + k, hi + k + 1, lo + k + 1)]
            prev, pd = hi, d
        for (y, r, vf), up, c in ((prof[-1], True, cap), (prof[0], False, capb)):
            if r < 1e-4: continue
            c0 = len(s.v); cu = c or (u0 + .45 * (u1 - u0), v0 + (vf - .004) * (v1 - v0), u0 + .55 * (u1 - u0), v0 + (vf + .004) * (v1 - v0))
            for k in range(segs + 1):
                a = k / segs * 2 * math.pi; x, z = (math.cos(a), math.sin(a)) if k < segs else (0, 0)
                s.v.append(tuple(rot @ np.array((x * r, y, z * r)) + at)); s.t.append((cu[0] + (.5 + .5 * x) * (cu[2] - cu[0]), cu[1] + (.5 - .5 * z) * (cu[3] - cu[1])))
            for k in range(segs):
                n = (k + 1) % segs; s.f.append((c0 + segs, c0 + n, c0 + k) if up else (c0 + segs, c0 + k, c0 + n))
        return s
    def rod(s, p0, p1, r, uv, segs=8, r1=None):
        p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; L = np.linalg.norm(d); y = d / L
        x = np.cross(y, (0, 0, 1) if abs(y[2]) < .9 else (1, 0, 0)); x /= np.linalg.norm(x); z = np.cross(x, y)
        uv = uv.r if isinstance(uv, Mat) else uv; return s.lathe([(0, r, .95), (L, r1 or r, .05)], uv, segs, p0, np.stack([x, y, z], 1))
    def chain(s, top, bot, r=.019, t=.0085):
        """Open oval links, alternating face-on and edge-on, with a shackle ring at the bottom."""
        top, bot = np.array(top, float), np.array(bot, float); L = np.linalg.norm(top - bot); n = max(3, int(L / .062)); d = (bot - top) / L; st = L / n; hl = st * .64
        for i in range(n):
            c = top + d * (i + .5) * st; e = np.array((r, 0, 0.) if i % 2 else (0, 0, r * .75)); sd = "top bottom"
            for q in (-1, 1): s.box(t, hl * 1.15, t, RAWS, at=c + e * q, skip=sd)
            if i % 2:
                for q in (-1, 1):
                    for u in (-1, 1): s.box(t, r * 1.25, t, RAWS, at=c + e * q * .52 + d * u * hl * .80, rot=rz(q * u * .85), skip=sd)
        for q in range(10): a = q * .6283; s.box(t, r * 1.6, t, RAWS, at=bot + d * .012 + np.array((math.cos(a) * r * 2.1, math.sin(a) * r * 2.1, -.006)), rot=rz(a), skip=sd)
        return s
RAWS = sub(M_RAW.r, .1, .1, .5, .5)

def emit(mesh, pos, oid=200):
    b = n_vm_verts + len(w_pos)
    for v, t in zip(mesh.v, mesh.t): w_pos.append((v[0] + pos[0], v[1] + pos[1], v[2] + pos[2])); w_uv.append(t)
    w_faces.extend((oid, b + i, b + j, b + k) for i, j, k in mesh.f); return b
def static(mesh, x=0, h=0, z=0): emit(mesh, (x, GY + h, z))
def body(mesh, x, h, z, half, kind, tags=0, flag=1, cyl=False, q=(0, 0, 0, 1)):
    """One ECS entity; the mesh is authored around its centre of mass. h = centre height above the floor. Weight and feel come from MATERIAL."""
    mass, fr, rest, ab, hd = material(kind, half, cyl)
    b = emit(mesh, (x, GY + h, z), 201)
    m = COMP_TRANSFORM | COMP_COLLIDER | COMP_MESH | (COMP_RIGIDBODY if flag == 1 else 0) | tags | (kind << 10)
    ecs_entities.append((m, flag, b, len(mesh.v), (x, GY + h, z), 1.0 / mass if flag == 1 or tags & COL_DEBRIS or kind == K["GRENADE"] else 0.0, rest, half, 1.0 if cyl else 0.0, q, (mass, fr, ab, hd)))
CONCRETE, WOODEN, STEEL = (0.0, .55, 1.0, .6), (0.0, .50, 1.0, 0.0), (0.0, .42, 1.0, 1.0)      # static surfaces: mass, friction, absorption, hardness
def solid(x, h, z, sx, sy, sz, kind=0, mat=CONCRETE):
    """Invisible static collider (visuals are baked with static())."""
    ecs_entities.append((COMP_TRANSFORM | COMP_COLLIDER | (kind << 10), 0, n_vm_verts + len(w_pos), 0, (x, GY + h, z), 0.0, .2, (sx/2, sy/2, sz/2), 0.0, (0, 0, 0, 1), mat))
def yaw(a): return quat((0, 1, 0), a)

# ---------------------------------------------------------------- A) shell: floor, walls, deck, frames
X1, X2, Z0, ZF, Z1, HC = 4.70, 7.6, -3.0, 6.3, 30.6, 4.25
fl = Mesh(); q = 2.5
for i in range(-4, 5):
    for j in range(-2, 13):
        x0, z0 = i * q - .95, j * q + .19; u0, v0, u1, v1 = FLOORS[(i + j) % 2]; c = [(u0, v1), (u0, v0), (u1, v0), (u1, v1)]; k = int(hsh.integers(4)); c = c[k:] + c[:k]; c = c[::-1] if hsh.random() < .5 else c
        if (x0 + q < -X2 - .1 or x0 > X2 + .1): continue
        fl.quad(((x0, 0, z0), (x0, 0, z0 + q), (x0 + q, 0, z0 + q), (x0 + q, 0, z0)), c)
static(fl)
sh = Mesh(); HW = 2.95
def wall_x(x, z0, z1, side):      # wall plane facing the room: side=+1 -> right-hand wall
    f = "l" if side > 0 else "r"; keep = {"l": "front back right top bottom", "r": "front back left top bottom"}[f]
    sh.box(.3, HW, z1 - z0, M_WALL, at=(x + side * .15, HW / 2, (z0 + z1) / 2), skip=keep)
    sh.box(.3, HC - HW + .1, z1 - z0, M_DECK, at=(x + side * .15, (HC + HW) / 2 + .05, (z0 + z1) / 2), skip=keep)
    sh.box(.08, .10, z1 - z0, M_STEEL, at=(x - side * .04, HW, (z0 + z1) / 2), skip="front back")
for sd in (-1, 1):
    wall_x(sd * X1, Z0, ZF, sd); wall_x(sd * X2, ZF, Z1, sd)
    sh.box(X2 - X1, HC, .12, M_WALL, at=(sd * (X1 + X2) / 2, HC / 2, ZF - .06), skip="front left right top bottom")
sh.box(2 * X1, HC, .3, M_WALL, at=(0, HC / 2, Z0 - .15), skip="front left right top bottom")
sh.box(2 * X2, HC, .3, M_WALL, at=(0, HC / 2, Z1 + .15), skip="back left right top bottom")
sh.box(2 * X2, .2, ZF + .2 - Z0, M_DECK, at=(0, HC + .1, (Z0 + ZF + .2) / 2), skip="front back left right top"); sh.box(2 * X2, .2, Z1 - ZF + .1, M_DECK, at=(0, HC + .1, (ZF + .2 + Z1 + .3) / 2), skip="front back left right top")
# back-wall safety stripe + low steel bullet trap
def striped(m, w, h, d, at):      # hazard band built from tall-texture strips laid sideways
    n = max(1, round(w / (h * 3.4))); cw = w / n; u0, v0, u1, v1 = HAZ
    for i in range(n):
        x = at[0] - w / 2 + i * cw; y0, y1, z = at[1] - h / 2, at[1] + h / 2, at[2] - d / 2
        m.quad(((x, y0, z), (x, y1, z), (x + cw, y1, z), (x + cw, y0, z)), ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
striped(sh, 13.4, .17, .10, (0, 2.12, Z1 - .02))
sh.box(15.0, .55, .5, M_STEEL, at=(0, .275, Z1 - .3), skip="back bottom"); solid(0, .275, Z1 - .3, 15, .55, .5)
static(sh)
def ibeam_x(m, x0, x1, h, z, H=.30, D=.22):
    m.box(x1 - x0, H * .16, D, M_STEEL, at=((x0+x1)/2, h + H * .42, z), skip="left right"); m.box(x1 - x0, H * .16, D, M_STEEL, at=((x0+x1)/2, h - H * .42, z), skip="left right")
    m.box(x1 - x0, H * .7, D * .35, M_STEEL, at=((x0+x1)/2, h, z), skip="left right top bottom")
def column(m, x, z, w=.30, h=HC):
    for q_ in (-1, 1): m.box(w, h, w * .16, M_STEEL, at=(x, h/2, z + q_ * w * .42), skip="top bottom")
    m.box(w * .42, h, w * .7, M_STEEL, at=(x, h/2, z), skip="top bottom front back"); m.box(w * 1.5, .05, w * 1.5, M_STEEL, at=(x, .025, z), skip="bottom")
fr = Mesh()
for sd in (-1, 1): fr.box(.26, HC, .10, M_STEEL, at=(sd * 4.60, HC / 2, ZF), skip="top bottom"); fr.box(.05, HC, .14, M_STEEL, at=(sd * 4.485, HC / 2, ZF), skip="top bottom"); fr.box(.36, .06, .22, M_STEEL, at=(sd * 4.60, .03, ZF), skip="bottom")
fr.box(9.1, .29, .20, M_STEEL, at=(0, 3.70, ZF), skip="left right"); [fr.box(9.1, .022, .23, M_STEEL, at=(0, 3.70 + q_ * .145, ZF), skip="left right") for q_ in (-1, 1)]
for z in (10.65, 15.0, 19.5, 24.0, 28.5):
    ibeam_x(fr, -X2, X2, 3.66, z, .26, .22)
    for sd in (-1, 1): column(fr, sd * 7.05, z)
static(fr)
for sd in (-1, 1):
    solid(sd * (X1 + .4), 2.1, (Z0 + ZF) / 2, .8, 4.6, ZF - Z0); solid(sd * (X2 + .25), 2.1, (ZF + Z1) / 2, .5, 4.6, Z1 - ZF + .4); solid(sd * 6.35, 2.1, ZF - .1, 3.3, 4.6, .24)
    solid(sd * 4.60, 2.1, ZF, .28, 4.6, .14, mat=STEEL)
    for z in (10.65, 15.0, 19.5, 24.0, 28.5): solid(sd * 7.05, 2.1, z, .30, 4.6, .30, mat=STEEL)
solid(0, HC + 1.0, (Z0 + Z1) / 2, 17.0, 2.0, Z1 - Z0 + 2, mat=STEEL); solid(0, 2.1, Z0 - .25, 10.6, 4.6, .5); solid(0, 2.1, Z1 + .25, 15.6, 4.6, .5)
# strip lights: dark channel, glowing tube
li = Mesh()
def strip(x, z, L): li.box(.30, .05, L + .16, M_STEEL, at=(x, 4.10, z)); li.box(.23, .05, L, LED, at=(x, 4.055, z), skip="top"); [li.box(.02, .14, .02, RAWS, at=(x, 4.18, z + q_ * L * .4), skip="top bottom") for q_ in (-1, 1)]
for z, L in ((-1.2, 2.4), (5.70, 2.5), (10.5, 2.6), (16.35, 2.6), (21.6, 2.6), (26.1, 2.4)):
    for sd in (-1, 1): strip(sd * 3.1, z, L)
li.box(.9, .05, .16, LED, at=(0, 3.95, 27.9)); static(li)
# caged sconces on the columns and side walls
def sconce(x, h, z, rot):
    m = Mesh(); m.box(.13, .32, .04, S["DARK"], at=(0, 0, .02)); m.lathe([(-.145, .02, .9), (-.125, .045, .9), (-.09, .058, .9), (.09, .058, .1), (.125, .045, .1), (.145, .02, .1)], S["GLOW"], 12, (0, 0, -.09))
    m.lathe([(.145, .075, .9), (.165, .070, .5), (.195, .03, .1)], S["DARK"], 12, (0, 0, -.09)); m.lathe([(-.19, .03, .9), (-.165, .065, .5), (-.145, .070, .1)], S["DARK"], 12, (0, 0, -.09))
    for k in range(6): a = k * math.pi / 3 + math.pi / 6; m.box(.009, .30, .009, S["DARK"], at=(.074 * math.cos(a), 0, -.09 + .074 * math.sin(a)), skip="top bottom")
    for y in (-.07, .07): m.lathe([(y - .005, .078, .9), (y + .005, .078, .1)], S["DARK"], 10, (0, 0, -.09))
    r = Mesh(); r.v = [tuple(rot @ np.array(p)) for p in m.v]; r.t, r.f = m.t, m.f; static(r, x, h, z)
for sd in (-1, 1):
    sconce(sd * 4.44, 2.60, ZF - .10, np.eye(3))
    for z in (13.5, 21.9): sconce(sd * (X2 - .05), 2.35, z, ry(sd * math.pi / 2))
# banners: cloth simulated by the engine (NeDO, scripts/emit_cloth.py), hung from rods under the cross beams and on the walls
BANNERS = []
def hang(tile, fabric, x, z, w, h, face=0, top=3.38, slack=.10, folds=3.5, hem=.02):
    """face: 0 = towards the firing line (-z), +1 / -1 = flat on the left / right wall, looking into the hall."""
    yw = math.pi if face == 0 else face * math.pi / 2; rot = ry(yw); m = Mesh(); L = w + .16; m.box(L, .026, .026, S["DARK"], at=(0, 0, 0)); [m.box(.03, .046, .046, S["BRASS"], at=(q_ * (L / 2 + .012), 0, 0)) for q_ in (-1, 1)]
    for q_ in (-1, 1): m.box(.012, 3.53 - top, .012, S["DARK"], at=(q_ * w * .42, (3.53 - top) / 2, 0), skip="top bottom") if face == 0 else m.box(.02, .02, .10, S["DARK"], at=(q_ * w * .42, 0, -.05), skip="front back")
    g_ = Mesh(); g_.v = [tuple(rot @ np.array(p)) for p in m.v]; g_.t, g_.f = m.t, m.f; static(g_, x, top, z)
    k = len(BANNERS); BANNERS.append(cloth_assets.banner((x, GY + top, z), yw, w, h, fabric, R(*CLOTH[tile], 1.0), slack, hem, -.085 if face else -9., (k * .37) % 1, folds))
hang("CRIMSON", "velvet", -5.75, 10.65, 1.30, 1.95); hang("SILK", "silk", -4.60, 15.0, 1.30, 1.95, slack=.12, folds=4); hang("MIDNIGHT", "velvet", 4.70, 15.0, 1.30, 1.95)
hang("LINEN", "linen", -2.05, 19.5, 1.20, 1.70); hang("BROCADE", "brocade", 2.05, 19.5, 1.20, 1.70)
hang("WOOL", "wool", -(X2 - .10), 8.30, 1.50, 2.10, 1); hang("CRIMSON", "velvet", X2 - .10, 17.60, 1.50, 2.10, -1)
# firing-line channel with drain grate and yellow line
ch = Mesh(); ch.box(9.2, .004, .10, M_STEEL, at=(0, .002, 3.90), skip="bottom"); [ch.box(9.2, .014, .022, M_RAW, at=(0, .007, 3.90 + q_ * .05), skip="bottom") for q_ in (-1, 1)]; ch.box(.42, .016, .085, GRATE, at=(0, .009, 3.90), skip="bottom", front=S["DARK"], back=S["DARK"])
ch.box(9.2, .006, .018, S["YLINE"], at=(0, .004, 3.99), skip="bottom front back left right"); [ch.box(.05, .006, 8.2, S["YLINE"], at=(sd * 5.9, .004, 10.65), skip="bottom front back left right") for sd in (-1, 1)]
static(ch)

# ---------------------------------------------------------------- B) stall dividers, tables
for sd in (-1, 1):
    st = Mesh(); u0, v0, u1, v1 = PLANK
    for p in range(8):                # eight real boards with a shadow gap; bolts sit at both ends
        r_ = (u0, v0 + (v1-v0) * p / 8, u1, v0 + (v1-v0) * (p + 1) / 8); d = .072 + .010 * float(hsh.random())
        st.box(d, .301, 2.40, r_, at=(sd * .04, 2.344 - p * .3125, 0), front=sub(TEDGE, .1, 0, .3, 1), back=sub(TEDGE, .1, 0, .3, 1), top=sub(r_, 0, .1, 1, .3), bottom=sub(r_, 0, .7, 1, .9))
    for z in (-.98, .98): st.box(.09, 2.5, .10, M_STEEL, at=(sd * .125, 1.25, z), skip="bottom")
    static(st, sd * 3.02, 0, 2.70); solid(sd * 3.06, 1.25, 2.70, .080, 2.5, 2.40, mat=WOODEN); [solid(sd * 3.145, 1.25, 2.70 + z, .09, 2.5, .10, mat=STEEL) for z in (-.98, .98)]
def hexbolt(m, at, n, r=.012):
    """Hex head on a washer, modelled: these sit on silhouettes where a depth map cannot help."""
    m.rod(at, np.array(at) + np.array(n) * .003, r * 1.5, RAWS, 10, r * 1.45); m.rod(np.array(at) + np.array(n) * .003, np.array(at) + np.array(n) * (.003 + r * .75), r, RAWS, 6, r * .92)
def table(x0, x1, z0, z1, h, shelf=True, wood=M_WOOD, SH=.305):
    m = Mesh(); w, d = x1 - x0, z1 - z0; m.box(w, .075, d, wood, at=(0, h - .0375, 0), front=TEDGE, back=TEDGE, left=sub(TEDGE, 0, 0, .3, 1), right=sub(TEDGE, .6, 0, .9, 1))
    lx, lz = w / 2 - .14, d / 2 - .07
    for sx_ in (-lx, lx):
        for sz_ in (-lz, lz): m.box(.11, h - .075, .09, M_STEEL, at=(sx_, (h - .075) / 2, sz_), skip="top bottom"); m.box(.15, .022, .13, M_STEEL, at=(sx_, .011, sz_), skip="bottom"); [hexbolt(m, (sx_ + .028 * q_, hh_, sz_ - .045), (0, 0, -1), .011) for q_ in (-1, 1) for hh_ in (.08, h - .13)]; [hexbolt(m, (sx_ + .058 * q_, .022, sz_ + .050 * e_), (0, 1, 0), .009) for q_ in (-1, 1) for e_ in (-1, 1)]
        m.box(.05, .07, 2 * lz, M_STEEL, at=(sx_, h - .11, 0), skip="front back")
    for sz_ in (-lz, lz): m.box(2 * lx, .07, .04, M_STEEL, at=(0, h - .11, sz_), skip="left right")
    if shelf: m.box(w - .16, .055, d - .12, wood, at=(0, SH, 0), front=TEDGE, back=TEDGE); [m.box(.05, .05, 2 * lz, M_STEEL, at=(sx_, SH - .05, 0), skip="front back") for sx_ in (-lx, lx)]
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; static(m, cx, 0, cz); solid(cx, h - .0375, cz, w, .075, d, mat=WOODEN)
    if shelf: solid(cx, SH, cz, w - .16, .055, d - .12, mat=WOODEN)
    for sx_ in (-lx, lx): solid(cx + sx_, (h - .07) / 2, cz, .09, h - .07, d - .08, mat=STEEL)
TH = .90
table(-3.00, -1.00, 4.50, 5.20, TH); table(.80, 2.97, 4.50, 5.20, TH)
table(-1.75, .55, 12.0, 12.7, .78, False); table(1.75, 5.2, 12.0, 12.7, .78, False); table(-5.6, -2.5, 14.4, 15.1, .78, False)

# ---------------------------------------------------------------- C) shootables
G, J, T, E = COMP_GLASS, COMP_JUNK, COMP_TARGET, COMP_EXPLOSIVE
B_PROF = [(-.178, .044, .995), (-.168, .055, .965), (-.150, .057, .92), (.012, .057, .465), (.030, .054, .42), (.060, .041, .34), (.088, .026, .26), (.150, .0195, .09), (.151, .0235, .075), (.176, .0235, .01)]
def bottle(x, h, z, c, ty=1.0, tr=1.0): body(Mesh().lathe([(y * ty, r * tr, v) for y, r, v in B_PROF], BOT[c], 18), x, h + .178 * ty + .001, z, (.056 * tr, .178 * ty, .056 * tr), K["BOTTLE"] + c, G, cyl=True, q=yaw(float(hsh.uniform(-.25, .25))))
C_PROF = [(-.094, .042, .995), (-.084, .053, .94), (.060, .053, .19), (.080, .044, .09), (.088, .045, .05), (.094, .045, .01)]
def can(x, h, z, a=0.0): body(Mesh().lathe(C_PROF, CAN, 18, cap=S["GRATE"], capb=S["GRATE"]), x, h + .095, z, (.052, .094, .052), K["CAN"], J, cyl=True, q=yaw(a))
def propane(x, h, z, s_=1.0):
    p = [(-.27, .140, .995), (-.245, .168, .95), (-.225, .176, .90), (.145, .176, .24), (.150, .172, .23), (.175, .160, .20), (.200, .125, .155), (.212, .082, .122), (.214, .078, .112), (.268, .062, .01)]
    body(Mesh().lathe([(y * s_, r * s_ * .86, v) for y, r, v in p], PROP, 22, cap=S["BRASS"]), x, h + .271 * s_, z, (.148 * s_, .268 * s_, .148 * s_), K["PROPANE"], E, cyl=True)
def pot(x, h, z):
    p = [(-.160, .105, .99), (-.150, .112, .95), (.080, .157, .24), (.081, .170, .20), (.150, .174, .03), (.160, .172, .01), (.160, .150, .02), (.06, .132, .5)]
    p = [(y, r * .88, v) for y, r, v in p]; m = Mesh().lathe(p, TERRA, 24); m.lathe([(.075, .117, .5), (.078, .117, .5)], S["BLACK"], 16); body(m, x, h + .161, z, (.137, .160, .137), K["POT"], J, cyl=True)
def vase(x, h, z):
    p = [(-.153, .106, .995), (-.125, .135, .90), (-.092, .164, .80), (-.048, .186, .66), (.0, .193, .50), (.030, .188, .40), (.055, .176, .32), (.085, .141, .22), (.110, .118, .14), (.133, .135, .07), (.150, .134, .01), (.150, .116, .01), (.10, .108, .1)]
    p = [(y, r * .87, v) for y, r, v in p]; m = Mesh().lathe(p, VASE, 26); m.lathe([(.104, .096, .5), (.107, .096, .5)], S["BLACK"], 16); body(m, x, h + .154, z, (.150, .152, .150), K["VASE"], J, cyl=True)
def boxy(x, h, z, sx, sy, sz, tex_, kind, a=0.0, tags=None, **f): body(Mesh().box(sx, sy, sz, tex_, **f), x, h + sy / 2 + .001, z, (sx/2, sy/2, sz/2), kind, J if tags is None else tags, q=yaw(a))
def lantern(x, h, z, w, hh, a=0.0):
    m = Mesh().box(w * .97, hh * .97, w * .97, LANT, top=sub(LANT, .1, .1, .9, .46), bottom=S["WOODB"]); q_ = w / 2 - .008
    for sx_ in (-q_, q_): [m.box(.022, hh, .022, S["WOODB"], at=(sx_, 0, sz_)) for sz_ in (-q_, q_)]
    for sy_ in (-1, 1): [m.box(w, .020, .022, S["WOODB"], at=(0, sy_ * (hh / 2 - .010), sz_)) for sz_ in (-q_, q_)]; [m.box(.022, .020, w, S["WOODB"], at=(sx_, sy_ * (hh / 2 - .010), 0)) for sx_ in (-q_, q_)]
    body(m, x, h + hh / 2 + .001, z, (w / 2, hh / 2, w / 2), K["LANTERN"], J, q=yaw(a))
def case(x, h, z, sx, sy, sz, t, a=0.0):
    ol = t is OLIVE; sd, tp = (OLIVE_S, OLIVE_T) if ol else (SILVER_S, SILVER_T); m = Mesh().box(sx, sy, sz, sd, front=t, back=t, top=tp, bottom=tp); e = S["DARK"] if ol else S["GRATE"]
    for q_ in (-1, 1): m.box(.012, .012, sz + .006, e, at=(q_ * sx / 2, sy / 2, 0)); m.box(.014, sy, .014, e, at=(q_ * sx / 2, 0, -sz / 2)); m.box(.05, .075, .018, S["DARK"], at=(q_ * sx * .30, sy * .19, -sz / 2 - .006), front=sub(t, .5 + q_ * .30 - .045, .16, .5 + q_ * .30 + .045, .52))
    m.box(sx, .012, .012, e, at=(0, sy / 2, -sz / 2)); m.box(sx + .008, .010, sz + .008, e, at=(0, sy * .22, 0), skip="top bottom")
    if ol: m.rod((-.055, .012, -sz/2 - .022), (.055, .012, -sz/2 - .022), .008, S["DARK"], 6); [m.box(.012, .012, .03, S["DARK"], at=(q_ * .055, .012, -sz/2 - .012)) for q_ in (-1, 1)]
    body(m, x, h + sy / 2 + .001, z, (sx/2, sy/2, sz/2), K["CASE"], J, q=yaw(a))
def ammo(x, h, z, a=0.0):
    m = Mesh().box(.565, .298, .40, CSIDE, front=GREENC, back=GREENC, top=CTOP, bottom=CTOP)
    for q_ in (-1, 1): m.box(.580, .012, .415, sub(CTOP, .1, .03, .9, .09), at=(0, q_ * .149, 0), top=CTOP, bottom=CTOP)
    body(m, x, h + .1525 + .001, z, (.29, .1525, .205), K["ACRATE"], J, q=yaw(a))
def drum(x, z, a=0.0):
    p = [(-.46, .285, .99), (-.455, .30, .97), (-.17, .293, .68), (-.155, .306, .655), (-.14, .293, .63), (.14, .293, .37), (.155, .306, .345), (.17, .293, .32), (.445, .293, .03), (.45, .305, .02), (.46, .305, .005), (.46, .285, .005), (.44, .283, .03)]
    p = [(y * .84, r * .80, v) for y, r, v in p]; m = Mesh().lathe(p, DRUM, 26, cap=LID, capb=LID); body(m, x, .388, z, (.242, .387, .242), K["DRUM"], J, cyl=True, q=yaw(a))
def card(x, h, z, sx, sy, sz, a=0.0): boxy(x, h, z, sx, sy, sz, CARTON, K["CARD"], a, top=CARTOP, bottom=CARTOP)

# left table: vase, stencilled crate, lantern behind, terracotta, can, blue, amber; cases on the shelf (positions from the render)
SHF = .3325
vase(-2.80, TH, 4.72); boxy(-2.43, TH, 4.74, .285, .200, .22, WCRATE_S, K["WCRATE"], .0, front=WCRATE, back=WCRATE, top=sub(WCRATE, .1, .5, .9, .95)); lantern(-2.42, TH, 5.03, .28, .39, .12); pot(-1.99, TH, 4.84)
can(-1.665, TH, 4.70); bottle(-1.46, TH, 4.77, 2); bottle(-1.225, TH, 4.77, 1); case(-2.18, SHF, 4.86, .60, .295, .40, OLIVE, 0); case(-1.50, SHF, 4.83, .38, .215, .34, SILVER, 0)
# right table: green, amber, blue, two cans, propane; silver case + lantern below
bottle(1.42, TH, 4.77, 0); bottle(1.905, TH, 4.77, 1); bottle(2.045, TH, 4.77, 2); can(2.215, TH, 4.72, .15); can(2.465, TH, 4.68); propane(2.78, TH, 4.77)
case(1.99, SHF, 4.83, .455, .245, .38, SILVER, 0); lantern(2.42, SHF, 4.82, .235, .295, -.30)
# floor props
def cone(x, z):
    m = Mesh(); m.box(.52, .035, .52, RUBBER, at=(0, -.3725, 0)); m.box(.47, .02, .47, RUBBER, at=(0, -.35, 0)); m.lathe([(-.345, .200, .99), (-.33, .192, .955), (.375, .050, .02), (.39, .040, .0)], CONE, 20)
    body(m, x, .391, z, (.17, .390, .17), K["CONE"], J, q=yaw(.3))
cone(-1.45, 9.63)
for i, a in enumerate((.02, -.03, .015, -.02)): ammo(.61 + (-.012, -.008, .010, .006)[i], .3065 * i, 7.32, a)
drum(-4.04, 5.78, 0); drum(4.04, 5.78, math.pi); card(5.05, 0, 7.30, .62, .62, .55, .12); propane(5.02, .622, 7.30, .80)
# lit paper target on its dark stand
m = Mesh().box(.465, .785, .15, S["ORANGE"], front=LITP); body(m, -.19, .69, 9.12, (.232, .392, .075), K["PAPER"], T)
static(Mesh().box(.45, .29, .30, STAND, at=(0, .145, 0), skip="bottom"), -.19, 0, 9.12); solid(-.19, .145, 9.12, .45, .29, .30, mat=STEEL)
# downrange tables
D = .78
can(2.02, D, 12.30); can(2.42, D, 12.35, 1.0); card(3.06, D, 12.35, .36, .22, .30, .2); bottle(3.38, D, 12.30, 0); bottle(3.62, D, 12.30, 3); propane(4.2, D, 12.35, .75); can(4.62, D, 12.30, 2.0)
propane(-.22, D, 12.35, .75); can(-1.35, D, 12.30); bottle(-1.02, D, 12.30, 1); card(-.72, D, 12.40, .30, .20, .26, -.2); bottle(.28, D, 12.30, 3)
propane(-4.05, D, 14.75, .92); boxy(-3.62, D, 14.75, .34, .20, .28, WCRATE, K["WCRATE"], .1); propane(-5.0, D, 14.75, .82); boxy(-2.95, D, 14.70, .36, .24, .3, WCRATE, K["WCRATE"], -.12); pot(-5.38, D, 14.75)
# T lamp on the right table (breakable)
m = Mesh().box(.10, .50, .10, S["GLOW"], at=(0, -.03, 0)); m.box(.36, .07, .16, sub(TABLE, .05, .22, .30, .38), at=(0, .25, 0), front=sub(TEDGE, .1, 0, .4, 1), back=sub(TEDGE, .5, 0, .8, 1)); m.box(.20, .04, .20, sub(TABLE, .5, .42, .65, .58), at=(0, -.27, 0), front=sub(TEDGE, .1, 0, .3, 1), back=sub(TEDGE, .1, 0, .3, 1)); body(m, 2.68, D + .291, 12.45, (.12, .29, .09), K["TLAMP"], J)
# silhouette knock-down targets: bodies are kinematic, hinged at the foot by Lua
for x_, z_ in ((-1.15, 15.9), (.86, 16.8), (2.12, 15.3)):
    m = Mesh().box(.70, .94, .035, S["CARD"], front=SILT, back=TBACK); [m.box(.03, .98, .05, S["WOODY"], at=(q_ * .355, 0, 0)) for q_ in (-1, 1)]; [m.box(.74, .03, .05, S["WOODY"], at=(0, q_ * .475, 0)) for q_ in (-1, 1)]; m.box(.05, .84, .03, S["WOODY"], at=(0, 0, .03)); body(m, x_, 1.09, z_, (.36, .48, .03), K["SILH"], T, flag=3)
    s_ = Mesh().box(.60, .10, .34, M_STEEL, at=(0, .05, 0), skip="bottom"); s_.box(.07, .52, .05, M_STEEL, at=(0, .34, .05)); static(s_, x_, 0, z_); solid(x_, .05, z_, .60, .10, .34, mat=STEEL)

# ---------------------------------------------------------------- D) mechanisms (driven by Lua)
# front steel rail: main trolley target, chain-hung bullseye, two gongs
rl = Mesh(); [rl.box(1.855, .105, .10, S["GRATE"], at=(-2.785 + k * 1.855, 3.14, 5.62), front=RAIL, back=RAIL, skip="left right") for k in range(4)]
for x_ in (-3.74, 3.72): rl.box(.18, .20, .17, M_STEEL, at=(x_, 3.14, 5.62)); rl.box(.04, .50, .04, M_STEEL, at=(x_, 3.45, 5.72))
for x_ in (0.05,): rl.box(.05, .36, .05, M_STEEL, at=(x_, 3.36, 5.62))
rl.box(9.0, .05, .07, M_STEEL, at=(0, 3.52, 10.42)); static(rl)
def trolley(x, h, z, s_=1.0):
    m = Mesh().box(.44*s_, .33*s_, .20*s_, YCAP, at=(0, -.02*s_, 0), front=YELL, back=YELL, bottom=S["DARK"]); m.box(.47*s_, .095*s_, .24*s_, YCAP, at=(0, .105*s_, 0)); m.box(.15*s_, .06*s_, .16*s_, YCAP, at=(0, .18*s_, 0))
    for q_ in (-1, 1): m.box(.085*s_, .085*s_, .225*s_, YCAP, at=(q_*.175*s_, -.075*s_, 0)); [m.rod((q_*.155*s_, yy*s_, -.128*s_), (q_*.155*s_, yy*s_, -.10*s_), .013*s_, S["DARK"], 8) for yy in (.105,)]
    body(m, x, h, z, (.21*s_, .17*s_, .11*s_), K["TROLLEY"], 0, flag=3)
def railtarget(x, h, z, w):
    m = Mesh().box(w, w, .030, S["GLAZE"], front=SQT, back=TBACK); m.box(.10, .06, .03, S["DARK"], at=(0, w/2 + .02, .01)); body(m, x, h, z, (w/2, w/2, .028), K["RAILT"], T, flag=3)
trolley(-1.14, 3.16, 5.62); railtarget(-1.14, 2.78, 5.62, .46); trolley(1.80, 3.50, 10.42, 1.05); railtarget(1.80, 3.06, 10.42, .51)
def hung(x, top, z, L, r, tex_, kind, thick=.03, pulley=False):
    """Chain (ghost) + disc: Lua swings both about (x, top, z)."""
    # chain meshes hang along local -Y, disc faces the shooter (local +Y -> -Z)
    c = Mesh().chain((0, (L - r) / 2, 0), (0, -(L - r) / 2, 0)); body(c, x, top - (L - r) / 2, z, (.02, (L - r) / 2, .02), K["CHAIN"], COL_GHOST, flag=3)
    d = Mesh().lathe([(-thick, r, .9), (thick, r, .1)], S["DARK"] if thick < .02 else S["WOODY"], 24, cap=tex_, capb=tex_ if thick < .02 else TBACK); body(d, x, top - L, z, (r, thick, r), kind, T, flag=3, cyl=True, q=FACE)
    if pulley: m = Mesh().box(.12, .13, .14, YELL); m.box(.06, .10, .04, S["DARK"], at=(0, -.09, 0)); static(m, x, top + .04, z)
hung(2.14, 3.05, 5.62, 1.10, .29, RNDT, K["PENDULUM"], .035, True)
hung(-2.93, 3.08, 5.62, .90, .135, GONGR, K["GONG"], .012); hung(-2.30, 3.08, 5.62, .81, .110, GONGW, K["GONG"], .012); hung(-3.90, 3.53, 10.65, 1.13, .165, GONGR, K["GONG"], .012)
# target wheel: hub + arms (one body) and six discs
WX, WH, WZ, WR = -3.72, 1.84, 19.5, 1.04
st = Mesh(); st.box(.24, WH, .14, M_STEEL, at=(0, WH / 2, .20)); st.box(.10, WH, .02, M_RAW, at=(0, WH / 2, .12)); st.box(1.50, .30, .62, M_STEEL, at=(0, .15, .10), skip="bottom front"); striped(st, 1.50, .15, 0, (0, .20, -.212)); st.box(1.5, .13, .01, M_STEEL, at=(0, .06, -.21)); st.box(.44, .15, .04, S["DARK"], at=(0, .20, -.215)); st.box(.24, .07, .03, S["LEDG"], at=(0, .20, -.235))
static(st, WX, 0, WZ); solid(WX, .12, WZ + .1, 1.35, .24, .62, mat=STEEL)
m = Mesh().lathe([(-.05, .235, .9), (.046, .235, .1), (.05, .229, .05)], M_STEEL.r, 36, cap=HUBF); m.lathe([(.05, .062, .95), (.082, .060, .6), (.098, .050, .3), (.108, .030, .1), (.110, .004, .02)], S["BRASS"], 24)
for k in range(6): a = k * math.pi / 3; m.box(.095, .035, WR - .22, Mat(SPOKE, .82, .095, True), at=((WR - .02) / 2 * math.sin(a), .0, (WR - .02) / 2 * math.cos(a)), rot=ry(a))
body(m, WX, WH, WZ, (.15, .05, .15), K["HUB"], T, flag=3, cyl=True, q=FACE)
for k in range(6):
    a = k * math.pi / 3; c = DISCW if k % 2 else DISCR
    body(Mesh().lathe([(-.018, .265, .9), (.018, .265, .1)], S["DARK"], 24, cap=c, capb=c), WX + WR * math.sin(a), WH + WR * math.cos(a), WZ - .06, (.265, .018, .265), K["DISC"], T, flag=3, cyl=True, q=FACE)
# conveyor: belt top at 1.16 m, items travel +x, drop into the bin and are fed again on the left
CX0, CX1, CZ, CH = -6.98, -3.72, 10.08, 1.27
cv = Mesh(); L = CX1 - CX0; cx = (CX0 + CX1) / 2
for q_ in (-1, 1): [cv.box(L / 2, .25, .05, M_STEEL, at=(e_ * L / 4, CH - .115, q_ * .31), front=CONV, back=CONV, skip="left" if e_ > 0 else "right") for e_ in (-1, 1)]; [hexbolt(cv, (-L / 2 + (e_ * 128 + bx_) / 256 * L / 2, CH - .115 + .125 - by_ / 64 * .25, q_ * .336), (0, 0, q_), .010) for e_ in range(4) for bx_ in (7, 121) for by_ in (21, 48)]; cv.box(L, .03, .03, M_RAW, at=(0, CH + .055, q_ * .31))
cv.box(L - .1, .05, .56, M_BELT, at=(0, CH - .025, 0)); cv.box(L - .1, .03, .56, M_BELT, at=(0, CH - .19, 0), skip="top")
for x_ in (-L/2 + .02, L/2 - .02): cv.rod((x_, CH - .10, -.29), (x_, CH - .10, .29), .095, M_BELT.r, 14)
for x_ in (-1.25, 0, 1.25):
    for q_ in (-1, 1): cv.box(.08, CH - .2, .08, M_STEEL, at=(x_, (CH - .2) / 2, q_ * .26), skip="top bottom")
    cv.box(.06, .06, .5, M_STEEL, at=(x_, .30, 0))
cv.box(.66, .56, .30, M_STEEL, at=(-L/2 + .78, CH - .04, -.47), front=MOTOR, left=S["DARK"], bottom=S["DARK"]); cv.lathe([(-.02, .155, .9), (.10, .150, .5), (.13, .125, .3), (.15, .118, .1)], M_STEEL.r, 24, (-L/2 + .66, CH - .10, -.62), rx(-math.pi / 2), cap=HUBF)
cv.box(.56, .34, .60, M_STEEL, at=(-L/2 + .72, CH + .15, .02), skip="right bottom"); cv.box(.10, .30, .72, M_STEEL, at=(L/2 + .02, CH - .03, 0), skip="top"); [cv.box(.12, .06, .07, M_STEEL, at=(L/2 + .0, CH + .13, q_ * .32)) for q_ in (-1, 1)]
static(cv, cx, 0, CZ)
solid(cx, CH - .10, CZ, L, .20, .60, K["BELT"], mat=STEEL); solid(cx, CH - .03, CZ - .31, L, .18, .05, mat=STEEL); solid(cx, CH - .03, CZ + .31, L, .18, .05, mat=STEEL); [solid(cx + q_, .56, CZ, .07, 1.12, .60, mat=STEEL) for q_ in (-1.25, 0, 1.25)]
bn = Mesh()       # catch bin below the discharge end
for q_ in (-1, 1): bn.box(.04, .62, .80, M_STEEL, at=(q_ * .36, .31, 0)); bn.box(.72, .62, .04, M_STEEL, at=(0, .31, q_ * .38)); solid(CX1 + .42 + q_ * .36, .31, CZ, .04, .62, .80, mat=STEEL); solid(CX1 + .42, .31, CZ + q_ * .38, .72, .62, .04, mat=STEEL)
bn.box(.70, .02, .74, M_STEEL, at=(0, .02, 0)); static(bn, CX1 + .42, 0, CZ)
for k in range(8): body(Mesh().box(.035, .012, .54, S["DARK"]), CX0 + .2 + k * (L - .4) / 8, CH + .006, CZ, (.017, .006, .27), K["SLAT"], COL_GHOST, flag=3)
for k, (knd, c) in enumerate((("b", 0), ("c", 0), ("b", 1), ("c", 0), ("b", 2), ("b", 1), ("c", 0), ("x", 0))):
    x_ = CX0 + .30 + k * .385
    if knd == "b": bottle(x_, CH, CZ - .06, c, 1.42, 1.12)
    elif knd == "c": can(x_, CH, CZ - .06, k * 1.1)
    else: card(x_, CH, CZ, .22, .16, .20, .3)
# plate rack on the right: timber frame, warm bar light, five hinged steel plates
RX0, RX1, RZ, RH0, RH1 = 4.70, 7.45, 10.95, .85, 2.70; rk = Mesh(); w = RX1 - RX0
rk.box(w, RH1 - RH0, .06, M_DECK2, at=(0, (RH0 + RH1) / 2, .22)); [rk.box(w + .06, .19, .36, M_DARKW, at=(0, hh_, .06)) for hh_ in (RH1 + .07, RH1 - .125, RH0 + .10, RH0 - .095)]; rk.box(w + .2, .05, .44, M_DARKW, at=(0, RH0 - .22, .04))
for x_ in (-w/2, w/2): rk.box(.15, RH1 - RH0, .34, M_DARKW, at=(x_, (RH0 + RH1) / 2, .06)); rk.box(.12, RH0 - .2, .12, M_STEEL, at=(x_, RH0 / 2 - .1, .10), skip="top bottom")
rk.box(w - .1, .04, .05, S["DARK"], at=(0, RH1 - .33, .06)); rk.rod((-.42, RH1 + .02, -.19), (.34, RH1 + .02, -.19), .036, S["GLOW"], 10); [rk.box(.05, .10, .12, S["GRATE"], at=(xx, RH1 + .02, -.16)) for xx in (-.44, .36)]; static(rk, (RX0 + RX1) / 2, 0, RZ)
solid((RX0 + RX1) / 2, (RH0 + RH1) / 2, RZ + .22, w, RH1 - RH0, .06, mat=STEEL); solid((RX0 + RX1) / 2, RH0, RZ + .06, w, .14, .36, mat=WOODEN); solid((RX0 + RX1) / 2, RH1, RZ + .06, w, .14, .36, mat=WOODEN)
for k in range(5):
    u0, v0, u1, v1 = PLATE; m = Mesh().box(.39, .76, .024, ((u0, v0, u1, v1), (u1, v1, u0, v0), (u1, v0, u0, v1), (u0, v1, u1, v0), (u0, v0, u1, v1))[k], left=S["GRATE"], right=S["GRATE"], top=S["GRATE"], bottom=S["GRATE"]); m.box(.065, .14, .045, S["DARK"], at=(0, .42, 0)); m.box(.045, .09, .02, S["GRATE"], at=(0, .41, -.03)); body(m, RX0 + .45 + k * .455, RH1 - .33 - .40, RZ - .03, (.195, .38, .016), K["PLATE"], T, flag=3)
if len(ecs_entities) == 0: raise SystemExit
# sand-coloured crates + tyres of clutter against the walls keep the far room from looking empty
fx_ = Mesh(); fx_.box(1.1, .55, .7, M_WOOD, at=(6.3, .275, 17.10), skip="bottom"); fx_.box(.8, .5, .6, M_WOOD, at=(6.35, .80, 17.17), skip="bottom"); fx_.box(1.2, .9, .8, M_STEEL, at=(-6.4, .45, 24.30), skip="bottom"); fx_.box(1.3, .7, .8, M_WOOD, at=(6.2, .35, 22.80), skip="bottom"); static(fx_)
solid(6.3, .275, 17.10, 1.1, .55, .7, mat=WOODEN); solid(6.35, .80, 17.17, .8, .5, .6, mat=WOODEN); solid(-6.4, .45, 24.30, 1.2, .9, .8, mat=STEEL); solid(6.2, .35, 22.80, 1.3, .7, .8, mat=WOODEN)

# ---------------------------------------------------------------- E) debris pools (parked below the floor until something breaks)
def shard(tex_, r, thick, n, rr):
    """Irregular convex chip with a real edge; slight bow so it catches light as it tumbles."""
    a = np.sort(rr.uniform(0, 2 * math.pi, n)) if n > 4 else np.array([k * 2 * math.pi / n + rr.uniform(-.35, .35) for k in range(n)]); rad = r * rr.uniform(.6, 1.15, n)
    top = [(rad[k] * math.cos(a[k]), thick / 2, rad[k] * math.sin(a[k])) for k in range(n)]; m = Mesh(); u0, v0, u1, v1 = tex_; uv = lambda p: (u0 + (p[0] / r * .4 + .5) * (u1 - u0), v0 + (p[2] / r * .4 + .5) * (v1 - v0))
    for k in range(1, n - 1): b = len(m.v); m.v += [top[0], top[k + 1], top[k]]; m.t += [uv(top[0]), uv(top[k + 1]), uv(top[k])]; m.f.append((b, b + 1, b + 2)); dn = [(p[0], -p[1], p[2]) for p in (top[0], top[k], top[k + 1])]; b = len(m.v); m.v += dn; m.t += [uv(p) for p in dn]; m.f.append((b, b + 1, b + 2))
    for k in range(n): p, q_ = top[k], top[(k + 1) % n]; m.quad(((q_[0], -thick/2, q_[2]), q_, p, (p[0], -thick/2, p[2])), (uv(q_),) * 2 + (uv(p),) * 2)
    return m
rr = np.random.default_rng(5); park = lambda k: (-3.0 + (k % 16) * .4, -4.0 - (k // 16) * .5, 2.0); pk = 0
def pool(mesh, half, kind, tags=COL_DEBRIS, cyl=False):
    global pk
    x_, h_, z_ = park(pk); pk += 1; body(mesh, x_, h_, z_, half, kind, tags, flag=3, cyl=cyl)
for c, nm in enumerate(("SGREEN", "SAMBER", "SBLUE", "SCLEAR")):
    for i in range(7 if c != 3 else 6): r_ = float(rr.uniform(.020, .042)); pool(shard(S[nm], r_, .006, int(rr.integers(3, 6)), rr), (r_ * .7, .008, r_ * .7), K["SH_GLASS"] + c)
    # jagged base cup and neck: a broken bottle still reads as a bottle
    for i in range(2 if c != 3 else 1):
        m = Mesh().lathe([(-.05, .036, .985), (-.044, .043, .965), (.020, .044, .80)], BOT[c], 12)
        for k in range(7): a = k * 2 * math.pi / 7; m.box(.030, float(rr.uniform(.02, .07)), .005, S[nm], at=(.042 * math.cos(a), .03, .042 * math.sin(a)), rot=ry(-a + math.pi / 2))
        pool(m, (.040, .050, .040), K["BASE"] + c, cyl=True)
        m = Mesh().lathe([(-.045, .034, .40), (-.02, .024, .33), (.0, .0165, .26), (.045, .0150, .065), (.046, .0185, .055), (.062, .0185, .006)], BOT[c], 12); pool(m, (.020, .052, .020), K["NECK"] + c, cyl=True)
for i in range(9): r_ = float(rr.uniform(.030, .062)); pool(shard(sub(VASE, .2, .35, .8, .75), r_, .012, int(rr.integers(3, 6)), rr), (r_ * .7, .010, r_ * .7), K["SH_GLAZE"])
for i in range(11): r_ = float(rr.uniform(.030, .070)); pool(shard(S["TERRA"], r_, .014, int(rr.integers(3, 6)), rr), (r_ * .7, .011, r_ * .7), K["SH_TERRA"])
for i in range(11): L_ = float(rr.uniform(.10, .26)); pool(Mesh().box(float(rr.uniform(.02, .05)), .014, L_, sub(TABLE, .1, .22, .5, .38)), (.018, .010, L_ / 2), K["SH_WOOD"])
print(f"Scene: {len(ecs_entities)} entities, {len(w_pos)} verts, {len(w_faces)} tris"); assert len(ecs_entities) <= 256 - 28   # the script spawns 28 more: 2 grenades, 3 blasts, 5 bullets, 12 casings, 6 slugs
# two hand grenades, parked until thrown
for i in range(2):
    m = Mesh().lathe([(-.045, .012, .98), (-.040, .024, .92), (-.018, .033, .7), (.010, .033, .45), (.028, .024, .25), (.034, .013, .18), (.048, .012, .05)], sub(OLIVE, .32, .45, .66, .95), 14); m.box(.010, .052, .012, S["GRATE"], at=(.024, .022, 0), rot=rz(-.35)); m.box(.020, .008, .014, S["GRATE"], at=(.006, .052, 0)); pool(m, (.033, .045, .033), K["GRENADE"], 0, cyl=True)
# blast fronts: a position plus state in range_game.lua's blast system, no mesh
for i in range(3): ecs_entities.append((COMP_TRANSFORM | COL_GHOST | COL_DEBRIS | (K["BLAST"] << 10), 3, n_vm_verts + len(w_pos), 0, (0, -9, -9 - i), 0.0, 0.0, (.01, .01, .01), 0.0, (0, 0, 0, 1), (0.0, 0.0, 0.0, 0.0)))
# ammunition as entities: bullets in flight (kinematic, swept by the projectile system in range_game.lua), spent brass and flattened slugs (rigid bodies)
SC = 1.5                                                  # a touch over life size so that they still read at 720p
for i in range(5): m = Mesh().lathe([(-.0078, .0045, .9), (.0010, .0045, .5), (.0050, .0034, .3), (.0078, .0010, .1)], S["BRASS"], 8); pool(m, (.0045, .0078, .0045), K["BULLET"], COL_DEBRIS | COL_GHOST, cyl=True)
for i in range(12):
    m = Mesh().lathe([(y * SC, r * SC, v) for y, r, v in ((-.0096, .0043, .95), (-.0095, .0050, .92), (-.0083, .0050, .88), (-.0081, .0042, .85), (-.0070, .0042, .82), (-.0066, .0049, .78), (.0096, .0048, .05), (.0096, .0041, .04))], S["BRASS"], 12, cap=S["DARK"], capb=S["BRASS"]); pool(m, (.0050 * SC, .0096 * SC, .0050 * SC), K["CASING"], cyl=True)
for i in range(6): m = Mesh().lathe([(-.0022, .0062, .9), (-.0008, .0078, .6), (.0012, .0070, .3), (.0030, .0030, .1)], S["RUST"] if i % 2 else S["BRASS"], 9); pool(m, (.0072, .0026, .0072), K["SLUG"], cyl=True)
# light probe for reflections and glass
vt_pack.add_probe(OUT_VT, env_probe.bake(w_pos, w_uv, [(a - n_vm_verts, b_ - n_vm_verts, c - n_vm_verts) for _, a, b_, c in w_faces], ALB1, ORM1, os.path.join(ROOT, "scripts/range_game.lua")))
# ==============================================================================
# 5) Write OBJ, NSKL, and NECS Outputs!
# ==============================================================================
all_pos = vm_pos + w_pos
all_uv  = vm_uv  + w_uv
all_faces = vm_faces + w_faces
with open(OUT_OBJ, "w") as f:
    f.write(f"# P320 Tactical Pistol ({n_vm_verts} verts) + interactive shooting range\n")
    for x, y, z in all_pos:
        f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
    for u, v in all_uv:
        f.write(f"vt {u:.5f} {v:.5f}\n")
    cur_o = -1
    for oid, a, b, c in all_faces:
        if oid != cur_o:
            f.write(f"o part_{oid}\n")
            cur_o = oid
        f.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
print(f"Wrote {OUT_OBJ}: {len(all_pos)} total verts ({n_vm_verts} viewmodel + {len(w_pos)} world), {len(all_faces)} tris")

all_skin = vm_skin + [(0,0,0,0, 255,0,0,0)] * len(w_pos)
with open(OUT_SKL, "wb") as f:
    f.write(struct.pack("<8I", 0x4E534B4C, n_joints, len(all_frames), len(all_pos), len(clip_meta), n_vm_verts, 0, 0))
    for st, nf, fps, flg in clip_meta:
        f.write(struct.pack("<IIfI", st, nf, fps, flg))
    for sk in all_skin:
        f.write(struct.pack("<8B", *sk))
    for fm in all_frames:
        for m in fm:
            f.write(struct.pack("<12f", *m[:12]))
print(f"Wrote {OUT_SKL}: {os.path.getsize(OUT_SKL)} B ({n_joints} joints, {len(all_frames)} frames)")

n_dyn = sum(1 for e in ecs_entities if e[1] != 0)
with open(OUT_ECS, "wb") as f:
    f.write(struct.pack("<4I2f2I", 0x5343454E, len(ecs_entities), n_dyn, 0, -9.81, GY, 1, 0))   # word 6 = 1: records carry a material
    for cmask, bflags, v_start, v_count, (cx, cy, cz), inv_m, rest, (hx, hy, hz), shape, quat_, mat_ in ecs_entities:
        f.write(struct.pack(
            "<4I 4f 4f 4f 4f 4f 4f",
            cmask, bflags, v_start, v_count,
            cx, cy, cz, 1.0,
            *quat_,
            0.0, 0.0, 0.0, inv_m,
            0.0, 0.0, 0.0, rest,
            hx, hy, hz, shape,
            *mat_,
        ))
cloth_assets.append(OUT_ECS, cloth_assets.chunk(os.path.join(ROOT, "assets/raw/nedo-2026-12-08.bin"), BANNERS))
decal_assets.append(OUT_ECS)
print(f"Wrote {OUT_ECS}: {os.path.getsize(OUT_ECS)} B ({len(ecs_entities)} ECS entities: {n_dyn} dynamic, {len(ecs_entities)-n_dyn} static)")
