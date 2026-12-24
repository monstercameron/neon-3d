#!/usr/bin/env python3
"""
Build High-Res Realistic Tactical Shoothouse / Gun Range + P320 Viewmodel + Glass Bottles & Shootable Junk:
  - assets/pistol_fps.obj     (31,373 P320/arms viewmodel verts + enclosed realistic gun range & 3D lathe junk!)
  - assets/pistol.skl         ("NSKL": 79 active joints, 5 clips: 0=Idle, 1=Walk, 2=Run, 3=Fire, 4=Reload)
  - assets/pistol_albedo.ppm  (2048x2048 HD PBR atlas: 1:1 native P320 top half + 2.1M texels shoothouse PBR!)
  - assets/pistol_orm.ppm     (2048x2048 physically-tuned AO / Roughness / Metalness)
  - assets/pistol_normal.ppm  (2048x2048 high-contrast multi-scale Sobel + micro-relief tangent normal map)
  - assets/pistol_range.ecs   ("NECS": ~110 static + dynamic Jolt rigid bodies: bottles, propane, drums, targets!)

Use `--preview-only` to generate atlas preview PNGs in /tmp without touching assets/pistol_*.
"""
import json, math, os, struct, subprocess, sys
import numpy as np

ROOT = "/home/cam/Desktop/neon-3d"
GLB_PATH = os.path.join(ROOT, "assets/raw/pistol.glb")

PREVIEW_ONLY = "--preview-only" in sys.argv
STAGING_ONLY = "--staging" in sys.argv
OUT_DIR  = "/tmp/shoothouse_v2" if (PREVIEW_ONLY or STAGING_ONLY) else os.path.join(ROOT, "assets")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_OBJ  = os.path.join(OUT_DIR, "pistol_fps.obj")
OUT_SKL  = os.path.join(OUT_DIR, "pistol.skl")
OUT_ALB  = os.path.join(OUT_DIR, "pistol_albedo.ppm")
OUT_ORM  = os.path.join(OUT_DIR, "pistol_orm.ppm")
OUT_NRM  = os.path.join(OUT_DIR, "pistol_normal.ppm")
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
# 1) Build 2048x2048 High-Res PBR Atlas (1:1 Native P320 Top + 2.1M Shoothouse!)
# ==============================================================================
ATLAS_SZ = 2048
alb_atlas = np.zeros((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)
orm_atlas = np.zeros((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)
# Explicit height-bump layer accumulated during material synthesis for ultra-crisp TBN normals!
hgt_atlas = np.zeros((ATLAS_SZ, ATLAS_SZ), dtype=np.float32)

# Exact 1:1 / 1:2 native aspect-ratio packing for the 7 SIG P320 + Arms viewmodel textures:
# (ox, oy, w, h, ao_base, rgh_base, met_base, gamma)
VM_LAYOUT = [
    (   0,   0, 512,  512, 228,  48, 232, 1.15), # 0: blued machined steel magazine (1:1)
    ( 512,   0, 512,  512, 232, 176,  18, 1.20), # 1: stippled dark-FDE tactical polymer frame (1:1)
    (1024,   0, 512,  512, 236,  38, 240, 1.15), # 2: DLC brushed gunmetal steel slide (1:1)
    (1024, 512, 256,  256, 255,  12, 180, 1.00), # 3: glowing green tritium 3-dot night sights (1:1)
    (1536,   0, 512, 1024, 238, 162,   0, 1.18), # 4: realistic forearm skin (1:2 native!)
    ( 512, 512, 512,  512, 230, 218,   0, 1.22), # 5: combat camo sleeve fabric (1:1)
    (   0, 512, 512,  512, 230, 152,  28, 1.22), # 6: Oakley hard-knuckle leather/carbon gloves (1:1)
]

def read_ppm_rgb_np(path, w, h):
    raw = open(path, "rb").read()
    i = 0; n = 0
    while n < 3:
        if raw[i] == 10: n += 1
        i += 1
    return np.frombuffer(raw[i:], dtype=np.uint8).reshape((h, w, 3))

for ii, (ox, oy, cw, ch, ao_b, rgh_b, met_b, gam) in enumerate(VM_LAYOUT):
    im = g["images"][ii]
    bv = g["bufferViews"][im["bufferView"]]
    off = bv.get("byteOffset", 0)
    png_p = f"/tmp/pistol_tex_{ii}.png"
    ppm_p = f"/tmp/pistol_tex_{ii}_{cw}x{ch}.ppm"
    open(png_p, "wb").write(bin_data[off : off + bv["byteLength"]])
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", png_p, "-vf", f"scale={cw}:{ch}:flags=lanczos", ppm_p], check=True)
    px = read_ppm_rgb_np(ppm_p, cw, ch).astype(np.float32)
    if gam != 1.0:
        px = np.clip(((px / 255.0) ** gam) * 255.0, 0.0, 255.0)
    lum = (0.299 * px[..., 0] + 0.587 * px[..., 1] + 0.114 * px[..., 2]) / 255.0

    ao  = np.clip(ao_b - (1.0 - lum) * 52.0, 118.0, 255.0)
    rgh = np.full((ch, cw), float(rgh_b), dtype=np.float32)
    met = np.full((ch, cw), float(met_b), dtype=np.float32)

    if ii == 3:  # Glowing green tritium 3-dot night sights (triggers HDR Emissive + Kawase Bloom!)
        dot = lum > 0.35
        px[dot, 0] = 165.0; px[dot, 1] = 255.0; px[dot, 2] = 192.0
        ao[dot] = 255.0; rgh[dot] = 10.0; met[dot] = 160.0
    elif ii == 2:  # DLC gunmetal slide: worn bright edges gleam!
        rgh = np.clip(rgh_b + (0.42 - lum) * 78.0, 22.0, 108.0)
    elif ii == 6:  # Oakley gloves: dark carbon knuckle armor glossier, suede palm matte!
        rgh = np.clip(rgh_b - (lum - 0.25) * 48.0, 56.0, 212.0)
        knuckle = lum < 0.16
        met[knuckle] = 105.0
        rgh[knuckle] = 62.0

    met = np.where(met.astype(np.uint8) == 118, 120.0, met)
    alb_atlas[oy:oy+ch, ox:ox+cw] = px.astype(np.uint8)
    orm_atlas[oy:oy+ch, ox:ox+cw, 0] = ao.astype(np.uint8)
    orm_atlas[oy:oy+ch, ox:ox+cw, 1] = rgh.astype(np.uint8)
    orm_atlas[oy:oy+ch, ox:ox+cw, 2] = met.astype(np.uint8)
    hgt_atlas[oy:oy+ch, ox:ox+cw] = lum

# --- Procedural PBR Noise Generators ---
def value_noise_2d(h, w, freqs, seed=1337):
    """Tileable multi-octave smooth value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for f, amp in freqs:
        if isinstance(f, tuple):
            fy_s, fx_s = f
        else:
            fy_s = fx_s = f
        gh, gw = max(2, h // fy_s), max(2, w // fx_s)
        g0 = rng.random((gh, gw), dtype=np.float32)
        ys = np.arange(h, dtype=np.float32) * (gh / h)
        xs = np.arange(w, dtype=np.float32) * (gw / w)
        y0 = np.floor(ys).astype(np.int32) % gh
        x0 = np.floor(xs).astype(np.int32) % gw
        y1 = (y0 + 1) % gh
        x1 = (x0 + 1) % gw
        fy = (ys - np.floor(ys))[:, None]
        fx = (xs - np.floor(xs))[None, :]
        fy = fy * fy * (3.0 - 2.0 * fy)
        fx = fx * fx * (3.0 - 2.0 * fx)
        v00 = g0[y0[:, None], x0[None, :]]
        v10 = g0[y0[:, None], x1[None, :]]
        v01 = g0[y1[:, None], x0[None, :]]
        v11 = g0[y1[:, None], x1[None, :]]
        n = (v00*(1-fx) + v10*fx)*(1-fy) + (v01*(1-fx) + v11*fx)*fy
        acc += n * amp
        wsum += amp
    return acc / wsum

def put_tile(ox, oy, alb, orm, hgt=None):
    h, w = alb.shape[:2]
    orm_u8 = np.clip(orm, 0, 255).astype(np.uint8)
    orm_u8[..., 2] = np.where(orm_u8[..., 2] == 118, 120, orm_u8[..., 2])
    alb_atlas[oy:oy+h, ox:ox+w] = np.clip(alb, 0, 255).astype(np.uint8)
    orm_atlas[oy:oy+h, ox:ox+w] = orm_u8
    if hgt is None:
        hgt = (0.299*alb[...,0] + 0.587*alb[...,1] + 0.114*alb[...,2]) / 255.0
    hgt_atlas[oy:oy+h, ox:ox+w] = hgt

# ==============================================================================
# TILE 1 (0, 1024, 512x512): Weathered Gun Range Concrete Floor + Spent Brass!
# ==============================================================================
nc = value_noise_2d(512, 512, [(64, 0.34), (24, 0.26), (8, 0.22), (3, 0.18)], seed=42)
nc_stain = value_noise_2d(512, 512, [(128, 0.65), (32, 0.35)], seed=43)
yy, xx = np.mgrid[0:512, 0:512]
seam = np.ones((512, 512), dtype=np.float32)
seam_mask = (yy < 3) | (yy > 508) | (xx < 3) | (xx > 508) | ((yy >= 254) & (yy <= 257)) | ((xx >= 254) & (xx <= 257))
seam[seam_mask] = 0.50
# Subtle soot & rubber traffic smudges
oil_mask = np.clip((nc_stain - 0.58) * 2.4, 0.0, 0.36)
base_c = (78.0 + nc * 48.0) * seam * (1.0 - oil_mask)
# Subtle concrete surface variation (no repeating lane stripe on every 2m tile!)
fl_alb = np.stack([base_c * 1.01, base_c * 0.99, base_c * 0.96], axis=-1)
fl_ao  = np.clip(228.0 * seam - (1.0 - nc) * 36.0 - oil_mask * 35.0, 82, 255)
# Slightly polished traffic sheen where oil/wear sits so overhead HDR lights glint realistically!
fl_rgh = np.clip(182.0 + (1.0 - nc) * 46.0 - oil_mask * 55.0, 128, 240)
fl_met = np.full((512, 512), 6.0, dtype=np.float32)
fl_hgt = (nc * 0.65 + 0.35) * seam
# Scattered glinting metallic 9mm spent brass casings!
rng_b = np.random.default_rng(909)
for _ in range(36):
    bx0 = rng_b.integers(40, 495); by0 = rng_b.integers(20, 495)
    ang = rng_b.uniform(0, math.pi)
    ca, sa = math.cos(ang), math.sin(ang)
    ly = yy[max(0,by0-8):min(512,by0+9), max(0,bx0-8):min(512,bx0+9)] - by0
    lx = xx[max(0,by0-8):min(512,by0+9), max(0,bx0-8):min(512,bx0+9)] - bx0
    u_c = lx * ca + ly * sa
    v_c = -lx * sa + ly * ca
    brass = (np.abs(u_c) <= 4.2) & (np.abs(v_c) <= 1.7)
    sl_y = slice(max(0,by0-8), min(512,by0+9))
    sl_x = slice(max(0,bx0-8), min(512,bx0+9))
    fl_alb[sl_y, sl_x][brass] = np.array([216.0, 178.0, 84.0])
    fl_rgh[sl_y, sl_x][brass] = 38.0
    fl_met[sl_y, sl_x][brass] = 236.0
    fl_hgt[sl_y, sl_x][brass] = 1.25
put_tile(0, 1024, fl_alb, np.stack([fl_ao, fl_rgh, fl_met], axis=-1), fl_hgt)

# ==============================================================================
# TILE 2 (512, 1024, 512x512): Ballistic Shoothouse Wall + Acoustic Baffles + Pockmarks
# ==============================================================================
nw = value_noise_2d(512, 512, [(64, 0.36), (16, 0.30), (6, 0.22), (2, 0.12)], seed=108)
w_seam = np.ones((512, 512), dtype=np.float32)
w_seam[(yy % 128 < 3) | (xx % 256 < 3)] = 0.56
# Tie-rod dimples
for ty in (64, 192, 320):
    for tx in (64, 192, 320, 448):
        d2 = (xx - tx)**2 + (yy - ty)**2
        w_seam[d2 < 30] *= 0.55
wc = (84.0 + nw * 42.0) * w_seam
w_alb = np.stack([wc * 0.97, wc * 0.98, wc * 1.01], axis=-1)
w_ao  = np.clip(226.0 * w_seam - (1.0 - nw) * 32.0, 90, 255)
w_rgh = np.clip(188.0 + (1.0 - nw) * 44.0, 150, 240)
w_met = np.full((512, 512), 8.0, dtype=np.float32)
w_hgt = (nw * 0.55 + 0.45) * w_seam
# Upper dark steel acoustic baffle ribs (y=0..112)
baffle = (yy < 112)
rib_g = np.sin(xx * (2.0 * math.pi / 24.0)) * 0.5 + 0.5
w_alb[baffle] = np.stack([34.0 + rib_g[baffle]*22 + nw[baffle]*10,
                          38.0 + rib_g[baffle]*22 + nw[baffle]*10,
                          42.0 + rib_g[baffle]*24 + nw[baffle]*10], axis=-1)
w_rgh[baffle] = 108.0 + (1.0 - rib_g[baffle]) * 48.0
w_met[baffle] = 182.0
w_hgt[baffle] = 0.35 + rib_g[baffle] * 0.65
# Lower dark rubberized ballistic wainscot (y=404..511)
wain = yy >= 404
w_alb[wain] = np.stack([34.0 + nw[wain]*16, 36.0 + nw[wain]*16, 38.0 + nw[wain]*16], axis=-1)
w_rgh[wain] = 196.0
# Worn tactical caution stripe (y=382..403) — 32px period divides 512 evenly (16 exact cycles -> 100% seamless tiling!)
cs_band = (yy >= 382) & (yy < 404)
diag = ((xx + yy) // 32) % 2 == 0
yel = cs_band & diag
blk = cs_band & (~diag)
w_alb[yel] = np.stack([198.0 + nw[yel]*26, 146.0 + nw[yel]*20, 24.0 + nw[yel]*10], axis=-1)
w_alb[blk] = np.stack([26.0 + nw[blk]*14, 28.0 + nw[blk]*14, 30.0 + nw[blk]*14], axis=-1)
w_rgh[cs_band] = 136.0
# Realistic organic concrete bullet spall chips in mid-wall!
rng_p = np.random.default_rng(771)
for _ in range(28):
    px0 = rng_p.integers(24, 488); py0 = rng_p.integers(135, 365)
    dxp = xx - px0; dyp = yy - py0
    ang_p = np.arctan2(dyp, dxp)
    jag = 1.0 + 0.35 * np.sin(ang_p * 5.0 + px0) + 0.22 * np.cos(ang_p * 3.0 - py0)
    rr2 = (dxp*dxp + dyp*dyp) / (jag * jag)
    crater = rr2 < 12
    rim = (rr2 >= 12) & (rr2 < 32)
    w_alb[crater] *= 0.32
    w_alb[rim] = np.clip(w_alb[rim] * 1.28, 0, 255)
    w_hgt[crater] = 0.04
    w_hgt[rim] = 0.92
put_tile(512, 1024, w_alb, np.stack([w_ao, w_rgh, w_met], axis=-1), w_hgt)

# ==============================================================================
# TILE 3 (1024, 1024, 512x512): High-Res Anisotropic Weathered Timber Planks!
# ==============================================================================
grain_l = value_noise_2d(512, 512, [((8, 128), 0.45), ((4, 48), 0.32), ((2, 16), 0.23)], seed=311)
grain_w = value_noise_2d(512, 512, [(64, 0.6), (24, 0.4)], seed=312)
# Warp annual growth rings organically around wood knots!
knot_warp = np.zeros((512, 512), dtype=np.float32)
knot_dark = np.ones((512, 512), dtype=np.float32)
for kx, ky, kr in ((110, 32, 13), (360, 96, 15), (210, 224, 12), (420, 352, 14), (90, 480, 13)):
    d2 = ((xx - kx)*0.48)**2 + (yy - ky)**2
    knot_warp += 14.0 * np.exp(-d2 / (kr*kr*2.8))
    knot_dark *= (1.0 - 0.52 * np.exp(-d2 / (kr*kr*0.65)))
rings = 0.5 + 0.5 * np.sin((yy * 0.28 + grain_w * 9.5 + grain_l * 4.2 + knot_warp))
plank_id = yy // 64
plank_rng = np.array([0.86, 1.03, 0.92, 1.07, 0.89, 1.01, 0.95, 1.05], dtype=np.float32)
p_tint = plank_rng[plank_id]
p_gap = ((yy % 64) < 3) | ((yy % 64) > 61)
v_joint = ((plank_id % 2 == 0) & (np.abs(xx - 256) < 2)) | ((plank_id % 2 == 1) & ((xx < 2) | (xx > 509)))
wood_v = (0.56 + 0.28 * rings + 0.16 * grain_l) * p_tint * knot_dark
wd_alb = np.stack([wood_v * 140.0, wood_v * 102.0, wood_v * 68.0], axis=-1)
wd_hgt = (0.38 + 0.36 * rings + 0.26 * grain_l) * (0.55 + 0.45 * knot_dark)
# Countersunk steel nails/screws near plank ends
for p_i in range(8):
    ny0 = p_i * 64 + 14; ny1 = p_i * 64 + 50
    nx_list = (18, 240, 272, 494) if p_i % 2 == 0 else (18, 494)
    for nx0 in nx_list:
        for ny_c in (ny0, ny1):
            d2 = (xx - nx0)**2 + (yy - ny_c)**2
            nail = d2 < 9
            wd_alb[nail] = np.array([68.0, 70.0, 74.0])
            wd_hgt[nail] = 0.15
wd_alb[p_gap | v_joint] *= 0.30
wd_hgt[p_gap | v_joint] = 0.04
wd_ao  = np.where(p_gap | v_joint, 85.0, np.clip(222.0 - (1.0 - rings) * 32.0, 120, 255))
wd_rgh = np.clip(174.0 + (1.0 - grain_l) * 48.0, 135, 232)
wd_met = np.full((512, 512), 4.0, dtype=np.float32)
put_tile(1024, 1024, wd_alb, np.stack([wd_ao, wd_rgh, wd_met], axis=-1), wd_hgt)

# ==============================================================================
# TILE 4 (1536, 1024, 512x512 -> 4x 256x256): Tires, Sandbags, Cinderblock, Steel+HDR LED!
# ==============================================================================
y2, x2 = np.mgrid[0:256, 0:256]

# 4A (1536, 1024, 256x256): Vulcanized Rubber Tire Berm Bullet Trap
ntire = value_noise_2d(256, 256, [(16, 0.5), (4, 0.5)], seed=401)
chev = np.sin((y2 * 0.24 + np.abs((x2 % 64) - 32) * 0.22))
lug = (chev > -0.15) & ((x2 % 64) > 3) & ((x2 % 64) < 60)
tr_base = np.where(lug, 30.0 + ntire * 16.0, 48.0 + ntire * 22.0) # dusty range dirt in grooves!
tr_alb = np.stack([tr_base * 1.05, tr_base * 0.99, tr_base * 0.92], axis=-1)
tr_ao  = np.where(lug, 224.0, 115.0)
tr_rgh = np.where(lug, 168.0 + ntire * 32.0, 232.0)
tr_met = np.full((256, 256), 4.0, dtype=np.float32)
tr_hgt = np.where(lug, 0.85 + ntire * 0.15, 0.15 + ntire * 0.10)
put_tile(1536, 1024, tr_alb, np.stack([tr_ao, tr_rgh, tr_met], axis=-1), tr_hgt)

# 4B (1792, 1024, 256x256): Stacked Woven Burlap Sandbags
nbur = value_noise_2d(256, 256, [(32, 0.45), (8, 0.35), (2, 0.20)], seed=402)
bag_row = y2 // 64
bx_sh = (x2 + (bag_row % 2) * 64) % 128
by_loc = (y2 % 64) / 64.0
bx_loc = bx_sh / 128.0
bulge = np.sin(bx_loc * math.pi) ** 0.55 * np.sin(by_loc * math.pi) ** 0.55
weave = 0.5 + 0.25 * np.sin(x2 * 1.55) + 0.25 * np.sin(y2 * 1.55)
sb_v = (0.48 + 0.44 * bulge) * (0.85 + 0.15 * weave) * (0.86 + 0.28 * nbur)
sb_alb = np.stack([sb_v * 158.0, sb_v * 142.0, sb_v * 108.0], axis=-1)
sb_ao  = np.clip(95.0 + bulge * 155.0, 80, 255)
sb_rgh = np.clip(218.0 + (1.0 - weave) * 28.0, 195, 248)
sb_met = np.zeros((256, 256), dtype=np.float32)
sb_hgt = bulge * 0.80 + weave * 0.20
put_tile(1792, 1024, sb_alb, np.stack([sb_ao, sb_rgh, sb_met], axis=-1), sb_hgt)

# 4C (1536, 1280, 256x256): Concrete Cinderblock & Tactical Cover Barrier
ncb = value_noise_2d(256, 256, [(32, 0.38), (12, 0.32), (4, 0.18), (2, 0.12)], seed=403)
cb_row = y2 // 64
cb_bx  = (x2 + (cb_row % 2) * 64) % 128
mortar = ((y2 % 64) < 4) | (cb_bx < 4)
cb_v = np.where(mortar, 52.0 + ncb * 16.0, 96.0 + ncb * 44.0)
cb_alb = np.stack([cb_v * 0.99, cb_v * 0.99, cb_v * 1.01], axis=-1)
cb_ao  = np.where(mortar, 105.0, np.clip(226.0 - (1.0 - ncb) * 38.0, 120, 255))
cb_rgh = np.clip(202.0 + (1.0 - ncb) * 40.0, 170, 245)
cb_met = np.full((256, 256), 6.0, dtype=np.float32)
cb_hgt = np.where(mortar, 0.12, 0.65 + ncb * 0.35)
# Sleek tactical hazard trim along top edge (y=8..26) for cover barriers
c_band = (y2 >= 8) & (y2 <= 26)
c_diag = ((x2 + y2) // 16) % 2 == 0
cb_alb[c_band & c_diag]  = np.array([204.0, 152.0, 26.0])
cb_alb[c_band & ~c_diag] = np.array([28.0, 30.0, 32.0])
cb_rgh[c_band] = 132.0
put_tile(1536, 1280, cb_alb, np.stack([cb_ao, cb_rgh, cb_met], axis=-1), cb_hgt)

# 4D (1792, 1280, 256x256): Left=Riveted Structural Steel I-Beam | Right=BLAZING HDR OVERHEAD LED STRIP!
nst = value_noise_2d(256, 256, [(24, 0.45), (6, 0.35), (2, 0.20)], seed=404)
st_alb = np.stack([52.0 + nst * 24.0, 56.0 + nst * 24.0, 62.0 + nst * 26.0], axis=-1)
st_ao  = np.clip(218.0 - (1.0 - nst) * 32.0, 120, 255)
st_rgh = np.clip(104.0 + (1.0 - nst) * 48.0, 74, 168)
st_met = np.full((256, 256), 116.0, dtype=np.float32)
st_hgt = 0.50 + nst * 0.25
# Rivets on left half (x=0..127)
for ry in range(16, 256, 32):
    for rx in (14, 112):
        d2 = (x2 - rx)**2 + (y2 - ry)**2
        st_hgt[d2 < 16] = 0.95
        st_alb[d2 < 16] *= 1.18
# Right half (x=128..255): Industrial LED/Fluorescent Bay Light Tube!
# Outer dark housing frame (16px border), blazing warm-white HDR diffuser core (triggers +3.2x HDR Emissive!)
led_core = (x2 >= 144) & (x2 <= 239) & (y2 >= 16) & (y2 <= 239)
led_frame = (x2 >= 128) & (~led_core)
st_alb[led_frame] = np.array([34.0, 38.0, 42.0])
st_rgh[led_frame] = 90.0; st_met[led_frame] = 210.0
# Slight warm fluorescent tube gradient across width
tube_g = 1.0 - 0.05 * ((x2 - 192.0) / 48.0) ** 2
st_alb[led_core, 0] = np.clip(255.0 * tube_g[led_core], 240, 255)
st_alb[led_core, 1] = np.clip(248.0 * tube_g[led_core], 232, 255)
st_alb[led_core, 2] = np.clip(226.0 * tube_g[led_core], 210, 250)
st_ao[led_core]  = 255.0
st_rgh[led_core] = 10.0   # < 0.18 AND R+G+B > 2.0 -> triggers +3.2x HDR EMISSIVE + KAWASE BLOOM!
st_met[led_core] = 16.0
st_hgt[led_core] = 0.88
put_tile(1792, 1280, st_alb, np.stack([st_ao, st_rgh, st_met], axis=-1), st_hgt)

# ==============================================================================
# TILE 5 (0, 1536, 512x512): High-Res Tactical IPSC Silhouette & Bullseye Target!
# ==============================================================================
ntg = value_noise_2d(512, 512, [(24, 0.5), (6, 0.5)], seed=501)
tg_alb = np.stack([38.0 + ntg*16, 42.0 + ntg*16, 48.0 + ntg*16], axis=-1) # dark steel backing
tg_ao  = np.full((512, 512), 224.0, dtype=np.float32)
tg_rgh = np.full((512, 512), 78.0, dtype=np.float32)
tg_met = np.full((512, 512), 210.0, dtype=np.float32)
tg_hgt = 0.35 + ntg * 0.10
paper = (xx >= 24) & (xx <= 487) & (yy >= 20) & (yy <= 491)
tg_alb[paper] = np.stack([224.0 + ntg[paper]*14, 218.0 + ntg[paper]*14, 204.0 + ntg[paper]*14], axis=-1)
tg_rgh[paper] = 212.0; tg_met[paper] = 4.0; tg_hgt[paper] = 0.65 + ntg[paper]*0.08
# Dark torso silhouette outline + head box!
head = paper & (xx >= 198) & (xx <= 314) & (yy >= 44) & (yy <= 126)
torso = paper & (xx >= 88) & (xx <= 424) & (yy >= 134) & (yy <= 466)
sil = head | torso
tg_alb[sil] = np.stack([34.0 + ntg[sil]*12, 36.0 + ntg[sil]*12, 42.0 + ntg[sil]*12], axis=-1)
# Concentric razor-sharp bullseye rings on chest (256, 268)
dx = (xx - 256.0) / 138.0
dy = (yy - 268.0) / 152.0
rr = np.sqrt(dx*dx + dy*dy)
r_white = torso & (rr < 0.72) & (rr >= 0.44)
r_bull  = torso & (rr < 0.20)
r_lines = torso & ((np.abs(rr - 0.92) < 0.014) | (np.abs(rr - 0.72) < 0.014) | (np.abs(rr - 0.44) < 0.014) | (np.abs(rr - 0.20) < 0.014))
tg_alb[r_white] = np.array([218.0, 214.0, 202.0])
tg_alb[r_bull]  = np.array([218.0, 32.0, 26.0])
tg_rgh[r_bull]  = 145.0
tg_alb[r_lines] = np.array([205.0, 202.0, 194.0])
# Head A-zone red box
head_a = head & (xx >= 224) & (xx <= 288) & (yy >= 64) & (yy <= 106)
tg_alb[head_a] = np.array([196.0, 36.0, 30.0])
# Crosshair ticks
tick = torso & (rr < 0.90) & (((np.abs(xx - 256) <= 1) & (rr > 0.07)) | ((np.abs(yy - 268) <= 1) & (rr > 0.07)))
tg_alb[tick] = np.array([210.0, 208.0, 200.0])
# Realistic 9mm paper bullet perforations clustered near center mass!
for hx0, hy0 in ((244, 258), (268, 276), (252, 286), (274, 248), (235, 294), (256, 84)):
    d2 = (xx - hx0)**2 + (yy - hy0)**2
    tg_alb[d2 < 18] = np.array([14.0, 14.0, 16.0])
    tg_hgt[d2 < 18] = 0.05
put_tile(0, 1536, tg_alb, np.stack([tg_ao, tg_rgh, tg_met], axis=-1), tg_hgt)

# ==============================================================================
# TILE 6 (512, 1536, 512x512 -> 4x 256x256): 4 PHOTOREALISTIC GLASS BOTTLES!
# ==============================================================================
def make_glass_bottle_tile(glass_rgb, foil_rgb, lbl_bg, lbl_accent, seed):
    ng = value_noise_2d(256, 256, [(32, 0.5), (8, 0.5)], seed=seed)
    # Subtle internal caustic depth gradient + vertical glass highlight sheen
    sheen = 0.78 + 0.32 * np.sin(x2 * (2.0 * math.pi / 128.0) + ng * 0.6)
    g_alb = np.stack([
        glass_rgb[0] * sheen * (0.90 + 0.20 * ng),
        glass_rgb[1] * sheen * (0.90 + 0.20 * ng),
        glass_rgb[2] * sheen * (0.90 + 0.20 * ng),
    ], axis=-1)
    g_ao  = np.full((256, 256), 246.0, dtype=np.float32)
    g_rgh = np.full((256, 256), 11.0, dtype=np.float32)   # mirror-gloss specular glass!
    g_met = np.full((256, 256), 126.0, dtype=np.float32)  # strong Fresnel HDRI glass reflection!
    g_hgt = 0.60 + 0.04 * ng
    # Metallic bottle cap / foil neck wrap (y=0..56)
    cap = y2 < 18
    foil = (y2 >= 18) & (y2 < 58)
    g_alb[cap]  = np.array(foil_rgb) * 1.05
    g_rgh[cap]  = 34.0; g_met[cap] = 235.0; g_hgt[cap] = 0.85
    g_alb[foil] = np.array(foil_rgb) * 0.88
    g_rgh[foil] = 48.0; g_met[foil] = 215.0; g_hgt[foil] = 0.72
    # Paper wrap-around bottle label w/ vintage emblem crest & typography lines (y=130..218)
    lbl = (y2 >= 130) & (y2 <= 218) & (x2 >= 20) & (x2 <= 236)
    lbl_bdr = lbl & ((y2 <= 135) | (y2 >= 213) | (x2 <= 25) | (x2 >= 231))
    lbl_in  = lbl & ((y2 == 139) | (y2 == 209))
    lbl_crest = lbl & (((x2 - 128)**2 + (y2 - 166)**2) < 22*22)
    lbl_core  = lbl & (((x2 - 128)**2 + (y2 - 166)**2) < 13*13)
    lbl_txt   = lbl & (y2 >= 194) & (y2 <= 202) & (x2 >= 56) & (x2 <= 200) & (((x2 // 4) % 3) != 0)
    lbl_neck  = (y2 >= 72) & (y2 <= 94) & (x2 >= 76) & (x2 <= 180)
    g_alb[lbl]       = np.array(lbl_bg) * (0.94 + 0.10 * ng[lbl, None])
    g_alb[lbl_bdr]   = np.array(lbl_accent)
    g_alb[lbl_in]    = np.array(foil_rgb) * 0.85
    g_alb[lbl_crest] = np.array(lbl_accent)
    g_alb[lbl_core]  = np.array(foil_rgb)
    g_alb[lbl_txt]   = np.array([34.0, 32.0, 30.0])
    g_alb[lbl_neck]  = np.array(lbl_accent)
    g_rgh[lbl | lbl_neck] = 178.0; g_met[lbl | lbl_neck] = 4.0; g_hgt[lbl | lbl_neck] = 0.74
    # Thick embossed glass punt at bottom (y > 238)
    punt = y2 > 238
    g_alb[punt] *= 0.65; g_hgt[punt] = 0.78
    return g_alb, np.stack([g_ao, g_rgh, g_met], axis=-1), g_hgt

put_tile(512, 1536, *make_glass_bottle_tile((152, 74, 18),  (212, 172, 68),  (234, 224, 198), (156, 32, 24), 601)) # Amber Beer
put_tile(768, 1536, *make_glass_bottle_tile((24, 114, 48),  (198, 168, 62),  (238, 234, 220), (36, 82, 42),  602)) # Emerald Wine
put_tile(512, 1792, *make_glass_bottle_tile((162, 214, 222),(210, 214, 220), (242, 242, 244), (206, 28, 28), 603)) # Clear Soda
put_tile(768, 1792, *make_glass_bottle_tile((26, 68, 178),  (198, 206, 218), (234, 238, 246), (22, 48, 112), 604)) # Cobalt Bottle

# ==============================================================================
# BONUS TOP-HALF TACTICAL RANGE SIGNAGE (1280, 512, 256x256): "LIVE FIRE / RANGE" Metal Plaque!
# ==============================================================================
nsg = value_noise_2d(256, 256, [(16, 0.5), (4, 0.5)], seed=911)
sg_alb = np.stack([224.0 + nsg*18, 174.0 + nsg*16, 28.0 + nsg*10], axis=-1) # industrial safety yellow metal
sg_ao  = np.full((256, 256), 232.0, dtype=np.float32)
sg_rgh = np.clip(64.0 + nsg * 42.0, 40, 128)
sg_met = np.full((256, 256), 140.0, dtype=np.float32)
sg_hgt = 0.62 + nsg * 0.08
# Black enamel outer border + bold crimson DANGER header bar + iconic crosshair emblem!
sg_bdr = (x2 < 14) | (x2 > 241) | (y2 < 14) | (y2 > 241)
sg_hdr = (x2 >= 20) & (x2 <= 235) & (y2 >= 22) & (y2 <= 82)
sg_alb[sg_bdr] = np.array([24.0, 24.0, 26.0]); sg_hgt[sg_bdr] = 0.85
sg_alb[sg_hdr] = np.array([196.0, 26.0, 24.0])
# Bold white stencil blocks inside DANGER header
sg_hblk = sg_hdr & (y2 >= 40) & (y2 <= 64) & (x2 >= 44) & (x2 <= 212) & (((x2 - 44) % 28) < 18)
sg_alb[sg_hblk] = np.array([242.0, 240.0, 234.0])
# Center black target crosshair icon (128, 162)
cd2 = (x2 - 128)**2 + (y2 - 162)**2
sg_ring = ((cd2 >= 36*36) & (cd2 <= 44*44)) | ((cd2 >= 14*14) & (cd2 <= 21*21))
sg_cross = (cd2 <= 52*52) & ((np.abs(x2 - 128) <= 3) | (np.abs(y2 - 162) <= 3))
sg_alb[sg_ring | sg_cross] = np.array([22.0, 24.0, 26.0])
# 4 corner mounting rivets
for rx0 in (24, 232):
    for ry0 in (24, 232):
        rd2 = (x2 - rx0)**2 + (y2 - ry0)**2
        sg_alb[rd2 < 20] = np.array([150.0, 154.0, 160.0]); sg_met[rd2 < 20] = 235.0; sg_hgt[rd2 < 20] = 0.95
put_tile(1280, 512, sg_alb, np.stack([sg_ao, sg_rgh, sg_met], axis=-1), sg_hgt)

# ==============================================================================
# TILE 7 (1024, 1536, 512x512 -> 4x 256x256): Propane, Rusty Drum, Soda Cans, Clay/Cone!
# ==============================================================================
# 7A (1024, 1536): Red Pressurized Explosive Propane / Fuel Canister!
npr = value_noise_2d(256, 256, [(24, 0.5), (6, 0.5)], seed=701)
pr_alb = np.stack([208.0 + npr*24, 28.0 + npr*12, 24.0 + npr*10], axis=-1)
pr_ao  = np.full((256, 256), 232.0, dtype=np.float32)
pr_rgh = np.clip(46.0 + npr * 26.0, 32, 85)
pr_met = np.full((256, 256), 144.0, dtype=np.float32)
pr_hgt = 0.60 + npr * 0.08
# Brass valve assembly at top (y < 36)
valve = y2 < 36
pr_alb[valve] = np.array([204.0, 166.0, 64.0])
pr_rgh[valve] = 38.0; pr_met[valve] = 238.0; pr_hgt[valve] = 0.82
# Welded steel seam rings
weld = ((y2 >= 62) & (y2 <= 67)) | ((y2 >= 214) & (y2 <= 219))
pr_alb[weld] *= 0.72; pr_hgt[weld] = 0.92
# Yellow/black FLAMMABLE warning band (y=86..118)
haz = (y2 >= 86) & (y2 <= 118)
hdiag = ((x2 + y2) // 18) % 2 == 0
pr_alb[haz & hdiag]  = np.array([232.0, 186.0, 24.0])
pr_alb[haz & ~hdiag] = np.array([24.0, 24.0, 26.0])
pr_rgh[haz] = 110.0; pr_met[haz] = 20.0
# White hazard diamond on front (x=96..160, y=132..196)
diam = (np.abs(x2 - 128) + np.abs(y2 - 164)) < 30
diam_in = (np.abs(x2 - 128) + np.abs(y2 - 164)) < 24
pr_alb[diam]    = np.array([238.0, 238.0, 236.0])
pr_alb[diam_in] = np.array([228.0, 118.0, 18.0])
put_tile(1024, 1536, pr_alb, np.stack([pr_ao, pr_rgh, pr_met], axis=-1), pr_hgt)

# 7B (1280, 1536): Weathered Rusty 55-Gallon Oil Drum
nod = value_noise_2d(256, 256, [(32, 0.45), (12, 0.30), (4, 0.25)], seed=702)
nrust = value_noise_2d(256, 256, [(48, 0.55), (12, 0.45)], seed=703)
od_alb = np.stack([42.0 + nod*20, 82.0 + nod*28, 96.0 + nod*30], axis=-1) # chipped industrial slate-teal
od_ao  = np.clip(218.0 - (1.0 - nod) * 35.0, 110, 255)
od_rgh = np.clip(92.0 + nod * 48.0, 62, 165)
od_met = np.full((256, 256), 192.0, dtype=np.float32)
od_hgt = 0.50 + nod * 0.14
# 2 raised rolling-hoop steel ribs
rib_m = ((y2 >= 84) & (y2 <= 96)) | ((y2 >= 164) & (y2 <= 176))
od_alb[rib_m] *= 1.18; od_rgh[rib_m] = 64.0; od_hgt[rib_m] = 0.92
# Rust corrosion patches (matte rough iron oxide!)
rust_m = nrust > 0.56
od_alb[rust_m] = np.stack([124.0 + nod[rust_m]*38, 56.0 + nod[rust_m]*22, 26.0 + nod[rust_m]*12], axis=-1)
od_rgh[rust_m] = 216.0; od_met[rust_m] = 28.0; od_hgt[rust_m] = 0.42 + nod[rust_m]*0.22
# Center white industrial stripe
od_st = (y2 >= 114) & (y2 <= 146) & (~rust_m)
od_alb[od_st] = np.stack([194.0 + nod[od_st]*18, 190.0 + nod[od_st]*18, 176.0 + nod[od_st]*18], axis=-1)
put_tile(1280, 1536, od_alb, np.stack([od_ao, od_rgh, od_met], axis=-1), od_hgt)

# 7C (1024, 1792): Brushed Metallic Aluminum Soda Cans!
nca = value_noise_2d(256, 256, [(16, 0.5), (3, 0.5)], seed=704)
ca_alb = np.stack([198.0 + nca*22, 26.0 + nca*10, 32.0 + nca*10], axis=-1)
ca_ao  = np.full((256, 256), 240.0, dtype=np.float32)
ca_rgh = np.full((256, 256), 36.0, dtype=np.float32)
ca_met = np.full((256, 256), 218.0, dtype=np.float32)
ca_hgt = 0.60 + nca * 0.05
# Brushed aluminum top & bottom bevels
alu = (y2 < 32) | (y2 > 224)
ca_alb[alu] = np.array([212.0, 216.0, 222.0])
ca_rgh[alu] = 26.0; ca_met[alu] = 244.0; ca_hgt[alu] = 0.78
# Dynamic silver wave stripe across center
wave = np.abs((y2 - 128.0) - np.sin(x2 * (2.0*math.pi/256.0)) * 22.0) < 18.0
ca_alb[wave] = np.array([232.0, 234.0, 238.0])
put_tile(1024, 1792, ca_alb, np.stack([ca_ao, ca_rgh, ca_met], axis=-1), ca_hgt)

# 7D (1280, 1792): Top Half=Terracotta Clay Pot | Bottom Half=Reflective Traffic Cone!
ntc = value_noise_2d(256, 256, [(24, 0.5), (6, 0.35), (2, 0.15)], seed=705)
tc_alb = np.zeros((256, 256, 3), dtype=np.float32)
tc_ao  = np.full((256, 256), 224.0, dtype=np.float32)
tc_rgh = np.full((256, 256), 192.0, dtype=np.float32)
tc_met = np.zeros((256, 256), dtype=np.float32)
tc_hgt = 0.55 + ntc * 0.20
# Top (y=0..127): Terracotta clay pot
top_m = y2 < 128
tc_alb[top_m] = np.stack([168.0 + ntc[top_m]*32, 82.0 + ntc[top_m]*20, 48.0 + ntc[top_m]*14], axis=-1)
pot_rim = (y2 >= 18) & (y2 <= 24)
tc_alb[pot_rim] *= 0.65; tc_hgt[pot_rim] = 0.90
# Bottom (y=128..255): High-Vis Safety Orange Traffic Cone w/ 2 Retro-Reflective White Bands!
bot_m = y2 >= 128
tc_alb[bot_m] = np.stack([234.0 + ntc[bot_m]*16, 86.0 + ntc[bot_m]*14, 18.0 + ntc[bot_m]*8], axis=-1)
tc_rgh[bot_m] = 112.0
refl = ((y2 >= 152) & (y2 <= 170)) | ((y2 >= 186) & (y2 <= 202))
tc_alb[refl] = np.array([242.0, 244.0, 248.0])
tc_rgh[refl] = 20.0; tc_met[refl] = 96.0
cbase = y2 >= 232
tc_alb[cbase] = np.array([34.0, 36.0, 38.0]); tc_rgh[cbase] = 198.0
put_tile(1280, 1792, tc_alb, np.stack([tc_ao, tc_rgh, tc_met], axis=-1), tc_hgt)

# ==============================================================================
# TILE 8 (1536, 1536, 512x512 -> 4x 256x256): Ammo Crate, AR500 Gong, Cardboard, Corrugated Steel
# ==============================================================================
# 8A (1536, 1536): Military Olive-Drab Stamped Steel Ammo Crate
nk = value_noise_2d(256, 256, [(24, 0.45), (8, 0.30), (3, 0.25)], seed=801)
border = (x2 < 16) | (x2 > 239) | (y2 < 16) | (y2 > 239)
rib = ((y2 % 32) < 6) & (~border)
latch = ((y2 > 96) & (y2 < 160)) & ((x2 < 26) | (x2 > 229))
c_alb = np.stack([54.0 + nk*18, 66.0 + nk*22, 44.0 + nk*14], axis=-1)
c_ao  = 222.0 - (1.0 - nk) * 30.0
c_rgh = 136.0 + (1.0 - nk) * 36.0
c_met = np.full((256, 256), 76.0, dtype=np.float32)
c_hgt = 0.50 + nk * 0.12
c_alb[rib] *= 1.18; c_rgh[rib] = 104.0; c_hgt[rib] = 0.85
c_alb[border] = np.stack([36.0 + nk[border]*14, 40.0 + nk[border]*14, 36.0 + nk[border]*14], axis=-1)
c_rgh[border] = 74.0; c_met[border] = 205.0; c_hgt[border] = 0.78
c_alb[latch] = np.array([96.0, 100.0, 104.0]); c_rgh[latch] = 50.0; c_met[latch] = 235.0; c_hgt[latch] = 0.95
stnc = (y2 >= 44) & (y2 <= 54) & (x2 >= 52) & (x2 <= 204)
c_alb[stnc] = np.array([206.0, 174.0, 62.0])
put_tile(1536, 1536, c_alb, np.stack([c_ao, c_rgh, c_met], axis=-1), c_hgt)

# 8B (1792, 1536): AR500 Reactive Steel Gong / Popper (Hammered with Gleaming Bullet Spatter!)
nar = value_noise_2d(256, 256, [(16, 0.5), (4, 0.5)], seed=802)
ar_alb = np.stack([224.0 + nar*16, 114.0 + nar*18, 28.0 + nar*12], axis=-1) # tactical safety orange paint!
ar_ao  = np.full((256, 256), 232.0, dtype=np.float32)
ar_rgh = np.full((256, 256), 124.0, dtype=np.float32)
ar_met = np.full((256, 256), 90.0, dtype=np.float32)
ar_hgt = 0.65 + nar * 0.08
# White inner chest plate
ar_in = (x2 >= 36) & (x2 <= 220) & (y2 >= 36) & (y2 <= 220)
ar_alb[ar_in] = np.stack([226.0 + nar[ar_in]*14, 224.0 + nar[ar_in]*14, 218.0 + nar[ar_in]*14], axis=-1)
# Raw gleaming steel bullet spatter pockmarks clustered in the center!
rng_s = np.random.default_rng(808)
for _ in range(32):
    sx0 = int(128 + rng_s.normal(0, 34)); sy0 = int(128 + rng_s.normal(0, 38))
    rad = rng_s.uniform(5.0, 12.0)
    d2 = (x2 - sx0)**2 + (y2 - sy0)**2
    sp = d2 < rad*rad
    ar_alb[sp] = np.array([148.0, 152.0, 158.0])
    ar_rgh[sp] = 28.0; ar_met[sp] = 242.0; ar_hgt[sp] = 0.25
put_tile(1792, 1536, ar_alb, np.stack([ar_ao, ar_rgh, ar_met], axis=-1), ar_hgt)

# 8C (1536, 1792): Corrugated Kraft Cardboard Shipping / Ammo Box
ncr = value_noise_2d(256, 256, [(32, 0.5), (8, 0.3), (2, 0.2)], seed=803)
flute = 0.5 + 0.5 * np.sin(x2 * (2.0 * math.pi / 8.0))
cbx_v = (0.86 + 0.22 * ncr) * (0.96 + 0.04 * flute)
cbx_alb = np.stack([cbx_v * 164.0, cbx_v * 126.0, cbx_v * 82.0], axis=-1)
cbx_ao  = np.clip(222.0 - (1.0 - ncr) * 24.0, 140, 255)
cbx_rgh = np.clip(218.0 + (1.0 - ncr) * 24.0, 190, 245)
cbx_met = np.zeros((256, 256), dtype=np.float32)
cbx_hgt = 0.50 + 0.08 * flute + 0.12 * ncr
# Packing tape seam across top/middle
tape = (y2 >= 116) & (y2 <= 140)
cbx_alb[tape] = np.array([152.0, 122.0, 82.0])
cbx_rgh[tape] = 68.0; cbx_hgt[tape] = 0.72
# Shipping label corner
slbl = (x2 >= 164) & (x2 <= 234) & (y2 >= 26) & (y2 <= 82)
cbx_alb[slbl] = np.array([228.0, 224.0, 214.0])
barc = slbl & (y2 >= 58) & (y2 <= 74) & ((x2 // 3) % 2 == 0)
cbx_alb[barc] = np.array([26.0, 26.0, 28.0])
put_tile(1536, 1792, cbx_alb, np.stack([cbx_ao, cbx_rgh, cbx_met], axis=-1), cbx_hgt)

# 8D (1792, 1792): Corrugated Galvanized Zinc Sheet Metal (Roof & Industrial Siding!)
nzn = value_noise_2d(256, 256, [(32, 0.45), (8, 0.35), (2, 0.20)], seed=804)
corr = 0.5 + 0.5 * np.sin(x2 * (2.0 * math.pi / 24.0))
zn_v = (78.0 + corr * 54.0) * (0.85 + 0.30 * nzn)
zn_alb = np.stack([zn_v * 0.96, zn_v * 0.99, zn_v * 1.04], axis=-1)
zn_ao  = np.clip(140.0 + corr * 105.0, 110, 255)
zn_rgh = np.clip(72.0 + (1.0 - nzn) * 62.0, 46, 155)
zn_met = np.full((256, 256), 212.0, dtype=np.float32)
zn_hgt = 0.15 + corr * 0.80
put_tile(1792, 1792, zn_alb, np.stack([zn_ao, zn_rgh, zn_met], axis=-1), zn_hgt)

# Write Albedo & ORM PPMs
with open(OUT_ALB, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(alb_atlas.tobytes())
with open(OUT_ORM, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(orm_atlas.tobytes())

# Synthesize 2048x2048 High-Contrast Tangent-Space Normal Map from explicit height layer + tactile micro-relief!
gx = (np.roll(hgt_atlas, -1, axis=1) - np.roll(hgt_atlas, 1, axis=1)) * 2.85
gy = (np.roll(hgt_atlas, -1, axis=0) - np.roll(hgt_atlas, 1, axis=0)) * 2.85
# Polymer frame stippling (512..1023, 0..511)
py_g, px_g = np.mgrid[0:512, 0:512]
stip = np.where(((px_g ^ py_g) & 1) != 0, 0.18, -0.18).astype(np.float32)
gx[0:512, 512:1024] += stip; gy[0:512, 512:1024] -= stip
# Twill weave on gloves (0..511, 512..1023) & sleeves (512..1023, 512..1023)
tw_x = np.where((px_g & 2) != 0, 0.12, -0.12).astype(np.float32)
tw_y = np.where((py_g & 2) != 0, 0.12, -0.12).astype(np.float32)
for ox in (0, 512):
    gx[512:1024, ox:ox+512] += tw_x; gy[512:1024, ox:ox+512] += tw_y

nx, ny, nz = -gx, -gy, np.ones_like(gx)
inv_n = 1.0 / np.sqrt(nx*nx + ny*ny + nz*nz)
nrm_atlas = np.empty((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)
nrm_atlas[..., 0] = np.clip(128.0 + nx * inv_n * 127.0, 0, 255).astype(np.uint8)
nrm_atlas[..., 1] = np.clip(128.0 + ny * inv_n * 127.0, 0, 255).astype(np.uint8)
nrm_atlas[..., 2] = np.clip(128.0 + nz * inv_n * 127.0, 0, 255).astype(np.uint8)
with open(OUT_NRM, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(nrm_atlas.tobytes())
print(f"Wrote {ATLAS_SZ}x{ATLAS_SZ} HD PBR atlas: {OUT_ALB}, {OUT_ORM}, {OUT_NRM}")

if PREVIEW_ONLY:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT_ALB, os.path.join(OUT_DIR, "atlas_alb.png")], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT_ORM, os.path.join(OUT_DIR, "atlas_orm.png")], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT_NRM, os.path.join(OUT_DIR, "atlas_nrm.png")], check=True)
    print(f"Preview PNGs written to {OUT_DIR}/atlas_*.png")
    sys.exit(0)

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
    ox, oy, cw, ch, *_ = VM_LAYOUT[mat_id]
    u0 = (ox + 3.0) / ATLAS_SZ; uw = (cw - 6.0) / ATLAS_SZ
    v0 = (oy + 3.0) / ATLAS_SZ; vh = (ch - 6.0) / ATLAS_SZ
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
def sample_anim_frame(anim_idx, t):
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
    return eval_world_mats(nt, nr, ns)

w_idle = sample_anim_frame(4, 0.0)
idle_jmats = [mat4_mul(w_idle[all_joints[oj]], all_ibms[oj]) for oj in active_orig]

def apply_vm_overlay(jmats, M_overlay):
    M_top = mat4_mul(M_overlay, M_vm)
    return [mat4_mul(M_top, m) for m in jmats]

clip_meta, all_frames = [], []
st = len(all_frames); nf = 30
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(0.008*math.sin(ph), 0.006*math.cos(ph*0.5), 0.004*math.sin(ph),
                      0.004*math.cos(ph*0.5), 0.007*math.sin(ph), 0.0)
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 15.0, 0))

st = len(all_frames); nf = 36
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(0.018*math.sin(2*ph), 0.022*math.sin(ph), -0.028*math.sin(ph),
                      0.024*math.sin(ph), -0.022*abs(math.sin(ph)) + 0.008, -0.012*math.cos(2*ph))
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 60.0, 0))

st = len(all_frames); nf = 30
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(-0.18 + 0.045*math.sin(2*ph), -0.34 + 0.055*math.sin(ph), 0.24 + 0.06*math.sin(ph),
                      -0.06 + 0.042*math.sin(ph), -0.095 + 0.035*math.cos(2*ph), -0.04 + 0.02*math.sin(ph))
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 60.0, 0))

st = len(all_frames); nf = 28; dur = 0.46
for i in range(nf):
    t = (i / (nf - 1)) * dur
    w = sample_anim_frame(1, t)
    jm = [mat4_mul(w[all_joints[oj]], all_ibms[oj]) for oj in active_orig]
    all_frames.append(apply_vm_overlay(jm, mat4_id()))
clip_meta.append((st, nf, 60.0, 0))

st = len(all_frames); nf = 95; dur = 3.1667
for i in range(nf):
    t = (i / (nf - 1)) * dur
    w = sample_anim_frame(5, t)
    jm = [mat4_mul(w[all_joints[oj]], all_ibms[oj]) for oj in active_orig]
    all_frames.append(apply_vm_overlay(jm, mat4_id()))
clip_meta.append((st, nf, 30.0, 0))

# ==============================================================================
# 4) Build Realistic Tactical Shoothouse / Gun Range + 3D Lathe Bottles & Junk!
# ==============================================================================
GY = -1.25
w_pos, w_uv, w_faces, ecs_entities = [], [], [], []

# Semantic ECS Component Mask Bits (read live by range_game.lua via ecs.get_mask!)
COMP_TRANSFORM = 1
COMP_RIGIDBODY = 2
COMP_COLLIDER  = 4
COMP_MESH      = 8
COMP_TARGET    = 16   # Knockdown paper / steel targets (+100 * combo, auto-respawn!)
COMP_GLASS     = 32   # Glossy glass bottles (+50 * combo, crisp burst + high spin!)
COMP_EXPLOSIVE = 64   # Red propane canisters (+75 * combo, MASSIVE chain explosion!)
COMP_JUNK      = 128  # Shootable range junk: cans, drums, pots, cones, boxes (+25!)

def uv_rect(x, y, w, h, pad=4.0):
    return ((x + pad)/ATLAS_SZ, (y + pad)/ATLAS_SZ, (x + w - pad)/ATLAS_SZ, (y + h - pad)/ATLAS_SZ)

UV_FLOOR     = uv_rect(   0, 1024, 512, 512)
UV_WALL      = uv_rect( 512, 1024, 512, 512)
UV_WOOD      = uv_rect(1024, 1024, 512, 512)
UV_TIRES     = uv_rect(1536, 1024, 256, 256)
UV_SANDBAG   = uv_rect(1792, 1024, 256, 256)
UV_CINDER    = uv_rect(1536, 1280, 256, 256)
UV_STEEL     = uv_rect(1792, 1280, 128, 256)
UV_LED_LIGHT = uv_rect(1920, 1280, 128, 256)
UV_TARGET    = uv_rect(   0, 1536, 512, 512)
UV_BOT_AMBER = uv_rect( 512, 1536, 256, 256)
UV_BOT_GREEN = uv_rect( 768, 1536, 256, 256)
UV_BOT_CLEAR = uv_rect( 512, 1792, 256, 256)
UV_BOT_BLUE  = uv_rect( 768, 1792, 256, 256)
UV_PROPANE   = uv_rect(1024, 1536, 256, 256)
UV_DRUM      = uv_rect(1280, 1536, 256, 256)
UV_CAN       = uv_rect(1024, 1792, 256, 256)
UV_CLAYPOT   = uv_rect(1280, 1792, 256, 128)
UV_CONE      = uv_rect(1280, 1920, 256, 128)
UV_CRATE     = uv_rect(1536, 1536, 256, 256)
UV_GONG      = uv_rect(1792, 1536, 256, 256)
UV_CARDBOARD = uv_rect(1536, 1792, 256, 256)
UV_CORRUG    = uv_rect(1792, 1792, 256, 256)
UV_SIGN      = uv_rect(1280,  512, 256, 256)

def register_ecs(v_start, cx, cy, cz, hx, hy, hz, dynamic=False, mass=4.0, rest=0.28, extra_mask=0):
    v_count = (n_vm_verts + len(w_pos)) - v_start
    cmask = COMP_TRANSFORM | COMP_COLLIDER | COMP_MESH | (COMP_RIGIDBODY if dynamic else 0) | extra_mask
    bflags = 1 if dynamic else 0
    inv_m = (1.0 / mass) if dynamic else 0.0
    ecs_entities.append((cmask, bflags, v_start, v_count, (cx, cy, cz), inv_m, rest, (hx, hy, hz)))

def add_box(cx, cy, cz, sx, sy, sz, uv_r, obj_id=200, dynamic=False, mass=4.0, rest=0.28, extra_mask=0, collider=True):
    u0, v0, u1, v1 = uv_r
    v_start = n_vm_verts + len(w_pos)
    hx, hy, hz = sx*0.5, sy*0.5, sz*0.5
    corners = [
        (cx-hx, cy-hy, cz-hz), (cx+hx, cy-hy, cz-hz), (cx+hx, cy+hy, cz-hz), (cx-hx, cy+hy, cz-hz),
        (cx-hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz+hz), (cx+hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz+hz),
    ]
    quads = [
        (0, 3, 2, 1), # front (-Z)
        (5, 6, 7, 4), # back  (+Z)
        (4, 7, 3, 0), # left  (-X)
        (1, 2, 6, 5), # right (+X)
        (3, 7, 6, 2), # top   (+Y)
        (4, 0, 1, 5), # bot   (-Y)
    ]
    uvs = [(u0, v1), (u0, v0), (u1, v0), (u1, v1)]
    for q in quads:
        bv = n_vm_verts + len(w_pos)
        for ci, ui in zip(q, uvs):
            w_pos.append(corners[ci]); w_uv.append(ui)
        w_faces.append((obj_id, bv, bv+1, bv+2))
        w_faces.append((obj_id, bv, bv+2, bv+3))
    if collider:
        register_ecs(v_start, cx, cy, cz, hx, hy, hz, dynamic=dynamic, mass=mass, rest=rest, extra_mask=extra_mask)

def add_lathe_prop(cx, base_y, cz, profile, uv_r, segs=10, obj_id=210, dynamic=True, mass=0.6, rest=0.32, extra_mask=0, collider=True):
    """
    Build a 3D surface-of-revolution mesh (glass bottle, propane tank, oil drum, soda can, clay pot, cone!).
    profile: list of (y_local_from_bottom, radius, v_frac_from_top_0_to_1) ordered bottom -> top.
    """
    u0, v0, u1, v1 = uv_r
    v_start = n_vm_verts + len(w_pos)
    h_tot = profile[-1][0] - profile[0][0]
    r_max = max(r for _, r, _ in profile)
    cy = base_y + h_tot * 0.5
    # Generate rings
    rings_v = []
    for yl, rad, vf in profile:
        ring = []
        vv = v0 + vf * (v1 - v0)
        for s in range(segs + 1):
            ang = (s / segs) * 2.0 * math.pi
            px = cx + math.cos(ang) * rad
            pz = cz + math.sin(ang) * rad
            uu = u0 + (s / segs) * (u1 - u0)
            ring.append(n_vm_verts + len(w_pos))
            w_pos.append((px, base_y + yl, pz))
            w_uv.append((uu, vv))
        rings_v.append(ring)
    # Side quads (CCW outward in left-handed engine: +X right, +Y up, +Z forward)
    for ri in range(len(rings_v) - 1):
        r0, r1 = rings_v[ri], rings_v[ri + 1]
        for s in range(segs):
            # outward normal points radially outward
            w_faces.append((obj_id, r0[s], r1[s], r1[s+1]))
            w_faces.append((obj_id, r0[s], r1[s+1], r0[s+1]))
    # Top cap
    top_y, top_r, top_vf = profile[-1]
    if top_r > 1e-4:
        tc = n_vm_verts + len(w_pos)
        w_pos.append((cx, base_y + top_y, cz)); w_uv.append(((u0+u1)*0.5, v0 + top_vf*(v1-v0)))
        rt = rings_v[-1]
        for s in range(segs):
            w_faces.append((obj_id, tc, rt[s+1], rt[s]))
    # Bottom cap
    bot_y, bot_r, bot_vf = profile[0]
    if bot_r > 1e-4:
        bc = n_vm_verts + len(w_pos)
        w_pos.append((cx, base_y + bot_y, cz)); w_uv.append(((u0+u1)*0.5, v0 + bot_vf*(v1-v0)))
        rb = rings_v[0]
        for s in range(segs):
            w_faces.append((obj_id, bc, rb[s], rb[s+1]))
    if collider:
        # Slight horizontal OBB padding on slender bottles/cans makes shooting them super crisp & satisfying!
        hx = max(r_max, 0.058)
        register_ecs(v_start, cx, cy, cz, hx, h_tot*0.5, hx, dynamic=dynamic, mass=mass, rest=rest, extra_mask=extra_mask)

# --- 3D Silhouette Prop Spawners ---
def add_glass_bottle(cx, base_y, cz, kind=0, scale=1.0):
    uvs = (UV_BOT_AMBER, UV_BOT_GREEN, UV_BOT_CLEAR, UV_BOT_BLUE)[kind % 4]
    if kind % 4 == 1: # Tall wine bottle!
        prof = [(0.00, 0.056, 0.99), (0.20, 0.058, 0.44), (0.26, 0.044, 0.30),
                (0.32, 0.021, 0.18), (0.40, 0.020, 0.05), (0.42, 0.024, 0.01)]
    else: # Classic beer / soda / tonic glass bottle!
        prof = [(0.00, 0.052, 0.99), (0.16, 0.054, 0.48), (0.22, 0.036, 0.32),
                (0.29, 0.019, 0.16), (0.34, 0.019, 0.05), (0.36, 0.023, 0.01)]
    prof = [(y*scale, r*scale, v) for y, r, v in prof]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, uvs, segs=10, obj_id=220, dynamic=True, mass=0.45, rest=0.35, extra_mask=COMP_GLASS)

def add_soda_can(cx, base_y, cz):
    prof = [(0.00, 0.044, 0.96), (0.015, 0.050, 0.88), (0.165, 0.050, 0.14), (0.185, 0.043, 0.04)]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, UV_CAN, segs=10, obj_id=221, dynamic=True, mass=0.35, rest=0.40, extra_mask=COMP_JUNK)

def add_propane_tank(cx, base_y, cz):
    prof = [(0.00, 0.165, 0.98), (0.04, 0.185, 0.90), (0.42, 0.185, 0.28),
            (0.50, 0.140, 0.18), (0.54, 0.065, 0.12), (0.62, 0.055, 0.02)]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, UV_PROPANE, segs=12, obj_id=222, dynamic=True, mass=3.2, rest=0.25, extra_mask=COMP_EXPLOSIVE)

def add_oil_drum(cx, base_y, cz, dynamic=True):
    prof = [(0.00, 0.30, 0.99), (0.28, 0.30, 0.68), (0.31, 0.325, 0.64), (0.34, 0.30, 0.60),
            (0.58, 0.30, 0.38), (0.61, 0.325, 0.34), (0.64, 0.30, 0.30), (0.92, 0.30, 0.02)]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, UV_DRUM, segs=12, obj_id=223, dynamic=dynamic, mass=8.5, rest=0.22, extra_mask=COMP_JUNK)

def add_clay_pot(cx, base_y, cz):
    prof = [(0.00, 0.095, 0.98), (0.22, 0.140, 0.24), (0.24, 0.156, 0.16), (0.29, 0.156, 0.03)]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, UV_CLAYPOT, segs=10, obj_id=224, dynamic=True, mass=1.2, rest=0.24, extra_mask=COMP_JUNK)

def add_traffic_cone(cx, base_y, cz):
    prof = [(0.00, 0.21, 0.98), (0.04, 0.20, 0.90), (0.06, 0.15, 0.84), (0.58, 0.045, 0.06), (0.62, 0.040, 0.01)]
    add_lathe_prop(cx, base_y + 0.003, cz, prof, UV_CONE, segs=8, obj_id=225, dynamic=True, mass=1.4, rest=0.35, extra_mask=COMP_JUNK)

def add_bench(cx, cz, sx, sz, h=0.88):
    """Realistic wooden shooting bench with thick timber plank top + riveted steel legs!"""
    top_t = 0.09
    add_box(cx, GY + h - top_t*0.5, cz, sx, top_t, sz, UV_WOOD, dynamic=False, collider=True)
    # 4 sturdy structural steel legs (non-collider visual detail; tabletop collider holds bottles cleanly!)
    lx, lz = sx*0.5 - 0.10, sz*0.5 - 0.08
    leg_h = h - top_t
    for dx in (-lx, lx):
        for dz in (-lz, lz):
            add_box(cx + dx, GY + leg_h*0.5, cz + dz, 0.08, leg_h, 0.08, UV_STEEL, dynamic=False, collider=False)
    # Lower cross-brace shelf
    add_box(cx, GY + 0.22, cz, sx - 0.22, 0.05, sz - 0.18, UV_WOOD, dynamic=False, collider=False)
    return GY + h

def add_collider_only(cx, cy, cz, sx, sy, sz):
    """Register an invisible static Jolt ECS wall collider (0 visual tris -> zero stretched wall UV/clipping!)."""
    v_start = n_vm_verts + len(w_pos)
    cmask = COMP_TRANSFORM | COMP_COLLIDER
    ecs_entities.append((cmask, 0, v_start, 0, (cx, cy, cz), 0.0, 0.28, (sx*0.5, sy*0.5, sz*0.5)))

# ==============================================================================
# A) ENCLOSED REALISTIC SHOOTHOUSE ARCHITECTURE (Walls, Roof, Rafters, HDR Lights!)
# ==============================================================================
BAY_W = 15.2   # x = -7.6 .. +7.6
BAY_H = 4.90   # y = GY .. GY + 4.90

# 1) Ballistic Concrete & Acoustic Baffle Side + Rear Walls (crisp 3.0m x 4.9m panels, ZERO stretched UV!)
for side_x in (-7.65, 7.65):
    for cz in (-3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0):
        add_box(side_x, GY + BAY_H*0.5, cz, 0.45, BAY_H, 3.02, UV_WALL, dynamic=False, collider=False)
# Crisp 3.0m segmented Rear Range Wall (z = -4.65 -> inner face at z = -4.425, seals 100% of back wall!)
for rx in (-6.0, -3.0, 0.0, 3.0, 6.0):
    add_box(rx, GY + BAY_H*0.5, -4.65, 3.04, BAY_H, 0.45, UV_WALL, dynamic=False, collider=False)
# Invisible full-length Jolt physics boundary colliders (keeps player & blasted bottles inside without stretched geometry!)
add_collider_only(-7.55, GY + 2.4, 10.5, 0.30, 4.8, 30.2)  # West wall collider
add_collider_only( 7.55, GY + 2.4, 10.5, 0.30, 4.8, 30.2)  # East wall collider
add_collider_only( 0.0,  GY + 2.4, -4.55, 15.4, 4.8, 0.40) # Rear range wall collider

# Architectural concrete pilasters along side walls + rear corners
for sx in (-7.20, 7.20):
    for cz in (-4.1, 0.5, 5.5, 10.5, 15.5, 20.5, 24.8):
        add_box(sx, GY + BAY_H*0.5, cz, 0.55, BAY_H, 0.55, UV_STEEL, dynamic=False, collider=False)

# 2) Corrugated Galvanized Steel Ceiling Deck (crisp 2.6m x 2.6m panels, covers full z=-4.8..+25.8!) + Steel Rafters!
for gz in range(-2, 10):
    cz = gz * 2.55 + 0.35
    for gx in range(-3, 3):
        cx = gx * 2.60 + 1.30
        add_box(cx, GY + BAY_H + 0.10, cz, 2.64, 0.16, 2.60, UV_CORRUG, dynamic=False, collider=False)
for cz in (-2.0, 2.5, 7.0, 11.5, 16.0, 20.5, 24.5):
    add_box(0.0, GY + BAY_H - 0.22, cz, 15.0, 0.36, 0.28, UV_STEEL, dynamic=False, collider=False)

# Overhead Industrial HDR LED/Fluorescent Tube Bay Lights (bright emissive diffuser -> Kawase HDR Bloom!)
for cz in (-1.5, 3.2, 8.0, 13.0, 18.0, 22.8):
    for lx in (-3.2, 3.2):
        # Dark steel suspension shroud + glowing warm-white HDR diffuser panel underneath!
        add_box(lx, GY + BAY_H - 0.42, cz, 0.48, 0.10, 2.1, UV_STEEL, dynamic=False, collider=False)
        add_box(lx, GY + BAY_H - 0.50, cz, 0.40, 0.05, 1.95, UV_LED_LIGHT, obj_id=240, dynamic=False, collider=False)

# 3) Authentic Rubber-Tire & Burlap Sandbag Bullet-Trap Backstop Berm (z = 24.6 .. 25.8)
for tx in (-5.6, -2.8, 0.0, 2.8, 5.6):
    add_box(tx, GY + 1.45, 25.3, 2.84, 2.9, 1.1, UV_TIRES, dynamic=False, collider=False)
    add_box(tx, GY + 3.65, 25.4, 2.84, 2.5, 0.9, UV_WALL,  dynamic=False, collider=False)
add_collider_only(0.0, GY + 2.4, 25.2, 15.4, 4.8, 0.8) # Backstop collider (no stretched visual!)
# Tiered Sandbag Bunkers flanking backstop & mid-range!
for bx, bz, sx, sy in ((-5.4, 23.8, 3.6, 1.15), (5.4, 23.8, 3.6, 1.15), (-5.2, 13.8, 2.8, 0.96), (5.2, 14.5, 2.8, 0.96)):
    add_box(bx, GY + sy*0.5, bz, sx, sy, 0.82, UV_SANDBAG, dynamic=False, collider=True)

# 4) Tactical Shoothouse Firing Line Booth Dividers & CQB Plywood Partitions!
# Left & Right shooting lane partitions near player (wide enough to catch warm overhead light cleanly!)
add_box(-3.65, GY + 1.35, 1.55, 0.16, 2.70, 1.40, UV_WOOD, dynamic=False, collider=True)
add_box( 3.65, GY + 1.35, 1.55, 0.16, 2.70, 1.40, UV_WOOD, dynamic=False, collider=True)
# Single crisp tactical safety firing-line strip painted across the range floor at z = 2.05!
add_box( 0.00, GY + 0.018, 2.05, 14.4, 0.012, 0.14, UV_CINDER, dynamic=False, collider=False)
# Tactical "LIVE FIRE / RANGE" metal safety plaques mounted on side walls & CQB partition!
add_box(-7.38, GY + 2.35, 5.20, 0.06, 0.85, 0.85, UV_SIGN, dynamic=False, collider=False)
add_box( 7.38, GY + 2.35, 5.20, 0.06, 0.85, 0.85, UV_SIGN, dynamic=False, collider=False)
add_box( 5.65, GY + 2.15, 7.24, 0.82, 0.82, 0.06, UV_SIGN, dynamic=False, collider=False)
# CQB Shoothouse Plywood Wall with Shooting Window Ledge at z = 7.4 (right half)!
add_box( 3.15, GY + 0.52, 7.40, 3.60, 1.04, 0.24, UV_WOOD, dynamic=False, collider=True)   # window sill wall (bottles sit on top!)
add_box( 5.65, GY + 1.50, 7.40, 1.50, 3.00, 0.24, UV_WOOD, dynamic=False, collider=True)   # right jamb
add_box( 3.15, GY + 2.65, 7.40, 3.60, 0.70, 0.24, UV_WOOD, dynamic=False, collider=False)  # header lintel
# Left-side Cinderblock Low Tactical Cover Barrier at z = 6.2
add_box(-3.10, GY + 0.56, 6.20, 2.60, 1.12, 0.44, UV_CINDER, dynamic=False, collider=True)
# Mid-range Concrete Cinderblock Cover at z = 11.2
add_box( 0.0,  GY + 0.48, 11.2, 2.50, 0.96, 0.42, UV_CINDER, dynamic=False, collider=True)

# 5) Shooting Range Timber Benches & Bottle-Plank Tables!
# Foreground Right Bench (right in front of player sightline!)
bench_r_top = add_bench( 1.95, 3.25, 2.30, 0.82, h=0.90)
# Foreground Left Bench (angled flank)
bench_l_top = add_bench(-2.15, 3.70, 2.15, 0.78, h=0.88)
# Center-Mid Bottle Shelf Table (z = 8.9, x = -0.35)
bench_m_top = add_bench(-0.35, 8.90, 2.60, 0.72, h=0.94)
# Downrange Long Target Bench (z = 15.2, x = 0.0)
bench_f_top = add_bench( 0.00, 15.2, 3.80, 0.76, h=0.92)

# ==============================================================================
# B) GLASS BOTTLES & SHOOTABLE RANGE JUNK (Dynamic Jolt Rigid Bodies!)
# ==============================================================================
# 1) FOREGROUND RIGHT BENCH (z = 3.25): Lineup of glossy Glass Bottles + Soda Cans + Explosive Propane!
add_glass_bottle(1.12, bench_r_top, 3.18, kind=0)        # Amber Beer
add_glass_bottle(1.36, bench_r_top, 3.28, kind=1)        # Tall Emerald Wine
add_glass_bottle(1.62, bench_r_top, 3.15, kind=2)        # Clear Soda
add_glass_bottle(1.88, bench_r_top, 3.30, kind=3)        # Cobalt Glass
add_glass_bottle(2.14, bench_r_top, 3.20, kind=0)        # Amber Beer
add_soda_can    (1.24, bench_r_top, 3.04)                # Red Cola Can
add_soda_can    (1.74, bench_r_top, 3.02)                # Red Cola Can
add_soda_can    (2.34, bench_r_top, 3.32)                # Red Cola Can
add_propane_tank(2.74, bench_r_top, 3.25)                # RED EXPLOSIVE PROPANE ON BENCH EDGE!

# 2) FOREGROUND LEFT BENCH (z = 3.70): Glass Bottles + Clay Pots + Cardboard Ammo Box!
add_glass_bottle(-1.35, bench_l_top, 3.62, kind=1)       # Emerald Wine
add_glass_bottle(-1.58, bench_l_top, 3.76, kind=2)       # Clear Soda
add_glass_bottle(-1.82, bench_l_top, 3.58, kind=0)       # Amber Beer
add_soda_can    (-2.06, bench_l_top, 3.68)               # Cola Can
add_clay_pot    (-2.45, bench_l_top, 3.72)               # Terracotta Clay Pot
add_box         (-2.90, bench_l_top + 0.19, 3.70, 0.42, 0.36, 0.38, UV_CARDBOARD, dynamic=True, mass=1.1, rest=0.22, extra_mask=COMP_JUNK)

# 3) CQB WINDOW SILL (z = 7.40, y_top = GY + 1.04): Glass Bottle Sniping Gallery!
sill_top = GY + 1.04
for i, bx in enumerate((1.75, 2.15, 2.55, 2.95, 3.35, 3.85, 4.30)):
    if i % 3 == 2:
        add_soda_can(bx, sill_top, 7.40)
    else:
        add_glass_bottle(bx, sill_top, 7.40, kind=i)

# 4) CENTER-MID TABLE (z = 8.90): Propane Tank surrounded by 5 Glass Bottles -> Chain Reaction!
add_glass_bottle(-1.32, bench_m_top, 8.88, kind=0)
add_glass_bottle(-0.92, bench_m_top, 8.95, kind=3)
add_propane_tank(-0.35, bench_m_top, 8.90)               # Center explosive propane!
add_glass_bottle( 0.22, bench_m_top, 8.92, kind=1)
add_glass_bottle( 0.62, bench_m_top, 8.86, kind=2)
add_clay_pot    ( 0.86, bench_m_top, 8.95)

# 5) LEFT CINDERBLOCK COVER TOP (z = 6.20, y_top = GY + 1.12): Clay Pots, Bottles & Can!
cov_l_top = GY + 1.12
add_clay_pot    (-3.95, cov_l_top, 6.20)
add_glass_bottle(-3.40, cov_l_top, 6.18, kind=0)
add_glass_bottle(-3.00, cov_l_top, 6.24, kind=1)
add_soda_can    (-2.55, cov_l_top, 6.18)
add_glass_bottle(-2.15, cov_l_top, 6.22, kind=2)

# 6) MID-RANGE CINDERBLOCK TOP (z = 11.2, y_top = GY + 0.96): Bottles + Propane + Cone!
cov_m_top = GY + 0.96
add_glass_bottle(-0.85, cov_m_top, 11.2, kind=3)
add_glass_bottle(-0.35, cov_m_top, 11.2, kind=0)
add_soda_can    ( 0.10, cov_m_top, 11.2)
add_glass_bottle( 0.55, cov_m_top, 11.2, kind=1)
add_clay_pot    ( 0.95, cov_m_top, 11.2)

# 7) RUSTY 55-GALLON OIL DRUMS + JUNK PERCHED ON DRUM LIDS + SCATTERED FLOOR JUNK!
# Right-mid drum pair with propane & bottle on top!
add_oil_drum    ( 4.65, GY, 4.90, dynamic=True)
add_propane_tank( 4.65, GY + 0.925, 4.90)
add_oil_drum    ( 5.45, GY, 5.45, dynamic=True)
add_glass_bottle( 5.45, GY + 0.925, 5.45, kind=0)
# Left-mid drums!
add_oil_drum    (-5.10, GY, 4.60, dynamic=True)
add_clay_pot    (-5.10, GY + 0.925, 4.60)
add_oil_drum    (-5.30, GY, 9.60, dynamic=True)
add_propane_tank(-5.30, GY + 0.925, 9.60)
# Downrange flank drums
add_oil_drum    ( 4.90, GY, 12.2, dynamic=True)
add_oil_drum    (-4.60, GY, 16.5, dynamic=True)

# 8) MILITARY OLIVE-DRAB AMMO CRATE STACKS + CARDBOARD BOXES + TRAFFIC CONES!
# Right-flank ammo crate stack (z = 5.4, x = 0.65)
add_box( 0.45, GY + 0.34, 5.15, 0.68, 0.68, 0.68, UV_CRATE, dynamic=True, mass=3.2, rest=0.26, extra_mask=COMP_JUNK)
add_box( 0.45, GY + 1.03, 5.15, 0.62, 0.62, 0.62, UV_CRATE, dynamic=True, mass=2.5, rest=0.28, extra_mask=COMP_JUNK)
add_glass_bottle(0.45, GY + 1.345, 5.15, kind=2)
# Left-lane cardboard & ammo crate clutter (z = 8.4, x = -4.2)
add_box(-4.20, GY + 0.36, 8.40, 0.72, 0.72, 0.72, UV_CRATE, dynamic=True, mass=3.4, rest=0.26, extra_mask=COMP_JUNK)
add_box(-3.40, GY + 0.30, 8.55, 0.60, 0.60, 0.60, UV_CARDBOARD, dynamic=True, mass=1.3, rest=0.24, extra_mask=COMP_JUNK)
add_box(-4.15, GY + 0.98, 8.40, 0.52, 0.50, 0.52, UV_CARDBOARD, dynamic=True, mass=1.0, rest=0.24, extra_mask=COMP_JUNK)
# Scattered traffic cones & loose floor junk
add_traffic_cone(-0.95, GY, 5.85)
add_traffic_cone( 3.65, GY, 9.85)
add_traffic_cone(-2.40, GY, 13.4)
add_propane_tank( 2.85, GY, 12.6)
add_soda_can    ( 0.85, GY, 3.85)
add_glass_bottle(-0.55, GY, 4.10, kind=0)

# 9) DOWNRANGE LONG BENCH (z = 15.2): Grand Finale Bottle & Propane Row!
for i, bx in enumerate((-1.55, -1.10, -0.65, 0.65, 1.10, 1.55)):
    add_glass_bottle(bx, bench_f_top, 15.2, kind=i)
add_propane_tank(0.0, bench_f_top, 15.2)

# 10) REACTIVE SHOOTING TARGETS: 5 Swaying Bullseye Paper Targets + 4 AR500 Steel Poppers!
# Dynamic Knockdown Bullseye Targets on static steel pedestals
for tx, tz in ((-1.9, 10.2), (2.2, 10.8), (-3.2, 17.6), (3.1, 18.2), (0.0, 21.0)):
    add_box(tx, GY + 0.38, tz, 0.18, 0.76, 0.18, UV_STEEL, dynamic=False, collider=True)
    add_box(tx, GY + 1.34, tz, 0.76, 1.14, 0.12, UV_TARGET, dynamic=True, mass=1.8, rest=0.34, extra_mask=COMP_TARGET)

# Reactive AR500 Painted Steel Poppers (gleaming bullet-spattered steel!)
for px, pz in ((-0.4, 6.6), (3.6, 14.2), (-3.8, 12.8), (1.6, 20.4)):
    add_box(px, GY + 0.18, pz, 0.36, 0.36, 0.24, UV_STEEL, dynamic=False, collider=True)
    add_box(px, GY + 0.84, pz, 0.48, 0.94, 0.10, UV_GONG,  dynamic=True, mass=2.6, rest=0.38, extra_mask=COMP_TARGET)

# 11) Crisp 2m x 2m Tiled Concrete Shooting Range Floor (x=-8..+8, z=-6..+26 -> 256 texels/m!)
for gx in range(-4, 4):
    for gz in range(-3, 13):
        x0, x1 = gx * 2.0, (gx + 1) * 2.0
        z0, z1 = gz * 2.0, (gz + 1) * 2.0
        bv = n_vm_verts + len(w_pos)
        u0, v0, u1, v1 = UV_FLOOR
        for px, pz, uu, vv in ((x0, z0, u0, v1), (x0, z1, u0, v0), (x1, z1, u1, v0), (x1, z0, u1, v1)):
            w_pos.append((px, GY + 0.01, pz)); w_uv.append((uu, vv))
        w_faces.append((200, bv, bv+1, bv+2))
        w_faces.append((200, bv, bv+2, bv+3))

# ==============================================================================
# 5) Write OBJ, NSKL, and NECS Outputs!
# ==============================================================================
all_pos = vm_pos + w_pos
all_uv  = vm_uv  + w_uv
all_faces = vm_faces + w_faces
with open(OUT_OBJ, "w") as f:
    f.write(f"# P320 Tactical Pistol ({n_vm_verts} verts) + Realistic Shoothouse Gun Range\n")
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
    f.write(struct.pack("<4I2f2I", 0x5343454E, len(ecs_entities), n_dyn, 0, -9.81, GY, 0, 0))
    for cmask, bflags, v_start, v_count, (cx, cy, cz), inv_m, rest, (hx, hy, hz) in ecs_entities:
        f.write(struct.pack(
            "<4I 4f 4f 4f 4f 4f 4f",
            cmask, bflags, v_start, v_count,
            cx, cy, cz, 1.0,
            0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, inv_m,
            0.0, 0.0, 0.0, rest,
            hx, hy, hz, 0.0,
            100.0, 0.0, 0.0, 0.0,
        ))
print(f"Wrote {OUT_ECS}: {os.path.getsize(OUT_ECS)} B ({len(ecs_entities)} ECS entities: {n_dyn} dynamic, {len(ecs_entities)-n_dyn} static)")
