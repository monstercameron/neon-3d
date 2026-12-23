#!/usr/bin/env python3
"""
Build FPS P320 Tactical Pistol + Gloved Arms + Walkable 3D Shooting Range assets from assets/raw/pistol.glb:
  - assets/pistol_fps.obj     (31,373 viewmodel verts + walkable 3D tactical range world props!)
  - assets/pistol.skl         ("NSKL": 79 active joints, 5 clips: 0=Idle, 1=Walk, 2=Run, 3=Fire, 4=Reload)
  - assets/pistol_albedo.ppm  (2048x2048 4x2 HD PBR atlas: 7 P320/arms 512x1024 + Cell 7 HD range!)
  - assets/pistol_orm.ppm     (2048x2048 hand-tuned PBR AO / Roughness / Metalness)
  - assets/pistol_normal.ppm  (2048x2048 tangent-space TBN normal map with micro-relief)
"""
import json, math, os, struct, subprocess
import numpy as np

ROOT = "/home/cam/Desktop/neon-3d"
GLB_PATH = os.path.join(ROOT, "assets/raw/pistol.glb")
OUT_OBJ  = os.path.join(ROOT, "assets/pistol_fps.obj")
OUT_SKL  = os.path.join(ROOT, "assets/pistol.skl")
OUT_ALB  = os.path.join(ROOT, "assets/pistol_albedo.ppm")
OUT_ORM  = os.path.join(ROOT, "assets/pistol_orm.ppm")
OUT_NRM  = os.path.join(ROOT, "assets/pistol_normal.ppm")
OUT_ECS  = os.path.join(ROOT, "assets/pistol_range.ecs")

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

def mat4_inv(m):
    a = [[m[r*4+c] for c in range(4)] + [1.0 if r==c else 0.0 for c in range(4)] for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        for j in range(8): a[col][j] /= d
        for r in range(4):
            if r != col:
                f = a[r][col]
                for j in range(8): a[r][j] -= f * a[col][j]
    return [a[r][4+c] for r in range(4) for c in range(4)]

def mat4_pt(m, p):
    x, y, z = p
    return (m[0]*x+m[1]*y+m[2]*z+m[3], m[4]*x+m[5]*y+m[6]*z+m[7], m[8]*x+m[9]*y+m[10]*z+m[11])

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

# --- 1) Build 4x2 2048x2048 HD PBR Atlas (7 P320 PNGs @ 512x1024 + Cell 7 HD Tactical Range!) ---
ATLAS_SZ = 2048
CELL_W, CELL_H = 512, 1024
alb_atlas = np.zeros((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)
orm_atlas = np.zeros((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)

# Material ORM presets (AO_base, Roughness, Metalness, Gamma_deepen) per cell 0..6:
# 0:mag, 1:frame, 2:slide, 3:sights, 4:arms, 5:shirt, 6:gloves
MAT_PBR = [
    (228,  48, 232, 1.15), # 0: blued machined steel magazine
    (232, 176,  18, 1.20), # 1: stippled matte dark-FDE tactical polymer frame
    (236,  38, 240, 1.15), # 2: DLC brushed gunmetal steel slide
    (255,  12, 180, 1.00), # 3: glowing tritium night sights (triggers emissive!)
    (238, 162,   0, 1.18), # 4: realistic forearm skin (rich, never washed out!)
    (230, 218,   0, 1.22), # 5: combat camo sleeve fabric
    (230, 152,  28, 1.22), # 6: Oakley hard-knuckle tactical leather/carbon gloves
]

def read_ppm_rgb_np(path, w, h):
    raw = open(path, "rb").read()
    i = 0; n = 0
    while n < 3:
        if raw[i] == 10: n += 1
        i += 1
    return np.frombuffer(raw[i:], dtype=np.uint8).reshape((h, w, 3))

for ii in range(7):
    im = g["images"][ii]
    bv = g["bufferViews"][im["bufferView"]]
    off = bv.get("byteOffset", 0)
    png_p = f"/tmp/pistol_tex_{ii}.png"
    ppm_p = f"/tmp/pistol_tex_{ii}_2k.ppm"
    open(png_p, "wb").write(bin_data[off : off + bv["byteLength"]])
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", png_p, "-vf", f"scale={CELL_W}:{CELL_H}:flags=lanczos", ppm_p], check=True)
    px = read_ppm_rgb_np(ppm_p, CELL_W, CELL_H).astype(np.float32)
    ao_b, rgh_b, met_b, gam = MAT_PBR[ii]
    if gam != 1.0:
        px = np.clip(((px / 255.0) ** gam) * 255.0, 0.0, 255.0)
    lum = (0.299 * px[..., 0] + 0.587 * px[..., 1] + 0.114 * px[..., 2]) / 255.0

    ao  = np.clip(ao_b - (1.0 - lum) * 52.0, 118.0, 255.0)
    rgh = np.full((CELL_H, CELL_W), float(rgh_b), dtype=np.float32)
    met = np.full((CELL_H, CELL_W), float(met_b), dtype=np.float32)

    if ii == 3: # Glowing green tritium 3-dot night sights!
        dot = lum > 0.35
        px[dot, 0] = 155.0; px[dot, 1] = 255.0; px[dot, 2] = 185.0
        ao[dot] = 255.0; rgh[dot] = 10.0; met[dot] = 160.0
    elif ii == 2: # DLC gunmetal slide: worn bright metal edges gleam!
        rgh = np.clip(rgh_b + (0.42 - lum) * 78.0, 22.0, 108.0)
    elif ii == 6: # Oakley gloves: dark carbon knuckle armor glossier, suede palm matte!
        rgh = np.clip(rgh_b - (lum - 0.25) * 48.0, 56.0, 212.0)
        knuckle = lum < 0.16
        met[knuckle] = 105.0
        rgh[knuckle] = 62.0

    met = np.where(met.astype(np.uint8) == 118, 120.0, met)
    col = ii % 4; row = ii // 4
    ox = col * CELL_W; oy = row * CELL_H
    alb_atlas[oy:oy+CELL_H, ox:ox+CELL_W] = px.astype(np.uint8)
    orm_atlas[oy:oy+CELL_H, ox:ox+CELL_W, 0] = ao.astype(np.uint8)
    orm_atlas[oy:oy+CELL_H, ox:ox+CELL_W, 1] = rgh.astype(np.uint8)
    orm_atlas[oy:oy+CELL_H, ox:ox+CELL_W, 2] = met.astype(np.uint8)

# --- Cell 7 (x=1536..2047, y=1024..2047 -> 512x1024): Photorealistic HD Shooting Range Materials! ---
def value_noise_2d(h, w, freqs, seed=1337):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for f, amp in freqs:
        gh, gw = max(2, h // f), max(2, w // f)
        g0 = rng.random((gh, gw), dtype=np.float32)
        ys = (np.arange(h, dtype=np.float32) / f)
        xs = (np.arange(w, dtype=np.float32) / f)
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

# Sub-zone A (x=1536..2047, y=1024..1535 -> 512x512): Poured Architectural Dark Concrete (Floor/Columns/Walls)
nc = value_noise_2d(512, 512, [(64, 0.40), (24, 0.28), (8, 0.20), (3, 0.12)], seed=42)
yy, xx = np.mgrid[0:512, 0:512]
seam_f = np.ones((512, 512), dtype=np.float32)
seam_f[(yy < 3) | (yy > 508) | (xx < 3) | (xx > 508) | ((yy >= 254) & (yy <= 257)) | ((xx >= 254) & (xx <= 257))] = 0.58
# Subtle architectural tie-rod dimples
for ty in (128, 384):
    for tx in (128, 384):
        d2 = (xx - tx)**2 + (yy - ty)**2
        seam_f[d2 < 36] *= 0.62
base_c = (74.0 + nc * 46.0) * seam_f
alb_atlas[1024:1536, 1536:2048, 0] = np.clip(base_c * 1.00, 0, 255).astype(np.uint8)
alb_atlas[1024:1536, 1536:2048, 1] = np.clip(base_c * 0.99, 0, 255).astype(np.uint8)
alb_atlas[1024:1536, 1536:2048, 2] = np.clip(base_c * 0.97, 0, 255).astype(np.uint8)
orm_atlas[1024:1536, 1536:2048, 0] = np.clip(225.0 * seam_f - (1.0 - nc) * 35.0, 90, 255).astype(np.uint8)
orm_atlas[1024:1536, 1536:2048, 1] = np.clip(175.0 + (1.0 - nc) * 52.0, 145, 238).astype(np.uint8)
orm_atlas[1024:1536, 1536:2048, 2] = 6

# Sub-zone B (x=1536..1791, y=1536..1791 -> 256x256): Concrete Cover Barrier w/ Sleek Industrial Top Trim
nb = value_noise_2d(256, 256, [(32, 0.42), (12, 0.30), (4, 0.18), (2, 0.10)], seed=77)
by, bx = np.mgrid[0:256, 0:256]
bseam = np.ones((256, 256), dtype=np.float32)
bseam[(by < 4) | (by > 251) | (bx < 4) | (bx > 251)] = 0.60
# Dark weathered concrete base
bc = (82.0 + nb * 48.0) * bseam
b_alb = np.stack([bc, bc*0.99, bc*0.96], axis=-1)
b_orm = np.stack([222.0*bseam, 192.0 + (1.0-nb)*40.0, np.full((256,256), 10.0)], axis=-1)
# Refined sleek industrial caution stripe ONLY along top lip (y=12..34)
stripe_band = (by >= 12) & (by <= 34)
diag = ((bx + by) // 18) % 2 == 0
yel = stripe_band & diag
blk = stripe_band & (~diag)
b_alb[yel] = np.stack([195.0 + nb[yel]*25.0, 142.0 + nb[yel]*20.0, 22.0 + nb[yel]*8.0], axis=-1)
b_alb[blk] = np.stack([28.0 + nb[blk]*16.0, 30.0 + nb[blk]*16.0, 32.0 + nb[blk]*16.0], axis=-1)
b_orm[stripe_band, 1] = 132.0
alb_atlas[1536:1792, 1536:1792] = np.clip(b_alb, 0, 255).astype(np.uint8)
orm_atlas[1536:1792, 1536:1792] = np.clip(b_orm, 0, 255).astype(np.uint8)

# Sub-zone C (x=1536..1791, y=1792..2047 -> 256x256): Military Olive-Drab Stamped Steel Ammo Crate
nk = value_noise_2d(256, 256, [(24, 0.45), (8, 0.30), (3, 0.25)], seed=99)
cy, cx = np.mgrid[0:256, 0:256]
border = (cx < 16) | (cx > 239) | (cy < 16) | (cy > 239)
rib = ((cy % 32) < 6) & (~border)
latch = ((cy > 96) & (cy < 160)) & ((cx < 26) | (cx > 229))
c_alb = np.stack([52.0 + nk*18.0, 64.0 + nk*22.0, 44.0 + nk*14.0], axis=-1)
c_orm = np.stack([220.0 - (1.0-nk)*30.0, 136.0 + (1.0-nk)*36.0, np.full((256,256), 72.0)], axis=-1)
c_alb[rib] *= 1.18
c_orm[rib, 1] = 104.0
c_alb[border] = np.stack([36.0 + nk[border]*14.0, 40.0 + nk[border]*14.0, 36.0 + nk[border]*14.0], axis=-1)
c_orm[border, 1] = 74.0; c_orm[border, 2] = 205.0
c_alb[latch] = np.stack([88.0, 92.0, 96.0], axis=-1)
c_orm[latch, 1] = 52.0; c_orm[latch, 2] = 235.0
# Subtle yellow stencil bar across top panel
stnc = (cy >= 44) & (cy <= 54) & (cx >= 52) & (cx <= 204)
c_alb[stnc] = np.array([196.0, 168.0, 62.0])
alb_atlas[1792:2048, 1536:1792] = np.clip(c_alb, 0, 255).astype(np.uint8)
orm_atlas[1792:2048, 1536:1792] = np.clip(c_orm, 0, 255).astype(np.uint8)

# Sub-zone D (x=1792..2047, y=1536..2047 -> 256x512): High-Res Tactical Shooting Target!
ty, tx = np.mgrid[0:512, 0:256]
nt = value_noise_2d(512, 256, [(16, 0.5), (4, 0.5)], seed=202)
t_alb = np.stack([42.0 + nt*14.0, 46.0 + nt*14.0, 52.0 + nt*14.0], axis=-1) # dark steel backing
t_orm = np.stack([215.0 + nt*20.0, np.full((512,256), 76.0), np.full((512,256), 210.0)], axis=-1)
# Clean off-white heavy paper target sheet (inset 14px)
paper = (tx >= 14) & (tx <= 241) & (ty >= 18) & (ty <= 493)
t_alb[paper] = np.stack([218.0 + nt[paper]*14.0, 214.0 + nt[paper]*14.0, 202.0 + nt[paper]*14.0], axis=-1)
t_orm[paper, 1] = 205.0; t_orm[paper, 2] = 4.0
# Concentric razor-sharp bullseye rings centered at (128, 224)
dx = (tx - 128.0) / 96.0
dy = (ty - 224.0) / 145.0
rr = np.sqrt(dx*dx + dy*dy)
ring_outer = paper & (rr < 0.94) & (rr >= 0.68)
ring_mid   = paper & (rr < 0.68) & (rr >= 0.42)
ring_inner = paper & (rr < 0.42) & (rr >= 0.17)
ring_bull  = paper & (rr < 0.17)
# Subtle crisp ring borders
ring_line  = paper & ((np.abs(rr - 0.94) < 0.014) | (np.abs(rr - 0.68) < 0.014) | (np.abs(rr - 0.42) < 0.014) | (np.abs(rr - 0.17) < 0.014) | (np.abs(rr - 0.06) < 0.012))
t_alb[ring_mid]  = np.array([30.0, 34.0, 40.0])
t_alb[ring_bull] = np.array([216.0, 32.0, 28.0])
t_orm[ring_bull, 1] = 140.0
t_alb[ring_line] = np.array([18.0, 20.0, 22.0])
# Crosshair ticks on target
tick = paper & (rr < 0.94) & (((np.abs(tx - 128) <= 1) & (rr > 0.07)) | ((np.abs(ty - 224) <= 1) & (rr > 0.07)))
t_alb[tick] = np.where(ring_mid[tick, None], np.array([205.0, 205.0, 200.0]), np.array([45.0, 48.0, 52.0]))
alb_atlas[1536:2048, 1792:2048] = np.clip(t_alb, 0, 255).astype(np.uint8)
orm_atlas[1536:2048, 1792:2048] = np.clip(t_orm, 0, 255).astype(np.uint8)

with open(OUT_ALB, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(alb_atlas.tobytes())
with open(OUT_ORM, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(orm_atlas.tobytes())

# Synthesize 2048x2048 Tangent-Space Normal Map via vectorized Sobel luminance + fine tactile micro-relief!
lum_map = (0.299*alb_atlas[...,0].astype(np.float32) + 0.587*alb_atlas[...,1].astype(np.float32) + 0.114*alb_atlas[...,2].astype(np.float32)) / 255.0
gx = (np.roll(lum_map, -1, axis=1) - np.roll(lum_map, 1, axis=1)) * 2.25
gy = (np.roll(lum_map, -1, axis=0) - np.roll(lum_map, 1, axis=0)) * 2.25
# Fine polymer stippling on frame (Cell 1: x=512..1023, y=0..1023)
py_g, px_g = np.mgrid[0:CELL_H, 0:CELL_W]
stip = np.where(((px_g ^ py_g) & 1) != 0, 0.16, -0.16).astype(np.float32)
gx[0:CELL_H, CELL_W:2*CELL_W] += stip
gy[0:CELL_H, CELL_W:2*CELL_W] -= stip
# Woven twill fabric micro-grain on sleeves (Cell 5) & Oakley gloves (Cell 6)
tw_x = np.where((px_g & 2) != 0, 0.12, -0.12).astype(np.float32)
tw_y = np.where((py_g & 2) != 0, 0.12, -0.12).astype(np.float32)
for ox in (CELL_W, 2*CELL_W):
    gx[CELL_H:2*CELL_H, ox:ox+CELL_W] += tw_x
    gy[CELL_H:2*CELL_H, ox:ox+CELL_W] += tw_y

nx, ny, nz = -gx, -gy, np.ones_like(gx)
inv_n = 1.0 / np.sqrt(nx*nx + ny*ny + nz*nz)
nrm_atlas = np.empty((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.uint8)
nrm_atlas[..., 0] = np.clip(128.0 + nx * inv_n * 127.0, 0, 255).astype(np.uint8)
nrm_atlas[..., 1] = np.clip(128.0 + ny * inv_n * 127.0, 0, 255).astype(np.uint8)
nrm_atlas[..., 2] = np.clip(128.0 + nz * inv_n * 127.0, 0, 255).astype(np.uint8)
with open(OUT_NRM, "wb") as f: f.write(f"P6\n{ATLAS_SZ} {ATLAS_SZ}\n255\n".encode()); f.write(nrm_atlas.tobytes())
print(f"Wrote {ATLAS_SZ}x{ATLAS_SZ} HD PBR atlas: {OUT_ALB}, {OUT_ORM}, {OUT_NRM}")

# --- 2) Compact Active Skeleton Joints (79 / 142 -> 0..78, fits in 4 KiB L1d!) ---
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
print(f"Compacted active joints: {n_joints} (matrix frame size = {n_joints*48} B <= 4096 B L1d!)")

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

# Viewmodel transform: reflect X (right-handed pistol -> right side of screen!), scale 0.00050, nudge slightly down/forward!
VM_S = 0.00050
M_vm = [
    -VM_S,  0.0,  0.0,  0.10,   # right side of crosshair (+X = right!)
     0.0,  VM_S,  0.0,  0.015,  # crisp eye-line framing showing slide + Oakley gloves!
     0.0,   0.0, VM_S,  0.05,   # comfortably in front of near plane!
     0.0,   0.0,  0.0,  1.0,
]

# Combine all 8 P320 + Arms meshes with UV remapped into their exact 4x2 atlas cell!
vm_pos = []
vm_uv  = []
vm_skin = []
vm_faces = [] # (obj_id, a, b, c)

for mi, m in enumerate(g["meshes"]):
    p = m["primitives"][0]
    mat_id = p.get("material", 0)
    col = mat_id % 4; row = mat_id // 4
    u0 = (col * CELL_W + 4.0) / ATLAS_SZ; uw = (CELL_W - 8.0) / ATLAS_SZ
    v0 = (row * CELL_H + 4.0) / ATLAS_SZ; vh = (CELL_H - 8.0) / ATLAS_SZ
    base_v = len(vm_pos)
    pos = read_acc(p["attributes"]["POSITION"])
    uv  = read_acc(p["attributes"]["TEXCOORD_0"])
    jnt = read_acc(p["attributes"]["JOINTS_0"])
    wgt = read_acc(p["attributes"]["WEIGHTS_0"])
    idx = [x[0] for x in read_acc(p["indices"])]
    for pt, t_uv, j4, w4 in zip(pos, uv, jnt, wgt):
        vm_pos.append(pt)
        u_wrap = t_uv[0] % 1.0
        v_wrap = t_uv[1] % 1.0
        vm_uv.append((u0 + u_wrap * uw, v0 + v_wrap * vh))
        ws = sum(w4) or 1.0
        pairs = [(orig_to_compact.get(j, 0), max(0.0, w/ws)) for j, w in zip(j4, w4)]
        wi = [int(round(w * 255.0)) for _, w in pairs]
        diff = 255 - sum(wi)
        if diff != 0:
            mk = max(range(4), key=lambda k: wi[k])
            wi[mk] = max(0, min(255, wi[mk] + diff))
        vm_skin.append((pairs[0][0], pairs[1][0], pairs[2][0], pairs[3][0], wi[0], wi[1], wi[2], wi[3]))
    # Swap winding (a, c, b) because M_vm reflects X (-VM_S) to convert glTF right-handed -> screen left-handed!
    # obj_id = mat_id (so sights = obj_id 3, easy to identify!)
    for k in range(0, len(idx), 3):
        vm_faces.append((mat_id, base_v + idx[k], base_v + idx[k+2], base_v + idx[k+1]))

n_vm_verts = len(vm_pos)
print(f"Viewmodel P320 + Arms: {n_vm_verts} verts, {len(vm_faces)} tris")

# --- 3) Sample 5 Real FPS Skeletal Animation Clips: 0=Idle, 1=Walk, 2=Run, 3=Fire, 4=Reload ---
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

# Base idle world matrices (evaluated once!)
w_idle = sample_anim_frame(4, 0.0)
idle_jmats = [mat4_mul(w_idle[all_joints[oj]], all_ibms[oj]) for oj in active_orig]

def apply_vm_overlay(jmats, M_overlay):
    M_top = mat4_mul(M_overlay, M_vm)
    return [mat4_mul(M_top, m) for m in jmats]

clip_meta = []
all_frames = []

# Clip 0: Idle (subtle tactical breathing, 30 frames / 2.0s @ 15Hz)
st = len(all_frames); nf = 30
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(0.008*math.sin(ph), 0.006*math.cos(ph*0.5), 0.004*math.sin(ph),
                      0.004*math.cos(ph*0.5), 0.007*math.sin(ph), 0.0)
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 15.0, 0))

# Clip 1: Walk (rhythmic figure-8 FPS stride bob, 36 frames / 0.60s @ 60Hz)
st = len(all_frames); nf = 36
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(0.018*math.sin(2*ph), 0.022*math.sin(ph), -0.028*math.sin(ph),
                      0.024*math.sin(ph), -0.022*abs(math.sin(ph)) + 0.008, -0.012*math.cos(2*ph))
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 60.0, 0))

# Clip 2: Run (Shift tactical sprint! Angled inward cant + energetic pump, 30 frames / 0.50s @ 60Hz)
st = len(all_frames); nf = 30
for i in range(nf):
    ph = (i / nf) * 2.0 * math.pi
    ov = mat4_rot_xyz(-0.18 + 0.045*math.sin(2*ph), -0.34 + 0.055*math.sin(ph), 0.24 + 0.06*math.sin(ph),
                      -0.06 + 0.042*math.sin(ph), -0.095 + 0.035*math.cos(2*ph), -0.04 + 0.02*math.sin(ph))
    all_frames.append(apply_vm_overlay(idle_jmats, ov))
clip_meta.append((st, nf, 60.0, 0))

# Clip 3: Fire (real glTF 'fire1' blowback recoil 0.00..0.46s, 28 frames @ 60Hz!)
st = len(all_frames); nf = 28; dur = 0.46
for i in range(nf):
    t = (i / (nf - 1)) * dur
    w = sample_anim_frame(1, t)
    jm = [mat4_mul(w[all_joints[oj]], all_ibms[oj]) for oj in active_orig]
    all_frames.append(apply_vm_overlay(jm, mat4_id()))
clip_meta.append((st, nf, 60.0, 0))

# Clip 4: Reload (real glTF 'reload_empty' two-handed tactical reload 3.16s, 95 frames @ 30Hz!)
st = len(all_frames); nf = 95; dur = 3.1667
for i in range(nf):
    t = (i / (nf - 1)) * dur
    w = sample_anim_frame(5, t)
    jm = [mat4_mul(w[all_joints[oj]], all_ibms[oj]) for oj in active_orig]
    all_frames.append(apply_vm_overlay(jm, mat4_id()))
clip_meta.append((st, nf, 30.0, 0))

print(f"Sampled 5 FPS clips: {[ (i, m[1], m[2]) for i, m in enumerate(clip_meta) ]}, total frames={len(all_frames)}")

# --- 4) Append Walkable 3D Tactical Shooting Range Arena + SoA ECS Entities ("NECS") ---
# Floor sits at y = -1.25 in showroom coordinates! So ground_y = -1.25; eye standing = +0.40 (1.65m above floor), crouch = -0.35 (0.90m)!
GY = -1.25
w_pos = []
w_uv  = []
w_faces = []
ecs_entities = [] # list of (comp_mask, body_flags, v_start, v_count, (cx,cy,cz), inv_mass, rest, (hx,hy,hz))

COMP_TRANSFORM = 1
COMP_RIGIDBODY = 2
COMP_COLLIDER  = 4
COMP_MESH      = 8
COMP_TARGET    = 16

def add_box(cx, cy, cz, sx, sy, sz, u0, v0, u1, v1, obj_id=200, dynamic=False, mass=4.0, rest=0.28, is_target=False, collider=True):
    v_start = n_vm_verts + len(w_pos)
    hx, hy, hz = sx*0.5, sy*0.5, sz*0.5
    corners = [
        (cx-hx, cy-hy, cz-hz), (cx+hx, cy-hy, cz-hz), (cx+hx, cy+hy, cz-hz), (cx-hx, cy+hy, cz-hz),
        (cx-hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz+hz), (cx+hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz+hz),
    ]
    # 6 outward faces (CCW in our left-handed engine so front-facing normals point OUTWARD!)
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
            w_pos.append(corners[ci])
            w_uv.append(ui)
        w_faces.append((obj_id, bv, bv+1, bv+2))
        w_faces.append((obj_id, bv, bv+2, bv+3))
    v_count = (n_vm_verts + len(w_pos)) - v_start
    if collider:
        cmask = COMP_TRANSFORM | COMP_COLLIDER | COMP_MESH | (COMP_RIGIDBODY if dynamic else 0) | (COMP_TARGET if is_target else 0)
        bflags = 1 if dynamic else 0
        inv_m = (1.0 / mass) if dynamic else 0.0
        ecs_entities.append((cmask, bflags, v_start, v_count, (cx, cy, cz), inv_m, rest, (hx, hy, hz)))

# UV rectangles inside Cell 7 (x=1536..2047, y=1024..2047) with 4-texel bilinear gutter!
UV_FLOOR   = (1540/ATLAS_SZ, 1028/ATLAS_SZ, 2044/ATLAS_SZ, 1532/ATLAS_SZ) # clean poured architectural concrete
UV_BARRIER = (1540/ATLAS_SZ, 1540/ATLAS_SZ, 1788/ATLAS_SZ, 1788/ATLAS_SZ) # cover barrier w/ subtle top caution trim
UV_CRATE   = (1540/ATLAS_SZ, 1796/ATLAS_SZ, 1788/ATLAS_SZ, 2044/ATLAS_SZ) # military olive-drab steel crate
UV_TARGET  = (1796/ATLAS_SZ, 1540/ATLAS_SZ, 2044/ATLAS_SZ, 2044/ATLAS_SZ) # crisp high-res bullseye target!

# --- STATIC SOLID ECS ENTITIES (Concrete Cover Barriers, Columns, Gantry Beams, Backstop) ---
add_box(-2.4, GY + 0.58,  3.2, 2.4, 1.16, 0.45, *UV_BARRIER)
add_box( 2.6, GY + 0.58,  4.8, 2.4, 1.16, 0.45, *UV_BARRIER)
add_box(-0.2, GY + 0.52,  7.2, 2.8, 1.04, 0.45, *UV_BARRIER)
add_box(-4.2, GY + 0.58, 10.5, 2.6, 1.16, 0.45, *UV_BARRIER)
add_box( 4.0, GY + 0.58, 11.2, 2.6, 1.16, 0.45, *UV_BARRIER)

for cx in (-7.2, 7.2):
    for cz in (2.0, 9.0, 16.0, 23.0):
        add_box(cx, GY + 2.4, cz, 0.95, 4.8, 0.95, *UV_FLOOR)
for cz in (9.0, 16.0, 23.0):
    add_box(0.0, GY + 4.75, cz, 15.2, 0.55, 0.65, *UV_FLOOR, collider=False)
for bx in (-6.0, -2.0, 2.0, 6.0):
    add_box(bx, GY + 2.2, 25.5, 4.0, 4.4, 0.8, *UV_FLOOR)

# --- DYNAMIC JOLT RIGID-BODY ECS ENTITIES (Shoot, Push, Tumble, Bounce & Stack!) ---
# 1) Right-Lane 6-Crate Pyramid (3-2-1 stacked olive-drab steel ammo crates -> blast the base to collapse!)
S = 0.72
for bx in (1.75, 2.52, 3.29):
    add_box(bx, GY + S*0.5,       3.1, S, S, S, *UV_CRATE, dynamic=True, mass=3.2, rest=0.28)
for bx in (2.13, 2.91):
    add_box(bx, GY + S*1.5 + 0.005, 3.1, S, S, S, *UV_CRATE, dynamic=True, mass=2.8, rest=0.28)
add_box(2.52,   GY + S*2.5 + 0.010, 3.1, S, S, S, *UV_CRATE, dynamic=True, mass=2.4, rest=0.30)

# 2) Center-Lane 2-Crate Stack (right in center sightline in front of cover!)
add_box( 0.55, GY + 0.36, 4.5, 0.72, 0.72, 0.72, *UV_CRATE, dynamic=True, mass=3.0, rest=0.28)
add_box( 0.55, GY + 1.09, 4.5, 0.68, 0.68, 0.68, *UV_CRATE, dynamic=True, mass=2.4, rest=0.30)

# 3) Left-Lane 3-Crate Tower (push with Shift+W or shoot apart!)
add_box(-3.6, GY + 0.40, 2.5, 0.80, 0.80, 0.80, *UV_CRATE, dynamic=True, mass=3.5, rest=0.26)
add_box(-3.6, GY + 1.21, 2.5, 0.72, 0.72, 0.72, *UV_CRATE, dynamic=True, mass=2.8, rest=0.28)
add_box(-3.6, GY + 1.94, 2.5, 0.64, 0.64, 0.64, *UV_CRATE, dynamic=True, mass=2.2, rest=0.32)

# 4) Mid-Range Domino Crate Pair
add_box(-2.8, GY + 0.42, 9.6, 0.84, 0.84, 0.84, *UV_CRATE, dynamic=True, mass=3.2, rest=0.28)
add_box(-2.8, GY + 1.27, 9.6, 0.76, 0.76, 0.76, *UV_CRATE, dynamic=True, mass=2.6, rest=0.28)

# 5) 5 Dynamic Knockdown Bullseye Shooting Targets on Static Posts!
for tx, tz in ((-1.8, 5.8), (1.9, 9.5), (-0.1, 14.5), (-3.8, 17.0), (3.6, 18.5)):
    add_box(tx, GY + 0.37, tz, 0.22, 0.74, 0.22, *UV_FLOOR, dynamic=False) # solid support pedestal
    add_box(tx, GY + 1.32, tz, 0.78, 1.14, 0.14, *UV_TARGET, dynamic=True, mass=1.8, rest=0.34, is_target=True) # dynamic knockdown target!

# Crisp 2m x 2m tiled architectural poured-concrete floor (16x20 grid -> uniform ~256 texels/m, zero near-plane dropout!)
for gx in range(-8, 8):
    for gz in range(-6, 14):
        x0, x1 = gx * 2.0, (gx + 1) * 2.0
        z0, z1 = gz * 2.0, (gz + 1) * 2.0
        bv = n_vm_verts + len(w_pos)
        u0, v0, u1, v1 = UV_FLOOR
        for px, pz, uu, vv in ((x0, z0, u0, v1), (x0, z1, u0, v0), (x1, z1, u1, v0), (x1, z0, u1, v1)):
            w_pos.append((px, GY + 0.01, pz))
            w_uv.append((uu, vv))
        w_faces.append((200, bv, bv+1, bv+2))
        w_faces.append((200, bv, bv+2, bv+3))

# Write assets/pistol_fps.obj
all_pos = vm_pos + w_pos
all_uv  = vm_uv  + w_uv
all_faces = vm_faces + w_faces
with open(OUT_OBJ, "w") as f:
    f.write(f"# P320 Tactical Pistol FPS Viewmodel ({n_vm_verts} verts) + Walkable 3D Tactical Range\n")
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

# Pad skin table for world vertices (joint 0, weight 0 -> never skinned anyway since v >= n_vm_verts!)
all_skin = vm_skin + [(0,0,0,0, 255,0,0,0)] * len(w_pos)
# Store n_vm_verts in header pad0 so the engine knows EXACTLY where viewmodel ends and 3D world begins!
with open(OUT_SKL, "wb") as f:
    f.write(struct.pack("<8I", 0x4E534B4C, n_joints, len(all_frames), len(all_pos), len(clip_meta), n_vm_verts, 0, 0))
    for st, nf, fps, flg in clip_meta:
        f.write(struct.pack("<IIfI", st, nf, fps, flg))
    for sk in all_skin:
        f.write(struct.pack("<8B", *sk))
    for fm in all_frames:
        for m in fm:
            f.write(struct.pack("<12f", *m[:12]))
print(f"Wrote {OUT_SKL}: {os.path.getsize(OUT_SKL)} bytes ({n_joints} joints, {len(all_frames)} frames, vm_verts={n_vm_verts})")

# Write binary SoA ECS scene file: assets/pistol_range.ecs ("NECS", 32B header + N * 112B 16B-aligned records!)
n_dyn = sum(1 for e in ecs_entities if e[1] != 0)
with open(OUT_ECS, "wb") as f:
    f.write(struct.pack("<4I2f2I", 0x5343454E, len(ecs_entities), n_dyn, 0, -9.81, GY, 0, 0))
    for cmask, bflags, v_start, v_count, (cx, cy, cz), inv_m, rest, (hx, hy, hz) in ecs_entities:
        f.write(struct.pack(
            "<4I 4f 4f 4f 4f 4f 4f",
            cmask, bflags, v_start, v_count,
            cx, cy, cz, 1.0,             # pos
            0.0, 0.0, 0.0, 1.0,          # unit quat identity
            0.0, 0.0, 0.0, inv_m,        # vel + inv_mass
            0.0, 0.0, 0.0, rest,         # ang_vel + restitution
            hx, hy, hz, 0.0,             # half_extents + shape(0=OBB)
            100.0, 0.0, 0.0, 0.0,        # hp + pad
        ))
print(f"Wrote {OUT_ECS}: {os.path.getsize(OUT_ECS)} bytes ({len(ecs_entities)} ECS entities: {n_dyn} dynamic rigid bodies, {len(ecs_entities)-n_dyn} static colliders)")
