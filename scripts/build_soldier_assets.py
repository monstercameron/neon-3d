#!/usr/bin/env python3
"""
Extract Three.js Mixamo Vanguard Soldier (assets/raw/Soldier.glb) into neon-3d assets:
  - assets/soldier.obj        (7,434 verts, 11,376 tris, bind-pose showroom-scaled, grounded y=0)
  - assets/soldier_albedo.ppm (512x512 P6 PPM diffuse texture)
  - assets/soldier_orm.ppm    (512x512 P6 PPM hand-tuned PBR AO / Roughness / Metalness)
  - assets/soldier.skl        ("NSKL" binary skeletal animation: 49 joints, 3 clips Run/Walk/Idle)
"""
import json, math, os, struct, subprocess

ROOT = "/home/cam/Desktop/neon-3d"
GLB_PATH = os.path.join(ROOT, "assets/raw/Soldier.glb")
OUT_OBJ  = os.path.join(ROOT, "assets/soldier.obj")
OUT_SKL  = os.path.join(ROOT, "assets/soldier.skl")
OUT_ALB  = os.path.join(ROOT, "assets/soldier_albedo.ppm")
OUT_ORM  = os.path.join(ROOT, "assets/soldier_orm.ppm")

# --- 4x4 row-major matrix & quaternion helpers ---
def mat4_id():
    return [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]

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

def mat4_from_colmajor(cm):
    # glTF MAT4 is column-major -> convert to row-major
    return [cm[c*4 + r] for r in range(4) for c in range(4)]

def mat4_inv(m):
    # Gauss-Jordan 4x4 inverse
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
    return (
        m[0]*x + m[1]*y + m[2]*z + m[3],
        m[4]*x + m[5]*y + m[6]*z + m[7],
        m[8]*x + m[9]*y + m[10]*z + m[11],
    )

def quat_slerp(q0, q1, t):
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0*x1 + y0*y1 + z0*z1 + w0*w1
    if dot < 0.0:
        dot = -dot
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
    if dot > 0.9995:
        rx, ry, rz, rw = x0 + t*(x1-x0), y0 + t*(y1-y0), z0 + t*(z1-z0), w0 + t*(w1-w0)
    else:
        th0 = math.acos(max(-1.0, min(1.0, dot)))
        th = th0 * t
        s0 = math.sin(th0 - th) / math.sin(th0)
        s1 = math.sin(th) / math.sin(th0)
        rx, ry, rz, rw = s0*x0 + s1*x1, s0*y0 + s1*y1, s0*z0 + s1*z1, s0*w0 + s1*w1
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
    out = []
    for i in range(acc["count"]):
        v = struct.unpack_from(fmt, bin_data, off + i*stride)
        out.append(v[0] if cn == 1 else v)
    return out

# --- Unified 49-joint skeleton (Skin 0 contains all Skin 1 joints too!) ---
skin0 = g["skins"][0]
skin1 = g["skins"][1]
joints = list(skin0["joints"])
n_joints = len(joints)
joint_node_to_idx = {nid: ji for ji, nid in enumerate(joints)}
skin1_remap = [joint_node_to_idx[nid] for nid in skin1["joints"]]
ibms = [mat4_from_colmajor(m) for m in read_acc(skin0["inverseBindMatrices"])]

# Node hierarchy
n_nodes = len(g["nodes"])
parent = [-1] * n_nodes
for ni, n in enumerate(g["nodes"]):
    for ch in n.get("children", []):
        parent[ch] = ni

base_t = [tuple(n.get("translation", [0.0, 0.0, 0.0])) for n in g["nodes"]]
base_r = [tuple(n.get("rotation",    [0.0, 0.0, 0.0, 1.0])) for n in g["nodes"]]
base_s = [tuple(n.get("scale",       [1.0, 1.0, 1.0])) for n in g["nodes"]]

def eval_world_mats(node_t, node_r, node_s):
    local = [mat4_from_trs(node_t[i], node_r[i], node_s[i]) for i in range(n_nodes)]
    world = [None] * n_nodes
    def get_w(i):
        if world[i] is not None: return world[i]
        p = parent[i]
        world[i] = local[i] if p < 0 else mat4_mul(get_w(p), local[i])
        return world[i]
    for i in range(n_nodes): get_w(i)
    return world

# Bind-pose world transform of mesh node (node 1 = vanguard_Mesh, child of node 0 Character)
bind_world = eval_world_mats(base_t, base_r, base_s)
M_char = bind_world[0] # converts Z-up cm -> Y-up meters (height ~1.83m, facing -Z!)

# Combine mesh 0 (vanguard_Mesh) + mesh 1 (vanguard_visor)
raw_pos = []
raw_uv  = []
raw_skin = [] # (j0,j1,j2,j3, w0,w1,w2,w3)
faces = []    # (obj_id, v0, v1, v2)

for mi, (remap, obj_id) in enumerate([(None, 0), (skin1_remap, 1)]):
    prim = g["meshes"][mi]["primitives"][0]
    base_v = len(raw_pos)
    pos = read_acc(prim["attributes"]["POSITION"])
    uv  = read_acc(prim["attributes"]["TEXCOORD_0"])
    jnt = read_acc(prim["attributes"]["JOINTS_0"])
    wgt = read_acc(prim["attributes"]["WEIGHTS_0"])
    idx = read_acc(prim["indices"])
    for p, t_uv, j4, w4 in zip(pos, uv, jnt, wgt):
        raw_pos.append(p)
        raw_uv.append(t_uv)
        if remap is not None:
            j4 = tuple(remap[j] for j in j4)
        ws = sum(w4) or 1.0
        wn = [max(0.0, w / ws) for w in w4]
        # Quantize to u8 summing to EXACTLY 255!
        wi = [int(round(w * 255.0)) for w in wn]
        diff = 255 - sum(wi)
        if diff != 0:
            mi_k = max(range(4), key=lambda k: wi[k])
            wi[mi_k] = max(0, min(255, wi[mi_k] + diff))
        raw_skin.append((j4[0], j4[1], j4[2], j4[3], wi[0], wi[1], wi[2], wi[3]))
    for k in range(0, len(idx), 3):
        faces.append((obj_id, base_v + idx[k], base_v + idx[k+1], base_v + idx[k+2]))

# Showroom transform: M_showroom = Scale(1.48) * M_char -> ~2.71 showroom units tall, feet at y=0, facing -Z!
SHOW_SCALE = 1.48
M_scale = [SHOW_SCALE,0,0,0, 0,SHOW_SCALE,0,0, 0,0,SHOW_SCALE,0, 0,0,0,1]
M_bind_to_show = mat4_mul(M_scale, M_char)
M_show_to_bind = mat4_inv(M_bind_to_show)

show_pos = [mat4_pt(M_bind_to_show, p) for p in raw_pos]
ys = [p[1] for p in show_pos]
xs = [p[0] for p in show_pos]
zs = [p[2] for p in show_pos]
print(f"Bind showroom bounds: X:[{min(xs):.3f}, {max(xs):.3f}] Y:[{min(ys):.3f}, {max(ys):.3f}] Z:[{min(zs):.3f}, {max(zs):.3f}]")

# Write assets/soldier.obj (bind-pose vertices in showroom coordinates, 1-to-1 v & vt!)
with open(OUT_OBJ, "w") as f:
    f.write("# Vanguard Soldier (Three.js / Mixamo) — 7434 verts, 11376 tris, 49 joints\n")
    for x, y, z in show_pos:
        f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
    for u, v in raw_uv:
        f.write(f"vt {u:.5f} {v:.5f}\n")
    cur_obj = -1
    for oid, a, b, c in faces:
        if oid != cur_obj:
            f.write(f"o soldier_part_{oid}\n")
            cur_obj = oid
        f.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
print(f"Wrote {OUT_OBJ}: {len(show_pos)} verts, {len(faces)} tris")

# --- Sample 3 looping skeletal animation clips: Run (1), Walk (3), Idle (0) @ 60 Hz! ---
CLIP_ORDER = [("Run", 1), ("Walk", 3), ("Idle", 0)]
TARGET_FPS = 60.0

def sample_clip(anim_idx):
    anim = g["animations"][anim_idx]
    samplers = []
    t_max = 0.0
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        times = read_acc(s["input"])
        vals  = read_acc(s["output"])
        if times[-1] > t_max: t_max = times[-1]
        samplers.append((ch["target"]["node"], ch["target"]["path"], times, vals))
    n_frames = max(2, int(round(t_max * TARGET_FPS)))
    # Measure min_y across sample frames to keep feet grounded!
    frames_mats = []
    min_foot_y = 1e9
    max_head_y = -1e9
    for fi in range(n_frames):
        t = (fi / n_frames) * t_max
        nt = list(base_t); nr = list(base_r); ns = list(base_s)
        for nid, path, times, vals in samplers:
            if t <= times[0]:
                v = vals[0]
            elif t >= times[-1]:
                v = vals[-1]
            else:
                # binary search
                lo, hi = 0, len(times) - 1
                while lo + 1 < hi:
                    mid = (lo + hi) >> 1
                    if times[mid] <= t: lo = mid
                    else: hi = mid
                dt = times[hi] - times[lo]
                a = (t - times[lo]) / dt if dt > 1e-8 else 0.0
                if path == "rotation":
                    v = quat_slerp(vals[lo], vals[hi], a)
                else:
                    v = vec3_lerp(vals[lo], vals[hi], a)
            if path == "translation": nt[nid] = v
            elif path == "rotation":  nr[nid] = v
            elif path == "scale":     ns[nid] = v
        w = eval_world_mats(nt, nr, ns)
        # Joint skinning matrix in showroom coordinates:
        #   M_skin[j] = M_scale * W[joint_j] * IBM[j] * inv(M_bind_to_show)
        # Wait: since W[joint_j] already includes node[0] (M_char), M_scale * W[joint_j] * IBM[j]
        # maps bind-mesh-local -> showroom world! Multiplying by M_show_to_bind on right maps
        # showroom-bind-pose (stored in soldier.obj) -> animated showroom world!
        jmats = []
        for ji, nid in enumerate(joints):
            m = mat4_mul(mat4_mul(M_scale, w[nid]), mat4_mul(ibms[ji], M_show_to_bind))
            jmats.append(m)
        frames_mats.append(jmats)
        # Spot-check animated vertical bounds on every 5th frame
        if fi % 5 == 0:
            for vi in range(0, len(show_pos), 17):
                p = show_pos[vi]
                j0,j1,j2,j3,w0,w1,w2,w3 = raw_skin[vi]
                py = 0.0
                for jj, ww in ((j0,w0),(j1,w1),(j2,w2),(j3,w3)):
                    if ww:
                        m = jmats[jj]
                        py += (ww / 255.0) * (m[4]*p[0] + m[5]*p[1] + m[6]*p[2] + m[7])
                if py < min_foot_y: min_foot_y = py
                if py > max_head_y: max_head_y = py
    print(f"  Clip '{anim['name']}': dur={t_max:.4f}s, frames={n_frames} @ {TARGET_FPS:.0f}Hz, Y:[{min_foot_y:.3f}, {max_head_y:.3f}]")
    return n_frames, TARGET_FPS, frames_mats

clip_meta = []
all_frames = []
for cname, aidx in CLIP_ORDER:
    start = len(all_frames)
    nf, fps, fmats = sample_clip(aidx)
    clip_meta.append((start, nf, fps, 0))
    all_frames.extend(fmats)

# Pack assets/soldier.skl ("NSKL"):
#   Header (32 B): magic, n_joints, n_frames_total, n_verts, n_clips, pad0, pad1, pad2
#   Clip table (n_clips * 16 B): u32 start_frame, u32 frame_count, f32 fps, u32 flags
#   Vertex skin table (n_verts * 8 B): u8 j0,j1,j2,j3, u8 w0,w1,w2,w3
#   Matrix frames (n_frames_total * n_joints * 48 B): 12 x f32 row-major mat3x4
with open(OUT_SKL, "wb") as f:
    f.write(struct.pack("<8I", 0x4E534B4C, n_joints, len(all_frames), len(show_pos), len(clip_meta), 0, 0, 0))
    for st, nf, fps, flg in clip_meta:
        f.write(struct.pack("<IIfI", st, nf, fps, flg))
    for sk in raw_skin:
        f.write(struct.pack("<8B", *sk))
    for fm in all_frames:
        for m in fm:
            f.write(struct.pack("<12f", *m[:12]))
print(f"Wrote {OUT_SKL}: {os.path.getsize(OUT_SKL)} bytes ({len(all_frames)} frames x {n_joints} joints)")

# --- Extract 512x512 Albedo + Synthesize Hand-Tuned PBR ORM from Diffuse + Normal Map ---
for i, im in enumerate(g["images"]):
    bv = g["bufferViews"][im["bufferView"]]
    off = bv.get("byteOffset", 0)
    open(f"/tmp/soldier_img{i}.jpg", "wb").write(bin_data[off : off + bv["byteLength"]])

subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/soldier_img1.jpg", "-vf", "scale=512:512:flags=lanczos", OUT_ALB], check=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/soldier_img0.jpg", "-vf", "scale=512:512:flags=lanczos", "/tmp/soldier_nrm.ppm"], check=True)

def read_ppm(path):
    raw = open(path, "rb").read()
    # Skip 3 header lines: P6\n512 512\n255\n
    idx = 0; nls = 0
    while nls < 3:
        if raw[idx] == 10: nls += 1
        idx += 1
    return raw[idx:]

alb_px = read_ppm(OUT_ALB)
nrm_px = read_ppm("/tmp/soldier_nrm.ppm")
orm_out = bytearray(512 * 512 * 3)

for y in range(512):
    for x in range(512):
        i = (y * 512 + x) * 3
        r, g_c, b = alb_px[i], alb_px[i+1], alb_px[i+2]
        nx = (nrm_px[i]   - 128.0) / 127.0
        ny = (nrm_px[i+1] - 128.0) / 127.0
        nz = (nrm_px[i+2] - 128.0) / 127.0
        lum = (0.299*r + 0.587*g_c + 0.114*b) / 255.0
        u = x / 512.0; v = y / 512.0

        # Cavity AO from normal map steepness + ambient dark crevices
        slope = min(1.0, math.sqrt(nx*nx + ny*ny))
        ao = int(max(90, min(255, 245 - slope * 95 - (1.0 - lum) * 35)))

        # 1) Cracked Reflective Helmet Visor UV region (U:0.02..0.17, V:0.15..0.28)
        if 0.020 <= u <= 0.170 and 0.150 <= v <= 0.280:
            rough = 18    # mirror-gloss smoked tactical glass!
            metal = 228   # high metallic dielectric reflection!
            ao    = 245
        # 2) Crimson red tactical unit stripes (high R, lower G/B) -> semi-gloss painted enamel
        elif r > 115 and r > g_c * 1.45 and r > b * 1.45:
            rough = 58
            metal = 85
        # 3) Desert-tan painted ceramic/composite armor plates (warm bright R>140, G>110)
        elif r > 135 and g_c > 105 and (r - b) > 25:
            rough = 74    # satin painted composite armor with crisp HDRI specular!
            metal = 76
        # 4) Cool blue-grey metallic steel trims, clasps, vents & chipped armor edges
        elif b >= r - 8 and lum > 0.22 and lum < 0.72:
            rough = 52    # brushed gunmetal steel!
            metal = 205
        # 5) Olive-green ballistic Kevlar mesh fabric
        elif g_c > r + 4 and g_c > b + 4:
            rough = 196   # matte woven fabric
            metal = 12
        # 6) Dark matte rubber boots, straps, undersuit & gloves
        else:
            rough = 185
            metal = 28

        # Never emit metal == 118 (reserved for multi-car fleet paint tint!)
        if metal == 118: metal = 120
        orm_out[i]   = ao
        orm_out[i+1] = rough
        orm_out[i+2] = metal

with open(OUT_ORM, "wb") as f:
    f.write(b"P6\n512 512\n255\n")
    f.write(orm_out)
print(f"Wrote {OUT_ALB} & {OUT_ORM} (512x512 hand-tuned Vanguard Soldier PBR!)")