"""HDR light probe of the shooting range: the finished scene mesh is rasterised onto a sphere around the firing line, lit by the lamps of
scripts/range_game.lua, and blurred into four roughness levels. The engine reads reflections and the light behind glass from it.
Stored in the .n3vt file: 4 levels x 128 rows (top = up) x 256 columns (azimuth from +z over +x) x f32 RGBA, linear radiance."""
import os, re
import numpy as np

EYE = np.array([0.0, 0.15, 4.6])                       # a little in front of the player, between the two tables, bench height + 0.5
ROUGH = (0.0, 0.30, 0.52, 0.74); W, H = 256, 128
AMB = np.array([(0.20, 0.22), (0.205, 0.235), (0.215, 0.27)])      # FPS_AMB of the renderer

def lamps(lua):
    """Static lamps: lamp(slot, x, height, z, reach, r, g, b) with every flicker factor at 1, plus the lit props."""
    out = []
    for m in re.finditer(r"^\s+lamp\((\d+), ([^)]*)\)", open(lua).read(), re.M):
        try: v = [eval(p, {"f": 1.0, "m": 1.0, "n": 1.0}) for p in m.group(2).split(",")]
        except NameError: continue
        out.append((np.array([v[0], v[1] - 1.25, v[2]]), v[3], np.array(v[4:7])))
    return out
def directions(w, h):
    u, v = (np.arange(w) + .5) / w, (np.arange(h) + .5) / h; a = u * 2 * np.pi; y = 1 - 2 * v; r = np.sqrt(1 - y * y)      # equal-area rows, as the lookup wants: v = (1 - y) / 2
    return np.stack([np.sin(a)[None] * r[:, None], np.repeat(y[:, None], w, 1), np.cos(a)[None] * r[:, None]], -1).astype(np.float32)

def capture(pos, uv, faces, alb, orm, lights, w=1024, h=512, eye=EYE):
    """-> h x w x 3 radiance. pos, uv: vertices, faces: index triples, alb / orm: uint8 atlas level."""
    P = np.asarray(pos, np.float32) - eye.astype(np.float32); T = np.asarray(uv, np.float32); F = np.asarray(faces, int); F = F[(P[F][..., 1] + eye[1] > -2.0).all(1)]
    D = directions(w, h); depth = np.full((h, w), 1e9, np.float32); tid = np.full((h, w), -1, int); A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    N = np.cross(B - A, C - A); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; d0 = (N * A).sum(1); E = np.stack([np.cross(A, B), np.cross(B, C), np.cross(C, A)], 1); sg = np.sign(np.einsum("ij,ij->i", np.cross(A, B), C))
    ctr = (A + B + C) / 3; dist = np.linalg.norm(ctr, axis=1); rad = np.maximum.reduce([np.linalg.norm(V - ctr, axis=1) for V in (A, B, C)]); u_c = np.arctan2(ctr[:, 0], ctr[:, 2]) / (2 * np.pi); y_c = ctr[:, 1] / np.maximum(dist, 1e-6)
    for i in np.where(sg != 0)[0]:
        s = rad[i] / dist[i]
        if s < .6 and abs(y_c[i]) < .8:                # small on the sphere: only its bounding rectangle
            ang = np.arcsin(s) * 1.05 + .01; el = np.arcsin(y_c[i]); y1, y0 = np.sin(min(el + ang, 1.57)), np.sin(max(el - ang, -1.57)); r0, r1 = int((1 - y1) / 2 * h), int((1 - y0) / 2 * h) + 2
            du = ang / max(np.cos(min(abs(el) + ang, 1.5)), .05) / (2 * np.pi); c0, c1 = int(np.floor((u_c[i] - du) * w)), int((u_c[i] + du) * w) + 2; cols = np.arange(c0, min(c1, c0 + w)) % w; rows = np.arange(max(r0, 0), min(r1, h))
        else: rows, cols = np.arange(h), np.arange(w)
        if not len(rows) or not len(cols): continue
        ix = np.ix_(rows, cols); d = D[ix]; dn = d @ N[i]; k = ((d @ E[i].T) * sg[i] >= 0).all(-1) & (np.abs(dn) > 1e-7)
        if not k.any(): continue
        t = np.where(k, d0[i] / np.where(k, dn, 1), 1e9); k &= (t > .02) & (t < depth[ix])
        if k.any(): q = depth[ix]; q[k] = t[k]; depth[ix] = q; q = tid[ix]; q[k] = i; tid[ix] = q
    hit = tid >= 0; i = tid[hit]; X = D[hit] * depth[hit][:, None]; n = N[i] * -np.sign((N[i] * D[hit]).sum(1))[:, None]
    a, b_, c = A[i], B[i], C[i]; v0, v1, v2 = b_ - a, c - a, X - a; d00, d01, d11, d20, d21 = [(p * q).sum(1) for p, q in ((v0, v0), (v0, v1), (v1, v1), (v2, v0), (v2, v1))]; de = d00 * d11 - d01 * d01 + 1e-20; g1, g2 = (d11 * d20 - d01 * d21) / de, (d00 * d21 - d01 * d20) / de
    t = T[F[i, 0]] * (1 - g1 - g2)[:, None] + T[F[i, 1]] * g1[:, None] + T[F[i, 2]] * g2[:, None]; S = alb.shape[0]; tx, ty = np.clip((t * S).astype(int), 0, S - 1).T
    al = (alb[ty, tx].astype(np.float32) / 255) ** 2; rg = orm[ty, tx, 1]; ao = orm[ty, tx, 0] / 255.0; Q = X + eye; hemi = .5 + .5 * n[:, 1:2]; E_ = (AMB[:, 0] + AMB[:, 1] * hemi) * ao[:, None]
    for p, r, col in lights:
        L = p - Q; d2 = (L * L).sum(1); at = np.maximum(0, 1 - d2 / (r * r)) ** 2 / (d2 + .65); E_ = E_ + .32 * (np.maximum(0, (L * n).sum(1)) / np.sqrt(d2 + 1e-6) * at)[:, None] * col
    lit = (rg < 40) & (al.sum(1) > 1.4); out = np.full((h, w, 3), .02, np.float32); out[hit] = al * E_ + al * ((1.1 + 5.2 * al[:, 2]) * lit)[:, None]; return out

def prefilter(img):
    """GGX lobes of growing width, each level normalised -> 4 x H x W x 4 float32."""
    f = img.shape[0] // H; base = img.reshape(H, f, W, f, 3).mean((1, 3)); out = [base]; s = img.shape[0] // 64; src = img.reshape(64, s, 128, s, 3).mean((1, 3)).reshape(-1, 3); sd = directions(128, 64).reshape(-1, 3)
    for r, w in zip(ROUGH[1:], (128, 128, 64)):
        D = directions(w, w // 2).reshape(-1, 3); a2 = r ** 4; res = np.empty((len(D), 3), np.float32)
        for k in range(0, len(D), 1024):
            c = np.clip(D[k:k+1024] @ sd.T, -1, 1); nh2 = (1 + c) / 2; m = np.where(c > 0, a2 / (1 + nh2 * (a2 - 1)) ** 2 * c, 0); res[k:k+1024] = m @ src / m.sum(1, keepdims=True)
        im = res.reshape(w // 2, w, 3)
        while im.shape[1] < W:                          # bilinear enlargement, wrapping around
            up = np.repeat(np.repeat(im, 2, 0), 2, 1); p = np.pad(up, ((1, 1), (0, 0), (0, 0)), mode="edge"); up = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4; im = (np.roll(up, 1, 1) + 2 * up + np.roll(up, -1, 1)) / 4
        out.append(im)
    return np.concatenate([np.stack(out), np.zeros((4, H, W, 1), np.float32)], -1).astype("<f4")
def bake(pos, uv, faces, alb, orm, lua): return prefilter(capture(pos, uv, faces, alb, orm, lamps(lua)))
