"""Packer for .n3vt virtual textures (decoder: vt_load in emit_m1_hex.py).

File: "N3VT", u32 version, u32 size, u32 tiles | 1344 x (u32 offset, u32 bytes; 0 = not stored) | the same for the light probe (env_probe.py) | packed tiles | probe.
Tiles are 256x256 texels: 32x32 of the 8192 level, 16x16 of the 4096 level, 8x8 of the 2048 level. Each holds 64x64 blocks of 4x4 texels in
Morton order, back to back:  RGB0 RGB1 [16 x 2 bit] | AO,rough,metal 0 and 1 [16 x 2 bit] | nx0 nx1 [16 x 3 bit] | ny0 ny1 [16 x 3 bit] | h0 h1 [16 x 2 bit].
Version 2 is split so that neither file nears a git host's limit (GitHub refuses 100 MiB): tiles whose offset has bit 31 set are in <path>.2, about half
of them. Table and probe are in the first part. The engine opens both by itself; there is nothing to join or unpack.
Equal end points: no indices follow. About 2 bytes per texel for albedo + ORM + normal + height, unpacked at ~1 GB/s per core."""
import os, struct
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

PERM = np.zeros(16, int)
for _y in range(4):
    for _x in range(4): PERM[(_x & 1) | (_y & 1) << 1 | (_x & 2) << 1 | (_y & 2) << 2] = _y * 4 + _x
W2 = np.array([0, 21, 43, 64])

def blocks(a):
    h, w = a.shape[:2]; a = a.reshape(h // 4, 4, w // 4, 4, -1).transpose(0, 2, 1, 3, 4).reshape(h * w // 16, 16, -1); return a[:, PERM]
def pack_bits(idx, n):
    v = np.zeros(len(idx), np.uint64)
    for i in range(16): v |= idx[:, i].astype(np.uint64) << np.uint64(i * n)
    return v.view(np.uint8).reshape(-1, 8)[:, :2 * n]
def palette(e0, e1): return (e0[:, None] * (64 - W2)[None, :, None] + e1[:, None] * W2[None, :, None] + 32) >> 6
def fit(X):
    """Two end points per block along the principal axis, refined once by least squares -> e0, e1 (int), idx."""
    X = X.astype(np.float32); mu = X.mean(1, keepdims=True); D = X - mu; C = np.einsum("nij,nik->njk", D, D); v = np.sqrt(np.einsum("njj->nj", C)) + 1e-3; s_ = np.sign(C[np.arange(len(C)), np.argmax(v, 1)]); v = v * np.where(s_ == 0, 1, s_)
    for _ in range(4): v = np.einsum("njk,nk->nj", C, v); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    t = np.einsum("nij,nj->ni", D, v); lo, hi = t.min(1, keepdims=True), t.max(1, keepdims=True); w = np.round((t - lo) / np.maximum(hi - lo, 1e-6) * 3) / 3
    a, b, c = ((1 - w) ** 2).sum(1), ((1 - w) * w).sum(1), (w ** 2).sum(1); p, q = np.einsum("ni,nij->nj", 1 - w, X), np.einsum("ni,nij->nj", w, X); det = a * c - b * b; ok = det > 1e-3; det = np.where(ok, det, 1)[:, None]
    e0 = np.where(ok[:, None], (p * c[:, None] - q * b[:, None]) / det, mu[:, 0]); e1 = np.where(ok[:, None], (q * a[:, None] - p * b[:, None]) / det, mu[:, 0])
    e0, e1 = np.clip(np.round(e0), 0, 255).astype(int), np.clip(np.round(e1), 0, 255).astype(int); P = palette(e0, e1); return e0, e1, (((X[:, :, None] - P[:, None]) ** 2).sum(-1)).argmin(-1)
TOL = {4: (11, 32, 11, 8), 2: (6, 12, 4, 3), 1: (4, 8, 3, 2)}      # range within a block (albedo, AO + roughness, normal, height) that is stored as one value, per level
def pack_tile(alb, orm, nxy, hgt, s):
    tA, tO, tN, tH = TOL[s]
    A, O, N, H = blocks(alb), blocks(orm), blocks(nxy).astype(int), blocks(hgt)[..., 0].astype(int); n = len(A); out = np.zeros((n, 42), np.uint8); keep = np.ones((n, 42), bool)
    e0, e1, idx = fit(A); flat = (A.max(1).astype(int) - A.min(1)).max(1) <= tA; e = np.round(A.mean(1)).astype(int); e0[flat] = e[flat]; e1[flat] = e[flat]
    out[:, 0:3], out[:, 3:6], out[:, 6:10] = e0, e1, pack_bits(idx, 2); keep[:, 6:10] = (e0 != e1).any(1)[:, None]
    M = O[..., 2].astype(int); m0, m1 = M.min(1), M.max(1); e0, e1, idx = fit(O[..., :2]); var = m0 != m1                      # metal: the nearer end decides, so split the block by it
    if var.any():
        c1 = np.abs(M - m1[:, None]) < np.abs(M - m0[:, None]); X = O[..., :2].astype(np.float32); s1 = np.maximum(c1.sum(1), 1)[:, None]; s0 = np.maximum((~c1).sum(1), 1)[:, None]
        q0, q1 = np.round((X * ~c1[..., None]).sum(1) / s0).astype(int), np.round((X * c1[..., None]).sum(1) / s1).astype(int); e0 = np.where(var[:, None], q0, e0); e1 = np.where(var[:, None], q1, e1); idx = np.where(var[:, None], c1 * 3, idx)
    flat = ~var & ((O[..., :2].max(1).astype(int) - O[..., :2].min(1)).max(1) <= tO); e = np.round(O[..., :2].mean(1)).astype(int); e0[flat] = e[flat]; e1[flat] = e[flat]
    out[:, 10:12], out[:, 12], out[:, 13:15], out[:, 15], out[:, 16:20] = e0, m0, e1, m1, pack_bits(idx, 2); keep[:, 16:20] = ((e0 != e1).any(1) | var)[:, None]
    for c, o in ((0, 20), (1, 28)):
        v = N[..., c]; lo, hi = v.min(1), v.max(1); fl = hi - lo <= tN; mid = np.round(v.mean(1)).astype(int); lo, hi = np.where(fl, mid, lo), np.where(fl, mid, hi)
        out[:, o], out[:, o + 1], out[:, o + 2:o + 8] = lo, hi, pack_bits(np.round((v - lo[:, None]) * 7 / np.maximum(hi - lo, 1)[:, None]).clip(0, 7).astype(int), 3); keep[:, o + 2:o + 8] = (lo != hi)[:, None]
    lo, hi = H.min(1), H.max(1); fl = hi - lo <= tH; hi = np.where(fl, lo, hi)
    out[:, 36], out[:, 37], out[:, 38:42] = lo, hi, pack_bits(np.round((H - lo[:, None]) * 3 / np.maximum(hi - lo, 1)[:, None]).clip(0, 3).astype(int), 2); keep[:, 38:42] = (lo != hi)[:, None]
    return out[keep].tobytes()

_L = None
def _job(j):
    s, tx, ty = j; L = _L[s]; sl = np.s_[ty*256:(ty+1)*256, tx*256:(tx+1)*256]; a = {k: L[k][sl].copy() for k in ("alb", "orm", "nxy", "hgt")}; c = 32 * s                     # cells drawn coarser: enlarge the next level
    if s > 1:
        for cy in range(0, 256, c):
            for cx in range(0, 256, c):
                gy, gx = (ty * 256 + cy) // c, (tx * 256 + cx) // c
                if not L["have"][gy, gx]:
                    for q in (s // 2, s // 4):
                        if q and (_L[q]["have"][gy, gx] or q == 1):
                            f = s // q
                            for k in a: a[k][cy:cy+c, cx:cx+c] = _L[q][k][gy*32*q:(gy+1)*32*q, gx*32*q:(gx+1)*32*q].repeat(f, 0).repeat(f, 1)
                            break
    return pack_tile(a["alb"], a["orm"], a["nxy"], a["hgt"], s)
def write(path, levels):
    """levels: {4: 8192, 2: 4096, 1: 2048 texels} -> dict(alb, orm, nxy, hgt, have = 64x64 cells drawn at that density). A fine tile is stored if any of its cells was."""
    global _L; _L = levels; jobs = []
    for s, n in ((4, 32), (2, 16), (1, 8)):
        k = 64 // n
        for ty in range(n):
            for tx in range(n): jobs.append((s, tx, ty) if s == 1 or levels[s]["have"][ty*k:(ty+1)*k, tx*k:(tx+1)*k].any() else None)
    with ProcessPoolExecutor(min(12, os.cpu_count()), mp_context=mp.get_context("fork")) as ex: data = iter(list(ex.map(_job, [j for j in jobs if j], chunksize=4)))
    tiles = [next(data) if j else b"" for j in jobs]; per = [sum(map(len, tiles[a:b])) for a, b in ((0, 1024), (1024, 1280), (1280, None))]; save(path, tiles)
    print(f"Virtual texture {path}: {sum(1 for j in jobs if j)} tiles, {sum(per) / 1e6:.1f} MB in two parts (8192: {per[0] / 1e6:.1f}, 4096: {per[1] / 1e6:.1f}, 2048: {per[2] / 1e6:.1f})")
def save(path, tiles):
    """Header, table and the first half of the bytes -> path, the rest -> path.2."""
    half = sum(map(len, tiles)) // 2; off = [16 + (len(tiles) + 1) * 8, 0]; body = ([], []); table = []; done = 0
    for d in tiles:
        k = int(done >= half); done += len(d); table.append((off[k] | k << 31 if d else 0, len(d))); off[k] += len(d); body[k].append(d)
    with open(path, "wb") as f: f.write(struct.pack("<4sIII", b"N3VT", 2, 8192, len(tiles))); [f.write(struct.pack("<II", *t)) for t in table + [(0, 0)]]; f.write(b"".join(body[0]))
    with open(path + ".2", "wb") as f: f.write(b"".join(body[1]))
def add_probe(path, env):
    """Append (or replace) the light probe."""
    with open(path, "r+b") as f:
        n = struct.unpack("<4sIII", f.read(16))[3]; f.seek(16 + n * 8); off, size = struct.unpack("<II", f.read(8)); end = off if size else f.seek(0, 2); f.seek(end); f.truncate(); f.write(env.tobytes()); f.seek(16 + n * 8); f.write(struct.pack("<II", end, env.nbytes))
