"""Banners for the NeDO cloth solver (scripts/emit_cloth.py): fabric constants and the "CLTH" chunk at the end of a .ecs file.

Chunk: magic, banners, bytes of weights, 0 | network weights | per banner: 0x400 bytes of header, then mass, x, y, z of the 16 x 24 grid."""
import math, struct
import numpy as np
import emit_cloth as E

# area density kg/m2, Lame constants N/m, bending J, response to the draught (dungeonflux, cloth_stage.rs; bending is softer here so that hanging banners keep their folds)
FABRIC = dict(velvet=(.22, 10., 20., 1.05e-4, 1.25), wool=(.26, 13., 24., 1.8e-4, 1.05), silk=(.11, 7.5, 15., 0.4e-4, 1.75),
              linen=(.17, 11., 21., 0.85e-4, 1.45), brocade=(.25, 14., 25., 1.55e-4, 1.10), leather=(.38, 22., 38., 3.6e-4, .65))
TETHER = 1.05                                             # no thread gets longer than this, measured from the rod
DAMPING, TURBULENCE, HZ, ITERATIONS = 0.9, 1.10, 60, 10

def banner(pos, yaw, w, h, fabric, uv, slack=.05, hem=.12, wall=-9., phase=0., folds=2.5):
    """pos = middle of the rod, yaw = direction it faces (0 = +z), uv = (u0, v0, u1, v1) as seen from the front (the world is left-handed, so u runs against local x), slack = how much wider the cloth is than its rod, hem = weight in the lower seam (kg/m), wall = local z it cannot pass."""
    dens, mu, lam, edge, gain = FABRIC[fabric]; NX, NY = E.NX, E.NY; dx, dy = w / (NX - 1), h / (NY - 1); A = .5 * dx * dy; dt = 1 / HZ
    hd = np.zeros(0x100, "<f4"); hi = hd.view("<u4")
    for n, v in dict(ox=pos[0], oy=pos[1], oz=pos[2], cosy=math.cos(yaw), siny=math.sin(yaw), wall=wall, idx=1 / dx, idy=1 / dy, mu=mu, lam=lam, lm=lam + mu, aidx=A / dx, aidy=A / dy,
                     k_diag=2 * edge * 3 * (dx * dx + dy * dy) / (2 * A), k_hor=2 * edge * 3 * dx * dx / (2 * A), k_ver=2 * edge * 3 * dy * dy / (2 * A), dt=dt, idt=HZ, dt2=dt * dt, idt2=HZ * HZ,
                     dampdt=dt * math.exp(-DAMPING * dt), lift=.6 * .17 / dens, drag=.12, turb=TURBULENCE, gain=gain, u0=uv[2], v0=uv[1], u1=uv[0], v1=uv[3], su=w / (uv[2] - uv[0]), sv=h / (uv[3] - uv[1]),
                     tether=TETHER * dy, ls0=-7.6, ls1=-7.6, ls2=-7.6, pad3=-7.6, phase=phase * dt, t=pos[0] * .7 + pos[2] * 1.3).items(): hd[E.HDR[n] // 4] = v
    hi[E.HDR["iters"] // 4] = ITERATIONS
    m = np.full((NY, NX), dx * dy * dens, "<f4"); m[0] *= .5; m[-1] *= .5; m[-1] += hem * dx; m[:, 0] *= .5; m[:, -1] *= .5
    U, V = np.meshgrid(np.arange(NX) / (NX - 1), np.arange(NY) / (NY - 1))
    p = np.stack([(U - .5) * w * (1 - slack), -V * h, math.sqrt(slack) * .3 * w / folds * np.sin(U * 2 * math.pi * folds) + .004 * V * np.sin(9 * U + 5 * V)]).astype("<f4")
    if wall > -5: p[2] = np.maximum(p[2] - p[2].min() + wall + .01, wall)
    for i in range(3): hd[E.H_PIN // 4 + 16 * i:][:16] = p[i, 0]
    return hd.tobytes() + m.tobytes() + p.tobytes()

def chunk(weights, banners):
    net = open(weights, "rb").read()[32:]; assert len(net) == E.NET_WORDS * 4 and len(net) % 32 == 0 and 0 < len(banners) <= E.CL_MAX
    return struct.pack("<4I", E.CHUNK_MAGIC, len(banners), len(net), 0) + net + b"".join(banners)

def append(path, data):
    """Attach the chunk to a .ecs file; its offset goes into word 3 of the header."""
    raw = bytearray(open(path, "rb").read()); at = struct.unpack_from("<I", raw, 12)[0] or len(raw); at = (at + 15) & ~15
    raw = raw[:at].ljust(at, b"\0"); struct.pack_into("<I", raw, 12, at); open(path, "wb").write(raw + data); assert at + len(data) <= 1 << 20
