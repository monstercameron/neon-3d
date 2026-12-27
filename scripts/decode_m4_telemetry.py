#!/usr/bin/env python3
"""
Decode Apple M4 Mach PC-sampling flamegraph (`NEON3D_FLAME_OUT`) and phase
profiler (`NEON3D_PROF_OUT`) binary dumps using `build/neon3d_m4.syms`.
"""
import bisect
import collections
import os
import struct
import sys

PHASE_NAMES = {      # the slots of NEON3D_PROF, as in tests/range/bench.py
    0: "whole frame", 1: "vertices", 2: "sort", 3: "shadows", 4: "shade", 15: "fx gather", 17: "fx mix", 5: "TAA",
    6: "motion blur", 9: "GTAO", 8: "depth of field", 16: "particles", 10: "bloom 0", 11: "bloom 1", 12: "bloom 2",
    13: "bloom 3", 14: "bloom 4", 7: "grade", 18: "banners (cloth)", 20: "upscale",
    19: "game logic (only valid in the window, not with --bench)",
}

def load_syms(path):
    offs, names = [], []
    for line in open(path):
        parts = line.strip().split()
        if len(parts) == 2:
            offs.append(int(parts[0], 16))
            names.append(parts[1])
    return offs, names

def classify_label(lbl):
    if lbl in ("<kernel_or_dylib>", "macos_svc_tramp", "macos_syscall_dispatch", "sc_98", "sc98_wake", "sc98_all"):
        return ("sync", "macOS Kernel / Futex")
    if lbl.startswith(("wl_", "dp_", "cwi_", "claim_work_item", "dispatch_phase", "idn_")):
        return ("sync", "Ticket Barrier & Cluster Queue")
    if lbl.startswith(("p1_", "v4_", "phase1_")):
        return ("geom", "P1 Vertex Transform (4-wide)")
    if lbl.startswith(("p2_", "p2c_", "phase2_")):
        return ("geom", "P2 Setup & Tile Binning")
    if lbl.startswith(("p3_", "phase3_")):
        return ("geom", "P3 Shadow Map Raster")
    if lbl.startswith(("p12_", "cl_", "ce_", "cloth_")):
        return ("geom", "P12 Neural Cloth (512b SME)")
    if lbl.startswith(("p4r_", "p4_v", "p4_bk", "p4_clr", "p4_block")):
        return ("raster", "P4 V-Buffer Tile Raster")
    if lbl.startswith(("p4", "s8_", "tc_", "sample_shadow", "vt_", "fl_", "half_", "pk_", "con_")):
        return ("shading", "P4 TBDR PBR + Shadows + IBL")
    if lbl.startswith(("p5", "taa_", "p5s_", "p5b_")):
        return ("postfx", "P5 TAA + Fused Bloom0")
    if lbl.startswith(("p6", "p6m_")):
        return ("postfx", "P6 180-deg Motion Blur")
    if lbl.startswith(("p7", "grd_")):
        return ("postfx", "P7 Grade + CAS + AESE Grain")
    if lbl.startswith(("p8", "dof_")):
        return ("postfx", "P8 8-Wide FP16 DoF")
    if lbl.startswith(("p9",)):
        return ("postfx", "P9 Half-Res GTAO")
    if lbl.startswith(("p10",)):
        return ("postfx", "P10 Kawase Bloom")
    if lbl.startswith(("p11", "air_", "fx_", "mark_", "dec_")):
        return ("postfx", "P11 World FX / Fog / Floor")
    return ("geom", "Other Engine")

def decode_prof(path, freq_hz=24_000_000):
    raw = open(path, "rb").read()
    magic = struct.unpack_from("<Q", raw, 31 * 16)[0]
    total_ticks, nframes = struct.unpack_from("<QQ", raw, 0)
    print(f"=== PROF {path} (magic=0x{magic:016x}, frames={nframes}) ===")
    if nframes == 0:
        print("  (0 frames recorded)")
        return
    us_per_tick = 1e6 / freq_hz
    total_us = total_ticks * us_per_tick / nframes
    print(f"  Mean render_frame: {total_us:.1f} us ({1e6/total_us:.1f} FPS)")
    for slot in range(1, 21):
        t_ticks, w_ticks = struct.unpack_from("<QQ", raw, slot * 16)
        if t_ticks == 0 and w_ticks == 0:
            continue
        t_us = t_ticks * us_per_tick / nframes
        w_us = w_ticks * us_per_tick / nframes
        pct = 100.0 * t_us / total_us if total_us else 0.0
        name = PHASE_NAMES.get(slot, f"slot_{slot}")
        print(f"  [{slot:2d}] {name:<28s}: {t_us:8.1f} us ({pct:5.1f}%) | main_wait={w_us:6.1f} us")

def decode_flame(bin_path, sym_path):
    offs, names = load_syms(sym_path)
    raw = open(bin_path, "rb").read()
    n = len(raw) // 8
    by_cat = collections.Counter()
    by_kernel = collections.defaultdict(collections.Counter)
    by_tid_cat = collections.defaultdict(collections.Counter)
    by_tid = collections.Counter()
    for i in range(n):
        rel_pc, tid = struct.unpack_from("<II", raw, i * 8)
        if rel_pc == 0xFFFFFFFF:
            lbl = "<kernel_or_dylib>"
        else:
            idx = bisect.bisect_right(offs, rel_pc) - 1
            lbl = names[idx] if idx >= 0 else f"0x{rel_pc:x}"
        cat, kern = classify_label(lbl)
        by_cat[cat] += 1
        by_kernel[(cat, kern)][lbl] += 1
        by_tid_cat[tid][cat] += 1
        by_tid[tid] += 1
    print(f"=== FLAME {bin_path}: {n:,} samples across {len(by_tid)} threads ===")
    for cat, cnt in by_cat.most_common():
        print(f"  {cat:<10s}: {cnt:7d} ({100.0*cnt/n:5.2f}%)")
        for (c2, kern), lmap in sorted(by_kernel.items(), key=lambda kv: -sum(kv[1].values())):
            if c2 != cat:
                continue
            kcnt = sum(lmap.values())
            top = ", ".join(f"{k}:{v}" for k, v in lmap.most_common(4))
            print(f"    {kern:<34s} {kcnt:6d} ({100.0*kcnt/n:5.2f}%) [{top}]")
    print("  Per-thread breakdown:")
    for tid in sorted(by_tid):
        tot = by_tid[tid]
        cl = "P-core" if tid < 4 else "E-core"
        parts = " ".join(f"{c}={100.0*by_tid_cat[tid][c]/tot:4.1f}%" for c in ("shading", "postfx", "raster", "geom", "sync"))
        print(f"    t{tid:2d} ({cl}): {tot:6d} ({100.0*tot/n:4.1f}%) | {parts}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: decode_m4_telemetry.py prof <file> | flame <file> <syms>")
        sys.exit(1)
    if sys.argv[1] == "prof":
        decode_prof(sys.argv[2])
    else:
        decode_flame(sys.argv[2], sys.argv[3])
