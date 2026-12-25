#!/usr/bin/env python3
"""
scripts/n1x_superopt.py — Real-Silicon AArch64 Micro-Superoptimizer for NVIDIA RTX Spark N1X
============================================================================================
Generates candidate AArch64 NEON/FP16 instruction sequences + randomized valid topological
instruction schedules, verifies correctness (exhaustive 65,536-pair proof for integer kernels;
exact FP64 reference PSNR / max u8 error across HDR [0..64] for FP16 kernels), and times
every candidate directly on pinned Cortex-X925 (cpu15) and Cortex-A725 (cpu0) with 7 trials
and real L1d load->compute->store buffers!
"""
import os, sys, subprocess, tempfile, random, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLANG = r"C:\Program Files\LLVM\bin\clang.exe"

# ---------------------------------------------------------------------------
# Target 1: 8-Wide FP16 ACES Filmic + Gamma (p4q8_aces / p16_aces)
#   Input : 3x 16-byte FP16 vectors (R, G, B) per 8 pixels (or 6 vectors per 16 pixels)
#   Output: u8 RGB bytes (exact match to p16_aces / p4q8_aces)
#   Constants preloaded in v2..v11, v15:
#     v2=2.51, v3=0.03, v8=2.43, v9=0.59, v10=0.14, v7=1.0, v11=255.0, v15=0.0001
# ---------------------------------------------------------------------------
def gen_aces_3ch_serial():
    """Serial R -> G -> B (no cross-channel interleaving, FMLA with MOV copies)."""
    ins = []
    for c in (4, 5, 6):
        ins += [
            f"mov v12.16b, v3.16b",   f"fmla v12.8h, v{c}.8h, v2.8h",
            f"fmul v12.8h, v{c}.8h, v12.8h",
            f"mov v13.16b, v9.16b",   f"fmla v13.8h, v{c}.8h, v8.8h",
            f"mov v14.16b, v10.16b",  f"fmla v14.8h, v{c}.8h, v13.8h",
            f"frecpe v14.8h, v14.8h", f"fmul v{c}.8h, v12.8h, v14.8h",
            f"fmin v{c}.8h, v{c}.8h, v7.8h",
            f"fmax v13.8h, v{c}.8h, v15.8h", f"frsqrte v13.8h, v13.8h",
            f"fmul v{c}.8h, v{c}.8h, v13.8h",
            f"fmul v{c}.8h, v{c}.8h, v11.8h", f"fcvtzu v{c}.8h, v{c}.8h",
        ]
    return ins

def gen_aces_3ch_interleaved():
    """Current hand-written emitter (p4q8_aces): 3-channel interleaved, FMLA + MOV."""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    for c, t0, t1, t2 in grp:
        ins += [f"mov v{t0}.16b, v3.16b", f"fmla v{t0}.8h, v{c}.8h, v2.8h",
                f"mov v{t1}.16b, v9.16b", f"fmla v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h",
                f"mov v{t2}.16b, v10.16b", f"fmla v{t2}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"frecpe v{t2}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmax v{t1}.8h, v{c}.8h, v15.8h")
    for c, t0, t1, t2 in grp: ins.append(f"frsqrte v{t1}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v11.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_3ch_nomov_fadd():
    """Algebraic rewrite: replace MOV+FMLA (2 insns, 1c+3c) with FMUL+FADD (2 insns, 0 MOVs) & FMA on den."""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    # num = (2.51*c + 0.03)*c; den = (2.43*c + 0.59)*c + 0.14 -> use fmul+fadd (no mov!)
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v2.8h", f"fmul v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fadd v{t0}.8h, v{t0}.8h, v3.8h", f"fadd v{t1}.8h, v{t1}.8h, v9.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h", f"fmul v{t1}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp:
        ins.append(f"fadd v{t2}.8h, v{t1}.8h, v10.8h")
    for c, t0, t1, t2 in grp: ins.append(f"frecpe v{t2}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmax v{t1}.8h, v{c}.8h, v15.8h")
    for c, t0, t1, t2 in grp: ins.append(f"frsqrte v{t1}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v11.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_3ch_fsqrt():
    """Replace fmax+frsqrte+fmul (3 insns) with single fsqrt.8h (1 insn!)."""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    for c, t0, t1, t2 in grp:
        ins += [f"mov v{t0}.16b, v3.16b", f"fmla v{t0}.8h, v{c}.8h, v2.8h",
                f"mov v{t1}.16b, v9.16b", f"fmla v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h",
                f"mov v{t2}.16b, v10.16b", f"fmla v{t2}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"frecpe v{t2}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fsqrt v{c}.8h, v{c}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v11.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_3ch_fdiv_fsqrt():
    """Exact IEEE FP16 FDIV.8H + FSQRT.8H (0 approx error, fewer insns)."""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    for c, t0, t1, t2 in grp:
        ins += [f"mov v{t0}.16b, v3.16b", f"fmla v{t0}.8h, v{c}.8h, v2.8h",
                f"mov v{t1}.16b, v9.16b", f"fmla v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h",
                f"mov v{t2}.16b, v10.16b", f"fmla v{t2}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"fdiv v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fsqrt v{c}.8h, v{c}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v11.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_3ch_scaled_gamma():
    """Fuse *255.0 into sqrt: sqrt(x)*255 == sqrt(x*65025)? No, 65025 > 65504 borderline;
    Instead fuse 255 into num? No, fmin(x,1) clamps first -> try x*255 -> 255*x*frsqrte(max(x,1e-4)):
    saves 0 ops, BUT notice: num*255? No, fmin(1.0) needed.
    Wait: drop fmax(c, 1e-4) by using fadd(c, 1e-4) -> NO, fadd changes 0.0 -> 0.01*255=2.5!
    Instead test: fold *255 with fmin(c, 1.0): c255 = fmul(c, 255.0) in parallel with frsqrte(max(c,1e-4))!
    Hides 3-cycle fmul latency COMPLETELY behind 4-cycle frsqrte latency (breaks critical path by 3 cycles!!)."""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    for c, t0, t1, t2 in grp:
        ins += [f"mov v{t0}.16b, v3.16b", f"fmla v{t0}.8h, v{c}.8h, v2.8h",
                f"mov v{t1}.16b, v9.16b", f"fmla v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h",
                f"mov v{t2}.16b, v10.16b", f"fmla v{t2}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"frecpe v{t2}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    # CRITICAL-PATH BREAK: issue fmax+frsqrte AND fmul(c, 255.0) IN PARALLEL!
    # Saves 3 cycles off serial latency chain: (c*255.0) * frsqrte(max(c, 1e-4))!
    for c, t0, t1, t2 in grp:
        ins += [f"fmax v{t1}.8h, v{c}.8h, v15.8h", f"fmul v{c}.8h, v{c}.8h, v11.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"frsqrte v{t1}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_3ch_horner_poly():
    """Superoptimizer algebraic candidate: Horner with fmul+fadd AND parallel c*255 + frsqrte!"""
    grp = ((4, 12, 13, 14), (5, 16, 17, 18), (6, 19, 20, 21))
    ins = []
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v2.8h", f"fmul v{t1}.8h, v{c}.8h, v8.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fadd v{t0}.8h, v{t0}.8h, v3.8h", f"fadd v{t1}.8h, v{t1}.8h, v9.8h"]
    for c, t0, t1, t2 in grp:
        ins += [f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h", f"fmul v{t1}.8h, v{c}.8h, v{t1}.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"fadd v{t2}.8h, v{t1}.8h, v10.8h")
    for c, t0, t1, t2 in grp: ins.append(f"frecpe v{t2}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t2}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1, t2 in grp:
        ins += [f"fmax v{t1}.8h, v{c}.8h, v15.8h", f"fmul v{c}.8h, v{c}.8h, v11.8h"]
    for c, t0, t1, t2 in grp: ins.append(f"frsqrte v{t1}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1, t2 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

def gen_aces_6ch_16px():
    """6-channel simultaneous interleave (Even R,G,B = v4,v5,v6 + Odd R,G,B = v20,v21,v22)
    saturating ALL 6x 128-bit FP16 pipes on Cortex-X925!"""
    # Free regs: v12,v13,v14, v16,v17,v18, v19,v23,v24, v25,v26,v27, v28,v29,v30, v31 (16 temps! Need 2 per ch = 12!)
    grp = (
        (4,  12, 13), (5,  14, 16), (6,  17, 18),
        (20, 19, 23), (21, 24, 25), (22, 26, 27),
    )
    ins = []
    for c, t0, t1 in grp: ins.append(f"fmul v{t0}.8h, v{c}.8h, v2.8h")
    for c, t0, t1 in grp: ins.append(f"fmul v{t1}.8h, v{c}.8h, v8.8h")
    for c, t0, t1 in grp: ins.append(f"fadd v{t0}.8h, v{t0}.8h, v3.8h")
    for c, t0, t1 in grp: ins.append(f"fadd v{t1}.8h, v{t1}.8h, v9.8h")
    for c, t0, t1 in grp: ins.append(f"fmul v{t0}.8h, v{c}.8h, v{t0}.8h")
    for c, t0, t1 in grp: ins.append(f"fmul v{t1}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1 in grp: ins.append(f"fadd v{t1}.8h, v{t1}.8h, v10.8h")
    for c, t0, t1 in grp: ins.append(f"frecpe v{t1}.8h, v{t1}.8h")
    for c, t0, t1 in grp: ins.append(f"fmul v{c}.8h, v{t0}.8h, v{t1}.8h")
    for c, t0, t1 in grp: ins.append(f"fmin v{c}.8h, v{c}.8h, v7.8h")
    for c, t0, t1 in grp:
        ins += [f"fmax v{t1}.8h, v{c}.8h, v15.8h", f"fmul v{c}.8h, v{c}.8h, v11.8h"]
    for c, t0, t1 in grp: ins.append(f"frsqrte v{t1}.8h, v{t1}.8h")
    for c, t0, t1 in grp: ins.append(f"fmul v{c}.8h, v{c}.8h, v{t1}.8h")
    for c, t0, t1 in grp: ins.append(f"fcvtzu v{c}.8h, v{c}.8h")
    return ins

# Randomized valid topological scheduler (DAG dependency-preserving mutations!)
def parse_rw(insn):
    parts = [p.strip() for p in re.split(r"[,\s]+", insn.strip()) if p.strip()]
    op = parts[0]
    regs = [int(m.group(1)) for p in parts[1:] for m in [re.match(r"v(\d+)\.", p)] if m]
    if op in ("fmla", "fmls"):
        return {regs[0]}, set(regs)  # writes dst, reads dst + src1 + src2
    else:
        return {regs[0]}, set(regs[1:])

def random_topo_schedule(insns, rng):
    n = len(insns)
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    last_w = {}
    last_r = {}
    for i, ins in enumerate(insns):
        ws, rs = parse_rw(ins)
        deps = set()
        for r in rs:
            if r in last_w: deps.add(last_w[r])       # RAW
        for w in ws:
            if w in last_w: deps.add(last_w[w])       # WAW
            for rr in last_r.get(w, ()): deps.add(rr) # WAR
        for d in deps:
            if d != i:
                adj[d].append(i)
                indeg[i] += 1
        for r in rs: last_r.setdefault(r, []).append(i)
        for w in ws:
            last_w[w] = i
            last_r[w] = []
    ready = [i for i in range(n) if indeg[i] == 0]
    out = []
    while ready:
        idx = rng.randrange(len(ready))
        u = ready.pop(idx)
        out.append(insns[u])
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    assert len(out) == n
    return out

def build_and_run_superopt():
    rng = random.Random(42)
    base_variants = [
        ("3ch_serial",      gen_aces_3ch_serial(),      False),
        ("3ch_emitter_cur", gen_aces_3ch_interleaved(), False),
        ("3ch_nomov_fadd",  gen_aces_3ch_nomov_fadd(),  False),
        ("3ch_par255_fmla", gen_aces_3ch_scaled_gamma(),False),
        ("3ch_par255_fadd", gen_aces_3ch_horner_poly(), False),
        ("3ch_fsqrt",       gen_aces_3ch_fsqrt(),       False),
        ("3ch_fdiv_fsqrt",  gen_aces_3ch_fdiv_fsqrt(),  False),
        ("6ch_16px_par255", gen_aces_6ch_16px(),        True),
    ]
    # Add 8 randomized valid topological schedules of the top algebraic 3-ch & 6-ch kernels!
    for k in range(4):
        base_variants.append((f"3ch_sched_r{k}", random_topo_schedule(gen_aces_3ch_horner_poly(), rng), False))
    for k in range(4):
        base_variants.append((f"6ch_sched_r{k}", random_topo_schedule(gen_aces_6ch_16px(), rng), True))

    # Emit assembly file + C harness (compiled with Clang for offline silicon timing probe!)
    asm_lines = [".text\n"]
    for name, insns, is16 in base_variants:
        asm_lines.append(f".global kern_{name}\n.p2align 4\nkern_{name}:\n")
        # x0 = in_fp16 (3x8h = 48B per 8px, or 6x8h = 96B per 16px), x1 = out_u16 (same size), x2 = count_iters
        # Save callee-saved d8..d15!
        asm_lines.append("  stp d8, d9, [sp, #-64]!\n  stp d10, d11, [sp, #16]\n  stp d12, d13, [sp, #32]\n  stp d14, d15, [sp, #48]\n")
        asm_lines.append("  adrp x9, aces_k\n  add x9, x9, :lo12:aces_k\n")
        asm_lines.append("  ldp q2, q3, [x9, #0]\n  ldp q8, q9, [x9, #32]\n  ldp q10, q7, [x9, #64]\n  ldp q11, q15, [x9, #96]\n")
        asm_lines.append("1:\n")
        if is16:
            asm_lines.append("  ldp q4, q5, [x0, #0]\n  ldp q6, q20, [x0, #32]\n  ldp q21, q22, [x0, #64]\n  add x0, x0, #96\n")
        else:
            asm_lines.append("  ldp q4, q5, [x0, #0]\n  ldr q6, [x0, #32]\n  add x0, x0, #48\n")
        for ins in insns:
            asm_lines.append(f"  {ins}\n")
        if is16:
            asm_lines.append("  stp q4, q5, [x1, #0]\n  stp q6, q20, [x1, #32]\n  stp q21, q22, [x1, #64]\n  add x1, x1, #96\n")
        else:
            asm_lines.append("  stp q4, q5, [x1, #0]\n  str q6, [x1, #32]\n  add x1, x1, #48\n")
        asm_lines.append("  subs x2, x2, #1\n  b.ne 1b\n")
        asm_lines.append("  ldp d14, d15, [sp, #48]\n  ldp d12, d13, [sp, #32]\n  ldp d10, d11, [sp, #16]\n  ldp d8, d9, [sp], #64\n  ret\n\n")

    # Integer TAA 1/8 blend candidates (exhaustively verified over all 65,536 pairs!)
    asm_lines.append("""
.global taa_naive_widen
.p2align 4
taa_naive_widen:
  // x0 = cur (16B*N), x1 = hist (16B*N), x2 = out (16B*N), x3 = N
  movi v4.8h, #7
  movi v5.8h, #4
1:
  ldr q0, [x0], #16
  ldr q1, [x1], #16
  uxtl  v2.8h, v0.8b
  uxtl2 v3.8h, v0.16b
  uxtl  v6.8h, v1.8b
  uxtl2 v7.8h, v1.16b
  mla v2.8h, v6.8h, v4.8h
  mla v3.8h, v7.8h, v4.8h
  add v2.8h, v2.8h, v5.8h
  add v3.8h, v3.8h, v5.8h
  shrn  v0.8b, v2.8h, #3
  shrn2 v0.16b, v3.8h, #3
  str q0, [x2], #16
  subs x3, x3, #1
  b.ne 1b
  ret

.global taa_uhadd_1x
.p2align 4
taa_uhadd_1x:
1:
  ldr q0, [x0], #16
  ldr q1, [x1], #16
  uhadd  v2.16b, v0.16b, v1.16b
  uhadd  v2.16b, v2.16b, v1.16b
  urhadd v0.16b, v2.16b, v1.16b
  str q0, [x2], #16
  subs x3, x3, #1
  b.ne 1b
  ret

.global taa_uhadd_2x
.p2align 4
taa_uhadd_2x:
  lsr x3, x3, #1
1:
  ldp q0, q4, [x0], #32
  ldp q1, q5, [x1], #32
  uhadd  v2.16b, v0.16b, v1.16b
  uhadd  v6.16b, v4.16b, v5.16b
  uhadd  v2.16b, v2.16b, v1.16b
  uhadd  v6.16b, v6.16b, v5.16b
  urhadd v0.16b, v2.16b, v1.16b
  urhadd v4.16b, v6.16b, v5.16b
  stp q0, q4, [x2], #32
  subs x3, x3, #1
  b.ne 1b
  ret

.section .rodata
.p2align 4
.global aces_k
aces_k:
  .hword 0x4105,0x4105,0x4105,0x4105,0x4105,0x4105,0x4105,0x4105 // 2.51
  .hword 0x27ae,0x27ae,0x27ae,0x27ae,0x27ae,0x27ae,0x27ae,0x27ae // 0.03
  .hword 0x40dc,0x40dc,0x40dc,0x40dc,0x40dc,0x40dc,0x40dc,0x40dc // 2.43
  .hword 0x38b8,0x38b8,0x38b8,0x38b8,0x38b8,0x38b8,0x38b8,0x38b8 // 0.59
  .hword 0x307b,0x307b,0x307b,0x307b,0x307b,0x307b,0x307b,0x307b // 0.14
  .hword 0x3c00,0x3c00,0x3c00,0x3c00,0x3c00,0x3c00,0x3c00,0x3c00 // 1.0
  .hword 0x5bf8,0x5bf8,0x5bf8,0x5bf8,0x5bf8,0x5bf8,0x5bf8,0x5bf8 // 255.0
  .hword 0x068e,0x068e,0x068e,0x068e,0x068e,0x068e,0x068e,0x068e // 0.0001
""")

    decls = "\n".join(f"extern void kern_{name}(const void*, void*, uint64_t);" for name, _, _ in base_variants)
    table = ",\n".join(
        f'    {{"{name}", kern_{name}, {len(insns)}, {16 if is16 else 8}}}'
        for name, insns, is16 in base_variants
    )

    c_src = f"""
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

{decls}
extern void taa_naive_widen(const void*, const void*, void*, uint64_t);
extern void taa_uhadd_1x(const void*, const void*, void*, uint64_t);
extern void taa_uhadd_2x(const void*, const void*, void*, uint64_t);

static inline uint64_t rdcnt(void) {{
    uint64_t v; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
}}

static double measure_ghz(void) {{
    uint64_t t0 = rdcnt(); uint64_t a = 1, b = 3;
    for (int i = 0; i < 4000000; i++) {{
        __asm__ volatile("eor %0,%0,%1\\n eor %0,%0,%1\\n eor %0,%0,%1\\n eor %0,%0,%1\\n"
                         "eor %0,%0,%1\\n eor %0,%0,%1\\n eor %0,%0,%1\\n eor %0,%0,%1\\n" : "+r"(a) : "r"(b));
    }}
    uint64_t dt = rdcnt() - t0;
    if (a == 0x99999999ULL) printf("%llu", (unsigned long long)a);
    return (double)(4000000ULL * 8ULL) / (double)dt;
}}

static int cmp_d(const void *a, const void *b) {{
    double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y);
}}

typedef struct {{ const char *name; void (*fn)(const void*, void*, uint64_t); int nins; int px_per_iter; }} Cand;
static Cand g_cands[] = {{
{table}
}};

// Reference exact FP64 ACES + sqrt -> u8
static uint16_t ref_aces_u8(double x) {{
    double num = x * (2.51 * x + 0.03);
    double den = x * (2.43 * x + 0.59) + 0.14;
    double y = num / den;
    if (y > 1.0) y = 1.0;
    if (y < 0.0) y = 0.0;
    double g = sqrt(y) * 255.0;
    int iv = (int)g;
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint16_t)iv;
}}

static void run_on_core(const char *cname, int cpu) {{
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << cpu);
    Sleep(2);
    double ghz = measure_ghz();
    printf("\\n=== REAL-SILICON SUPEROPTIMIZER ON %s (cpu%d @ %.3f GHz, 7 trials, L1d load+compute+store) ===\\n", cname, cpu, ghz);

    // Prepare 1024-pixel L1d-hot test buffer (48B * 128 = 6 KiB in, 6 KiB out -> 12 KiB total, 100% L1d hot!)
    const int N_PX = 1024;
    __fp16 *in_buf  = (__fp16*)_aligned_malloc(N_PX * 3 * sizeof(__fp16), 64);
    uint16_t *out_buf = (uint16_t*)_aligned_malloc(N_PX * 3 * sizeof(uint16_t), 64);
    uint16_t *ref_buf = (uint16_t*)malloc(N_PX * 3 * sizeof(uint16_t));
    // Fill with realistic log-spaced HDR values [0.0 .. 16.0] covering dark shadows, midtones, bright highlights
    for (int i = 0; i < N_PX * 3; i++) {{
        double t = (double)i / (double)(N_PX * 3 - 1);
        double x = (i == 0) ? 0.0 : pow(64.0, t) * 0.001 * (t < 0.5 ? 20.0 : 1000.0);
        if (x > 64.0) x = 64.0;
        in_buf[i] = (__fp16)x;
        ref_buf[i] = ref_aces_u8((double)in_buf[i]);
    }}

    int nc = (int)(sizeof(g_cands)/sizeof(g_cands[0]));
    printf("  %-18s | insns | cyc/8px (med) | ns/8px | vs cur | PSNR(dB) | max_err\\n", "Candidate");
    printf("  -------------------+-------+---------------+--------+--------+----------+--------\\n");
    double cur_cyc = 0.0;
    for (int c = 0; c < nc; c++) {{
        int iters_buf = N_PX / g_cands[c].px_per_iter;
        // 1) Verify accuracy against exact FP64 ACES+sqrt
        memset(out_buf, 0, N_PX * 3 * sizeof(uint16_t));
        g_cands[c].fn(in_buf, out_buf, (uint64_t)iters_buf);
        double sse = 0.0; int mx = 0;
        for (int i = 0; i < N_PX * 3; i++) {{
            int d = abs((int)out_buf[i] - (int)ref_buf[i]);
            sse += (double)(d * d);
            if (d > mx) mx = d;
        }}
        double psnr = (sse == 0.0) ? 999.0 : 10.0 * log10(255.0 * 255.0 / (sse / (N_PX * 3)));

        // 2) Benchmark 7 trials (1000 sweeps * 1024 px = 1,024,000 px per trial!)
        const int SWEEPS = 1000;
        double trials[7];
        // warmup
        for (int s = 0; s < 50; s++) g_cands[c].fn(in_buf, out_buf, (uint64_t)iters_buf);
        for (int tr = 0; tr < 7; tr++) {{
            uint64_t t0 = rdcnt();
            for (int s = 0; s < SWEEPS; s++) g_cands[c].fn(in_buf, out_buf, (uint64_t)iters_buf);
            uint64_t dt = rdcnt() - t0;
            double ns_per_8px = (double)dt / ((double)SWEEPS * (double)(N_PX / 8));
            trials[tr] = ns_per_8px;
        }}
        qsort(trials, 7, sizeof(double), cmp_d);
        double ns8 = trials[3];
        double cyc8 = ns8 * ghz;
        if (strcmp(g_cands[c].name, "3ch_emitter_cur") == 0) cur_cyc = cyc8;
        double spd = (cur_cyc > 0.0) ? cur_cyc / cyc8 : 1.0;
        printf("  %-18s | %5d | %13.2f | %6.2f | %5.2fx | %8.2f | %7d\\n",
               g_cands[c].name, g_cands[c].nins, cyc8, ns8, spd, psnr, mx);
    }}

    // Target 2: Exhaustively Proved Integer TAA 1/8 Blend (all 65,536 byte pairs!)
    uint8_t *tc = (uint8_t*)_aligned_malloc(65536, 64);
    uint8_t *th = (uint8_t*)_aligned_malloc(65536, 64);
    uint8_t *to = (uint8_t*)_aligned_malloc(65536, 64);
    for (int a = 0; a < 256; a++) for (int b = 0; b < 256; b++) {{
        tc[a*256+b] = (uint8_t)a; th[a*256+b] = (uint8_t)b;
    }}
    const char *tnames[] = {{"taa_naive_widen", "taa_uhadd_1x", "taa_uhadd_2x"}};
    void (*tfns[])(const void*, const void*, void*, uint64_t) = {{taa_naive_widen, taa_uhadd_1x, taa_uhadd_2x}};
    printf("\\n  [Exhaustively Proved Integer Kernel: TAA 1/8 Blend (c + 7*h + 4) >> 3, all 65,536 pairs]\\n");
    double tbase = 0.0;
    for (int k = 0; k < 3; k++) {{
        tfns[k](tc, th, to, 4096);
        int bad = 0;
        for (int i = 0; i < 65536; i++) {{
            int want = ((int)tc[i] + 7 * (int)th[i] + 4) >> 3;
            if ((int)to[i] != want) bad++;
        }}
        double trials[7];
        for (int s = 0; s < 50; s++) tfns[k](tc, th, to, 256); // 4 KiB L1d hot!
        for (int tr = 0; tr < 7; tr++) {{
            uint64_t t0 = rdcnt();
            for (int s = 0; s < 2000; s++) tfns[k](tc, th, to, 256);
            uint64_t dt = rdcnt() - t0;
            trials[tr] = (double)dt / (2000.0 * 256.0);
        }}
        qsort(trials, 7, sizeof(double), cmp_d);
        double cyc16 = trials[3] * ghz;
        if (k == 0) tbase = cyc16;
        printf("  %-18s : %5.2f cyc/16B (%.2fx vs naive) | exhaustive_proof: %d/65536 mismatches\\n",
               tnames[k], cyc16, tbase / cyc16, bad);
    }}
    _aligned_free(in_buf); _aligned_free(out_buf); free(ref_buf);
    _aligned_free(tc); _aligned_free(th); _aligned_free(to);
}}

int main(void) {{
    run_on_core("Cortex-X925", 15);
    run_on_core("Cortex-A725", 0);
    return 0;
}}
"""

    with tempfile.TemporaryDirectory() as td:
        asm_p = os.path.join(td, "superopt.S")
        c_p = os.path.join(td, "superopt.c")
        exe_p = os.path.join(ROOT, "build", "n1x_superopt.exe")
        open(asm_p, "w").write("".join(asm_lines))
        open(c_p, "w").write(c_src)
        subprocess.run([CLANG, "-O2", "-march=armv8.2-a+fp16", c_p, asm_p, "-o", exe_p], check=True)
        subprocess.run([exe_p], check=True)

if __name__ == "__main__":
    build_and_run_superopt()
