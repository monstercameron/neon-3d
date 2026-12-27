#!/usr/bin/env python3
"""
Pure-Python macOS ARM64 (Apple M4) Cache, ROB, TLB, Bandwidth, Interconnect &
NEON-3D Hot-Path Micro-Kernel Probe Emitter (`build/m4_mem_probe`).

ZERO Xcode, ZERO Clang, ZERO assembler, ZERO linker.

Measures directly on bare Apple M4 silicon (macOS Darwin ARM64):
  1. Sattolo 128B-stride Pointer-Chase Cache Latency Ladder (4 KiB -> 256 MiB) on P-core & E-core
  2. OoO ROB Capacity Probe (DRAM miss pair ns vs 0..1024 NOPs) on P-core & E-core
  3. 16 KiB-Page TLB Reach Ladder (16 -> 8192 pages) on P-core & E-core
  4. Streaming Bandwidth (LDP Q, STP Q, STNP Q, DC ZVA 64B) across L1/L2/DRAM for 1P, 1E, 4P, 6E, 10T
  5. Core-to-Core Cache-Line Ping-Pong Latency (P<->P, E<->E, P<->E)
  6. NEON-3D Hot-Path Micro-Kernels on P-core & E-core:
     FDIV.4S vs FRECPE+1NR vs FRECPE 0-NR, FSQRT+FDIV vs FRSQRTE+1NR,
     TBL1 vs Shift/AND vs LD4 unpack, URHADD 3-insn TAA vs widen,
     AESE+AESMC vs Wang grain, PMULL vs Shift Morton, SME FMOPA vs NEON FMLAL cloth GEMM!
"""
import os
import struct
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
BUILD_DIR = os.path.join(REPO_ROOT, "build")
sys.path.insert(0, SCRIPTS_DIR)

from macho_builder import (
    DYLIB_SYSTEM, PAGE_SIZE, TEXT_VMADDR,
    MachODataBuilder, align_up, emit_macho_binary,
)
from emit_m4_isa_probe import (
    Asm, CLOCK_UPTIME_RAW, QOS_USER_INTERACTIVE, QOS_BACKGROUND,
    PRIO_DARWIN_THREAD, PRIO_DARWIN_BG,
    e_vfdiv_4s, e_vfsqrt_4s, e_vfrecpe_4s, e_vfrsqrte_4s, e_vfrecps_4s, e_vfrsqrts_4s,
    e_vfmul_4s, e_vfmla_4s, e_vfadd_4s, e_vtbl1, e_vuhadd_16b, e_vurhadd_16b,
    e_vaese, e_vaesmc, e_vpmull_8h, e_vfmlal_4s, e_fmopa_hs,
    E_SMSTART, E_SMSTOP, E_PTRUE_H,
)

# Darwin mmap flags
PROT_RW = 3
MAP_PRIVATE_ANON = 0x1002  # MAP_PRIVATE (0x2) | MAP_ANON (0x1000)


def build_mem_probe():
    TEXT_OFF = 0x1000
    TEXT_SEG_PAGES = 6  # 96 KiB
    DATA_VMADDR = TEXT_VMADDR + TEXT_SEG_PAGES * PAGE_SIZE

    imports = [(DYLIB_SYSTEM, [
        "write", "exit", "mmap", "munmap",
        "clock_gettime_nsec_np", "pthread_set_qos_class_self_np",
        "pthread_create", "pthread_join", "usleep", "setpriority",
    ])]
    db = MachODataBuilder(DATA_VMADDR, imports)

    # Constants
    db.add_bytes("c_f32a", struct.pack("<4f", 1.375, 2.718, 3.1415, 7.654), align=16)
    db.add_bytes("c_f32b", struct.pack("<4f", 0.999, 1.001, 0.998, 1.002), align=16)
    db.add_bytes("c_f16",  struct.pack("<8H", 0x3C01, 0x3C02, 0x3C03, 0x3C04, 0x3BFF, 0x3BFE, 0x3BFD, 0x3BFC), align=16)
    db.add_bytes("c_u8",   bytes(range(16)), align=16)
    db.add_bytes("c_tbl_r", bytes([0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]), align=16)
    db.add_bytes("c_wang1", struct.pack("<4I", 0x27D4EB2D, 0x27D4EB2D, 0x27D4EB2D, 0x27D4EB2D), align=16)
    db.add_bytes("c_mask8", struct.pack("<4I", 0xFF, 0xFF, 0xFF, 0xFF), align=16)

    db.add_cstr("s_sp", " ")
    db.add_cstr("s_nl", "\n")
    db.add_cstr("s_hdr_cache_p", "=== CACHE_P ===\n")
    db.add_cstr("s_hdr_cache_e", "=== CACHE_E ===\n")
    db.add_cstr("s_hdr_rob_p",   "=== ROB_P ===\n")
    db.add_cstr("s_hdr_rob_e",   "=== ROB_E ===\n")
    db.add_cstr("s_hdr_tlb_p",   "=== TLB_P ===\n")
    db.add_cstr("s_hdr_tlb_e",   "=== TLB_E ===\n")
    db.add_cstr("s_hdr_bw",      "=== BANDWIDTH ===\n")
    db.add_cstr("s_hdr_c2c",     "=== C2C ===\n")
    db.add_cstr("s_hdr_kern_p",  "=== KERNELS_P ===\n")
    db.add_cstr("s_hdr_kern_e",  "=== KERNELS_E ===\n")

    cache_sizes_kib = [4, 16, 64, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072, 262144]
    rob_nops = [0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 896, 1024]
    tlb_pages = [16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]

    for kb in cache_sizes_kib:
        db.add_cstr(f"sc_{kb}", f"CACHE_{kb}K")
    for n in rob_nops:
        db.add_cstr(f"sr_{n}", f"ROB_{n}")
    for p in tlb_pages:
        db.add_cstr(f"st_{p}", f"TLB_{p}P")

    bw_names = [
        "BW_LDP_L1_1P", "BW_STP_L1_1P", "BW_STNP_L1_1P", "BW_ZVA_L1_1P",
        "BW_LDP_L2_1P", "BW_STP_L2_1P", "BW_STNP_L2_1P", "BW_ZVA_L2_1P",
        "BW_LDP_DR_1P", "BW_STP_DR_1P", "BW_STNP_DR_1P", "BW_ZVA_DR_1P",
        "BW_LDP_L1_1E", "BW_STP_L1_1E", "BW_STNP_L1_1E", "BW_ZVA_L1_1E",
        "BW_LDP_L2_1E", "BW_STP_L2_1E", "BW_STNP_L2_1E", "BW_ZVA_L2_1E",
        "BW_LDP_DR_1E", "BW_STP_DR_1E", "BW_STNP_DR_1E", "BW_ZVA_DR_1E",
        "BW_LDP_DR_4P", "BW_STP_DR_4P", "BW_STNP_DR_4P", "BW_ZVA_DR_4P",
        "BW_LDP_DR_6E", "BW_LDP_DR_10T", "BW_STP_DR_10T", "BW_STNP_DR_10T", "BW_ZVA_DR_10T",
    ]
    for nm in bw_names:
        db.add_cstr("sbw_" + nm, nm)

    for nm in ("C2C_PP", "C2C_EE", "C2C_PE"):
        db.add_cstr("sc2c_" + nm, nm)

    kern_names = [
        "K_FDIV_4S", "K_FRECPE_1NR", "K_FRECPE_0NR",
        "K_FSQRT_FDIV", "K_FRSQRTE_1NR",
        "K_UNPACK_SHIFT", "K_UNPACK_TBL1", "K_UNPACK_LD4",
        "K_TAA_WIDEN", "K_TAA_URHADD",
        "K_GRAIN_WANG", "K_GRAIN_AESE",
        "K_MORTON_SHIFT", "K_MORTON_PMULL",
        "K_CLOTH_NEON", "K_CLOTH_SME",
    ]
    for nm in kern_names:
        db.add_cstr("sk_" + nm, nm)

    db.freeze_data_and_start_bss()
    db.add_bss("g_pbuf", 64, align=16)
    db.add_bss("g_bigbuf", 8, align=8)       # ptr to 256 MiB arena
    db.add_bss("g_tids", 128, align=16)
    db.add_bss("g_bw_args", 16 * 64, align=64) # per-thread BW worker args
    db.add_bss("g_bar", 128, align=128)      # barrier counter (128B isolated!)
    db.add_bss("g_c2c_a", 128, align=128)    # cache line A for ping-pong (128B isolated!)
    db.add_bss("g_c2c_b", 128, align=128)    # cache line B
    db.add_bss("g_c2c_ns", 16, align=16)
    db.add_bss("g_kscratch", 4096, align=128)
    db.add_bss("g_mt_ns", 16, align=16)

    a = Asm(TEXT_VMADDR + TEXT_OFF)

    # -------------------------------------------------------------------------
    # Basic print helpers: write_cstr(x0), write_u64(x0)
    # -------------------------------------------------------------------------
    a.label("write_cstr")
    a.stp_pre(29, 30, 31, -16)
    a.mov(1, 0); a.movz(2, 0)
    a.label("wcs_lp")
    a.ldrb_u(3, 1, 0); a.cbz(3, "wcs_go", w=True)
    a.add_imm(1, 1, 1); a.add_imm(2, 2, 1); a.b("wcs_lp")
    a.label("wcs_go")
    a.mov(1, 0); a.movz(0, 1); a.call_got("write")
    a.ldp_post(29, 30, 31, 16); a.ret()

    a.label("write_u64")
    a.stp_pre(29, 30, 31, -16)
    a.lea(1, "g_pbuf"); a.add_imm(1, 1, 40); a.mov(2, 1); a.movz(3, 10)
    a.cbnz(0, "wu_lp")
    a.sub_imm(1, 1, 1); a.movz(4, ord('0'), w=True); a.strb_u(4, 1, 0); a.b("wu_go")
    a.label("wu_lp")
    a.cbz(0, "wu_go")
    a.udiv(4, 0, 3); a.msub(5, 4, 3, 0); a.add_imm(5, 5, ord('0'), w=True)
    a.sub_imm(1, 1, 1); a.strb_u(5, 1, 0); a.mov(0, 4); a.b("wu_lp")
    a.label("wu_go")
    a.sub_reg(2, 2, 1); a.movz(0, 1); a.call_got("write")
    a.ldp_post(29, 30, 31, 16); a.ret()

    # print_kv3(x0=label, x1=v1, x2=v2) -> "<label> <v1> <v2>\n"
    a.label("print_kv3")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16)
    a.mov(19, 1); a.mov(20, 2)
    a.bl("write_cstr")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov(0, 19); a.bl("write_u64")
    a.lea(0, "s_sp"); a.bl("write_cstr")
    a.mov(0, 20); a.bl("write_u64")
    a.lea(0, "s_nl"); a.bl("write_cstr")
    a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16); a.ret()

    # -------------------------------------------------------------------------
    # build_sattolo(x0 = buf_base, x1 = n_nodes, x2 = stride_bytes)
    # Builds a single random Hamiltonian cycle of n_nodes pointers spaced by stride_bytes
    # Using xorshift64* Sattolo shuffle on temp index array stored at end of 256 MiB?
    # Even simpler: stride-coprime LCG / Knuth Sattolo IN-PLACE using node[i] = idx initially!
    # In-place Sattolo:
    #   for i in 0..n-1: node[i] = i
    #   for i = n-1 down to 1: j = rand() % i; swap(node[i], node[j])
    #   Then convert permutation perm[] into pointer cycle:
    #   Wait: standard Sattolo ALREADY produces a single n-cycle permutation p[0..n-1]!
    #   Then node[i] = buf_base + perm[i] * stride_bytes!
    #   YES!! ZERO extra memory needed!
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("build_sattolo")
    # x0 = base, x1 = n, x2 = stride
    # Phase 1: for i=0..n-1: *(uint64_t*)(base + i*stride) = i
    a.movz(3, 0) # i = 0
    a.mov(4, 0)  # ptr = base
    a.label("bs_init")
    a.cmp_reg(3, 1); a.bcc("hs", "bs_shuf_s")
    a.str_u(3, 4, 0)
    a.add_reg(4, 4, 2)
    a.add_imm(3, 3, 1)
    a.b("bs_init")

    # Phase 2: Sattolo shuffle: for i = n-1 down to 1: j = rng % i; swap(node[i], node[j])
    a.label("bs_shuf_s")
    a.mov_imm64(5, 0x2545F4914F6CDD1D) # xorshift64 state (non-zero)
    a.sub_imm(3, 1, 1) # i = n - 1
    a.label("bs_shuf")
    a.cbz(3, "bs_ptr_s")
    # xorshift64: x ^= x >> 12; x ^= x << 25; x ^= x >> 27
    a.lsr_imm(6, 5, 12); a.eor_reg(5, 5, 6)
    a.lsl_imm(6, 5, 25); a.eor_reg(5, 5, 6)
    a.lsr_imm(6, 5, 27); a.eor_reg(5, 5, 6)
    # j = x5 % i
    a.udiv(6, 5, 3)
    a.msub(6, 6, 3, 5) # x6 = j in [0, i-1]
    # addr_i = base + i*stride, addr_j = base + j*stride
    a.emit(0x9B027C67) # mul x7, x3, x2
    a.add_reg(7, 0, 7)
    a.emit(0x9B027CC8) # mul x8, x6, x2
    a.add_reg(8, 0, 8)
    a.ldr_u(9, 7, 0); a.ldr_u(10, 8, 0)
    a.str_u(10, 7, 0); a.str_u(9, 8, 0)
    a.sub_imm(3, 3, 1)
    a.b("bs_shuf")

    # Phase 3: convert index k at node[i] -> pointer (base + k*stride)
    a.label("bs_ptr_s")
    a.movz(3, 0); a.mov(4, 0)
    a.label("bs_ptr")
    a.cmp_reg(3, 1); a.bcc("hs", "bs_done")
    a.ldr_u(6, 4, 0)
    a.emit(0x9B027CC6) # mul x6, x6, x2
    a.add_reg(6, 0, 6)
    a.str_u(6, 4, 0)
    a.add_reg(4, 4, 2)
    a.add_imm(3, 3, 1)
    a.b("bs_ptr")
    a.label("bs_done")
    a.ret()

    # -------------------------------------------------------------------------
    # chase_16x(x0 = start_ptr, x1 = iters) -> returns final ptr in x0
    # 16 dependent loads per iter!
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("chase_16x")
    for _ in range(16):
        a.ldr_u(0, 0, 0)
    a.sub_imm(1, 1, 1, s=True)
    a.bcc("ne", "chase_16x")
    a.ret()

    # -------------------------------------------------------------------------
    # run_cache_and_tlb_suite(x0 = qos_class)
    # Runs: (1) Cache latency ladder (4K..256M @ 128B stride)
    #       (2) ROB capacity probe (0..1024 NOPs on 256M DRAM chase)
    #       (3) TLB reach ladder (16..8192 pages @ 16KiB stride)
    #       (4) NEON-3D Hot-Path Kernels!
    # -------------------------------------------------------------------------
    # Emit ROB probe functions: rob_fn_<N>(x0=ptrA, x1=ptrB, x2=iters)
    for n in rob_nops:
        a.align(16)
        a.label(f"rob_fn_{n}")
        a.ldr_u(0, 0, 0)
        for _ in range(n):
            a.nop()
        a.ldr_u(1, 1, 0)
        for _ in range(n):
            a.nop()
        a.sub_imm(2, 2, 1, s=True)
        a.bcc("ne", f"rob_fn_{n}")
        a.ret()

    # Emit NEON-3D micro-kernels: kfn_<name>(x0 = iters)
    def emit_kern(name, body_words, wrap_sm=False, set_ah1=False):
        a.align(16)
        a.label("kfn_" + name)
        a.stp_pre(29, 30, 31, -16)
        a.sub_imm(31, 31, 64)
        a.stp_d(8, 9, 31, 0); a.stp_d(10, 11, 31, 16)
        a.stp_d(12, 13, 31, 32); a.stp_d(14, 15, 31, 48)
        a.lea(8, "c_f32a"); a.ldr_q(24, 8, 0)
        a.lea(8, "c_f32b"); a.ldr_q(25, 8, 0)
        a.lea(8, "c_f16");  a.ldr_q(26, 8, 0)
        a.lea(8, "c_u8");   a.ldr_q(27, 8, 0)
        a.lea(8, "c_tbl_r"); a.ldr_q(28, 8, 0)
        a.lea(8, "c_wang1"); a.ldr_q(29, 8, 0)
        a.lea(8, "c_mask8"); a.ldr_q(30, 8, 0)
        for r in [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]:
            a.emit(0x4EA01C00 | (24 << 16) | (24 << 5) | r)
        a.lea(1, "g_kscratch")
        if set_ah1:
            a.emit(0xD53B4409) # mrs x9, fpcr
            a.mov_imm64(10, 0x01080002) # FZ|FZ16|AH
            a.orr_reg(10, 9, 10)
            a.emit(0xD51B440A) # msr fpcr, x10
        if wrap_sm:
            a.emit(E_SMSTART)
            a.emit(E_PTRUE_H)
        a.align(16)
        a.label("klp_" + name)
        for w in body_words:
            a.emit(w)
        a.sub_imm(0, 0, 1, s=True)
        a.bcc("ne", "klp_" + name)
        if wrap_sm:
            a.emit(E_SMSTOP)
        if set_ah1:
            a.emit(0xD51B4409) # restore fpcr
        a.ldp_d(14, 15, 31, 48); a.ldp_d(12, 13, 31, 32)
        a.ldp_d(10, 11, 31, 16); a.ldp_d(8, 9, 31, 0)
        a.add_imm(31, 31, 64)
        a.ldp_post(29, 30, 31, 16)
        a.ret()

    # 1. Reciprocal comparison (4x 4-wide = 16 floats/iter)
    emit_kern("K_FDIV_4S", [e_vfdiv_4s(r, 25, 24) for r in (0,1,2,3)] * 4, set_ah1=True)
    emit_kern("K_FRECPE_1NR", [w for r in (0,1,2,3) for w in (e_vfrecpe_4s(r, 24), e_vfrecps_4s(r+4, 24, r), e_vfmul_4s(r, r, r+4), e_vfmul_4s(r, r, 25))] * 4, set_ah1=True)
    emit_kern("K_FRECPE_0NR", [w for r in (0,1,2,3) for w in (e_vfrecpe_4s(r, 24), e_vfmul_4s(r, r, 25))] * 4, set_ah1=True)

    # 2. Inverse Sqrt comparison (16 floats/iter)
    emit_kern("K_FSQRT_FDIV", [w for r in (0,1,2,3) for w in (e_vfsqrt_4s(r, 24), e_vfdiv_4s(r, 25, r))] * 4, set_ah1=True)
    emit_kern("K_FRSQRTE_1NR", [w for r in (0,1,2,3) for w in (e_vfrsqrte_4s(r, 24), e_vfmul_4s(r+4, r, r), e_vfrsqrts_4s(r+4, 24, r+4), e_vfmul_4s(r, r, r+4))] * 4, set_ah1=True)

    # 3. XRGB8888 4-pixel unpack (16 pixels/iter = 64B load -> R,G,B,A)
    def e_ushr_4s(d, n, sh): return 0x6F200400 | ((32 - sh) << 16) | (n << 5) | d
    def e_vand(d, n, m): return 0x4E201C00 | (m << 16) | (n << 5) | d
    emit_kern("K_UNPACK_SHIFT", [
        w for i in range(4) for w in (
            0x3DC00020 | (i << 10) | 0,        # ldr q0, [x1, #i*16]
            e_vand(1, 0, 30),                  # B
            e_ushr_4s(2, 0, 8), e_vand(2, 2, 30),   # G
            e_ushr_4s(3, 0, 16), e_vand(3, 3, 30),  # R
        )
    ] * 2)
    emit_kern("K_UNPACK_TBL1", [
        w for i in range(4) for w in (
            0x3DC00020 | (i << 10) | 0,        # ldr q0, [x1, #i*16]
            e_vtbl1(1, 0, 28),                 # 1-reg TBL deinterleave!
        )
    ] * 2)
    emit_kern("K_UNPACK_LD4", [0x4C400020] * 2)  # 2x ld4 {v0-v3.16b}, [x1] (= 32 pixels, scale /2 -> 16 px)

    # 4. TAA 1/8 blend (16 bytes/iter x 4 = 64 bytes/iter)
    def e_uxtl_8h(d, n): return 0x2F08A400 | (n << 5) | d
    def e_vadd_8h(d, n, m): return 0x4E608400 | (m << 16) | (n << 5) | d
    def e_vsub_8h(d, n, m): return 0x6E608400 | (m << 16) | (n << 5) | d
    def e_vrshr_8h(d, n, sh): return 0x6F102400 | ((16 - sh) << 16) | (n << 5) | d
    def e_xtn_8b(d, n): return 0x0E212800 | (n << 5) | d
    emit_kern("K_TAA_WIDEN", [
        e_uxtl_8h(0, 27), e_uxtl_8h(1, 28), e_vsub_8h(2, 0, 1), e_vrshr_8h(2, 2, 3), e_vadd_8h(1, 1, 2), e_xtn_8b(3, 1),
        e_uxtl_8h(4, 27), e_uxtl_8h(5, 28), e_vsub_8h(6, 4, 5), e_vrshr_8h(6, 6, 3), e_vadd_8h(5, 5, 6), e_xtn_8b(7, 5),
    ] * 4)
    emit_kern("K_TAA_URHADD", [
        w for r in (0, 2, 4, 6) for w in (
            e_vuhadd_16b(r, 27, 28),
            e_vuhadd_16b(r, r, 28),
            e_vurhadd_16b(r, r, 28),
        )
    ])

    # 5. Film Grain PRNG (16 bytes = 4 pixels x 4 = 16 pixels/iter)
    def e_veor(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
    def e_vmul_4s_i(d, n, m): return 0x4EA09C00 | (m << 16) | (n << 5) | d
    emit_kern("K_GRAIN_WANG", [
        w for r in (0, 1, 2, 3) for w in (
            e_ushr_4s(r+4, r, 16), e_veor(r, r, r+4), e_vmul_4s_i(r, r, 29),
            e_ushr_4s(r+4, r, 15), e_veor(r, r, r+4), e_vmul_4s_i(r, r, 29),
            e_ushr_4s(r+4, r, 16), e_veor(r, r, r+4),
        )
    ])
    emit_kern("K_GRAIN_AESE", [
        w for r in (0, 1, 2, 3) for w in (e_vaese(r, 27), e_vaesmc(r, r))
    ])

    # 6. Morton 8-bit -> 16-bit interleave (8 pixels x 4 = 32 pixels/iter)
    def e_vshl_8h(d, n, sh): return 0x4F105400 | (sh << 16) | (n << 5) | d
    def e_vorr(d, n, m): return 0x4EA01C00 | (m << 16) | (n << 5) | d
    emit_kern("K_MORTON_SHIFT", [
        w for r in (0, 2, 4, 6) for w in (
            e_vshl_8h(r+1, r, 4), e_vorr(r, r, r+1), e_vand(r, r, 29),
            e_vshl_8h(r+1, r, 2), e_vorr(r, r, r+1), e_vand(r, r, 30),
            e_vshl_8h(r+1, r, 1), e_vorr(r, r, r+1), e_vand(r, r, 28),
        )
    ])
    emit_kern("K_MORTON_PMULL", [
        w for r in (0, 1, 2, 3) for w in (
            e_vpmull_8h(r, 27, 27),
            e_vpmull_8h(r+4, 28, 28),
            e_vshl_8h(r+4, r+4, 1),
            e_vorr(r, r, r+4),
        )
    ])

    # 7. Neural Cloth 16x16x32 FP16->FP32 GEMM tile (8192 FMAs/iter!)
    #   NEON FMLAL: 16x16x32 = 8192 FMAs / 4 FMAs per FMLAL = 2048 FMLALs (we do 256 FMLALs = 1024 FMAs/iter)
    #   SME FMOPA.H->S: 1 FMOPA.H->S = 512 FMAs -> 2 FMOPA.H->S = 1024 FMAs/iter! (16x = 8192 FMAs -> compare 1024 FMAs/iter!)
    emit_kern("K_CLOTH_NEON", [e_vfmlal_4s(r, 26, 26) for _ in range(32) for r in (0,1,2,3,4,5,6,7)]) # 256 FMLAL = 1024 FMAs/iter
    emit_kern("K_CLOTH_SME",  [e_fmopa_hs(0, 26, 26), e_fmopa_hs(1, 26, 26)], wrap_sm=True)           # 2 FMOPA.H->S = 1024 FMAs/iter!

    # -------------------------------------------------------------------------
    # Bandwidth worker kernels: bw_fn(x0=buf, x1=n_bytes, x2=passes)
    # mode 0=LDP Q (64B/step), 1=STP Q (64B/step), 2=STNP Q (64B/step), 3=DC ZVA (64B/step)
    # -------------------------------------------------------------------------
    def emit_bw_fn(name, mode):
        a.align(16)
        a.label("bwfn_" + name)
        a.lea(8, "c_f32a"); a.ldr_q(0, 8, 0); a.ldr_q(1, 8, 0); a.ldr_q(2, 8, 0); a.ldr_q(3, 8, 0)
        a.label("bw_outer_" + name)
        a.mov(3, 0)         # ptr = buf
        a.add_reg(4, 0, 1)  # end = buf + n_bytes
        a.align(16)
        a.label("bw_inner_" + name)
        if mode == 0:  # LDP Q 128B/iter
            a.emit(0xAD400460) # ldp q0, q1, [x3, #0]
            a.emit(0xAD410C62) # ldp q2, q3, [x3, #32]
            a.emit(0xAD421464) # ldp q4, q5, [x3, #64]
            a.emit(0xAD431C66) # ldp q6, q7, [x3, #96]
            a.add_imm(3, 3, 128)
        elif mode == 1: # STP Q 128B/iter
            a.emit(0xAD000460) # stp q0, q1, [x3, #0]
            a.emit(0xAD010C62) # stp q2, q3, [x3, #32]
            a.emit(0xAD021464) # stp q4, q5, [x3, #64]
            a.emit(0xAD031C66) # stp q6, q7, [x3, #96]
            a.add_imm(3, 3, 128)
        elif mode == 2: # STNP Q 128B/iter
            a.emit(0xAC000460) # stnp q0, q1, [x3, #0]
            a.emit(0xAC010C62) # stnp q2, q3, [x3, #32]
            a.emit(0xAC021464) # stnp q4, q5, [x3, #64]
            a.emit(0xAC031C66) # stnp q6, q7, [x3, #96]
            a.add_imm(3, 3, 128)
        else:           # DC ZVA 64B x 2 = 128B/iter
            a.emit(0xD50B7423) # dc zva, x3
            a.add_imm(3, 3, 64)
            a.emit(0xD50B7423) # dc zva, x3
            a.add_imm(3, 3, 64)
        a.cmp_reg(3, 4); a.bcc("lo", "bw_inner_" + name)
        a.sub_imm(2, 2, 1, s=True); a.bcc("ne", "bw_outer_" + name)
        a.ret()

    emit_bw_fn("ldp", 0)
    emit_bw_fn("stp", 1)
    emit_bw_fn("stnp", 2)
    emit_bw_fn("zva", 3)

    # -------------------------------------------------------------------------
    # bw_worker_thread(x0 = &g_bw_args[i])
    # Arg struct (64B): +0=buf, +8=nbytes, +16=passes, +24=fn_ptr, +32=qos, +40=nthreads
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("bw_worker_thread")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16)
    a.mov(19, 0)
    a.ldr_u(0, 19, 32); a.movz(1, 0, w=True); a.call_got("pthread_set_qos_class_self_np")
    a.ldr_u(0, 19, 32); a.cmp_imm(0, QOS_BACKGROUND); a.bcc("ne", "bww_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True); a.call_got("setpriority")
    a.label("bww_nobg")
    a.movz(0, 2000, w=True); a.call_got("usleep")
    # Barrier
    a.lea(2, "g_bar"); a.movz(1, 1, w=True); a.emit(0xB8E10043)
    a.ldr_u(20, 19, 40, w=True)
    a.label("bww_wait")
    a.emit(0x88DFFC43); a.cmp_reg(3, 20, w=True); a.bcc("lo", "bww_wait")

    a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
    a.mov(20, 0)
    a.ldr_u(0, 19, 0); a.ldr_u(1, 19, 8); a.ldr_u(2, 19, 16); a.ldr_u(16, 19, 24)
    a.blr(16)
    a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
    a.sub_reg(0, 0, 20)
    # Atomic max into g_mt_ns via CAS loop
    a.lea(2, "g_mt_ns")
    a.label("bww_max")
    a.ldr_u(3, 2, 0)
    a.cmp_reg(0, 3); a.bcc("ls", "bww_done")
    a.emit(0xC8E3FC40) # casal x3, x0, [x2] -> old in x3
    a.cmp_reg(3, 0); a.bcc("lo", "bww_max")
    a.label("bww_done")
    a.movz(0, 0)
    a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16); a.ret()

    # run_bw_test(x0=label, x1=n_p, x2=n_e, x3=bytes_per_t, x4=passes, x5=bwfn)
    a.align(16)
    a.label("run_bw_test")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16); a.stp_pre(21, 22, 31, -16); a.stp_pre(23, 24, 31, -16); a.stp_pre(25, 26, 31, -16)
    a.mov(19, 0)  # label
    a.mov(20, 1)  # n_p
    a.mov(21, 2)  # n_e
    a.mov(22, 3)  # bytes_per_t
    a.mov(23, 4)  # passes
    a.mov(24, 5)  # bwfn
    a.add_reg(25, 20, 21) # total_t

    a.lea(6, "g_bar"); a.str_u(31, 6, 0, w=True)
    a.lea(6, "g_mt_ns"); a.str_u(31, 6, 0)

    a.movz(26, 0) # i = 0
    a.label("rbt_sp")
    a.cmp_reg(26, 25); a.bcc("hs", "rbt_jn")
    a.lea(6, "g_bw_args"); a.lsl_imm(7, 26, 6); a.add_reg(6, 6, 7)
    # buf = g_bigbuf + i * max(bytes_per_t, 4096) -- wait: if 10T x 16M = 160M <= 256M!
    a.lea(7, "g_bigbuf"); a.ldr_u(7, 7, 0)
    a.emit(0x9B167F48) # mul x8, x26, x22
    a.add_reg(7, 7, 8)
    a.str_u(7, 6, 0)
    a.str_u(22, 6, 8)
    a.str_u(23, 6, 16)
    a.str_u(24, 6, 24)
    # qos = USER_INTERACTIVE if i < n_p else BACKGROUND
    a.cmp_reg(26, 20)
    a.movz(7, QOS_USER_INTERACTIVE); a.movz(8, QOS_BACKGROUND)
    a.csel(7, 7, 8, 3) # lo -> P, else E
    a.str_u(7, 6, 32)
    a.str_u(25, 6, 40)

    a.lea(0, "g_tids"); a.lsl_imm(7, 26, 3); a.add_reg(0, 0, 7)
    a.movz(1, 0); a.adr(2, "bw_worker_thread"); a.mov(3, 6)
    a.call_got("pthread_create")
    a.add_imm(26, 26, 1); a.b("rbt_sp")

    a.label("rbt_jn")
    a.movz(26, 0)
    a.label("rbt_jlp")
    a.cmp_reg(26, 25); a.bcc("hs", "rbt_pr")
    a.lea(6, "g_tids"); a.lsl_imm(7, 26, 3); a.add_reg(6, 6, 7)
    a.ldr_u(0, 6, 0); a.movz(1, 0); a.call_got("pthread_join")
    a.add_imm(26, 26, 1); a.b("rbt_jlp")

    a.label("rbt_pr")
    # total_bytes = total_t * bytes_per_t * passes
    a.emit(0x9B167F21) # mul x1, x25, x22
    a.emit(0x9B177C21) # mul x1, x1, x23
    a.lea(6, "g_mt_ns"); a.ldr_u(2, 6, 0)
    a.mov(0, 19)
    a.bl("print_kv3")

    a.ldp_post(25, 26, 31, 16); a.ldp_post(23, 24, 31, 16); a.ldp_post(21, 22, 31, 16); a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16)
    a.ret()

    # -------------------------------------------------------------------------
    # Core-to-core ping-pong: 200,000 round-trips (400,000 hops!)
    # c2c_t0(x0=qos): waits for odd, writes even; c2c_t1(x0=qos): waits for even, writes odd
    # -------------------------------------------------------------------------
    C2C_RT = 200000
    a.align(16)
    a.label("c2c_t0")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16)
    a.mov(19, 0)
    a.movz(1, 0, w=True); a.call_got("pthread_set_qos_class_self_np")
    a.cmp_imm(19, QOS_BACKGROUND); a.bcc("ne", "c2c0_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True); a.call_got("setpriority")
    a.label("c2c0_nobg")
    a.movz(0, 3000, w=True); a.call_got("usleep")
    a.lea(19, "g_c2c_a")
    a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np"); a.mov(20, 0)
    a.movz(1, 1, w=True) # seq = 1, 3, 5...
    a.mov_imm64(2, C2C_RT * 2)
    a.label("c2c0_lp")
    a.emit(0x889FFE61) # stlr w1, [x19]
    a.add_imm(1, 1, 1, w=True)
    a.label("c2c0_w")
    a.emit(0x88DFFE63) # ldar w3, [x19]
    a.cmp_reg(3, 1, w=True); a.bcc("ne", "c2c0_w")
    a.add_imm(1, 1, 1, w=True)
    a.cmp_reg(1, 2, w=True); a.bcc("lo", "c2c0_lp")
    a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
    a.sub_reg(0, 0, 20)
    a.lea(1, "g_c2c_ns"); a.str_u(0, 1, 0)
    a.movz(0, 0)
    a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16); a.ret()

    a.align(16)
    a.label("c2c_t1")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16)
    a.mov(19, 0)
    a.movz(1, 0, w=True); a.call_got("pthread_set_qos_class_self_np")
    a.cmp_imm(19, QOS_BACKGROUND); a.bcc("ne", "c2c1_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True); a.call_got("setpriority")
    a.label("c2c1_nobg")
    a.movz(0, 3000, w=True); a.call_got("usleep")
    a.lea(19, "g_c2c_a")
    a.movz(1, 1, w=True)
    a.mov_imm64(2, C2C_RT * 2)
    a.label("c2c1_lp")
    a.label("c2c1_w")
    a.emit(0x88DFFE63) # ldar w3, [x19]
    a.cmp_reg(3, 1, w=True); a.bcc("ne", "c2c1_w")
    a.add_imm(1, 1, 1, w=True)
    a.emit(0x889FFE61) # stlr w1, [x19]
    a.add_imm(1, 1, 1, w=True)
    a.cmp_reg(1, 2, w=True); a.bcc("lo", "c2c1_lp")
    a.movz(0, 0)
    a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16); a.ret()

    # run_c2c(x0=label, x1=qos0, x2=qos1)
    a.align(16)
    a.label("run_c2c")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16); a.stp_pre(21, 22, 31, -16)
    a.mov(19, 0); a.mov(20, 1); a.mov(21, 2)
    a.lea(3, "g_c2c_a"); a.str_u(31, 3, 0, w=True)
    a.lea(0, "g_tids"); a.movz(1, 0); a.adr(2, "c2c_t1"); a.mov(3, 21); a.call_got("pthread_create")
    a.lea(0, "g_tids"); a.add_imm(0, 0, 8); a.movz(1, 0); a.adr(2, "c2c_t0"); a.mov(3, 20); a.call_got("pthread_create")
    a.lea(3, "g_tids"); a.ldr_u(0, 3, 0); a.movz(1, 0); a.call_got("pthread_join")
    a.lea(3, "g_tids"); a.ldr_u(0, 3, 8); a.movz(1, 0); a.call_got("pthread_join")
    a.mov(0, 19); a.mov_imm64(1, C2C_RT * 2); a.lea(3, "g_c2c_ns"); a.ldr_u(2, 3, 0)
    a.bl("print_kv3")
    a.ldp_post(21, 22, 31, 16); a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16); a.ret()

    # -------------------------------------------------------------------------
    # core_mem_thread(x0 = qos): runs Cache + ROB + TLB + Kernels on P or E!
    # -------------------------------------------------------------------------
    a.align(16)
    a.label("core_mem_thread")
    a.stp_pre(29, 30, 31, -16); a.stp_pre(19, 20, 31, -16); a.stp_pre(21, 22, 31, -16); a.stp_pre(23, 24, 31, -16)
    a.mov(19, 0) # qos
    a.movz(1, 0, w=True); a.call_got("pthread_set_qos_class_self_np")
    a.cmp_imm(19, QOS_BACKGROUND); a.bcc("ne", "cmt_nobg")
    a.movz(0, PRIO_DARWIN_THREAD, w=True); a.movz(1, 0, w=True); a.movz(2, PRIO_DARWIN_BG, w=True); a.call_got("setpriority")
    a.label("cmt_nobg")
    a.movz(0, 5000, w=True); a.call_got("usleep")
    a.lea(20, "g_bigbuf"); a.ldr_u(20, 20, 0) # x20 = 256 MiB arena

    # 1. Cache latency ladder
    a.cmp_imm(19, QOS_USER_INTERACTIVE); a.bcc("ne", "cmt_he")
    a.lea(0, "s_hdr_cache_p"); a.b("cmt_hp")
    a.label("cmt_he"); a.lea(0, "s_hdr_cache_e")
    a.label("cmt_hp"); a.bl("write_cstr")

    for kb in cache_sizes_kib:
        n_nodes = (kb * 1024) // 128
        iters = 200000 if kb <= 512 else (50000 if kb <= 16384 else 8000)
        a.mov(0, 20); a.mov_imm64(1, n_nodes); a.movz(2, 128)
        a.bl("build_sattolo")
        # Warmup
        a.mov(0, 20); a.mov_imm64(1, max(1000, iters // 8)); a.bl("chase_16x")
        a.mov(21, 0)
        # Timed run (best of 2)
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np"); a.mov(22, 0)
        a.mov(0, 21); a.mov_imm64(1, iters); a.bl("chase_16x")
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
        a.sub_reg(2, 0, 22)
        a.lea(0, f"sc_{kb}"); a.mov_imm64(1, iters * 16)
        a.bl("print_kv3")

    # 2. ROB probe (on 128 MiB random chase, two independent chains ptrA=buf, ptrB=buf+64M)
    a.cmp_imm(19, QOS_USER_INTERACTIVE); a.bcc("ne", "cmt_re")
    a.lea(0, "s_hdr_rob_p"); a.b("cmt_rp")
    a.label("cmt_re"); a.lea(0, "s_hdr_rob_e")
    a.label("cmt_rp"); a.bl("write_cstr")

    a.mov(0, 20); a.mov_imm64(1, (64 * 1024 * 1024) // 128); a.movz(2, 128); a.bl("build_sattolo")
    a.mov_imm64(21, 64 * 1024 * 1024); a.add_reg(21, 20, 21)
    a.mov(0, 21); a.mov_imm64(1, (64 * 1024 * 1024) // 128); a.movz(2, 128); a.bl("build_sattolo")
    ROB_ITERS = 30000
    for n in rob_nops:
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np"); a.mov(22, 0)
        a.mov(0, 20); a.mov(1, 21); a.mov_imm64(2, ROB_ITERS); a.bl(f"rob_fn_{n}")
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
        a.sub_reg(2, 0, 22)
        a.lea(0, f"sr_{n}"); a.mov_imm64(1, ROB_ITERS)
        a.bl("print_kv3")

    # 3. 16 KiB-Page TLB reach ladder
    a.cmp_imm(19, QOS_USER_INTERACTIVE); a.bcc("ne", "cmt_te")
    a.lea(0, "s_hdr_tlb_p"); a.b("cmt_tp")
    a.label("cmt_te"); a.lea(0, "s_hdr_tlb_e")
    a.label("cmt_tp"); a.bl("write_cstr")

    for p in tlb_pages:
        iters = 80000 if p <= 512 else 20000
        a.mov(0, 20); a.mov_imm64(1, p); a.mov_imm64(2, 16384 + 128) # 16KiB+128B avoids L1 set aliasing!
        a.bl("build_sattolo")
        a.mov(0, 20); a.mov_imm64(1, 2000); a.bl("chase_16x"); a.mov(21, 0)
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np"); a.mov(22, 0)
        a.mov(0, 21); a.mov_imm64(1, iters); a.bl("chase_16x")
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
        a.sub_reg(2, 0, 22)
        a.lea(0, f"st_{p}"); a.mov_imm64(1, iters * 16)
        a.bl("print_kv3")

    # 4. NEON-3D Hot-Path Micro-Kernels
    a.cmp_imm(19, QOS_USER_INTERACTIVE); a.bcc("ne", "cmt_ke")
    a.lea(0, "s_hdr_kern_p"); a.b("cmt_kp")
    a.label("cmt_ke"); a.lea(0, "s_hdr_kern_e")
    a.label("cmt_kp"); a.bl("write_cstr")

    for nm in kern_names:
        it = 200000 if "CLOTH_NEON" not in nm else 50000
        if "CLOTH_SME" in nm:
            it = 200000
        # Best of 3 runs
        a.movn(23, 0) # best = MAX
        a.movz(24, 3)
        a.label(f"kr_{nm}")
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np"); a.mov(22, 0)
        a.mov_imm64(0, it); a.bl("kfn_" + nm)
        a.movz(0, CLOCK_UPTIME_RAW, w=True); a.call_got("clock_gettime_nsec_np")
        a.sub_reg(0, 0, 22)
        a.cmp_reg(0, 23); a.csel(23, 0, 23, 3)
        a.sub_imm(24, 24, 1); a.cbnz(24, f"kr_{nm}")
        a.lea(0, "sk_" + nm); a.mov_imm64(1, it); a.mov(2, 23)
        a.bl("print_kv3")

    a.movz(0, 0)
    a.ldp_post(23, 24, 31, 16); a.ldp_post(21, 22, 31, 16); a.ldp_post(19, 20, 31, 16); a.ldp_post(29, 30, 31, 16)
    a.ret()

    # =========================================================================
    # MAIN ENTRY POINT
    # =========================================================================
    a.align(16)
    a.label("main_entry")
    a.stp_pre(29, 30, 31, -16)

    # mmap(NULL, 256 MiB, PROT_RW, MAP_PRIVATE|MAP_ANON, -1, 0)
    a.movz(0, 0); a.mov_imm64(1, 256 * 1024 * 1024)
    a.movz(2, PROT_RW, w=True); a.movz(3, MAP_PRIVATE_ANON, w=True)
    a.movn(4, 0, w=True); a.movz(5, 0)
    a.call_got("mmap")
    a.lea(1, "g_bigbuf"); a.str_u(0, 1, 0)

    # Touch every 16 KiB page once so physical memory is pre-faulted
    a.mov(1, 0); a.mov_imm64(2, 256 * 1024 * 1024); a.add_reg(2, 1, 2)
    a.label("pf_lp")
    a.str_u(31, 1, 0); a.mov_imm64(3, 16384); a.add_reg(1, 1, 3)
    a.cmp_reg(1, 2); a.bcc("lo", "pf_lp")

    # 1. P-core Cache + ROB + TLB + Kernels
    a.lea(0, "g_tids"); a.movz(1, 0); a.adr(2, "core_mem_thread"); a.movz(3, QOS_USER_INTERACTIVE); a.call_got("pthread_create")
    a.lea(1, "g_tids"); a.ldr_u(0, 1, 0); a.movz(1, 0); a.call_got("pthread_join")

    # 2. E-core Cache + ROB + TLB + Kernels
    a.lea(0, "g_tids"); a.movz(1, 0); a.adr(2, "core_mem_thread"); a.movz(3, QOS_BACKGROUND); a.call_got("pthread_create")
    a.lea(1, "g_tids"); a.ldr_u(0, 1, 0); a.movz(1, 0); a.call_got("pthread_join")

    # 3. Streaming Bandwidth Suite (L1 32K, L2 2M, DRAM 16M/thread)
    a.lea(0, "s_hdr_bw"); a.bl("write_cstr")
    bw_tests = [
        ("BW_LDP_L1_1P",  1, 0, 32768, 40000, "ldp"),
        ("BW_STP_L1_1P",  1, 0, 32768, 40000, "stp"),
        ("BW_STNP_L1_1P", 1, 0, 32768, 40000, "stnp"),
        ("BW_ZVA_L1_1P",  1, 0, 32768, 40000, "zva"),
        ("BW_LDP_L2_1P",  1, 0, 2*1024*1024, 500, "ldp"),
        ("BW_STP_L2_1P",  1, 0, 2*1024*1024, 500, "stp"),
        ("BW_STNP_L2_1P", 1, 0, 2*1024*1024, 500, "stnp"),
        ("BW_ZVA_L2_1P",  1, 0, 2*1024*1024, 500, "zva"),
        ("BW_LDP_DR_1P",  1, 0, 64*1024*1024, 16, "ldp"),
        ("BW_STP_DR_1P",  1, 0, 64*1024*1024, 16, "stp"),
        ("BW_STNP_DR_1P", 1, 0, 64*1024*1024, 16, "stnp"),
        ("BW_ZVA_DR_1P",  1, 0, 64*1024*1024, 16, "zva"),
        ("BW_LDP_L1_1E",  0, 1, 32768, 25000, "ldp"),
        ("BW_STP_L1_1E",  0, 1, 32768, 25000, "stp"),
        ("BW_STNP_L1_1E", 0, 1, 32768, 25000, "stnp"),
        ("BW_ZVA_L1_1E",  0, 1, 32768, 25000, "zva"),
        ("BW_LDP_L2_1E",  0, 1, 2*1024*1024, 250, "ldp"),
        ("BW_STP_L2_1E",  0, 1, 2*1024*1024, 250, "stp"),
        ("BW_STNP_L2_1E", 0, 1, 2*1024*1024, 250, "stnp"),
        ("BW_ZVA_L2_1E",  0, 1, 2*1024*1024, 250, "zva"),
        ("BW_LDP_DR_1E",  0, 1, 64*1024*1024, 10, "ldp"),
        ("BW_STP_DR_1E",  0, 1, 64*1024*1024, 10, "stp"),
        ("BW_STNP_DR_1E", 0, 1, 64*1024*1024, 10, "stnp"),
        ("BW_ZVA_DR_1E",  0, 1, 64*1024*1024, 10, "zva"),
        ("BW_LDP_DR_4P",  4, 0, 32*1024*1024, 16, "ldp"),
        ("BW_STP_DR_4P",  4, 0, 32*1024*1024, 16, "stp"),
        ("BW_STNP_DR_4P", 4, 0, 32*1024*1024, 16, "stnp"),
        ("BW_ZVA_DR_4P",  4, 0, 32*1024*1024, 16, "zva"),
        ("BW_LDP_DR_6E",  0, 6, 24*1024*1024, 12, "ldp"),
        ("BW_LDP_DR_10T", 4, 6, 24*1024*1024, 16, "ldp"),
        ("BW_STP_DR_10T", 4, 6, 24*1024*1024, 16, "stp"),
        ("BW_STNP_DR_10T",4, 6, 24*1024*1024, 16, "stnp"),
        ("BW_ZVA_DR_10T", 4, 6, 24*1024*1024, 16, "zva"),
    ]
    for nm, np_, ne_, bpt, passes, fn in bw_tests:
        a.lea(0, "sbw_" + nm); a.movz(1, np_); a.movz(2, ne_)
        a.mov_imm64(3, bpt); a.mov_imm64(4, passes); a.adr(5, "bwfn_" + fn)
        a.bl("run_bw_test")

    # 4. Core-to-Core Bounce Latency (P<->P, E<->E, P<->E)
    a.lea(0, "s_hdr_c2c"); a.bl("write_cstr")
    a.lea(0, "sc2c_C2C_PP"); a.movz(1, QOS_USER_INTERACTIVE); a.movz(2, QOS_USER_INTERACTIVE); a.bl("run_c2c")
    a.lea(0, "sc2c_C2C_EE"); a.movz(1, QOS_BACKGROUND);       a.movz(2, QOS_BACKGROUND);       a.bl("run_c2c")
    a.lea(0, "sc2c_C2C_PE"); a.movz(1, QOS_USER_INTERACTIVE); a.movz(2, QOS_BACKGROUND);       a.bl("run_c2c")

    a.movz(0, 0, w=True); a.call_got("exit")

    text_bytes = a.assemble(db)
    assert align_up(TEXT_OFF + len(text_bytes), PAGE_SIZE) <= TEXT_SEG_PAGES * PAGE_SIZE, (
        f"text too big ({len(text_bytes)} B), bump TEXT_SEG_PAGES!"
    )
    need_text = TEXT_SEG_PAGES * PAGE_SIZE - TEXT_OFF
    text_bytes = text_bytes + b"\x00" * (need_text - len(text_bytes))

    entry_off = a.labels["main_entry"] - TEXT_VMADDR
    macho = emit_macho_binary(text_bytes, TEXT_OFF, entry_off, db, ident="m4_mem_probe")
    os.makedirs(BUILD_DIR, exist_ok=True)
    out_path = os.path.join(BUILD_DIR, "m4_mem_probe")
    with open(out_path, "wb") as f:
        f.write(macho)
    os.chmod(out_path, 0o755)
    print(f"Emitted Apple M4 mem/uArch probe: {out_path} ({len(macho):,} bytes, code={a.pc - (TEXT_VMADDR + TEXT_OFF):,} B)")


if __name__ == "__main__":
    build_mem_probe()
