#!/usr/bin/env python3
"""
Pure-zerolang Bare-Metal macOS ARM64 / Apple M4 Mach-O 64-bit Emitter for NEON-3D.

ZERO Xcode. ZERO Clang. ZERO LLVM. ZERO assembler. ZERO ld64. ZERO codesign. ZERO C.

Emits a complete, standalone, ad-hoc linker-signed macOS ARM64 Mach-O 64-bit binary
and its corresponding `.hex` file directly from Python:
  - build/neon3d_m4               (standalone ~256 KiB signed ARM64 Mach-O executable)
  - src/aarch64/neon3d_m4_macho.hex (pure machine-code hex dump)

Architecture:
  - Segment __TEXT (RX, VM 0x100000000, __text at +0x1000):
      * 0x1000010B0..~0x100036200: Complete NEON-3D Apple M4 AArch64 engine
        (10-core 4P+6E 128B-isolated work-stealing TBDR V-Buffer, NEON + FP16 +
        FEAT_RPRES + 512-bit SME neural cloth, TAA, 180-deg motion blur, GTAO,
        5-stage Bloom, ACES + CAS, 8-wide FP16 DoF, Jolt Physics, Skeletal Skinning,
        24-reg Lua JIT, 16-voice Hybrid Polyphonic Audio Engine) with zero GPR x18 writes
        and ONLY the OS-privileged boundaries hooked:
          1. svc #0           -> stp x29, x30, [sp, #-16]!; bl macos_svc_tramp; ldp ...
          2. dc cvau/ic ivau  -> nop; isb (ljc_flush) -> svc #900 (sys_icache_invalidate + JIT RX)
          3. lua_jit_compile  -> svc #901 (pthread_jit_write_protect_np(0) for W^X JIT writes)
      * ~0x100036200..end: Pure-emitted AArch64 macOS Darwin Runtime:
          - macos_entry (main(argc,argv) -> Linux initial stack, env hooks for
            NEON3D_FLAME_OUT 10-core Mach PC sampler & NEON3D_PROF_OUT phase profiler, _start)
          - macos_svc_tramp (800B full-register + FPCR trampoline, x18 untouched)
          - macos_syscall_dispatch (POSIX open/read/write/pread/lseek/close, mmap+MAP_JIT,
            os_sync_wait_on_address/wake futex, clock_gettime(CLOCK_UPTIME_RAW),
            pthread_create + QOS_CLASS_USER_INTERACTIVE/INITIATED pinning,
            synthetic Wayland wire -> native AppKit/CoreGraphics bridge)
          - macos_ensure_window / macos_present_buffer / macos_pump_events
            (native NSApplication + NSWindow + CALayer + zero-swizzle 0x2006 CGImageCreate,
            128B Mac CGKeyCode -> evdev LUT, raw deltaX/deltaY mouse look)
          - macos_start_audio / macos_aq_callback (48 kHz 16-bit stereo CoreAudio AudioQueue
            calling bare-metal AArch64 audio_mix_block directly + Shoothouse WAV bank loader)
          - macos_flame_thread (opt-in Mach thread_suspend + thread_get_state(ARM_THREAD_STATE64)
            10-core PC-sampling profiler for P-core & E-core flamegraphs)
  - Segment __DATA (RW, 16 KiB aligned after __TEXT):
      * __got (LC_DYLD_CHAINED_FIXUPS bound against libSystem, libobjc, AppKit,
        CoreGraphics, CoreFoundation, AudioToolbox, QuartzCore)
      * __data (strings, 128B keycode LUT, AudioStreamBasicDescription, WAV bank paths)
      * __bss (S_ZEROFILL globals, 0 bytes on disk)
  - Segment __LINKEDIT (RO):
      * LC_DYLD_CHAINED_FIXUPS + SHA-256 ad-hoc linker LC_CODE_SIGNATURE (v0x20400)
"""
import hashlib
import os
import re
import struct
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
HEX_DIR = os.path.join(REPO_ROOT, "src", "aarch64")

os.environ["NEON3D_TARGET"] = "m4"
os.makedirs(BUILD_DIR, exist_ok=True)
os.makedirs(HEX_DIR, exist_ok=True)
sys.path.insert(0, SCRIPTS_DIR)

from emit_audio_engine import AUDIO_BANK
from macho_builder import (
    DYLIB_APPKIT,
    DYLIB_AUDIO,
    DYLIB_CF,
    DYLIB_CG,
    DYLIB_OBJC,
    DYLIB_QUARTZ,
    DYLIB_SYSTEM,
    MachODataBuilder,
    PAGE_SIZE,
    TEXT_VMADDR,
    align_up,
    emit_macho_binary,
)

# ---------------------------------------------------------------------------
# macOS System Framework Dynamic Imports (resolved by dyld via chained fixups)
# ---------------------------------------------------------------------------
IMPORTS = [
    (DYLIB_SYSTEM, [
        "open",
        "close",
        "lseek",
        "read",
        "write",
        "pread",
        "mmap",
        "munmap",
        "clock_gettime",
        "pthread_create",
        "pthread_detach",
        "pthread_set_qos_class_self_np",
        "pthread_jit_write_protect_np",
        "sys_icache_invalidate",
        "os_sync_wait_on_address",
        "os_sync_wake_by_address_any",
        "os_sync_wake_by_address_all",
        "mach_thread_self",
        "thread_suspend",
        "thread_resume",
        "thread_get_state",
        "usleep",
        "getenv",
        "_exit",
    ]),
    (DYLIB_OBJC, [
        "objc_getClass",
        "sel_registerName",
        "objc_msgSend",
        "objc_autoreleasePoolPush",
        "objc_autoreleasePoolPop",
    ]),
    (DYLIB_CG, [
        "CGColorSpaceCreateDeviceRGB",
        "CGDataProviderCreateWithData",
        "CGDataProviderRelease",
        "CGImageCreate",
        "CGImageRelease",
        "CGAssociateMouseAndMouseCursorPosition",
        "CGMainDisplayID",
        "CGDisplayCopyDisplayMode",
        "CGDisplayModeGetRefreshRate",
        "CGDisplayModeRelease",
    ]),
    (DYLIB_APPKIT, [
        "NSApplicationLoad",
    ]),
    (DYLIB_CF, [
        "CFRelease",
    ]),
    (DYLIB_AUDIO, [
        "AudioQueueNewOutput",
        "AudioQueueAllocateBuffer",
        "AudioQueueEnqueueBuffer",
        "AudioQueueStart",
        "AudioQueueStop",
        "AudioQueueDispose",
    ]),
    (DYLIB_QUARTZ, [
        "CACurrentMediaTime",
    ]),
]

# 128-byte macOS CGKeyCode -> Linux evdev keycode LUT (O(1) single LDRB!)
MAC_KEY_TO_EVDEV = bytearray(128)
_mac_map = {
    0x35: 1,   # Escape
    0x12: 2, 0x13: 3, 0x14: 4, 0x15: 5, 0x17: 6, 0x16: 7,  # 1..6
    0x1B: 12,  # -
    0x18: 13,  # =
    0x33: 14,  # Backspace / Delete
    0x0C: 16,  # Q
    0x0D: 17,  # W
    0x0E: 18,  # E
    0x0F: 19,  # R
    0x11: 20,  # T
    0x1F: 24,  # O
    0x21: 26,  # [
    0x1E: 27,  # ]
    0x00: 30,  # A
    0x01: 31,  # S
    0x02: 32,  # D
    0x03: 33,  # F
    0x05: 34,  # G
    0x25: 38,  # L
    0x07: 45,  # X
    0x08: 46,  # C
    0x09: 47,  # V
    0x0B: 48,  # B
    0x2D: 49,  # N
    0x2B: 51,  # ,
    0x2F: 52,  # .
    0x31: 57,  # Space
    0x60: 63,  # F5
    0x7E: 103, # Up
    0x7B: 105, # Left
    0x7C: 106, # Right
    0x7D: 108, # Down
}
for _mk, _ev in _mac_map.items():
    MAC_KEY_TO_EVDEV[_mk] = _ev

# Selectors used by our native AppKit / CoreGraphics bridge (registered once at window init)
OBJC_SELECTORS = [
    ("sel_sharedApp",     "sharedApplication"),
    ("sel_setActPol",     "setActivationPolicy:"),
    ("sel_finishLaunch",  "finishLaunching"),
    ("sel_activate",      "activateIgnoringOtherApps:"),
    ("sel_alloc",         "alloc"),
    ("sel_initWin",       "initWithContentRect:styleMask:backing:defer:"),
    ("sel_setTitle",      "setTitle:"),
    ("sel_makeKey",       "makeKeyAndOrderFront:"),
    ("sel_contentView",   "contentView"),
    ("sel_setWantsLayer", "setWantsLayer:"),
    ("sel_layer",         "layer"),
    ("sel_setContents",   "setContents:"),
    ("sel_strUTF8",       "stringWithUTF8String:"),
    ("sel_initUTF8",      "initWithUTF8String:"),
    ("sel_nextEvent",     "nextEventMatchingMask:untilDate:inMode:dequeue:"),
    ("sel_sendEvent",     "sendEvent:"),
    ("sel_type",          "type"),
    ("sel_keyCode",       "keyCode"),
    ("sel_isARepeat",     "isARepeat"),
    ("sel_modFlags",      "modifierFlags"),
    ("sel_deltaX",        "deltaX"),
    ("sel_deltaY",        "deltaY"),
    ("sel_isVisible",     "isVisible"),
    ("sel_bounds",        "bounds"),
    ("sel_hide",          "hide"),
    ("sel_unhide",        "unhide"),
    ("sel_setAccMouse",   "setAcceptsMouseMovedEvents:"),
    ("sel_setReleased",   "setReleasedWhenClosed:"),
    ("sel_flush",         "flush"),
    ("sel_isActive",      "isActive"),
]

# Flamegraph sample buffer capacity: 524,288 samples * 8B = 4 MiB (zero-cost BSS)
FLAME_MAX_SAMPLES = 524288


# ---------------------------------------------------------------------------
# Emit Pure-AArch64 macOS Darwin Runtime into A64HexBuilder `b`
# ---------------------------------------------------------------------------
def emit_macos_runtime(b, ns):
    """
    Appends the complete pure-AArch64 macOS ARM64 runtime right after the
    NEON-3D engine in __TEXT.__text. Zero C code, zero GPR x18 writes.
    """
    ARENA_BYTES = ns["ARENA_BYTES"]
    OFF_WPOOL   = ns["OFF_WPOOL"]
    OFF_STATE   = ns["OFF_STATE"]
    OFF_PROF    = ns["OFF_PROF"]
    ST_WIN_W    = ns["ST_WIN_W"]
    ST_WIN_H    = ns["ST_WIN_H"]
    ST_FPS_ON   = ns["ST_FPS_ON"]
    OFF_AUDIO_CLIPS    = 0x5C820000
    OFF_AUDIO_PCM_HEAP = 0x5C830000
    AUDIO_PCM_HEAP_MAX = 32 * 1024 * 1024

    # Fixup helpers resolved against MachODataBuilder vmaddrs:
    #   ("adrp_data", sym) -> adrp rd, page(sym_va)
    #   ("add_data",  sym) -> add  rd, rn, lo12(sym_va)
    #   ("adrp_got",  fn)  -> adrp rd, page(got_va)
    #   ("ldr_got",   fn)  -> ldr  rt, [rn, lo12(got_va)]
    def lea_data(rd, sym):
        b.emit(0x90000000 | rd, f"adrp x{rd}, {sym}", ("adrp_data", sym))
        b.emit(0x91000000 | (rd << 5) | rd, f"add x{rd}, x{rd}, :lo12:{sym}", ("add_data", sym))

    def call_got(fn):
        b.emit(0x90000000 | 16, f"adrp x16, _got_{fn}", ("adrp_got", fn))
        b.emit(0xF9400000 | (16 << 5) | 16, f"ldr x16, [x16, :lo12:_got_{fn}]", ("ldr_got", fn))
        b.blr(16)

    def load_g64(rd, sym, tmp=16):
        lea_data(tmp, sym)
        b.ldr_u(rd, tmp, 0)

    def store_g64(rs, sym, tmp=16):
        lea_data(tmp, sym)
        b.str_u(rs, tmp, 0)

    def load_g32(wd, sym, tmp=16):
        lea_data(tmp, sym)
        b.ldr_u(wd, tmp, 0, w=True)

    def store_g32(ws, sym, tmp=16):
        lea_data(tmp, sym)
        b.str_u(ws, tmp, 0, w=True)

    def stp_off(rt1, rt2, rn, off):
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        b.emit(0xA9000000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1, f"stp x{rt1}, x{rt2}, [x{rn}, #{off}]")

    def ldp_off(rt1, rt2, rn, off):
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        b.emit(0xA9400000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1, f"ldp x{rt1}, x{rt2}, [x{rn}, #{off}]")

    def stp_q_off(qt1, qt2, rn, off):
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        b.emit(0xAD000000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stp q{qt1}, q{qt2}, [x{rn}, #{off}]")

    def ldp_q_off(qt1, qt2, rn, off):
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        b.emit(0xAD400000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldp q{qt1}, q{qt2}, [x{rn}, #{off}]")

    def ldr_x_lsl3(rt, rn, rm):
        b.emit(0xF8607800 | (rm << 16) | (rn << 5) | rt, f"ldr x{rt}, [x{rn}, x{rm}, lsl #3]")

    def str_x_lsl3(rt, rn, rm):
        b.emit(0xF8207800 | (rm << 16) | (rn << 5) | rt, f"str x{rt}, [x{rn}, x{rm}, lsl #3]")

    def ldrb_reg(wt, rn, rm):
        b.emit(0x38606800 | (rm << 16) | (rn << 5) | wt, f"ldrb w{wt}, [x{rn}, x{rm}]")

    def strb_reg(wt, rn, rm):
        b.emit(0x38206800 | (rm << 16) | (rn << 5) | wt, f"strb w{wt}, [x{rn}, x{rm}]")

    def scvtf_d_w(dd, wn):
        b.emit(0x1E620000 | (wn << 5) | dd, f"scvtf d{dd}, w{wn}")

    def fcvtzs_w_d(wd, dn):
        b.emit(0x1E780000 | (dn << 5) | wd, f"fcvtzs w{wd}, d{dn}")

    def fmov_d_x(dd, xn):
        b.emit(0x9E670000 | (xn << 5) | dd, f"fmov d{dd}, x{xn}")

    def fmov_x_d(xd, dn):
        b.emit(0x9E660000 | (dn << 5) | xd, f"fmov x{xd}, d{dn}")

    def fmul_d(dd, dn, dm):
        b.emit(0x1E600800 | (dm << 16) | (dn << 5) | dd, f"fmul d{dd}, d{dn}, d{dm}")

    def fcvtzs_x_d(xd, dn):
        b.emit(0x9E780000 | (dn << 5) | xd, f"fcvtzs x{xd}, d{dn}")

    def objc_send(sel_sym):
        load_g64(1, sel_sym, tmp=16)
        call_got("objc_msgSend")

    def objc_send_keep_x1(sel_sym, tmp=17):
        # For calls with arg1 already in x2, etc. (loads sel into x1)
        load_g64(1, sel_sym, tmp=tmp)
        call_got("objc_msgSend")

    # =========================================================================
    # 1. macos_entry(w0=argc, x1=argv, x2=envp): Mach-O LC_MAIN Entry Point
    # =========================================================================
    b.align(16)
    b.label("macos_entry")
    b.mov(19, 0, w=True)   # w19 = argc
    b.mov(20, 1)           # x20 = argv

    # Record runtime __TEXT base via PC-relative ADR to _start (for PC-sampler RVA math!)
    b.adr(0, "_start")
    store_g64(0, "g_start_va")

    # Initialize g_serial = 1
    b.movz(0, 1, w=True); store_g32(0, "g_serial")

    # Pin main thread (tid=0) to QOS_CLASS_USER_INTERACTIVE (0x21 -> Apple M4 P-core!)
    b.movz(0, 0x21, w=True); b.movz(1, 0, w=True)
    call_got("pthread_set_qos_class_self_np")

    # Record main thread Mach port into g_mach_threads[0]
    call_got("mach_thread_self")
    lea_data(1, "g_mach_threads")
    b.str_u(0, 1, 0, w=True)

    # Check NEON3D_PROF_OUT env var -> store pointer in g_prof_out_path
    lea_data(0, "s_env_prof")
    call_got("getenv")
    store_g64(0, "g_prof_out_path")

    # Check NEON3D_FLAME_OUT env var -> if set, launch 10-core Mach PC sampler thread!
    lea_data(0, "s_env_flame")
    call_got("getenv")
    store_g64(0, "g_flame_out_path")
    b.cbz(0, "me_no_flame")
    b.sub_imm(31, 31, 16)
    b.add_imm(0, 31, 0)
    b.movz(1, 0)
    b.adr(2, "macos_flame_thread")
    b.movz(3, 0)
    call_got("pthread_create")
    b.cbnz(0, "me_flame_done", w=True)
    b.ldr_u(0, 31, 0)
    call_got("pthread_detach")
    b.label("me_flame_done")
    b.add_imm(31, 31, 16)

    b.label("me_no_flame")
    # Build Linux-style initial stack frame: [sp+0]=argc, [sp+8]=argv[0], ..., [sp+8*(argc+1)]=NULL
    # Clamp argc to <= 250
    b.cmp_imm(19, 250, w=True); b.movz(2, 250, w=True); b.csel(19, 2, 19, 8, w=True)
    b.sub_imm(31, 31, 2048) # 16-byte aligned, fits up to 254 pointers
    b.str_u(19, 31, 0)      # [sp+0] = argc (64-bit)
    b.movz(2, 0)
    b.label("me_argv_cp")
    b.cmp_reg(2, 19); b.bcc("hs", "me_argv_null")
    ldr_x_lsl3(3, 20, 2)
    b.add_imm(4, 2, 1)
    b.add_imm(5, 31, 0)
    str_x_lsl3(3, 5, 4)
    b.add_imm(2, 2, 1)
    b.b("me_argv_cp")
    b.label("me_argv_null")
    b.add_imm(4, 19, 1)
    b.add_imm(5, 31, 0)
    str_x_lsl3(31, 5, 4)    # argv[argc] = NULL
    b.b("_start")

    # =========================================================================
    # 2. macos_svc_tramp: Full-Register + FPCR Syscall Trampoline (x18 untouched!)
    # =========================================================================
    b.align(16)
    b.label("macos_svc_tramp")
    b.sub_imm(31, 31, 0x320)
    for pair in range(0, 16, 2):
        stp_off(pair, pair + 1, 31, pair * 8)
    for pair in range(16, 28, 2):
        stp_off(pair, pair + 1, 31, pair * 8)
    b.str_u(28, 31, 28 * 8)
    b.ldr_u(16, 31, 0x320)  # original x29 pushed before bl macos_svc_tramp
    b.str_u(16, 31, 29 * 8)
    b.str_u(30, 31, 30 * 8)
    b.add_imm(16, 31, 0x330)
    b.str_u(16, 31, 31 * 8)

    for qp in range(0, 32, 2):
        stp_q_off(qp, qp + 1, 31, 0x100 + qp * 16)

    b.mrs_fpcr(9)
    b.str_u(9, 31, 0x300)

    b.add_imm(0, 31, 0)
    b.add_imm(29, 31, 0)
    b.bl("macos_syscall_dispatch")

    b.ldr_u(9, 31, 0x300)
    b.msr_fpcr(9)
    for qp in range(0, 32, 2):
        ldp_q_off(qp, qp + 1, 31, 0x100 + qp * 16)
    b.ldr_u(30, 31, 30 * 8)
    b.ldr_u(28, 31, 28 * 8)
    for pair in range(26, 19, -2):
        ldp_off(pair, pair + 1, 31, pair * 8)
    b.ldr_u(19, 31, 19 * 8)
    ldp_off(16, 17, 31, 16 * 8)
    for pair in range(14, -1, -2):
        ldp_off(pair, pair + 1, 31, pair * 8)
    b.add_imm(31, 31, 0x320)
    b.ret()

    # =========================================================================
    # 3. macos_worker_entry(x0 = &g_worker_args[tid])
    # =========================================================================
    b.align(16)
    b.label("macos_worker_entry")
    b.mov(19, 0)            # x19 = WorkerArgs*
    b.ldr_u(20, 19, 0x08)   # x20 = tid
    # Record Mach thread port for 10-core PC sampler!
    call_got("mach_thread_self")
    b.cmp_imm(20, 32); b.bcc("hs", "mwe_no_port")
    lea_data(1, "g_mach_threads")
    b.add_reg(1, 1, 20, lsl=2)
    b.str_u(0, 1, 0, w=True)
    b.label("mwe_no_port")
    # Switch SP to dedicated 64 KiB worker stack in OFF_WSTACK + (tid<<16) + 0xFFE0
    b.ldr_u(2, 19, 0x00)    # child_sp
    b.add_imm(31, 2, 0)     # sp = child_sp (claim_work_item derives tid from SP!)
    b.add_imm(17, 19, 0x10) # x17 = &regs[0]
    ldp_off(19, 20, 17, 19 * 8)
    ldp_off(21, 22, 17, 21 * 8)
    ldp_off(23, 24, 17, 23 * 8)
    ldp_off(25, 26, 17, 25 * 8)
    ldp_off(27, 28, 17, 27 * 8)
    b.movz(0, 0)
    b.b("worker_entry")

    # =========================================================================
    # 4. Opt-in 10-Core Mach PC-Sampling Flamegraph Thread (NEON3D_FLAME_OUT)
    #    Samples all live threads (tid 0..9) every ~250 us via thread_suspend +
    #    thread_get_state(ARM_THREAD_STATE64=6) -> records (u32 rel_pc, u32 tid)
    # =========================================================================
    b.align(16)
    b.label("macos_flame_thread")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.sub_imm(31, 31, 320) # [sp+0]=cnt(4B), [sp+16..287]=arm_thread_state64_t (272B)

    lea_data(19, "g_mach_threads")
    lea_data(20, "g_flame_buf")
    load_g64(21, "g_start_va")
    b.mov_imm32(22, FLAME_MAX_SAMPLES)

    b.label("mft_outer")
    load_g32(0, "g_flame_stop")
    b.cbnz(0, "mft_exit", w=True)
    b.movz(0, 250, w=True)
    call_got("usleep")
    load_g32(0, "g_flame_stop")
    b.cbnz(0, "mft_exit", w=True)

    b.movz(23, 0, w=True) # tid = 0..15
    b.label("mft_tid_lp")
    b.cmp_imm(23, 16, w=True); b.bcc("hs", "mft_outer")
    b.add_reg(1, 19, 23, lsl=2)
    b.ldr_u(24, 1, 0, w=True) # w24 = mach_port_t
    b.cbz(24, "mft_next_tid", w=True)

    b.mov(0, 24, w=True)
    call_got("thread_suspend")
    b.cbnz(0, "mft_next_tid", w=True)

    b.movz(0, 68, w=True)
    b.str_u(0, 31, 0, w=True) # cnt = ARM_THREAD_STATE64_COUNT (68)
    b.mov(0, 24, w=True)
    b.movz(1, 6, w=True)      # ARM_THREAD_STATE64 = 6
    b.add_imm(2, 31, 16)
    b.add_imm(3, 31, 0)
    call_got("thread_get_state")
    b.mov(1, 0, w=True)       # save kr
    b.sub_imm(31, 31, 16); b.str_u(1, 31, 0, w=True)
    b.mov(0, 24, w=True)
    call_got("thread_resume")
    b.ldr_u(1, 31, 0, w=True); b.add_imm(31, 31, 16)
    b.cbnz(1, "mft_next_tid", w=True)

    # Extract PC at offset 256 of arm_thread_state64_t (sp + 16 + 256 = sp + 272)
    b.ldr_u(0, 31, 272)
    b.sub_reg(0, 0, 21) # rel_pc = pc - g_start_va (may be outside engine -> mark 0xFFFFFFFF)
    b.mov_imm32(1, 0x80000)
    b.cmp_reg(0, 1)
    b.movn(2, 0, w=True)
    b.csel(0, 0, 2, 3, w=True) # lo -> rel_pc else 0xFFFFFFFF (in libSystem/kernel)

    # Append (u32 rel_pc, u32 tid) to g_flame_buf[idx]
    load_g32(3, "g_flame_cnt")
    b.cmp_reg(3, 22, w=True); b.bcc("hs", "mft_next_tid")
    b.add_reg(4, 20, 3, lsl=3)
    b.str_u(0, 4, 0, w=True)
    b.str_u(23, 4, 4, w=True)
    b.add_imm(3, 3, 1, w=True)
    store_g32(3, "g_flame_cnt")

    b.label("mft_next_tid")
    b.add_imm(23, 23, 1, w=True)
    b.b("mft_tid_lp")

    b.label("mft_exit")
    b.movz(0, 1, w=True); store_g32(0, "g_flame_exited")
    b.add_imm(31, 31, 320)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.movz(0, 0)
    b.ret()

    # macos_dump_telemetry(): flushes NEON3D_FLAME_OUT & NEON3D_PROF_OUT on exit
    b.align(16)
    b.label("macos_dump_telemetry")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)

    # 1) Flamegraph dump
    load_g64(19, "g_flame_out_path")
    b.cbz(19, "mdt_prof")
    b.movz(0, 1, w=True); store_g32(0, "g_flame_stop")
    # Wait up to 20 ms for sampler thread to finish its current suspend/resume cleanly
    b.movz(20, 40, w=True)
    b.label("mdt_fwait")
    load_g32(0, "g_flame_exited"); b.cbnz(0, "mdt_fwrite", w=True)
    b.movz(0, 500, w=True); call_got("usleep")
    b.sub_imm(20, 20, 1, w=True); b.cbnz(20, "mdt_fwait", w=True)

    b.label("mdt_fwrite")
    b.sub_imm(31, 31, 16)
    b.movz(2, 0x1A4, w=True); b.str_u(2, 31, 0) # variadic mode = 0644 on stack!
    b.mov(0, 19); b.mov_imm32(1, 0x0601)        # O_WRONLY|O_CREAT|O_TRUNC
    call_got("open")
    b.add_imm(31, 31, 16)
    b.cmp_imm(0, 0, w=True); b.bcc("lt", "mdt_prof")
    b.mov(20, 0, w=True)
    load_g32(2, "g_flame_cnt")
    b.lsl_imm(2, 2, 3) # cnt * 8 bytes
    lea_data(1, "g_flame_buf")
    b.mov(0, 20, w=True)
    call_got("write")
    b.mov(0, 20, w=True)
    call_got("close")

    # 2) Phase profile dump (arena + OFF_PROF, 512 bytes)
    b.label("mdt_prof")
    load_g64(19, "g_prof_out_path")
    b.cbz(19, "mdt_done")
    load_g64(20, "g_arena_base")
    b.cbz(20, "mdt_done")
    b.sub_imm(31, 31, 16)
    b.movz(2, 0x1A4, w=True); b.str_u(2, 31, 0)
    b.mov(0, 19); b.mov_imm32(1, 0x0601)
    call_got("open")
    b.add_imm(31, 31, 16)
    b.cmp_imm(0, 0, w=True); b.bcc("lt", "mdt_done")
    b.mov(19, 0, w=True)
    b.mov_imm64(1, OFF_PROF); b.add_reg(1, 20, 1)
    b.movz(2, 512)
    b.mov(0, 19, w=True)
    call_got("write")
    b.mov(0, 19, w=True)
    call_got("close")

    b.label("mdt_done")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 5. Synthetic Wayland Event Ring Helpers (identical protocol to Win32 PE)
    # =========================================================================
    b.align(16)
    b.label("macos_now_ms")
    b.stp_pre(29, 30, 31, -16)
    b.sub_imm(31, 31, 16)
    b.movz(0, 8, w=True)     # CLOCK_UPTIME_RAW
    b.add_imm(1, 31, 0)
    call_got("clock_gettime")
    b.ldr_u(0, 31, 0)        # tv_sec
    b.ldr_u(1, 31, 8)        # tv_nsec
    b.movz(2, 1000); b.mul(0, 0, 2)
    b.mov_imm32(3, 1000000); b.udiv(1, 1, 3)
    b.add_reg(0, 0, 1, w=True)
    b.add_imm(31, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("rx_append")
    load_g64(2, "g_rx_len", tmp=3)
    b.add_reg(4, 2, 1)
    b.mov_imm32(5, 65536)
    b.cmp_reg(4, 5); b.bcc("hi", "rx_app_done")
    lea_data(3, "g_rx_buf")
    b.add_reg(3, 3, 2)
    b.mov(5, 1)
    b.label("rx_app_lp")
    b.cbz(5, "rx_app_st")
    b.ldrb_u(6, 0, 0); b.strb_u(6, 3, 0)
    b.add_imm(0, 0, 1); b.add_imm(3, 3, 1); b.sub_imm(5, 5, 1)
    b.b("rx_app_lp")
    b.label("rx_app_st")
    store_g64(4, "g_rx_len", tmp=3)
    b.label("rx_app_done")
    b.ret()

    b.label("rx_u32")
    load_g64(2, "g_rx_len", tmp=3)
    b.add_imm(4, 2, 4)
    b.mov_imm32(5, 65536)
    b.cmp_reg(4, 5); b.bcc("hi", "rx_u32_done")
    lea_data(3, "g_rx_buf")
    b.add_reg(3, 3, 2)
    b.str_u(0, 3, 0, w=True)
    store_g64(4, "g_rx_len", tmp=3)
    b.label("rx_u32_done")
    b.ret()

    b.label("queue_wl_global")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1); b.mov(21, 2, w=True)
    b.movz(22, 0, w=True)
    b.label("qwg_sl")
    ldrb_reg(3, 20, 22); b.add_imm(22, 22, 1, w=True); b.cbnz(3, "qwg_sl", w=True)
    b.add_imm(4, 22, 3, w=True); b.lsr_imm(4, 4, 2, w=True); b.lsl_imm(4, 4, 2, w=True)
    b.sub_imm(31, 31, 16); b.str_u(4, 31, 0, w=True)
    b.movz(0, 2, w=True); b.bl("rx_u32")
    b.ldr_u(4, 31, 0, w=True); b.add_imm(0, 4, 20, w=True); b.lsl_imm(0, 0, 16, w=True); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 22, w=True); b.bl("rx_u32")
    b.mov(0, 20); b.mov(1, 22, w=True); b.bl("rx_append")
    b.ldr_u(4, 31, 0, w=True); b.sub_reg(1, 4, 22, w=True)
    b.cbz(1, "qwg_nopad", w=True)
    lea_data(0, "s_zeros"); b.bl("rx_append")
    b.label("qwg_nopad")
    b.mov(0, 21, w=True); b.bl("rx_u32")
    b.add_imm(31, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_wl_callback_done")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True)
    b.bl("rx_u32")
    b.mov_imm32(0, (12 << 16) | 0); b.bl("rx_u32")
    b.bl("macos_now_ms"); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_xdg_configure")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)
    b.movz(0, 14, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (20 << 16) | 0); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.movz(0, 0, w=True); b.bl("rx_u32")
    b.movz(0, 13, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (12 << 16) | 0); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial"); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_xdg_close")
    b.stp_pre(29, 30, 31, -16)
    b.movz(0, 14, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (8 << 16) | 1); b.bl("rx_u32")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_wl_key")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)
    b.movz(0, 17, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (24 << 16) | 3); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial"); b.bl("rx_u32")
    b.bl("macos_now_ms"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_wl_button")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)
    b.movz(0, 18, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (24 << 16) | 3); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial"); b.bl("rx_u32")
    b.bl("macos_now_ms"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    b.label("queue_wl_rel_motion")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)            # wl_fixed already
    b.movz(0, 20, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (32 << 16) | 0); b.bl("rx_u32")
    b.movz(0, 0, w=True); b.bl("rx_u32")
    b.bl("macos_now_ms"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 6. Native macOS AppKit / CoreGraphics / CALayer Windowing & Input
    # =========================================================================
    b.align(16)
    b.label("macos_set_mouse_lock")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True)
    load_g32(1, "g_mouse_locked")
    b.cmp_reg(19, 1, w=True); b.bcc("eq", "msml_done")
    store_g32(19, "g_mouse_locked")
    b.cbz(19, "msml_unlock", w=True)
    # Lock mouse: CGAssociateMouseAndMouseCursorPosition(false) + [NSCursor hide]
    b.movz(0, 0, w=True)
    call_got("CGAssociateMouseAndMouseCursorPosition")
    load_g64(0, "g_cls_nscursor"); b.cbz(0, "msml_done")
    objc_send("sel_hide")
    b.b("msml_done")
    b.label("msml_unlock")
    b.movz(0, 1, w=True)
    call_got("CGAssociateMouseAndMouseCursorPosition")
    load_g64(0, "g_cls_nscursor"); b.cbz(0, "msml_done")
    objc_send("sel_unhide")
    b.label("msml_done")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_ensure_window(): registers ObjC selectors, creates NSApplication + NSWindow + CALayer + starts AudioQueue
    b.align(16)
    b.label("macos_ensure_window")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)

    load_g64(0, "g_nswin"); b.cbnz(0, "mew_done")

    # Initialize default window dimensions & FPS mode from engine state
    b.mov_imm32(0, 1280); store_g32(0, "g_win_w")
    b.mov_imm32(0, 720);  store_g32(0, "g_win_h")
    load_g64(1, "g_state_base"); b.cbz(1, "mew_sz_ok")
    b.ldr_u(0, 1, ST_WIN_W, w=True); b.cmp_imm(0, 128, w=True); b.bcc("lo", "mew_h")
    store_g32(0, "g_win_w")
    b.label("mew_h")
    b.ldr_u(0, 1, ST_WIN_H, w=True); b.cmp_imm(0, 128, w=True); b.bcc("lo", "mew_fps")
    store_g32(0, "g_win_h")
    b.label("mew_fps")
    b.ldr_u(0, 1, ST_FPS_ON, w=True); b.cmp_imm(0, 0, w=True)
    b.movz(2, 1, w=True); b.csel(0, 2, 31, 1, w=True)
    store_g32(0, "g_fps_mode")
    b.label("mew_sz_ok")

    call_got("objc_autoreleasePoolPush")
    b.mov(22, 0) # x22 = pool

    # Ensure AppKit runtime is loaded & register all ObjC selectors once
    call_got("NSApplicationLoad")
    for sel_sym, _ in OBJC_SELECTORS:
        lea_data(0, "str_" + sel_sym)
        call_got("sel_registerName")
        store_g64(0, sel_sym)

    # Cache key Objective-C classes
    lea_data(0, "s_cls_nsapp");    call_got("objc_getClass"); store_g64(0, "g_cls_nsapp")
    lea_data(0, "s_cls_nswin");    call_got("objc_getClass"); store_g64(0, "g_cls_nswin")
    lea_data(0, "s_cls_nsstr");    call_got("objc_getClass"); store_g64(0, "g_cls_nsstr")
    lea_data(0, "s_cls_nscursor"); call_got("objc_getClass"); store_g64(0, "g_cls_nscursor")

    lea_data(0, "s_cls_catx");     call_got("objc_getClass"); store_g64(0, "g_cls_catx")

    # Period of the display in ns: 10^12 / (Hz * 1000). A display that reports 0 Hz (built-in panels do) counts as 60
    call_got("CGMainDisplayID"); call_got("CGDisplayCopyDisplayMode"); b.mov(19, 0)
    b.mov_imm32(20, 60000)
    b.cbz(19, "mew_hz")
    call_got("CGDisplayModeGetRefreshRate")
    b.movz(1, 1000, w=True); scvtf_d_w(1, 1); fmul_d(0, 0, 1); fcvtzs_x_d(0, 0)
    b.mov_imm32(1, 20000); b.cmp_reg(0, 1); b.csel(20, 0, 20, 2)
    b.mov(0, 19); call_got("CGDisplayModeRelease")
    b.label("mew_hz")
    b.mov_imm64(0, 1000000000000); b.udiv(0, 0, 20); store_g64(0, "g_vs_period")

    # DeviceRGB colorspace and the name of the run loop mode. The string is asked for in every frame, so it has to be ours (alloc + init):
    # one from stringWithUTF8String: belongs to the pool above and is gone before the first event
    call_got("CGColorSpaceCreateDeviceRGB")
    store_g64(0, "g_colorspace")
    load_g64(0, "g_cls_nsstr"); objc_send("sel_alloc")
    lea_data(2, "s_runloop_mode")
    objc_send_keep_x1("sel_initUTF8")
    store_g64(0, "g_runloop_mode")

    # app = [NSApplication sharedApplication]
    load_g64(0, "g_cls_nsapp")
    objc_send("sel_sharedApp")
    b.mov(19, 0) # x19 = app
    store_g64(19, "g_nsapp")

    # [app setActivationPolicy:0 (Regular)]
    b.mov(0, 19); b.movz(2, 0)
    objc_send_keep_x1("sel_setActPol")

    # [app finishLaunching]
    b.mov(0, 19)
    objc_send("sel_finishLaunch")

    # [app activateIgnoringOtherApps:YES]
    b.mov(0, 19); b.movz(2, 1, w=True)
    objc_send_keep_x1("sel_activate")

    # win = [[NSWindow alloc] initWithContentRect:CGRectMake(120,120,w,h) styleMask:15 backing:2 defer:NO]
    load_g64(0, "g_cls_nswin")
    objc_send("sel_alloc")
    b.mov(20, 0) # x20 = uninitialized NSWindow*
    b.movz(3, 120, w=True); scvtf_d_w(0, 3) # d0 = x = 120.0
    scvtf_d_w(1, 3)                         # d1 = y = 120.0
    load_g32(3, "g_win_w"); scvtf_d_w(2, 3) # d2 = width
    load_g32(3, "g_win_h"); scvtf_d_w(3, 3) # d3 = height
    b.mov(0, 20)
    b.movz(2, 15) # Titled|Closable|Miniaturizable|Resizable
    b.movz(3, 2)  # NSBackingStoreBuffered
    b.movz(4, 0)  # defer = NO
    objc_send_keep_x1("sel_initWin")
    b.mov(20, 0)
    store_g64(20, "g_nswin")
    b.cbz(20, "mew_pop")

    # [win setReleasedWhenClosed:NO] so we can safely poll [win isVisible]!
    b.mov(0, 20); b.movz(2, 0, w=True)
    objc_send_keep_x1("sel_setReleased")

    # [win setAcceptsMouseMovedEvents:YES]
    b.mov(0, 20); b.movz(2, 1, w=True)
    objc_send_keep_x1("sel_setAccMouse")

    # [win setTitle:[NSString stringWithUTF8String:"NEON-3D (Pure Hex Apple M4 Mach-O)"]]
    load_g64(0, "g_cls_nsstr"); lea_data(2, "s_win_title")
    objc_send_keep_x1("sel_strUTF8")
    b.mov(2, 0); b.mov(0, 20)
    objc_send_keep_x1("sel_setTitle")

    # view = [win contentView]; [view setWantsLayer:YES]; layer = [view layer]
    b.mov(0, 20)
    objc_send("sel_contentView")
    b.mov(21, 0)
    store_g64(21, "g_nsview")
    b.mov(0, 21); b.movz(2, 1, w=True)
    objc_send_keep_x1("sel_setWantsLayer")
    b.mov(0, 21)
    objc_send("sel_layer")
    store_g64(0, "g_calayer")

    # [win makeKeyAndOrderFront:nil]
    b.mov(0, 20); b.movz(2, 0)
    objc_send_keep_x1("sel_makeKey")

    # Start 48 kHz 16-bit stereo CoreAudio AudioQueue!
    b.bl("macos_start_audio")

    b.label("mew_pop")
    b.mov(0, 22)
    call_got("objc_autoreleasePoolPop")

    b.label("mew_done")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_present_buffer(w0 = buf_id): zero-swizzle 0x2006 CGImageCreate -> [g_calayer setContents:img]
    b.align(16)
    b.label("macos_present_buffer")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.sub_imm(31, 31, 48) # stack args for CGImageCreate (args 8..10 at [sp+0..16])

    b.mov(19, 0, w=True)
    b.cbz(19, "mpb_done", w=True)
    load_g64(20, "g_calayer");  b.cbz(20, "mpb_done")
    load_g64(21, "g_shm_base"); b.cbz(21, "mpb_done")

    # Find buf_id in g_wl_bufs[0..31]
    lea_data(2, "g_wl_bufs")
    b.movz(3, 32, w=True)
    b.label("mpb_find")
    b.ldr_u(4, 2, 0, w=True)
    b.cmp_reg(4, 19, w=True); b.bcc("eq", "mpb_found")
    b.add_imm(2, 2, 32)
    b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "mpb_find", w=True)
    b.b("mpb_done")

    b.label("mpb_found")
    b.ldr_u(4, 2, 4, w=True)  # off
    b.ldr_u(22, 2, 8, w=True) # w
    b.ldr_u(23, 2, 12, w=True)# h
    b.ldr_u(24, 2, 16, w=True)# stride
    b.cbz(22, "mpb_done", w=True); b.cbz(23, "mpb_done", w=True)
    b.add_reg(21, 21, 4)      # x21 = lpBits

    call_got("objc_autoreleasePoolPush")
    b.str_u(0, 31, 32)        # save pool

    # provider = CGDataProviderCreateWithData(NULL, lpBits, stride * h, NULL)
    b.movz(0, 0)
    b.mov(1, 21)
    b.mul(2, 24, 23)
    b.movz(3, 0)
    call_got("CGDataProviderCreateWithData")
    b.cbz(0, "mpb_pop")
    b.mov(19, 0)              # x19 = provider

    # img = CGImageCreate(w, h, 8, 32, stride, g_colorspace, 0x2006, provider, NULL, false, 0)
    # 0x2006 = kCGBitmapByteOrder32Little (0x2000) | kCGImageAlphaNoneSkipFirst (6) = XRGB8888 zero-swizzle!
    b.str_u(31, 31, 0)        # [sp+0]  = decode = NULL
    b.str_u(31, 31, 8)        # [sp+8]  = shouldInterpolate = false
    b.str_u(31, 31, 16)       # [sp+16] = intent = kCGRenderingIntentDefault (0)
    b.mov(0, 22, w=True)      # width
    b.mov(1, 23, w=True)      # height
    b.movz(2, 8)              # bitsPerComponent
    b.movz(3, 32)             # bitsPerPixel
    b.mov(4, 24, w=True)      # bytesPerRow
    load_g64(5, "g_colorspace")
    b.mov_imm32(6, 0x2006)    # bitmapInfo
    b.mov(7, 19)              # provider
    call_got("CGImageCreate")
    b.mov(21, 0)              # x21 = img
    b.cbz(21, "mpb_rel_prov")

    # [g_calayer setContents:(id)img]
    b.mov(0, 20); b.mov(2, 21)
    objc_send_keep_x1("sel_setContents")
    load_g64(0, "g_cls_catx"); objc_send("sel_flush")     # [CATransaction flush]: hand it over now, not when the run loop next comes round

    b.mov(0, 21); call_got("CGImageRelease")
    b.label("mpb_rel_prov")
    b.mov(0, 19); call_got("CGDataProviderRelease")

    b.label("mpb_pop")
    b.ldr_u(0, 31, 32)
    call_got("objc_autoreleasePoolPop")

    b.label("mpb_done")
    b.add_imm(31, 31, 48)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_pump_events(): drains AppKit event queue -> synthetic Wayland events
    b.align(16)
    b.label("macos_pump_events")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)

    load_g64(19, "g_nsapp"); b.cbz(19, "mpe_done")
    call_got("objc_autoreleasePoolPush")
    b.mov(22, 0) # pool

    b.label("mpe_lp")
    # ev = [app nextEventMatchingMask:~0ULL untilDate:nil inMode:g_runloop_mode dequeue:YES]
    b.mov(0, 19)
    b.movn(2, 0)                 # mask = -1 (NSEventMaskAny)
    b.movz(3, 0)                 # untilDate = nil (non-blocking)
    load_g64(4, "g_runloop_mode")
    b.movz(5, 1, w=True)         # dequeue = YES
    objc_send_keep_x1("sel_nextEvent")
    b.cbz(0, "mpe_check_win")
    b.mov(20, 0)                 # x20 = NSEvent*

    # type = [ev type]
    b.mov(0, 20); objc_send("sel_type")
    b.mov(21, 0, w=True)         # w21 = NSEventType

    # KeyDown (10)
    b.cmp_imm(21, 10, w=True); b.bcc("ne", "mpe_c_ku")
    b.mov(0, 20); objc_send("sel_isARepeat")
    b.cbnz(0, "mpe_lp", w=True)  # ignore repeat; don't forward to sendEvent (kills macOS beep!)
    b.mov(0, 20); objc_send("sel_keyCode")
    b.cmp_imm(0, 0x35, w=True); b.bcc("ne", "mpe_kd_lut")
    load_g32(1, "g_mouse_locked"); b.cbz(1, "mpe_kd_lut", w=True)
    b.movz(0, 0, w=True); b.bl("macos_set_mouse_lock"); b.b("mpe_lp")
    b.label("mpe_kd_lut")
    b.cmp_imm(0, 128, w=True); b.bcc("hs", "mpe_lp")
    lea_data(1, "mac_key_to_evdev"); ldrb_reg(0, 1, 0)
    b.cbz(0, "mpe_lp", w=True)
    b.movz(1, 1, w=True); b.bl("queue_wl_key")
    b.b("mpe_lp")

    # KeyUp (11)
    b.label("mpe_c_ku")
    b.cmp_imm(21, 11, w=True); b.bcc("ne", "mpe_c_flags")
    b.mov(0, 20); objc_send("sel_keyCode")
    b.cmp_imm(0, 128, w=True); b.bcc("hs", "mpe_lp")
    lea_data(1, "mac_key_to_evdev"); ldrb_reg(0, 1, 0)
    b.cbz(0, "mpe_lp", w=True)
    b.movz(1, 0, w=True); b.bl("queue_wl_key")
    b.b("mpe_lp")

    # FlagsChanged (12): Shift (0x20000 -> 42) and Ctrl (0x40000 -> 29)
    b.label("mpe_c_flags")
    b.cmp_imm(21, 12, w=True); b.bcc("ne", "mpe_c_lmbd")
    b.mov(0, 20); objc_send("sel_modFlags")
    b.mov(21, 0) # new flags
    load_g64(1, "g_last_modflags")
    store_g64(21, "g_last_modflags")
    b.eor_reg(2, 21, 1) # changed bits
    b.lsr_imm(3, 2, 17); b.movz(4, 1); b.and_reg(3, 3, 4); b.cbz(3, "mpe_f_ctrl")
    b.lsr_imm(1, 21, 17); b.and_reg(1, 1, 4, w=True); b.movz(0, 42, w=True)
    b.sub_imm(31, 31, 16); stp_off(2, 21, 31, 0)
    b.bl("queue_wl_key")
    ldp_off(2, 21, 31, 0); b.add_imm(31, 31, 16)
    b.label("mpe_f_ctrl")
    b.lsr_imm(3, 2, 18); b.movz(4, 1); b.and_reg(3, 3, 4); b.cbz(3, "mpe_lp")
    b.lsr_imm(1, 21, 18); b.and_reg(1, 1, 4, w=True); b.movz(0, 29, w=True)
    b.bl("queue_wl_key")
    b.b("mpe_lp")

    # LeftMouseDown (1)
    b.label("mpe_c_lmbd")
    b.cmp_imm(21, 1, w=True); b.bcc("ne", "mpe_c_lmbu")
    load_g32(0, "g_fps_mode"); b.cbz(0, "mpe_lmb_q", w=True)
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "mpe_lmb_q", w=True)
    b.movz(0, 1, w=True); b.bl("macos_set_mouse_lock")
    b.label("mpe_lmb_q")
    b.movz(0, 272, w=True); b.movz(1, 1, w=True); b.bl("queue_wl_button")
    b.b("mpe_forward")

    # LeftMouseUp (2)
    b.label("mpe_c_lmbu")
    b.cmp_imm(21, 2, w=True); b.bcc("ne", "mpe_c_rmbd")
    b.movz(0, 272, w=True); b.movz(1, 0, w=True); b.bl("queue_wl_button")
    b.b("mpe_forward")

    # RightMouseDown (3)
    b.label("mpe_c_rmbd")
    b.cmp_imm(21, 3, w=True); b.bcc("ne", "mpe_c_rmbu")
    load_g32(0, "g_fps_mode"); b.cbz(0, "mpe_rmb_q", w=True)
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "mpe_rmb_q", w=True)
    b.movz(0, 1, w=True); b.bl("macos_set_mouse_lock")
    b.label("mpe_rmb_q")
    b.movz(0, 273, w=True); b.movz(1, 1, w=True); b.bl("queue_wl_button")
    b.b("mpe_forward")

    # RightMouseUp (4)
    b.label("mpe_c_rmbu")
    b.cmp_imm(21, 4, w=True); b.bcc("ne", "mpe_c_move")
    b.movz(0, 273, w=True); b.movz(1, 0, w=True); b.bl("queue_wl_button")
    b.b("mpe_forward")

    # MouseMoved (5) / LeftMouseDragged (6) / RightMouseDragged (7)
    b.label("mpe_c_move")
    b.cmp_imm(21, 5, w=True); b.bcc("lo", "mpe_forward")
    b.cmp_imm(21, 7, w=True); b.bcc("hi", "mpe_forward")
    b.mov(0, 20); objc_send("sel_deltaX"); b.movz(1, 256, w=True); scvtf_d_w(1, 1); fmul_d(0, 0, 1); fcvtzs_w_d(21, 0)      # wl_fixed 24.8: a slow mouse moves by less than one
    b.mov(0, 20); objc_send("sel_deltaY"); b.movz(1, 256, w=True); scvtf_d_w(1, 1); fmul_d(0, 0, 1); fcvtzs_w_d(1, 0)
    b.orr_reg(2, 21, 1, w=True); b.cbz(2, "mpe_forward", w=True)
    b.mov(0, 21, w=True); b.bl("queue_wl_rel_motion")

    b.label("mpe_forward")
    b.mov(0, 19); b.mov(2, 20)
    objc_send_keep_x1("sel_sendEvent")
    b.b("mpe_lp")

    # Check if window was closed or resized
    b.label("mpe_check_win")
    load_g64(20, "g_nswin"); b.cbz(20, "mpe_pop")
    b.mov(0, 20); objc_send("sel_isVisible")
    b.cbnz(0, "mpe_chk_bounds", w=True)
    load_g32(0, "g_win_closed"); b.cbnz(0, "mpe_pop", w=True)
    b.movz(0, 0, w=True); b.bl("macos_set_mouse_lock")
    b.movz(0, 1, w=True); store_g32(0, "g_win_closed")
    b.bl("queue_xdg_close")
    b.b("mpe_pop")

    b.label("mpe_chk_bounds")
    load_g32(0, "g_mouse_locked"); b.cbz(0, "mpe_focus_ok", w=True)       # Cmd-Tab: another app is in front, the mouse belongs to it
    b.mov(0, 19); objc_send("sel_isActive"); b.cbnz(0, "mpe_focus_ok", w=True)
    b.movz(0, 0, w=True); b.bl("macos_set_mouse_lock")
    b.label("mpe_focus_ok")
    load_g64(0, "g_nsview"); b.cbz(0, "mpe_pop")
    objc_send("sel_bounds") # CGRect returned in d0..d3 (d2=w, d3=h)
    fcvtzs_w_d(0, 2); fcvtzs_w_d(1, 3)
    b.cmp_imm(0, 64, w=True); b.bcc("lo", "mpe_pop")
    b.cmp_imm(1, 64, w=True); b.bcc("lo", "mpe_pop")
    load_g32(2, "g_win_w"); load_g32(3, "g_win_h")
    b.cmp_reg(0, 2, w=True); b.bcc("ne", "mpe_resize")
    b.cmp_reg(1, 3, w=True); b.bcc("eq", "mpe_pop")
    b.label("mpe_resize")
    store_g32(0, "g_win_w"); store_g32(1, "g_win_h")
    b.bl("queue_xdg_configure")

    b.label("mpe_pop")
    b.mov(0, 22)
    call_got("objc_autoreleasePoolPop")

    b.label("mpe_done")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 7. Native 48 kHz 16-bit Stereo CoreAudio AudioQueue + WAV Bank Loader
    # =========================================================================
    # load_wav_slot(x0=arena, x1=&heap_cur, w2=slot, x3=path, w4=loop, s0=gain)
    b.align(16)
    b.label("load_wav_slot")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.stp_pre(25, 26, 31, -16)
    b.sub_imm(31, 31, 96) # [sp+0]=gain(4B), [sp+16..79]=hdr/chunk buf(64B)
    b.str_s(0, 31, 0)
    b.mov(19, 0); b.mov(20, 1); b.mov(21, 2, w=True); b.mov(22, 4, w=True)

    b.mov(0, 3); b.movz(1, 0, w=True) # O_RDONLY
    call_got("open")
    b.cmp_imm(0, 0, w=True); b.bcc("lt", "lwv_done")
    b.mov(23, 0, w=True)              # w23 = fd

    b.mov(0, 23, w=True); b.add_imm(1, 31, 16); b.movz(2, 12)
    call_got("read")
    b.cmp_imm(0, 12); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 16, w=True); b.mov_imm32(1, 0x46464952); b.cmp_reg(0, 1, w=True); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 24, w=True); b.mov_imm32(1, 0x45564157); b.cmp_reg(0, 1, w=True); b.bcc("ne", "lwv_close")

    b.movz(24, 0, w=True); b.movz(25, 0, w=True); b.movz(26, 0, w=True)
    b.label("lwv_chunk")
    b.mov(0, 23, w=True); b.add_imm(1, 31, 16); b.movz(2, 8)
    call_got("read")
    b.cmp_imm(0, 8); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 16, w=True) # chunk_id
    b.ldr_u(1, 31, 20, w=True) # chunk_sz
    b.mov_imm32(2, 0x20746D66) # "fmt "
    b.cmp_reg(0, 2, w=True); b.bcc("ne", "lwv_chk_data")
    b.cmp_imm(1, 16, w=True); b.bcc("lo", "lwv_close")
    b.mov(26, 1, w=True)
    b.mov(0, 23, w=True); b.add_imm(1, 31, 32); b.movz(2, 16)
    call_got("read")
    b.cmp_imm(0, 16); b.bcc("ne", "lwv_close")
    b.ldrh_u(24, 31, 34)       # channels
    b.ldr_u(25, 31, 36, w=True)# sample_rate
    b.sub_imm(1, 26, 16, w=True)
    b.cbz(1, "lwv_chunk", w=True)
    b.mov(0, 23, w=True); b.movz(2, 1, w=True); call_got("lseek") # SEEK_CUR
    b.b("lwv_chunk")

    b.label("lwv_chk_data")
    b.mov_imm32(2, 0x61746164) # "data"
    b.cmp_reg(0, 2, w=True); b.bcc("eq", "lwv_got_data")
    b.add_imm(1, 1, 1, w=True); b.lsr_imm(1, 1, 1, w=True); b.lsl_imm(1, 1, 1, w=True)
    b.mov(0, 23, w=True); b.movz(2, 1, w=True); call_got("lseek")
    b.b("lwv_chunk")

    b.label("lwv_got_data")
    b.mov(26, 1, w=True)       # w26 = data_bytes
    b.cbz(24, "lwv_close", w=True); b.cbz(25, "lwv_close", w=True); b.cbz(26, "lwv_close", w=True)
    b.ldr_u(2, 20, 0, w=True)  # heap_cur
    b.add_imm(2, 2, 15, w=True); b.lsr_imm(2, 2, 4, w=True); b.lsl_imm(2, 2, 4, w=True)
    b.add_reg(3, 2, 26)
    b.mov_imm64(4, AUDIO_PCM_HEAP_MAX)
    b.cmp_reg(3, 4); b.bcc("hi", "lwv_close")
    b.str_u(3, 20, 0, w=True)
    b.mov_imm64(4, OFF_AUDIO_PCM_HEAP); b.add_reg(4, 19, 4); b.add_reg(4, 4, 2) # dst ptr
    b.str_u(2, 31, 8, w=True)  # save heap_off
    # Read loop until data_bytes read
    b.movz(5, 0)
    b.label("lwv_rd_lp")
    b.cmp_reg(5, 26); b.bcc("hs", "lwv_rd_ok")
    b.sub_reg(2, 26, 5)
    b.mov(0, 23, w=True); b.add_reg(1, 4, 5)
    b.sub_imm(31, 31, 16); stp_off(4, 5, 31, 0)
    call_got("read")
    ldp_off(4, 5, 31, 0); b.add_imm(31, 31, 16)
    b.cmp_imm(0, 0); b.bcc("le", "lwv_rd_ok")
    b.add_reg(5, 5, 0); b.b("lwv_rd_lp")

    b.label("lwv_rd_ok")
    # Fill AudioClipDesc at arena + OFF_AUDIO_CLIPS + slot * 32:
    #   +0x00 u64 CD_PCM_OFF, +0x08 u32 CD_FRAMES, +0x0C u32 CD_FLAGS (bit0=loop, bit1=stereo),
    #   +0x10 f32 CD_GAIN, +0x14 u32 CD_STEP_Q16 = (sample_rate * 65536 + 24000) / 48000
    # num_frames = bytes really read / (channels * 2): a cut-off file is just shorter
    b.lsl_imm(6, 24, 1, w=True); b.udiv(6, 5, 6, w=True); b.cbz(6, "lwv_close", w=True)
    b.ldr_u(2, 31, 8, w=True)
    b.mov_imm64(4, OFF_AUDIO_CLIPS); b.add_reg(4, 19, 4); b.add_reg(4, 4, 21, lsl=5)
    b.mov_imm64(5, OFF_AUDIO_PCM_HEAP); b.add_reg(5, 5, 2)
    b.str_u(5, 4, 0)           # +0: u64 CD_PCM_OFF
    b.str_u(6, 4, 8, w=True)   # +8: u32 CD_FRAMES
    # flags = (loop ? 1 : 0) | (channels == 2 ? 2 : 0)
    b.mov(6, 22, w=True)
    b.cmp_imm(24, 2, w=True); b.bcc("ne", "lwv_mono")
    b.movz(7, 2, w=True); b.orr_reg(6, 6, 7, w=True)
    b.label("lwv_mono")
    b.str_u(6, 4, 12, w=True)  # +12: u32 CD_FLAGS
    b.ldr_s(0, 31, 0); b.str_s(0, 4, 16) # +16: f32 CD_GAIN
    # step_q16 = (sample_rate * 65536 + 24000) / 48000 (64-bit udiv!)
    b.lsl_imm(6, 25, 16); b.mov_imm32(7, 24000); b.add_reg(6, 6, 7)
    b.mov_imm32(7, 48000); b.udiv(6, 6, 7)
    b.cbnz(6, "lwv_step_ok", w=True); b.mov_imm32(6, 65536)
    b.label("lwv_step_ok")
    b.str_u(6, 4, 20, w=True)  # +20: u32 CD_STEP_Q16
    b.str_u(31, 4, 24)         # +24..31: pad

    b.label("lwv_close")
    b.mov(0, 23, w=True); call_got("close")
    b.label("lwv_done")
    b.add_imm(31, 31, 96)
    b.ldp_post(25, 26, 31, 16)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # load_audio_bank(x0=arena)
    b.align(16)
    b.label("load_audio_bank")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.sub_imm(31, 31, 16)
    b.mov(19, 0)
    b.str_u(31, 31, 0, w=True) # heap_cur = 0
    for idx, (slot, loop, gain, _) in enumerate(AUDIO_BANK):
        b.mov(0, 19); b.add_imm(1, 31, 0); b.movz(2, slot, w=True)
        lea_data(3, f"s_wav_{idx}")
        b.movz(4, loop, w=True)
        b.load_f32(0, gain, tmp_w=5)
        b.bl("load_wav_slot")
    # Alias slots 8/9 (pitch-shifted metal ping) and 10 (rifle shot)
    b.mov_imm64(4, OFF_AUDIO_CLIPS); b.add_reg(4, 19, 4)
    for slot, src, pitch, gain_ov in ((8, 3, 1.122462, None), (9, 3, 1.259921, None), (10, 2, 1.083, 0.65)):
        b.add_imm(5, 4, src * 32); b.add_imm(6, 4, slot * 32)
        b.ldr_u(0, 5, 0); b.cbz(0, f"lab_skip_{slot}")
        b.ldp_q(0, 1, 5, 0); b.stp_q(0, 1, 6, 0)
        b.ldr_u(7, 5, 20, w=True); b.scvtf_s_w(0, 7); b.load_f32(1, pitch, tmp_w=8); b.fmul(0, 0, 1); b.fcvtas_w_s(7, 0); b.str_u(7, 6, 20, w=True)
        if gain_ov is not None:
            b.load_f32(0, gain_ov, tmp_w=8); b.str_s(0, 6, 16)
        b.label(f"lab_skip_{slot}")
    b.add_imm(31, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_aq_callback(x0=userData, x1=inAQ, x2=inBuf)
    # AudioQueueBuffer layout (64-bit Darwin):
    #   +0x00: u32 mAudioDataBytesCapacity (+4 pad)
    #   +0x08: void* mAudioData
    #   +0x10: u32 mAudioDataByteSize
    b.align(16)
    b.label("macos_aq_callback")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 1) # inAQ
    b.mov(20, 2) # inBuf
    load_g32(0, "g_audio_stop"); b.cbnz(0, "maqc_ret", w=True)
    load_g64(0, "g_arena_base"); b.cbz(0, "maqc_ret")
    load_g64(1, "g_state_base"); b.cbz(1, "maqc_ret")
    b.ldr_u(2, 20, 8)            # mAudioData
    b.movz(3, 512, w=True)
    b.bl("audio_mix_block")
    b.mov_imm32(0, 2048); b.str_u(0, 20, 16, w=True) # mAudioDataByteSize = 512 * 4
    b.mov(0, 19); b.mov(1, 20); b.movz(2, 0, w=True); b.movz(3, 0)
    call_got("AudioQueueEnqueueBuffer")
    b.label("maqc_ret")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_start_audio()
    b.align(16)
    b.label("macos_start_audio")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.sub_imm(31, 31, 16)
    load_g64(0, "g_aq"); b.cbnz(0, "msa_done")
    load_g64(1, "g_state_base"); b.cbz(1, "msa_done")
    b.ldr_u(0, 1, ns["ST_LUA_ON"], w=True); b.cbz(0, "msa_done", w=True)            # as on Linux: only the game has sound, not the model viewer
    b.ldr_u(0, 1, ns["ST_AUDIO_OFF"], w=True); b.cbnz(0, "msa_done", w=True)        # --no-audio
    load_g64(0, "g_arena_base"); b.cbz(0, "msa_done")
    b.bl("load_audio_bank")
    store_g32(31, "g_audio_stop")
    # AudioQueueNewOutput(&asbd, macos_aq_callback, NULL, NULL, NULL, 0, &g_aq)
    lea_data(0, "s_asbd")
    b.adr(1, "macos_aq_callback")
    b.movz(2, 0); b.movz(3, 0); b.movz(4, 0); b.movz(5, 0, w=True)
    lea_data(6, "g_aq")
    call_got("AudioQueueNewOutput")
    b.cbnz(0, "msa_done", w=True)
    load_g64(19, "g_aq"); b.cbz(19, "msa_done")
    # Prime 4 x 2048B buffers
    b.movz(20, 4, w=True)
    b.label("msa_prime")
    b.mov(0, 19); b.mov_imm32(1, 2048); b.add_imm(2, 31, 0)
    call_got("AudioQueueAllocateBuffer")
    b.cbnz(0, "msa_start", w=True)
    b.ldr_u(2, 31, 0)
    b.movz(0, 0); b.mov(1, 19)
    b.bl("macos_aq_callback")
    b.sub_imm(20, 20, 1, w=True); b.cbnz(20, "msa_prime", w=True)
    b.label("msa_start")
    # AudioQueueStart returns when the device runs. With the display asleep that took 15 s, so a thread of its own waits for it
    b.add_imm(0, 31, 0); b.movz(1, 0); b.adr(2, "macos_audio_starter"); b.mov(3, 19)
    call_got("pthread_create")
    b.cbnz(0, "msa_done", w=True)
    b.ldr_u(0, 31, 0); call_got("pthread_detach")
    b.label("msa_done")
    b.add_imm(31, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_audio_starter(x0 = queue): thread. g_audio_runs = 1 once the device plays
    b.align(16)
    b.label("macos_audio_starter")
    b.stp_pre(29, 30, 31, -16)
    b.movz(1, 0)
    call_got("AudioQueueStart")
    b.cbnz(0, "mas_ret", w=True)
    lea_data(1, "g_audio_runs"); b.movz(2, 1, w=True); b.stlr(2, 1)
    b.label("mas_ret")
    b.movz(0, 0)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # macos_stop_audio(): a queue that is still starting is left alone, stopping it would wait for the start. The program ends anyway
    b.align(16)
    b.label("macos_stop_audio")
    b.stp_pre(29, 30, 31, -16)
    load_g64(0, "g_aq"); b.cbz(0, "mst_done")
    b.movz(1, 1, w=True); store_g32(1, "g_audio_stop")
    lea_data(1, "g_audio_runs"); b.ldar(1, 1); b.cbz(1, "mst_done", w=True)
    b.movz(1, 1, w=True); call_got("AudioQueueStop")
    load_g64(0, "g_aq"); b.movz(1, 1, w=True); call_got("AudioQueueDispose")
    store_g64(31, "g_aq")
    b.label("mst_done")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 8. wl_parse_tx(x0=buf, x1=len): Synthetic Wayland Wire -> AppKit Bridge
    # =========================================================================
    b.align(16)
    b.label("wl_parse_tx")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 0); b.mov(20, 1); b.movz(21, 0)

    b.label("wpt_lp")
    b.add_imm(0, 21, 8); b.cmp_reg(0, 20); b.bcc("hi", "wpt_done")
    b.add_reg(22, 19, 21)
    b.ldr_u(0, 22, 0, w=True)
    b.ldr_u(1, 22, 4, w=True)
    b.lsr_imm(2, 1, 16, w=True)
    b.mov_imm32(3, 0xFFFF); b.and_reg(3, 1, 3, w=True)
    b.cmp_imm(2, 8, w=True); b.bcc("lo", "wpt_done")
    b.add_reg(4, 21, 2); b.cmp_reg(4, 20); b.bcc("hi", "wpt_done")

    # obj==8 && op==0 -> wl_shm_pool.create_buffer
    b.cmp_imm(0, 8, w=True); b.bcc("ne", "wpt_chk_surf")
    b.cbnz(3, "wpt_next", w=True); b.cmp_imm(2, 32, w=True); b.bcc("lo", "wpt_next")
    b.ldr_u(4, 22, 8, w=True)
    b.movz(5, 31, w=True); b.and_reg(5, 4, 5, w=True)
    lea_data(6, "g_wl_bufs"); b.add_reg(6, 6, 5, lsl=5)
    b.str_u(4, 6, 0, w=True)
    b.ldr_u(5, 22, 12, w=True); b.str_u(5, 6, 4, w=True)
    b.ldr_u(5, 22, 16, w=True); b.str_u(5, 6, 8, w=True)
    b.ldr_u(5, 22, 20, w=True); b.str_u(5, 6, 12, w=True)
    b.ldr_u(5, 22, 24, w=True); b.str_u(5, 6, 16, w=True)
    b.b("wpt_next")

    # obj==12 (wl_surface): op==1 attach, op==3 frame, op==6 commit
    b.label("wpt_chk_surf")
    b.cmp_imm(0, 12, w=True); b.bcc("ne", "wpt_chk_title")
    b.cmp_imm(3, 1, w=True); b.bcc("ne", "wpt_s_frm")
    b.cmp_imm(2, 12, w=True); b.bcc("lo", "wpt_next")
    b.ldr_u(4, 22, 8, w=True); store_g32(4, "g_pending_buf_id")
    b.b("wpt_next")

    b.label("wpt_s_frm")
    b.cmp_imm(3, 3, w=True); b.bcc("ne", "wpt_s_com")
    b.cmp_imm(2, 12, w=True); b.bcc("lo", "wpt_next")
    b.ldr_u(4, 22, 8, w=True); store_g32(4, "g_pending_frame_cb")
    b.b("wpt_next")

    b.label("wpt_s_com")
    b.cmp_imm(3, 6, w=True); b.bcc("ne", "wpt_next")
    b.sub_imm(31, 31, 16); b.str_u(2, 31, 0, w=True)
    load_g64(4, "g_nswin"); b.cbnz(4, "wpt_has_win")
    b.bl("macos_ensure_window")
    load_g32(0, "g_win_w"); load_g32(1, "g_win_h"); b.bl("queue_xdg_configure")
    b.label("wpt_has_win")
    load_g32(0, "g_pending_buf_id"); b.cbz(0, "wpt_com_dn", w=True)
    store_g32(31, "g_pending_buf_id")
    b.bl("macos_present_buffer")
    b.label("wpt_com_dn")
    b.ldr_u(2, 31, 0, w=True); b.add_imm(31, 31, 16)
    b.b("wpt_next")

    # obj==14 && op==2 (xdg_toplevel.set_title)
    b.label("wpt_chk_title")
    b.cmp_imm(0, 14, w=True); b.bcc("ne", "wpt_next")
    b.cmp_imm(3, 2, w=True); b.bcc("ne", "wpt_next")
    b.cmp_imm(2, 12, w=True); b.bcc("lo", "wpt_next")
    load_g64(4, "g_nswin"); b.cbz(4, "wpt_next")
    b.sub_imm(31, 31, 288) # [sp+0]=sz, [sp+8]=pool, [sp+16..271]=title[256]
    b.str_u(2, 31, 0, w=True)
    b.ldr_u(5, 22, 8, w=True); b.cbz(5, "wpt_t_dn", w=True)
    b.cmp_imm(5, 255, w=True); b.movz(6, 255, w=True); b.csel(5, 5, 6, 3, w=True)
    b.add_imm(6, 22, 12); b.add_imm(7, 31, 16); b.movz(8, 0, w=True)
    b.label("wpt_t_cp")
    b.cmp_reg(8, 5, w=True); b.bcc("hs", "wpt_t_z")
    ldrb_reg(9, 6, 8); strb_reg(9, 7, 8)
    b.add_imm(8, 8, 1, w=True); b.b("wpt_t_cp")
    b.label("wpt_t_z")
    strb_reg(31, 7, 8)
    call_got("objc_autoreleasePoolPush"); b.str_u(0, 31, 8)
    load_g64(0, "g_cls_nsstr"); b.add_imm(2, 31, 16)
    objc_send_keep_x1("sel_strUTF8")
    b.mov(2, 0); load_g64(0, "g_nswin")
    objc_send_keep_x1("sel_setTitle")
    b.ldr_u(0, 31, 8); call_got("objc_autoreleasePoolPop")
    b.label("wpt_t_dn")
    b.ldr_u(2, 31, 0, w=True); b.add_imm(31, 31, 288)

    b.label("wpt_next")
    b.add_reg(21, 21, 2)
    b.b("wpt_lp")

    b.label("wpt_done")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 9. macos_syscall_dispatch(x0 = RegFrame*)
    # =========================================================================
    b.align(16)
    b.label("macos_syscall_dispatch")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.mov(19, 0)
    b.ldr_u(20, 19, 8 * 8)  # nr = frame->x[8]

    # --- 46: ftruncate(fd, len) ---
    b.cmp_imm(20, 46); b.bcc("ne", "sc_56")
    b.ldr_u(0, 19, 0); b.cmp_imm(0, 251); b.bcc("ne", "msc_ret0")
    b.ldr_u(1, 19, 8); store_g64(1, "g_shm_size")
    b.b("msc_ret0")

    # --- 56: openat(dirfd, path, flags, mode) -> Darwin _open(path, oflag, [sp]=mode) ---
    b.label("sc_56")
    b.cmp_imm(20, 56); b.bcc("ne", "sc_57")
    b.ldr_u(0, 19, 8)          # path
    b.ldr_u(1, 19, 16, w=True) # linux flags
    b.movz(2, 0x41, w=True); b.and_reg(2, 1, 2, w=True)
    b.movz(1, 0, w=True)       # O_RDONLY
    b.mov_imm32(3, 0x0601)     # O_WRONLY | O_CREAT | O_TRUNC
    b.cmp_imm(2, 0, w=True); b.csel(1, 3, 1, 1, w=True)
    b.sub_imm(31, 31, 16)
    b.movz(2, 0x1A4, w=True); b.str_u(2, 31, 0) # variadic mode = 0644 on stack!
    call_got("open")
    b.add_imm(31, 31, 16)
    b.cmp_imm(0, 0, w=True); b.bcc("ge", "msc_ret_sxw")
    b.movn(0, 1); b.b("msc_ret") # -2 (-ENOENT)

    # --- 57: close(fd) ---
    b.label("sc_57")
    b.cmp_imm(20, 57); b.bcc("ne", "sc_62")
    b.ldr_u(0, 19, 0, w=True)
    b.cmp_imm(0, 250, w=True); b.bcc("hs", "msc_ret0")
    call_got("close")
    b.b("msc_ret0")

    # --- 62: lseek(fd, offset, whence) ---
    b.label("sc_62")
    b.cmp_imm(20, 62); b.bcc("ne", "sc_63")
    b.ldr_u(0, 19, 0, w=True); b.ldr_u(1, 19, 8); b.ldr_u(2, 19, 16, w=True)
    call_got("lseek")
    b.b("msc_ret")

    # --- 63: read(fd, buf, count) ---
    b.label("sc_63")
    b.cmp_imm(20, 63); b.bcc("ne", "sc_64")
    b.ldr_u(0, 19, 0, w=True); b.ldr_u(1, 19, 8); b.ldr_u(2, 19, 16)
    call_got("read")
    b.b("msc_ret")

    # --- 64: write(fd, buf, count) ---
    b.label("sc_64")
    b.cmp_imm(20, 64); b.bcc("ne", "sc_67")
    b.ldr_u(0, 19, 0, w=True); b.ldr_u(1, 19, 8); b.ldr_u(2, 19, 16)
    call_got("write")
    b.b("msc_ret")

    # --- 67: pread64(fd, buf, count, offset) ---
    b.label("sc_67")
    b.cmp_imm(20, 67); b.bcc("ne", "sc_94")
    b.ldr_u(0, 19, 0, w=True); b.ldr_u(1, 19, 8); b.ldr_u(2, 19, 16); b.ldr_u(3, 19, 24)
    call_got("pread")
    b.b("msc_ret")

    # --- 94: exit_group(code) ---
    b.label("sc_94")
    b.cmp_imm(20, 94); b.bcc("ne", "sc_98")
    b.bl("macos_stop_audio")
    b.movz(0, 0, w=True); b.bl("macos_set_mouse_lock")
    b.bl("macos_dump_telemetry")
    b.ldr_u(0, 19, 0, w=True)
    call_got("_exit")

    # --- 98: futex(uaddr, op, val) -> os_sync_wait_on_address / os_sync_wake_by_address_* ---
    b.label("sc_98")
    b.cmp_imm(20, 98); b.bcc("ne", "sc_113")
    b.ldr_u(0, 19, 0)          # uaddr
    b.ldr_u(1, 19, 8, w=True)  # op
    b.movz(2, 0x7F, w=True); b.and_reg(1, 1, 2, w=True)
    b.ldr_u(2, 19, 16, w=True) # val (32-bit zero-extended into x2!)
    b.cbnz(1, "sc98_wake", w=True)
    # FUTEX_WAIT -> os_sync_wait_on_address(uaddr, (u64)val, 4, 0)
    b.mov(1, 2); b.movz(2, 4); b.movz(3, 0, w=True)
    call_got("os_sync_wait_on_address")
    b.b("msc_ret0")
    b.label("sc98_wake")
    b.cmp_imm(1, 1, w=True); b.bcc("ne", "msc_ret0")
    b.mov(21, 2, w=True)
    b.movz(1, 4); b.movz(2, 0, w=True)
    b.cmp_imm(21, 1, w=True); b.bcc("ne", "sc98_all")
    call_got("os_sync_wake_by_address_any")
    b.mov(0, 21, w=True); b.b("msc_ret")
    b.label("sc98_all")
    call_got("os_sync_wake_by_address_all")
    b.mov(0, 21, w=True); b.b("msc_ret")

    # --- 113: clock_gettime(clk_id, timespec*) -> CLOCK_UPTIME_RAW (8) ---
    b.label("sc_113")
    b.cmp_imm(20, 113); b.bcc("ne", "sc_122")
    b.movz(0, 8, w=True)
    b.ldr_u(1, 19, 8)
    call_got("clock_gettime")
    b.b("msc_ret0")

    # --- 122: sched_setaffinity(0, 8, &tid) -> Apple M4 QoS Pinning ---
    # tid 0..3 -> QOS_CLASS_USER_INTERACTIVE (0x21, 4x P-cores @ 4.413 GHz)
    # tid 4..9 -> QOS_CLASS_USER_INITIATED   (0x19, spills cleanly onto 6x E-cores @ 2.730 GHz!)
    b.label("sc_122")
    b.cmp_imm(20, 122); b.bcc("ne", "sc_198")
    b.ldr_u(1, 19, 16); b.cbz(1, "msc_ret0")
    b.ldr_u(1, 1, 0) # tid
    b.movz(0, 0x21, w=True) # USER_INTERACTIVE
    b.movz(2, 0x19, w=True) # USER_INITIATED
    b.cmp_imm(1, 4); b.csel(0, 0, 2, 3, w=True) # lo -> P-core QoS else E-core/spill QoS
    b.movz(1, 0, w=True)
    call_got("pthread_set_qos_class_self_np")
    b.b("msc_ret0")

    # --- 198: socket() -> FD_WL_SOCK (250) ---
    b.label("sc_198")
    b.cmp_imm(20, 198); b.bcc("ne", "sc_203")
    b.movz(0, 250); b.b("msc_ret")

    # --- 203: connect() -> advertise 7 Wayland globals + sync callback ---
    b.label("sc_203")
    b.cmp_imm(20, 203); b.bcc("ne", "sc_206")
    store_g64(31, "g_rx_len")
    for gname, sym, gver in [
        (1, "s_wl_comp", 4),
        (2, "s_wl_shm",  1),
        (3, "s_wl_xdg",  1),
        (4, "s_wl_vp",   1),
        (5, "s_wl_seat", 1),
        (6, "s_wl_relp", 1),
        (7, "s_wl_pcon", 1),
    ]:
        b.movz(0, gname, w=True); lea_data(1, sym); b.movz(2, gver, w=True)
        b.bl("queue_wl_global")
    b.movz(0, 3, w=True); b.bl("queue_wl_callback_done")
    b.b("msc_ret0")

    # --- 206: sendto(wl_sock, buf, len) ---
    b.label("sc_206")
    b.cmp_imm(20, 206); b.bcc("ne", "sc_207")
    b.ldr_u(0, 19, 8); b.ldr_u(1, 19, 16); b.mov(21, 1)
    b.bl("wl_parse_tx")
    b.mov(0, 21); b.b("msc_ret")

    # --- 207: recvfrom(wl_sock, dst, max_len, flags) ---
    b.label("sc_207")
    b.cmp_imm(20, 207); b.bcc("ne", "sc_211")
    b.ldr_u(21, 19, 8)
    b.ldr_u(22, 19, 16)
    b.ldr_u(23, 19, 24, w=True)
    b.bl("macos_pump_events")
    load_g64(0, "g_rx_len"); b.cbnz(0, "sc207_copy")
    b.movz(1, 0x40, w=True); b.and_reg(1, 23, 1, w=True); b.cbnz(1, "sc207_empty", w=True)
    load_g32(0, "g_win_closed"); b.cbnz(0, "sc207_empty", w=True)
    load_g32(24, "g_pending_frame_cb"); b.cbz(24, "sc207_slp", w=True)
    # The callback comes once per refresh of the display, on a fixed grid; a picture that is late goes out at once and starts a new grid
    b.sub_imm(31, 31, 16); b.movz(0, 8, w=True); b.add_imm(1, 31, 0); call_got("clock_gettime")
    b.ldr_u(0, 31, 0); b.ldr_u(1, 31, 8); b.add_imm(31, 31, 16)
    b.mov_imm32(2, 1000000000); b.mul(0, 0, 2); b.add_reg(0, 0, 1)                       # x0 = now
    load_g64(1, "g_vs_next"); load_g64(2, "g_vs_period")
    b.cmp_reg(1, 0); b.csel(1, 1, 0, 2)                                                 # when: the grid, or now
    b.add_reg(3, 0, 2); b.cmp_reg(1, 3); b.csel(1, 1, 3, 9)                              # never more than one period away
    b.add_reg(3, 1, 2); store_g64(3, "g_vs_next")
    b.sub_reg(0, 1, 0); b.movz(1, 1000); b.udiv(0, 0, 1); b.cbz(0, "sc207_now", w=True); call_got("usleep"); b.label("sc207_now")
    b.bl("macos_pump_events")
    load_g32(0, "g_pending_frame_cb"); b.cbz(0, "sc207_chk", w=True)
    store_g32(31, "g_pending_frame_cb")
    b.bl("queue_wl_callback_done")
    b.b("sc207_chk")
    b.label("sc207_slp")
    b.mov_imm32(0, 1000); call_got("usleep")
    b.bl("macos_pump_events")
    b.label("sc207_chk")
    load_g64(0, "g_rx_len"); b.cbz(0, "sc207_empty")

    b.label("sc207_copy")
    b.cmp_reg(0, 22); b.csel(24, 0, 22, 3)
    lea_data(1, "g_rx_buf")
    b.movz(2, 0)
    b.label("sc207_cp1")
    b.cmp_reg(2, 24); b.bcc("hs", "sc207_shift")
    ldrb_reg(3, 1, 2); strb_reg(3, 21, 2)
    b.add_imm(2, 2, 1); b.b("sc207_cp1")
    b.label("sc207_shift")
    b.sub_reg(4, 0, 24); store_g64(4, "g_rx_len")
    b.cbz(4, "sc207_ret_n")
    b.movz(2, 0)
    b.label("sc207_cp2")
    b.cmp_reg(2, 4); b.bcc("hs", "sc207_ret_n")
    b.add_reg(5, 2, 24); ldrb_reg(3, 1, 5); strb_reg(3, 1, 2)
    b.add_imm(2, 2, 1); b.b("sc207_cp2")
    b.label("sc207_ret_n")
    b.mov(0, 24); b.b("msc_ret")

    b.label("sc207_empty")
    load_g32(0, "g_win_closed"); b.cbnz(0, "msc_ret0", w=True)
    b.movn(0, 10); b.b("msc_ret") # -11 (-EAGAIN)

    # --- 211: sendmsg -> 16 ---
    b.label("sc_211")
    b.cmp_imm(20, 211); b.bcc("ne", "sc_220")
    b.movz(0, 16); b.b("msc_ret")

    # --- 220: clone -> pthread_create(macos_worker_entry, &g_worker_args[tid]) ---
    b.label("sc_220")
    b.cmp_imm(20, 220); b.bcc("ne", "sc_222")
    b.ldr_u(21, 19, 28 * 8) # tid = frame->x[28]
    b.cmp_imm(21, 32); b.bcc("hs", "sc_enomem")
    b.movz(0, 288); b.mul(22, 21, 0); lea_data(1, "g_worker_args"); b.add_reg(22, 1, 22)
    b.ldr_u(0, 19, 8); b.str_u(0, 22, 0) # child_sp
    b.str_u(21, 22, 8)                    # tid
    b.movz(0, 0)
    b.label("sc220_cp")
    b.cmp_imm(0, 256); b.bcc("hs", "sc220_go")
    b.add_reg(1, 19, 0); b.ldr_u(2, 1, 0)
    b.add_imm(3, 22, 16); b.add_reg(3, 3, 0); b.str_u(2, 3, 0)
    b.add_imm(0, 0, 8); b.b("sc220_cp")
    b.label("sc220_go")
    b.sub_imm(31, 31, 16)
    b.add_imm(0, 31, 0); b.movz(1, 0); b.adr(2, "macos_worker_entry"); b.mov(3, 22)
    call_got("pthread_create")
    b.cbnz(0, "sc220_fail", w=True)
    b.ldr_u(0, 31, 0); call_got("pthread_detach")
    b.add_imm(31, 31, 16)
    b.add_imm(0, 21, 100) # positive child tid for parent
    b.b("msc_ret")
    b.label("sc220_fail")
    b.add_imm(31, 31, 16); b.b("sc_enomem")

    # --- 222: mmap(addr, len, prot, flags, fd, off) ---
    b.label("sc_222")
    b.cmp_imm(20, 222); b.bcc("ne", "sc_233")
    b.ldr_u(21, 19, 8)          # len
    b.ldr_u(22, 19, 16, w=True) # prot
    b.ldr_u(23, 19, 32, w=True) # fd
    b.movz(0, 4, w=True); b.and_reg(24, 22, 0, w=True) # w24 = is_exec (PROT_EXEC)
    b.movz(3, 0x1002, w=True)   # MAP_PRIVATE | MAP_ANON
    b.movz(4, 0x1802, w=True)   # MAP_PRIVATE | MAP_ANON | MAP_JIT
    b.cmp_imm(24, 0, w=True); b.csel(3, 4, 3, 1, w=True)
    b.movz(0, 0)                # addr = NULL
    b.mov(1, 21)                # len
    b.mov(2, 22, w=True)        # prot (3 for RW, 7 for RWX+MAP_JIT)
    b.movn(4, 0, w=True)        # fd = -1
    b.movz(5, 0)                # off = 0
    call_got("mmap")
    b.movn(1, 0); b.cmp_reg(0, 1); b.bcc("eq", "sc_enomem")
    b.mov(22, 0)                # save mapped ptr
    b.cbz(24, "sc222_not_jit", w=True)
    # Unlock MAP_JIT for writing right after allocation!
    b.movz(0, 0, w=True)
    call_got("pthread_jit_write_protect_np")
    b.label("sc222_not_jit")
    b.mov(0, 22)
    b.mov_imm64(1, ARENA_BYTES); b.cmp_reg(21, 1); b.bcc("ne", "sc222_shm")
    load_g64(2, "g_arena_base"); b.cbnz(2, "sc222_shm")
    store_g64(0, "g_arena_base")
    b.mov_imm64(2, OFF_STATE); b.add_reg(2, 0, 2); store_g64(2, "g_state_base")
    b.mov_imm64(2, OFF_WPOOL); b.add_reg(2, 0, 2); store_g64(2, "g_wpool_base")
    b.label("sc222_shm")
    b.cmp_imm(23, 251, w=True); b.bcc("ne", "msc_ret")
    store_g64(0, "g_shm_base"); store_g64(21, "g_shm_size")
    b.b("msc_ret")

    b.label("sc_enomem")
    b.movn(0, 11); b.b("msc_ret") # -12 (-ENOMEM)

    # --- 233: madvise -> 0 ---
    b.label("sc_233")
    b.cmp_imm(20, 233); b.bcc("ne", "sc_279")
    b.b("msc_ret0")

    # --- 279: memfd_create -> FD_WL_MEMFD (251) ---
    b.label("sc_279")
    b.cmp_imm(20, 279); b.bcc("ne", "sc_900")
    b.movz(0, 251); b.b("msc_ret")

    # --- 900: Lua JIT icache flush + switch MAP_JIT to Execute (W^X) ---
    b.label("sc_900")
    b.cmp_imm(20, 900); b.bcc("ne", "sc_901")
    b.ldr_u(0, 19, 0); b.ldr_u(1, 19, 8)
    call_got("sys_icache_invalidate")
    b.movz(0, 1, w=True)
    call_got("pthread_jit_write_protect_np")
    b.b("msc_ret0")

    # --- 901: Pre-Lua-JIT compile -> switch MAP_JIT to Write (W^X, supports F5 hot-reload!) ---
    b.label("sc_901")
    b.cmp_imm(20, 901); b.bcc("ne", "sc_enosys")
    b.movz(0, 0, w=True)
    call_got("pthread_jit_write_protect_np")
    b.b("msc_ret0")

    b.label("sc_enosys")
    b.movn(0, 37); b.b("msc_ret") # -38 (-ENOSYS)

    b.label("msc_ret_sxw")
    b.sxtw(0, 0)
    b.b("msc_ret")

    b.label("msc_ret0")
    b.movz(0, 0)
    b.label("msc_ret")
    b.str_u(0, 19, 0)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()


def build_macos_macho():
    with open(os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "r", encoding="utf-8") as f:
        src = f.read()

    TEXT_SEC_OFF = 0x1000
    ENGINE_BASE_VA = TEXT_VMADDR + TEXT_SEC_OFF + 0x00B0  # 0x1000010B0

    # Hook A64HexBuilder for macOS ARM64 Mach-O without modifying Linux/Oryon/N1X output
    patch_hook = '''
_orig_a64_label = A64HexBuilder.label
def _macho_label(self, name):
    _orig_a64_label(self, name)
    if name == "lua_jit_compile":
        # Switch Apple Silicon MAP_JIT to writable before emitting/reloading Lua JIT code!
        self.stp_pre(0, 8, 31, -16)
        self.movz(8, 901)
        self.svc(0)
        self.ldp_post(0, 8, 31, 16)

def _macho_svc(self, imm=0):
    self.stp_pre(29, 30, 31, -16)
    self.bl("macos_svc_tramp")
    self.ldp_post(29, 30, 31, 16)

def _macho_dc_cvau(self, rn):
    self.nop()

def _macho_ic_ivau(self, rn):
    self.nop()

def _macho_isb(self):
    self.mov(0, 21)
    self.mov(1, 22)
    self.movz(8, 900)
    self.svc(0)

def _macho_finalize_capture(self, _unused_path, out_bin=None):
    def _checked_label(name):
        assert name not in self.labels, f"Duplicate label collision in macOS runtime: {name}"
        _orig_a64_label(self, name)
    self.label = _checked_label
    _EMIT_MACOS_RUNTIME(self, globals())

A64HexBuilder.label = _macho_label
A64HexBuilder.svc = _macho_svc
A64HexBuilder.dc_cvau = _macho_dc_cvau
A64HexBuilder.ic_ivau = _macho_ic_ivau
A64HexBuilder.isb = _macho_isb
A64HexBuilder.finalize_hex = _macho_finalize_capture
'''

    marker = "b = A64HexBuilder(base_va=0x00b0)"
    assert marker in src, "Marker not found in emit_m1_hex.py"
    patched_src = src.replace(marker, patch_hook + f"\nb = A64HexBuilder(base_va={ENGINE_BASE_VA:#x})", 1)

    ns = {
        "__file__": os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"),
        "__name__": "__main__",
        "_EMIT_MACOS_RUNTIME": emit_macos_runtime,
    }
    exec(compile(patched_src, os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "exec"), ns)
    b = ns["b"]

    text_sec_start_va = TEXT_VMADDR + TEXT_SEC_OFF
    text_sec_size = b.pc - text_sec_start_va
    text_seg_size = align_up(TEXT_SEC_OFF + text_sec_size, PAGE_SIZE)
    data_vmaddr = TEXT_VMADDR + text_seg_size

    # Build __DATA segment (GOT + __data + zero-cost __bss)
    ds = MachODataBuilder(data_vmaddr, IMPORTS)
    ds.add_bytes("s_zeros", b"\x00\x00\x00\x00", align=4)
    ds.add_bytes("mac_key_to_evdev", bytes(MAC_KEY_TO_EVDEV), align=16)
    # 40-byte AudioStreamBasicDescription: 48 kHz, 'lpcm', signed int packed, 2ch, 16-bit
    asbd = struct.pack("<dIIIIIIII", 48000.0, 0x6C70636D, 0x0C, 4, 1, 4, 2, 16, 0)
    ds.add_bytes("s_asbd", asbd, align=8)

    ds.add_cstr("s_env_flame",    "NEON3D_FLAME_OUT")
    ds.add_cstr("s_env_prof",     "NEON3D_PROF_OUT")
    ds.add_cstr("s_win_title",    "NEON-3D (Pure Hex Apple M4 Mach-O)")
    ds.add_cstr("s_runloop_mode", "kCFRunLoopDefaultMode")
    ds.add_cstr("s_cls_nsapp",    "NSApplication")
    ds.add_cstr("s_cls_nswin",    "NSWindow")
    ds.add_cstr("s_cls_nsstr",    "NSString")
    ds.add_cstr("s_cls_nscursor", "NSCursor")
    ds.add_cstr("s_cls_catx",     "CATransaction")
    for sel_sym, sel_name in OBJC_SELECTORS:
        ds.add_cstr("str_" + sel_sym, sel_name)

    ds.add_cstr("s_wl_comp", "wl_compositor")
    ds.add_cstr("s_wl_shm",  "wl_shm")
    ds.add_cstr("s_wl_xdg",  "xdg_wm_base")
    ds.add_cstr("s_wl_vp",   "wp_viewporter")
    ds.add_cstr("s_wl_seat", "wl_seat")
    ds.add_cstr("s_wl_relp", "zwp_relative_pointer_manager_v1")
    ds.add_cstr("s_wl_pcon", "zwp_pointer_constraints_v1")
    for idx, (_s, _l, _g, wpath) in enumerate(AUDIO_BANK):
        ds.add_cstr(f"s_wav_{idx}", wpath)

    ds.freeze_data_and_start_bss()
    for g in (
        "g_start_va", "g_arena_base", "g_state_base", "g_wpool_base",
        "g_shm_base", "g_shm_size", "g_rx_len",
        "g_flame_out_path", "g_prof_out_path",
        "g_cls_nsapp", "g_cls_nswin", "g_cls_nsstr", "g_cls_nscursor",
        "g_nsapp", "g_nswin", "g_nsview", "g_calayer",
        "g_colorspace", "g_runloop_mode", "g_last_modflags", "g_aq",
        "g_cls_catx", "g_vs_period", "g_vs_next",
    ):
        ds.add_bss(g, 8, align=8)
    for sel_sym, _ in OBJC_SELECTORS:
        ds.add_bss(sel_sym, 8, align=8)
    for g in (
        "g_win_w", "g_win_h", "g_pending_buf_id", "g_pending_frame_cb",
        "g_serial", "g_mouse_locked", "g_fps_mode", "g_win_closed",
        "g_audio_stop", "g_audio_runs", "g_flame_cnt", "g_flame_stop", "g_flame_exited",
    ):
        ds.add_bss(g, 4, align=4)

    ds.add_bss("g_mach_threads", 32 * 4, align=16)
    ds.add_bss("g_worker_args",  32 * 288, align=16)
    ds.add_bss("g_wl_bufs",      32 * 32, align=16)
    ds.add_bss("g_rx_buf",       65536, align=16)
    ds.add_bss("g_flame_buf",    FLAME_MAX_SAMPLES * 8, align=16)

    # Verify 100% Apple ARM64 ABI purity: ZERO instructions in __TEXT may write to GPR x18/w18!
    x18_writes = []
    for va, item, cmt, _fx in b.items:
        if isinstance(item, bytes) or not cmt:
            continue
        m = re.match(r"^\s*([a-z0-9_.]+)\s+(.*)$", cmt)
        if not m:
            continue
        op, ops = m.group(1), m.group(2)
        if op.startswith(("str", "stp", "stnp", "st1", "cmp", "cmn", "tst", "cbz", "cbnz", "tbz", "tbnz", "b", "bl", "ret", "dc", "ic", "dmb", "dsb", "isb", "msr", "nop", "svc", "prfm", "sev", "wfe", "yield")):
            continue
        first = ops.split(",")[0].strip()
        if first in ("x18", "w18"):
            x18_writes.append((va, cmt))
        elif op.startswith("ldp"):
            parts = [p.strip() for p in ops.split(",")]
            if len(parts) >= 2 and parts[1] in ("x18", "w18"):
                x18_writes.append((va, cmt))
    assert not x18_writes, f"Apple ARM64 ABI x18 violation: {x18_writes[:5]}"

    # Verify zero ARMv8 CONSTRAINED UNPREDICTABLE writeback hazards (Apple Silicon strictly traps Rt==Rn on pre/post-index STP/LDP/STR/LDR!)
    wb_hazards = []
    for va, item, cmt, _fx in b.items:
        if isinstance(item, bytes):
            continue
        w = item
        if ((w >> 25) & 0x1F) == 0b10100 and ((w >> 23) & 0x3) in (1, 3) and ((w >> 30) & 3) in (0, 2):
            rt, rn, rt2 = w & 31, (w >> 5) & 31, (w >> 10) & 31
            if rn != 31 and (rt == rn or rt2 == rn):
                wb_hazards.append((va, cmt))
        elif ((w >> 24) & 0x3F) == 0b111000 and ((w >> 21) & 1) == 0 and ((w >> 10) & 3) in (1, 3):
            rt, rn = w & 31, (w >> 5) & 31
            if rn != 31 and rt == rn:
                wb_hazards.append((va, cmt))
    assert not wb_hazards, f"Apple Silicon CONSTRAINED UNPREDICTABLE writeback hazard: {wb_hazards[:5]}"

    # Assemble __text bytes with all branch/adr/adrp/got fixups resolved!
    text_buf = bytearray(text_sec_size)
    for va, item, comment, fixup in b.items:
        off = va - text_sec_start_va
        if isinstance(item, bytes):
            text_buf[off:off + len(item)] = item
        else:
            word = item
            if fixup:
                kind, lbl = fixup
                if kind in ("b26", "b19", "b14", "adr"):
                    target = b.labels[lbl]
                    delta = target - va
                    if kind == "b26":
                        assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27), f"b26 overflow: {lbl} ({delta})"
                        word |= ((delta // 4) & 0x03FFFFFF)
                    elif kind == "b19":
                        assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20), f"b19 overflow: {lbl} ({delta})"
                        word |= (((delta // 4) & 0x7FFFF) << 5)
                    elif kind == "b14":
                        assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15), f"b14 overflow: {lbl} ({delta})"
                        word |= (((delta // 4) & 0x3FFF) << 5)
                    elif kind == "adr":
                        assert -(1 << 20) <= delta < (1 << 20), f"adr overflow: {lbl} ({delta})"
                        imm = delta & 0x1FFFFF
                        word |= ((imm & 3) << 29) | (((imm >> 2) & 0x7FFFF) << 5)
                elif kind == "adrp_data":
                    target = ds.syms[lbl]
                    diff_pages = (target >> 12) - (va >> 12)
                    word |= ((diff_pages & 3) << 29) | (((diff_pages >> 2) & 0x7FFFF) << 5)
                elif kind == "add_data":
                    target = ds.syms[lbl]
                    word |= ((target & 0xFFF) << 10)
                elif kind == "adrp_got":
                    target = ds.got_syms[lbl]
                    diff_pages = (target >> 12) - (va >> 12)
                    word |= ((diff_pages & 3) << 29) | (((diff_pages >> 2) & 0x7FFFF) << 5)
                elif kind == "ldr_got":
                    target = ds.got_syms[lbl]
                    lo = target & 0xFFF
                    assert lo % 8 == 0
                    word |= ((lo // 8) << 10)
                else:
                    raise ValueError(f"Unknown fixup kind: {kind}")
            struct.pack_into("<I", text_buf, off, word)

    entry_fileoff = b.labels["macos_entry"] - TEXT_VMADDR
    macho_bytes = emit_macho_binary(
        text_bytes=bytes(text_buf),
        text_sec_off=TEXT_SEC_OFF,
        entry_fileoff=entry_fileoff,
        data_builder=ds,
        ident="neon3d_m4",
        stack_size=0x800000,
    )

    out_bin = os.environ.get("NEON3D_MACHO_OUT") or os.path.join(BUILD_DIR, "neon3d_m4")
    out_hex = os.path.join(HEX_DIR, "neon3d_m4_macho.hex")
    with open(out_bin, "wb") as bf:
        bf.write(macho_bytes)
    try:
        os.chmod(out_bin, 0o755)
    except OSError:
        pass

    if not os.environ.get("NEON3D_MACHO_OUT"):
        with open(out_hex, "w", encoding="ascii") as hf:
            hf.write(f"# NEON-3D Pure-Hex macOS ARM64 Apple M4 Mach-O 64-bit Executable ({len(macho_bytes)} bytes)\n")
            hf.write("# ZERO Xcode, ZERO Clang, ZERO assembler, ZERO ld64, ZERO codesign, ZERO C\n")
            hf.write(f"# Entry VA: 0x{b.labels['macos_entry']:x} | Engine _start VA: 0x{b.labels['_start']:x}\n")
            for off in range(0, len(macho_bytes), 16):
                chunk = macho_bytes[off:off + 16]
                hf.write(" ".join(f"{byte:02x}" for byte in chunk) + "\n")

        # Also save label map for PC-sampling flamegraph symbolication!
        sym_path = os.path.join(BUILD_DIR, "neon3d_m4.syms")
        start_va = b.labels["_start"]
        with open(sym_path, "w", encoding="ascii") as sf:
            sf.write(f"# offsets from _start. A crash report gives image offsets: subtract 0x{start_va - TEXT_VMADDR:x} before looking them up here\n")
            for lname, lva in sorted(b.labels.items(), key=lambda kv: kv[1]):
                sf.write(f"{lva - start_va:08x} {lname}\n")

    sha = hashlib.sha256(macho_bytes).hexdigest()
    print(f"Emitted 100% pure-hex macOS ARM64 Mach-O (Apple M4):")
    print(f"  BIN  : {out_bin} ({len(macho_bytes):,} bytes = {len(macho_bytes)/1024:.1f} KiB, sha256={sha[:16]}...)")
    if not os.environ.get("NEON3D_MACHO_OUT"):
        print(f"  HEX  : {out_hex}")
        print(f"  SYMS : {sym_path} ({len(b.labels)} labels)")
    print(f"  __text: {text_sec_size:,} B | __DATA: {ds.bss_cur:,} B virt ({ds.got_count} GOT imports)")
    print(f"  Entry: 0x{b.labels['macos_entry']:x} | _start: 0x{b.labels['_start']:x} | audio_mix_block: 0x{b.labels['audio_mix_block']:x}")


if __name__ == "__main__":
    build_macos_macho()
